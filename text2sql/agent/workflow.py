"""Enforce planning, unfiltered value inspection, and final-query submission."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher

from sqlalchemy import and_, column, or_, select, table

from text2sql.agent.runtime import ToolRuntime
from text2sql.agent.tools import _format_results, _is_read_only, make_tools
from text2sql.database.connection import Database
from text2sql.pipeline.result import normalize_sql


def _remove_unrequested_name_expansions(sql: str, runtime: ToolRuntime) -> tuple[str, list[str]]:
    """Keep literal name search terms from acquiring unrequested affixes.

    Only simple LIKE terms with leading/trailing % are covered. A shared
    contiguous user phrase of at least four characters must be present;
    this is a lexical guard, not intent classification or a synonym map.
    """
    context = runtime.search_context or runtime.question
    questions = re.findall(r"^(?:Turn \d+ user question|Current user question): (.*)$", context, re.M)
    if not questions:
        questions = [runtime.question]
    user_text = "\n".join(questions).casefold()
    identifier = r'(?:"[\w]+"|`[\w]+`|\[[\w]+\]|[\w]+)'
    tokens = (
        r"--[^\n]*|/\*.*?\*/|(?P<prefix>(?:" + identifier + r"\s*\.\s*)?"
        r"(?P<field>" + identifier + r")\s+LIKE\s*)'(?P<value>(?:''|[^'])*)'"
        r"|'(?:''|[^'])*'"
    )
    changes = []

    def replace(match):
        if match.group("field") is None:
            return match[0]
        field = match.group("field").strip('"`[]')
        if not re.search(r"(?:^|_)(?:name|alias|title)$", field, re.I):
            return match[0]
        value = match.group("value").replace("''", "'")
        term = value.strip("%")
        if (
            not term or term.casefold() in user_text or any(char in term for char in "%_\\")
            or re.match(r"\s*ESCAPE\b", sql[match.end():], re.I)
        ):
            return match[0]
        shared = max(
            (SequenceMatcher(None, term.casefold(), question.casefold(), autojunk=False)
             .find_longest_match() for question in questions),
            key=lambda item: item.size,
        )
        if shared.size < 4 or shared.size == len(term):
            return match[0]
        additions = (term[:shared.a], term[shared.a + shared.size:])
        if any(part and part.casefold() in user_text for part in additions):
            # Words explicitly provided elsewhere may be combined legitimately.
            return match[0]
        anchor = term[shared.a:shared.a + shared.size]
        pattern = ("%" if value.startswith("%") else "") + anchor + ("%" if value.endswith("%") else "")
        changes.append(f"{term!r} -> {anchor!r}")
        return match.group("prefix") + "'" + pattern.replace("'", "''") + "'"

    return re.sub(tokens, replace, sql, flags=re.I | re.S), changes


def _filter_value_issues(
    db: Database, sql: str, question: str, empty_result: bool,
    keyword_search_attempted: bool = False,
) -> tuple[list[str], list[str]]:
    """Check inferred values and explicit names placed in the wrong field.

    This deliberately does not parse arbitrary SQL. Unsupported query shapes
    keep their existing behavior. Only selected predicates are probed, with a
    one-row limit; listings never trigger value profiling.
    """
    clean = re.sub(
        r"'(?:''|[^'])*'|--[^\n]*|/\*.*?\*/",
        lambda match: match[0] if match[0].startswith("'") else " ",
        sql, flags=re.S,
    )
    identifiers = re.sub(r"'(?:''|[^'])*'", "''", clean)
    identifier = r'(?:"[\w]+"|`[\w]+`|\[[\w]+\]|[\w]+)'
    sources = re.findall(r"\b(?:FROM|JOIN)\s+(" + identifier + r")", identifiers, re.I)
    if len(sources) != 1 or re.search(r"\b(?:JOIN|UNION|INTERSECT|EXCEPT|WITH)\b", identifiers, re.I):
        return [], []
    # Comma joins, schema-qualified sources and subqueries are not supported.
    source_clause = re.search(r"\bFROM\b(.*?)(?:\bWHERE\b|$)", identifiers, re.I | re.S)
    if not source_clause or re.search(r"[,().]", source_clause[1]):
        return [], []
    predicate = re.search(r"\bWHERE\b(.*)", clean, re.I | re.S)
    if not predicate:
        return [], []
    table_name = sources[0].strip('"`[]')
    fields = {item["name"] for item in db.get_inspector().get_columns(table_name)}
    # Standalone string tokens consume literals so their contents cannot be
    # mistaken for additional predicates. Quoted identifiers are schema checked.
    filters = (
        r"(?:(?:" + identifier + r")\s*\.\s*)?(?P<field>" + identifier
        + r")\s*(?P<operator>=|LIKE\b)\s*'(?P<value>(?:''|[^'])*)'|'(?:''|[^'])*'"
    )
    missing = []
    misplaced = []
    checked = set()

    def exists(field: str, value: str, operator: str = "=") -> bool:
        source = table(table_name, column(field))
        condition = source.c[field].like(value) if operator == "LIKE" else source.c[field] == value
        statement = select(source.c[field]).where(condition).limit(1)
        compiled = statement.compile(db.engine, compile_kwargs={"literal_binds": True})
        return bool(db.execute(str(compiled), max_rows=1))

    def is_name(name: str) -> bool:
        return bool(re.search(r"(?:^|_)(?:name|alias|title)$", name, re.I))

    parsed = list(re.finditer(filters, predicate[1], re.I))
    submitted = {
        (item.group("field").strip('"`[]'), item.group("operator").upper(),
         item.group("value").replace("''", "'"))
        for item in parsed if item.group("field") is not None
    }
    for match in parsed:
        if match.group("field") is None:
            continue
        field = match.group("field").strip('"`[]')
        value = match.group("value").replace("''", "'")
        operator = match.group("operator").upper()
        term = value.strip("%") if operator == "LIKE" else value
        # Only literal LIKE terms with optional leading/trailing % are covered.
        # Internal wildcards and ESCAPE clauses need a full SQL parser.
        if operator == "LIKE" and (
            "%" in term or "_" in term or "\\" in term
            or re.match(r"\s*ESCAPE\b", predicate[1][match.end():], re.I)
        ):
            continue
        if field not in fields or not term or (field, operator, value) in checked:
            continue
        checked.add((field, operator, value))
        if term in question:
            # Schema naming conventions identify candidate name/alias fields;
            # no domain vocabulary or entity-to-field mapping is maintained.
            if field in question or not is_name(field) or exists(field, value, operator):
                continue
            alternatives = sorted(name for name in fields if name != field and is_name(name))
            matches = [name for name in alternatives[:4] if exists(name, value, operator)]
            if not empty_result and any((name, operator, value) in submitted for name in matches):
                # A successful name OR alias query already uses the matching
                # identity field; an unsuccessful name AND alias query doesn't.
                continue
            if matches:
                description = (
                    f"{value!r} is absent from {table_name}.{field}, but exactly matches "
                    if operator == "=" else
                    f"{value!r} does not match {table_name}.{field}, but matches the same LIKE pattern in "
                )
                misplaced.append(description + ", ".join(f"{table_name}.{name}" for name in matches))
            elif operator == "=" and empty_result and not keyword_search_attempted:
                misplaced.append(
                    f"{value!r} is not a verified complete name in {table_name}.{field}. "
                    "Use search_keywords with meaningful separate terms before accepting an empty exact-name lookup"
                )
        elif operator == "=" and empty_result and not exists(field, value):
            missing.append(f"{table_name}.{field} = {value!r}")
    return missing, misplaced


def make_workflow_tools(
    db: Database, runtime: ToolRuntime,
    preview_rows: int = 100, preview_chars: int = 12_000,
    require_explicit_plan: bool = True,
) -> list:
    """Expose a guarded workflow while keeping the underlying SQL tool reusable."""
    run_sql = make_tools(db, preview_rows, preview_chars, runtime)[0]

    def plan_query(strategy: str, reason: str) -> str:
        """Declare direct or explore before executing SQL.

        direct: known entities, listings, counts, or explicit field constraints.
        explore: intended uses, vague capabilities, or unknown stored vocabulary.
        Explain why actual stored values are or are not needed. After actual
        evidence is available, either strategy can proceed to final submission.
        Exploration's evidence requirement remains enforced after a switch.
        """
        if strategy not in {"direct", "explore"} or not reason.strip():
            return "Blocked: provide strategy direct/explore and a nonempty reason."
        if runtime.final_sql:
            return "Blocked: a final query has already been submitted."
        if runtime.requires_evidence and strategy == "direct" and not runtime.has_evidence:
            return (
                "Blocked: an exploration plan cannot bypass required evidence. "
                "Read actual values with inspect_values or search_keywords first."
            )
        if strategy == "explore":
            runtime.requires_evidence = True
        runtime.strategy = strategy
        if runtime.requires_evidence and runtime.has_evidence:
            return (
                f"Plan accepted: {strategy}. State: ready for final submission. "
                "Actual field evidence is already available; no new plan or repeated "
                "inspection is needed. Call execute_sql with purpose='final' now, "
                "using an observed field in the predicate and preserving all user constraints."
            )
        return f"Plan accepted: {strategy}."

    def inspect_values(table_name: str, columns: str) -> str:
        """Read bounded, unfiltered distinct values from relevant fields.

        Pass a real table name and comma-separated column names describing
        the requested capability. Do not guess WHERE keywords first. Successful,
        nonempty values establish evidence for the exploration plan. Schema
        queries and guessed keyword queries do not establish evidence.
        At most four fields are read per call; extra valid names are reported
        as skipped. Do not repeat identical sampling to find a named entity;
        query its full text in relevant name/alias fields instead.
        """
        # 模型选择检查字段值，说明需要探索数据；切换状态并要求最终查询有真实值证据。
        if runtime.strategy != "explore":
            if require_explicit_plan:
                return "Blocked: declare an explore plan before inspecting values."
            runtime.strategy = "explore"
            runtime.requires_evidence = True
        names = list(dict.fromkeys(item.strip() for item in columns.split(",") if item.strip()))
        if not names:
            return "Blocked: provide at least one named column."
        try:
            available = {item["name"] for item in db.get_inspector().get_columns(table_name)}
            if not set(names) <= available:
                return "Blocked: inspection columns must exist in the selected table."
            # 单次最多采样四个字段，控制查询与上下文开销；跳过的字段不计入探索证据。
            skipped = names[4:]
            names = names[:4]
            source = table(table_name, *(column(name) for name in names))
            output = []
            for name in names:
                statement = select(source.c[name]).distinct().where(source.c[name].is_not(None))
                compiled = statement.compile(db.engine, compile_kwargs={"literal_binds": True})
                # Fetch bounds prevent huge result payloads; no field profiling
                # or inferred keyword filter is applied to these samples.
                rows = db.execute(str(compiled), max_rows=min(preview_rows, 20))
                rows = [row for row in rows if str(row.get(name, "")).strip()]
                remaining = preview_chars - sum(len(item) for item in output)
                if remaining < 100:
                    break
                rendered = _format_results(rows, max_chars=remaining)
                output.append(f"{table_name}.{name}:\n{rendered}")
                # A header with truncated data is not evidence the model saw.
                # 只有实际展示给模型的非空值才算证据，不能把空结果或截断后的表头算进去。
                if rows and "showing 0 of" not in rendered:
                    runtime.evidence.setdefault(table_name, set()).add(name)
                    runtime.observed_values.update(str(row[name]) for row in rows if str(row[name]) in rendered)
            notice = (
                "\nInspection limited to the first four fields. Skipped (not inspected): "
                + ", ".join(skipped) + "."
                if skipped else ""
            )
            if not runtime.evidence:
                return "No usable inspection values found. Inspect other relevant fields.\n" + "\n".join(output) + notice
            return "\n".join(output) + notice + (
                "\nThese are bounded samples, not all stored values. For a named entity, "
                "now execute a targeted query using its full text in the relevant "
                "name/alias fields. Do not repeat the same inspection because an entity "
                "is missing from this sample. Preserve requested attribute constraints."
            )
        except Exception as exc:
            return f"SQL Error: {exc}"

    def execute_sql(sql: str, purpose: str = "explore") -> str:
        """Execute read-only SQL explicitly marked explore or final.

        Exploration queries can discover metadata or test candidate SQL but
        never become the answer. A final query requires an accepted plan; an
        explore plan also requires actual values from inspect_values and use
        of an inspected field in the final predicate. Only a successful final
        submission completes the question.
        """
        # 首次 SQL 调用决定初始状态：final 可以直接查询，explore 表示试查并要求证据。
        # 已进入探索的请求不会因后续提交 final 而自动免除证据检查。
        if runtime.strategy is None:
            if require_explicit_plan:
                return "Blocked: call plan_query before SQL execution."
            runtime.strategy = "direct" if purpose == "final" else "explore"
            runtime.requires_evidence = purpose == "explore"
        if purpose not in {"explore", "final"}:
            return "Blocked: purpose must be explore or final."
        if runtime.final_sql:
            return "Blocked: a final query has already been submitted."
        adjustments = []
        # SQL 执行前拦截写操作；这是应用层保护，生产环境还应使用数据库只读账号。
        if not _is_read_only(sql):
            runtime.unsafe_sql_attempted = True
            return "Blocked: only SELECT/WITH/SHOW/DESCRIBE/PRAGMA queries are allowed."
        if purpose == "final":
            sql, adjustments = _remove_unrequested_name_expansions(sql, runtime)
        # 用户原词已经实际检索为零行时，可提交同一 SQL，空结果只证明这些条件没有匹配。
        confirmed_empty_search = (
            bool(runtime.empty_search_sql)
            and normalize_sql(sql) == normalize_sql(runtime.empty_search_sql)
        )
        # 判断探索是否足以支持最终查询：WHERE/HAVING 必须引用已观察过的相关字段。
        # 这是字段来源检查，不代表已经验证全部业务语义正确。
        if purpose == "final" and runtime.requires_evidence and not confirmed_empty_search:
            # Ignore literal values when checking that the final predicate uses
            # an observed field. This is provenance validation, not a SQL parser
            # or a replacement for the execution tool's read-only checks.
            identifiers = re.sub(r"'(?:''|[^'])*'", "''", sql)
            identifiers = re.sub(r"--[^\n]*|/\*.*?\*/", "", identifiers, flags=re.S)
            predicate = re.search(r"\b(?:WHERE|HAVING)\b(.*)", identifiers, re.I | re.S)
            grounded = predicate and any(
                re.search(r"\b(?:FROM|JOIN)\s+[\"`\[]?" + re.escape(name) + r"\b", identifiers, re.I)
                and any(re.search(r"\b" + re.escape(field) + r"\b", predicate[1], re.I) for field in fields)
                for name, fields in runtime.evidence.items()
            )
            if not grounded:
                return "Blocked: final purpose search needs inspect_values evidence and a predicate on an inspected field."
        output = run_sql(sql)
        record = runtime.executions.get(normalize_sql(sql))
        if record is not None and record.rows:
            runtime.empty_search_sql = ""
        if (
            purpose == "final" and record is not None
            and not output.startswith(("SQL Error:", "Blocked:", "Empty SQL"))
        ):
            try:
                missing, misplaced = _filter_value_issues(
                    db, sql, runtime.question, not record.rows, runtime.keyword_search_attempted,
                )
            except Exception as exc:
                return f"SQL Error: could not verify filter values: {exc}"
            # 实体名称在别名等其他字段命中时，要求修正字段，防止用共有属性扩大匹配。
            if misplaced:
                return (
                    "Blocked: explicit entity lookup needs correction: "
                    + "; ".join(misplaced)
                    + ". Preserve the full entity text and use the matching field in the "
                    "final predicate. Do not broaden entity lookup with OR on shared "
                    "attributes."
                )
            # 这里判断是否需要补充探索：空结果中的推断等值条件不存在，就检查真实字段值。
            if missing:
                runtime.strategy = "explore"
                runtime.requires_evidence = True
                return (
                    "Blocked: inferred filter values do not exist in the database: "
                    + ", ".join(missing)
                    + ". The plan is now explore. Use inspect_values to check actual "
                    "values and relevant names/descriptions before submitting a corrected "
                    "query. A field's existence does not establish that it encodes the "
                    "requested capability. Do not substitute a broad category for that capability."
                )
        if (
            purpose == "final" and not output.startswith(("SQL Error:", "Blocked:", "Empty SQL"))
            and normalize_sql(sql) in runtime.executions
        ):
            # 最终 SQL 实际执行成功且通过检查后，标记完成，通知模型循环立即结束。
            runtime.final_sql = sql
            if adjustments:
                output += "\nRemoved unrequested name expansions: " + "; ".join(adjustments)
            output += f"\nFinal query accepted:\n{sql}"
        return output

    def search_keywords(table_name: str, columns: str, keyword_groups: str) -> str:
        """Find candidates using separate meaningful terms in real text fields.

        Declare a plan first. columns is 1-4 comma-separated name/alias or
        descriptive fields; extra valid fields are skipped. keyword_groups is
        JSON: [["topic"], ["term", "alternative"]].
        Groups are AND'ed; alternatives within each group and fields are OR'ed.
        Split natural language into meaningful terms yourself; remove filler.
        Keep proper names intact. Generic terms
        are not mandatory literal tokens unless stored values support them.
        Keep numeric filters in final SQL as separate AND constraints.
        Carry forward relevant constraints when the user refines a query.
        Preserve the language of user terms; do not translate Chinese to English
        or invent synonyms before observing that vocabulary in actual values.
        Unverified terms trigger unfiltered value inspection instead of filtering.
        Returns bounded candidates and reusable SQL, never a final submission.
        """
        if runtime.strategy is None:
            if require_explicit_plan:
                return "Blocked: call plan_query before keyword search."
            runtime.strategy = "explore"
            runtime.requires_evidence = True
        if runtime.final_sql:
            return "Blocked: a final query has already been submitted."
        runtime.empty_search_sql = ""
        try:
            names = list(dict.fromkeys(name.strip() for name in columns.split(",") if name.strip()))
            groups = json.loads(keyword_groups) if isinstance(keyword_groups, str) else keyword_groups
            if not names:
                return "Blocked: keyword search needs at least one real field."
            if (
                not isinstance(groups, list) or not 1 <= len(groups) <= 8
                or any(not isinstance(group, list) or not group for group in groups)
                or sum(len(group) for group in groups) > 16
                or any(not isinstance(term, str) or not term.strip() or len(term) > 200
                       for group in groups for term in group)
            ):
                return "Blocked: supply JSON groups containing 1-16 nonempty keyword strings."
            available = {item["name"] for item in db.get_inspector().get_columns(table_name)}
            unknown = [name for name in names if name not in available]
            if any(not re.fullmatch(r"\w+", name) for name in unknown):
                return "Blocked: keyword search fields must exist in the selected table."
            names = [name for name in names if name in available]
            if not names:
                return "Blocked: keyword search needs at least one existing field."
            runtime.keyword_tables.add(table_name)
            runtime.keyword_terms.update(term.strip() for group in groups for term in group)
            skipped = names[4:]
            names = names[:4]
            notice = (
                "\nKeyword search limited to the first four fields. Skipped: " + ", ".join(skipped) + "."
                if skipped else ""
            )
            if unknown:
                notice += "\nIgnored nonexistent fields: " + ", ".join(unknown) + "."
            context = (runtime.search_context or runtime.question).casefold()
            # 检索词须来自问题上下文或已观察的值，避免模型擅自翻译或编造业务词。
            unverified = [term.strip() for group in groups for term in group if not (
                term.strip().casefold() in context
                or any(term.strip().casefold() in value.casefold() for value in runtime.observed_values)
            )]
            # 这里判断是否需要先探索数据：发现未经验证的检索词时，先采样而非直接筛选。
            if unverified:
                runtime.strategy = "explore"
                runtime.requires_evidence = True
                values = inspect_values(table_name, ",".join(names))
                # Recover a literal phrase shared by the user's question and
                # real shown values. This is candidate retrieval, not a final
                # answer or a translation/synonym dictionary.
                matches = [SequenceMatcher(
                    None, runtime.question.casefold(), value.casefold(), autojunk=False,
                ).find_longest_match() for value in runtime.observed_values]
                shared = max(matches, key=lambda item: (item.size, -item.a), default=None)
                if shared and shared.size >= 4:
                    anchor = runtime.question[shared.a:shared.a + shared.size]
                    verified = [
                        [term for term in group if term.strip() not in unverified]
                        for group in groups
                    ]
                    verified = [group for group in verified if group]
                    if not any(anchor in group for group in verified):
                        verified.append([anchor])
                    recovered = search_keywords(table_name, ",".join(names), json.dumps(verified, ensure_ascii=False))
                    return (
                        "No unverified keyword filter was executed. "
                        f"Recovered literal user phrase {anchor!r} from real values; "
                        "performed candidate search automatically.\n"
                        "检索词已按用户原文纠正。若下面已有候选，请直接提交最终 SQL，"
                        "不要重复规划、翻译关键词或重复检索；保留用户的全部筛选条件。\n"
                        + recovered + notice
                    )
                return (
                    "Unverified keywords: " + ", ".join(unverified)
                    + ". No keyword filter was executed. Do not translate or invent search "
                    "vocabulary. Use the user's literal terms or terms supported by these "
                    "actual values, then submit a corrected search or final query.\n"
                    + values + notice
                )
            source = table(table_name, *(column(name) for name in names))
            # 不同关键词组用 AND；同组替代词和不同字段用 OR，兼顾条件组合与名称/别名匹配。
            predicate = and_(*(
                or_(*(source.c[name].contains(term.strip(), autoescape=True)
                      for term in group for name in names))
                for group in groups
            ))
            statement = select(*(source.c[name] for name in names)).where(predicate)
            sql = str(statement.compile(db.engine, compile_kwargs={"literal_binds": True}))
            output = run_sql(sql)
            record = runtime.executions.get(normalize_sql(sql))
            if output.startswith(("SQL Error:", "Blocked:", "Empty SQL")) or record is None:
                return output
            runtime.keyword_search_attempted = True
            # 非空候选也能建立字段证据，但检索结果仍需由模型提交 final 才成为最终答案。
            if record.rows and "showing 0 of" not in output:
                observed = {name for name in names if any(
                    row.get(name) is not None and str(row[name]).strip() for row in record.rows
                )}
                runtime.evidence.setdefault(table_name, set()).update(observed)
                runtime.observed_values.update(
                    str(row[name]) for row in record.rows for name in observed if str(row[name]) in output
                )
            if not record.rows and runtime.strategy == "explore":
                # An executed zero-row search proves absence only for this
                # exact predicate. Samples never prove absence. Keep it eligible
                # for bounded completion only when every term is user-supplied.
                context_questions = re.findall(
                    r"^(?:Turn \d+ user question|Current user question): (.*)$",
                    runtime.search_context, re.M,
                )
                user_text = "\n".join(context_questions or [runtime.question]).casefold()
                if all(term.strip().casefold() in user_text for group in groups for term in group):
                    runtime.empty_search_sql = sql
                return (
                    output + notice + "\nCandidate search SQL (not final):\n" + sql
                    + "\nNo candidates for this exact predicate. 可用此 SQL 提交空结果，"
                    "仅表示所查字段和关键词无匹配，不代表整个数据库没有相关记录。"
                    "若需查其他字段请换字段；不要重复检索或采样。"
                    " Do not repeat the same keyword query.\n"
                    + inspect_values(table_name, ",".join(names))
                )
            return output + notice + "\nCandidate search SQL (not final):\n" + sql + (
                "\n已有候选时，下一步直接调用 execute_sql，purpose='final'；无需再次规划或采样。"
                "\nUse these observed names and aliases to submit a final query. "
                "Preserve numeric filters and inherited constraints; do not replace "
                "separate keywords with an unverified whole-phrase equality."
            )
        except (ValueError, TypeError) as exc:
            return f"Blocked: invalid keyword search arguments: {exc}"
        except Exception as exc:
            return f"SQL Error: {exc}"

    if not require_explicit_plan:
        # Planning stays callable for compatibility, but is no longer a model
        # decision. Tools themselves establish direct/exploration state.
        plan_query._hidden_from_model = True
        execute_sql.__doc__ = (
            "执行只读 SQL。最终答案用 purpose='final'；试查用 purpose='explore'。"
            "无需调用规划工具。已有字段证据时，最终 WHERE 必须使用观察过的字段。"
            "最终查询成功后自动结束。仅在用户要求限制结果数量时加 LIMIT。"
        )
        inspect_values.__doc__ = (
            "按需检查真实字段值。table_name 为真实表名，columns 为逗号分隔的真实字段名。"
            "每次最多读四个字段各20个去重值，用于不清楚字段含义或用途对应内容时。"
            "返回样本不是完整数据；不要重复采样。无需规划，状态由代码处理。"
        )
        search_keywords.__doc__ = (
            "用用户原文中的关键词检索候选，不翻译为英文。table_name 为真实表名，"
            "columns 为逗号分隔的名称、别名等真实字段；keyword_groups 为JSON字符串，"
            "如 [[\"主题\"],[\"关键词\",\"替代词\"]]。组间AND，组内及字段间OR。"
            "忽略口语助词，勿将完整口语当作等值名称；独立条件须在最终SQL中用AND保留。"
            "已有候选后下一步直接execute_sql(..., purpose='final')，无需规划或重复采样。"
        )
    return [execute_sql, plan_query, inspect_values, search_keywords]
