"""Deterministic keyword retrieval when the model cannot finish a query."""

from __future__ import annotations

import re

from sqlalchemy import String, case, column, func, literal, or_, select, table

from text2sql.agent.runtime import ToolRuntime
from text2sql.agent.tools import _is_read_only, make_tools
from text2sql.database.connection import Database
from text2sql.pipeline.result import normalize_sql


MAX_TERMS = 32


def literal_terms(question: str, attempted: set[str]) -> list[str]:
    """Extract literal Chinese spans and ASCII tokens without business synonyms."""
    terms = sorted((term for term in attempted if term.casefold() in question.casefold()),
                   key=lambda term: (-len(term), term))
    spans = re.findall(r"[\u3400-\u9fff]+|[a-zA-Z0-9_]+", question[:256])
    terms.extend(span for span in spans if len(span) >= 2)
    # Keep short literal fragments of compound search terms.
    # Never split ASCII tokens into single characters.
    for size in (2, 3):
        for span in spans:
            if re.fullmatch(r"[\u3400-\u9fff]+", span):
                terms.extend(span[index:index + size] for index in range(len(span) - size + 1))
    return list(dict.fromkeys(terms))[:MAX_TERMS]


def complete_keyword_fallback(db: Database, runtime: ToolRuntime, schema: dict) -> str | None:
    """Execute generated recall-oriented SQL, never a model's broken statement.

    Search every text field of one candidate table. Terms and fields use OR;
    terms present in every row are suppressed as nonselective. This
    is candidate retrieval, not a guarantee of semantic relevance or coverage.
    Contextual recovery still returns candidates; inherited constraints are not inferred.
    """
    if runtime.final_sql:
        return None
    if runtime.unsafe_sql_attempted:
        runtime.fallback_commentary = "兜底未执行：本轮触发了非只读 SQL 拦截。"
        return None
    if not schema:
        runtime.fallback_commentary = "兜底未执行：没有可用的候选表。"
        return None
    candidates = [name for name in schema if name in runtime.keyword_tables] or list(schema)
    name = candidates[0]
    columns = db.get_inspector().get_columns(name)
    text_names = [item["name"] for item in columns if isinstance(item["type"], String)]
    if not text_names:
        runtime.fallback_commentary = "兜底未执行：候选表没有可检索的文本字段。"
        return None
    source = table(name, *(column(item["name"]) for item in columns))
    def compile_sql(statement) -> str:
        return str(statement.compile(db.engine, compile_kwargs={"literal_binds": True}))

    run_sql = make_tools(db, runtime=runtime)[0]

    terms = literal_terms(runtime.question, runtime.keyword_terms)
    if not terms:
        # Even short or punctuation-only input gets an executed literal lookup
        # and an explicit empty-result explanation rather than a silent skip.
        terms = [runtime.question[:256].strip()] if runtime.question.strip() else []
    if not terms:
        runtime.fallback_commentary = "兜底未执行：用户问题为空。"
        return None
    predicates = [or_(*(source.c[field].contains(term, autoescape=True)
                       for field in text_names)).self_group() for term in terms]
    # One aggregate query, only on fallback. Frequency is measured against
    # all rows, rather than inferred from the first twenty sampled values.
    stats_sql = compile_sql(select(func.count().label("total"), *(
        func.sum(case((predicate, 1), else_=0)).label(f"hits_{index}")
        for index, predicate in enumerate(predicates)
    )).select_from(source))
    if not _is_read_only(stats_sql):
        return None
    stats = db.execute(stats_sql)[0]
    total = stats["total"]
    selected = [index for index in range(len(terms))
                if 0 < (stats[f"hits_{index}"] or 0) < total]
    if not selected:
        selected = [index for index, term in enumerate(terms)
                    if stats[f"hits_{index}"] and any(
                        keyword.startswith(term) and keyword in runtime.question
                        for keyword in runtime.keyword_terms
                    )]
    if not selected and not runtime.keyword_terms:
        selected = [index for index in range(len(terms)) if stats[f"hits_{index}"]]
    if not selected:
        selected = [index for index in range(len(terms)) if not stats[f"hits_{index}"]]
    # When all words are generic, retain the least common literal term.
    if not selected:
        selected = [min(range(len(terms)), key=lambda index: stats[f"hits_{index}"] or 0)]
    # Keep longer phrases for ranking even when shorter terms cover retrieval.
    scoring_indices = list(selected)
    # Longer phrases covered by an existing shorter literal add no recall.
    selected = [index for index in selected if not any(
        other != index and terms[other] in terms[index] for other in selected
    )]
    retrieval_terms = [terms[index] for index in selected]
    # Prefer compact identifiers and numeric attributes for readable output.
    display = []
    for pattern in (r"(?:name|alias|title)$", r"(?:^|_)(?:value|unit|amount|cost|price)$", r"code$"):
        display.extend(item["name"] for item in columns if re.search(pattern, item["name"], re.I)
                       and item["name"] not in display)
    display = display[:8] or text_names[:4]
    # Concatenate once in a CTE to keep the final SQL readable even for
    # wide schemas. Delimiters prevent matching across column boundaries.
    search_text = func.coalesce(source.c[text_names[0]], "")
    for field in text_names[1:]:
        search_text = search_text.concat(literal("\n")).concat(func.coalesce(source.c[field], ""))
    search_label = "_text2sql_search_text"
    while search_label in source.c:
        search_label += "_"
    cte_name = "fallback_candidates" if name != "fallback_candidates" else "fallback_candidates_"
    searchable = select(*(source.c[field] for field in display), search_text.label(search_label)).cte(cte_name)
    matches = [searchable.c[search_label].contains(term, autoescape=True) for term in retrieval_terms]
    predicate = or_(*matches)
    # Full literal names and longer phrases outrank generic fragments, even
    # when the latter occur in many fields. Retain every retrieved candidate.
    scoring_indices.sort(key=lambda index: -len(terms[index]))
    scoring_matches = [searchable.c[search_label].contains(terms[index], autoescape=True)
                       for index in scoring_indices]
    specificity = case(*((match, len(terms[index])) for index, match in zip(scoring_indices, scoring_matches)), else_=0)
    score = sum(case((match, 1.0 / max(1, stats[f"hits_{index}"] or 0)), else_=0)
                for index, match in zip(scoring_indices, scoring_matches))
    sql = compile_sql(select(*(searchable.c[field] for field in display)).where(predicate).order_by(
        specificity.desc(), score.desc(),
    ))

    runtime.fallback_sql = sql
    output = run_sql(sql)
    if output.startswith(("SQL Error:", "Blocked:", "Empty SQL")):
        runtime.fallback_commentary = "兜底查询失败：" + output
        return None
    if normalize_sql(sql) not in runtime.executions:
        runtime.fallback_commentary = "兜底查询未取得执行记录。"
        return None
    runtime.final_sql = sql
    runtime.fallback_commentary = (
        "模型未完成查询，已使用代码生成的兜底 SQL。"
        "关键词和文本字段按 OR 扩大检索，结果为候选，可能含不相关记录；未添加 LIMIT。"
    )
    if not runtime.executions[normalize_sql(sql)].rows:
        runtime.fallback_commentary += " 本次字面检索未找到匹配候选。"
    if runtime.search_context and runtime.search_context != runtime.question:
        runtime.fallback_commentary += " 本轮候选仅按当前问题原词检索，未保证保留历史筛选或排序条件。"
    return output + "\n" + runtime.fallback_commentary + "\nFinal query accepted:\n" + sql
