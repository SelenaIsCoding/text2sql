# text2sql-framework

一个可嵌入的 Python Text-to-SQL 框架：模型通过只读 SQL 工具探索数据库、检查实际数据、生成查询并执行纠错，最终返回 SQL 和结构化结果。

项目既可以作为 Python SDK 使用，也可以包装成单个 Agent Tool，或通过仓库中的 MCP Server 暴露给其他智能体。

## 主要能力

- 通过 SQLAlchemy 连接 SQLite、PostgreSQL、MySQL、SQL Server 等数据库。
- 原生支持 Anthropic SDK 和 OpenAI SDK；OpenAI 兼容接口可通过 `OPENAI_BASE_URL` 接入。
- 模型通过 SQL 工具发现表、列和外键，通过 `inspect_values` 检查真实字段值。
- 不依赖 semantic 文件或确定性 SQL 模板。
- 在同一个工具循环中探索 Schema、执行 SQL 和修正错误。
- Tool 执行和最终执行均进行只读检查。
- 同时支持单轮查询和多轮会话。
- 多轮会话支持服务端 `session_id` 和无状态 `conversation_context`。
- 支持 JSONL、业务数据库或独立数据库 Trace。
- 支持步骤日志、Token 统计和 Trace 分析。

## 工作流程

```mermaid
flowchart TD
    A[用户调用 ask / chat] --> B[获取请求锁]
    B --> C{是否为 chat}
    C -->|是| D[读取会话并拼接最近 6 轮问题与成功 SQL]
    C -->|否| E[直接使用当前问题]
    D --> F[清空本次工具状态]
    E --> F
    F --> G[代码召回候选 Schema：最多 8 张表]
    G --> H[组装系统 Prompt、问题上下文、Schema 和工具定义]
    H --> I[调用大模型：本轮 1 次]
    I --> J{模型返回什么}
    J -->|工具调用| K[本地依次执行工具：校验并查询数据库]
    J -->|只有文本| L[提示必须提交最终 SQL]
    L --> N{预算是否还有剩余}
    K --> M{最终 SQL 是否已接受}
    M -->|否| O[追加工具结果或错误到消息历史]
    O --> N
    N -->|有| I
    M -->|是| P[组装 SQLResult]
    N -->|轮次耗尽| Q[代码关键词兜底：不调用模型]
    N -->|超时| R[返回超时错误]
    Q -->|成功| P
    Q -->|失败| S[返回错误]
    P --> T[记录 Trace 及步骤日志]
    R --> T
    S --> T
    T --> U[chat 保存本轮历史]
    U --> V[释放请求锁并返回]
```

大模型根据问题、候选 Schema 和工具说明选择直接提交、关键词检索或字段值探索；代码负责流程状态、只读及证据检查。每轮调用大模型一次，同轮可返回多个工具调用，由本地代码依次执行。最终 SQL 被接受后立即结束，不再调用模型总结答案。

模型可调用 `inspect_values`、`search_keywords` 和 `execute_sql` 三个工具；规划状态由代码处理，不暴露规划工具。默认最多 8 轮，可通过 `TEXT2SQL_MAX_ITERATIONS` 调整。SQL 工具返回最多 100 行、约 12,000 字符的预览；最终结果由 `max_rows` 控制。

普通列表、计数及明确字段筛选可以直接使用候选字段执行最终查询；用途、含糊能力或未知取值才需要样例探索。探索范围由模型按需决定。候选 Schema 最多 8 张表，元数据缓存 300 秒，不自动提取字段枚举。字段很多时 CLI 改为逐条展示，避免横向表格挤压。

查询无需先规划。直接提交最终 SQL 会建立直接查询状态；值检查和关键词检索自动建立探索状态。探索需要通过 `inspect_values(table_name, columns)` 或非空的 `search_keywords` 候选取得真实值证据，最终筛选须使用观察过的字段。空值、未展示数据的截断输出、元数据查询和普通试查不算证据。最终必须执行 `execute_sql(sql, purpose="final")`；普通试查显式使用 `purpose="explore"`。接受最终查询后立即结束，文本回复不能绕过检查。样本与流程检查不保证用途理解或关键词覆盖完整。

对于单表最终查询的空结果，流程还会核对字符串等值条件中未由用户明确提供的值。如果某个推断值在对应字段中不存在，最终提交会被拒绝，并强制转为 `explore`，让模型检查实际值及相关名称、描述。该检查只针对当前条件，存在性查询最多返回一行，不做全库字段画像。用户明确指定的不存在值仍可返回空结果；复杂连接、子查询和模糊匹配不在这项等值检查的范围内。

对具体实体查询，流程根据 schema 中 `name`、`alias`、`title` 字段命名检查完整实体文本。如果用户提供的文本不在当前名称字段，却在其他候选名称/别名字段精确命中，会拒绝最终提交并指出匹配字段，即使其他 `OR` 条件已经返回数据。模型应保持完整实体约束，不能用其他记录也具有的属性扩大匹配。最多检查四个替代名称字段，用户明确指定字段时保留该约束；不维护业务词典，也不保证覆盖自定义字段命名或复杂 SQL。

上述名称检查也支持 `LIKE '词'`、`LIKE '%词%'` 等只有首尾 `%` 的字面模式：若当前名称字段不匹配，但别名字段按同一模式匹配，会拒绝提交并给出匹配字段。已经命中的“名称 OR 别名”查询可以直接提交。内部通配符、自定义转义和复杂 SQL 不在检查范围内；部分名称与数值条件的拆分仍由模型根据字段和单位完成。

`inspect_values` 每次最多实际检查四个字段；传入更多字段时，先校验所有字段名，再读取前四个，并说明跳过了哪些字段。跳过的字段不计入证据。采样结果会提醒模型：具体实体可能不在前 20 个样本中，应转为名称/别名的定向查询，而非重复相同采样。重复调用会收到纠正提示并继续到循环上限，总时间限制仍然保留。

自然语言名称可通过 `search_keywords(table_name, columns, keyword_groups)` 拆词检索。模型根据当前问题和历史提取有效词，工具用 SQLAlchemy 生成转义后的子串匹配；`keyword_groups` 为 JSON，如 `[["青松集"], ["诗歌"]]`，组之间用 AND，同组替代词和字段之间用 OR。最多四个字段、八组和十六个词；独立的数值条件在最终 SQL 中作为单独的 AND 条件。专有名称不拆成单字，口语助词及“选集”等泛称不必强制逐字命中。未验证的完整名称等值查询若为空，会要求先做关键词检索；真实全名、明确字段值和编号仍可精确查询。

关键词工具返回候选和 SQL，不能直接作为最终答案；实际展示的非空字段值可作为探索证据，空结果不提供证据。它不会自动实现中文分词算法或维护业务词典，词的拆分和替代词由模型完成。最后的 SQL 仍需保留所有用户约束并显式提交。若用户原词的检索实际返回零行，可以提交该原样 SQL，空结果只证明这些字段和条件无匹配，不要求非空样本证据。模型达到轮次上限仍未提交最终查询时，框架统一启动下面的代码兜底，不直接把普通试查或采样 SQL 提升为答案。

关键词工具传入超过四个有效字段时，同样截取前四个并报告跳过的字段。用户问题、对话上下文或此前实际展示的字段值中均未出现的检索词（例如擅自把中文翻译成英文），不会直接用于筛选，而会先转为真实值检查。探索模式下，如果用户原词没有命中候选，也会返回实际字段样本并提醒更换经过验证的词；空检索本身不算证据，后续展示的非空样本才算证据。此处理帮助模型纠正用词，不保证其用途理解或样本覆盖完整。

当模型无法完成查询时，代码从当前用户原文和原文支持的已尝试关键词中提取候选词，并补充中文二字、三字连续片段，最多 32 个；不调用另一轮模型，不添加业务同义词。优先选择关键词工具使用的候选表，否则使用 SchemaSelector 的首个候选表。兜底检查这张表的全部文本字段，而非仅前四个字段；关键词之间及字段之间采用 OR，代码用 SQLAlchemy 生成完整只读 SQL，以减少整句等值、错误 AND 条件或残缺 SQL 造成的漏选。只在兜底时进行一次词频统计，忽略全表共有的非选择性词；保留完整名称和较长词组用于排序，优先展示较长原词匹配，再按匹配词频排序。查询不加 LIMIT，工具预览截断不会截断最终返回的数据；CLI 默认只展示前 50 行并说明总行数。

兜底返回 SQL、数据及说明，明确结果是扩大检索后的候选，可能包含不相关记录。它只覆盖选定表和保留的字面词，不保证同义表达、跨表业务含义或任意多轮约束的完整召回。带历史上下文的问题也可触发兜底，按当前问题原词检索，不用固定问法判断新主题或追问；返回说明明确提示历史筛选或排序条件可能未保留。触发了非只读 SQL 拦截、数据库不可用或找不到可检索文本字段时仍可返回错误，不能把未执行 SQL 标为成功。

默认生成流程由工具调用自动建立状态，不要求模型进行策略声明或切换。检查值、检索候选后取得真实证据即可提交最终查询；证据要求不会被后续动作清除。每个问题都会清空证据与状态，候选不会自动成为最终答案。系统提示与工具说明保持简短，明确查询可直接提交，模糊用途才探索。

连续对话中，模型根据用户原文保留、替换或移除筛选条件。数值范围依据字段单位和用户提供的说明确定。排名时在当前范围内排除排序字段为空的记录。历史 SQL 仅供参考。

LIMIT 的使用由 prompt 要求模型依据用户意图决定，工具和结果组装保留提交的 LIMIT，不根据问题关键词删除。只读检查、真实值检查和最终执行验证仍由代码完成。Prompt 约束不保证模型始终正确理解多轮条件；相关测试使用模拟模型验证上下文传递、SQL 执行和安全检查，不等同于真实模型理解能力评测。

名称/别名的简单 LIKE 条件也有词面检查：如果搜索词包含至少四个连续的用户原词字符，却添加了用户未提及的前后缀，则恢复为该原词。例如，“诗文选集”不能因采样看见“经典诗文选集”而只筛选“经典诗文选集”。明确提供的修饰词（包括在其它用户轮次中提供的词）保持不变；历史 SQL 本身不算用户要求。此检查不维护“经典”等修饰词词典，不解析复杂通配符，也不能代替完整的用途理解与约束推理。

关键词检索会忽略普通拼写形式但不存在的字段，并报告实际使用的字段；没有有效字段或带 SQL 标点的未知字段仍被拒绝。关键词组同时接受 JSON 字符串和数组。对于未验证的翻译词，如果真实样本与用户当前原文有至少四个连续字符的共同片段，工具可在同一次调用中以该原文片段重新检索候选，保留已经验证的关键词组；否则仍返回真实样本让模型纠正。此恢复不自动提交答案，最终 SQL 仍要保留用户全部约束。提示要求保留原语言，并允许同轮依次规划和检索，以减少重复规划和参数修正的模型调用。

从旧版迁移：`semantics`、`single_call`、`schema_max_tables`、`schema_cache_ttl` 和 `schema_metadata` 参数已移除，CLI 不再接受 `--semantics`。查询不再自动匹配业务规则或 SQL 模板。

## 安装

从源码安装本仓库版本，使用 Python 3.10 或更新版本。

```bash
git clone https://github.com/SelenaIsCoding/text2sql.git
cd text2sql
python -m pip install -e '.[dev,openai]'
python -m pytest -q
```

使用 Anthropic 时，将安装选项改为 `.[dev,anthropic]`。

## 模型配置

Anthropic：

```bash
export ANTHROPIC_API_KEY="your-api-key"
```

```python
engine = TextSQL("sqlite:///business.db", model="anthropic:claude-sonnet-4-6")
```

OpenAI：

```bash
export OPENAI_API_KEY="your-api-key"
```

```python
engine = TextSQL("sqlite:///business.db", model="openai:gpt-4o")
```

OpenAI 兼容接口：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://example.com/v1"
```

```python
engine = TextSQL("sqlite:///business.db", model="openai:your-model-name")
```

运行时参数：

```bash
export TEXT2SQL_REQUEST_TIMEOUT=30
export TEXT2SQL_MAX_ITERATIONS=8
export TEXT2SQL_QUERY_TIMEOUT=120
```

每次模型请求默认超时 30 秒，SDK 不自动重试；模型与工具循环总预算默认 120 秒，并将剩余预算传给模型请求。连续两轮重复调用无进展时追加纠正提示，继续使用剩余轮次；轮次耗尽且无最终结果时统一启动上述代码兜底，触发条件不依赖问题关键词或是否调用过关键词工具；兜底成功返回经过实际执行的 SQL 和候选数据，失败则保留错误及已生成的兜底 SQL。总预算耗尽时仍返回超时错误，不额外执行兜底查询，也不把探索样例作为最终结果。总预算在同步数据库调用之间检查，无法中断已经运行的数据库查询，数据库侧仍需查询超时。

使用 `--step-log-file .text2sql/steps.jsonl` 时，会在每次模型请求开始前写入 `model.request_started`，便于排查尚未结束的请求。

## 单轮查询

```python
from text2sql import TextSQL

engine = TextSQL(
    "sqlite:///business.db",
    model="openai:gpt-4o",
    trace_mode="off",
)

result = engine.ask("按分类统计图书数量", max_rows=100)

if result.success:
    print(result.sql)
    print(result.data)
else:
    print(result.error)
```

`ask()` 始终是单轮、无状态接口。`max_rows` 控制最终返回行数；模型在工具执行阶段只看到由 `preview_rows` 和 `preview_chars` 控制的预览。

## SQLResult

```python
result.question              # 当前原始问题
result.sql                   # 最终验证 SQL
result.data                  # list[dict] 查询结果
result.error                 # 失败信息；成功时为 None
result.commentary            # 框架补充说明
result.success               # 是否成功
result.tool_calls_made       # Tool 调用次数
result.iterations            # 模型调用轮数
result.input_tokens          # 输入 Token
result.output_tokens         # 输出 Token

# chat() 额外填写
result.session_id            # 有状态会话 ID；无状态模式为 None
result.turn_id               # 当前轮 ID
result.resolved_question     # 注入历史后的完整模型输入
result.conversation_context  # 下一轮可使用的 JSON 字符串
```

`result.to_dict()` 会将日期、时间和 `Decimal` 等值转换为 JSON 安全格式。

`result.success=True` 表示 SQL 已成功生成并执行，不等同于已经验证业务答案的语义正确性。

## 多轮会话

多轮调用时，每一轮的 `question` 都是用户当前输入的自然语言。调用方不需要拼接历史问题，也不需要自行改写成完整问题；只需在追问时传回上一轮的 `session_id` 或 `conversation_context`，框架会自动文集历史上下文。

例如，用户依次输入：

```text
查询历史类的图书数量
再加上文学类
按数量倒序
```

调用方应将这三句话依次传给 `chat()` 或 Tool，而不是合并成一条请求。框架会让后续问题继承、替换、追加或移除之前的查询条件。

### 有状态模式

首次调用不传 `session_id`，框架会创建会话：

```python
first = engine.chat("按分类统计图书数量")

second = engine.chat(
    "只看历史类",
    session_id=first.session_id,
)

third = engine.chat(
    "按数量倒序",
    session_id=second.session_id,
)

print(third.sql)
print(third.data)
```

这里的 `session_id` 是会话状态标识，不是自然语言内容的一部分。服务端根据它读取前几轮问题和已经验证的 SQL。

清除会话：

```python
engine.clear_session(first.session_id)
```

默认使用线程安全的 `MemorySessionStore`，状态只存在于当前 Python 进程中，重启后会丢失。可以通过 `session_store=` 注入实现了 `create/get/save/delete` 的持久化 Store。

### 无状态模式

调用方保存并回传 `conversation_context`：

```python
first = engine.chat(
    "按分类统计图书数量",
    conversation_context={"turns": []},
)

second = engine.chat(
    "只看历史类",
    conversation_context=first.conversation_context,
)
```

`conversation_context` 可以是 JSON 字符串、字典或 turn 列表。`session_id` 和 `conversation_context` 不能同时传入。

两种模式的选择：

- 单进程应用、CLI 或持续运行的服务可使用 `session_id`，由服务端保存历史。
- 无状态 HTTP 服务、跨进程调用或不希望服务端保存会话时，可由调用方保存并回传 `conversation_context`。
- 开始新的独立话题时，不要继续复用旧的 `session_id`；可以不传任何上下文字段创建新会话，或传入 `{"turns": []}` 开始新的无状态会话。

上下文默认携带最近 6 轮问题和成功验证的 SQL，不保存查询结果行。当前实现会将历史组织成完整输入交给 SQL Agent，而不是额外调用一个模型生成问题改写。

为避免共享 `ToolRuntime` 和 Trace 状态串扰，同一个 `TextSQL` 实例上的查询目前使用请求锁串行执行。

## 包装成 Agent Tool

```python
query_database = engine.as_tool(
    name="query_database",
    description="使用业务数据库回答数据查询和统计问题",
    max_rows=100,
)
```

```python
# 开启会话
first = query_database("按分类统计图书数量")

# 有状态追问
second = query_database(
    "只看历史类",
    session_id=first["session_id"],
)

# 无状态追问
second = query_database(
    "只看历史类",
    conversation_context=first["conversation_context"],
)
```

如果上层 Agent 收到用户追问“再加上文学类”，一次完整的有状态 Tool 调用类似：

```python
first = query_database(
    question="查询历史类的图书数量",
)

second = query_database(
    question="再加上文学类",
    session_id=first["session_id"],
)
```

`question` 始终是当前轮的自然语言输入。`session_id` 和 `conversation_context` 是 Tool 的控制参数，不应要求用户手动输入。`expected` 等测试字段也不属于 Tool 请求；它们只用于测试代码比较实际返回值。

Tool 签名为：

```python
query_database(
    question: str,
    session_id: str = "",
    conversation_context: str = "",
) -> dict
```

返回值与 `SQLResult.to_dict()` 一致。上层 Agent 必须在追问时复用上一轮 `session_id`，或者保存并回传 `conversation_context`。

## Instructions 和 Metadata

```python
engine = TextSQL(
    "postgresql://user:password@localhost/business",
    instructions="收入均指退款后的净收入。",
    metadata_hint="orders 是订单主表，customer_id 关联 customers.id。",
)
```

- `instructions`：全局约束。
- `metadata_hint`：补充 Schema 说明。

## 大数据库和结果预览

```python
engine = TextSQL(
    "sqlite:///business.db",
    preview_rows=100,
    preview_chars=12_000,
)
```

- `preview_rows`：Tool 输出给模型的最大行数。
- `preview_chars`：Tool 输出给模型的最大字符数。

模型按需查询元数据，搜索候选表并查看小规模样例，避免把完整 Schema 和数据一次性加入上下文。表和字段越多、命名越含糊，工具调用和模型成本通常越高。预览限制仅控制读取和返回的数据量，不保证数据库扫描、排序或聚合的耗时；大表仍需索引及数据库侧查询超时。`metadata_hint` 可以提供数据库主题或元数据目录位置。

## Trace 和步骤日志

默认 `trace_mode="auto"`。没有数据库 Trace sink 时，Trace 写入 `.text2sql/traces.jsonl`。

```python
# 关闭 Trace
engine = TextSQL("sqlite:///business.db", trace_mode="off")

# 指定本地 JSONL
engine = TextSQL(
    "sqlite:///business.db",
    trace_mode="local",
    trace_file="local_traces/queries.jsonl",
)

# 写入当前业务数据库
engine = TextSQL(
    "postgresql://user:password@localhost/business",
    trace_mode="database",
)

# 写入独立数据库
engine = TextSQL(
    "postgresql://user:password@localhost/business",
    trace_database_url="postgresql://user:password@localhost/observability",
)
```

统计与分析：

```python
print(engine.trace_summary())

report = engine.analyze()
report = engine.analyze("local_traces/queries.jsonl")
```

打印或记录流水线步骤：

```python
engine = TextSQL(
    "sqlite:///business.db",
    print_steps=True,
    step_log_file="local_traces/steps.jsonl",
)
```

Trace 和 Step Log 可能包含问题、Schema、SQL 及结果预览，不应提交到 Git。仓库的 `.gitignore` 已忽略默认数据库、密钥配置和 Trace 文件。

## CLI

交互模式自动复用同一个多轮 session：

```bash
text2sql ask "sqlite:///business.db" \
  --model "openai:gpt-4o"
```

单轮查询：

```bash
text2sql query "sqlite:///business.db" "按分类统计图书数量"
```

JSON 输出和步骤日志：

```bash
text2sql query "sqlite:///business.db" "统计图书数量" \
  --json-output \
  --step-log-file "local_traces/steps.jsonl"
```

## MCP Server

独立 MCP 包位于 `mcp/`：

```bash
python -m pip install -e './mcp[openai]'
```

```bash
export TEXT2SQL_DATABASE_URL="sqlite:///business.db"
export TEXT2SQL_MODEL="openai:gpt-4o"
export OPENAI_API_KEY="your-api-key"
export TEXT2SQL_TRACE_MODE="local"

text2sql-mcp
```

MCP 提供：

- `query(question, max_rows=100, session_id="", conversation_context="")`
- `trace_source()`
- `recent_traces(limit=20, failures_only=False)`
- `trace_summary(limit=100)`

`query` 的两种多轮模式与 Python Tool 一致。完整配置见 `mcp/README.md`。

## 数据库连接

```python
TextSQL("sqlite:///business.db")
TextSQL("postgresql://user:password@localhost/database")
TextSQL("mysql+pymysql://user:password@localhost/database")
TextSQL(
    "mssql+pyodbc://user:password@server/database"
    "?driver=ODBC+Driver+17+for+SQL+Server"
)
```

需要自行安装对应的 SQLAlchemy 数据库驱动。

## 安全边界

框架会：

- 仅接受以 `SELECT`、`WITH`、`EXPLAIN`、`SHOW`、`DESCRIBE` 或只读 `PRAGMA` 开始的 SQL。
- 拦截 SQL 中出现的常见 DDL、DML 和多语句写操作。
- 在 Tool 执行和最终执行前分别校验。
- 限制模型可见的查询结果预览。
- 不在多轮上下文中保存结果数据行。

生产环境仍然必须使用数据库只读账号。字符串级 SQL 检查不能替代数据库权限、网络隔离、查询超时和资源限制。

不要把 API Key、数据库密码、生产数据库、Trace 或真实业务数据提交到仓库。

## 项目结构

```text
text2sql/
├── core.py              # TextSQL 公共 API 和 Tool 包装
├── cli.py               # 命令行接口
├── agent/               # Provider loop、SQL Tool、runtime 和 transcript
├── conversation/        # 多轮模型、上下文和 SessionStore
├── database/            # 连接、方言、Schema 和字段画像
├── observability/       # Trace、分析和步骤日志
├── pipeline/            # 查询编排、业务语义、示例和结果
└── skills/              # 可安装的 Text2SQL 改进 skill

mcp/                     # 独立 MCP Server 包
tests/                   # 单元、集成、并发和安全测试
```

## 测试

```bash
# 完整回归
pytest -q

# 多轮测试
pytest tests/test_conversation.py tests/test_multiturn.py -q
```

多轮测试使用模拟模型响应和临时 SQLite 数据库，无需 API Key 或本地业务数据库。MCP 测试在缺少可选运行时依赖时自动跳过。

## 当前限制

- 默认 SessionStore 是进程内存，不支持跨进程或服务重启恢复。
- 同一个 `TextSQL` 实例目前串行执行查询。
- 多轮上下文采用最近 6 轮历史拼接，没有独立的结构化语义改写模型。
- 只读检查是应用层保护，生产环境必须配合数据库只读权限。

## License

MIT
