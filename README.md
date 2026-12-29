# Text2SQL Framework

用自然语言查询关系型数据库，拿到可检查的 SQL 和查询结果。可以在终端直接提问，也可以通过 Python API 或 MCP 接入应用。

例如，先问「文学类有哪些图书？」，再追问「其中低于 30 元的有哪些？」。框架会把上一轮问题和 SQL 提供给模型，帮助它保留分类条件。使用下方示例数据，第二轮应只返回《短诗选》。

## 快速上手

需要 Python 3.10 或更高版本。以下命令在项目根目录执行，适用于 macOS 和 Linux。建库步骤只使用 Python 标准库，提问时会调用模型 API，可能产生费用。

### 1. 安装并配置模型

以下示例使用 OpenAI。请将 `OPENAI_API_KEY` 设置为当前终端的环境变量，勿将密钥写入代码或提交到仓库。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[openai]'
```

使用 OpenAI 兼容服务时，设置 `OPENAI_BASE_URL`，并将下文的 `openai:gpt-4o` 换成服务支持的 `openai:模型名`。模型需要支持工具调用。

使用 Anthropic 时，安装 `python -m pip install -e '.[anthropic]'`，设置 `ANTHROPIC_API_KEY`，将模型改为 `anthropic:claude-sonnet-4-6`。这也是省略模型参数时的默认值。

### 2. 创建示例数据库

以下脚本在当前目录创建 `demo.db`，写入三本虚构图书。已有同名文件时会停止，之后可直接复用已创建的示例库。

```bash
python - <<'PY'
import sqlite3
from pathlib import Path

path = Path("demo.db")
if path.exists():
    raise SystemExit("demo.db 已存在，跳过建库")

with sqlite3.connect(path) as db:
    db.execute("CREATE TABLE books (title TEXT, genre TEXT, price REAL)")
    db.executemany("INSERT INTO books VALUES (?, ?, ?)", [
        ("短诗选", "文学", 24.0),
        ("山间随笔", "文学", 36.0),
        ("星空入门", "科普", 18.0),
    ])
PY
```

### 3. 在终端提问

单次查询会打印 SQL 和结果。需要 JSON 时，在命令末尾加上 `--json-output`。

```bash
text2sql query sqlite:///demo.db "按分类统计图书数量" --model openai:gpt-4o
```

可用下面的结果核对统计口径。模型生成的列名和行顺序可能不同。

| 分类 | 图书数量 |
| --- | ---: |
| 文学 | 2 |
| 科普 | 1 |

连续追问使用交互模式。

```bash
text2sql ask sqlite:///demo.db --model openai:gpt-4o
```

```text
Q: 文学类有哪些图书？
Q: 其中低于 30 元的有哪些？
Q: quit
```

第二轮对应的 SQL 可以写成这样。

```sql
SELECT title, price
FROM books
WHERE genre = '文学' AND price < 30;
```

## 在 Python 中使用

用 `ask()` 发起独立查询。用 `chat()` 开始会话，并在追问时传回 `session_id`。默认会话保存在当前引擎的内存中。

```python
from text2sql import TextSQL

engine = TextSQL("sqlite:///demo.db", model="openai:gpt-4o", trace_mode="off")

summary = engine.ask("按分类统计图书数量", max_rows=10)
print(summary.to_dict())

first = engine.chat("文学类有哪些图书？")
if not first.success:
    raise RuntimeError(first.error or "未生成 SQL")

result = engine.chat("其中低于 30 元的有哪些？", session_id=first.session_id)
if result.success:
    print(result.sql)
    print(result.data)
    if result.commentary:
        print(result.commentary)
else:
    print(result.error)
```

`max_rows` 限制最终返回的行数。模型在探索时能看到的内容由 `preview_rows` 和 `preview_chars` 单独控制。跨进程传递对话时，可使用 [无状态会话](docs/README.md#无状态模式)。

## 查询如何执行

1. **选择表结构**。框架通过 SQLAlchemy 读取数据库元数据，挑选与问题相关的表和字段。
2. **按需检查取值**。条件明确时，模型可以直接提交 SQL。名称或字段含义不明确时，可以用 `inspect_values` 查看样本，或用 `search_keywords` 查找候选。
3. **校验并执行**。框架检查 SQL 的只读性和部分筛选条件，将执行错误反馈给模型，并返回最终 SQL、数据和说明。

如果模型耗尽轮次仍未完成查询，框架可能改用关键词检索。此时请查看 `commentary`。候选记录可能包含无关项，也可能遗漏追问中的筛选条件。`success` 表示有 SQL 且未报告错误，仍需核对查询含义。

## 接入自己的数据库

将示例中的 SQLite 地址替换为 SQLAlchemy 连接串，并安装对应驱动。例如，PostgreSQL 可使用 `psycopg`，MySQL 可使用 `pymysql`。建议从环境变量读取连接串。

```python
import os
from text2sql import TextSQL

engine = TextSQL(
    os.environ["TEXT2SQL_DATABASE_URL"],
    model="openai:gpt-4o",
    trace_mode="off",
)
```

- **数据库权限**。使用只读账号，只开放允许查询的表或视图，并在数据库端配置超时和资源限制。框架的 SQL 检查无法覆盖所有方言和函数的副作用。
- **模型可见内容**。问题、表结构、字段样本和查询预览可能发送给模型服务。接入前请确认数据允许传输。
- **日志**。CLI 和默认配置的 Python 引擎会将查询追踪记录写入 `.text2sql/traces.jsonl`。Python 示例通过 `trace_mode="off"` 关闭追踪。单独启用的步骤日志也可能含有敏感信息。

## 开发与测试

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

测试使用模拟模型响应和临时数据库，无需真实 API 密钥。缺少可选 MCP 运行时时，相关测试会跳过。

| 进一步阅读 | 内容 |
| --- | --- |
| [使用指南](docs/README.md) | 查询流程、模型配置、Agent 工具、会话与日志 |
| [MCP Server](mcp/README.md) | 安装独立服务并连接 MCP 客户端 |
| [安全分析](docs/security-analysis.md) | SQL 校验的适用范围和风险 |
| [测试说明](tests/README.md) | 多轮对话与 MCP 测试命令 |

## 许可与致谢

本项目基于 Cooper Penniman 的 [text2sql-framework](https://github.com/Text2SqlAgent/text2sql-framework) 开发，沿用 [MIT 许可证](LICENSE)。MCP 子项目的许可见 [mcp/LICENSE](mcp/LICENSE)。
