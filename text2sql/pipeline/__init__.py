"""Text-to-SQL orchestration and results."""

from text2sql.pipeline.generate import SQLGenerator
from text2sql.pipeline.result import SQLResult

__all__ = [
    "SQLGenerator",
    "SQLResult",
]
