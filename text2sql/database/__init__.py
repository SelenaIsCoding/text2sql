"""Database connections, dialect guidance, and schema discovery."""

from text2sql.database.connection import Database
from text2sql.database.dialects import get_dialect_guide
from text2sql.database.schema import SchemaSelector

__all__ = ["Database", "SchemaSelector", "get_dialect_guide"]
