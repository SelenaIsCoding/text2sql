"""Database connection wrapper using SQLAlchemy."""

from __future__ import annotations

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine, Inspector


class Database:
    """Thin wrapper around a SQLAlchemy engine."""

    def __init__(self, connection_string: str):
        self.connection_string = connection_string
        self.engine: Engine = create_engine(connection_string)

    def execute(
        self,
        sql: str,
        params: dict | None = None,
        max_rows: int | None = None,
    ) -> list[dict]:
        """Execute SQL and return rows as list of dicts."""
        if max_rows is not None and max_rows < 0:
            raise ValueError("max_rows must be zero or greater")
        with self.engine.connect() as conn:
            result = conn.execute(text(sql), params or {})
            if result.returns_rows:
                columns = list(result.keys())
                rows = result.fetchall() if max_rows is None else result.fetchmany(max_rows)
                return [dict(zip(columns, row)) for row in rows]
            return []

    def get_inspector(self) -> Inspector:
        """Return a SQLAlchemy Inspector for schema introspection."""
        return inspect(self.engine)

    @property
    def dialect(self) -> str:
        """Return the database dialect name (e.g. 'sqlite', 'postgresql')."""
        return self.engine.dialect.name

    def test_connection(self) -> bool:
        """Verify the connection works."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def get_schema_summary(self) -> dict:
        """Return structured schema summary using SQLAlchemy Inspector.

        Returns a dict of tables, each with columns (name, type, nullable,
        comment/description), primary keys, and foreign keys.
        """
        inspector = self.get_inspector()
        schema = {}

        for table_name in inspector.get_table_names():
            columns = []
            for col in inspector.get_columns(table_name):
                columns.append({
                    "name": col["name"],
                    "type": str(col["type"]),
                    "nullable": col.get("nullable", True),
                    "comment": col.get("comment") or "",
                })

            pk = inspector.get_pk_constraint(table_name)
            pk_columns = pk.get("constrained_columns", []) if pk else []

            fks = []
            for fk in inspector.get_foreign_keys(table_name):
                fks.append({
                    "constrained_columns": fk.get("constrained_columns", []),
                    "referred_table": fk.get("referred_table", ""),
                    "referred_columns": fk.get("referred_columns", []),
                })

            table_comment = ""
            try:
                tc = inspector.get_table_comment(table_name)
                table_comment = tc.get("text") or "" if tc else ""
            except (NotImplementedError, Exception):
                pass

            schema[table_name] = {
                "columns": columns,
                "primary_keys": pk_columns,
                "foreign_keys": fks,
                "comment": table_comment,
            }

        return schema

    def get_value_profiles(
        self, schema: dict, max_distinct: int = 20
    ) -> dict[str, dict[str, list]]:
        """Return values for low-cardinality columns using quoted identifiers."""
        preparer = self.engine.dialect.identifier_preparer
        profiles: dict[str, dict[str, list]] = {}
        with self.engine.connect() as conn:
            for table_name, metadata in schema.items():
                columns = [column["name"] for column in metadata.get("columns", [])]
                if not columns:
                    continue
                table_sql = preparer.quote(table_name)
                counts_sql = ", ".join(
                    f"COUNT(DISTINCT {preparer.quote(column)}) AS {preparer.quote('c' + str(i))}"
                    for i, column in enumerate(columns)
                )
                try:
                    row = conn.execute(text(f"SELECT {counts_sql} FROM {table_sql}")).first()
                except Exception:
                    continue
                table_profiles = {}
                for index, column in enumerate(columns):
                    count = row[index] if row is not None else None
                    if count is None or count > max_distinct:
                        continue
                    column_sql = preparer.quote(column)
                    try:
                        values = conn.execute(
                            text(
                                f"SELECT {column_sql}, COUNT(*) AS n FROM {table_sql} "
                                f"WHERE {column_sql} IS NOT NULL AND {column_sql} <> '' "
                                f"GROUP BY {column_sql} ORDER BY n DESC LIMIT {max_distinct}"
                            )
                        ).fetchall()
                    except Exception:
                        continue
                    table_profiles[column] = [value[0] for value in values]
                if table_profiles:
                    profiles[table_name] = table_profiles
        return profiles
