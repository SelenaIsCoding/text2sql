"""Deterministic schema selection for the text-to-SQL pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time

from text2sql.database.connection import Database


def _terms(value: str) -> set[str]:
    """Return useful lowercase search terms from natural language or identifiers."""
    normalized = re.sub(r"[^\w]+", " ", value.lower(), flags=re.UNICODE)
    terms = {part for part in normalized.split() if len(part) > 1}
    for part in list(terms):
        terms.update(piece for piece in part.split("_") if len(piece) > 1)
    return terms


def _character_ngrams(value: str, size: int = 2) -> set[str]:
    """Return compact character n-grams for fuzzy multilingual retrieval."""
    normalized = re.sub(r"[^\w]+", "", value.lower(), flags=re.UNICODE)
    if len(normalized) <= size:
        return {normalized} if normalized else set()
    return {normalized[index : index + size] for index in range(len(normalized) - size + 1)}


class SchemaSelector:
    """Cache database metadata and select a compact, question-relevant subset.

    Selection is intentionally deterministic and dependency-free. It is not a
    hard filter: the SQL agent can still inspect the live catalog when the
    supplied candidates are insufficient.
    """

    def __init__(
        self,
        db: Database,
        max_tables: int = 8,
        cache_ttl: float = 300.0,
        metadata: str | Path | dict | None = None,
        include_values: bool = True,
    ):
        self.db = db
        self.max_tables = max_tables
        self.cache_ttl = cache_ttl
        self.include_values = include_values
        if metadata is None:
            self.metadata = {}
        elif isinstance(metadata, dict):
            self.metadata = metadata
        else:
            with Path(metadata).open(encoding="utf-8") as handle:
                self.metadata = json.load(handle)
        self._schema: dict = {}
        self._profiles: dict = {}
        self._loaded_at = 0.0

    def invalidate(self) -> None:
        self._schema = {}
        self._profiles = {}
        self._loaded_at = 0.0

    def get_schema(self) -> dict:
        now = time.monotonic()
        if not self._schema or now - self._loaded_at >= self.cache_ttl:
            self._schema = self.db.get_schema_summary()
            self._profiles = (
                self.db.get_value_profiles(self._schema) if self.include_values else {}
            )
            self._apply_metadata()
            self._loaded_at = now
        return self._schema

    def _apply_metadata(self) -> None:
        """Merge maintained descriptions and stable values into discovered schema."""
        for table_name, table_metadata in self.metadata.get("tables", {}).items():
            discovered = self._schema.get(table_name)
            if not discovered:
                continue
            if table_metadata.get("description"):
                discovered["comment"] = str(table_metadata["description"])
            configured_columns = table_metadata.get("columns", {})
            for column in discovered.get("columns", []):
                configured = configured_columns.get(column.get("name"), {})
                if configured.get("description"):
                    column["comment"] = str(configured["description"])
                if "values" in configured:
                    self._profiles.setdefault(table_name, {})[column["name"]] = list(
                        configured["values"]
                    )

    def select(self, question: str) -> dict:
        schema = self.get_schema()
        if len(schema) <= self.max_tables:
            return schema

        question_terms = _terms(question)
        question_ngrams = _character_ngrams(question)
        scored: list[tuple[int, str]] = []
        for table_name, metadata in schema.items():
            table_terms = _terms(table_name)
            column_terms: set[str] = set()
            searchable_parts = [table_name, str(metadata.get("comment", ""))]
            for column in metadata.get("columns", []):
                column_name = str(column.get("name", ""))
                column_comment = str(column.get("comment", ""))
                column_terms.update(_terms(column_name))
                column_terms.update(_terms(column_comment))
                searchable_parts.extend((column_name, column_comment))
                searchable_parts.extend(
                    str(value)
                    for value in self._profiles.get(table_name, {}).get(column_name, [])
                )
            comment_terms = _terms(str(metadata.get("comment", "")))
            # Treat every table as one searchable schema document. Character
            # n-grams recover Chinese and other unsegmented wording, while the
            # original token score keeps exact identifier matches dominant.
            fuzzy_overlap = len(
                question_ngrams & _character_ngrams(" ".join(searchable_parts))
            )
            score = (
                5 * len(question_terms & table_terms)
                + 2 * len(question_terms & column_terms)
                + len(question_terms & comment_terms)
                + fuzzy_overlap
            )
            scored.append((score, table_name))

        scored.sort(key=lambda item: (-item[0], item[1]))
        # Reserve a little room for FK neighbors; they are often more useful
        # than the last low-scoring lexical match for multi-table questions.
        direct_limit = max(1, self.max_tables - 2)
        selected_names = [name for _, name in scored[:direct_limit]]

        # Keep directly related tables when space permits so join paths remain visible.
        related: list[str] = []
        for name in selected_names:
            for fk in schema[name].get("foreign_keys", []):
                target = fk.get("referred_table")
                if target in schema and target not in selected_names and target not in related:
                    related.append(target)
        selected_names.extend(related[: max(0, self.max_tables - len(selected_names))])
        if len(selected_names) < self.max_tables:
            for _, name in scored:
                if name not in selected_names:
                    selected_names.append(name)
                if len(selected_names) >= self.max_tables:
                    break
        return {name: schema[name] for name in selected_names}

    def format_for_prompt(self, question: str) -> str:
        return self.format_schema(self.select(question))

    def format_schema(self, selected: dict) -> str:
        """Format an already selected schema without repeating discovery."""
        lines = ["## Candidate schema (deterministically selected)"]
        for table_name, metadata in selected.items():
            table_comment = metadata.get("comment")
            heading = f"Table `{table_name}`"
            if table_comment:
                heading += f" — {table_comment}"
            lines.append(heading)
            pk = set(metadata.get("primary_keys", []))
            for column in metadata.get("columns", []):
                suffix = " PRIMARY KEY" if column.get("name") in pk else ""
                if column.get("comment"):
                    suffix += f" — {column['comment']}"
                lines.append(f"- `{column.get('name')}` {column.get('type')}{suffix}")
                values = self._profiles.get(table_name, {}).get(column.get("name"))
                if values:
                    rendered = ", ".join(repr(value) for value in values)
                    lines.append(f"  Allowed/sample values: {rendered}")
            for fk in metadata.get("foreign_keys", []):
                local = ", ".join(fk.get("constrained_columns", []))
                remote = ", ".join(fk.get("referred_columns", []))
                lines.append(f"- FK ({local}) -> `{fk.get('referred_table')}` ({remote})")
        lines.append(
            "Treat this as a candidate set, not a hard restriction. Inspect the live "
            "catalog with `execute_sql` only when required information is missing."
        )
        return "\n".join(lines)
