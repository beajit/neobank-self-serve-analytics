"""Loads the semantic layer (table docs + governed metrics) shipped with the package."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

import yaml


@dataclass(frozen=True)
class Document:
    """A retrievable chunk of the semantic layer."""

    doc_id: str
    kind: str  # table | metric | glossary
    text: str


@lru_cache(maxsize=1)
def load_semantic_layer() -> dict[str, Any]:
    pkg = resources.files("nbagent") / "semantic_layer"
    tables = yaml.safe_load((pkg / "tables.yaml").read_text(encoding="utf-8"))
    metrics = yaml.safe_load((pkg / "metrics.yaml").read_text(encoding="utf-8"))
    return {
        "data_window": tables["data_window"],
        "tables": tables["tables"],
        "metrics": metrics["metrics"],
        "glossary": metrics["glossary"],
    }


def allowed_tables() -> set[str]:
    return set(load_semantic_layer()["tables"])


def get_metric(name: str) -> dict[str, Any] | None:
    for m in load_semantic_layer()["metrics"]:
        if m["name"] == name:
            return m
    return None


def schema_prompt() -> str:
    """Compact schema description that is always included in the prompt."""
    layer = load_semantic_layer()
    lines = [f"Data window: {layer['data_window']}", ""]
    for table, spec in layer["tables"].items():
        lines.append(f"TABLE {table} (grain: {spec['grain']}) - {spec['description'].strip()}")
        for col, desc in spec["columns"].items():
            lines.append(f"  - {col}: {desc}")
        lines.append("")
    return "\n".join(lines).strip()


def documents() -> list[Document]:
    layer = load_semantic_layer()
    docs: list[Document] = []
    for m in layer["metrics"]:
        synonyms = ", ".join(m.get("synonyms", []))
        text = (
            f"METRIC {m['name']} ({m['label']}). Synonyms: {synonyms}.\n"
            f"Definition: {m['description'].strip()}\nReference SQL:\n{m['sql'].strip()}"
        )
        docs.append(Document(f"metric:{m['name']}", "metric", text))
    for g in layer["glossary"]:
        docs.append(
            Document(
                f"glossary:{g['term']}", "glossary", f"GLOSSARY {g['term']}: {g['definition']}"
            )
        )
    for table, spec in layer["tables"].items():
        cols = "; ".join(f"{c}: {d}" for c, d in spec["columns"].items())
        docs.append(
            Document(
                f"table:{table}",
                "table",
                f"TABLE {table}: {spec['description'].strip()} Columns: {cols}",
            )
        )
    return docs
