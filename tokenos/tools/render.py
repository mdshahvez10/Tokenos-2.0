"""Tool-schema rendering for the LLM.

raw     : exactly what the MCP server lists (the baseline sends this).
full    : same description, JSON Schema with generator noise removed (`title` metadata).
          No information the model needs is lost.
compact : first sentence of the description + the cleaned schema. Used only when a
          tool would not otherwise fit the tool-schema budget.
"""

from __future__ import annotations

import re
from typing import Any

from tokenos.models import ToolSpec

_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def clean_schema(node: Any) -> Any:
    """Drop schema-level `title` metadata, keeping parameters that happen to be named "title"."""
    if isinstance(node, list):
        return [clean_schema(v) for v in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title":
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: clean_schema(sub) for name, sub in value.items()}
        else:
            out[key] = clean_schema(value)
    return out


def first_sentence(text: str) -> str:
    parts = _SENTENCE_END.split(text.strip(), maxsplit=1)
    return parts[0] if parts else text


def render(tool: ToolSpec, level: str) -> ToolSpec:
    if level == "raw":
        return tool.model_copy(update={"render": "raw"})
    description = tool.description if level == "full" else first_sentence(tool.description)
    return tool.model_copy(
        update={"description": description, "input_schema": clean_schema(tool.input_schema), "render": level}
    )
