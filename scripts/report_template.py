"""Render the Markdown reports in scripts/templates/ from values the scripts compute.

The scripts compute numbers; every sentence a report prints lives in a `.md`
template beside this file. Templates are Jinja2 with block-tag newlines trimmed
(`trim_blocks`, `lstrip_blocks`), so a `{% for %}` or `{% if %}` on its own line
leaves no blank line behind. End a block tag with `+%}` to keep its newline.

In a template:
  {{ x|fmt(",") }}      format(x, ","), any format spec
  {{ span(a, b) }}      "a" when a == b, "a-b" otherwise, "-" when a is None
Missing values raise instead of printing blank (StrictUndefined).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import jinja2

TEMPLATES = Path(__file__).resolve().parent / "templates"


def span(best: Any, worst: Any) -> str:
    """A rank, or a rank range under ties."""
    if best is None:
        return "-"
    return f"{best}" if best == worst else f"{best}-{worst}"


_ENV = jinja2.Environment(
    loader=jinja2.FileSystemLoader(TEMPLATES), undefined=jinja2.StrictUndefined,
    trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True, autoescape=False)
_ENV.filters["fmt"] = lambda value, spec="": format(value, spec)
_ENV.globals["span"] = span


def render(name: str, **values: Any) -> str:
    """Fill scripts/templates/<name> with `values`."""
    return _ENV.get_template(name).render(**values)
