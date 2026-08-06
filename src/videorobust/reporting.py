"""Persist experiment results as CSV and Markdown tables."""

from __future__ import annotations

import csv
from pathlib import Path


def write_csv(path: str | Path, rows: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return path
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def markdown_table(rows: list[dict], columns: list[str] | None = None) -> str:
    """Render dict rows as a GitHub-flavoured Markdown table."""
    if not rows:
        return "_no rows_"
    columns = columns or list(rows[0].keys())
    header = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    body = [
        "| " + " | ".join(str(r.get(c, "")) for c in columns) + " |" for r in rows
    ]
    return "\n".join([header, sep, *body])


def write_summary_markdown(
    path: str | Path,
    summary: list[dict],
    *,
    title: str = "Robustness summary",
    clean_accuracy: float | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"## {title}", ""]
    if clean_accuracy is not None:
        lines += [f"Clean accuracy: **{clean_accuracy:.2%}**", ""]
    lines.append(markdown_table(summary))
    lines.append("")
    path.write_text("\n".join(lines))
    return path
