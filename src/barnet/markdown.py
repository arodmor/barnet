"""Markdown output shared by reports: tables of results."""

import pandas as pd


def markdown_table(frame: pd.DataFrame) -> list[str]:
    """Return ``frame`` as the lines of a markdown table (missing cells as an em dash)."""
    if frame.empty:
        return ["(no rows)"]
    header = [str(c) for c in frame.columns]
    cells = [["—" if pd.isna(v) else str(v) for v in row] for row in frame.itertuples(index=False)]
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(row) + " |" for row in cells),
    ]
