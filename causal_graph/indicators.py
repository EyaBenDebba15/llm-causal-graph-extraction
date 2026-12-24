"""Indicator catalogue: name, label, category, definition and desired trend (+ or -)."""
from pathlib import Path

import pandas as pd


def load_indicators(path: Path) -> dict[str, dict]:
    df = pd.read_csv(path, dtype=str).fillna("")
    return {row["indicator"].strip(): row.drop("indicator").str.strip().to_dict() for _, row in df.iterrows()}


def describe(name: str, indicators: dict[str, dict]) -> str:
    info = indicators[name]
    trend = f" | Desired trend: {info['trend']}" if info["trend"] in ("+", "-") else ""
    return f"- {name} ({info['label']}) | Category: {info['category']} | Definition: {info['definition']}{trend}"
