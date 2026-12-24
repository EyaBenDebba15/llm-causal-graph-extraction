"""Stage 1: extract signed causal relations with three chained prompts per chunk."""
import json
import re
from collections import defaultdict
from typing import Callable

from rapidfuzz import fuzz, process

from . import config, prompts
from .indicators import describe

DIRECTIONS = {"increases", "decreases", "influences"}


def parse_json(text: str):
    """Return the JSON object or list found in an LLM answer, or None."""
    match = re.search(r"(\[.*\]|\{.*\})", text or "", re.DOTALL)
    try:
        return json.loads(match.group(1)) if match else None
    except json.JSONDecodeError:
        return None


def _items(text: str, key: str) -> list:
    data = parse_json(text)
    if isinstance(data, dict):
        data = data.get(key, [])
    return data if isinstance(data, list) else []


def normalize_name(name: str, known: list[str], threshold: int = config.FUZZY_THRESHOLD) -> str | None:
    """Map a name written by the LLM to a known indicator, or None."""
    if name in known:
        return name
    match = process.extractOne(name, known, scorer=fuzz.token_sort_ratio)
    return match[0] if match and match[1] >= threshold else None


def extract_from_chunk(chunk_id: str, text: str, indicators: dict, call_llm: Callable[[str], str]) -> list[dict]:
    known = list(indicators)

    # Prompt 1: which indicators does the chunk mention?
    catalogue = "\n".join(describe(n, indicators) for n in known)
    detected = [n for n in _items(call_llm(prompts.detection(text, catalogue)), "indicators") if n in known]
    if not detected:
        return []

    # Prompt 2: which causal relations link them, with a supporting quote?
    relations = []
    answer = call_llm(prompts.extraction(text, "\n".join(f"- {n}" for n in detected)))
    for item in _items(answer, "relations"):
        if not isinstance(item, dict) or not {"source", "target"} <= item.keys():
            continue
        source = normalize_name(str(item["source"]).strip(), known)
        target = normalize_name(str(item["target"]).strip(), known)
        if source is None or target is None or source == target:
            continue
        direction = str(item.get("direction", "")).strip().lower()
        relation = {
            "source": source,
            "target": target,
            "direction": direction if direction in DIRECTIONS else "influences",
            "evidence": str(item.get("evidence", "")).strip(),
            "chunk_id": chunk_id,
        }

        # Prompt 3: is the effect favourable (+) or unfavourable (-)?
        polarity = parse_json(call_llm(prompts.polarity(relation, indicators)))
        sign = str(polarity.get("sign", "+")).strip() if isinstance(polarity, dict) else "+"
        relation["sign"] = sign if sign in ("+", "-") else "+"
        relations.append(relation)
    return relations


def deduplicate(relations: list[dict]) -> list[dict]:
    """Merge identical (source, target, sign) relations and keep every quote."""
    groups = defaultdict(list)
    for r in relations:
        groups[r["source"], r["target"], r["sign"]].append(r)
    merged = []
    for (source, target, sign), group in groups.items():
        explicit = [r["direction"] for r in group if r["direction"] != "influences"]
        merged.append({
            "source": source,
            "target": target,
            "sign": sign,
            "direction": explicit[0] if explicit else "influences",
            "count": len(group),
            "evidences": [{"chunk_id": r["chunk_id"], "quote": r["evidence"]} for r in group],
        })
    return sorted(merged, key=lambda r: -r["count"])


def extract(chunks: dict[str, str], indicators: dict, call_llm: Callable[[str], str]) -> list[dict]:
    raw = [r for cid, text in chunks.items() for r in extract_from_chunk(cid, text, indicators, call_llm)]
    return deduplicate(raw)
