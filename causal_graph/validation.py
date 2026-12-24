"""Stage 2: check each relation against its source, then ask an LLM judge."""
from typing import Callable

from rapidfuzz import fuzz

from . import config, prompts
from .extraction import parse_json


def is_anchored(quote: str, chunk: str, threshold: int = config.FUZZY_THRESHOLD) -> bool:
    """True if the quote really appears in the chunk it comes from."""
    return bool(quote and chunk) and (quote in chunk or fuzz.partial_ratio(quote, chunk) >= threshold)


def read_verdict(answer: str) -> str | None:
    """Return the rejection reason, or None if the relation is valid.

    The verdict is computed here from the judge's three answers, not taken from the LLM.
    """
    data = parse_json(answer)
    if not isinstance(data, dict):
        return "parse_error"
    if data.get("causality_exists") is not True:
        return "causality"
    if data.get("direction") != "source_to_target":
        return "direction"
    if data.get("sign_match") is not True:
        return "sign"
    return None


def validate(
    relations: list[dict],
    chunks: dict[str, str],
    indicators: dict,
    call_llm: Callable[[str], str],
    retrieve: Callable[[dict], str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Return (validated, rejected). `retrieve` can add passages from a reference document."""
    validated, rejected = [], []
    for relation in relations:
        first = relation["evidences"][0]
        if not is_anchored(first["quote"], chunks.get(first["chunk_id"], "")):
            rejected.append({**relation, "rejection_reason": "anchoring"})
            continue
        context = retrieve(relation) if retrieve else "None."
        reason = read_verdict(call_llm(prompts.judge(relation, indicators, context)))
        if reason:
            rejected.append({**relation, "rejection_reason": reason})
        else:
            validated.append(relation)
    return validated, rejected
