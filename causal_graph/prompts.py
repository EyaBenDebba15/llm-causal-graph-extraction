"""Prompts for extraction (three steps) and for the judge."""

DETECTION = """You are an expert in Facility Management (FM).

Below is a text chunk from a French FM corpus, followed by a list of FM indicators.
Identify which indicators from the list are explicitly mentioned in the chunk.

RULES
1. The corpus is in French, but indicator names appear in English, exactly as in the list.
2. Return only indicators whose exact English name appears in the chunk.

=== INDICATORS LIST ===
{catalogue}

=== CHUNK TO ANALYSE ===
{chunk}

Output ONLY this JSON, with an empty list if none is found:
{{"indicators": ["indicator_name_1", "indicator_name_2"]}}"""


EXTRACTION = """You are an expert in Facility Management (FM) causal analysis.

Below is a French FM text chunk and the FM indicators detected in it.
Extract the EXPLICIT causal relations between these indicators.

RULES
1. A relation is valid ONLY if a sentence of the chunk states it. No inference.
2. Each paragraph describes one metric. "il" refers to that paragraph's metric.
3. Distinguish active and passive forms:
   - "X influence Y"               -> source=X, target=Y
   - "X est influencé par Y"       -> source=Y, target=X
   - "il influence Y" (metric X)   -> source=X, target=Y
   - "il est influencé par Y" (X)  -> source=Y, target=X
4. direction follows the text:
   - "augmente", "accroît", "renforce" and synonyms       -> "increases"
   - "diminue", "réduit", "freine" and synonyms           -> "decreases"
   - "influence", "impacte", "affecte" and synonyms       -> "influences"
5. evidence is an exact quote from the chunk, one sentence at most.
6. source and target must be exact names from the detected indicators.
7. Cost indicators cover current operating costs only, not future investments.

=== DETECTED INDICATORS ===
{detected}

=== CHUNK TO ANALYSE ===
{chunk}

Output ONLY this JSON, with an empty list if there is no relation:
{{"relations": [{{"source": "x", "target": "y", "direction": "increases|decreases|influences", "evidence": "exact quote"}}]}}"""


POLARITY = """You are an expert in Facility Management (FM).

Determine the sign of a causal relation between two FM indicators.
The sign says whether the effect is BENEFICIAL (+) or DETRIMENTAL (-) for FM objectives,
not whether the target goes up or down.

STEP 1. If the direction is explicit, use the desired trend of the target:
  - source increases target, trend "+" -> "+"
  - source increases target, trend "-" -> "-"
  - source decreases target, trend "+" -> "-"
  - source decreases target, trend "-" -> "+"
STEP 2. If the direction is "influences", use your FM expertise: if the source increases,
does it benefit (+) or harm (-) the objective set for the target?

Source: {source} ({source_label}). {source_definition} Desired trend: {source_trend}
Target: {target} ({target_label}). {target_definition} Desired trend: {target_trend}
Direction: {direction}
Evidence: {evidence}

Output ONLY this JSON: {{"sign": "+ or -", "justification": "..."}}"""


JUDGE = """You are an expert in Facility Management (FM) and causal reasoning.
Evaluate ONE candidate causal relation extracted from an FM document.
Use your FM expertise. The evidence and the reference passages are hints, not constraints.

Source    : {source} ({source_label}). {source_definition}
Target    : {target} ({target_label}). {target_definition}
Direction : {direction}
Sign      : {sign}  ("+" = beneficial for FM objectives, "-" = detrimental)
Evidence  : {evidence}

=== REFERENCE PASSAGES ===
{context}

Reason through these steps in order:

STEP 1 - CAUSALITY. Is there a plausible mechanism by which the source influences the target?
STEP 2 - DIRECTION. Which one is the driver in FM practice?
         source_to_target, target_to_source, or undetermined if both are plausible.
STEP 3 - SIGN. Is the assigned sign logical? true, false, or null if ambiguous.

Output ONLY this JSON, with the reasoning written before the answers:
{{"reasoning": "...", "causality_exists": true, "direction": "source_to_target", "sign_match": true}}"""


def _pair(relation: dict, indicators: dict) -> dict:
    fields = {"source": relation["source"], "target": relation["target"]}
    for side in ("source", "target"):
        info = indicators[relation[side]]
        fields |= {f"{side}_{key}": info[key] for key in ("label", "definition", "trend")}
    return fields


def detection(chunk: str, catalogue: str) -> str:
    return DETECTION.format(chunk=chunk, catalogue=catalogue)


def extraction(chunk: str, detected: str) -> str:
    return EXTRACTION.format(chunk=chunk, detected=detected)


def polarity(relation: dict, indicators: dict) -> str:
    return POLARITY.format(direction=relation["direction"], evidence=relation["evidence"], **_pair(relation, indicators))


def judge(relation: dict, indicators: dict, context: str) -> str:
    return JUDGE.format(direction=relation["direction"], sign=relation["sign"], context=context,
                        evidence=relation["evidences"][0]["quote"], **_pair(relation, indicators))
