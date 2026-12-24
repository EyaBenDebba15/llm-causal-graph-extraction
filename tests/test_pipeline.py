"""Run every stage on the made-up example, with a scripted LLM instead of a model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from causal_graph.corpus import chunk_text, load_corpus
from causal_graph.evaluation import evaluate
from causal_graph.extraction import deduplicate, extract, normalize_name
from causal_graph.indicators import load_indicators
from causal_graph.quantification import backfit, fit_function, quantify
from causal_graph.validation import is_anchored, read_verdict, validate

EXAMPLES = Path(__file__).parent.parent / "examples"
INDICATORS = load_indicators(EXAMPLES / "indicators.csv")
QUOTES = {
    ("heating_use", "building_costs"): ("increases", "-", "heating_use augmente building_costs"),
    ("insulation_level", "heating_use"): ("decreases", "+", "une meilleure isolation réduit heating_use"),
    ("insulation_level", "thermal_comfort"): ("increases", "+", "insulation_level améliore thermal_comfort"),
}


def scripted_llm(prompt):
    if "=== INDICATORS LIST ===" in prompt:
        chunk = prompt.split("=== CHUNK TO ANALYSE ===")[1]
        return json.dumps({"indicators": [n for n in INDICATORS if n in chunk]})
    if "=== DETECTED INDICATORS ===" in prompt:
        chunk = prompt.split("=== CHUNK TO ANALYSE ===")[1]
        return "Here it is: " + json.dumps({"relations": [
            {"source": s, "target": t, "direction": d, "evidence": q}
            for (s, t), (d, _, q) in QUOTES.items() if q in chunk
        ]})
    if "Determine the sign" in prompt:
        return json.dumps({"sign": next(s for _, s, q in QUOTES.values() if q in prompt)})
    return json.dumps({"causality_exists": True, "direction": "source_to_target", "sign_match": True})


def test_full_pipeline():
    chunks = load_corpus(EXAMPLES / "corpus.txt")
    extracted = extract(chunks, INDICATORS, scripted_llm)
    validated, rejected = validate(extracted, chunks, INDICATORS, scripted_llm)
    reference = pd.read_csv(EXAMPLES / "reference.csv").to_dict("records")
    assert not rejected
    assert evaluate(validated, reference) == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "shd": 0, "is_dag": True}

    links, quality = quantify(validated, pd.read_csv(EXAMPLES / "values.csv", index_col=0))
    assert len(links) == 3 and all(row["r2_loo"] > 0.8 for row in quality)


def test_chunks_cover_the_text():
    text = "Une phrase assez longue pour compter. " * 60
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 1 and all(len(c) <= 300 for c in chunks)


def test_names_are_matched_or_dropped():
    assert normalize_name("heating use", ["heating_use", "building_costs"]) == "heating_use"
    assert normalize_name("weather", ["heating_use", "building_costs"]) is None


def test_duplicates_are_merged():
    base = {"source": "a", "target": "b", "sign": "+", "chunk_id": "c"}
    merged = deduplicate([{**base, "direction": "influences", "evidence": "1"},
                          {**base, "direction": "increases", "evidence": "2"}])
    assert len(merged) == 1 and merged[0]["direction"] == "increases" and merged[0]["count"] == 2


def test_invented_quote_is_rejected():
    assert is_anchored("le chauffage coûte cher", "En hiver, le chauffage coûte cher.")
    assert not is_anchored("la cantine est ouverte le dimanche", "En hiver, le chauffage coûte cher.")


def test_verdict_needs_all_three_criteria():
    ok = {"causality_exists": True, "direction": "source_to_target", "sign_match": True}
    assert read_verdict(json.dumps(ok)) is None
    assert read_verdict(json.dumps({**ok, "causality_exists": False})) == "causality"
    assert read_verdict(json.dumps({**ok, "direction": "undetermined"})) == "direction"
    assert read_verdict(json.dumps({**ok, "sign_match": None})) == "sign"
    assert read_verdict("no json") == "parse_error"


def test_scores_with_a_reversed_link():
    truth = [{"source": "a", "target": "b", "sign": "+"}, {"source": "b", "target": "c", "sign": "+"}]
    found = [{"source": "b", "target": "a", "sign": "+"}, {"source": "b", "target": "c", "sign": "+"}]
    scores = evaluate(found, truth)
    assert scores["precision"] == 0.5 and scores["shd"] == 1


def test_line_is_preferred_unless_a_curve_is_clearly_better():
    x = np.linspace(0, 1, 13)
    assert fit_function(x, 2 * x + 0.01 * x**2)["form"] == "linear"
    assert fit_function(x, (x - 0.5) ** 2)["form"] == "quadratic"


def test_backfitting_separates_two_parents():
    rng = np.random.default_rng(0)
    a, b = rng.random(40), rng.random(40)
    functions = backfit(2 * a - b, {"a": a, "b": b})
    assert abs(functions["a"]["params"][0] - 2) < 0.05 and abs(functions["b"]["params"][0] + 1) < 0.05
