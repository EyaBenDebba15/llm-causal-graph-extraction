"""Run the pipeline: python -m causal_graph --corpus ... --indicators ... --values ..."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .corpus import load_corpus
from .evaluation import evaluate
from .extraction import extract
from .indicators import load_indicators
from .llm import call_llm
from .quantification import quantify
from .validation import validate
from .visualization import save_html


def main():
    parser = argparse.ArgumentParser(prog="causal_graph", description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="PDF or text file, or a folder")
    parser.add_argument("--indicators", type=Path, required=True, help="CSV catalogue of indicators")
    parser.add_argument("--values", type=Path, help="CSV of observations, to quantify the links")
    parser.add_argument("--reference", type=Path, help="CSV of expert relations, to score the graph")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    indicators, chunks = load_indicators(args.indicators), load_corpus(args.corpus)
    print(f"{len(indicators)} indicators, {len(chunks)} chunks")

    extracted = extract(chunks, indicators, call_llm)
    validated, rejected = validate(extracted, chunks, indicators, call_llm)
    save("relations_extracted.json", extracted)
    save("relations_validated.json", validated)
    save("relations_rejected.json", rejected)
    save_html(validated, args.output / "graph.html")
    print(f"{len(extracted)} relations extracted, {len(validated)} validated")

    if args.reference:
        reference = pd.read_csv(args.reference).to_dict("records")
        for name, relations in (("extracted", extracted), ("validated", validated)):
            print(name, evaluate(relations, reference))

    if args.values:
        links, quality = quantify(validated, pd.read_csv(args.values, index_col=0))
        save("functions.json", links)
        save("fit_quality.json", quality)
        for row in quality:
            print(f"{row['target']}: R² {row['r2_train']}, leave-one-out R² {row['r2_loo']}")


if __name__ == "__main__":
    main()
