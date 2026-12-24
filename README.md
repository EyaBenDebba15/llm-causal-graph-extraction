# Causal Graph Extraction with LLMs

This pipeline reads an expert document, extracts the causal links between indicators, checks them, and measures each effect on historical data. The output is a signed and quantified causal graph.

It comes from my engineering final-year project at LITIS, INSA Rouen Normandie (February to July 2026), on 44 workplace and facility management indicators.

## Why start from text?

Causal discovery algorithms (PC, GES, MMHC) learn a graph from data. With 44 indicators and only 13 yearly observations, their results were unstable. The expert knowledge was in a written document, so the pipeline takes the structure from the text and uses the data only to quantify it.

## How it works

```mermaid
flowchart LR
    A[Document] --> B[Chunks]
    B --> C[1. Extraction<br/>3 chained prompts]
    C --> D[2. Validation<br/>quote check + LLM judge]
    D --> E[3. Quantification<br/>additive model]
    F[(Yearly data)] --> E
    E --> G[Signed, quantified graph]
```

1. **Extraction.** For each chunk, the LLM finds the indicators, then the causal links with an exact quote, then the sign: favourable (+) or unfavourable (-). Names are matched to the catalogue and duplicates are merged.
2. **Validation.** The code checks that the quote really is in the source chunk. An LLM judge then reasons about causality, direction and sign. The code keeps a link only if all three are right, and records the reason for each rejection.
3. **Quantification.** Each target is modelled as a sum of one function per cause, fitted by backfitting. A curve replaces a straight line only if it improves R² by at least 0.05.

## Results

Scores against 71 relations written by an expert. A relation counts as correct only if its source, target and sign all match. SHD is the number of edge changes needed to recover the expert graph, so lower is better.

| Extraction model | Precision | Recall | F1 | SHD | Valid DAG |
|---|---|---|---|---|---|
| **GPT-OSS-20B** | **0.742** | **0.648** | **0.692** | **28** | **yes** |
| Mistral-7B-Instruct-v0.3 | 0.535 | 0.535 | 0.535 | 45 | no |
| Llama3-8B | 0.542 | 0.366 | 0.437 | 52 | no |

| GPT-OSS-20B | Relations | Precision | Recall | F1 | SHD |
|---|---|---|---|---|---|
| Before validation | 62 | 0.742 | 0.648 | 0.692 | 28 |
| **After validation** | 54 | **0.815** | 0.620 | **0.704** | **27** |

Across the 54 quantified links, the median R² is 0.76.

## Limits

- **Few observations.** With 13 points per indicator, a good fit can be misleading. In leave-one-out tests the median R² per target drops to 0.46, and it is negative for 6 targets out of 23. One target, people and organisation costs, overfits badly.
- **One document and one expert reference.** The scores may not carry over to another domain.
- **The judge is lenient.** It keeps 94% of the correct links but rejects only 3 of the 8 wrong ones, ignoring signs.

## Run it

You need Python 3.10+ and an OpenAI-compatible LLM server, such as [vLLM](https://docs.vllm.ai) or [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt

export LLM_BASE_URL=http://localhost:8000/v1
export LLM_MODEL=openai/gpt-oss-20b

python -m causal_graph \
  --corpus examples/corpus.txt \
  --indicators examples/indicators.csv \
  --values examples/values.csv \
  --reference examples/reference.csv
```

The results are written to `outputs/`, with an interactive view in `graph.html`.

The tests run the whole pipeline without a model:

```bash
python -m pytest
```

## About this version

- The project data and documents are confidential and are not included. Everything in `examples/` is made up.
- The code was reorganised from the project code. On the project data, the quantification stage gives the same functions and scores as the original.
- The prompts were shortened, and the results above come from the original ones. That judge also received passages retrieved from a reference document (RAG). Here, you can plug in your own through the `retrieve` argument of `validate`.
