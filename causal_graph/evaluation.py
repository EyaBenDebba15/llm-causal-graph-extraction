"""Compare an extracted graph with an expert reference."""
import networkx as nx


def evaluate(relations: list[dict], reference: list[dict]) -> dict:
    """Precision, recall and F1 need the right sign. SHD looks at the structure only."""
    found = {(r["source"], r["target"], r["sign"]) for r in relations}
    truth = {(r["source"], r["target"], r["sign"]) for r in reference}
    correct = len(found & truth)
    precision = correct / len(found) if found else 0.0
    recall = correct / len(truth) if truth else 0.0

    found_edges, true_edges = {e[:2] for e in found}, {e[:2] for e in truth}
    extra, missing = found_edges - true_edges, true_edges - found_edges
    reversed_edges = sum((b, a) in missing for a, b in extra)

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(2 * precision * recall / (precision + recall), 3) if correct else 0.0,
        "shd": len(extra) + len(missing) - reversed_edges,
        "is_dag": nx.is_directed_acyclic_graph(nx.DiGraph(list(found_edges))),
    }
