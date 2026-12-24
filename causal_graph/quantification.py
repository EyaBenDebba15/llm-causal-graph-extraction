"""Stage 3: fit one function per causal link with a causal additive model.

Each target Y is modelled as the sum of one function per parent, Y = f1(X1) + f2(X2) + ...,
estimated by backfitting on min-max normalised data.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit

from . import config

FORMS = {
    "linear": lambda x, a, b: a * x + b,
    "quadratic": lambda x, a, b, c: a * x**2 + b * x + c,
    "log": lambda x, a, b: a * np.log(np.maximum(x, 1e-9)) + b,
    "power": lambda x, a, b: a * np.maximum(x, 1e-9) ** b,
    "sqrt": lambda x, a, b: a * np.sqrt(np.maximum(x, 0)) + b,
    "exponential": lambda x, a, b: a * np.exp(b * x),
}


def r2(y, y_hat) -> float:
    total = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - y_hat) ** 2) / total) if total > 0 else 0.0


def fit_function(x, y, min_gain: float = config.R2_GAIN) -> dict:
    """Keep a straight line unless a curve improves R² by at least `min_gain`."""
    params = np.polyfit(x, y, 1)
    linear_r2 = r2(y, np.polyval(params, x))
    best = {"form": "linear", "params": params, "r2": linear_r2}

    candidates = {"quadratic": None, "sqrt": None}
    if np.all(x > 0):
        candidates["log"] = None
    if np.all(x > 0) and np.all(y > 0):
        candidates["power"] = [float(y.mean()), 1.0]
    if np.all(y > 0):
        candidates["exponential"] = [float(y.mean()), 0.001]

    for form, start in candidates.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", (OptimizeWarning, RuntimeWarning))
                params, _ = curve_fit(FORMS[form], x, y, p0=start, maxfev=5000)
                y_hat = FORMS[form](x, *params)
        except (RuntimeError, TypeError):
            continue
        score = r2(y, y_hat)
        if np.all(np.isfinite(y_hat)) and score > best["r2"] and score - linear_r2 >= min_gain:
            best = {"form": form, "params": params, "r2": score}
    return best


def predict(functions: dict, parents: dict):
    return sum(FORMS[f["form"]](parents[name], *f["params"]) for name, f in functions.items())


def backfit(y, parents: dict, max_iter: int = 50, tol: float = 1e-4) -> dict:
    """Refit each parent on what the others leave unexplained, until predictions settle."""
    contributions = {name: np.zeros(len(y)) for name in parents}
    functions = {}
    for _ in range(max_iter):
        change = 0.0
        for name, x in parents.items():
            residual = y - sum(c for other, c in contributions.items() if other != name)
            functions[name] = fit_function(x, residual)
            new = FORMS[functions[name]["form"]](x, *functions[name]["params"])
            change = max(change, np.max(np.abs(new - contributions[name])))
            contributions[name] = new
        if change < tol:
            break
    return functions


def leave_one_out_r2(y, parents: dict) -> float:
    """R² on points that were held out of the fit, one at a time."""
    predictions = np.empty(len(y))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        functions = backfit(y[keep], {n: x[keep] for n, x in parents.items()})
        predictions[i] = predict(functions, {n: x[i] for n, x in parents.items()})
    return r2(y, predictions)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    span = (df.max() - df.min()).replace(0, 1)
    return (df - df.min()) / span


def quantify(relations: list[dict], values: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Return (one fitted function per link, one quality row per target).

    `values` has one column per indicator and one row per observation.
    """
    data = normalize(values)
    parents_of: dict[str, dict] = {}
    for r in relations:
        if r["source"] in data and r["target"] in data:
            parents_of.setdefault(r["target"], {})[r["source"]] = r["sign"]

    links, quality = [], []
    for target, signs in parents_of.items():
        rows = data[[target, *signs]].dropna()
        y = rows[target].to_numpy()
        parents = {name: rows[name].to_numpy() for name in signs}
        functions = backfit(y, parents)
        for name, f in functions.items():
            links.append({
                "source": name, "target": target, "sign": signs[name],
                "form": f["form"], "params": [float(p) for p in f["params"]], "r2": round(f["r2"], 4),
            })
        train, held_out = r2(y, predict(functions, parents)), leave_one_out_r2(y, parents)
        quality.append({
            "target": target, "r2_train": round(train, 4), "r2_loo": round(held_out, 4),
            "gap": round(train - held_out, 4),
        })
    return links, quality
