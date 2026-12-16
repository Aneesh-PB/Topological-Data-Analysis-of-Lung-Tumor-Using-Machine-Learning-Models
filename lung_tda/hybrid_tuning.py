"""Nested grouped validation of hybrid feature selection and distance weighting."""
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import LABELS, write_csv
from .hybrid_cv import FEATURES, paired_predictions
from .paper_features import SEED
from .splitting import metrics
from .splitting import checked_splits

# Each tuple gives the numbers of cubical and layer features to keep.
COUNTS = ((8, 16), (16, 32), (32, 64), (64, 128), (64, 256))
# Squared-distance weights relative to the texture block (fixed at 1).
WEIGHTS = (0.125, 0.5, 1., 2.)
BASELINES = ("texture", "hybrid")
METHODS = ("selection", "weighting", "combined")
OFFSETS = np.cumsum([0, *FEATURES.values()])


def candidates(method):
    if method not in METHODS:
        raise ValueError("Unknown tuning method")
    counts = [None] if method == "weighting" else COUNTS
    weights = [None] if method == "selection" else list(product(WEIGHTS, repeat=2))
    return list(product(counts, weights))


def prepare(train, y, valid):
    """Only training data set the scale and per-block feature order."""
    scale, a, ranked = fit_ranking(train, y)
    return a, scale.transform(valid), ranked


def fit_ranking(train, y):
    scale = StandardScaler().fit(train)
    a = scale.transform(train)
    ranked = []
    for start, stop in zip(OFFSETS[1:-1], OFFSETS[2:]):
        cols = np.arange(start, stop)
        usable = cols[scale.var_[cols] > 0]
        if len(usable) == 0:
            raise ValueError("No varying features in a topology block")
        with np.errstate(divide="ignore", invalid="ignore"):
            scores, _ = f_classif(a[:, usable], y)
        order = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")
        ranked.append(usable[order])
    return scale, a, ranked


def transform(ranked, counts, weights):
    """Select TDA columns, then scale so each weight multiplies a mean squared difference."""
    blocks = [np.arange(start, stop) for start, stop in zip(OFFSETS[:-1], OFFSETS[1:])]
    if counts is not None:
        for i, n in enumerate(counts):
            if n > len(ranked[i]):
                raise ValueError("Insufficient nonconstant features for this candidate")
            blocks[i+1] = ranked[i][:n]
    factors = np.ones(3) if weights is None else np.sqrt(
        np.array((1., *weights)) / np.array([len(block) for block in blocks]))
    return np.concatenate(blocks), np.repeat(factors, [len(block) for block in blocks])


def predict(prepared, y, config):
    a, b, ranked = prepared
    cols, factors = transform(ranked, *config)
    model = KNeighborsClassifier(n_neighbors=3, weights="distance", p=2)
    model.fit(a[:, cols] * factors, y)
    return model.predict(b[:, cols] * factors)


def settings(config):
    counts, weights = config
    cubical, layer = counts or (FEATURES["cubical"], FEATURES["layer"])
    return {"cubical": cubical, "layer": layer, "columns": FEATURES["texture"] + cubical + layer,
            "cubical_weight": weights[0] if weights else None,
            "layer_weight": weights[1] if weights else None}


def choose(x, y, groups, seed):
    """Search each family independently. Ties favor the first candidate in the fixed grid."""
    splits = checked_splits(y, groups, 3, seed)
    return search_grid(x, y, splits)


def search_grid(x, y, splits):
    """Use the same grid for nested CV and for the final development-only choice."""
    inner = [(prepare(x[tr], y[tr], x[va]), y[tr], y[va]) for tr, va in splits]
    chosen, trials = {}, []
    for method in METHODS:
        configs = candidates(method)
        scores = []
        for config in configs:
            f1 = [f1_score(actual, predict(data, target, config), average="macro", labels=LABELS)
                  for data, target, actual in inner]
            scores.append(float(np.mean(f1)))
            trials.append({"method": method, **settings(config),
                           **{f"inner_{j}_macro_f1": float(v) for j, v in enumerate(f1)},
                           "mean_macro_f1": scores[-1]})
        best = int(np.argmax(scores))
        chosen[method] = (configs[best], scores[best])
        trials[len(trials) - len(configs) + best]["selected"] = True
    return chosen, trials


def changes(y, baseline, prediction):
    return {"corrected": int(np.sum((baseline != y) & (prediction == y))),
            "regressed": int(np.sum((baseline == y) & (prediction != y))),
            "both_wrong": int(np.sum((baseline != prediction) & (baseline != y) & (prediction != y)))}


def run(rows, matrices, folds, columns):
    """Refit both controls and three tuned families on the same outer training folds."""
    if not rows or any(r["split"] != "development" or r["status"] != "accepted" for r in rows):
        raise ValueError("Expected accepted development rows only")
    x = matrices["hybrid"]
    if (x.shape != (len(rows), OFFSETS[-1]) or not np.isfinite(x).all()
            or len(columns) != x.shape[1] or len(set(columns)) != len(columns)
            or not np.array_equal(x[:, :FEATURES["texture"]], matrices["texture"])):
        raise ValueError("Inconsistent hybrid columns or texture baseline")
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["pixel_hash"] for r in rows])
    folds = np.asarray(folds)
    pred = paired_predictions({k: matrices[k] for k in BASELINES}, y, groups, folds)
    pred.update({k: np.empty_like(y) for k in METHODS})
    choices, trials, features = [], [], []
    with threadpool_limits(limits=1):
        for fold in range(3):
            tr, va = folds != fold, folds == fold
            chosen, search = choose(x[tr], y[tr], groups[tr], SEED + fold)
            trials.extend({"fold": fold, **s, "selected": s.get("selected", False)} for s in search)
            prepared = prepare(x[tr], y[tr], x[va])
            for method, (config, score) in chosen.items():
                pred[method][va] = predict(prepared, y[tr], config)
                choices.append({"fold": fold, "method": method, **settings(config), "inner_macro_f1": score})
                cols, scale = transform(prepared[2], *config)
                features.extend({"fold": fold, "method": method, "column": int(i), "feature": columns[i],
                                 "scale_after_standardization": float(s)} for i, s in zip(cols, scale))

    def summary(mask):
        actual = y[mask]
        scores = {method: metrics(actual, values[mask]) for method, values in pred.items()}
        for method, values in pred.items():
            scores[method]["vs"] = {b: changes(actual, pred[b][mask], values[mask]) for b in BASELINES}
        return {"n": int(mask.sum()), "models": scores}

    report = {"inner_folds": 3, "criterion": "mean macro-F1", "counts": list(map(list, COUNTS)),
              "weights": list(WEIGHTS), "choices": choices, "pooled": summary(np.ones(len(y), bool)),
              "folds": [{"fold": f, **summary(folds == f)} for f in range(3)]}
    paired = [{"image": Path(r["path"]).name, "fold": int(folds[i]), "actual": y[i],
               **{k: str(values[i]) for k, values in pred.items()}} for i, r in enumerate(rows)]
    return report, paired, trials, features


def metric_rows(report):
    for group in [report["pooled"], *report["folds"]]:
        for name, scores in group["models"].items():
            yield {"fold": group.get("fold", "pooled"), "method": name, "images": group["n"],
                   **{k: scores[k] for k in ("correct", "accuracy", "macro_f1")},
                   **{f"{k}_vs_{b}": v for b in BASELINES for k, v in scores["vs"][b].items()}}


def export(out, report, paired, trials, features):
    write_csv(out / "hybrid_tuning_metrics.csv", list(metric_rows(report)))
    write_csv(out / "hybrid_tuning_predictions.csv", paired)
    write_csv(out / "hybrid_tuning_choices.csv", report["choices"])
    write_csv(out / "hybrid_tuning_search.csv", trials)
    write_csv(out / "hybrid_tuning_features.csv", features)
