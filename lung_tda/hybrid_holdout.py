"""Freeze a single hybrid recipe on development data, then compare on the fixed test rows."""
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import hybrid_tuning as tuning
from .data import LABELS, feature_matrix, write_csv
from .hybrid_cv import FEATURES, feature_blocks
from .paper_study import METRICS, scores
from .whole import RIPSER_CONFIG

METHODS = ("combined", "hybrid", "texture", "selection", "weighting", "whole_cubical", "whole_ripser")
ALGORITHM = "3-NN"


def grid_features(root, rows, workers):
    sources = [dict(r, content_sha256=Path(r["output"]).stem) for r in rows]
    return feature_matrix(sources, RIPSER_CONFIG, root / "cache", workers=workers)


def fit(root, rows, matrices, columns, folds, workers=1):
    """This stage accepts only the original three development folds."""
    if not rows or any(r["split"] != "development" or r["status"] != "accepted" for r in rows):
        raise ValueError("Fit requires accepted development images only")
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["pixel_hash"] for r in rows])
    x = matrices["hybrid"]
    folds = np.asarray(folds)
    if (x.shape != (len(rows), sum(FEATURES.values())) or len(set(columns)) != x.shape[1]
            or len(columns) != x.shape[1] or not np.array_equal(x[:, :30], matrices["texture"])
            or len(folds) != len(y) or set(folds) != {0, 1, 2}):
        raise ValueError("Feature matrix or saved folds do not match development data")
    splits = []
    for i in range(3):
        tr, va = np.flatnonzero(folds != i), np.flatnonzero(folds == i)
        if (set(groups[tr]) & set(groups[va]) or set(y[tr]) != set(LABELS)
                or set(y[va]) != set(LABELS)):
            raise ValueError("Invalid duplicate groups or class coverage in development folds")
        splits.append((tr, va))
    with threadpool_limits(limits=1):
        chosen, trials = tuning.search_grid(x, y, splits)
        scaler, train, ranked = tuning.fit_ranking(x, y)
    grid_names, grid = grid_features(root, rows, workers)
    grid_scale = StandardScaler().fit(grid)
    settings, models, features = {}, {}, []
    for name in METHODS:
        source = train
        names = columns
        if name in chosen:
            config, value = chosen[name]
            idx, w = tuning.transform(ranked, *config)
            settings[name] = {**tuning.settings(config), "mean_dev_macro_f1": value}
        else:
            if name == "whole_ripser":
                source, names = grid_scale.transform(grid), grid_names
            n = {"texture": 30, "whole_cubical": 126}.get(name, source.shape[1])
            idx, w = np.arange(n), np.ones(n)
            settings[name] = {"columns": int(n)}
        model = KNeighborsClassifier(n_neighbors=3, weights="distance", p=2)
        model.fit(source[:, idx] * w, y)
        if tuple(model.classes_) != LABELS:
            raise ValueError("Unexpected class order")
        models[name] = (model, idx, w)
        features.extend({"method": name, "feature": names[j], "column": int(j), "multiplier": float(m)}
                        for j, m in zip(idx, w))
    return dict(models=models, columns=columns, scaler=scaler, grid_names=grid_names,
                grid_scale=grid_scale, groups=set(groups), settings=settings, trials=trials, features=features)


def predict(root, fitted, held, layers, workers=1):
    """Apply the frozen transformations. No label is used to compute probabilities."""
    if not held or any(r["split"] != "test" or r["status"] != "accepted" for r in held):
        raise ValueError("Prediction requires screened held-out rows")
    if fitted["groups"].intersection(r["pixel_hash"] for r in held):
        raise ValueError("A test image was used in development")
    blocks, names = feature_blocks(root, held, layers, workers)
    grid_names, grid = grid_features(root, held, workers)
    if names != fitted["columns"] or grid_names != fitted["grid_names"]:
        raise ValueError("Feature order changed between training and test")
    x = fitted["scaler"].transform(blocks["hybrid"])
    grid = fitted["grid_scale"].transform(grid)
    outputs, timing = {}, {}
    with threadpool_limits(limits=1):
        for name, (model, idx, w) in fitted["models"].items():
            values = (grid if name == "whole_ripser" else x)[:, idx] * w
            start = perf_counter()
            outputs[name, ALGORITHM] = model.predict_proba(values)
            timing[name] = perf_counter() - start
    return outputs, timing


def compare(held, fitted, project, timing, paper_results, paper_outputs):
    """Validate row counts, recompute all scores and pair each method against the hybrid."""
    y = np.array([LABELS.index(r["label"]) for r in held])
    if set(project) != {(name, ALGORITHM) for name in METHODS} or len(paper_outputs) != 29:
        raise ValueError("Expected all seven project models and all 29 paper configurations")
    prior = {(r["method"], r["classifier"]): r for r in paper_results}
    if set(prior) != set(paper_outputs) or set(project) & set(prior):
        raise ValueError("Inconsistent method identifiers")
    optimized = project["combined", ALGORITHM].argmax(1)
    results, paired = [], []
    for (method, clf), values in {**project, **paper_outputs}.items():
        metric = scores(y, values)
        predicted = values.argmax(1)
        if (method, clf) in prior:
            old = prior[method, clf]
            if old["matrix"] != metric["matrix"] or not all(np.isclose(metric[k], old[k]) for k in METRICS):
                raise ValueError("Paper scores do not match these test rows")
            seconds = old["seconds"]
        else:
            seconds = timing[method]
        results.append({"method": method, "classifier": clf, **metric, "seconds": seconds,
                        **tuning.changes(y, predicted, optimized)})
        for row, truth, pred, prob in zip(held, y, predicted, values, strict=True):
            paired.append({"image": Path(row["path"]).name, "pixel_hash": row["pixel_hash"],
                           "actual": LABELS[truth], "method": method, "classifier": clf,
                           "predicted": LABELS[pred], **dict(zip(LABELS, prob))})
    report = {"n": len(y), "unique": len({r["pixel_hash"] for r in held}),
              "settings": fitted["settings"], "results": results}
    return report, paired


def export(out, fitted, report, paired):
    fields = ("method", "classifier", "correct", *METRICS, "seconds", "corrected", "regressed", "both_wrong")
    write_csv(out / "holdout_metrics.csv", [{k: r[k] for k in fields} for r in report["results"]])
    write_csv(out / "holdout_predictions.csv", paired)
    write_csv(out / "holdout_features.csv", fitted["features"])
    write_csv(out / "holdout_search.csv", [dict(t, selected=t.get("selected", False)) for t in fitted["trials"]])
