"""Paired, development-only evaluation of texture with and without both TDA blocks."""
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import LABELS, feature_matrix, leakage_groups, write_csv
from .paper_features import SEED
from .paper_study import read_rows
from .splitting import metrics
from .splitting import checked_splits
from .whole import WHOLE_CONFIG

CAP = 3000
FEATURES = {"texture": 30, "cubical": 96, "layer": 512}


def _key(path):
    # The project may have moved since its first run.
    return tuple(Path(path).parts[-2:])


def development_folds(root, rows):
    """Use the existing three memberships. Recreate the pre-screen split on a fresh checkout."""
    if not rows or any(r["split"] != "development" or r["status"] != "accepted" for r in rows):
        raise ValueError("Expected accepted development rows only")
    saved = root / "runs/whole_slice_512/predictions.csv"
    if saved.exists():
        original = read_rows(saved)
        lookup = {_key(r["path"]): r for r in original}
        keys = {_key(r["path"]) for r in rows}
        if len(keys) != len(rows) or len(lookup) != len(original) or keys != set(lookup):
            raise ValueError("Development cohort differs from the saved three-fold run")
        matches = [lookup[_key(r["path"])] for r in rows]
        if any(r["label"] != m["actual"] for r, m in zip(rows, matches)):
            raise ValueError("Labels differ from the saved three-fold run")
        return np.array([int(m["fold"]) for m in matches]), "saved"

    # Filtering first would change the fold assignment. Recover it from the full index.
    manifest = read_rows(root / "runs/paper_comparison/manifest.csv")
    y = np.array([r["label"] for r in manifest])
    groups = leakage_groups(manifest)
    dev, _ = checked_splits(y, groups, 5, SEED)[0]
    folds = {}
    for fold, (_, valid) in enumerate(checked_splits(y[dev], groups[dev], 3, SEED + 1)):
        for i in dev[valid]:
            entry = manifest[i]
            folds[_key(entry["path"]), entry["content_sha256"], entry["label"]] = fold
    return np.array([folds[_key(r["path"]), Path(r["output"]).stem, r["label"]] for r in rows]), "reconstructed"


def inputs(root, rows, layers, workers=1, *, return_names=False):
    """Align the paper's layer profiles with the project's full-resolution features."""
    folds, source = development_folds(root, rows)
    matrices, columns = feature_blocks(root, rows, layers, workers)
    if return_names:
        return matrices, folds, source, columns
    return matrices, folds, source


def feature_blocks(root, rows, layers, workers=1):
    """Construct the same ordered feature matrix for either partition without fitting."""
    sources = [dict(r, content_sha256=Path(r["output"]).stem) for r in rows]
    names, whole = feature_matrix(sources, WHOLE_CONFIG, root / "cache", workers=workers)
    texture = whole[:, [name.startswith("texture_") for name in names]]
    cubical = whole[:, [name.startswith("tda_") for name in names]]
    if any(block.shape != (len(rows), FEATURES[key]) or not np.isfinite(block).all()
           for key, block in (("texture", texture), ("cubical", cubical), ("layer", layers))):
        raise ValueError("Unexpected feature dimensions or nonfinite features")
    matrices = {"texture": texture, "hybrid": np.column_stack((texture, cubical, layers))}
    columns = [name for prefix in ("texture_", "tda_") for name in names if name.startswith(prefix)]
    columns.extend(f"layer_{level:03d}_h{dim}" for level in range(256) for dim in (0, 1))
    return matrices, columns


def paired_predictions(matrices, truth, groups, folds):
    """Every row is predicted once, using only the other two folds for fitting."""
    if set(folds) != {0, 1, 2} or not (len(folds) == len(groups) == len(truth)):
        raise ValueError("Expected three complete development folds")
    predicted = {name: np.empty_like(truth) for name in matrices}
    with threadpool_limits(limits=1):
        for fold in range(3):
            train, valid = folds != fold, folds == fold
            if set(groups[train]) & set(groups[valid]):
                raise ValueError("Identical slices cross development folds")
            if set(truth[train]) != set(LABELS) or set(truth[valid]) != set(LABELS):
                raise ValueError("Missing class in a training or validation fold")
            for name, values in matrices.items():
                pipeline = make_pipeline(StandardScaler(),
                                         KNeighborsClassifier(n_neighbors=3, weights="distance", p=2))
                pipeline.fit(values[train], truth[train])
                predicted[name][valid] = pipeline.predict(values[valid])
    return predicted


def compare(rows, matrices, folds, source, radius):
    """Create path-free metrics for the UI and separate paired decisions for local review."""
    if any(r["split"] != "development" or r["status"] != "accepted" for r in rows):
        raise ValueError("Expected accepted development rows only")
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["pixel_hash"] for r in rows])
    predictions = paired_predictions(matrices, y, groups, folds)
    texture, hybrid = predictions["texture"], predictions["hybrid"]
    change = np.select([texture == hybrid, hybrid == y, texture == y],
                       ["unchanged", "corrected", "regressed"], default="both_wrong")

    def summary(mask):
        return {"n": int(mask.sum()),
                **{key: metrics(y[mask], pred[mask]) for key, pred in predictions.items()},
                **{key: int(np.sum(change[mask] == key)) for key in ("corrected", "regressed", "both_wrong")}}

    report = {"fold_source": source, "unique": int(len(set(groups))), "points": CAP,
              "radius": float(radius) if np.isfinite(radius) else None, "features": FEATURES,
              "pooled": summary(np.ones(len(y), dtype=bool)),
              "folds": [{"fold": i, **summary(folds == i)} for i in range(3)]}
    paired = [{"image": Path(r["path"]).name, "fold": int(folds[i]), "actual": y[i],
               "texture": texture[i], "hybrid": hybrid[i], "change": change[i]}
              for i, r in enumerate(rows)]
    return report, paired


def metric_rows(report):
    for s in [*report["folds"], report["pooled"]]:
        yield {"fold": s.get("fold", "pooled"), "images": s["n"],
               **{f"{name}_{metric}": s[name][metric] for name in ("texture", "hybrid")
                  for metric in ("correct", "accuracy", "macro_f1")},
               **{k: s[k] for k in ("corrected", "regressed", "both_wrong")}}


def export(out, report, paired):
    write_csv(out / "hybrid_cv.csv", list(metric_rows(report)))
    write_csv(out / "hybrid_predictions.csv", paired)
