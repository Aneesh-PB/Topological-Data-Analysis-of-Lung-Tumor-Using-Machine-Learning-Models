"""Reproducible benchmark functions used by the step-by-step project notebook."""
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import LABELS, build_manifest, leakage_groups, write_csv
from .paper_features import CAPS, SEED
from .splitting import checked_splits
from .whole import quality_signature
from .whole_run import export_whole_images

ALGORITHMS = ("KNN", "Random Forest", "SVM", "XGBoost")
MAIN = (("direct", "KNN"), ("layer_3000", "KNN"), ("hand", "Random Forest"), ("cnn", "CNN"))
METRICS = ("accuracy", "macro_f1", "precision", "recall", "f1", "pr_auc", "roc_auc")


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def prepare(root):
    """Re-index the source files, split before filtering and verify cached PNGs."""
    out = root / "runs/paper_comparison"
    out.mkdir(parents=True, exist_ok=True)
    source = root / "Images" if (root / "Images").is_dir() else root.parent / "Images"
    original = build_manifest(source, out / "manifest.csv")
    y = np.array([r["label"] for r in original])
    groups = leakage_groups(original)
    development, test = checked_splits(y, groups, 5, SEED)[0]
    held = set(test.tolist())
    for i, row in enumerate(original):
        row["split"] = "test" if i in held else "development"
    base = root / "runs/whole_slice_512"
    meta = base / "summary.json"
    audit = base / "quality_audit.csv"
    if audit.exists() and meta.exists() and json.loads(meta.read_text())["quality_signature"] == quality_signature():
        records = read_rows(audit)
        if len(records) != len(original):
            raise ValueError("Source count differs from the stored run. Rebuild whole_slice_512 first.")
        for r, source in zip(records, original):
            if (Path(r["path"]).name, r["split"], r["label"]) != (
                    Path(source["path"]).name, source["split"], source["label"]):
                raise ValueError("Source order, class or partition differs from the stored audit")
            r["path"] = source["path"]
            if r["status"] == "accepted":
                if Path(r["output"]).stem != source["content_sha256"]:
                    raise ValueError("An accepted source changed. Rebuild the whole-slice run.")
                from .preprocessing import read_image
                png = read_image(base / r["output"])
                if png.shape != (512, 512) or hashlib.sha256(png.tobytes()).hexdigest() != r["pixel_hash"]:
                    raise ValueError("The processed PNG has changed")
            else:
                from .whole import check_quality
                from .segmentation import ScanRejected
                from .preprocessing import read_image
                try:
                    check_quality(read_image(r["path"]))
                except ScanRejected as exc:
                    if exc.status == r["status"]:
                        continue
                raise ValueError("Screening outcome changed. Rebuild the whole-slice run.")
    else:
        base = out / "inputs"
        base.mkdir(exist_ok=True)
        records = export_whole_images(original, base)
    accepted = [r for r in records if r["status"] == "accepted"]
    seen = {}
    for r in accepted:
        signature = (r["split"], r["label"])
        if seen.setdefault(r["pixel_hash"], signature) != signature:
            raise ValueError("Duplicate input crosses partitions or has conflicting labels")
    if any(set(r["label"] for r in accepted if r["split"] == s) != set(LABELS) for s in ("development", "test")):
        raise ValueError("Each split must include all three classes after screening")
    write_csv(out / "audit.csv", records)
    return base, records, accepted


def make_classifier(name, method):
    """Predeclared local settings. Use the paper's explicit parameters where reported."""
    layer = method.startswith("layer_")
    if name == "KNN":
        classifier = KNeighborsClassifier(n_neighbors=5 if layer else 7,
                                          weights="distance", p=1 if layer else 2)
    elif name == "Random Forest":
        classifier = RandomForestClassifier(n_estimators=453, criterion="entropy", max_depth=28,
                                            random_state=SEED, n_jobs=1)
    elif name == "SVM":
        args = dict(kernel="poly", C=.937, degree=3, gamma=.441) if layer else dict(kernel="rbf", C=1.)
        classifier = SVC(**args, probability=True, random_state=SEED)
    elif name == "XGBoost":
        from xgboost import XGBClassifier
        classifier = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=.014, subsample=.8,
                                   random_state=SEED, tree_method="hist", n_jobs=2, eval_metric="mlogloss")
    else:
        raise ValueError("Unknown classifier")
    return make_pipeline(StandardScaler(), classifier)


def scores(y, probabilities):
    """Report weighted P/R/F1, macro-F1, trapezoidal macro PR-AUC and macro OVR ROC-AUC."""
    probabilities = np.asarray(probabilities, float)
    if probabilities.shape != (len(y), 3) or not np.isfinite(probabilities).all() or (
            probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid probabilities")
    predicted = probabilities.argmax(1)
    details = classification_report(y, predicted, labels=[0, 1, 2], target_names=LABELS,
                                    output_dict=True, zero_division=0)
    weighted = details["weighted avg"]
    pr = []
    for c in range(3):
        precision, recall, _ = precision_recall_curve(y == c, probabilities[:, c])
        pr.append(auc(recall, precision))
    return {"accuracy": float(accuracy_score(y, predicted)), "macro_f1": float(f1_score(y, predicted, average="macro")),
            "precision": weighted["precision"], "recall": weighted["recall"], "f1": weighted["f1-score"],
            "roc_auc": float(roc_auc_score(np.eye(3)[y], probabilities, average="macro")),
            "pr_auc": float(np.mean(pr)), "correct": int((predicted == y).sum()),
            "matrix": confusion_matrix(y, predicted, labels=[0, 1, 2]).tolist(),
            "classes": {name: details[name] for name in LABELS}}


def matched_cv(matrices, y, groups, folds):
    """Score layer KNNs and the handcrafted forest on the project's three outer folds."""
    y, groups, folds = map(np.asarray, (y, groups, folds))
    if set(folds) != {0, 1, 2} or len(folds) != len(y) or len(groups) != len(y):
        raise ValueError("Expected three aligned development folds")
    configurations = [("hand", "Random Forest")] + [(f"layer_{cap}", "KNN") for cap in CAPS]
    output = {}
    for method, classifier in configurations:
        x = matrices[method]
        if len(x) != len(y):
            raise ValueError("Use only development rows")
        predictions = np.empty((len(y), 3))
        per_fold = []
        for fold in range(3):
            tr, va = folds != fold, folds == fold
            if set(groups[tr]) & set(groups[va]):
                raise ValueError("Identical slices cross the development split")
            model = make_classifier(classifier, method).fit(x[tr], y[tr])
            predictions[va] = model.predict_proba(x[va])
            per_fold.append(scores(y[va], predictions[va]))
        metrics = [scores(y, predictions), *per_fold]
        output[method + "|" + classifier] = [
            {name: m[name] for name in ("accuracy", "macro_f1", "correct")} for m in metrics]
    return output


def knn_checks(matrices, y, groups):
    """Five-fold grouped KNN scores and a development-only split sensitivity analysis."""
    from sklearn.model_selection import GroupShuffleSplit
    folds = checked_splits(y, groups, 5, SEED)
    by_cap = []
    for cap in CAPS:
        key = f"layer_{cap}"
        results = []
        for train, valid in folds:
            x = matrices[key]
            model = make_classifier("KNN", key).fit(x[train], y[train])
            results.append(scores(y[valid], model.predict_proba(x[valid])))
        row = {"points": cap}
        for name in METRICS:
            values = [r[name] for r in results]
            row[name] = float(np.mean(values))
            row[name + "_sd"] = float(np.std(values, ddof=1))
        by_cap.append(row)
    sensitivity = []
    for fraction in (.50, .60, .70, .80):
        train, valid = next(GroupShuffleSplit(n_splits=1, train_size=fraction, random_state=SEED).split(y, y, groups))
        x = matrices["layer_3000"]
        model = make_classifier("KNN", "layer_3000").fit(x[train], y[train])
        result = scores(y[valid], model.predict_proba(x[valid]))
        sensitivity.append({"train_fraction": fraction, "train": len(train), "valid": len(valid),
                            **{k: result[k] for k in METRICS}})
    return by_cap, sensitivity


def feature_sets(arrays):
    return {"direct": arrays["direct"], "hand": arrays["hand"],
            **{f"layer_{cap}": arrays["layers"][:, i].reshape(len(arrays["layers"]), 512)
               for i, cap in enumerate(CAPS)}}


def train_models(matrices, y, train):
    """Fit all 28 classical pipelines on development data. Retain models for evaluation."""
    models = {}
    for key, x in matrices.items():
        for algorithm in ALGORITHMS:
            estimator = make_classifier(algorithm, key)
            estimator.fit(x[train], y[train])
            if not np.array_equal(estimator.classes_, [0, 1, 2]):
                raise ValueError("Unexpected class order")
            models[key, algorithm] = estimator
        print(f"{key}: trained {len(ALGORITHMS)} classifiers", flush=True)
    return models


def evaluate(models, matrices, y, test, cnn_test, weights):
    """Time probability inference on already prepared inputs, excluding extraction."""
    from .paper_cnn import predict_cnn
    rows, outputs = [], {}
    for key, algorithm in [*models, ("cnn", "CNN")]:
        inputs = cnn_test if key == "cnn" else matrices[key][test]
        start = perf_counter()
        if key == "cnn":
            probabilities = predict_cnn(inputs, weights)
        else:
            probabilities = models[key, algorithm].predict_proba(inputs)
        elapsed = perf_counter() - start
        outputs[key, algorithm] = probabilities
        rows.append({"method": key, "classifier": algorithm, **scores(y[test], probabilities),
                     "seconds": elapsed})
    return rows, outputs
