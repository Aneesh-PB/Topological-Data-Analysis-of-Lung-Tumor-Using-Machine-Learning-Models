"""The reference tables and local benchmark are separate. Never score from paper values."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .data import LABELS, write_csv
from .paper_cnn import cnn_input, predict_cnn
from .paper_features import CAPS, RADIUS, extract
from .paper_study import MAIN, METRICS
from .preprocessing import read_image
from .whole import whole_input

DIRECTORY = Path(__file__).resolve().parents[1] / "runs/paper_comparison"
DOI = "https://doi.org/10.3390/appliedmath6060095"
# Jose et al. (2026), Tables 6, 7, 8, 12, 13. Percentages in published column order.
PUBLISHED = {
    "direct": [
        ("XGBoost", 94.72, 95., 94.79, 95., 87.95, 97.),
        ("Random Forest", 95.26, 95.45, 95.33, 95.45, 88.69, 96.91),
        ("KNN", 95.88, 95.91, 95.67, 95.91, 90.55, 97.81),
        ("SVM", 91.74, 90.45, 87.83, 90.45, 70.64, 91.58)],
    "layer_500": [
        ("XGBoost", 96.53, 96.28, 95.98, 96.28, 93.20, 98.36),
        ("Random Forest", 97.42, 97.21, 97., 97.21, 95.82, 99.23),
        ("KNN", 97.36, 97.21, 97.26, 97.21, 96.36, 99.39),
        ("SVM", 91.90, 92.09, 91.81, 92.09, 89.10, 97.84)],
    "layer_3000": [
        ("XGBoost", 97.42, 97.21, 97., 97.21, 95.33, 98.94),
        ("Random Forest", 96.66, 96.74, 96.64, 96.74, 95.60, 99.20),
        ("KNN", 97.73, 97.67, 97.70, 97.67, 96.63, 99.46),
        ("SVM", 95.19, 95.35, 95.09, 95.35, 94.10, 98.76)],
    "hand": [
        ("XGBoost", 95.61, 95.39, 95.48, 95.39, 97.11, 99.51),
        ("Random Forest", 97.23, 97.24, 97.23, 97.24, 98.62, 99.77),
        ("KNN", 96.84, 96.77, 96.80, 96.77, 98.12, 99.69),
        ("SVM", 91.96, 90.32, 87.18, 90.32, 88.25, 96.54)],
    "cnn": [("CNN", 97.20, 97.21, 97.19, 97.21, 99.39, 99.81)]
}
PAPER_TIME = {"layer_3000": .0603, "direct": .0031, "hand": .1928, "cnn": 28.83}


def reference():
    names = ("precision", "recall", "f1", "accuracy", "pr_auc", "roc_auc")
    return [{"method": key, "classifier": model,
             "seconds": PAPER_TIME[key] if (key, model) in MAIN else None,
             **dict(zip(names, [v / 100 for v in values]))}
            for key, configurations in PUBLISHED.items() for model, *values in configurations]


def export_report(out, rows, test, results, outputs, models, checks, sensitivity, history, radius=RADIUS,
                  *, hybrid_cv=None, holdout=None, entropy_study=None, matched_cv=None):
    """Publish completed results last. The browser reads no file paths or labels of individual scans."""
    if len(results) != 29 or len(outputs) != 29:
        raise ValueError("Expected 28 classical models plus the CNN")
    held = [rows[i] for i in test]
    if any(r["split"] != "test" for r in held) or len(held) != sum(r["split"] == "test" for r in rows):
        raise ValueError("Comparison must use the fixed held-out set")
    metrics = ("method", "classifier", *METRICS, "seconds", "correct")
    write_csv(out / "metrics.csv", [{k: r[k] for k in metrics} for r in results])
    write_csv(out / "knn_cv.csv", checks)
    write_csv(out / "split_sensitivity.csv", sensitivity)
    predictions = []
    for (method, classifier), p in outputs.items():
        for r, values in zip(held, p, strict=True):
            predictions.append({"image": Path(r["path"]).name, "pixel_hash": r["pixel_hash"],
                                "actual": r["label"], "method": method, "classifier": classifier,
                                "predicted": LABELS[values.argmax()], **dict(zip(LABELS, values))})
    write_csv(out / "test_predictions.csv", predictions)
    with tempfile.NamedTemporaryFile(dir=out, suffix=".joblib", delete=False) as tmp:
        joblib.dump({key: models[key] for key in MAIN if key[0] != "cnn"}, tmp, compress=3)
    bundle = out / "representatives.joblib"
    Path(tmp.name).replace(bundle)
    report = {"schema": 1, "development": len(rows)-len(held), "held_out": len(held),
              "unique_test": len(set(r["pixel_hash"] for r in held)),
              "classes": LABELS, "doi": DOI, "caps": CAPS, "radius": radius if np.isfinite(radius) else None,
              "representatives": MAIN, "results": results, "published": reference(),
              "knn_cv": checks, "sensitivity": sensitivity,
              "cnn": {k: history[k] for k in ("train", "validation", "best_epoch", "tensorflow")},
              "weights_sha256": history["weights_sha256"],
              "models_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest()}
    if hybrid_cv is not None:
        if hybrid_cv["pooled"]["n"] != report["development"] or hybrid_cv["radius"] != report["radius"]:
            raise ValueError("Hybrid CV data does not match this development run")
        report["hybrid_cv"] = hybrid_cv
    if holdout is not None:
        keys = {(r["method"], r["classifier"]) for r in holdout["results"]}
        if (holdout["n"] != len(held) or holdout["unique"] != report["unique_test"]
                or len(keys) != 36 or len(holdout["results"]) != 36
                or not set(outputs).issubset(keys)):
            raise ValueError("Combined comparison does not match the held-out study")
        report["holdout"] = holdout
    if entropy_study is not None:
        from .entropy_profiles import MODELS, PROFILE_SIZE
        extra = entropy_study["results"]
        if (holdout is None or [r["method"] for r in extra] != list(MODELS)
                or any(sum(map(sum, r["matrix"])) != len(held) for r in extra)
                or any(sum(map(sum, r["matrix"])) != report["development"]
                       for r in entropy_study["cv"]["pooled"].values())):
            raise ValueError("Entropy study does not match the comparison")
        settings = {**holdout["settings"], "entropy_profile": {"columns": PROFILE_SIZE},
                    "entropy_hybrid": {"columns": 1024 + 512 + 30}}
        report["holdout"] = {**holdout, "settings": settings, "results": holdout["results"] + extra}
        report["entropy_cv"] = entropy_study["cv"]
    if matched_cv is not None:
        report["matched_cv"] = matched_cv
    with tempfile.NamedTemporaryFile(dir=out, suffix=".json", mode="w", encoding="utf-8", delete=False) as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
    Path(tmp.name).replace(out / "comparison.json")
    return report


def export_frontend(directory, report):
    """Save aggregate scores for the offline dashboard. Keep local prediction files private."""
    keys = ("development", "held_out", "unique_test", "classes", "doi", "radius",
            "representatives", "published", "knn_cv", "hybrid_cv", "holdout")
    public = {k: report[k] for k in keys}
    for key in ("entropy_cv", "matched_cv"):
        if key in report:
            public[key] = report[key]
    payload = json.dumps(public, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.js").write_text(
        "window.CT_STUDY = " + payload.replace("<", "\\u003c") + ";\n", encoding="utf-8")


def read_report(directory=DIRECTORY):
    report = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    if report["schema"] != 1 or tuple(report["classes"]) != LABELS:
        raise ValueError("Incompatible comparison report")
    return report


@lru_cache(maxsize=1)
def _load(directory, model_digest, cnn_digest):
    bundle, weights = directory / "representatives.joblib", directory / "cnn_weights.npz"
    for path, expected in ((bundle, model_digest), (weights, cnn_digest)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Comparison model files changed. Finish rerunning the notebook.")
    return joblib.load(bundle), weights


def compare_upload(content, directory=DIRECTORY):
    """Compute the four predeclared representative outputs on the same upload."""
    report = read_report(directory)
    models, weights = _load(directory, report["models_sha256"], report["weights_sha256"])
    pixels = np.rint(whole_input(read_image(content)) * 255).astype(np.uint8)
    radius = report["radius"] if report["radius"] is not None else np.inf
    direct, hand, layers = extract(pixels, caps=(3000,), radius=radius)
    arrays = {"direct": direct, "hand": hand, "layer_3000": layers.ravel()}
    results = []
    with threadpool_limits(limits=1, user_api="blas"):
        for method, name in MAIN:
            if method == "cnn":
                values = predict_cnn([cnn_input(pixels)], weights)[0]
            else:
                values = models[method, name].predict_proba(arrays[method][None, :])[0]
            results.append({"method": method, "classifier": name, "label": LABELS[values.argmax()],
                            "probabilities": dict(zip(LABELS, map(float, values)))})
    return {"predictions": results}
