"""Project extensions to two global entropies. The published method stays unchanged."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from .data import LABELS, write_csv
from .hybrid_tuning import changes
from .paper_features import entropy, image_diagrams
from .paper_study import make_classifier, scores

WIDTHS = (1, 4, 16)
PROFILE_SIZE = sum(4 * (256 // width) for width in WIDTHS)
MODELS = ("entropy_profile", "entropy_hybrid")
TEXTURE_WEIGHT = 0.25


def profile(diagrams):
    """Shannon entropy of lifetimes grouped by birth or death, per dimension and scale."""
    blocks = []
    for width in WIDTHS:
        for axis in (0, 1):
            for diagram in diagrams:
                pair = np.rint(diagram * 255).astype(np.int32)
                lengths = pair[:, 1] - pair[:, 0]
                keep = lengths > 0
                group = pair[keep, axis] // width
                life = lengths[keep].astype(float)
                mass = np.bincount(group, weights=life, minlength=256 // width)
                terms = np.bincount(group, weights=life * np.log(life), minlength=len(mass))
                # H = log(sum L) - sum(L log L) / sum L. Empty bins carry no entropy.
                mass[mass == 0] = 1
                blocks.append(np.log(mass) - terms / mass)
    return np.concatenate(blocks)


def _extract(item):
    digest, path, target = item
    with Image.open(path) as image:
        pixels = np.asarray(image)
    if pixels.shape != (512, 512) or sha256(pixels.tobytes()).hexdigest() != digest:
        raise ValueError("Expected the original processed whole slice")
    pairs = image_diagrams(pixels)
    np.savez(target, values=profile(pairs), direct=[entropy(d) for d in pairs])


def extract(rows, base, cache, direct, workers=4):
    """Recompute global entropy from the same diagrams as a cross-check on every slice."""
    from . import paper_features
    from importlib.metadata import version
    digest = sha256(Path(__file__).read_bytes() + Path(paper_features.__file__).read_bytes()
                    + version("cripser").encode()).hexdigest()[:16]
    folder = Path(cache) / digest
    folder.mkdir(parents=True, exist_ok=True)
    unique = {r["pixel_hash"]: Path(base) / r["output"] for r in rows}
    todo = [(key, path, folder / (key + ".npz")) for key, path in unique.items()
            if not (folder / (key + ".npz")).exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_extract, todo))
    x = np.empty((len(rows), PROFILE_SIZE))
    for i, row in enumerate(rows):
        with np.load(folder / (row["pixel_hash"] + ".npz"), allow_pickle=False) as data:
            np.testing.assert_allclose(data["direct"], direct[i], atol=1e-10, rtol=0)
            x[i] = data["values"]
    if not np.isfinite(x).all():
        raise ValueError("Invalid profile")
    return x


def matrices(profiles, layer, texture):
    if (profiles.shape != (len(layer), PROFILE_SIZE) or layer.shape[1:] != (512,)
            or texture.shape != (len(layer), 30)):
        raise ValueError("Unexpected feature dimensions")
    return {"profile": profiles, "layer": layer, "texture": texture}


def predict(train, query, y):
    """One nearest neighbor. Each row of the output is a vote, not confidence."""
    def distance(key, width, scale=False):
        x, q = train[key][:, :width], query[key][:, :width]
        if scale:
            scaler = StandardScaler().fit(x)
            x, q = scaler.transform(x), scaler.transform(q)
        return cdist(q, x, "cityblock") / width
    direct = cdist(query["profile"], train["profile"], "sqeuclidean")
    mixed = (distance("profile", 1024) + distance("layer", 512)
             + TEXTURE_WEIGHT * distance("texture", 30, scale=True))
    return {name: np.eye(3)[y[d.argmin(axis=1)]] for name, d in zip(MODELS, (direct, mixed))}


def development(rows, folds, data, direct, cnn_prob):
    if (set(folds) != {0, 1, 2} or len(rows) != len(folds)
            or any(r["split"] != "development" or r["status"] != "accepted" for r in rows)):
        raise ValueError("Expected the three screened development folds")
    truth = np.array([LABELS.index(r["label"]) for r in rows])
    groups = np.array([r["pixel_hash"] for r in rows])
    outputs = {name: np.empty((len(rows), 3)) for name in ("direct", *MODELS)}
    outputs["cnn"] = cnn_prob
    reports = []
    for k in range(3):
        tr, va = folds != k, folds == k
        if set(groups[tr]) & set(groups[va]):
            raise ValueError("Duplicate slice in two folds")
        baseline = make_classifier("KNN", "direct").fit(direct[tr], truth[tr])
        outputs["direct"][va] = baseline.predict_proba(direct[va])
        preds = predict({n: x[tr] for n, x in data.items()}, {n: x[va] for n, x in data.items()}, truth[tr])
        for name in MODELS:
            outputs[name][va] = preds[name]
        reports.append({name: scores(truth[va], p[va]) for name, p in outputs.items()})
    return {"folds": reports, "pooled": {name: scores(truth, p) for name, p in outputs.items()}}


def evaluate(dev, held, train, test, combined, cnn, output):
    """Score both frozen extensions, paired on the same rows as the CNN and hybrid."""
    if (not dev or not held or any(r["status"] != "accepted" for r in dev + held)
            or any(r["split"] != "development" for r in dev)
            or any(r["split"] != "test" for r in held)
            or {r["pixel_hash"] for r in dev} & {r["pixel_hash"] for r in held}):
        raise ValueError("Invalid or overlapping partitions")
    y = np.array([LABELS.index(r["label"]) for r in dev])
    truth = np.array([LABELS.index(r["label"]) for r in held])
    start = perf_counter()
    predictions = predict(train, test, y)
    elapsed = perf_counter() - start
    cases, results = [], []
    for name, p in predictions.items():
        pred = p.argmax(1)
        results.append({"method": name, "classifier": "1-NN", **scores(truth, p),
                        **changes(truth, pred, combined.argmax(1)),
                        "vs_cnn": changes(truth, cnn.argmax(1), pred)})
        for r, label, prob in zip(held, pred, p, strict=True):
            cases.append({"image": Path(r["path"]).name, "pixel_hash": r["pixel_hash"],
                          "actual": r["label"], "method": name, "classifier": "1-NN",
                          "predicted": LABELS[label], **dict(zip(LABELS, prob))})
    write_csv(output / "entropy_predictions.csv", cases)
    return {"results": results, "joint_seconds": elapsed}
