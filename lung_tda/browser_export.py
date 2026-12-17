"""Export the development models for on-device inference. Run explicitly after Section 11.

This publishes labeled training descriptors for nearest neighbors. Never include image
bytes, file names, sample identifiers, test data or Python serialization in the bundle.
"""
import gzip
import json
from pathlib import Path
import struct

import numpy as np

from .data import LABELS
from .paper_features import CAPS, RADIUS


class Bundle:
    def __init__(self):
        self.data = bytearray()

    def put(self, array, dtype="f8"):
        values = np.ascontiguousarray(array, dtype="<" + dtype)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite model parameters")
        self.data.extend(bytes(-len(self.data) % 8))
        offset = len(self.data)
        self.data.extend(values.tobytes())
        return {"dtype": dtype, "offset": offset, "length": values.size}

    def save(self, path, meta):
        header = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
        prefix = struct.pack("<I", len(header)) + header
        content = prefix + bytes(-len(prefix) % 8) + self.data
        path.write_bytes(gzip.compress(content, compresslevel=6, mtime=0))


def forest(pack, estimator):
    nodes, roots = [], []
    for estimator_tree in estimator.estimators_:
        t = estimator_tree.tree_
        roots.append(len(nodes))
        for i, f in enumerate(t.feature):
            if f < 0:
                nodes.append([-1, *t.value[i, 0]])
            else:
                nodes.append([f, t.threshold[i], roots[-1] + t.children_left[i], roots[-1] + t.children_right[i]])
    return {"roots": roots, "nodes": pack.put(nodes)}


def boost(pack, estimator):
    learner = json.loads(estimator.get_booster().save_raw(raw_format="json"))["learner"]
    model = learner["gradient_booster"]["model"]
    nodes, roots = [], []
    for t in model["trees"]:
        roots.append(len(nodes))
        for f, value, left, right in zip(t["split_indices"], t["split_conditions"],
                                          t["left_children"], t["right_children"], strict=True):
            nodes.append([f if left >= 0 else -1, value, roots[-1]+left, roots[-1]+right])
    return {"roots": roots, "nodes": pack.put(nodes, "f4"), "classId": model["tree_info"],
            "base": float(learner["learner_model_param"]["base_score"])}


def export_models(directory, fitted, models, cnn_weights, radius=RADIUS):
    """Pass fitted, models and OUT / 'cnn_weights.npz' from the executed notebook."""
    if radius != 12 or tuple(CAPS) != (500, 800, 1000, 2000, 3000):
        raise ValueError("Browser extraction requires the study caps and 12-pixel radius")
    pack = Bundle()
    put = pack.put
    full = fitted["models"]["hybrid"][0]
    if tuple(full.classes_) != LABELS or len(models) != 28:
        raise ValueError("Unexpected schema")
    labels = full._y
    meta = dict(version=1, labels=put(labels, "u1"), classes=LABELS, paper={}, project={})
    for method, (m, columns, weights) in fitted["models"].items():
        np.testing.assert_array_equal(m._y, labels)
        meta["project"][method] = {"idx": columns.tolist(), "weights": weights.tolist()}
    for key, method, scale, names in (
        ("hybrid", "hybrid", fitted["scaler"], fitted["columns"]),
        ("grid", "whole_ripser", fitted["grid_scale"], fitted["grid_names"]),
    ):
        matrix = fitted["models"][method][0]._fit_X
        meta[key] = {"names": names, "mean": put(scale.mean_), "scale": put(scale.scale_), "x": put(matrix)}

    for key in ("direct", "hand", *(f"layer_{cap}" for cap in CAPS)):
        scale, nn = models[key, "KNN"].steps[0][1], models[key, "KNN"].steps[-1][1]
        np.testing.assert_array_equal(nn._y, labels)
        svm = models[key, "SVM"][-1]
        np.testing.assert_allclose(nn._fit_X[svm.support_], svm.support_vectors_, atol=1e-13)
        if key == "layer_3000":
            np.testing.assert_allclose(nn._fit_X, full._fit_X[:, 126:], atol=1e-12)
        meta["paper"][key] = {
            "mean": put(scale.mean_), "scale": put(scale.scale_),
            "x": put(nn._fit_X) if key != "layer_3000" else None,
            "k": nn.n_neighbors, "p": nn.p,
            "forest": forest(pack, models[key, "Random Forest"][-1]),
            "boost": boost(pack, models[key, "XGBoost"][-1]),
            "svm": {"support": put(svm.support_, "i4"), "coeff": put(svm.dual_coef_),
                    "counts": svm.n_support_.tolist(), "bias": svm.intercept_.tolist(),
                    "a": svm.probA_.tolist(), "b": svm.probB_.tolist(),
                    "gamma": svm._gamma, "kernel": svm.kernel, "degree": svm.degree},
        }
    with np.load(cnn_weights, allow_pickle=False) as archive:
        meta["cnn"] = [put(archive[f"arr_{i}"], "f4") for i in range(12)]
    pack.save(Path(directory) / "models-v1.bin", meta)


def export_profiles(directory, rows, train):
    """Export only the additional development descriptors. Verify the shared row order."""
    from .entropy_profiles import PROFILE_SIZE, TEXTURE_WEIGHT
    directory = Path(directory)
    raw = gzip.decompress((directory / "models-v1.bin").read_bytes())
    length = struct.unpack_from("<I", raw)[0]
    meta = json.loads(raw[4:4 + length])
    base = (length + 11) // 8 * 8

    def read(spec):
        return np.frombuffer(raw, dtype="<" + spec["dtype"], count=spec["length"],
                             offset=base + spec["offset"])

    if any(r["split"] != "development" or r["status"] != "accepted" for r in rows):
        raise ValueError("Only development descriptors may be exported")
    np.testing.assert_array_equal(read(meta["labels"]), [LABELS.index(r["label"]) for r in rows])
    hybrid = meta["hybrid"]
    values = read(hybrid["x"]).reshape(len(rows), -1) * read(hybrid["scale"]) + read(hybrid["mean"])
    np.testing.assert_allclose(train["layer"], values[:, 126:], atol=1e-10)
    np.testing.assert_allclose(train["texture"], values[:, :30], atol=1e-10)
    if train["profile"].shape != (len(rows), PROFILE_SIZE):
        raise ValueError("Unexpected profile shape")
    pack = Bundle()
    pack.save(directory / "profiles-v1.bin", dict(version=1, classes=LABELS, paper={},
              width=PROFILE_SIZE, weight=TEXTURE_WEIGHT, x=pack.put(train["profile"], "f4")))
