"""Auditable manifests and content-addressed feature caching."""
import csv
import hashlib
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import tempfile

import numpy as np

from .features import FEATURE_SCHEMA, extract_features
from .provenance import extraction_signature
from .preprocessing import read_image

LOGGER = logging.getLogger(__name__)
LABELS = ("benign", "malignant", "normal")
ALIASES = {"bengin cases": "benign", "benign cases": "benign", "benign": "benign",
           "malignant cases": "malignant", "malignant": "malignant",
           "normal cases": "normal", "normal": "normal"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def image_hash(path):
    image = read_image(path)
    return hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_manifest(image_root, destination):
    root, destination = Path(image_root).resolve(), Path(destination).resolve()
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    rows = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)
        if files and folder.name.lower() not in ALIASES:
            raise ValueError(f"Unrecognized class directory: {folder.name}")
        for path in files:
            rows.append({"path": str(path.resolve()), "label": ALIASES[folder.name.lower()],
                         "patient_id": "", "content_sha256": image_hash(path)})
    if not rows:
        raise ValueError("No supported images found")
    validate_rows(rows)
    write_csv(destination, rows)
    return rows


def validate_rows(rows):
    if not rows or {r["label"] for r in rows} != set(LABELS):
        raise ValueError("Manifest must contain benign, malignant, and normal images")
    paths, hashes = set(), {}
    for row in rows:
        if row["path"] in paths:
            raise ValueError(f"Duplicate manifest path: {row['path']}")
        paths.add(row["path"])
        digest = row["content_sha256"]
        if digest in hashes and hashes[digest] != row["label"]:
            raise ValueError("Identical decoded images have conflicting labels; resolve before training")
        hashes[digest] = row["label"]
    patients = [bool(r.get("patient_id", "").strip()) for r in rows]
    if any(patients) and not all(patients):
        raise ValueError("patient_id must be supplied for every row or left blank for every row")


def leakage_groups(rows):
    """Connected components link shared patient IDs AND exact decoded duplicates."""
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        keys = [("content", row["content_sha256"])]
        if row.get("whole_sha256"):
            keys.append(("whole", row["whole_sha256"]))
        if row.get("patient_id"):
            keys.append(("patient", row["patient_id"]))
        for key in keys:
            if key in seen:
                parents[find(i)] = find(seen[key])
            else:
                seen[key] = i
    return np.array([find(i) for i in range(len(rows))])


def _cached_vector(row, *, config, cache):
    key = hashlib.sha256(json.dumps([FEATURE_SCHEMA, extraction_signature(),
                                    row["content_sha256"], config.to_dict()], sort_keys=True).encode()).hexdigest()
    target = cache / f"{key}.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            return saved["names"].tolist(), saved["vector"]
    names, vector = extract_features(row["path"], config)
    # Publish only complete entries, including when two runs request the same image.
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        np.savez_compressed(temp_path, names=np.array(names), vector=vector)
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)
    return names, vector


def feature_matrix(rows, config, cache_dir, *, workers=1):
    if workers < 1:
        raise ValueError("workers must be positive")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    unique = {r["content_sha256"]: r for r in rows}
    extract_one = partial(_cached_vector, config=config, cache=cache)
    if workers == 1:
        results = map(extract_one, unique.values())
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(extract_one, unique.values()))
    vectors, expected_names = {}, None
    for digest, (names, vector) in zip(unique, results):
        if expected_names is not None and names != expected_names:
            raise ValueError("Feature schema differs between images")
        if vector.shape != (len(names),) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid features for image {digest}")
        expected_names = names
        vectors[digest] = vector
    LOGGER.info("Features ready for %d images (%d distinct)", len(rows), len(unique))
    return expected_names, np.vstack([vectors[r["content_sha256"]] for r in rows])
