"""Whole-slice feature definitions for the AppliedMath comparison."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

CAPS = (500, 800, 1000, 2000, 3000)
RADIUS = 12.0
SEED = 42
HAND_NAMES = ("perimeter", "area", "eccentricity", "solidity", "compactness",
              "contrast", "energy", "homogeneity", "correlation", "mean", "std")


def entropy(diagram):
    """Shannon entropy in nats of finite, strictly positive bar lengths."""
    d = np.asarray(diagram, dtype=float).reshape(-1, 2)
    length = d[:, 1] - d[:, 0]
    length = length[np.isfinite(length) & (length > 1e-10)]
    if length.size < 2:
        return 0.
    p = length / length.sum()
    return float(-p @ np.log(p))


def image_diagrams(pixels):
    # Cripser uses the vertex construction. Its essential bar uses DBL_MAX.
    import cripser
    pairs = cripser.computePH(pixels.astype(np.float64) / 255, maxdim=1, location="none")
    return [pairs[(pairs[:, 0] == dim) & (pairs[:, 2] <= 1.), 1:3] for dim in (0, 1)]


def handcrafted(pixels):
    """Shape of the largest bright outline, full-image GLCM and intensity."""
    from skimage.feature import graycomatrix, graycoprops
    contours, _ = cv2.findContours((pixels >= 128).astype("uint8"), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    shape = np.zeros(5)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area > 0:
            perimeter = cv2.arcLength(contour, True)
            moments = cv2.moments(contour)
            minor, major = np.linalg.eigvalsh([[moments["mu20"], moments["mu11"]],
                                               [moments["mu11"], moments["mu02"]]])
            eccentricity = np.sqrt(np.clip(1 - minor / major, 0., 1.)) if major > 0 else 0.
            shape = [perimeter, area, eccentricity, area / cv2.contourArea(cv2.convexHull(contour)),
                     perimeter**2 / (4 * np.pi * area)]
    matrix = graycomatrix(pixels, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    texture = [graycoprops(matrix, prop)[0, 0] for prop in HAND_NAMES[5:9]]
    return np.array([*shape, *texture, pixels.mean() / 255, pixels.std() / 255])


def layer_points(pixels, seed=SEED):
    """Produce one uniformly shuffled, nested sample per nonempty intensity."""
    order = np.argsort(pixels.ravel(), kind="stable")
    counts = np.bincount(pixels.ravel(), minlength=256)
    rng = np.random.default_rng(seed)
    for intensity, indices in enumerate(np.split(order, np.cumsum(counts)[:-1])):
        if indices.size == 0:
            continue
        if indices.size > CAPS[0]:
            indices = rng.choice(indices, min(len(indices), CAPS[-1]), replace=False)
        y, x = np.divmod(indices, pixels.shape[1])
        yield intensity, np.column_stack([x, y])


def layer_diagrams(points, radius=RADIUS):
    """Vietoris–Rips over F2. GUDHI uses its Ripser backend for H0/H1."""
    from gudhi.sklearn.rips_persistence import RipsPersistence
    if len(points) < 2:
        return [np.empty((0, 2)), np.empty((0, 2))]
    return RipsPersistence([0, 1], threshold=radius, homology_coeff_field=2).fit_transform([points])[0]


def layer_profiles(pixels, caps=CAPS, radius=RADIUS):
    """One H0 and H1 entropy per integer layer. Reuse identical small layers."""
    profiles = np.zeros((len(caps), 256, 2), dtype=np.float64)
    for intensity, points in layer_points(pixels):
        last_size = 0
        for i, cap in enumerate(caps):
            n = min(len(points), cap)
            if n != last_size:
                pair = [entropy(d) for d in layer_diagrams(points[:n], radius)]
                last_size = n
            profiles[i, intensity] = pair
    return profiles


def extract(pixels, caps=CAPS, radius=RADIUS):
    if pixels.shape != (512, 512) or pixels.dtype != np.uint8:
        raise ValueError("Expected a 512 × 512 uint8 whole slice")
    return (np.array([entropy(d) for d in image_diagrams(pixels)]),
            handcrafted(pixels), layer_profiles(pixels, caps, radius))


def _one(item, directory, radius):
    digest, source = item
    path = directory / (digest + ".npz")
    if not path.exists():
        start = perf_counter()
        with Image.open(source) as image:
            pixels = np.array(image)
        if hashlib.sha256(pixels.tobytes()).hexdigest() != digest:
            raise ValueError(f"Changed PNG at {source}")
        direct, hand, layers = extract(pixels, radius=radius)
        if not all(np.isfinite(x).all() for x in (direct, hand, layers)):
            raise ValueError(f"Nonfinite features at {source}")
        import tempfile
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as tmp:
            np.savez(tmp, direct=direct, hand=hand, layers=layers, seconds=perf_counter() - start)
        Path(tmp.name).replace(path)
    return digest


def cache_path(cache, radius=RADIUS):
    import gudhi, scipy, skimage
    from importlib.metadata import version
    tag = (radius, cv2.__version__, version("cripser"), gudhi.__version__, np.__version__,
           scipy.__version__, skimage.__version__)
    key = hashlib.sha256(Path(__file__).read_bytes() + repr(tag).encode()).hexdigest()[:16]
    return Path(cache) / key


def feature_arrays(rows, root, cache, workers=4, radius=RADIUS):
    """Cache label-free measurements by content. Preserve source order and duplicates."""
    directory = cache_path(cache, radius)
    directory.mkdir(parents=True, exist_ok=True)
    unique = {r["pixel_hash"]: Path(root) / r["output"] for r in rows}
    missing = [pair for pair in unique.items() if not (directory / (pair[0] + ".npz")).exists()]
    print(f"{len(unique)} unique inputs, {len(missing)} to extract", flush=True)
    if missing:
        fn = partial(_one, directory=directory, radius=radius)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(fn, missing), start=1):
                if i % 50 == 0 or i == len(missing):
                    print(f"Extracted {i}/{len(missing)}", flush=True)
    matrices = {k: [] for k in ("direct", "hand", "layers")}
    for r in rows:
        with np.load(directory / (r["pixel_hash"] + ".npz"), allow_pickle=False) as data:
            for name in matrices:
                matrices[name].append(data[name])
    return {k: np.stack(v) for k, v in matrices.items()}
