"""Fixed-length texture and persistent homology features; no label inputs."""
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from .config import FeatureConfig
from .preprocessing import preprocess, read_image

FEATURE_SCHEMA = "lung-features-v1"


def summarize_diagram(diagram, prefix, config, maximum=1.0):
    d = np.asarray(diagram, dtype=float).reshape(-1, 2)
    essential = int(np.isposinf(d[:, 1]).sum())
    finite = d[np.isfinite(d).all(axis=1)]
    finite = finite[(finite[:, 1] - finite[:, 0]) > config.min_persistence]
    life = finite[:, 1] - finite[:, 0]
    total = float(life.sum())
    entropy = float(-np.sum((life / total) * np.log(life / total))) if total > 0 else 0.0
    out = dict(zip(
        ["count", "essential", "total", "mean", "std", "max", "entropy", "normalized_entropy"],
        [len(life), essential, total, float(life.mean()) if len(life) else 0,
         float(life.std()) if len(life) else 0, float(life.max()) if len(life) else 0,
         entropy, entropy / np.log(len(life)) if len(life) > 1 else 0],
    ))
    # Curves summarize finite bars only. Essential bars are counted separately.
    for i, t in enumerate(np.linspace(0, maximum, config.betti_bins)):
        out[f"betti_{i:03d}"] = int(((finite[:, 0] <= t) & (t < finite[:, 1])).sum())
    return {f"{prefix}_{k}": float(v) for k, v in out.items()}


def tda_features(image, config):
    out = {}
    if config.backend == "cubical":
        import gudhi
        for name, field in [("sublevel", image), ("superlevel", 1 - image)]:
            complex_ = gudhi.CubicalComplex(top_dimensional_cells=field)
            complex_.compute_persistence(homology_coeff_field=2, min_persistence=config.min_persistence)
            for dimension in (0, 1):
                out.update(summarize_diagram(complex_.persistence_intervals_in_dimension(dimension),
                                            f"tda_{name}_h{dimension}", config))
    else:
        from ripser import ripser
        # Deterministic spatial grid, with intensity as the third coordinate.
        # This differs intentionally from the legacy per-intensity point clouds.
        side = int(np.sqrt(config.point_limit))
        index = np.linspace(0, image.shape[0] - 1, side).round().astype(int)
        yy, xx = np.meshgrid(index, index, indexing="ij")
        points = np.column_stack([yy.ravel() / (image.shape[0] - 1),
                                  xx.ravel() / (image.shape[1] - 1), image[yy, xx].ravel()])
        diagrams = ripser(points, maxdim=1, n_perm=min(config.landmarks, len(points)))["dgms"]
        for dimension, diagram in enumerate(diagrams):
            out.update(summarize_diagram(diagram, f"tda_pointcloud_h{dimension}", config, np.sqrt(3)))
    return out


def texture_features(image):
    out = {"texture_mean": float(image.mean()), "texture_std": float(image.std())}
    for q in [10, 25, 50, 75, 90]:
        out[f"texture_p{q}"] = float(np.percentile(image, q))
    hist, _ = np.histogram(image, bins=32, range=(0, 1))
    p = hist[hist > 0] / image.size
    out["texture_entropy"] = float(-np.sum(p * np.log(p)))
    quantized = np.minimum((image * 32).astype(np.uint8), 31)
    glcm = graycomatrix(quantized, distances=[1, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                       levels=32, symmetric=True, normed=True)
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        values = graycoprops(glcm, prop)
        out[f"texture_glcm_{prop}_mean"] = float(values.mean())
        out[f"texture_glcm_{prop}_std"] = float(values.std())
    lbp = local_binary_pattern(np.round(image * 255).astype(np.uint8), 8, 1, method="uniform")
    counts, _ = np.histogram(lbp, bins=np.arange(11), density=False)
    out.update({f"texture_lbp_{i}": float(v / image.size) for i, v in enumerate(counts)})
    return out


def extract_features(source, config: FeatureConfig):
    image = preprocess(read_image(source), config)
    values = {**texture_features(image), **tda_features(image, config)}
    names = sorted(values)
    vector = np.array([values[name] for name in names], dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError("Feature extraction produced non-finite values")
    return names, vector
