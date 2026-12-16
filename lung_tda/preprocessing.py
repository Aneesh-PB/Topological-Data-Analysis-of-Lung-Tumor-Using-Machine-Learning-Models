"""Deterministic per-image transforms, with no dataset-fitted state."""
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.ndimage import median_filter
from skimage import exposure
from skimage.transform import resize

from .config import FeatureConfig

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 16_000_000


def read_image(source: str | Path | bytes) -> np.ndarray:
    """Read a single 8-bit exported raster, preserving a common input contract."""
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Image must contain 1 byte to 20 MiB")
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG", "BMP", "TIFF"}:
                raise ValueError("Supported formats: JPEG, PNG, BMP, TIFF")
            if image.width * image.height > MAX_PIXELS or min(image.size) < 8:
                raise ValueError("Image dimensions are outside supported limits")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Only single-frame images are supported")
            if image.mode not in {"L", "RGB", "RGBA"}:
                raise ValueError("Expected an 8-bit grayscale or RGB raster; convert medical data explicitly")
            if image.mode == "RGBA" and image.getextrema()[3] != (255, 255):
                raise ValueError("Transparent images are unsupported")
            return np.asarray(ImageOps.exif_transpose(image).convert("L"), dtype=np.uint8).copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot decode image") from exc


def preprocess(image: np.ndarray, config: FeatureConfig) -> np.ndarray:
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a 2D uint8 grayscale image")
    x = image.astype(np.float64) / 255.0
    # Preserve aspect ratio. No unvalidated crop or lung/tumor segmentation.
    scale = config.size / max(x.shape)
    shape = tuple(max(1, int(round(n * scale))) for n in x.shape)
    x = resize(x, shape, anti_aliasing=True, preserve_range=True)
    if config.preprocessing == "enhanced" and np.ptp(x) > 1e-12:
        x = median_filter(x, size=config.median_size, mode="reflect")
        lo, hi = np.percentile(x, [1, 99])
        if hi > lo:
            x = np.clip((x - lo) / (hi - lo), 0, 1)
        if np.ptp(x) > 1e-12:
            x = exposure.equalize_adapthist(x, clip_limit=config.clahe_clip)
    padding = [(int((config.size - n) // 2), int((config.size - n + 1) // 2)) for n in x.shape]
    return np.clip(np.pad(x, padding, mode="edge"), 0, 1).astype(np.float64)
