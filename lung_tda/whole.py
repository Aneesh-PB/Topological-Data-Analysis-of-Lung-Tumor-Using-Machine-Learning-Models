"""Quality checks and normalized full-frame inputs shared by both TDA backends."""
from functools import lru_cache
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .config import FeatureConfig
from .preprocessing import preprocess
from .segmentation import SIZE, ScanRejected, checked_frame


WHOLE_CONFIG = FeatureConfig(size=SIZE, preprocessing="baseline")
RIPSER_CONFIG = FeatureConfig(size=SIZE, preprocessing="baseline", backend="pointcloud",
                              point_limit=1024, landmarks=256)


@lru_cache(maxsize=1)
def quality_signature():
    digest = hashlib.sha256(cv2.__version__.encode())
    for filename in ("whole.py", "segmentation.py"):
        digest.update(Path(__file__).with_name(filename).read_bytes())
    return digest.hexdigest()


class WholeScanRejected(ScanRejected):
    def __init__(self, status):
        self.status = status
        messages = {
            "low_contrast": "The image has too little grayscale variation. Choose a higher-contrast export.",
            "signal_loss": "Too many near-black gaps in areas with visible detail. Choose a cleaner export.",
        }
        ValueError.__init__(self, messages[status])


def check_quality(image):
    """Check for flat, blurry, noisy, undersized or locally blacked-out exports."""
    try:
        frame = checked_frame(image)
    except ScanRejected as exc:
        if exc.status == "low_contrast":
            raise WholeScanRejected(exc.status) from exc
        raise
    # Detect scattered near-black pixels amid signal, ignoring the outer margins.
    # This is a quality heuristic only. No pixels are removed from the model input.
    density = cv2.boxFilter((frame > 20).astype(np.uint8), cv2.CV_32F, (31, 31))
    margin = round(SIZE * .15)
    dropout = (frame < 5) & (density > .70)
    if dropout[margin:-margin, margin:-margin].mean() > .01:
        raise WholeScanRejected("signal_loss")


def whole_input(image):
    check_quality(image)
    # Match the original whole-slice feature extractor, including aspect ratio.
    return preprocess(image, WHOLE_CONFIG)
