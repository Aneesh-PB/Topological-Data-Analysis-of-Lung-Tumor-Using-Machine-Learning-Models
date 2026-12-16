"""Quality checks for whole-slice classification. No lung mask is applied."""
import cv2
import numpy as np

SIZE = 512
REASONS = {
    "low_resolution": "Use an original export at least 512 pixels wide and 512 pixels high.",
    "low_contrast": "The slice has too little intensity variation.",
    "severe_noise": "High-frequency noise exceeds the accepted range.",
    "blurred": "The slice has too little edge detail.",
}


class ScanRejected(ValueError):
    def __init__(self, status):
        self.status = status
        super().__init__(REASONS[status])


def checked_frame(image):
    """Check source pixels before fitting the full field of view to a black canvas."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a grayscale 8-bit image")
    height, width = image.shape
    if min(height, width) < SIZE:
        raise ScanRejected("low_resolution")
    if np.ptp(image) < 32:
        raise ScanRejected("low_contrast")
    # Second differences suppress smooth gradients. Exclude black margins and saturation.
    sample = image.astype(np.int16)
    detail = np.abs(np.diff(np.diff(sample, axis=0), axis=1))
    valid = (image[1:, 1:] > 22) & (image[1:, 1:] < 252)
    if valid.sum() < .03 * image.size:
        raise ScanRejected("low_contrast")
    if np.median(detail[valid]) > 22:
        raise ScanRejected("severe_noise")
    if image.shape == (SIZE, SIZE):
        frame = image
    else:
        scale = SIZE / max(height, width)
        h, w = max(1, round(height * scale)), max(1, round(width * scale))
        y, x = (SIZE - h) // 2, (SIZE - w) // 2
        frame = np.zeros((SIZE, SIZE), dtype=np.uint8)
        frame[y:y + h, x:x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    if cv2.Laplacian(frame, cv2.CV_32F).var() < 8:
        raise ScanRejected("blurred")
    return frame
