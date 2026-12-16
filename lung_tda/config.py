"""Immutable, serializable extraction settings shared by training and inference."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class FeatureConfig:
    size: int = 512
    preprocessing: str = "baseline"
    backend: str = "cubical"
    betti_bins: int = 16
    min_persistence: float = 1 / 255
    median_size: int = 3
    clahe_clip: float = 0.01
    point_limit: int = 256
    landmarks: int = 128

    def __post_init__(self):
        if not 16 <= self.size <= 512:
            raise ValueError("size must be between 16 and 512")
        if self.preprocessing not in {"baseline", "enhanced"}:
            raise ValueError("preprocessing must be baseline or enhanced")
        if self.backend not in {"cubical", "pointcloud"}:
            raise ValueError("backend must be cubical or pointcloud")
        if not 4 <= self.betti_bins <= 128:
            raise ValueError("betti_bins must be between 4 and 128")
        if not 0 <= self.min_persistence < 1:
            raise ValueError("min_persistence must be in [0, 1)")
        if self.median_size not in {1, 3, 5} or not 0 < self.clahe_clip <= 1:
            raise ValueError("Invalid denoising or CLAHE settings")
        if not 8 <= self.landmarks <= self.point_limit <= 1024:
            raise ValueError("Require 8 <= landmarks <= point_limit <= 1024")

    def to_dict(self):
        return asdict(self)
