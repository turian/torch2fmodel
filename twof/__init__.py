"""Native PyTorch components of the McGill-calibrated two-feature model."""

from .score import FeatureScore, score_from_features

__all__ = ["FeatureScore", "score_from_features"]
