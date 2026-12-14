"""Native PyTorch components of the McGill-calibrated two-feature model."""

from .score import FeatureScore, score_from_features
from .temporal import TemporalSpread, temporal_spread

__all__ = ["FeatureScore", "score_from_features", "TemporalSpread", "temporal_spread"]
