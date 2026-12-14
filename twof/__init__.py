"""Native PyTorch components of the McGill-calibrated two-feature model."""

from .frames import McGillFrames, mcgill_frames
from .reducers import adb_b, avg_mod_diff_1b
from .score import FeatureScore, score_from_features
from .temporal import TemporalSpread, temporal_spread

__all__ = ["McGillFrames", "mcgill_frames", "adb_b", "avg_mod_diff_1b", "FeatureScore", "score_from_features", "TemporalSpread", "temporal_spread"]
