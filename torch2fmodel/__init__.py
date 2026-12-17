"""Native PyTorch components of the McGill-calibrated two-feature model."""

from .batch import features_batch, score_batch
from .functional import two_f_model
from .frames import McGillFrames, mcgill_frames
from .read_plan import McGillRead, McGillReadPlan, mcgill_read_plan
from .reducers import adb_b, avg_mod_diff_1b
from .score import FeatureScore, score_from_features
from .temporal import TemporalSpread, temporal_spread
from .waveform import WaveformFeatures, features, score

__all__ = [
    "two_f_model", "TwoFModel",
    "McGillFrames", "mcgill_frames", "McGillRead", "McGillReadPlan", "mcgill_read_plan",
    "adb_b", "avg_mod_diff_1b", "FeatureScore", "score_from_features", "TemporalSpread",
    "temporal_spread", "WaveformFeatures", "features", "score", "features_batch", "score_batch",
]


def __getattr__(name: str):
    if name == "TwoFModel":
        from .metric import TwoFModel

        globals()["TwoFModel"] = TwoFModel
        return TwoFModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
