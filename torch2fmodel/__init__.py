"""Native PyTorch implementation of the 2f-model perceptual audio quality score."""

from .functional import ShortClipWarning, TwoFModelDetails, two_f_model, two_f_model_details

__all__ = [
    "two_f_model",
    "two_f_model_details",
    "TwoFModelDetails",
    "TwoFModel",
    "ShortClipWarning",
]


def __getattr__(name: str):
    if name == "TwoFModel":
        from .metric import TwoFModel

        globals()["TwoFModel"] = TwoFModel
        return TwoFModel
    if name == "__version__":
        from importlib import metadata

        try:
            ver = metadata.version("torch2fmodel")
        except metadata.PackageNotFoundError:
            ver = "0+unknown"
        globals()["__version__"] = ver
        return ver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | {"__version__"})
