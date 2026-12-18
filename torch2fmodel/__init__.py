"""Native PyTorch implementation of the 2f-model perceptual audio quality score."""

from .functional import TwoFModelDetails, two_f_model, two_f_model_details

__all__ = [
    "two_f_model",
    "two_f_model_details",
    "TwoFModelDetails",
    "TwoFModel",
    "__version__",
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
            ver = "0.9.4"
        globals()["__version__"] = ver
        return ver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
