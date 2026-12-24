"""The context in which we build constant tables that every later call reuses."""
from contextlib import contextmanager, nullcontext

import torch

try:
    from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack as _leave_transforms
except ImportError:  # Private. Without it only a first call inside a nested transform misbehaves.
    _leave_transforms = nullcontext


@contextmanager
def _building_table():
    """Leave inference mode, autograd, CPU autocast and torch.func transforms.

    A tensor made inside a transform belongs to it. If we cached one, every later
    transform in the process would fail with an internal PyTorch error.
    """
    exit_inference = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
    with _leave_transforms(), exit_inference, torch.no_grad():
        with torch.amp.autocast(device_type="cpu", enabled=False):
            yield
