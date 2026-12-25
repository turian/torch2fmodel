"""Keep our functions eager when a caller uses torch.compile."""
from functools import wraps
import sys

import torch

_COMPILE_DISABLE_REASON = (
    "torch2fmodel executes eagerly to preserve its exact float64 reference profile "
    "and data-dependent frame selection"
)


def _skip_code_recursively(code) -> None:
    """Skip wrapper and callees in C++ eval_frame without importing torch._dynamo."""
    dynamo_c = getattr(torch._C, "_dynamo", None)
    eval_frame = getattr(dynamo_c, "eval_frame", None)
    set_strategy = getattr(eval_frame, "set_code_exec_strategy", None)
    strategy_cls = getattr(eval_frame, "_FrameExecStrategy", None)
    action_cls = getattr(eval_frame, "_FrameAction", None)
    if set_strategy is not None and strategy_cls is not None and action_cls is not None:
        try:
            set_strategy(code, strategy_cls(action_cls.SKIP, action_cls.SKIP))
        except (AttributeError, TypeError):
            pass


def _compiler_disable(fn):
    """Disable TorchDynamo lazily so importing torch2fmodel never imports torch._dynamo."""
    disabled = None

    @wraps(fn)
    def wrapper(*args, **kwargs):
        nonlocal disabled
        if sys.modules.get("torch._dynamo") is not None:
            target = disabled
            if target is None:
                target = torch.compiler.disable(fn, reason=_COMPILE_DISABLE_REASON)
                disabled = target
            return target(*args, **kwargs)
        return fn(*args, **kwargs)

    _skip_code_recursively(wrapper.__code__)
    # We leave out _torchdynamo_orig_callable. torch.compile(scorer) would follow it to fn and trace the scorer.
    wrapper._torchdynamo_disable = True  # type: ignore[attr-defined]
    wrapper._torchdynamo_disable_msg = _COMPILE_DISABLE_REASON  # type: ignore[attr-defined]
    wrapper._torchdynamo_disable_recursive = True  # type: ignore[attr-defined]
    return wrapper
