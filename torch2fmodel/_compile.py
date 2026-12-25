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


# PyTorch compiles the pullback of torch.func.vjp and jacrev on its own when our eager score splits
# the compiled function. Before 2.12 its captured tensors then lose their history, and the result
# is zero without an error.
_LOSES_PULLBACK = torch.torch_version.TorchVersion(torch.__version__) < "2.12"


def _refuse_compiled_pullback() -> None:
    """Raise if torch.compile surrounds an outermost torch.func.vjp or jacrev that reaches us."""
    from torch._dynamo import eval_frame

    # Inside a forward-mode transform PyTorch does not compile the pullback, as in hessian.
    # The jacfwd in hessian also runs under vmap, so we skip vmap levels to find it.
    kinds = [level.key() for level in torch._C._functorch.get_interpreter_stack()]
    # test_no_backward_calls_apply_directly reads names, so a local named vmap would lead it to our vmap rules.
    vmap_kind, grad_kind = torch._C._functorch.TransformType.Vmap, torch._C._functorch.TransformType.Grad
    if next((kind for kind in kinds if kind != vmap_kind), None) != grad_kind:
        return
    pullback, compiled = False, None
    frame = sys._getframe(1)
    while frame is not None:
        # PyTorch renames the functions it splits, to torch_dynamo_resume_in_NAME_at_LINE.
        name = frame.f_code.co_name.removeprefix("torch_dynamo_resume_in_").split("_at_")[0]
        if name in ("_vjp_with_argnums", "grad_and_value_impl"):
            pullback, compiled = name == "_vjp_with_argnums", None  # jacrev calls the first too.
        elif compiled is None and name in ("_fn", "compile_wrapper"):
            # The nearest of torch.compile and torch.compiler.disable decides.
            if frame.f_code.co_filename == eval_frame.__file__:
                compiled = isinstance(frame.f_locals.get("self"), eval_frame.OptimizeContext)
        frame = frame.f_back
    if pullback and compiled:
        raise RuntimeError(
            f"PyTorch {torch.__version__} can return a zero gradient, without an error, from a compiled "
            "torch.func.jacrev or torch.func.vjp that reaches torch2fmodel. Use PyTorch 2.12 or later, "
            "use loss.backward() or torch.func.grad, or keep both this call and the function that "
            "torch.func.vjp returns out of torch.compile. Disabling compilation for torch.func.vjp alone can "
            "still give zeros, without this error. Call torch._dynamo.reset() before "
            "any other compiled jacrev or vjp in this process, which can be zero too."
        )


def _compiler_disable(fn):
    """Disable TorchDynamo lazily so importing torch2fmodel never imports torch._dynamo."""
    disabled = None

    @wraps(fn)
    def wrapper(*args, **kwargs):
        nonlocal disabled
        if sys.modules.get("torch._dynamo") is not None:
            if _LOSES_PULLBACK and torch._C._functorch.peek_interpreter_stack() is not None:
                _refuse_compiled_pullback()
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
