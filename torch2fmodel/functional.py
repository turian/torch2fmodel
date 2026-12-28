"""Prediction-first scoring and keyword-only diagnostics for normalized PyTorch waveforms."""

from math import prod
import sys
from typing import NamedTuple
import warnings

import torch

from .batch import _BatchPrecursors, _check_chunk_frames, _score_details_batch, score_batch
from .read_plan import _check_sample_rate
from .reducers import (MODULATION_DELAY_FRAMES, _check_supported_device, _cuda_device_guard, _keep_outer_forward_mode,
                       _outside_functionalize, _primals, _reject_vmap)
from .score import _compiler_disable


class _NanRows(torch.autograd.Function):
    """Fill missing rows with NaN, in the value and in every derivative of it.

    A constant NaN would have a zero derivative. A row that the loss does not
    read gets a zero cotangent and stays zero, so masked reductions still work.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(clipped: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        return clipped.masked_fill(missing, float("nan"))

    @staticmethod
    def setup_context(ctx, inputs, output):
        # Under vmap, PyTorch assumes that both lists hold the same tensors.
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad):
        _, missing = ctx.saved_tensors
        marked = torch.where(grad != 0, float("nan"), 0.0).to(grad)
        return torch.where(missing, marked, grad), None

    @staticmethod
    def jvp(ctx, dclipped, _):
        clipped, missing = ctx.saved_tensors
        with _keep_outer_forward_mode():
            clipped, = _primals(clipped)
            # NaN times the score keeps later forward derivatives NaN too.
            factor = torch.where(missing, float("nan"), 0.0).to(clipped)
            return dclipped + torch.expm1(clipped * factor)


class _MissingRows(torch.autograd.Function):
    """Return clipped scores, and hand a NaN cotangent on a missing row to its waveform.

    No sample of a missing row contributes to its score, so the NaN that
    ``_NanRows`` sends back would otherwise stop before the waveform.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(clipped: torch.Tensor, lanes: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        return clipped.clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs[1:])
        ctx.save_for_forward(*inputs[1:])

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad):
        lanes, missing = ctx.saved_tensors
        factor = torch.where(missing & grad.isnan(), float("nan"), 0.0).to(lanes)
        # Zero with a zero derivative elsewhere. On a marked row every order is NaN.
        return grad, torch.expm1(lanes * factor[:, None, None]), None

    @staticmethod
    def jvp(ctx, dclipped, dlanes, _):
        return dclipped.clone()


@_outside_functionalize
def _score_or_nan(clipped: torch.Tensor, has_active_reference: torch.Tensor) -> torch.Tensor:
    return _NanRows.apply(clipped, ~has_active_reference)


class TwoFModelDetails(NamedTuple):
    """Detailed 2f-model scores, features, and reference-activity coverage per example.

    All fields share the leading example shape (scalar for a single clip) and
    reside on the input device. ``raw``, ``clipped``, ``avg_mod_diff_1b``, and
    ``adb_b`` are ``float64`` tensors preserving local branch-conditioned
    gradients with respect to ``degraded``. ``active_frames`` (``int64``) gives
    the number of McGill retained reference frames, and
    ``has_active_reference`` (``bool``) is ``active_frames > 0`` so callers can
    filter silent or inactive references while preserving exact historical
    ``mcgill_v1r0_audiolabs2020`` ``raw`` and ``clipped`` parity.

    Releases after 0.9.6 add three helpers beside the six tuple fields.
    ``profile`` names that frame rule and calibration. ``score_or_nan`` is
    ``clipped`` with NaN for every example that retained no frames, and NaN
    derivatives of those entries with respect to their ``degraded`` samples.
    ``require_score()`` returns ``clipped``, and raises ``ValueError`` if any
    example retained none.
    """

    raw: torch.Tensor
    clipped: torch.Tensor
    avg_mod_diff_1b: torch.Tensor
    adb_b: torch.Tensor
    active_frames: torch.Tensor
    has_active_reference: torch.Tensor

    @property
    def profile(self) -> str:
        """Identify the historical frame rule and score calibration."""
        return "mcgill_v1r0_audiolabs2020"

    @property
    def score_or_nan(self) -> torch.Tensor:
        """Keep each clipped score with retained frames. Mark zero-frame rows NaN.

        The validity mask is ``has_active_reference``. Nonempty coverage can
        still exclude part of a clip. Use ``clipped`` for historical replication.
        A loss that reads a NaN entry gets NaN derivatives for that example's
        waveform. Indexing it out, or ``nanmean``, leaves them zero.
        """
        return _score_or_nan(self.clipped, self.has_active_reference)

    def require_score(self) -> torch.Tensor:
        """Return clipped scores only if every example retained at least one frame.

        Raise ValueError for any missing measurement, including a single
        unsupported clip. Checking the mask synchronizes a CUDA result.
        """
        if not self.has_active_reference.all():
            raise ValueError(
                "No retained reference frames for at least one example. "
                "Inspect score_or_nan and has_active_reference before aggregating."
            )
        return self.clipped


class _AnalysisCoverage(NamedTuple):
    """Per-example observations of the historical score's effective input."""

    modulation_eligible_frames: torch.Tensor
    detected_frames: torch.Tensor
    last_examined_sample: torch.Tensor
    unexamined_prediction_energy: torch.Tensor
    clipping_status: torch.Tensor


def _clipping_status(value: torch.Tensor) -> torch.Tensor:
    # -2 below zero, -1 at zero, 0 interior, +1 at 100, +2 above 100.
    return ((value > 100).long() + (value >= 100).long()
            - (value < 0).long() - (value <= 0).long())


def _analysis_coverage(rows: _BatchPrecursors, raw: torch.Tensor, degraded: torch.Tensor,
                       channel_dim: int | None) -> _AnalysisCoverage:
    # All ear-model updates start at file origin, including preroll. Completed
    # batch lanes can still be transformed in the final tile, but the masked
    # extra frames cannot affect their scores.
    audio = degraded.detach()
    audio = audio.unsqueeze(-2) if channel_dim is None else audio.movedim(channel_dim, -2)
    length = audio.shape[-1]
    ends = [min(length, (plan.retained.stop + 1) * 1024) if plan.retained else 0
            for plan in rows.plans]
    # Slice only the suffix, without materializing a mask or subtracting
    # two potentially large prefix sums. Use the original normalized input.
    energy = torch.stack([clip[:, end:].double().square().sum()
                          for clip, end in zip(audio.reshape(len(ends), -1, length), ends, strict=True)])
    return _AnalysisCoverage(
        rows.eligible_mask.sum(-1).reshape(raw.shape),
        (rows.retained_mask & (rows.probability > 0.5)).sum(-1).reshape(raw.shape),
        torch.tensor(ends, device=raw.device, dtype=torch.long).reshape(raw.shape) - 1,
        energy.reshape(raw.shape),
        _clipping_status(raw.detach()),
    )


class _ShortClipText(str):
    """Text that Python's warning registry takes for the same message at every clip length.

    Python shows a warning once per calling line and text. Our text names the clip length, so
    without this a loop over clips of many lengths would show it again for each one.
    """

    __slots__ = ()

    def __eq__(self, other):
        return isinstance(other, _ShortClipText) or str.__eq__(self, other)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(_ShortClipText)


class ShortClipWarning(UserWarning):
    """The clip is shorter than 2 seconds, so AvgModDiff1B skips more than a quarter of it.

    One of the two features of the 2f-model skips the first 24 frames, 0.512 s, of every
    file. We match McGill's program here, so the score is the historical one. Silence this
    with ``warnings.filterwarnings("ignore", category=torch2fmodel.ShortClipWarning)``.
    """

    def __str__(self) -> str:
        return _ShortClipText(super().__str__())


_SHORT_CLIP_SAMPLES = 96_000


def _warn_short_clip(samples: int) -> None:
    """Warn at the caller's line. We read the clip length only, never a sample."""
    # torch.export passes a symbol for a length that may vary. Comparing it would fix the length.
    if type(samples) is not int or samples >= _SHORT_CLIP_SAMPLES:
        return
    skipped = MODULATION_DELAY_FRAMES * 1024
    # Frame 24 exists once its first 1,024 samples do.
    left = f"only the last {(samples - skipped) / 48_000:.2f} s" if samples >= skipped + 1024 else "nothing"
    # warnings.warn(skip_file_prefixes=...) needs Python 3.12.
    level, frame = 1, sys._getframe()
    while frame.f_back and str(frame.f_globals.get("__name__")).partition(".")[0] in (
            "torch2fmodel", "torch", "torchmetrics"):
        level, frame = level + 1, frame.f_back
    # As a Warning, not a string: the registry then reads our __str__.
    warnings.warn(ShortClipWarning(
        f"Short clip of {samples / 48_000:.2f} s ({samples:,} samples): one of the two 2f features, AvgModDiff1B, "
        f"skips the first 0.51 s of a file, which leaves it {left} here. The score still matches McGill's program. See "
        "https://github.com/turian/torch2fmodel#the-good-the-bad-and-the-ugly"
    ), stacklevel=level)


def _check_fs(fs: int) -> None:
    _check_sample_rate(fs, name="fs")


def _prepare_normalized(
    preds: torch.Tensor,
    target: torch.Tensor,
    *,
    fs: int,
    channel_dim: int | None,
    chunk_frames: int,
    preds_name: str,
    target_name: str,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...], torch.device]:
    _check_fs(fs)
    _check_chunk_frames(chunk_frames)
    if torch.jit.is_tracing():
        # A trace keeps the example's frame selection, so later inputs score wrongly.
        raise RuntimeError("torch2fmodel does not support torch.jit.trace; call the scorer eagerly")
    _reject_vmap(preds, target)
    for name, value in ((preds_name, preds), (target_name, target)):
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.is_nested
                or value.dtype not in (torch.float32, torch.float64)):
            raise TypeError(f"{name} must be a dense float32 or float64 waveform")
    if preds.shape != target.shape or preds.ndim == 0 or preds.numel() == 0:
        raise ValueError("Expected matching nonempty (..., time) waveforms")
    _check_supported_device(preds.device)
    _check_supported_device(target.device)
    if preds.device != target.device:
        raise ValueError("Both inputs must share a CPU or CUDA device")
    if channel_dim is None:
        preds, target = preds.unsqueeze(-2), target.unsqueeze(-2)
    else:
        if (type(channel_dim) is not int or not -preds.ndim <= channel_dim < preds.ndim
                or channel_dim % preds.ndim == preds.ndim - 1
                or preds.size(channel_dim) not in (1, 2)):
            raise ValueError("channel_dim must select one or two channels before the time axis")
        preds, target = preds.movedim(channel_dim, -2), target.movedim(channel_dim, -2)

    device = preds.device
    with _cuda_device_guard(device), torch.amp.autocast(device_type=device.type, enabled=False):
        if not ((preds.abs() <= 1).all() & (target.abs() <= 1).all()):
            raise ValueError("Normalized samples must be finite and in [-1, 1]")
        _warn_short_clip(preds.shape[-1])

        shape = tuple(preds.shape[:-2])
        batch = (prod(shape), *preds.shape[-2:])
        reference = (target.detach().reshape(batch).double() * 32768).round().clamp_max(32767).short()
        estimate = preds.reshape(batch).double() * 32768
        # Unlike clamp_max, whose derivative at the limit depends on the Torch
        # version, this always passes the inward derivative at exactly 32767.
        estimate = estimate.masked_fill(estimate > 32767, 32767)
        return reference, estimate, shape, device


@_compiler_disable
@_outside_functionalize
def two_f_model(
    preds: torch.Tensor,
    target: torch.Tensor,
    fs: int = 48_000,
    *,
    channel_dim: int | None = None,
    chunk_frames: int = 16,
) -> torch.Tensor:
    """Return clipped 2f perceptual quality per example for aligned 48 kHz audio.

    Follows the PyTorch/TorchMetrics ``(preds, target)`` convention: pass the
    predicted/degraded audio first and the clean reference second. Higher
    scores on ``[0, 100]`` indicate better predicted quality when the reference
    retains active frames; inspect ``two_f_model_details(reference=target,
    degraded=preds, ...)`` to check ``active_frames`` and
    ``has_active_reference`` before averaging across clips that may include
    silent or near-silent references.

    ``fs`` describes the actual samples (48,000 Hz required; resample the
    aligned pair together before calling if needed). Both inputs have shape
    ``(..., time)``, dtype ``float32`` or ``float64``, and values in ``[-1, 1]``.
    Each leading index denotes a separate mono example unless ``channel_dim``
    identifies a joint mono/stereo axis. For ``(B, C, T)`` use
    ``channel_dim=-2`` to produce ``(B,)``. Other leading axes preserve their
    order.

    We scale by 32,768 in ``float64``, saturate the positive endpoint at 32,767,
    and round the fixed target to nearest-even PCM16. Predictions retain
    fractional counts and local gradients through the selected branches. The
    score is flat for a prediction sample in ``(32767/32768, 1]``, so that
    sample receives zero gradient. If your optimizer projects onto the valid
    range, project onto ``[-1, 32767/32768]``: the scores are identical and
    samples at that upper bound keep their inward gradient. Releases 0.9.2
    through 0.9.6 passed an inward gradient here. If you project to 1 and
    optimize 2f alone, samples that reach 1 stay there.
    We support ``torch.func.grad``, ``vjp``, ``jacrev``, and ``hessian``, and
    reject ``torch.func.vmap``; pass batched waveforms directly to
    ``two_f_model`` or ``two_f_model_details`` instead. Under
    ``torch.compile``, scoring executes eagerly across a clean graph break
    (``fullgraph=True`` raises an unsupported graph-break error).
    ``torch.jit.trace`` would record one input's frame selection as constants,
    so scoring raises ``RuntimeError`` while tracing.

    Clips shorter than 2 seconds give a ``ShortClipWarning``, because one of the
    two features skips the first 0.512 s.
    """
    reference, estimate, shape, device = _prepare_normalized(
        preds,
        target,
        fs=fs,
        channel_dim=channel_dim,
        chunk_frames=chunk_frames,
        preds_name="preds",
        target_name="target",
    )
    with _cuda_device_guard(device), torch.amp.autocast(device_type=device.type, enabled=False):
        scores = score_batch(reference, estimate, sample_rate=fs, chunk_frames=chunk_frames)
        return scores.clipped.reshape(shape)


def _details(
    reference: torch.Tensor,
    degraded: torch.Tensor,
    *,
    fs: int,
    channel_dim: int | None,
    chunk_frames: int,
    return_coverage: bool = False,
    straight_through: bool = False,
) -> TwoFModelDetails | tuple[TwoFModelDetails, _AnalysisCoverage]:
    ref_pcm, est_f64, shape, device = _prepare_normalized(
        degraded,
        reference,
        fs=fs,
        channel_dim=channel_dim,
        chunk_frames=chunk_frames,
        preds_name="degraded",
        target_name="reference",
    )
    with _cuda_device_guard(device), torch.amp.autocast(device_type=device.type, enabled=False):
        scores, feats, rows = _score_details_batch(
            ref_pcm,
            est_f64,
            sample_rate=fs,
            chunk_frames=chunk_frames,
            straight_through=straight_through,
        )
        active_frames = rows.retained_mask.sum(-1)
        clipped = scores.clipped
        missing = active_frames == 0
        if missing.any():
            # The caller's samples, not the saturated estimate, which drops their cotangent.
            lanes = degraded.unsqueeze(-2) if channel_dim is None else degraded.movedim(channel_dim, -2)
            clipped = _MissingRows.apply(clipped, lanes.reshape(-1, *lanes.shape[-2:]), missing)
        details = TwoFModelDetails(
            raw=scores.raw.reshape(shape),
            clipped=clipped.reshape(shape),
            avg_mod_diff_1b=feats.avg_mod_diff_1b.reshape(shape),
            adb_b=feats.adb_b.reshape(shape),
            active_frames=active_frames.reshape(shape),
            has_active_reference=(~missing).reshape(shape),
        )
        if return_coverage:
            return details, _analysis_coverage(rows, details.raw, degraded, channel_dim)
        return details


@_compiler_disable
@_outside_functionalize
def two_f_model_details(
    *,
    reference: torch.Tensor,
    degraded: torch.Tensor,
    fs: int = 48_000,
    channel_dim: int | None = None,
    chunk_frames: int = 16,
    return_coverage: bool = False,
) -> TwoFModelDetails | tuple[TwoFModelDetails, _AnalysisCoverage]:
    """Return raw/clipped 2f scores, features, and reference-activity coverage.

    All arguments are strictly keyword-only (``reference=...``,
    ``degraded=...``) so DSP callers cannot accidentally swap the asymmetric
    reference and degraded signals. Inputs follow the same normalized
    ``float32``/``float64`` ``[-1, 1]`` 48 kHz contract as ``two_f_model``.

    Returns a :class:`TwoFModelDetails` named tuple containing ``raw``,
    ``clipped``, ``avg_mod_diff_1b``, ``adb_b``, ``active_frames``, and
    ``has_active_reference``. For silent or inactive references,
    ``active_frames`` is ``0`` and ``has_active_reference`` is ``False`` while
    ``raw`` and ``clipped`` (``100.0``) retain exact canonical
    ``mcgill_v1r0_audiolabs2020`` parity.

    Use ``details.require_score()`` to reject a score without retained frames,
    or ``details.score_or_nan`` to preserve the batch with missing values.
    The latter keeps scores of 100 wherever frames contributed.

    Set ``return_coverage=True`` for ``(details, coverage)``. The report gives
    modulation-eligible and detected frame counts, the last zero-based
    physical sample in the planned scoring windows (-1 for none), the sum
    of squared normalized predictions after it across channels, and the
    raw score's clipping status (-2 below zero, -1 at zero, 0 interior,
    1 at 100, 2 above 100). These diagnostics are detached.

    Clips shorter than 2 seconds give a ``ShortClipWarning``, as in ``two_f_model``.
    """
    if type(return_coverage) is not bool:
        raise TypeError("return_coverage must be a bool")
    return _details(
        reference, degraded, fs=fs, channel_dim=channel_dim, chunk_frames=chunk_frames,
        return_coverage=return_coverage,
    )
