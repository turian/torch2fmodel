"""Observe decisions and gradients on the actual scalar and batch scoring paths."""
from contextlib import ExitStack
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch, waveform


def finite(name, x):
    if not torch.isfinite(x).all():
        bad = (~torch.isfinite(x)).nonzero()[0].tolist()
        raise ValueError(f"Nonfinite {name} at {bad}")
    return x


def observed(reference, test, *, batched, active, backward):
    """Compare absolute-frame rows; only detection data omit preroll on the scalar path."""
    provider = batch if batched else waveform
    records = {}
    features = {}
    detection_names = ("signed dB", "level", "truncated dB", "probability winners", "step winners")
    inputs = (reference, test) if batched else (reference[active].cpu(), test[active].cpu())
    ref, tgt = inputs
    tgt = finite("test PCM", tgt).detach().requires_grad_(backward)
    prefix = 0

    def save(name, tensor):
        records.setdefault(name, []).append(finite(name, tensor.detach()))

    pending = {}

    def temporal(call, es, previous, retention):
        result = call(es, previous, retention)
        margin = result.filtered.detach() - es.detach()
        if batched:
            if margin.ndim == 3:
                buf = pending.setdefault("temporal", [])
                buf.append(margin[active])
                if len(buf) == 2:
                    save("temporal max", torch.stack(buf).unsqueeze(0))
                    buf.clear()
            else:
                save("temporal max", margin[:, active].unsqueeze(0))
        else:
            if margin.ndim == 2:
                buf = pending.setdefault("temporal", [])
                buf.append(margin)
                if len(buf) == 2:
                    save("temporal max", torch.stack(buf).unsqueeze(0))
                    buf.clear()
            else:
                save("temporal max", margin.unsqueeze(0))
        return result

    def excitation(call, power, *args):
        finite("FFT power", power.detach())
        result = call(power, *args)
        bands = result.band_power.detach()
        if batched:
            if bands.ndim == 4:
                buf = pending.setdefault("excitation", [])
                buf.append(bands[active])
                if len(buf) == 2:
                    save("band floor", torch.stack(buf, dim=1))
                    buf.clear()
            else:
                save("band floor", bands[:, active].movedim(1, 0))
        else:
            if bands.ndim == 2:
                buf = pending.setdefault("excitation", [])
                buf.append(bands)
                if len(buf) == 2:
                    save("band floor", torch.stack(buf).unsqueeze(0))
                    buf.clear()
            else:
                save("band floor", bands.unsqueeze(0))
        return result

    def modulation(call, es, prior, *args):
        result = call(es, prior, *args)
        compressed = result.state.compressed.detach()
        change = compressed if prior is None else compressed - prior.compressed.detach()
        ref_pattern, test_pattern = result.pattern.detach().unbind(0)
        difference = test_pattern - ref_pattern
        save("envelope change", (change[:, active] if batched else change).unsqueeze(0))
        save("modulation difference", (difference[active] if batched else difference).unsqueeze(0))
        return result

    def modulation_detached(call, ref_es, test_es, ref_state, test_state, retention, noise_weight):
        result = call(ref_es, test_es, ref_state, test_state, retention, noise_weight)
        _, _, ref_pattern, test_pattern, next_ref, next_test = result
        change = torch.stack((
            next_ref.compressed.detach() - ref_state.compressed.detach(),
            next_test.compressed.detach() - test_state.compressed.detach(),
        ))
        difference = test_pattern.detach() - ref_pattern.detach()
        save("envelope change", (change[:, active] if batched else change).unsqueeze(0))
        save("modulation difference", (difference[active] if batched else difference).unsqueeze(0))
        return result

    def detection(call, ref_ehs, test_ehs):
        result = call(ref_ehs, test_ehs)
        for name, tensor in zip(detection_names, (result.signed_db, result.level, result.trunc_db,
                                                   result.probability, result.steps), strict=True):
            save(name, tensor[active] if batched else tensor.unsqueeze(0))
        return result

    def precursors(call, *args, **kwargs):
        nonlocal prefix
        result = call(*args, **kwargs)
        plan = result.plans[active] if batched else result.plan
        prefix = plan.retained.start
        retained = plan.retained
        if batched:
            retain = result.retained_mask[active]
            eligible = result.eligible_mask[active]
            prob = result.probability[active, retained.start:retained.stop]
            q = result.steps[active, retained.start:retained.stop]
        else:
            reads = list(plan.reads(ref))
            retain = torch.tensor([r.retained_relative >= 0 for r in reads])
            eligible = torch.tensor([r.modulation_eligible and r.retained_relative >= 0 for r in reads])
            prob, q = result.probability, result.steps
        save("retained", retain)
        save("eligible", eligible)
        save("detected", prob)
        detected = finite("Pc", prob.detach()) > 0.5
        selected = finite("Qc", q.detach())[detected]
        if not detected.any() or finite("detected total", selected.sum()) <= 0:
            raise ValueError("Expected at least one detected frame and a positive ADB sum")
        return result

    def calibrate(call, mod, adb):
        features["AvgModDiff1B"] = finite("AvgModDiff1B", mod)
        features["ADBB"] = finite("ADBB", adb)
        return call(mod, adb)

    def bind(stack, name, observer):
        original = getattr(provider, name)
        stack.enter_context(patch.object(provider, name, lambda *a, **kw: observer(original, *a, **kw)))

    with ExitStack() as stack:
        for name, batch_name, observer in (
            ("temporal_spread", "_temporal_spread", temporal),
            ("mcgill_excitation", "_excitation", excitation),
            ("mcgill_modulation", "_modulation", modulation),
            ("_modulation_detached", "_modulation_detached", modulation_detached),
            ("mcgill_detection", "_detection", detection),
            ("_precursors", "_batch_precursors", precursors),
            ("score_from_features", "score_from_features", calibrate),
        ):
            bind(stack, batch_name if batched else name, observer)
        head = (twof.score_batch if batched else twof.score)(ref, tgt)
    features["raw"] = finite("raw", head.raw)
    finite("clipped", head.clipped)
    row = active if batched else 0
    scores = {k: v.reshape(-1)[row].item() for k, v in features.items()}
    save("clipping", head.raw.reshape(-1)[row:row + 1])
    records = {k: torch.cat(v).cpu() for k, v in records.items()}
    if batched:
        # These fixtures deliberately put the longest read plan in the active row.
        if records["retained"].nonzero()[-1].item() + 1 != len(records["retained"]):
            raise ValueError("Active row must reach the final evaluated batch frame")
        for name in detection_names:
            records[name] = records[name][prefix:]

    gradients = {}
    if backward:
        for name, value in features.items():
            grad, = torch.autograd.grad(value.reshape(-1)[row], tgt, retain_graph=name != "raw")
            finite(f"{name} gradient", grad)
            if batched:
                if grad[:row].count_nonzero() or grad[row + 1:].count_nonzero():
                    raise ValueError(f"{name} gradient leaked into neighboring example")
                grad = grad[row]
            gradients[name] = grad.detach().cpu()
    return scores, records, gradients


def decision(name, x):
    if name == "band floor":
        return x == 1e-12
    if name in ("temporal max", "envelope change", "modulation difference"):
        return x.sign()
    if name in ("signed dB", "level"):
        return x > 0
    if name in ("probability winners", "step winners"):
        return x == x.amax(-2, keepdim=True)
    if name == "detected":
        return x > 0.5
    if name == "clipping":
        return (x > 0).int() + (x >= 0).int() + (x >= 100).int() + (x > 100).int()
    if name in ("truncated dB", "retained", "eligible"):
        return x
    raise KeyError(name)


def branch_changes(baseline, other):
    if baseline.keys() != other.keys():
        raise ValueError("Incomplete branch fingerprints")
    changes = {}
    for k, a in baseline.items():
        b = other[k]
        if a.shape != b.shape:
            raise ValueError(f"{k} shape differs: {a.shape} versus {b.shape}")
        differing = (decision(k, a) != decision(k, b)).nonzero()
        if len(differing):
            coord = tuple(differing[0].tolist())
            changes[k] = dict(count=len(differing), first=coord, baseline=a[coord].item(), other=b[coord].item())
    return changes
