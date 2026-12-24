"""Observe decisions and gradients on the scalar path and the per-frame batch path.

We replace stages to observe them. On CUDA that turns off the tiles that ordinary
batch calls use, so probe_gradients.py takes scores and gradients from calls that
replace no per-frame stage, and compares them with the observed ones.
"""
from contextlib import ExitStack
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch, waveform
from torch2fmodel.read_plan import mcgill_read_plan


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
    stops = ([p.retained.stop if p.retained else 0 for p in (mcgill_read_plan(r) for r in ref.cpu())]
             if batched else None)
    chunk_pos = 0
    lane_pos = active

    def save(name, tensor):
        records.setdefault(name, []).append(finite(name, tensor.detach()))

    pending = {}
    exc_second = False

    def temporal(call, es, previous, retention):
        result = call(es, previous, retention)
        if not batched or lane_pos is not None:
            margin = result.filtered.detach() - es.detach()
            if batched:
                if margin.ndim == 3:
                    buf = pending.setdefault("temporal", [])
                    buf.append(margin[lane_pos])
                    if len(buf) == 2:
                        save("temporal max", torch.stack(buf).unsqueeze(0))
                        buf.clear()
                else:
                    save("temporal max", margin[:, lane_pos].unsqueeze(0))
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
        nonlocal chunk_pos, lane_pos, exc_second
        if batched:
            if power.ndim == 4:
                if not exc_second:
                    active_lanes = [i for i, stop in enumerate(stops) if stop > chunk_pos]
                    lane_pos = active_lanes.index(active) if active in active_lanes else None
            else:
                active_lanes = [i for i, stop in enumerate(stops) if stop > chunk_pos]
                lane_pos = active_lanes.index(active) if active in active_lanes else None
                chunk_pos += power.size(2)
        finite("FFT power", power.detach())
        result = call(power, *args)
        if not batched or lane_pos is not None:
            bands = result.band_power.detach()
            if batched:
                if bands.ndim == 4:
                    buf = pending.setdefault("excitation", [])
                    buf.append(bands[lane_pos])
                    if len(buf) == 2:
                        save("band floor", torch.stack(buf, dim=1))
                        buf.clear()
                else:
                    save("band floor", bands[:, lane_pos].movedim(1, 0))
            else:
                if bands.ndim == 2:
                    buf = pending.setdefault("excitation", [])
                    buf.append(bands)
                    if len(buf) == 2:
                        save("band floor", torch.stack(buf).unsqueeze(0))
                        buf.clear()
                else:
                    save("band floor", bands.unsqueeze(0))
        if batched and power.ndim == 4:
            if exc_second:
                chunk_pos += power.size(1)
            exc_second = not exc_second
        return result

    def modulation(call, *args):
        result = call(*args)
        if not batched or lane_pos is not None:
            if len(args) == 6:
                _, _, ref_state, test_state, _, _ = args
                _, _, ref_pattern, test_pattern, next_ref, next_test = result
                change = torch.stack((
                    next_ref.compressed.detach() - ref_state.compressed.detach(),
                    next_test.compressed.detach() - test_state.compressed.detach(),
                ))
                difference = test_pattern.detach() - ref_pattern.detach()
            else:
                _, prior = args[:2]
                compressed = result.state.compressed.detach()
                change = compressed if prior is None else compressed - prior.compressed.detach()
                ref_pattern, test_pattern = result.pattern.detach().unbind(0)
                difference = test_pattern - ref_pattern
            save("envelope change", (change[:, lane_pos] if batched else change).unsqueeze(0))
            save("modulation difference", (difference[lane_pos] if batched else difference).unsqueeze(0))
        return result

    def detection(call, ref_ehs, test_ehs):
        result = call(ref_ehs, test_ehs)
        if not batched or lane_pos is not None:
            for name, tensor in zip(detection_names, (result.signed_db, result.level, result.trunc_db,
                                                       result.probability, result.steps), strict=True):
                save(name, tensor[lane_pos] if batched else tensor.unsqueeze(0))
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
            ("_modulation_detached", "_modulation", modulation),
            ("mcgill_detection", "_detection", detection),
            ("_precursors", "_batch_precursors", precursors),
            ("score_from_features", "score_from_features", calibrate),
        ):
            bind(stack, batch_name if batched else name, observer)
        head = (batch.score_batch if batched else waveform.score)(ref, tgt)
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
