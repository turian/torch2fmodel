"""Measure a test-waveform directional derivative through the public 2f scorer."""
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import wave

import torch

import torch2fmodel.waveform as waveform
from temporal.fixture import write_signal


def load_pair():
    signals = []
    with TemporaryDirectory() as folder:
        for degraded in (False, True):
            path = Path(folder) / "fixture.wav"
            write_signal(path, degraded)
            with wave.open(str(path), "rb") as wav:
                if wav.getparams()[:3] != (2, 2, 48000) or sys.byteorder != "little":
                    raise ValueError("Expected little-endian PCM16, 48 kHz stereo fixture")
                raw = bytearray(wav.readframes(wav.getnframes()))
            signals.append(torch.frombuffer(raw, dtype=torch.int16).reshape(-1, 2).T.contiguous())
    return signals[0], signals[1].to(torch.float64)


def observe(reference, test, *, require_positive_adb=True):
    # Wrap the production entry points for observation. Each call returns the original output.
    records = {}
    def save(name, value):
        records.setdefault(name, []).append(value.detach())

    excitation = waveform.mcgill_excitation
    pending_band = []
    def observe_excitation(power):
        result = excitation(power)
        floor = result.band_power == 1e-12
        if floor.ndim == 2:
            pending_band.append(floor)
            if len(pending_band) == 2:
                save("band floor", torch.stack(pending_band))
                pending_band.clear()
        else:
            save("band floor", floor)
        return result

    temporal = waveform.temporal_spread
    pending_temporal = []
    def observe_temporal(es, prev, a):
        result = temporal(es, prev, a)
        sign = (result.filtered.detach() - es.detach()).sign().to(torch.int8)
        if sign.ndim == 2:
            pending_temporal.append(sign)
            if len(pending_temporal) == 2:
                save("temporal max", torch.stack(pending_temporal))
                pending_temporal.clear()
        else:
            save("temporal max", sign)
        return result

    modulation = waveform.mcgill_modulation
    def observe_modulation(es, prior):
        result = modulation(es, prior)
        change = result.state.compressed.detach()
        if prior is not None:
            change = change - prior.compressed.detach()
        save("envelope change", change.sign().to(torch.int8))
        ref, tst = result.pattern.detach().unbind(0)
        save("modulation difference", (tst - ref).sign().to(torch.int8))
        return result

    modulation_detached = waveform._modulation_detached
    def observe_modulation_detached(ref_es, test_es, ref_state, test_state, retention, noise_weight):
        result = modulation_detached(ref_es, test_es, ref_state, test_state, retention, noise_weight)
        _, _, ref_pat, test_pat, next_ref, next_test = result
        change = torch.stack((
            next_ref.compressed.detach() - ref_state.compressed.detach(),
            next_test.compressed.detach() - test_state.compressed.detach(),
        ))
        save("envelope change", change.sign().to(torch.int8))
        save("modulation difference", (test_pat.detach() - ref_pat.detach()).sign().to(torch.int8))
        return result

    detection = waveform.mcgill_detection
    def observe_detection(ref, tst):
        result = detection(ref, tst)
        save("signed dB", result.signed_db.sign().to(torch.int8))
        save("level branch", result.level > 0)
        save("truncated dB", result.trunc_db.to(torch.int32))
        for name, x in (("probability winners", result.probability), ("step winners", result.steps)):
            save(name, x == x.amax(dim=-2, keepdim=True))
        return result

    precursors = waveform._precursors
    def observe_rows(*args, **kwargs):
        rows = precursors(*args, **kwargs)
        save("retained frames", torch.tensor(list(rows.plan.retained)))
        save("eligible for modulation", torch.tensor(
            [r.modulation_eligible for r in rows.plan.reads(reference) if r.retained_relative >= 0]))
        mask = rows.probability > 0.5
        save("detected frames", mask)
        if require_positive_adb and (not mask.any() or rows.steps[mask].sum() <= 0):
            raise ValueError("Witness did not reach the positive-step ADB branch")
        return rows

    with patch.multiple(waveform, mcgill_excitation=observe_excitation, temporal_spread=observe_temporal,
                        mcgill_modulation=observe_modulation, _modulation_detached=observe_modulation_detached,
                        mcgill_detection=observe_detection, _precursors=observe_rows):
        result = waveform.score(reference, test)
    save("interior score", (result.raw > 0) & (result.raw < 100))
    return result, {name: torch.stack(rows) for name, rows in records.items()}


def branch_changes(baseline, observed):
    changes = {}
    for name, nominal in baseline.items():
        other = observed[name]
        if nominal.shape != other.shape:
            changes[name] = {"shape": list(other.shape)}
            continue
        where = torch.nonzero(nominal != other)
        if where.numel():
            idx = tuple(where[0].tolist())
            changes[name] = {"count": len(where), "first": list(idx),
                             "base": nominal[idx].item(), "side": other[idx].item()}
    return changes


def run():
    # Only one large backward graph is needed; all perturbed calls run without gradients.
    reference, test = load_pair()
    test.requires_grad_()
    direction = torch.zeros_like(test)
    direction[0, :1024] = test[0, :1024].detach()
    score, base = observe(reference, test)
    if not base["interior score"].all() or abs(score.clipped.item() - 57.23275430556346) > 1e-5:
        raise ValueError(f"Expected native interior score, received {score.clipped.item()}")
    gradient, = torch.autograd.grad(score.clipped, test)
    ad = (gradient * direction).sum().item()
    if not math.isfinite(ad) or ad == 0:
        raise ValueError(f"Expected finite, nonzero test-burst gradient; received {ad}")
    sweep = []
    with torch.no_grad():
        for h in (1e-4, 1e-5, 1e-6):
            scores, changed = [], {}
            for label, sign in (("minus", -1), ("plus", 1)):
                side, branches = observe(reference, test + sign * h * direction)
                scores.append(side.clipped.item())
                changed[label] = branch_changes(base, branches)
            fd = (scores[1] - scores[0]) / (2*h)
            sweep.append(dict(h=h, centered=fd, changes=changed, stable=not any(changed.values())))

    actual_head = waveform.score_from_features
    def detached_head(mod, adb):
        return actual_head(mod.detach(), adb.detach())

    with patch.object(waveform, "score_from_features", detached_head):
        detached = waveform.score(reference, test).clipped
    if detached.requires_grad or detached.item() != score.clipped.item():
        raise ValueError("Detached feature join failed to reproduce the score and disconnect autograd")
    stable = [row for row in sweep if row["stable"]]
    result = dict(raw=score.raw.item(), clipped=score.clipped.item(), autograd=ad, sweep=sweep,
                  detected=int(base["detected frames"].sum()), detached_score=detached.item())
    print("::notice title=Waveform gradient::" + json.dumps(result, allow_nan=False), flush=True)
    if len(stable) < 2:
        raise ValueError("Fewer than two fixed-branch steps; inspect recorded masks before drawing a conclusion")
    if not all(math.isclose(row["centered"], ad, rel_tol=2e-4, abs_tol=1e-8) for row in stable):
        raise ValueError("Fixed-branch waveform directional derivative disagrees with autograd")


if __name__ == "__main__":
    run()
