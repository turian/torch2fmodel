"""Localize retained detection differences on the installed A–E wheel. Diagnostic only."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch
import torch2fmodel as twof
from torch2fmodel import batch, waveform
from torch2fmodel.detection import _detection

from native import CASES, HERE, check_pins, read_pcm, require, verify_inputs


def observe(ref, test, *, batched):
    """Capture the actual detector, and replay the same Ehs on the opposite device."""
    provider, name = (batch, "_detection") if batched else (waveform, "mcgill_detection")
    original = getattr(provider, name)
    rows = {}
    features = []
    other = "cpu" if ref.is_cuda else "cuda"

    def detection(r, t):
        result = original(r, t)
        replay = _detection(r.to(other), t.to(other))
        data = dict(ref_ehs=r, test_ehs=t, signed=result.signed_db, level=result.level,
                    p=result.probability, q=result.steps, pc=result.pc, qc=result.qc,
                    trunc=result.trunc_db, replay_signed=replay.signed_db)
        for key, value in data.items():
            require(torch.isfinite(value).all().item(), f"{key} is nonfinite")
            value = value.cpu()
            rows.setdefault(key, []).append(value if batched else value[None, None])
        return result

    def score_head(mod, adb):
        features.extend((mod, adb))
        return original_head(mod, adb)

    original_head = provider.score_from_features
    scorer = batch.score_batch if batched else waveform.score
    with patch.object(provider, name, detection), patch.object(provider, "score_from_features", score_head):
        scores = scorer(ref, test)
    clean = scorer(ref, test)
    require(all(torch.equal(x, y) for x, y in zip(scores, clean, strict=True)), "Observer changed score")
    require(len(features) == 2, "Expected both calibration input features")
    summaries = torch.stack([v.reshape(-1).cpu() for v in (*features, *scores)], dim=1)
    return {key: torch.cat(v, dim=1) for key, v in rows.items()}, summaries


def decisions(values):
    return dict(signed_dB=values["signed"].sign(), ref_louder=values["signed"] > 0,
                positive_level=values["level"] > 0, truncated_dB=values["trunc"],
                probability_winners=values["p"] == values["p"].amax(-2, keepdim=True),
                step_winners=values["q"] == values["q"].amax(-2, keepdim=True),
                detected=values["pc"] > 0.5)


def differences(a, b, first):
    require(a.shape == b.shape, f"Decision shapes differ: {a.shape} vs {b.shape}")
    return [[first + p[0], *p[1:]] for p in (a != b).nonzero().tolist()]


def check_control():
    base = torch.tensor([[[0., 0.]], [[-1., 1.]]])
    trial = base.clone()
    trial[1, 0, 0] = 1
    require(differences(base, trial, 11) == [[12, 0, 0]], "Missed injected sign change")
    require(differences(base, base, 11) == [], "Unchanged sign control differs")


def report(case, first, scalar, cpu_batch, cuda_batch, scores):
    branches = list(map(decisions, (scalar, cpu_batch, cuda_batch)))
    changes = {}
    for label, other in zip(("cpu_batch", "cuda_batch"), branches[1:], strict=True):
        changes[label] = {key: differences(value, other[key], first) for key, value in branches[0].items()}
    print("DETECTION_CENSUS", case, json.dumps(changes), flush=True)

    for frame, channel, band in changes["cuda_batch"]["signed_dB"]:
        coord = (frame - first, channel, band)
        operands = {}
        for label, values in zip(("cpu_scalar", "cpu_batch", "cuda_batch"),
                                 (scalar, cpu_batch, cuda_batch), strict=True):
            # Binary64 hex preserves adjacent values without rounding in the receipt.
            operands[label] = {k: values[k][coord].item().hex() for k in
                               ("ref_ehs", "test_ehs", "signed", "replay_signed", "level", "trunc", "p", "q")}
            operands[label].update({k: values[k][coord[0]].item().hex() for k in ("pc", "qc")})
        print("DETECTION_WITNESS", case, json.dumps(dict(frame=frame, channel=channel, band=band,
                                                        operands=operands)), flush=True)
    max_delta = {k: (scalar[k] - cuda_batch[k]).abs().max().item() for k in ("p", "q", "pc", "qc")}
    print("DETECTION_OUTPUTS", case, json.dumps(dict(max_abs_cuda_minus_scalar=max_delta,
          features_and_scores=scores)), flush=True)


@torch.no_grad()
def diagnose():
    check_control()
    check_pins()
    saved = json.loads((HERE.parent / "mcgill-reference/frozen-challenge/runs.json").read_text())
    with tempfile.TemporaryDirectory() as folder:
        wavs = Path(folder) / "wavs"
        hashes = verify_inputs(wavs)["wav_sha256"]
        require(hashes == saved["provenance"]["wav_sha256"], "Historical input hashes differ")
        pairs = [[read_pcm((wavs / name).read_bytes(), hashes[name])
                  for name in (f"{c}-ref.wav", f"{c}-test.wav")] for c in CASES]
    ref, test = map(torch.stack, zip(*pairs, strict=True))
    cpu, cpu_scores = observe(ref, test, batched=True)
    cuda, cuda_scores = observe(ref.cuda(), test.cuda(), batched=True)
    results = {}
    for i, (case, pair) in enumerate(zip(CASES, pairs, strict=True)):
        scalar, scalar_score = observe(*pair, batched=False)
        frames = saved["cases"][case]["stored"]
        times = slice(frames[0], frames[-1] + 1)
        require(frames == list(range(times.start, times.stop)), f"{case} retained frames")
        rows = [{k: v[0] for k, v in scalar.items()},
                *[{k: v[i, times] for k, v in capture.items()} for capture in (cpu, cuda)]]
        for capture in rows:
            require(capture["signed"].shape == (len(frames), 2, 109), f"{case} retained shape")
        baseline = saved["cases"][case]["features_and_score"]
        scores = dict(original=[baseline[k] for k in ("avg_mod_diff1", "adb", "raw", "clipped")],
                      cpu_scalar=scalar_score[0].tolist(), cpu_batch=cpu_scores[i].tolist(),
                      cuda_batch=cuda_scores[i].tolist())
        report(case, times.start, *rows, scores)
        results[case] = scores
    print("DETECTION_DIAGNOSIS_COMPLETE", "ABCDE", flush=True)
    return results
