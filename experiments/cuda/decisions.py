"""Measure forward and local derivative contracts separately on the installed wheel."""
import hashlib
import json
import math
from pathlib import Path
import sys

BUDGETS = {"AvgModDiff1B": 1e-8, "ADBB": 1e-9, "raw": 4e-8, "clipped": 4e-8}
TRACE = "beae6287a96d0128e5c849b34eaed2bb09885395ba814ee3026ea59ae9764691"


def compare(values, original):
    delta = {}
    for (name, limit), x, y in zip(BUDGETS.items(), values, original, strict=True):
        if not math.isfinite(x - y) or abs(x - y) > limit:
            raise ValueError(f"{name}: observed {x}, expected {y}, absolute budget {limit}")
        delta[name] = abs(x - y)
    return delta


def controls():
    baseline = [1., 2., 3., 3.]
    compare(baseline, baseline)
    for index, (name, budget) in enumerate(BUDGETS.items()):
        changed = baseline.copy()
        changed[index] += 2 * budget
        try:
            compare(changed, baseline)
        except ValueError as exc:
            if not str(exc).startswith(name + ":"):
                raise
        else:
            raise AssertionError(f"Missed planted {name} error")


def periodic():
    import torch
    import torch2fmodel

    for hz in (750, 751):
        t = torch.arange(32768, dtype=torch.float64) / 48000
        target = (0.3 * torch.sin(2 * math.pi * hz * t) * 32768).round() / 32768
        noise = torch.randn(t.shape, generator=torch.Generator().manual_seed(3), dtype=t.dtype)
        for device in ("cpu", "cuda"):
            grads, gains, values = [], [], []
            for x in (target * 0.5, target * 0.5 * (1 + 1e-12 * noise)):
                p = x.to(device).clone().requires_grad_()
                y = torch2fmodel.two_f_model(p, target.to(device))
                grad, = torch.autograd.grad(y, p)
                grads.append(grad.cpu())
                gains.append((grad @ p.detach()).item())
                values.append(y.item())
            a, b = grads
            print("PERIODIC", json.dumps(dict(device=device, hz=hz, gains=gains, scores=values,
                  cosine=float((a @ b) / (a.norm() * b.norm()))), allow_nan=False), flush=True)


def run():
    here = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(here / "frozen-challenge"))
    from diagnose_detection import diagnose
    from diagnose_tied_gradients import run_diagnostic
    from sustained_references import main as compare_references
    from verify import mixed_fixture

    controls()
    compare_references(["--device", "cuda"])
    rows = diagnose()
    if tuple(rows) != tuple("ABCDE"):
        raise ValueError("Missing or reordered frozen cases")
    archive = (here / "first-slice/results/mcgill-trace-49228900211.json").read_bytes()
    if hashlib.sha256(archive).hexdigest() != TRACE:
        raise ValueError("Sustained McGill trace changed")
    saved = json.loads(archive)["sustained"]["historical"]
    ref, test = (x[:2].cuda() for x in mixed_fixture())
    report = run_diagnostic(
        ref, test, expected_frames=64, fixed_coordinates=((1, 37895), (1, 26605)),
        require_switches=False, require_baseline_discrepancy=False,
        emit=lambda data: print("INTERVENTION", json.dumps(data, allow_nan=False), flush=True),
    )
    header = report["header"]
    rows["sustained"] = dict(
        original=[saved["avg_mod_diff1"], saved["adb"], saved["raw"], min(100., max(0., saved["raw"]))],
        cuda_batch=header["batch"], cpu_scalar=header["cpu_scalar"],
    )
    for case, row in rows.items():
        for path in ("cpu_scalar", "cuda_batch"):
            delta = compare(row[path], row["original"])
            print("FORWARD", case, path, json.dumps(delta), flush=True)
    periodic()
    print("DECISION_DIAGNOSTIC_COMPLETE", flush=True)
