"""Run with python -I parity.py on the pinned CPU wheel."""
import math
import resource
import sys
import time
from importlib.metadata import version
from unittest.mock import patch

start = time.monotonic()
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import torch2fmodel as twof
from torch2fmodel import batch, waveform

limits = (1e-8, 1e-9, 4e-8, 4e-8)
fields = ("AvgModDiff1B", "ADBB", "raw", "clipped")
failures = 0


def check(label, expected, actual):
    global failures
    if expected != actual:
        failures += 1
        if failures <= 16:
            print(f"FAIL {label} expected={expected} actual={actual}")


def observe(ref, test, chunk=None):
    # Capture return values in the actual score caller without replacing arithmetic.
    seen = {}

    def tap(fn):
        def run(*args, **kwargs):
            result = fn(*args, **kwargs)
            seen[fn.__name__] = result
            return result
        return run

    if chunk is None:
        mod, pre, feat = waveform, waveform._precursors, twof.features
        call, opts, shape = twof.score, {}, ()
    else:
        mod, pre, feat = batch, batch._batch_precursors, twof.features_batch
        call, opts, shape = twof.score_batch, dict(chunk_frames=chunk), (len(ref),)
    with patch.object(mod, pre.__name__, tap(pre)), patch.object(mod, feat.__name__, tap(feat)):
        score = call(ref, test, **opts)
    values = (*seen[feat.__name__], *score)
    if any(v.shape != shape or v.dtype != torch.float64 or not v.isfinite().all() for v in values):
        raise ValueError("nonfinite or malformed features/scores")
    return seen[pre.__name__], torch.stack(values, -1).reshape(-1, 4).tolist()


def indices(mask):
    return mask.nonzero().flatten().tolist()


def compare(label, expected, actual, maxima):
    for k, (x, y) in enumerate(zip(expected, actual, strict=True)):
        delta = abs(x - y)
        maxima[k] = max(maxima[k], delta)
        if delta > limits[k]:
            check(f"{label}/{fields[k]}", x, y)


def run_group(group, cases):
    # Each case specifies hand-derived inclusive sample endpoints.
    baseline, first_batch = {}, {}
    maxima = [0.] * 4
    before = failures
    tested = 0
    for name, (r, t, bounds) in cases.items():
        label = f"{group}/{name}/scalar"
        try:
            p, (v,) = observe(r, t)
            frames = list(range(bounds[0] // 1024, (bounds[1] + 1) // 1024))
            check(label + "/bounds", bounds, p.plan.bounds)
            check(label + "/frames", frames, list(p.plan.retained))
            check(label + "/Pc", (len(frames),), tuple(p.probability.shape))
            check(label + "/finite", True, all(x.isfinite().all().item() for x in p[1:]))
            if name in ("sum200", "sum201", "identity", "distort", "late", "empty"):
                print(label, f"frames={len(frames)}", *(f"{k}={x:.10g}" for k, x in zip(fields, v)))
            if not frames or name == "identity":
                check(label + "/zero_features", [0., 0.], v[:2])
                compare(label + "/zero_control", [0., 0., 86.3515 + 56.1345 / (1 + .8628**2), 100.],
                        v, [0.] * 4)
            if name == "distort":
                check(label + "/active", True, v[0] > 0 and v[2] < 100)
            if name.endswith(("-hit", "-miss")):
                check(label + "/bracket", name.endswith("-hit"), p.probability.item() > .5)
            baseline[name] = frames, p.probability, v
        except Exception as exc:
            check(label, "finite scalar", repr(exc)[:160])

    names = list(cases)
    for chunk in (1, 7, 32):
        for order, keys in (("forward", names), ("reverse", names[::-1])):
            tag = f"{group}/{chunk}/{order}"
            try:
                r, t = (torch.stack([cases[k][j] for k in keys]) for j in (0, 1))
                rows, values = observe(r, t, chunk)
                check(tag + "/plans", len(keys), len(rows.plans))
                for i, name in enumerate(keys):
                    if name not in baseline:
                        continue
                    label = f"{tag}/{name}"
                    frames, pc, expected = baseline[name]
                    check(label + "/bounds", cases[name][2], rows.plans[i].bounds)
                    check(label + "/plan", frames, list(rows.plans[i].retained))
                    check(label + "/retained", frames, indices(rows.retained_mask[i]))
                    check(label + "/eligible", [f for f in frames if f >= 24],
                          indices(rows.eligible_mask[i]))
                    actual = rows.probability[i, rows.retained_mask[i]]
                    check(label + "/finite", True, all(x[i].isfinite().all().item() for x in rows[3:]))
                    if actual.shape == pc.shape:
                        for j in indices((pc > .5) != (actual > .5)):
                            check(f"{label}/Pc>0.5/frame{frames[j]}", pc[j].item(), actual[j].item())
                    else:
                        check(label + "/Pc", tuple(pc.shape), tuple(actual.shape))
                    compare(label, expected, values[i], maxima)
                    compare(label + "/vs_first_batch", first_batch.setdefault(name, values[i]),
                            values[i], maxima)
                    tested += 1
            except Exception as exc:
                check(tag, "finite batch", repr(exc)[:160])
    check(group + "/rows", 6 * len(names), tested)
    print(group, f"rows expected={6*len(names)} actual={tested} failures={failures-before}",
          "max_abs", *(f"{k}={x:.3g}" for k, x in zip(fields, maxima)))


def tails(n):
    tie = torch.full((1, n), 40, dtype=torch.int16)
    hit = tie.clone()
    hit[:, [4, -5]] = 41
    low = torch.zeros_like(tie)
    low[0, -1] = -32768
    loud = torch.full_like(tie, 32767)
    return {"sum200": (tie, loud, (0, 0)), "sum201": (hit, loud, (0, n-1)),
            "min": (low, tie, (n-5, n-1))}


def stereo():
    n = 27 * 1024 + 5
    i = torch.arange(n)
    x = (12000 * (2 * ((i // 19) % 2) - 1)).short()
    ref = torch.stack((x, -x))
    test = ref.roll(7, -1).clone()
    test[:, 1::2] = -32768
    late = torch.zeros_like(ref)
    late[1, 24580:] = x[24580:]
    early = ref.clone()
    early[:, 24572:] = 0
    empty = torch.zeros_like(ref)
    empty[1, -1] = -32768
    return {"identity": (ref, ref.clone(), (0, n-1)), "distort": (ref, test, (0, n-1)),
            "late": (late, test, (24576, n-1)), "early": (early, test, (0, 24575)),
            "empty": (empty, test, (n-5, n-1)), "silent": (torch.zeros_like(ref), test, (0, 0))}


def boundary():
    # A multi-frame neighbour changes the FFT tile width without changing
    # the one-frame lanes' operands or their retained masks.
    long = torch.full((1, 8193), 201, dtype=torch.int16)
    cases = {"neighbour": (long, long.double(), (0, 8192))}
    for h in (3, 17, 43):
        r = (12000 * (2 * ((torch.arange(1025) // h) % 2) - 1)).short()[None]
        r = torch.cat((r, torch.zeros((1, 7168), dtype=torch.int16)), dim=1)
        lo, hi = 0., 1.
        for _ in range(56):
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                break
            if waveform._precursors(r, r.double() * mid).probability.item() > .5:
                lo = mid
            else:
                hi = mid
        check(f"h{h}/adjacent", math.nextafter(lo, hi), hi)
        print(f"h{h} gain hit={lo.hex()} miss={hi.hex()}")
        for side, gain in (("hit", lo), ("miss", hi)):
            cases[f"h{h}-{side}"] = r, r.double() * gain, (0, 1028)
    return cases


with torch.no_grad():
    print("parity", sys.version.split()[0], torch.__version__, version("torch2fmodel"),
          "threads", torch.get_num_threads())
    for n in (1023, 1024, 1025):
        run_group(f"mono{n}", tails(n))
    run_group("stereo", stereo())
    try:
        run_group("nearPc", boundary())
    except Exception as exc:
        check("nearPc", "completed bracket and replay", repr(exc)[:160])
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(f"failures expected=0 actual={failures} seconds={time.monotonic()-start:.2f} linux_peak_KiB={rss}")
sys.exit(int(bool(failures)))
