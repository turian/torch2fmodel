"""Run python -I perf.py on Linux. One fresh interpreter per configuration."""
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import time
import weakref
from importlib.metadata import version
from unittest.mock import patch

MIB = 1024**2
TOL = 1e-9
CASES = {
    "silent": (0,),
    "active": (128,),
    "full": (128, 128, 128, 128),
    "mixed": (128, 32, 0, 0),
}


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def worker(case, frames, chunk, split):
    import torch
    import torch2fmodel as twof

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pins = (version("torch2fmodel"), str(torch.__version__), sys.version.split()[0])
    if pins != ("0.9.1", "2.13.0+cpu", "3.12.12"):
        raise RuntimeError(f"unexpected runtime {pins}")

    stops = (frames,) if case == "active" else CASES[case]
    t = torch.arange(frames * 1024)
    wave = 200 * (2 * ((t // 24) % 2) - 1)
    detail = 2 * ((t // 13) % 2) - 1
    ref = torch.stack([(wave + 8 * detail) * (t < n * 1024) for n in stops]).short()[:, None]
    pred = torch.stack([wave + (16 + i) * detail for i in range(len(stops))]).double()[:, None]
    plans = [twof.mcgill_read_plan(r).retained for r in ref]
    # Hold grouping fixed in the full control, including the two-row tail.
    cuts = (0, 1, 2, 4) if split else (0, len(stops))
    groups = [(ref[a:b], pred[a:b]) for a, b in zip(cuts, cuts[1:])]

    def score():
        return [twof.score_batch(r, p, chunk_frames=chunk) for r, p in groups]

    def values(outputs):
        return [[v for out in outputs for v in out[i].detach().tolist()] for i in (0, 1)]

    windows = 0
    rfft = torch.fft.rfft

    def observe(x, *args, **kwargs):
        nonlocal windows
        y = rfft(x, *args, **kwargs)
        if x.shape[-1] != 2048 or kwargs.get("dim") != -1:
            raise ValueError("unexpected FFT layout")
        windows += x.numel() // 2048
        return y

    base = peak()
    with torch.no_grad():
        with patch.object(torch.fft, "rfft", observe):
            warm = values(score())
        times = []
        errors = []
        for _ in range(3):
            start = time.process_time_ns()
            out = score()
            times.append((time.process_time_ns() - start) / 1e6)
            actual = values(out)
            errors.append(delta(warm, actual))
            del out
    forward = peak()

    # Count only live saved tensors, once per backing allocation, including aliases
    # of inputs. Exclude graph metadata and unrelated allocator reservations.
    live = weakref.WeakValueDictionary()

    def pack(x):
        y = x.detach()
        live[id(y)] = y
        return y

    for _, p in groups:
        p.requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda y: y):
        graph = score()
    stores = {}
    for x in live.values():
        s = x.untyped_storage()
        stores[s.data_ptr()] = s.nbytes()
    return dict(plan=[[p.start, p.stop] for p in plans], fft=windows,
                ms=times, repeat_error=max(errors), rss=[base, forward, peak()], saved=sum(stores.values()) / MIB,
                scores=actual, warm=warm, grad=values(graph))


def delta(a, b):
    if any(len(x) != len(y) for x, y in zip(a, b)):
        return math.inf
    diffs = [abs(x - y) for xs, ys in zip(a, b) for x, y in zip(xs, ys)]
    return max(diffs) if all(map(math.isfinite, diffs)) else math.inf


def main():
    deadline = time.monotonic() + 112
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    rows = {}
    failed = False
    configs = [(c, n, 16, 0) for n in (128, 512) for c in ("silent", "active")]
    pairs = [(c, k) for k in (16, 4) for c in ("full", "mixed")]
    configs += [(c, 128, k, g) for c, k in pairs for g in (1, 0)]
    print("torch2fmodel=0.9.1 torch=2.13.0+cpu python=3.12.12 threads=1 "
          "FFT=expected/observed_stream_windows RSS_MiB=base/forward/graph_peaks "
          "scores=raw,clipped abs_tol=1e-9", flush=True)
    for c, n, k, g in configs:
        label = f"{c}/{n}/k{k}/{'group' if g else 'batch'}"
        remaining = deadline - time.monotonic()
        if remaining < 1:
            print("INCOMPLETE wall budget", flush=True)
            return 2
        try:
            data = subprocess.check_output(
                [sys.executable, "-I", os.path.abspath(__file__), c, str(n), str(k), str(g)],
                timeout=remaining, text=True)
            r = json.loads(data)
        except (subprocess.SubprocessError, ValueError) as exc:
            print(label, "INCOMPLETE", exc, flush=True)
            failed = True
            continue
        stops = (n,) if c == "active" else CASES[c]
        expected = 2 * (sum(stops) if g else len(stops) * max(stops))
        raw, clipped = r["scores"]
        err = max(r["repeat_error"], delta(r["scores"], r["grad"]))
        if len(stops) > 1:
            for size in {16, k}:
                control = r if g and k == size else rows.get((c, n, size, 1))
                err = max(err, delta(r["scores"], control["scores"]) if control else math.inf)
        ok = (r["plan"] == [[0, stop] for stop in stops] and err <= TOL
              and len(raw) == len(clipped) == len(stops)
              and all(y == min(100, max(0, x)) and (stop or y == 100)
                      for x, y, stop in zip(raw, clipped, stops)))
        failed |= not ok
        r["ok"] = ok and r["fft"] == expected
        rows[c, n, k, g] = r
        print(label, "scores_ok" if ok else "DISCREPANCY", f"FFT={expected}/{r['fft']}",
              "cpu_ms=" + ",".join(f"{v:.2f}" for v in r["ms"]),
              "RSS=" + "/".join(f"{v:.1f}" for v in r["rss"]),
              f"saved_MiB={r['saved']:.2f} max_err={err:.3g}",
              "scores=" + " ".join(f"{x:.8g},{y:.8g}" for x, y in zip(raw, clipped)),
              "" if ok else f"plans={r['plan']} warm={r['warm']} graph={r['grad']}", flush=True)
    for c in ("silent", "active"):
        a, b = (rows.get((c, n, 16, 0)) for n in (512, 128))
        if a and b and a["ok"] and b["ok"]:
            cpu = statistics.median(a["ms"]) / statistics.median(b["ms"])
            print(f"{c} 512/128 cpu={cpu:.2f} saved_delta_MiB={a['saved'] - b['saved']:.2f}")
    for c, k in pairs:
        a, b = (rows.get((c, 128, k, g)) for g in (0, 1))
        if not (a and b and a["ok"] and b["ok"] and b["saved"] > 0):
            print(c, k, "comparison inconclusive")
            continue
        fft = a["fft"] / b["fft"]
        cpu = statistics.median(a["ms"]) / statistics.median(b["ms"])
        saved = a["saved"] / b["saved"]
        print(f"{c}/k{k} batch/group FFT={fft:.2f} cpu={cpu:.2f} saved={saved:.2f} "
              f"material={fft >= 2 and max(cpu, saved) >= 1.5}")
    return int(failed)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(main())
    print(json.dumps(worker(sys.argv[1], *map(int, sys.argv[2:]))))
