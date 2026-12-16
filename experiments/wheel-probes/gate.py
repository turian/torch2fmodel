"""Run with python -I gate.py. All positions are zero-based at 48 kHz."""
import sys
import time
from importlib.metadata import version
from itertools import accumulate, product

started = time.monotonic()
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import torch2fmodel as model
from torch2fmodel import batch, power, waveform

env = (version("torch2fmodel"), torch.__version__, sys.version.split()[0])
print("gate versions", *env, "threads", torch.get_num_threads())
if env != ("0.9.1", "2.13.0+cpu", "3.12.12"):
    sys.exit("unexpected environment")

H = 1024
B = 2044


def oracle(rows):
    # verify2fmodel v0.9.1 formal/rust/src/lib.rs, formal/lean/ReverseEndpoint.lean.
    # Enumerate by global integer prefix differences, never by forward/reverse blocks.
    n = len(rows[0])
    first, last = [], []
    for row in rows:
        sums = list(accumulate(map(abs, row), initial=0))
        hits = [i for i in range(n - 4) if sums[i + 5] - sums[i] > 200]
        if hits:
            first.append(hits[0])
            last.append(hits[-1] + 4)
    paper = []
    if first:
        earliest, hi = min(first), max(last)
        lo = max(i for i in first if i // B == earliest // B)
        # Publication reading, zero-origin complete frames only.
        paper = [i for i in range(n // H - 1) if i * H <= hi and (i + 2) * H > earliest]
    else:
        # Outside reverse_correct for n < 5. McGill tests the available prefix.
        lo = 0
        hi = n - 1 if n < 5 and any(sum(map(abs, r)) > 200 for r in rows) else 0
    # torch2fmodel v0.9.1 experiments/first-slice/mcgill/README.md
    return (lo, hi), range(lo // H, (hi + 1) // H), paper


def pulse(n, start, total=201):
    # One qualifying window for 201. Every proper subwindow is below threshold.
    row = [0] * n
    row[start:start + 5] = [-40, 40, -40, 40, 160 - total]
    return row


def cases():
    for n, mass in product(range(1, 5), (199, 200, 201, 32768)):
        yield f"short-{n}-{mass}", [[0] * (n - 1) + [-mass]]
    for bits, mass in product(range(32), (199, 200, 201)):
        row = pulse(5, 0, mass)
        yield f"sign-{bits}-{mass}", [[abs(x) * (-1 if bits >> i & 1 else 1)
                                      for i, x in enumerate(row)]]
    yield "overflow", [[-32768] * 5]
    yield "reverse9", [[400] + [0] * 8, [0] * 8 + [400]]
    for edge, delta, mass in product((H, B, 2 * B, 12 * B, 24 * H), range(-2, 3), (200, 201)):
        k = edge + delta
        n = k + 5
        left = pulse(n, max(0, k - 1017))
        right = pulse(n, k, mass)
        for tag, rows in (("tail", [left, right]), ("swap", [right, left]),
                          ("reverse", [left[::-1], right[::-1]]), ("mono", [right])):
            yield f"{tag}-{k}-{mass}", rows
    for end in (H - 2, H - 1, H, 24 * H - 2, 24 * H - 1, 24 * H):
        yield f"upper-{end}", [pulse(end + 13, end - 4)]
    n = 27 * H
    for k in (26571, 26572):
        left, right = pulse(n, 24528), pulse(n, k)
        left[-1] = -32768
        yield f"late-{k}", [left, right]
    yield "pooled-tie", [pulse(n, 24528, 200), pulse(n, 24528, 200)]
    yield "right-only", [[0] * n, [0] * (n - 1) + [32767]]
    yield "late-empty", [pulse(n, 25 * H), [0] * n]


anchors = {
    "sign-0-199": ((0, 0), []),
    "sign-0-200": ((0, 0), []),
    "sign-0-201": ((0, 4), []),
    "overflow": ((0, 4), []),
    "short-4-201": ((0, 3), []),
    "reverse9": ((4, 8), []),
    "upper-1022": ((1018, 1022), []),
    "upper-1023": ((1019, 1023), [0]),
    "late-26571": ((26571, 27647), [25, 26]),
    "late-26572": ((24528, 27647), [23, 24, 25, 26]),
    "pooled-tie": ((0, 0), []),
    "right-only": ((27643, 27647), [26]),
    "late-empty": ((25600, 25604), []),
}
checks = failures = 0


def check(name, expected, actual):
    global checks, failures
    checks += 1
    if expected != actual:
        failures += 1
        if failures <= 12:
            print("FAIL", name, "expected", expected, "actual", actual)


def observe(name, clips, ranges, scalar):
    # Observe the installed caller without replacing any functions. The test
    # varies by lane, channel and time so a shifted read is visible even in preroll.
    ref = torch.tensor(clips, dtype=torch.int16)
    test = ((torch.arange(ref.numel()).reshape(ref.shape) * 7919) % 65521 - 32760).short()
    stop = max(r.stop for r in ranges)
    frames, detected, kept, eligible = [], [], [], []
    calls = {power._frame_power.__code__, waveform.mcgill_detection.__code__,
             waveform.avg_mod_diff_1b.__code__, batch._batch_precursors.__code__}

    def record(f, event, result):
        code = f.f_code
        if code not in calls:
            return
        if event == "call" and code == power._frame_power.__code__:
            x = f.f_locals["frame"]
            frames.extend([x[:, None]] if scalar else x.unbind(2))
        elif event == "call" and code == waveform.mcgill_detection.__code__:
            detected.append(len(frames) - 1)
        elif event == "return" and code == waveform.avg_mod_diff_1b.__code__:
            eligible.append(f.f_locals["x"].size(-1))
        elif event == "return" and code == batch._batch_precursors.__code__ and result is not None:
            kept.extend(result.retained_mask.tolist())
            eligible.extend(result.eligible_mask.tolist())

    sys.setprofile(record)
    try:
        if scalar:
            model.features(ref[0], test[0])
        else:
            model.features_batch(ref, test, chunk_frames=7)
    finally:
        sys.setprofile(None)
    check(name + "/reads", stop, len(frames))
    streams = torch.stack((ref, test)).double()
    for i, actual in enumerate(frames):
        expected = streams.new_zeros((*streams.shape[:-1], 2 * H))
        part = streams[..., i * H:(i + 2) * H]
        expected[..., :part.shape[-1]] = part
        # Never print waveform values.
        check(f"{name}/fft-{i}", True, torch.equal(expected, actual))
    if scalar:
        check(name + "/detection", list(ranges[0]), detected)
        check(name + "/eligible-count", [sum(i >= 24 for i in ranges[0])], eligible)
    else:
        check(name + "/lanes", (len(ranges),) * 2, (len(kept), len(eligible)))
        for j, r in enumerate(ranges):
            check(f"{name}/keep-{j}", [i in r for i in range(stop)], kept[j])
            check(f"{name}/eligible-{j}", [i in r and i >= 24 for i in range(stop)], eligible[j])
    print(name, "reads expected", stop, "actual", len(frames))


group, schedules = [], []
differences = 0
with torch.no_grad():
    for count, (name, rows) in enumerate(cases(), 1):
        bounds, retained, paper = oracle(rows)
        if name in anchors:
            check(name + "/oracle", anchors.pop(name), (bounds, list(retained)))
        complete = [i for i in retained if (i + 2) * H <= len(rows[0])]
        differences += complete != paper
        if name.startswith("late-26") or name in ("pooled-tie", "right-only", "late-empty"):
            group.append(rows)
            schedules.append(retained)
        try:
            ref = torch.tensor(rows, dtype=torch.int16)
            result = model.mcgill_frames(ref)
            expected = (bounds, list(retained))
            actual = (result.bounds, result.frames.tolist())
            check(name, expected, actual)
            plan = model.mcgill_read_plan(ref)
            check(name + "/plan", (bounds, retained.start, retained.stop, 1),
                  (plan.bounds, plan.retained.start, plan.retained.stop, plan.retained.step))
            if name.startswith("late-26") or name in ("pooled-tie", "reverse9", "short-4-201"):
                print(name, "expected", expected, "actual", actual, "paper-complete", paper)
            if name.startswith("late-26") or name in ("late-empty", "upper-1023", "short-4-201"):
                observe(name + "/scalar", [rows], [retained], True)
        except Exception as exc:
            check(name, "success", type(exc).__name__)
    check("missing-controls", [], list(anchors))
    check("batch-size", 5, len(group))
    try:
        observe("mixed/batch", group, schedules, False)
    except Exception as exc:
        check("mixed/batch", "success", type(exc).__name__)
print("gate cases", count, "checks", checks, "historical failures", failures,
      "complete-grid profile differences", differences, "seconds", round(time.monotonic() - started, 3))
sys.exit(int(failures != 0))
