"""Installed CPU wheel only. Run with python -I layouts.py."""
import sys
from importlib.metadata import version
from itertools import product
from time import monotonic

start = monotonic()
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import torch2fmodel as model

env = (version("torch2fmodel"), str(torch.__version__), sys.version.split()[0])
print("layouts versions", *env, "threads", torch.get_num_threads(), flush=True)
if env != ("0.9.1", "2.13.0+cpu", "3.12.12"):
    raise SystemExit("BLOCKED unexpected environment")

tol = 4e-8
failures = checks = rejections = 0
f32, f64 = torch.float32, torch.float64


def check(name, ok, expected, actual, report=False):
    global failures, checks
    checks += 1
    failures += int(not ok)
    if report or not ok:
        print("OK" if ok else "FAIL", name, "expected", expected, "actual", actual, flush=True)


def attempt(name, fn):
    for trial in (1, 2):
        try:
            return fn()
        except Exception as exc:
            check(f"{name}/try{trial}", False, "completion", type(exc).__name__ +
                  " " + " ".join(str(exc).split())[:100])


def compare(name, got, want, report=False):
    if got is None or want is None:
        return
    if got.shape != want.shape:
        check(name, False, tuple(want.shape), tuple(got.shape))
        return
    delta = (got.double() - want).abs().flatten()
    i = int(delta.argmax())
    ok = bool(((got >= 0) & (got <= 100)).all()) and float(delta[i]) <= tol
    shape = tuple(want.shape) if want.ndim < 8 else f"ones^{want.ndim}"
    check(f"{name} shape={shape} maxerr={float(delta[i]):.3g} flat={i}",
          ok, f"{float(want.flatten()[i]):.12g}", f"{float(got.flatten()[i]):.12g}", report)


def pcm(pred, target):
    # One canonical [C,T] pair at a time, independent of layout under test.
    ref = (target.contiguous().double() * 32768).round().to(torch.int32)
    ref[ref == 32768] = 32767
    est = pred.contiguous().double() * 32768
    est[est > 32767] = 32767
    return model.score(ref.short(), est).clipped


def layout(name, p, t, dim, want, chunk=7):
    before = p.clone(), t.clone()
    opts = dict(channel_dim=dim, chunk_frames=chunk)
    contiguous = attempt(name + "/dense", lambda: model.two_f_model(
        p.contiguous(), t.contiguous(), **opts))
    got = attempt(name, lambda: model.two_f_model(p, t, **opts))
    compare(name + "/dense-pcm", contiguous, want)
    compare(name + "/view-dense", got, contiguous)
    compare(name, got, want, True)
    metric = model.TwoFModel(**opts)
    mean = attempt(name + "/module", lambda: metric(p, t))
    if want is not None:
        compare(name + "/mean", mean, want.mean())
        if mean is not None:
            compare(name + "/compute", attempt(name + "/compute", metric.compute), want.mean())
    check(name + "/inputs", torch.equal(p, before[0]) and torch.equal(t, before[1]),
          "unchanged", "modified")


def sliced(x):
    # Invalid sentinels in the backing store must never participate.
    buf = x.new_full((*x.shape[:-1], 2 * x.size(-1) + 1), float("nan"))
    view = buf[..., 1::2]
    view.copy_(x)
    return view


n = 32768
i = torch.arange(n)
ref = torch.stack([a * (2 * (i // k % 2) - 1) for a, k in ((6000, 37), (4500, 53))])
ref[:, :1504] = 0
t = ref.double().repeat(2, 3, 1, 1)
p = t.clone()
for j, k in product(range(2), range(3)):
    row = 3 * j + k
    if row:
        p[j, k, 0, :1024] = (4000 * row + 0.2501) * (2 * (i[:1024] // 7 % 2) - 1).double()
        t[j, k, 1, 2048:4096] += 0.50001
p[1, 2, 1, :2] = torch.tensor([-32768, 32768])
t[1, 2, 0, 5000:5002] = torch.tensor([32768, -32768])
p /= 32768
t /= 32768

for a, b in ((f32, f64), (f64, f32)):
    x, y = p.to(a), t.to(b)
    tag = f"p{x.element_size()*8}t{y.element_size()*8}"
    expected = attempt(tag + "/pcm", lambda: torch.stack(
        [pcm(x[j, k], y[j, k]) for j, k in product(range(2), range(3))]).reshape(2, 3))
    if expected is not None:
        gap = float((expected - expected.flip(0)).abs().max())
        check(tag + "/swap", gap > 2 * tol, ">8e-8", gap, True)
    # [3,C,2,T] has two plausible size-two axes. Keep opposite storage orders.
    u = sliced(x).permute(1, 2, 0, 3)
    v = y.permute(1, 2, 0, 3).transpose(2, 3).contiguous().transpose(2, 3)
    for dim in (1, -3):
        layout(f"{tag}/axis{dim}", u, v, dim, None if expected is None else expected.T)
    layout(tag + "/first", x.permute(2, 0, 1, 3), sliced(y.permute(2, 0, 1, 3)),
           -4, expected, 1)

x, y = p[1, 1], t[1, 1].float()
mono = attempt("mono/pcm", lambda: torch.stack([pcm(x[c:c+1], y[c:c+1]) for c in range(2)]))
layout("implicit", sliced(x), y, None, mono)
layout("explicit", x, sliced(y), -2, attempt("joint/pcm", lambda: pcm(x, y)))
layout("single", x[0], y[0], None, None if mono is None else mono[0])
layout("broadcast", x[:, None, None].expand(2, 1, 3, n), y[:, None, None].expand(2, 1, 3, n),
       1, None if mono is None else mono[:, None].expand(2, 3))
w, z = x[0].unfold(0, 16384, 8192), y[0].unfold(0, 16384, 8192)
layout("overlap", w, z, None, attempt("overlap/pcm", lambda: torch.stack(
    [pcm(w[r:r+1], z[r:r+1]) for r in range(3)])))
dc = torch.tensor([-1., 1.]).double()[:, None].expand(2, 4097)
layout("zero-time-stride", dc, dc.flip(0).float(), 0, attempt("dc/pcm", lambda: pcm(dc, dc.flip(0))))


def high_rank(rank):
    shape = (1,) * (rank - 1) + (4096,)
    want = attempt("rank/pcm", lambda: pcm(x[:1, :4096], y[:1, :4096]))
    layout(f"rank{rank}", x[0, :4096].reshape(shape), y[0, :4096].reshape(shape),
           None, None if want is None else want.reshape(shape[:-1]))


for rank in (64, 65):
    attempt(f"rank{rank}/harness", lambda: high_rank(rank))


def reject(name, pred, target, error=ValueError, **opts):
    global rejections
    before = None
    if not opts:
        metric = model.TwoFModel()
        def seed():
            metric.update(x[0, :4096], y[0, :4096])
            return metric.compute().clone()
        before = attempt(name + "/seed", seed)
    for api in ("function", "module"):
        try:
            if api == "function":
                model.two_f_model(pred, target, **opts)
            else:
                if opts:
                    metric = model.TwoFModel(**opts)
                metric(pred, target)
        except Exception as exc:
            result = type(exc).__name__
        else:
            result = "accepted"
        rejections += 1
        check(name + "/" + api, result == error.__name__, error.__name__, result)
        if api == "module" and before is not None:
            compare(name + "/state", attempt(name + "/state", metric.compute), before)


q = torch.zeros(2, 2)
for key, values in (("channel_dim", (-4, -1, 1, 2, True, 0.0, "0")),
                    ("fs", (True, 48000.0, "48000", 44100)),
                    ("chunk_frames", (0, -1, 1.0, True))):
    for value in values:
        err = TypeError if key == "fs" and type(value) is not int else ValueError
        reject(f"{key}={value!r}", q, q, err, **{key: value})
reject("three-channels", t[0, :, 0], t[0, :, 0], channel_dim=0)
reject("broadcastable", q, q[:1])
reject("scalar", q[0, 0], q[0, 0])
reject("empty-time", q[:, :0], q[:, :0])
reject("empty-leading", q[:0], q[:0])
for side in (0, 1):
    for bad in (q.half(), q.bfloat16(), q.short(), q.bool(), q.to(torch.complex64), []):
        label = getattr(bad, "dtype", "list")
        reject(f"side{side}/{label}", *((bad, q) if side == 0 else (q, bad)), TypeError)
    for dtype in (f32, f64):
        above = torch.nextafter(torch.tensor(1., dtype=dtype), torch.tensor(2., dtype=dtype))
        for val in (float(above), -float(above), float("nan"), float("inf"), -float("inf")):
            bad = sliced(torch.zeros(2, 17, dtype=dtype))
            bad[-1, -1] = val
            good = torch.zeros(2, 17, dtype=f64 if dtype == f32 else f32)
            reject(f"side{side}/{dtype}/{val}", *((bad, good) if side == 0 else (good, bad)))
print(f"layouts checks={checks} rejection_calls={rejections} expected_failures=0 "
      f"actual_failures={failures} elapsed_s={monotonic()-start:.2f}")
sys.exit(int(failures != 0))
