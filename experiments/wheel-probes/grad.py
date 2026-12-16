"""Installed-wheel CPU gradient audit. Run with python -I grad.py."""
import math
import sys
from importlib.metadata import version
from time import monotonic
from unittest.mock import patch

import torch as t
import torch2fmodel as f
from torch2fmodel import batch

t.set_num_threads(1)
t.set_num_interop_threads(1)
start = monotonic()
print("grad", sys.version.split()[0], t.__version__, version("torch2fmodel"), flush=True)
assert (sys.version_info[:3], t.__version__, version("torch2fmodel")) == (
    (3, 12, 12), "2.13.0+cpu", "0.9.1")
H = 1024
N = 26 * H + 317
t.manual_seed(249)
r = t.randint(500, 6001, (1, N)) * (2 * t.randint(2, (1, N)) - 1)
r = r.short()
x = .64 * r.double() + t.randn(1, N, dtype=t.float64) * 321
zero = t.zeros_like(r)
cases = {}


def add(name, ref, pred, first, stop):
    cases[name] = (ref, pred, first, stop)


add("full", r, x, 0, 26)
late = r.clone()
late[:, :2*H+6] = 0
add("late", late, x, 2, 26)
for k in (24, 25):
    short = r.clone()
    short[:, k*H-4:] = 0
    add(str(k), short, x, 0, k)
for value in (200, 201):
    edge = zero.clone()
    edge[:, 1019] = value
    add(str(value), edge, x, 0, int(value > 200))
miss = zero.clone()
miss[:, 4200] = 201
add("miss", miss, x, 4, 4)
add("empty", zero, t.full_like(x, -32768), 0, 0)
add("silent", r, x * 0, 0, 26)
add("tiny", r, r.double() * 2**-40, 0, 26)
add("match", r, r.double(), 0, 26)
add("rail", r, t.where(x > 0, 32767., -32768.).double(), 0, 26)
add("stereo", t.cat([late, -late]), t.cat([x, x.flip(-1)]), 2, 26)
add("oneEar", r.expand(2, -1), t.cat([x, x * 0]), 0, 26)
failures = []
reviews = []


def report(name, ok, metrics, review=False):
    if not ok:
        (reviews if review else failures).append(name)
    print("ok" if ok else ("review" if review else "FAIL"), name, metrics, flush=True)


def run(name, fn, *args):
    try:
        fn(*args)
    except Exception as exc:
        report(name, False, f"{type(exc).__name__} {str(exc)[:140]}")


def bad(a, b):
    return int((~t.isclose(a, b, atol=1e-10, rtol=1e-6)).sum())


def grad(y, p, keep=False):
    return t.autograd.grad(y, p, retain_graph=keep)[0]


solo = {}


def single(name):
    ref, pred, a, b = cases[name]
    plan = f.mcgill_read_plan(ref).retained
    if (plan.start, plan.stop) != (a, b):
        report(name, False, f"plan expected={a},{b} got={plan.start},{plan.stop}")
    p = pred.detach().requires_grad_()
    score = f.score(ref, p).raw
    g = grad(score, p)
    solo[name] = float(score.detach()), g
    if not (t.isfinite(score) and t.isfinite(g).all()):
        report(name, False, "nonfinite scalar")


def mixed(names, chunk):
    refs = t.stack([cases[n][0] for n in names])
    p = t.stack([cases[n][1] for n in names])
    if chunk == 1:
        for i, n in enumerate(names):
            a, b = cases[n][2:]
            p[i, :, (b+1)*H if a < b else 0:] = 32767
    p.requires_grad_()
    out = f.score_batch(refs, p, chunk_frames=chunk)
    for i, n in enumerate(names):
        a, b = cases[n][2:]
        y = out.raw[i].item()
        G = grad(out.raw[i], p, i+1 < len(names))
        g = G[i]
        cutoff = (b+1)*H if b > a else 0
        leak = int(G.count_nonzero() - g.count_nonzero())
        tail = int(g[:, cutoff:].count_nonzero())
        nf = int((~t.isfinite(G)).sum())
        peak = g.abs().max().item()
        label = f"{n}/{chunk}"
        extra = ""
        if n == "late":
            extra = f" preroll={g[:, :H].abs().max().item():.3g}"
        if n == "full":
            extra = f" partial={g[:, 26*H:].abs().max().item():.3g}"
        if n == "oneEar":
            extra = f" silentEar={g[1].abs().max().item():.3g}"
        ok = math.isfinite(y) and not (nf or leak or tail) and not g[:, 0].count_nonzero()
        if n == "full":
            ok = ok and peak > 0 and g[:, 26*H:].count_nonzero() > 0
        if n == "late":
            ok = ok and g[:, :H].count_nonzero() > 0
        report(label, ok, f"raw={y:.10g} peak={peak:.3g} nf,neighbor,ignored,origin=0? "
               f"{nf},{leak},{tail},{g[0,0].item():.2g}{extra}")
        if n in solo:
            sy, sg = solo[n]
            count = bad(g, sg)
            if count or not math.isclose(y, sy, abs_tol=1e-10, rel_tol=1e-10):
                j = int((g-sg).abs().argmax())
                report(label+"/scalar", False, f"raw_expected={sy:.12g} bad={count} flat={j} "
                       f"expected={sg.flatten()[j]:.9g} got={g.flatten()[j]:.9g}", True)


def normalized(names, dtype):
    ref = t.stack([cases[n][0] for n in names]).to(dtype) / 32768
    p = t.stack([cases[n][1] for n in names]).to(dtype) / 32768
    p[p == 32767/32768] = 1.
    p.requires_grad_()
    pcm = (p.detach().double()*32768).clamp_max(32767).requires_grad_()
    raw = f.score_batch((ref*32768).short(), pcm).raw
    expected = grad(raw.sum(), pcm)
    saturated = (raw.detach() < 0) | (raw.detach() > 100)
    expected[saturated] = 0
    expected[p.detach() > 32767/32768] = 0
    y = f.two_f_model(p, ref, channel_dim=-2)
    g = grad(y.sum(), p)
    off = bad(g, (expected*32768).to(dtype))
    strict = int(g[saturated].count_nonzero()) + int(g[p == 1].count_nonzero())
    ok = t.equal(y, raw.detach().clamp(0, 100)) and t.isfinite(g).all() and not (off or strict)
    report("/".join(names)+str(dtype), ok, f"clipped={int(saturated.sum())} "
           f"bad,blocked=0? {off},{strict} peaks={[float(f'{v:.3g}') for v in g.abs().flatten(1).amax(1)]}")


def stall(level):
    target = (r.int() // level).double()
    gains = (0., 2**-40, 2**-16, .5)
    p = (target[None] * x.new_tensor(gains)[:, None, None] / 32768).requires_grad_()
    y = f.two_f_model(p, target.expand_as(p)/32768, channel_dim=-2)
    g = grad(y.sum(), p)
    for k, s, v in zip(gains, y.detach(), g):
        print(f"ref_div={level} gain={k:.4g} clipped={s:.10g} grad_nz={v.count_nonzero()} peak={v.abs().max():.4g}")
    flat = 0 < y[1].item() < 100 and not g[1].count_nonzero() and y[-1].item() > y[1].item()
    report(f"gain/{level}", t.isfinite(g).all() and t.isfinite(y).all()
           and (not 0 < y[-1].item() < 100 or g[-1].count_nonzero() > 0),
           f"expect finite and active at interior gain 0.5, tiny_interior_stall={bool(flat)}")


# Observe the installed mono caller's branch decisions without replacing its arithmetic.
def trace(h, detached=False):
    flags = []
    def wrap(fn):
        def call(*args):
            z = fn(*args)
            with t.no_grad():
                if fn.__name__ == "_detection":
                    flags.extend([z.signed_db.sign(), z.trunc_db, z.level > 0,
                                  z.pc > .5, z.qc > 0])
                elif fn.__name__ == "_modulation":
                    flags.extend([(z.state.compressed-args[1].compressed).sign(),
                                  (z.pattern[1]-z.pattern[0]).sign()])
                elif fn.__name__ == "_temporal_spread":
                    flags.append((z.filtered-args[0]).sign())
                else:
                    flags.append(z.band_power > 1e-12)
            return z
        return call
    gain = x.new_tensor(h, requires_grad=h == 0)
    scale = gain.detach() if detached else gain
    wave = t.cat([x[:, :-H], x[:, -H:] * (1+scale)], -1)
    with patch.multiple(batch, **{k: wrap(getattr(batch, k)) for k in
                                ("_detection", "_modulation", "_temporal_spread", "_excitation")}):
        y = f.score_batch(t.stack([r, zero]), t.stack([wave, x])).raw[0]
    slope = grad(y + gain*0, gain).item() if h == 0 else None
    return y.item(), slope, t.cat([v.flatten().double() for v in flags])


def direction():
    y, d, base = trace(0)
    yd, dd, _ = trace(0, True)
    same = matched = rejected = joint = 0
    for h in (1e-5, 3e-6, 1e-6, 3e-7, 1e-7):
        up, _, a = trace(h)
        down, _, b = trace(-h)
        fd = (up-down)/(2*h)
        flips = int(((a != base) | (b != base)).sum())
        print(f"h={h:g} flips={flips} fd={fd:.9g} backward={d:.9g} detached={dd:.3g}")
        if not flips:
            same += 1
            matched += abs(d-fd) <= 1e-8+2e-4*abs(fd)
            rejected += abs(dd-fd) > 1e-8+2e-4*abs(fd)
            joint += abs(d-fd) <= 1e-8+2e-4*abs(fd) < abs(dd-fd)
    yr, dr, _ = trace(0)
    report("gainFD", y == yd == yr and d == dr and joint >= 2,
           f"expected>=2 stable={same} matched={matched} detach_rejected={rejected}", same < 2)


for name in cases:
    run(name, single, name)
groups = [("full","200","201","miss"), ("late","24","25","empty"),
          ("silent","tiny","match","rail"), ("stereo","oneEar"), ("empty","200")]
for group in groups:
    run(str(group), mixed, group, 16)
    run(str(group), mixed, group[::-1], 1)
    for dtype in (t.float64, t.float32):
        run(str(group), normalized, group, dtype)
for level in (1, 8, 64):
    run(f"stall/{level}", stall, level)
run("direction", direction)
print(f"elapsed={monotonic()-start:.2f}s scalar={len(solo)}/{len(cases)} failures={failures} review={reviews}")
sys.exit(1 if failures else 2 if reviews else 0)
