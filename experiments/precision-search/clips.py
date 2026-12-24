"""Compare the scorer and its first two directional derivatives with the high-precision version."""

import collections, json, math, os, random, sys, time, traceback
from types import SimpleNamespace as Clip
import torch
import hp
from hp import M
from torch2fmodel.batch import _score_details_batch
from torch2fmodel.waveform import score as scalar_score

torch.set_num_threads(1)
FAM = (
    "noise",
    "quiet",
    "equal_segments",
    "tone",
    "steady",
    "onset",
    "square_clip",
    "near_equal",
    "dc",
    "gain",
    "pcm_silence_gap",
)


def make(rng, g, fam):
    ch = rng.choice((1, 1, 2))
    n = 1024 * rng.randint(26, 30) + rng.choice((0, 1, 5, 1023, 512))
    amp = 10 ** rng.uniform(1.8, 4.3)
    ref = amp * torch.randn(ch, n, generator=g, dtype=torch.float64) / 3
    if rng.random() < 0.3:
        ref[:, : rng.randint(1, 6) * 1024] = 0
    if fam in ("tone", "steady"):
        f = rng.choice((750.0, 1500.0, 6000.0, 93.75)) if fam == "steady" else 10 ** rng.uniform(1.8, 4.3)
        ref = (amp * torch.sin(2 * torch.pi * f * torch.arange(n, dtype=torch.float64) / 48000)).expand(ch, n).clone()
    if fam == "dc":
        ref = ref * 0 + amp
    if fam == "square_clip":
        ref = ref.sign() * 32767
    ref = ref.round().clamp(-32768, 32767)
    e = 10 ** (rng.uniform(-6, 0) if rng.random() < 0.25 else rng.uniform(0, 4)) * torch.randn(
        ch, n, generator=g, dtype=torch.float64
    )
    t = ref + e
    if fam == "quiet":
        t = 10 ** rng.uniform(-9, 0) * torch.randn(ch, n, generator=g, dtype=torch.float64)
    if fam == "near_equal":
        t = ref + 1e-6 * e
    if fam == "gain":
        t = ref * rng.choice((0.5, 0.9, 1.01, 2.0, 0.1, 1e-3))
    if fam == "steady":
        t = ref * rng.choice((0.5, 0.3)) if rng.random() < 0.5 else ref + 0.25 * ref.roll(8, 1)
    if fam == "equal_segments":
        a = rng.randint(0, 15) * 1024
        b = a + rng.randint(3, 12) * 1024
        t[:, a:b] = ref[:, a:b]
    if fam == "pcm_silence_gap":
        a = rng.randint(0, 15) * 1024
        b = a + rng.randint(3, 12) * 1024
        t[:, a:b] = 0
        t = t.round()
    if fam == "onset":
        t[:, : rng.randint(2, 20) * 1024] *= 1e-7
    if ch == 2 and rng.random() < 0.3:
        t[1] = t[0]
        ref[1] = ref[0]
    return ref.to(torch.int16), t.clamp(-32768, 32767)


H = M(2) ** -80
# Absolute limit for the raw score, and relative limits for the first and second derivatives.
VALUE, FIRST, SECOND = 1e-8, 1e-8, 1e-6


def load(seed):
    """Generate the clip, its batch layout and the ingredients of its direction."""
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    fam = FAM[seed % len(FAM)]
    ref, t = make(rng, g, fam)
    pair = rng.random() < 0.5
    chunk = rng.choice((1, 7, 16))
    noise = torch.randn(t.shape, generator=g, dtype=torch.float64)
    kind = rng.choice(("randn", "grad", "local", "self"))
    start = rng.randint(0, 20) * 1024 if kind == "local" else 0
    # Compare bits, because torch.equal treats 0 and -0 as equal.
    same = t.shape[0] == 2 and torch.equal(*t.view(torch.int64)) and torch.equal(*ref)
    return Clip(
        seed=seed, fam=fam, ref=ref, t=t, pair=pair, chunk=chunk, noise=noise, kind=kind, start=start, same=same
    )


def direction(c, grad):
    if c.kind == "grad" and grad.norm() > 0:
        return grad / grad.abs().max()
    if c.kind == "local":
        m = torch.zeros_like(c.noise)
        m[:, c.start : c.start + 1024] = 1
        return c.noise * m
    if c.kind == "self" and c.t.abs().max() > 0:
        return c.t / c.t.abs().max()
    return c.noise


def batch_side(c, v=None):
    """Differentiate the batch scorer once and twice along v."""
    x = c.t.clone().requires_grad_()
    # Half the clips share a batch with a neighbour at a very different scale.
    other = (c.t.flip(-1) * 1e-6).clamp(-32768, 32767)
    order = (lambda a, b: torch.stack((a, b))) if c.pair else (lambda a, b: a[None])
    s, f, rows = _score_details_batch(order(c.ref, c.ref.roll(5000, -1)), order(x, other), chunk_frames=c.chunk)
    (grad,) = torch.autograd.grad(s.raw[0], x, create_graph=True)
    first = grad.detach()
    v = direction(c, first) if v is None else v
    hv = torch.zeros_like(first)
    if grad.requires_grad:
        (curve,) = torch.autograd.grad((grad * v).sum(), x, allow_unused=True)
        hv = hv if curve is None else curve
    return Clip(
        raw=s.raw[0].item(),
        clip=s.clipped[0].item(),
        mod=f.avg_mod_diff_1b[0].item(),
        adb=f.adb_b[0].item(),
        plan=rows.plans[0],
        v=v,
        first=(first * v).sum().item(),
        first_size=(first * v).abs().sum().item(),
        second=(hv * v).sum().item(),
        second_size=(hv * v).abs().sum().item(),
        finite=bool(torch.isfinite(first).all() and torch.isfinite(hv).all()),
    )


def scalar_side(c, v):
    y = c.t.clone().requires_grad_()
    raw = scalar_score(c.ref, y).raw
    (g,) = torch.autograd.grad(raw, y)
    size = (g * v).abs().sum().item()
    return Clip(raw=raw.item(), first=(g * v).sum().item(), first_size=size, finite=bool(torch.isfinite(g).all()))


def exact_side(c, v, plan, stats=None, trace=None):
    """Difference the high-precision score on both sides."""
    refs = hp.Ref(c.ref.tolist(), plan.retained.start, plan.retained.stop)
    T = [[M(a) for a in row] for row in c.t.tolist()]
    V = [[M(a) for a in row] for row in v.tolist()]
    f0, m0, b0 = hp.score(refs, T, stats, trace)
    # The tangent of tiny inputs needs a step below their magnitude.
    h = H * M(max(c.t.abs().max().item(), 1e-9)) / M(max(v.abs().max().item(), 1e-30))
    fp = hp.score(refs, [[a + h * b for a, b in zip(p, q)] for p, q in zip(T, V)])[0]
    fm = hp.score(refs, [[a - h * b for a, b in zip(p, q)] for p, q in zip(T, V)])[0]
    d2 = float((fp - 2 * f0 + fm) / h / h)
    return Clip(raw=f0, mod=m0, adb=b0, right=float((fp - f0) / h), left=float((f0 - fm) / h), second=d2)


def compare(b, s, e):
    """Return the relative errors of the batch (b) and scalar (s) results against the exact ones (e)."""
    scale = max(b.first_size, s.first_size, abs(e.right), abs(e.left)) or 1.0
    lo, hi = min(e.right, e.left), max(e.right, e.left)
    kink = hi - lo > 1e-15 * scale
    outside = lambda z: max(lo - z, z - hi, 0.0) / scale if math.isfinite(z) else math.inf
    second = abs(b.second - e.second) / max(b.second_size, abs(e.second), 1e-300)
    return dict(
        eval=abs(float(M(b.raw) - e.raw)),
        evals=abs(float(M(s.raw) - e.raw)),
        emod=abs(float(M(b.mod) - e.mod)),
        eadb=abs(float(M(b.adb) - e.adb)),
        e1=outside(b.first),
        e1s=outside(s.first),
        split=abs(b.first - s.first) / scale,  # Batch against scalar.
        e2=None if kink else second,
        kink=kink,
        finite=b.finite and s.finite,
        dr=e.right,
        dl=e.left,
        got=b.first,
        got_scalar=s.first,
        scale=scale,
        d2=e.second,
        got2=b.second,
        sc2=b.second_size,
    )


def within(error, limit):
    """Reject NaN as well as a large error. None marks a check we did not make."""
    return error is None or error <= limit


def wrong(r):
    """Return why no replay can excuse this clip, or None."""
    if not r["finite"]:
        return "nonfinite derivative"
    if not (within(r["eval"], VALUE) and within(r["evals"], VALUE)):
        return "wrong score"
    return None


def agrees(r):
    return within(r["split"], FIRST) and within(r["e1"], FIRST) and within(r["e1s"], FIRST) and within(r["e2"], SECOND)


def run(seed, symmetric=False, bump=0.0):
    """Compare one clip. For controls, give both channels one direction, or scale the second by 1 + bump."""
    c = load(seed)
    b = batch_side(c)
    if symmetric or bump:
        v = b.v.clone()
        v[1] = (v[0] if symmetric else v[1]) * (1 + bump)
        b = batch_side(c, v)
    stats = collections.Counter()
    result = compare(b, scalar_side(c, b.v), exact_side(c, b.v, b.plan, stats))
    return dict(
        seed=seed,
        fam=c.fam,
        same_channels=c.same,
        pair=c.pair,
        kind=c.kind,
        ch=c.t.shape[0],
        raw=b.raw,
        **result,
        stats=dict(stats),
    )


def job(a):
    try:
        return run(a)
    except Exception:
        return dict(seed=a, error=traceback.format_exc()[-1500:])


if __name__ == "__main__":
    import multiprocessing as mp

    secs, base = float(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    n = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    print("backend", hp.BACKEND, "torch", torch.__version__, "cpus", n, "base seed", base, flush=True)
    rows = []

    def seeds():
        i = base
        while time.time() - t0 < secs:
            yield i
            i += 1

    if n == 1:
        it = map(job, seeds())
    else:
        pool = mp.Pool(n)
        it = pool.imap_unordered(job, (s for s in range(base, base + 100000)))
    tot = collections.Counter()
    reach = collections.Counter()
    fams = collections.Counter()
    for r in it:
        rows.append(r)
        tot.update(r.get("stats", {}))
        reach.update(r.get("stats", {}).keys())
        fams[r.get("fam", "error")] += 1
        if "error" in r:
            print("ERR", r["seed"], r["error"], flush=True)
        elif wrong(r) or not agrees(r):
            q = dict(r)
            q.pop("stats")
            print("FLAG", json.dumps(q), flush=True)
        if time.time() - t0 > secs:
            break
    if n > 1:
        pool.terminate()
    ok = [r for r in rows if "eval" in r]
    print(
        "CLIPS",
        len(rows),
        "distinct seeds",
        len({r["seed"] for r in rows}),
        dict(fams),
        "one-sided slopes differ, so no second-derivative check",
        sum(r["kink"] for r in ok),
    )
    print(
        "batched with a neighbour",
        sum(r["pair"] for r in ok),
        "directions",
        dict(collections.Counter(r["kind"] for r in ok)),
    )
    print(
        "scores <0, interior, >100:",
        sum(r["raw"] < 0 for r in ok),
        sum(0 <= r["raw"] <= 100 for r in ok),
        sum(r["raw"] > 100 for r in ok),
    )
    print("BRANCH events", dict(tot))
    print("BRANCH clips", dict(reach))
    for k in ("eval", "evals", "emod", "eadb", "e1", "e1s", "split", "e2"):
        z = sorted(r[k] for r in ok if r[k] is not None)
        print(k, "median", z[len(z) // 2], "p99", z[int(len(z) * 0.99)], "max", z[-1])
    errors = sum("error" in r for r in rows)
    bad = {r["seed"]: wrong(r) for r in ok if wrong(r)}
    flagged = [r["seed"] for r in ok if not wrong(r) and not agrees(r)]
    import explain

    with mp.Pool(n) as pool:
        unexplained = explain.report(pool.map(explain.explain, flagged, chunksize=1))
    print("CLIPS with identical channels", sum(r["same_channels"] for r in ok), "of", len(ok))
    print("RESULT errors", errors, "wrong", bad, "unexplained", unexplained)
    sys.exit(bool(errors or bad or unexplained or not ok))
