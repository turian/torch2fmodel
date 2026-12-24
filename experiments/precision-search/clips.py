"""Compare the scorer and its first two directional derivatives with the high-precision version."""

import collections, json, os, random, sys, time, traceback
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


def run(seed, symmetric=False, bump=0.0):
    """Compare one clip. For controls, give both channels one direction, or scale the second by 1 + bump."""
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    fam = FAM[seed % len(FAM)]
    ref, t = make(rng, g, fam)
    x = t.clone().requires_grad_()
    # Half the clips share a batch with a neighbour at a very different scale.
    pair = rng.random() < 0.5
    other = (t.flip(-1) * 1e-6).clamp(-32768, 32767)
    order = (lambda a, b: torch.stack((a, b))) if pair else (lambda a, b: a[None])
    s, f, rows = _score_details_batch(
        order(ref, ref.roll(5000, -1)), order(x, other), chunk_frames=rng.choice((1, 7, 16))
    )
    raw = s.raw[0]
    plan = rows.plans[0]
    if not plan.retained:
        return dict(seed=seed, fam=fam, skip="empty")
    (grad,) = torch.autograd.grad(raw, x, create_graph=True)
    y = t.clone().requires_grad_()
    r2 = scalar_score(ref, y).raw
    (g2,) = torch.autograd.grad(r2, y)
    v = torch.randn(t.shape, generator=g, dtype=torch.float64)
    kind = rng.choice(("randn", "grad", "local", "self"))
    gd = grad.detach()
    if kind == "grad" and gd.norm() > 0:
        v = gd / gd.abs().max()
    if kind == "local":
        a = rng.randint(0, 20) * 1024
        m = torch.zeros_like(v)
        m[:, a : a + 1024] = 1
        v = v * m
    if kind == "self" and t.abs().max() > 0:
        v = t / t.abs().max()
    if symmetric:
        v = v.clone()
        v[1] = v[0]
    if bump:
        v = v.clone()
        v[1] = v[1] * (1 + bump)
    gv = (gd * v).sum().item()
    gv2 = (g2 * v).sum().item()
    hv = torch.autograd.grad((grad * v).sum(), x, allow_unused=True)[0] if grad.requires_grad else None
    vhv = (hv * v).sum().item() if hv is not None else 0.0
    st = collections.Counter()
    R = hp.Ref(ref.tolist(), plan.retained.start, plan.retained.stop)
    T = [[M(a) for a in c] for c in t.tolist()]
    V = [[M(a) for a in c] for c in v.tolist()]
    f0, m0, b0 = hp.score(R, T, st)
    # The tangent of tiny inputs needs a step below their magnitude.
    h = H * M(max(t.abs().max().item(), 1e-9)) / M(max(v.abs().max().item(), 1e-30))
    fp = hp.score(R, [[a + h * b for a, b in zip(p, q)] for p, q in zip(T, V)])[0]
    fm = hp.score(R, [[a - h * b for a, b in zip(p, q)] for p, q in zip(T, V)])[0]
    dr, dl, d2 = float((fp - f0) / h), float((f0 - fm) / h), float((fp - 2 * f0 + fm) / h / h)
    scale = max((gd * v).abs().sum().item(), abs(dr), abs(dl))
    sc2 = max((hv * v).abs().sum().item() if hv is not None else 0, 0)
    kink = abs(dr - dl) > 1e-15 * scale
    lo, hi = min(dr, dl), max(dr, dl)
    out = lambda z: max(lo - z, z - hi, 0) / scale if scale else 0.0
    fin = all(map(lambda q: torch.isfinite(q).all().item(), (gd, g2) + ((hv,) if hv is not None else ())))
    same = t.shape[0] == 2 and torch.equal(t[0], t[1]) and torch.equal(ref[0], ref[1])
    apart = (v[0] - v[1]).abs().max().item() if same else None
    return dict(
        seed=seed,
        fam=fam,
        same_channels=same,
        direction_apart=apart,
        pair=pair,
        kind=kind,
        ch=t.shape[0],
        raw=raw.item(),
        clip=s.clipped[0].item(),
        eval=abs(float(M(raw.item()) - f0)),
        evals=abs(float(M(r2.item()) - f0)),
        emod=abs(float(M(f.avg_mod_diff_1b[0].item()) - m0)),
        eadb=abs(float(M(f.adb_b[0].item()) - b0)),
        dr=dr,
        dl=dl,
        got=gv,
        got_scalar=gv2,
        scale=scale,
        e1=out(gv),
        e1s=out(gv2),
        kink=kink,
        d2=d2,
        got2=vhv,
        sc2=sc2,
        e2=None if kink else abs(vhv - d2) / max(sc2, abs(d2), 1e-300),
        finite=fin,
        stats=dict(st),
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
        elif "skip" not in r and (
            not r["finite"]
            or max(r["eval"], r["evals"]) > 1e-8
            or max(r["e1"], r["e1s"]) > 1e-8
            or (r["e2"] or 0) > 1e-6
        ):
            q = dict(r)
            q.pop("stats")
            print("FLAG", json.dumps(q), flush=True)
        if time.time() - t0 > secs:
            break
    if n > 1:
        pool.terminate()
    flagged = [r["seed"] for r in rows if "eval" in r and (max(r["e1"], r["e1s"]) > 1e-8 or (r["e2"] or 0) > 1e-6)]
    import explain

    with mp.Pool(n) as pool:
        ex = pool.map(explain.explain, flagged, chunksize=1)
    left = [e for e in ex if e["after"] > 1e-8 or e["after2"] > 1e-6]
    # Identical channels tie in the maximum over channels. Giving both the same direction removes that kink.
    ties = [e for e in left if e["same_channels"] and e["symmetric"] is not None and e["symmetric"] < 1e-6]
    for e in ties:
        print("CHANNEL TIE", json.dumps(e))
    left = [e for e in left if e not in ties]
    print(
        "REPLAY flagged",
        len(flagged),
        "agree once decisions match",
        len(ex) - len(left) - len(ties),
        "of which first derivative only",
        sum(e["kink"] for e in ex if e not in left and e not in ties),
        "agree once channel directions match",
        len(ties),
        "left",
        json.dumps(left),
    )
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
    for k in ("eval", "evals", "emod", "eadb", "e1", "e1s", "e2"):
        z = sorted(r[k] for r in ok if r[k] is not None)
        print(k, "median", z[len(z) // 2], "p99", z[int(len(z) * 0.99)], "max", z[-1])
    errors = sum("error" in r for r in rows)
    bad = [r["seed"] for r in ok if not r["finite"] or max(r["eval"], r["evals"]) > 1e-8]
    print("RESULT errors", errors, "wrong or nonfinite", bad, "unexplained", len(left))
    sys.exit(bool(errors or bad or left or not ok))
