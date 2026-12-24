"""Force Torch's |.| and max decisions to the high-precision ones, and see whether the derivative then agrees."""

import sys, torch, clips, hp
from torch2fmodel import batch as B
from torch2fmodel.modulation import ModulationState, _SafePow03

sgn = lambda q: (q > 0) - (q < 0)


def explain(seed):
    log = {"change": [], "pattern": [], "carry": []}
    rec = []
    ms, tp, sc = hp.modstep, hp.temporal, hp.score

    # Record decisions only in the first test-stream pass (stats given).
    def score(refs, test, stats=None):
        if stats is None:
            return sc(refs, test)
        chans = []

        def modstep(es, st):
            pat, out = ms(es, st)
            chans[-1]["change"].append([sgn(o[0] - s[0]) for o, s in zip(out, st)])
            i = len(chans[-1]["pattern"])
            rp = refs.ch[len(chans) - 1][i][1]
            chans[-1]["pattern"].append([sgn(a - b) for a, b in zip(pat, rp)])
            return pat, out

        def temporal(es, prev, stats=None):
            if not any(prev):
                chans.append(dict(change=[], pattern=[], carry=[]))
            o = tp(es, prev, stats)
            chans[-1]["carry"].append([sgn(a - e) for a, e in zip(o[1], es)])
            return o

        hp.modstep, hp.temporal = modstep, temporal
        try:
            return sc(refs, test, stats)
        finally:
            hp.modstep, hp.temporal = ms, tp
            rec.extend(chans)

    hp.score = score
    try:
        r = clips.run(seed)
    finally:
        hp.score = sc
    D = {k: torch.tensor([c[k] for c in rec], dtype=torch.float64) for k in log}  # [channel, frame, band]
    flips = {k: [0, 0.0] for k in log}
    pos = [0, 0]

    def note(k, x, a, b, s):
        d = torch.sign(x) != s
        if d.any():
            flips[k][0] += int(d.sum())
            flips[k][1] = max(flips[k][1], ((x.abs() / torch.maximum(a.abs(), b.abs()))[d]).max().item())

    om, ot = B._modulation, B._temporal_spread

    def mod(re, te, rs, ts, ret, nw):
        i = pos[0]
        pos[0] += 1
        m, w, rp, tpat, nr, nt = om(re, te, rs, ts, ret, nw)
        s, q = (torch.zeros_like(te) + 1 for _ in range(2))
        if i < D["change"].shape[1]:
            s[0], q[0] = D["change"][:, i], D["pattern"][:, i]
        c = _SafePow03.apply(te)
        d = c - ts.compressed
        if i < D["change"].shape[1]:
            note("change", d[0], c[0], ts.compressed[0], s[0])
        ch = ret * ts.change + ((1 - ret) * hp_fps) * (s * d)
        av = ret * ts.average + (1 - ret) * c
        p = ch / (1 + av / 0.3)
        e = p - rp
        if i < D["change"].shape[1]:
            note("pattern", e[0], p[0], rp[0], q[0])
        return (100 / 109) * (q * e / (1 + rp)).cumsum(-1)[..., -1], w, rp, p, nr, ModulationState(c, ch, av)

    hp_fps = 46.875

    def tem(e, p, r):
        o = ot(e, p, r)
        if not torch.is_grad_enabled():
            return o
        i = pos[1]
        pos[1] += 1
        if i >= D["carry"].shape[1]:
            return o
        s = D["carry"][:, i]
        x = (o.filtered - e)[0]
        note("carry", x, o.filtered[0], e[0], s)
        pick = torch.where(s > 0, o.filtered[0], torch.where(s < 0, e[0], o.pattern[0]))
        return type(o)(torch.cat((pick[None], o.pattern[1:])), o.filtered)

    B._modulation, B._temporal_spread = mod, tem
    try:
        q = clips.run(seed)
    finally:
        B._modulation, B._temporal_spread = om, ot
    print(
        seed,
        r["fam"],
        "e1 %.1e -> %.1e   e2 %.1e -> %.1e" % (r["e1"], q["e1"], r["e2"] or 0, q["e2"] or 0),
        "kink",
        r["kink"],
        {k: (n, "%.1e" % v) for k, (n, v) in flips.items() if n},
        flush=True,
    )
    sym = clips.run(seed, symmetric=True)["e2"] if r["same_channels"] else None
    return dict(
        seed=seed,
        fam=r["fam"],
        kink=r["kink"],
        same_channels=r["same_channels"],
        direction_apart=r["direction_apart"],
        symmetric=sym,
        before=r["e1"],
        after=q["e1"],
        after2=q["e2"] or 0,
        d2=q["d2"],
        dj=q["dr"] - q["dl"],
        maxflip=max((v for n, v in flips.values()), default=0),
    )


if __name__ == "__main__":
    import multiprocessing as mp

    with mp.Pool() as pool:
        rows = pool.map(explain, map(int, sys.argv[1].split(",")), chunksize=1)
    matched = [r for r in rows if r["after"] <= 1e-8 and r["after2"] <= 1e-6]
    ties = [r for r in rows if r not in matched and r["same_channels"] and r["symmetric"] < 1e-6]
    for r in ties:
        print(
            f"CHANNEL TIE {r['seed']} directions {r['direction_apart']:.1e} apart, "
            f"second {r['after2']:.1e} -> {r['symmetric']:.1e} once equal"
        )
    left = [r["seed"] for r in rows if r not in matched and r not in ties]
    print("REPLAY", len(rows), "agree once decisions match", len(matched), "channel ties", len(ties), "left", left)
    sys.exit(bool(left))
