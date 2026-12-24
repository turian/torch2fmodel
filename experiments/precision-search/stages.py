"""Compare each stage and its derivatives with high-precision or exact rational values."""

import collections, math, os, random, sys, time, traceback, warnings
from fractions import Fraction as F
import torch
import hp
from hp import M
from torch2fmodel.detection import mcgill_detection, pool_detection
from torch2fmodel.modulation import mcgill_modulation, ModulationState
from torch2fmodel.excitation import mcgill_excitation
from torch2fmodel.reducers import adb_b, avg_mod_diff_1b
from torch2fmodel.score import score_from_features

try:
    from torch2fmodel.batch import _adb_b_batch
except ImportError:  # Revisions before the shared batch reducer, used for the historical control.
    _adb_b_batch = lambda mask, p, s: adb_b(p[0], s[0])[None]
warnings.simplefilter("ignore")
torch.set_num_threads(1)
MAX, TINY, EPS = sys.float_info.max, 5e-324, 2.0**-52


def nudge(x, k):
    for _ in range(abs(k)):
        x = math.nextafter(x, math.inf if k > 0 else -math.inf)
    return x


class Rec:
    def __init__(s):
        s.n = collections.Counter()
        s.worst = {}
        s.flags = collections.defaultdict(list)

    def cmp(s, key, got, want, scale, tol, info, rep=None):
        """want: exact value. scale: magnitude budget. tol: relative tolerance."""
        s.n[key] += 1
        aw = abs(want)
        if aw > MAX:
            s.n[key + ":unrepresentable"] += 1
            return
        if not math.isfinite(got):
            s.flags[key + ":nonfinite"].append((got, float(want), info()))
            return
        err = float(abs(M(got) - want) / max(scale, aw, M(1e-290)))
        if err > s.worst.get(key, 0):
            s.worst[key] = err
        if err > tol:
            s.flags[key].append((err, got, float(want), info()))


def grads(y, xs):
    g = torch.autograd.grad(y, xs, create_graph=True, allow_unused=True)
    return [torch.zeros_like(x) if a is None else a for a, x in zip(g, xs)]


def detection(rng, R, wide):
    def val():
        c = rng.random()
        if wide:
            return (
                rng.choice((TINY, 2.3e-308, 1e-300, 1e-160, 1e-100, 1e-20, 1e20, 1e100, 1e160, 1e300, MAX))
                if c < 0.4
                else 10 ** rng.uniform(-300, 300)
            )
        if c < 0.2:
            return nudge(1.0, rng.randint(-4, 4))
        return 10 ** rng.uniform(-3, 13)

    r = [val() for _ in range(109)]
    t = []
    for a in r:
        c = rng.random()
        if c < 0.15:
            b = nudge(a, rng.randint(-3, 3))
        elif c < 0.3:
            b = a * 10 ** (rng.randint(-20, 20) / 10)
        elif c < 0.5:
            b = a * 10 ** rng.uniform(-1, 1)
        elif c < 0.6:
            b = a ** (-3 / 7) * (1 + rng.choice((0, 1, -1, 1e8)) * EPS) if a > 1 else val()  # level near 0 dB
        else:
            b = val()
        t.append(min(max(b, TINY), MAX))
    x = torch.tensor([[r]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[t]], dtype=torch.float64, requires_grad=True)
    z = mcgill_detection(x, y)
    for name, out in (("p", z.probability), ("steps", z.steps)):
        gx, gy = grads(out.sum(), (x, y))
        cols = dict(
            v=out,
            dr=gx,
            dt=gy,
            drr=grads(gx.sum(), (x, y))[0],
            drt=grads(gx.sum(), (x, y))[1],
            dtr=grads(gy.sum(), (x, y))[0],
            dtt=grads(gy.sum(), (x, y))[1],
        )
        cols = {k: v.detach().reshape(-1).tolist() for k, v in cols.items()}
        for k in range(109):
            a, b = M(r[k]), M(t[k])
            st = collections.Counter()
            i = 0 if name == "p" else 1
            h = M(2) ** -70
            base = hp.detect1(a, b, st)
            if abs(base[3]) < 1e-9:
                R.n["level within 1e-9 dB of zero"] += 1
                continue
            j = 1 if i else 0 if base[0] < 0.5 else 4  # Differentiate the complement when p saturates.
            f = lambda u, v: hp.detect1(a * (1 + u * h), b * (1 + v * h))[j]
            if i == 0:
                for q in st:
                    R.n["reach detection " + q] += 1
            info = lambda: dict(r=r[k], t=t[k], level=float(base[3]), db=float(base[2]))
            sd, lv = z.signed_db[0, 0, k].item(), z.level[0, 0, k].item()
            # Rounding may only decide a branch for a dB value that is itself within rounding.
            db = abs(10 * hp.log10(a)) + abs(10 * hp.log10(b)) + 1
            R.cmp(f"{name}.db", sd, base[2], db, 1e-12, info)
            R.cmp(f"{name}.level", lv, base[3], db, 1e-12, info)
            if (sd > 0) != (base[2] > 0) or (lv > 0) != (base[3] > 0) or int(sd) != hp.trunc(base[2]):
                R.n["rounding-decided branch"] += 1
                continue
            if base[2] == 0 or (i == 1 and abs(base[2] - hp.trunc(base[2] + (0.5 if base[2] > 0 else -0.5))) < 1e-15):
                R.n["exact tie"] += 1
                continue
            v0 = base[j]
            up, dn, rt, lt = f(1, 0), f(-1, 0), f(0, 1), f(0, -1)
            mix = f(1, 1) - f(1, -1) - f(-1, 1) + f(-1, -1)
            D = dict(
                v=base[i],
                dr=(up - dn) / 2 / h / a,
                dt=(rt - lt) / 2 / h / b,
                drr=(up - 2 * v0 + dn) / h / h / a / a,
                dtt=(rt - 2 * v0 + lt) / h / h / b / b,
                drt=mix / 4 / h / h / a / b,
            )
            D["dtr"] = D["drt"]
            # Conditioning: absolute error of dB values relative to the difference.
            cond = 1 + float((abs(10 * hp.log10(a)) + 1) / abs(base[2])) + float(1 / abs(base[3]))
            for q, w in D.items():
                tol = 2e-13 * cond * 30
                if q == "v" and not i:
                    R.cmp(f"{name}.{q}", cols[q][k], w, M(1), 1e-13 * cond, info)
                else:
                    R.cmp(
                        f"{name}.{q}",
                        cols[q][k],
                        w,
                        {
                            "drr": abs(D["dr"] / a),
                            "dtt": abs(D["dt"] / b),
                            "drt": abs(D["dr"] / b),
                            "dtr": abs(D["dt"] / a),
                        }.get(q, 0),
                        tol,
                        info,
                    )


def modulation(rng, R, wide):
    lim = 300 if wide else 12

    def val(z=0.1):
        c = rng.random()
        if c < z:
            return 0.0
        if wide and c < 0.3:
            return rng.choice((TINY, 2.3e-308, 1e-300, 1e-200, 1e-100, 1e-30, 1e200, 1e300))
        return 10 ** rng.uniform(-lim if wide else -2, lim)

    es = [[[val() for _ in range(109)]] for _ in range(2)]
    st = [[[[(val() ** 0.3 if q != 1 else val() ** 0.3) for _ in range(109)]] for _ in range(2)] for q in range(3)]
    for s in range(2):
        for k in range(109):
            c = rng.random()
            if c < 0.1:
                st[0][s][0][k] = (es[s][0][k]) ** 0.3
            elif c < 0.2:
                st[0][s][0][k] = nudge(es[s][0][k] ** 0.3, 1)
            if s and rng.random() < 0.2:
                es[1][0][k] = es[0][0][k]
                [st[q][1][0].__setitem__(k, st[q][0][0][k]) for q in range(3)]
    x = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (es, *st)]
    out = mcgill_modulation(x[0], ModulationState(*x[1:]))
    pat, nst = [], []
    X = [[[M(a) for a in v[s][0]] for s in range(2)] for v in (es, *st)]
    for s in range(2):
        a, b = hp.modstep(X[0][s], list(zip(X[1][s], X[2][s], X[3][s])))
        pat.append(a)
        nst.append(b)
    m = M(100) / 109 * sum((abs(a - b) / (1 + b) for a, b in zip(pat[1], pat[0])), M(0))
    w = sum((q[2] / (q[2] + n) for q, n in zip(nst[0], hp.WNOISE)), M(0))
    R.cmp("mod.value", out.modulation.item(), m, 0, 1e-9, lambda: "vector")
    R.cmp("mod.weight", out.weight.item(), w, 0, 1e-12, lambda: "vector")
    gp = grads(out.pattern.sum(), x)
    g2 = grads(gp[0].sum(), x)
    h = M(2) ** -70
    for s in range(2):
        for k in range(109):
            z = [X[q][s][k] for q in range(4)]
            r = hp.RM[k]

            def P(e, c0, d0, a0):
                c = e**hp.P03 if e > 0 else M(0)
                return (r * d0 + (1 - r) * hp.FPS * abs(c - c0)) / (1 + (r * a0 + (1 - r) * c) / hp.P03)

            f0 = P(*z)
            info = lambda: dict(es=float(z[0]), prev=[float(q) for q in z[1:]], band=k)
            c = z[0] ** hp.P03 if z[0] > 0 else M(0)
            R.n[
                "reach modulation " + ("es=0" if z[0] == 0 else "tie" if c == z[1] else "up" if c > z[1] else "down")
            ] += 1
            R.cmp("pattern.v", out.pattern[s, 0, k].item(), f0, abs(c) + abs(z[1]), 1e-13, info)
            near = z[0] == 0 or abs(c - z[1]) <= 1e-13 * abs(c)
            if near:
                R.n["at or beside |.| kink"] += 1
                continue
            up, dn = P(z[0] * (1 + h), *z[1:]), P(z[0] * (1 - h), *z[1:])
            g = (up - dn) / 2 / h / z[0]
            gg = (up - 2 * f0 + dn) / h / h / z[0] / z[0]
            den = 1 + (r * z[3] + (1 - r) * c) / hp.P03
            sc = (1 - r) * hp.FPS * hp.P03 * c / z[0] / den
            sc = sc + f0 / den * (1 - r) * c / z[0]
            R.cmp("pattern.des", gp[0][s, 0, k].item(), g, sc, 1e-12, info)
            R.cmp("pattern.des2", g2[0][s, 0, k].item(), gg, sc / z[0], 1e-11, info)


def excite(rng, R, wide):
    p = [0.0] * 1025
    mode = rng.choice(("floor", "random", "sparse"))
    for b in rng.sample(range(109), 40 if mode == "floor" else 109):
        row = hp.GROUPS[b]
        k, w = rng.choice(row)
        if mode == "floor":
            p[k] = nudge(float(hp.FLOOR / hp.GAIN[k] / w), rng.randint(-6, 6)) if k else 0.0
        else:
            p[k] = 10 ** rng.uniform(-320 if wide else -14, 7 if mode == "sparse" else 3)
    x = torch.tensor(p, dtype=torch.float64, requires_grad=True)
    out = mcgill_excitation(x)
    st = collections.Counter()
    P = [M(a) for a in p]
    e0 = hp.excitation(P, st)
    for q, n in st.items():
        R.n["reach excitation " + q] += n
    w = torch.tensor([10 ** rng.uniform(-6, 0) for _ in range(109)], dtype=torch.float64)
    W = [M(a) for a in w.tolist()]
    for k in range(109):
        R.cmp("excite.v", out.unsmeared[k].item(), e0[k], 0, 1e-12, lambda: dict(band=k))
    # Grouping, elementwise around the floor, in exact terms.
    for b in range(109):
        t = sum((P[k] * hp.GAIN[k] * q for k, q in hp.GROUPS[b]), M(0))
        R.cmp("group.v", out.band_power[b].item(), max(t, hp.FLOOR), 0, 5e-12, lambda: dict(band=b, sum=float(t)))
    # Derivative of band powers at bins feeding only one band, both sides of the floor.
    (gb,) = grads(out.band_power.sum(), (x,))
    tot = [sum((P[k] * hp.GAIN[k] * q for k, q in g), M(0)) for g in hp.GROUPS]
    if not hasattr(excite, "feed"):
        excite.feed = collections.defaultdict(list)
        for b, g in enumerate(hp.GROUPS):
            for k, q in g:
                excite.feed[k].append((b, q))
    near = lambda b: abs(tot[b] / hp.FLOOR - 1) < 5e-12
    for k, fs in excite.feed.items():
        if k == 0 or any(near(b) for b, _ in fs):
            R.n["bins within rounding of floor" if k else "bin zero"] += 1
            continue
        R.cmp(
            "group.d",
            gb[k].item(),
            sum((hp.GAIN[k] * q for b, q in fs if tot[b] > hp.FLOOR), M(0)),
            0,
            5e-12,
            lambda: dict(bin=k),
        )
    if any(near(b) for b in range(109)):
        return
    v = [a * rng.uniform(-1, 1) for a in p]
    h = M(2) ** -70
    V = [M(a) for a in v]
    L = lambda s: sum((a * b for a, b in zip(W, hp.excitation([q + s * h * u for q, u in zip(P, V)]))), M(0))
    f0, up, dn = L(0), L(1), L(-1)
    vt = torch.tensor(v, dtype=torch.float64)
    (g,) = grads((w * out.unsmeared).sum(), (x,))
    (hv,) = grads((g * vt).sum(), (x,))
    R.cmp("excite.jvp", (g * vt).sum().item(), (up - dn) / 2 / h, M((g * vt).abs().sum().item()), 1e-11, lambda: mode)
    R.cmp(
        "excite.hvp",
        (hv * vt).sum().item(),
        (up - 2 * f0 + dn) / h / h,
        M((hv * vt).abs().sum().item()),
        1e-10,
        lambda: mode,
    )


A, B, CC, K0, K1 = (F(s) for s in ("-0.0282", "0.8628", "56.1345", "27.1451", "86.3515"))


def scoring(rng, R, wide):
    for _ in range(50):
        m = 10 ** rng.uniform(-60 if wide else -3, 60 if wide else 3) * rng.choice((1, 1, 1, -1 if wide else 1))
        c = rng.random()
        ex = lambda m, b: CC / (1 + (A * F(m) - B) ** 2) - K0 * F(b) + K1
        if c < 0.6:
            goal = rng.choice((0, 100))
            b = nudge(float((CC / (1 + (A * F(m) - B) ** 2) + K1 - goal) / K0), rng.randint(-5, 5))
        else:
            b = rng.uniform(-1, 5)
        x = torch.tensor([m], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([b], dtype=torch.float64, requires_grad=True)
        try:
            s = score_from_features(x, y)
        except ValueError:
            if not wide:
                raise
            R.n["score rejected"] += 1
            continue
        want = ex(m, b)
        clip = min(max(want, F(0)), F(100))
        info = lambda: dict(m=m, b=b)
        R.n["reach score " + ("low" if want < 0 else "high" if want > 100 else "interior")] += 1
        near = min(abs(want), abs(want - 100)) < F(1, 10**13)
        R.n["reach score within 1e-13 of an edge"] += near
        q = lambda f: M(f.numerator) / M(f.denominator)
        R.cmp("score.raw", s.raw.item(), q(want), M(200), 4 * EPS, info)
        R.cmp("score.clip", s.clipped.item(), q(clip), M(200), 4 * EPS, info)
        gx, gy = grads(s.clipped.sum(), (x, y))
        raw = s.raw.item()
        # Exactly at 0 or 100, PyTorch gives the whole slope through 2.13 and none from 2.14. Either is valid.
        edge = raw in (0, 100)
        R.n["reach score exactly at an edge"] += edge
        live = 0 <= raw <= 100 and not (edge and gy.item() == 0)
        D = 1 + (A * F(m) - B) ** 2
        u = 2 * A * (A * F(m) - B)
        dx = -CC * u / D**2 if live else F(0)
        dxx = CC * (2 * u * u / D**3 - 2 * A * A / D**2) if live else F(0)
        R.cmp("score.dm", gx.item(), q(dx), 0, 1e-13, info)
        R.cmp("score.db", gy.item(), q(-K0 if live else F(0)), 0, 1e-15, info)
        if gx.requires_grad:
            R.cmp("score.dmm", grads(gx.sum(), (x,))[0].item(), q(dxx), q(abs(2 * CC * A * A / D**2)), 1e-12, info)


def reducers(rng, R, wide):
    q = lambda f: M(f.numerator) / M(f.denominator)
    for _ in range(20):
        ch, n = rng.choice((1, 2)), rng.randint(1, 5)
        ex = rng.uniform(-300, 0) if wide else 0
        ew = rng.uniform(-320, 290) if wide else 0
        const = rng.random() < 0.2
        near = rng.random() < 0.3
        base = 10 ** rng.uniform(-5, 5)
        xs = [
            [
                (base if const else nudge(base, rng.randint(-3, 3)) if near else 10 ** rng.uniform(-6, 4))
                * 10**ex
                * (rng.random() > 0.1)
                for _ in range(n)
            ]
            for _ in range(ch)
        ]
        ws = [
            [
                (10 ** rng.uniform(-8 if rng.random() < 0.3 else -1, 2)) * 10**ew * (rng.random() > 0.15)
                for _ in range(n)
            ]
            for _ in range(ch)
        ]
        if any(sum(map(F, w)) == 0 for w in ws):
            R.n["zero weight row"] += 1
            continue
        x = torch.tensor(xs, dtype=torch.float64, requires_grad=True)
        w = torch.tensor(ws, dtype=torch.float64, requires_grad=True)
        try:
            y = avg_mod_diff_1b(x, w, warmup_frames=24)
        except ValueError:
            if not wide:
                raise
            R.n["mean rejected"] += 1
            continue
        X, W = [[F(a) for a in r] for r in xs], [[F(a) for a in r] for r in ws]
        T = [sum(r) for r in W]
        mean = [sum(a * b for a, b in zip(p, r)) / t for p, r, t in zip(X, W, T)]
        info = lambda: dict(x=xs, w=ws)
        R.n["reach mean channels %d" % ch] += 1
        R.n["reach mean subnormal weights"] += max(map(max, ws)) < 2.3e-308
        R.cmp("mean.v", y.item(), q(sum(mean) / ch), 0, 1e-14, info)
        gx, gw = grads(y, (x, w))
        sp = [max(p) - min(p) for p in X]
        for c in range(ch):
            for i in range(n):
                R.cmp("mean.dx", gx[c, i].item(), q(W[c][i] / T[c] / ch), 0, 1e-14, info)
                R.cmp("mean.dw", gw[c, i].item(), q((X[c][i] - mean[c]) / T[c] / ch), q(sp[c] / T[c] / ch), 1e-14, info)
        vx = [[rng.uniform(-1, 1) * a for a in r] for r in xs]
        vw = [[rng.uniform(-1, 1) * a for a in r] for r in ws]
        tx, tw = (torch.tensor(v, dtype=torch.float64) for v in (vx, vw))
        for name, tan in (("x", (tx, torch.zeros_like(tw))), ("w", (torch.zeros_like(tx), tw))):
            _, (hx, hw) = torch.autograd.functional.hvp(
                lambda a, b: avg_mod_diff_1b(a, b, warmup_frames=24), (x.detach(), w.detach()), tan
            )
            for c in range(ch):
                dX, dW = [F(a) for a in tan[0][c].tolist()], [F(a) for a in tan[1][c].tolist()]
                sW = sum(dW)
                dT = sum(abs(a) for a in dW)
                dm = (
                    sum(a * b for a, b in zip(dX, W[c])) / T[c]
                    + sum((a - mean[c]) * b for a, b in zip(X[c], dW)) / T[c]
                )
                bm = max(abs(a) for a in dX) + sp[c] * dT / T[c]
                for i in range(n):
                    R.cmp(
                        f"mean.hvp_{name}->x",
                        hx[c, i].item(),
                        q((dW[i] / T[c] - W[c][i] * sW / T[c] ** 2) / ch),
                        q(dT / T[c] / ch),
                        1e-13,
                        info,
                    )
                    want = ((dX[i] - dm) / T[c] - (X[c][i] - mean[c]) * sW / T[c] ** 2) / ch
                    R.cmp(
                        f"mean.hvp_{name}->w",
                        hw[c, i].item(),
                        q(want),
                        q((bm + sp[c] * dT / T[c]) / T[c] / ch),
                        1e-13,
                        info,
                    )
        # Detected distortion steps
        n = rng.randint(1, 6)
        s = [rng.choice((0.0, 10 ** rng.uniform(-300 if wide else -4, 250 if wide else 3))) for _ in range(n)]
        p = [rng.choice((nudge(0.5, -1), 0.5, nudge(0.5, 1), 0.0, 1.0, rng.random())) for _ in range(n)]
        st = torch.tensor(s, dtype=torch.float64, requires_grad=True)
        pt = torch.tensor(p, dtype=torch.float64)
        for nm, y in (
            ("adb", adb_b(pt, st)),
            ("adb_batch", _adb_b_batch(torch.ones(1, n, dtype=torch.bool), pt[None], st[None])[0]),
        ):
            on = [a > 0.5 for a in p]
            tot = sum(F(a) for a, o in zip(s, on) if o)
            c = sum(on)
            R.n["reach adb " + ("none" if not c else "zero total" if not tot else "log")] += 1
            want = M(0) if not c else M(-0.5) if not tot else hp.log10(q(tot / c))
            info = lambda: dict(p=p, s=s)
            R.cmp(nm + ".v", y.item(), want, M(1), 1e-13, info)
            (g,) = grads(y, (st,))
            for i in range(n):
                R.cmp(nm + ".ds", g[i].item(), 1 / q(tot) / hp.log(M(10)) if on[i] and tot else M(0), 0, 1e-13, info)
            if g.requires_grad:
                vt = torch.tensor([a * rng.uniform(-1, 1) for a in s], dtype=torch.float64)
                (hv,) = grads((g * vt).sum(), (st,))
                sv = sum(F(a) for a, o in zip(vt.tolist(), on) if o)
                sa = sum(abs(F(a)) for a, o in zip(vt.tolist(), on) if o)
                for i in range(n):
                    k = (1 / q(tot) / q(tot) / hp.log(M(10))) if tot and on[i] else M(0)
                    R.cmp(nm + ".hvp", hv[i].item(), -k * q(sv), k * q(sa), 1e-13, info)


def pooling(rng, R, wide):
    ch = 2
    p = [
        [
            rng.choice((0.0, 1.0, 10 ** rng.uniform(-18, 0), nudge(1.0, -rng.randint(1, 9))))
            if rng.random() < 0.1
            else 10 ** rng.uniform(-6, -1.5)
            for _ in range(109)
        ]
        for _ in range(ch)
    ]
    s = [[10 ** rng.uniform(-3, 2) for _ in range(109)] for _ in range(ch)]
    pt, st = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (p, s))
    z = pool_detection(pt, st)
    pm = [max(F(a), F(b)) for a, b in zip(*p)]
    pre = [F(1)]
    q = lambda f: M(f.numerator) / M(f.denominator)
    for a in pm:
        pre.append(pre[-1] * (1 - a))
    suf = [F(1)]
    for a in reversed(pm):
        suf.append(suf[-1] * (1 - a))
    R.cmp("pool.pc", z.pc.item(), q(1 - pre[-1]), M(1), 1e-13, lambda: "vector")
    (g,) = grads(z.pc, (pt,))
    nz = sum(a == 1 for a in pm)
    R.n["reach pool certain bands %s" % min(nz, 2)] += 1
    for k in range(109):
        R.cmp(
            "pool.dpc",
            g[:, k].sum().item(),
            q(pre[k] * suf[108 - k]),
            M(1e-13),
            1e-13,
            lambda: dict(band=k, p=float(pm[k]), nz=nz),
        )


STAGES = dict(
    detection=detection, modulation=modulation, excite=excite, scoring=scoring, reducers=reducers, pooling=pooling
)


def work(a):
    name, wide, seed, secs = a
    R = Rec()
    rng = random.Random(f"{name}{wide}{seed}")
    t = time.time()
    n = 0
    errs = []
    while time.time() - t < secs:
        try:
            STAGES[name](rng, R, wide)
        except ValueError as e:
            R.n["rejected: " + str(e)[:60]] += 1
            if not wide:  # A stage must accept every physical input, or we compare nothing.
                errs.append(traceback.format_exc()[-900:])
        except Exception:
            errs.append(traceback.format_exc()[-900:])
        n += 1
        if len(errs) > 2:
            break
    return (
        name,
        wide,
        n,
        R.n,
        R.worst,
        {k: (len(v), sorted(v, key=lambda r: -r[0] if r[0] == r[0] else 0)[:4]) for k, v in R.flags.items()},
        errs,
    )


if __name__ == "__main__":
    import multiprocessing as mp

    secs, seed = float(sys.argv[1]), int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    jobs = [
        (k, w, seed + r, secs)
        for r in range(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
        for k in STAGES
        for w in (False, True)
    ]
    agg = {}
    with mp.Pool(n) as pool:
        for name, wide, c, cnt, worst, flags, errs in pool.imap_unordered(work, jobs):
            a = agg.setdefault((name, wide), [0, collections.Counter(), {}, {}, []])
            a[0] += c
            a[1].update(cnt)
            a[4] += errs
            for k, v in worst.items():
                a[2][k] = max(v, a[2].get(k, 0))
            for k, (m, ex) in flags.items():
                o = a[3].get(k, (0, []))
                a[3][k] = (o[0] + m, (o[1] + ex)[:4])
    for (name, wide), (c, cnt, worst, flags, errs) in sorted(agg.items()):
        print(f"\n=== {name} {'wide' if wide else 'physical'} cases={c}")
        print("counts", dict(cnt))
        print("worst", {k: f"{v:.2g}" for k, v in worst.items()})
        for k, (m, ex) in flags.items():
            print("FLAG", k, m)
            for e in ex[:3]:
                print("    ", str(e)[:700])
        for e in errs[:2]:
            print("ERR", e)
    bad = [name for (name, wide), a in agg.items() if a[4] or (a[3] and not wide)]
    print("RESULT physical-range flags or errors in", bad)
    sys.exit(bool(bad))
