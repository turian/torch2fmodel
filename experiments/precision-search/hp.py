"""High-precision 2f scorer with no Torch arithmetic.

The formulas, constants and conventions follow the package source, so this
shares its reading of the model. It checks rounding and derivatives.
"""

import os

PREC = int(os.environ.get("PREC", 320))
from torch2fmodel._basic_bands import BANDS_HZ

try:
    import gmpy2

    gmpy2.get_context().precision = PREC
    gmpy2.get_context().emax = gmpy2.get_emax_max()
    gmpy2.get_context().emin = gmpy2.get_emin_min()
    M, C = gmpy2.mpfr, gmpy2.mpc
    log10, exp, expm1, cos, sin, log = gmpy2.log10, gmpy2.exp, gmpy2.expm1, gmpy2.cos, gmpy2.sin, gmpy2.log
    pi = gmpy2.const_pi()
    BACKEND = "gmpy2 " + gmpy2.version()
except ImportError:
    import mpmath

    mpmath.mp.prec = PREC
    M, C = mpmath.mpf, mpmath.mpc
    log10, exp, expm1, cos, sin, log = mpmath.log10, mpmath.exp, mpmath.expm1, mpmath.cos, mpmath.sin, mpmath.log
    pi = +mpmath.pi
    BACKEND = "mpmath " + mpmath.__version__
trunc = gmpy2.trunc if BACKEND[0] == "g" else (lambda q: M(int(q)))


def d(s):
    return M(s) if isinstance(s, str) else M(repr(s))


N, NB = 2048, 109
CENTER = [d(b[1]) for b in BANDS_HZ]
LN2, ONE, ZERO = log(M(2)), M(1), M(0)


def noise(c):
    return M(10) ** (d("0.1456") * (c / 1000) ** d("-0.8"))


NOISE = [noise(c) for c in CENTER]
WNOISE = [100 * n ** d("0.3") for n in NOISE]


def retention(t100):
    out = []
    for c in CENTER:
        tau = d("0.008") + 100 / c * (d(t100) - d("0.008"))
        out.append(exp(-1 / (d("46.875") * tau)))
    return out


RT, RM = retention("0.030"), retention("0.050")


def _window():
    w = N - 1
    tb = d("1019.5") * N / 48000
    off = abs(tb - 43 if abs(tb - 43) < 0.5 else tb - 44) * w / N
    peak = sin(pi * off) / (pi * off * (1 - off * off))
    g = M(10) ** (M(92) / 20) / (peak * 8192 * w)
    return [g * (1 - cos(2 * pi * j / w)) / 2 for j in range(N)]


WINDOW = _window()
TW = [C(cos(-2 * pi * k / N), sin(-2 * pi * k / N)) for k in range(N // 2)]


def fft(x):
    n = len(x)
    if n == 1:
        return x
    e, o = fft(x[0::2]), fft(x[1::2])
    s = N // n
    h = n // 2
    t = [TW[k * s] * o[k] for k in range(h)]
    return [e[k] + t[k] for k in range(h)] + [e[k] - t[k] for k in range(h)]


def power(frame):
    if not any(frame):
        return [ZERO] * 1025
    z = fft([C(f * w) for f, w in zip(frame, WINDOW)])
    return [q.real * q.real + q.imag * q.imag for q in z[:1025]]


def _gain():
    out = [ZERO]
    for k in range(1, 1025):
        f = M(k) * 48000 / 2048 / 1000
        db = d("-2.184") * f ** d("-0.8") + d("6.5") * exp(d("-0.6") * (f - d("3.3")) ** 2) - d("0.001") * f ** d("3.6")
        out.append(M(10) ** (db / 10))
    return out


GAIN = _gain()


def _groups():
    bw = M(48000) / 2048
    g = []
    for lo, _, hi in BANDS_HZ:
        lo, hi = d(lo), d(hi)
        row = []
        for k in range(1025):
            a = min(hi, k * bw + bw / 2) - max(lo, k * bw - bw / 2)
            if a > 0:
                row.append((k, a / bw))
        g.append(row)
    return g


GROUPS = _groups()
FLOOR = d("1e-12")
LOW = M(10) ** d("-0.675")
LOWS = [(1 - LOW ** (k + 1)) / (1 - LOW) for k in range(NB)]
UB = [M(10) ** ((d("-2.4") - 23 / c) / 4) for c in CENTER]
P04, P25, P005, P03 = d("0.4"), d("2.5"), d("0.05"), d("0.3")
LOWA = LOW**P04


def spread(pitch):
    acc = [ZERO] * NB
    for k, c in enumerate(pitch):
        u = UB[k] * c**P005
        s = LOWS[k] + (1 - u ** (NB - k)) / (1 - u) - 1
        a = (c / s) ** P04
        acc[k] += a
        ua = u**P04
        v = a
        for j in range(k + 1, NB):
            v = v * ua
            acc[j] += v
        v = a
        for j in range(k - 1, -1, -1):
            v = v * LOWA
            acc[j] += v
    return [a**P25 for a in acc]


NORM = spread([ONE] * NB)


def excitation(p, stats=None):
    grouped = []
    for row in GROUPS:
        t = sum((p[k] * GAIN[k] * w for k, w in row), ZERO)
        if stats is not None:
            stats["floor" if t < FLOOR else "floor_tie" if t == FLOOR else "above_floor"] += 1
        grouped.append(t if t > FLOOR else FLOOR)
    return [e / n for e, n in zip(spread([g + n for g, n in zip(grouped, NOISE)]), NORM)]


def temporal(es, prev, stats=None):
    f = [r * p + (1 - r) * e for r, p, e in zip(RT, prev, es)]
    if stats is not None:
        for a, e in zip(f, es):
            stats["carry" if a > e else "instant" if a < e else "carry_tie"] += 1
    return [max(a, e) for a, e in zip(f, es)], f


def detect1(r, t, stats=None):
    rd, td = 10 * log10(r), 10 * log10(t)
    s = rd - td
    lv = d("0.3") * rd + d("0.7") * td if s > 0 else td
    if lv > 0:
        S = (
            d("5.95072") * (d("6.39468") / lv) ** d("1.71332")
            + d("-0.198719")
            + lv * (d("0.0550197") + lv * (d("-0.00102438") + lv * (d("5.05622e-6") + lv * d("9.01033e-11"))))
        )
    else:
        S = M("1e30")
    x = (s / S) ** (4 if s > 0 else 6)
    tr = trunc(s)
    if stats is not None:
        stats["ref_louder" if s > 0 else "equal" if s == 0 else "test_louder"] += 1
        stats["level_pos" if lv > 0 else "level_nonpos"] += 1
        stats["step0" if tr == 0 else "step+"] += 1
    return -expm1(-x * LN2), abs(tr) / S, s, lv, -exp(-x * LN2)


FPS = d("46.875")


def modstep(es, st):
    pat, out = [], []
    for e, (c0, d0, a0), r in zip(es, st, RM):
        c = e**P03 if e > 0 else ZERO
        dd = r * d0 + (1 - r) * FPS * abs(c - c0)
        a = r * a0 + (1 - r) * c
        pat.append(dd / (1 + a / P03))
        out.append((c, dd, a))
    return pat, out


def final(m, b):
    q = d("-0.0282") * m - d("0.8628")
    return d("56.1345") / (1 + q * q) - d("27.1451") * b + d("86.3515")


class Ref:
    """Reference stream state, computed once."""

    def __init__(self, ref, start, stop):
        self.start, self.stop, self.ch = start, stop, []
        for x in ref:
            x = [M(int(v)) for v in x] + [ZERO] * 4096
            f = [ZERO] * NB
            st = [(ZERO,) * 3] * NB
            rows = []
            for i in range(stop):
                es = excitation(power(x[i * 1024 : i * 1024 + N]))
                pt, f = temporal(es, f)
                pat, st = modstep(es, st)
                rows.append((pt, pat, sum((a / (a + w) for (_, _, a), w in zip(st, WNOISE)), ZERO)))
            self.ch.append(rows)


def score(refs, test, stats=None, trace=None):
    """Score per-channel lists of samples. Append each signed gap behind |.| and max to trace."""
    mods, pats = [], []
    for c, x in enumerate(test):
        x = x + [ZERO] * 4096
        f = [ZERO] * NB
        st = [(ZERO,) * 3] * NB
        mm, pp = [], []
        if trace is not None:
            trace.append(dict(change=[], pattern=[], carry=[]))
        for i in range(refs.stop):
            es = excitation(power(x[i * 1024 : i * 1024 + N]), stats)
            pt, f = temporal(es, f, stats)
            old = st
            pat, st = modstep(es, st)
            rp = refs.ch[c][i][1]
            if trace is not None:
                trace[-1]["change"].append([float(b[0] - a[0]) for a, b in zip(old, st)])
                trace[-1]["pattern"].append([float(a - b) for a, b in zip(pat, rp)])
                trace[-1]["carry"].append([float(a - b) for a, b in zip(f, es)])
            if stats is not None:
                for a, b in zip(pat, rp):
                    stats["mod_tie" if a == b else "mod_test>" if a > b else "mod_ref>"] += 1
                for a, b in zip(old, st):
                    stats["change_tie" if a[0] == b[0] else "change_up" if b[0] > a[0] else "change_down"] += 1
            mm.append(M(100) / 109 * sum((abs(a - b) / (1 + b) for a, b in zip(pat, rp)), ZERO))
            pp.append(pt)
        mods.append(mm)
        pats.append(pp)
    means = []
    for c, mm in enumerate(mods):
        idx = range(max(24, refs.start), refs.stop)
        w = [refs.ch[c][i][2] for i in idx]
        means.append(sum((mm[i] * q for i, q in zip(idx, w)), ZERO) / sum(w, ZERO) if w else ZERO)
    m = sum(means, ZERO) / len(means)
    tot, cnt = ZERO, 0
    for i in range(refs.start, refs.stop):
        rem, q = ONE, ZERO
        for k in range(NB):
            pq = [detect1(refs.ch[c][i][0][k], pats[c][i][k], stats) for c in range(len(test))]
            rem *= 1 - max(z[0] for z in pq)
            q += max(z[1] for z in pq)
            if stats is not None and len(pq) == 2 and pq[0][0] == pq[1][0]:
                stats["channel_tie"] += 1
        if stats is not None:
            stats["detected" if 1 - rem > 0.5 else "undetected"] += 1
        if 1 - rem > 0.5:
            tot += q
            cnt += 1
    b = ZERO if not cnt else -ONE / 2 if tot == 0 else log10(tot / cnt)
    if stats is not None:
        stats["adb_none" if not cnt else "adb_zero" if tot == 0 else "adb_log"] += 1
    return final(m, b), m, b
