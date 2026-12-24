"""Random saves, loads, merges, casts and rejected calls against an exact rational accumulator."""

import collections, copy, io, itertools, math, multiprocessing as mp, os, pickle, random, sys, time, traceback, warnings
from fractions import Fraction as F
from unittest.mock import patch
import torch, torchmetrics
from torch2fmodel import TwoFModel, metric as mm

warnings.simplefilter("ignore")
torch.set_num_threads(1)
fake = lambda p, t, fs, *, channel_dim=None, chunk_frames=16: ((p - t).double().sum(-1) + 50).clamp(0, 100)


def r64(q):
    return float(q)  # Fraction to float is correctly rounded.


class W:
    def __init__(s, seed):
        s.g = random.Random(seed)
        s.m = TwoFModel()
        s.sum, s.n = 0.0, 0
        s.log = []
        s.c = collections.Counter()
        s.saved = []
        s.pers = False

    def check(s):
        m = s.m
        assert (m.sum_score.item(), m.total.item()) == (s.sum, s.n), (
            (m.sum_score.item(), m.total.item()),
            (s.sum, s.n),
        )
        assert m.sum_score.dtype == torch.float64 and m.total.dtype == torch.int64 and not m.sum_score.requires_grad
        v = m.compute().item()
        if s.n:
            w = r64(F(s.sum) / s.n)
            assert abs(v - w) <= 2 * math.ulp(w), (v, w)
        else:
            assert math.isnan(v)
        assert m._defaults["sum_score"].item() == 0 and m._defaults["total"].item() == 0

    def step(s):
        g = s.g
        op = g.choice(
            "update forward merge_dict merge_metric save load load_narrow bad_load bad_merge bad_update reset clone cast parent persist collection swap overflow big compute_modes".split()
        )
        s.log.append(op)
        s.c[op] += 1
        m = s.m

        def expect(f, *a, **k):
            b = (m.sum_score.item(), m.total.item(), m._update_count, m._computed, torch.is_grad_enabled())
            try:
                f(*a, **k)
            except Exception as e:
                s.c["rejects " + type(e).__name__] += 1
            else:
                raise AssertionError("accepted")
            z = (m.sum_score.item(), m.total.item(), m._update_count, m._computed, torch.is_grad_enabled())
            assert z[:3] == b[:3] and z[4] == b[4], (b, z)

        if op in ("update", "forward"):
            k = g.randint(1, 3)
            p = torch.tensor(
                [[g.uniform(-60, 60)] for _ in range(k)], dtype=torch.float64, requires_grad=g.random() < 0.4
            )
            t = torch.zeros_like(p)
            sc = fake(p, t, 48000).tolist()
            q = 0.0
            for a in sc:
                q = r64(F(q) + F(a))
            ctx = g.choice((torch.enable_grad, torch.no_grad, torch.inference_mode))
            with ctx():
                if op == "update":
                    m.update(p, t)
                else:
                    v = m(p, t)
                    assert v.item() == r64(F(q) / k), (v.item(), q / k)
                    if v.requires_grad:
                        (gr,) = torch.autograd.grad(v, p)
                        live = [0 <= 50 + a[0] <= 100 for a in p.tolist()]
                        assert gr.reshape(-1).tolist() == [1 / k if l else 0.0 for l in live]
            s.sum, s.n = r64(F(s.sum) + F(q)), s.n + k
        elif op in ("merge_dict", "merge_metric"):
            o = TwoFModel()
            a = g.uniform(0, 1e3)
            k = g.randint(1, 50)
            d = dict(sum_score=torch.tensor(a, dtype=torch.float64), total=torch.tensor(k))
            if op == "merge_metric":
                o.load_state_dict(d)
                m.merge_state(o)
                assert o.sum_score.item() == a
            else:
                m.merge_state(d)
                assert d["sum_score"].item() == a
            s.sum, s.n = r64(F(s.sum) + F(a)), s.n + k
        elif op == "persist":
            s.pers = g.random() < 0.7
            m.persistent(s.pers)
        elif op == "save":
            if s.pers:
                b = io.BytesIO()
                torch.save(m.state_dict(), b)
                s.saved.append((b.getvalue(), s.sum, s.n))
            else:
                assert not m.state_dict()
        elif op == "load" and s.saved:
            b, a, k = g.choice(s.saved)
            sd = torch.load(io.BytesIO(b), weights_only=True)
            if g.random() < 0.3:
                s.m = m = TwoFModel()
                m.persistent(s.pers)
            with g.choice((torch.enable_grad, torch.inference_mode))():
                m.load_state_dict(sd, strict=g.random() < 0.5, assign=g.random() < 0.5)
            s.sum, s.n = a, k
            for q in sd.values():
                q.zero_()  # The metric owns its totals.
        elif op == "load_narrow":
            dt, it = (
                g.choice((torch.float16, torch.bfloat16, torch.float32)),
                g.choice((torch.uint8, torch.int8, torch.int16, torch.int32)),
            )
            a = torch.tensor(g.uniform(0, 99), dtype=dt)
            k = g.randint(1, 99)
            m.load_state_dict(dict(sum_score=a, total=torch.tensor(k, dtype=it)), assign=g.random() < 0.5)
            s.sum, s.n = a.double().item(), k
        elif op in ("bad_load", "bad_merge"):
            T = lambda a, d=torch.float64: torch.tensor(a, dtype=d)
            d = g.choice(
                (
                    dict(sum_score=T(float("nan")), total=T(1, torch.int64)),
                    dict(sum_score=T(-1.0), total=T(1, torch.int64)),
                    dict(sum_score=T(1.0), total=T(-1, torch.int64)),
                    dict(sum_score=T(1.0), total=T(0, torch.int64)),
                    dict(sum_score=T(1.0)),
                    dict(total=T(3, torch.int64)),
                    dict(sum_score=T([1.0]), total=T(1, torch.int64)),
                    dict(sum_score=T(1.0), total=T(1.0)),
                    dict(sum_score=T(1, torch.int64), total=T(1, torch.int64)),
                    dict(sum_score=T(float("inf")), total=T(1, torch.int64)),
                    dict(sum_score=1.0, total=1),
                    dict(sum_score=torch.empty((), device="meta"), total=T(1, torch.int64)),
                )
            )
            expect(m.load_state_dict if op == "bad_load" else m.merge_state, d)
            expect(m.load_state_dict, dict(sum_score=T(5.0), total=T(2, torch.int64), extra=T(1.0)))
        elif op == "bad_update":
            f = g.choice(
                (
                    lambda *a, **k: 1 / 0,
                    lambda *a, **k: torch.tensor([float("nan")], dtype=torch.float64),
                    lambda *a, **k: torch.tensor([-1.0], dtype=torch.float64),
                )
            )
            with patch.object(mm, "two_f_model", f):
                expect(g.choice((m.update, m)), torch.zeros(1, 1), torch.zeros(1, 1))
        elif op == "reset":
            m.reset()
            s.sum, s.n = 0.0, 0
        elif op == "clone":
            new = g.choice((copy.deepcopy, lambda q: pickle.loads(pickle.dumps(q)), lambda q: q.clone()))(m)
            m.reset()
            s.m = new
            assert new._persistent == m._persistent
        elif op == "cast":
            g.choice(
                (
                    lambda: m.half(),
                    lambda: torch.nn.Sequential(m).to(torch.bfloat16),
                    lambda: m.set_dtype(torch.float32),
                    lambda: m.double(),
                    lambda: m.to("cpu"),
                    lambda: m.type(torch.float32),
                )
            )()
        elif op == "parent" and s.pers:
            q = torch.nn.ModuleDict(dict(a=m, b=torch.nn.Linear(1, 1)))
            n = TwoFModel()
            n.persistent(True)
            z = torch.nn.ModuleDict(dict(a=n, b=torch.nn.Linear(1, 1)))
            z.load_state_dict(q.state_dict(), assign=g.random() < 0.5)
            m.reset()
            s.m = n
        elif op == "collection":
            c = torchmetrics.MetricCollection(dict(x=m, y=TwoFModel()), compute_groups=g.random() < 0.5)
            p = torch.tensor([[g.uniform(-40, 40)]], dtype=torch.float64)
            q = fake(p, p * 0, 48000).item()
            c.update(p, p * 0)
            s.sum, s.n = r64(F(s.sum) + F(q)), s.n + 1
            s.m = c["x"]
            assert c["y"].total.item() == 1
        elif op == "swap":
            m.sync(distributed_available=lambda: False)
        elif op == "overflow":
            a = TwoFModel()
            lim = (1 << 63) - 1
            a.load_state_dict(dict(sum_score=torch.tensor(1.0, dtype=torch.float64), total=torch.tensor(lim)))
            if s.n:
                expect(m.merge_state, a)
            a.load_state_dict(dict(sum_score=torch.tensor(1.79e308, dtype=torch.float64), total=torch.tensor(1)))
            if s.sum > 1e306:
                expect(m.merge_state, a)
        elif op == "big" and g.random() < 0.2:
            a = g.choice((1e308, 2.0**60, 5e-324, 1e-300))
            k = g.choice((2**53 + 1, 2**62 + 1, 1))
            m.load_state_dict(dict(sum_score=torch.tensor(a, dtype=torch.float64), total=torch.tensor(k)))
            s.sum, s.n = a, k
        elif op == "compute_modes":
            with g.choice((torch.no_grad, torch.inference_mode))():
                m.compute()
        s.check()


def job(a):
    seed, secs = a
    t = time.time()
    C = collections.Counter()
    fails = []
    n = 0
    with patch.object(mm, "two_f_model", fake):
        while time.time() - t < secs:
            w = W(seed * 10**6 + n)
            n += 1
            try:
                for _ in range(80):
                    w.step()
            except Exception:
                fails.append((w.log[-6:], traceback.format_exc()[-1100:]))
            C += w.c
            if len(fails) > 3:
                break
    return n, C, fails


if __name__ == "__main__":
    with mp.Pool() as p:
        rs = p.map(job, [(i + int(sys.argv[2]), float(sys.argv[1])) for i in range(os.cpu_count())])
    print("STATE walks", sum(r[0] for r in rs), "x 80 steps")
    C = sum((r[1] for r in rs), collections.Counter())
    print(dict(C))
    print("torchmetrics", torchmetrics.__version__)
    for l, f in list(itertools.chain(*(r[2] for r in rs)))[:6]:
        print("FAIL", l, f)
    sys.exit(any(r[2] for r in rs))
