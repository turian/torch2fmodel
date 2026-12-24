"""Throwaway probe: third derivatives against differences, and two zero gradients without our code."""
import sys
import unittest

import torch
from torch.func import grad, jacrev, jvp, vjp
from torch.utils._python_dispatch import TorchDispatchMode

from torch2fmodel import two_f_model_details

DT, N = torch.float64, 27 * 1024


def noise(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=DT)


REF = (0.1 * noise((2, N), 4)).clamp(-1, 1)
DEG = (0.6 * REF + 0.01 * noise((2, N), 5)).clamp(-1, 1)
DIR = 0.01 * noise((3, 2, N), 7)
P = torch.tensor([0.1, -0.2, 0.05], dtype=DT)
V = torch.tensor([1.0, -0.5, 0.7], dtype=DT)
E = torch.eye(3, dtype=DT)


def score(channels):
    def f(p):
        x = DEG + torch.einsum("i,ict->ct", p, DIR)
        return two_f_model_details(reference=REF[channels], degraded=x[channels], channel_dim=-2).raw
    return f


def hess(f, at):
    p = at.clone().requires_grad_()
    g, = torch.autograd.grad(f(p), p, create_graph=True)
    return torch.stack([torch.autograd.grad(g[i], p, retain_graph=True)[0] for i in range(3)])


class Decisions(TorchDispatchMode):
    """Every discrete choice of a forward pass: signs, winners, comparisons, roundings, exponents."""
    def __init__(self):
        super().__init__()
        self.rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        value = None
        if name == "abs":
            value = args[0].sign()
        elif name == "amax":
            value = args[0] == out if args[0].ndim == out.ndim else args[0].argmax(args[1][0] if len(args) > 1 and args[1] else None)
        elif name in ("trunc", "round", "floor", "ceil"):
            value = out
        elif name == "clamp_max":
            value = args[0] > args[1]
        elif name == "frexp":
            value = out[1]
        elif isinstance(out, torch.Tensor) and out.dtype == torch.bool and name in ("gt", "lt", "ge", "le", "eq", "ne"):
            value = out
        if value is not None:
            frame = sys._getframe()
            while frame and "/torch2fmodel/" not in frame.f_code.co_filename.replace("/site-packages", "") or \
                    (frame and "test_third_probe" in frame.f_code.co_filename):
                frame = frame.f_back
            where = f"{frame.f_code.co_filename.rsplit('/', 1)[1]}:{frame.f_lineno}" if frame else "?"
            self.rows.append((name, where, value.clone()))
        return out


def decisions(f, p):
    with torch.no_grad(), Decisions() as mode:
        f(p)
    return mode.rows


def differ(a, b):
    if [r[:2] for r in a] != [r[:2] for r in b]:
        return ["different operations"]
    out = []
    for (name, where, x), (_, _, y) in zip(a, b):
        n = (x != y).sum().item() if x.shape == y.shape else -1
        if n:
            out.append(f"{name}@{where} x{n}")
    return out


def kinks(f, p, e, lo, hi, dlo, dhi, width=1e-11):
    if not differ(dlo, dhi):
        return []
    if hi - lo < width:
        return [(lo, hi, differ(dlo, dhi))]
    mid = (lo + hi) / 2
    dmid = decisions(f, p + mid * e)
    return kinks(f, p, e, lo, mid, dlo, dmid) + kinks(f, p, e, mid, hi, dmid, dhi)


class Probe(unittest.TestCase):
    def test_third(self):
        print("PROBE", torch.__version__, flush=True)
        points = [P] + [P + 0.05 * noise(3, 100 + s) for s in range(3)]
        for label, channels in (("stereo", slice(0, 2)), ("left", slice(0, 1)), ("right", slice(1, 2))):
            f = score(channels)
            for k, p in enumerate(points if label == "stereo" else points[:2]):
                third = jacrev(jacrev(jacrev(f)))(p)
                for h in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7):
                    cells = []
                    for i, e in enumerate(E):
                        fd = (hess(f, p + h * e) - hess(f, p - h * e)) / (2 * h)
                        err = ((third[..., i] - fd).norm() / third[..., i].norm()).item()
                        same = not differ(decisions(f, p - h * e), decisions(f, p + h * e))
                        cells.append(f"{err:.1e}/{'same' if same else 'FLIP'}")
                    print(f"SWEEP | {label} point {k} | h={h:.0e} | " + " ".join(cells), flush=True)

    def test_jumps(self):
        # Do the jumps of the Hessian at the kinks explain the whole difference at h=1e-4?
        f, h = score(slice(0, 2)), 1e-4
        third = jacrev(jacrev(jacrev(f)))(P)
        for i, e in enumerate(E):
            gap = (hess(f, P + h * e) - hess(f, P - h * e)) / (2 * h) - third[..., i]
            total = torch.zeros(3, 3, dtype=DT)
            for lo, hi, what in kinks(f, P, e, -h, h, decisions(f, P - h * e), decisions(f, P + h * e)):
                jump = hess(f, P + hi * e) - hess(f, P + lo * e)
                step = f(P + hi * e) - f(P + lo * e)
                total += jump / (2 * h)
                print(f"KINK | axis {i} at {lo:+.4e} | Hessian jump {jump.norm():.2e} score step {step:.1e} | {what}", flush=True)
            print(f"GAP | axis {i} | {gap.norm():.3e} of {third[..., i].norm():.3e}, left after the jumps {(gap - total).norm():.3e}", flush=True)

    def test_plain_pytorch(self):
        def cube(p):
            return (p**3).sum()

        for name, f in (("built-in cube", cube), ("score", score(slice(0, 2)))):
            class NewFn(torch.autograd.Function):
                @staticmethod
                def forward(p):
                    return f(p)

                @staticmethod
                def setup_context(ctx, inputs, output):
                    ctx.save_for_backward(inputs[0])
                    ctx.save_for_forward(inputs[0])

                @staticmethod
                def backward(ctx, v):
                    return vjp(f, ctx.saved_tensors[0])[1](v)[0]

                @staticmethod
                def jvp(ctx, t):
                    return jvp(f, (ctx.saved_for_forward[0],), (t,))[1]

            def twice(g):
                return jvp(lambda p: jvp(g, (p,), (V,))[1], (P,), (V,))[1].item()

            print(f"PLAIN | {name} | jvp(jvp) direct {twice(f):.6g} in a user Function {twice(NewFn.apply):.6g} want {(V @ hess(f, P) @ V).item():.6g}", flush=True)
            for graph in (False, True):
                p = P.clone().requires_grad_()
                out = f(p)
                inner = []

                def pull(v):
                    g, = torch.autograd.grad(out, p, v, retain_graph=True, create_graph=graph)
                    inner.append(g.requires_grad)
                    return g @ V
                got = grad(pull)(torch.ones((), dtype=DT)).item()
                q = P.clone().requires_grad_()
                want = (torch.autograd.grad(f(q), q)[0] @ V).item()
                print(f"PLAIN | {name} | func.grad by cotangent create_graph={graph} {got:.6g} want {want:.6g}, inner result requires grad {inner}", flush=True)


if __name__ == "__main__":
    unittest.main()
