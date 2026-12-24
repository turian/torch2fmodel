"""Observe later derivatives of the score and its parts, and its gradient at full scale, without verdicts.

Floats leave as the 16 hex digits of their binary64 encoding, because a wrong result can be NaN.
"""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys

import torch
from torch.func import grad, hessian, jacfwd, jacrev, jvp
from torch2fmodel import two_f_model_details
from torch2fmodel.detection import mcgill_detection
from torch2fmodel.modulation import _SafePow03
from torch2fmodel.reducers import avg_mod_diff_1b


def _vector(values):
    return torch.tensor(values, dtype=torch.float64)


def _noise(samples, seed):
    return torch.randn(samples, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _pair(spec):
    reference = (0.1 * _noise(spec["samples"], spec["reference_seed"])).clamp(-1, 1)
    return reference, (0.6 * reference + 0.01 * _noise(spec["samples"], spec["noise_seed"])).clamp(-1, 1)


def _raw_score(spec):
    """Return the raw score as a function of how far we move along three waveform directions."""
    reference, degraded = _pair(spec)
    directions = 0.01 * torch.stack([_noise(spec["samples"], seed) for seed in spec["direction_seeds"]])
    return lambda p: two_f_model_details(
        reference=reference, degraded=degraded + torch.einsum("i,it->t", p, directions)).raw


def _gradient(function, p):
    p = p.detach().requires_grad_()
    return torch.autograd.grad(function(p), p)[0]


def _product(function, p, v, graph=False):
    """The Hessian times v, by an ordinary double backward."""
    p = p if graph else p.detach().requires_grad_()
    first, = torch.autograd.grad(function(p), p, create_graph=True)
    return torch.autograd.grad(first @ v, p, create_graph=graph)[0]


def _around(p, step):
    for row in step * torch.eye(len(p), dtype=torch.float64):
        yield p + row
        yield p - row


def _score(spec):
    function = _raw_score(spec)
    p, v, u, step = (_vector(spec[key]) for key in ("point", "v", "u", "step"))
    function(p)  # Build the constant tables outside every transform.

    def functional():
        leaf = p.clone().requires_grad_()
        slope = torch.autograd.functional.jvp(function, leaf, v, create_graph=True)[1]
        return torch.autograd.grad(slope, leaf)

    def third_reverse():
        leaf = p.clone().requires_grad_()
        return torch.autograd.grad(_product(function, leaf, v, graph=True) @ u, leaf)

    def third_forward():
        def along_v(p):
            return jvp(grad(function), (p,), (v,))[1]

        return [jvp(along_v, (p,), (u,))[1]]

    return {
        "score gradients": lambda: [_gradient(function, q) for q in (p + step * v, p - step * v)],
        "score products": lambda: [_product(function, q, v) for q in _around(p, step)],
        "score gradient of functional.jvp": functional,
        "score third derivative, reverse": third_reverse,
        "score third derivative, nested forward": third_forward,
    }


def _full_scale(spec):
    """Set chosen samples near full scale, then move one at a time down by whole steps."""
    reference, degraded = _pair(spec)
    degraded[spec["indices"]] = _vector(spec["levels"])

    def raw(degraded):
        return two_f_model_details(reference=reference, degraded=degraded).raw

    def score(index, steps):
        moved = degraded.clone()
        moved[index] -= steps * spec["step"]
        return raw(moved)

    return {
        "full-scale gradients": lambda: [_gradient(raw, degraded)[spec["indices"]]],
        "full-scale scores": lambda: [torch.stack([score(i, k) for k in range(3)]) for i in spec["indices"]],
    }


def _weighted_mean(spec):
    point = _vector(spec["values"] + spec["weights"])
    n = len(spec["values"])

    def mean(z):
        return avg_mod_diff_1b(z[None, :n], z[None, n:], warmup_frames=24)

    def thirds(outer, middle, inner):
        return lambda: outer(middle(inner(mean)))(point).reshape(-1, len(point))

    def at_minimum():
        leaf = point.clone().requires_grad_()
        product = torch.autograd.functional.hvp(
            lambda z: (mean(z) - spec["target"]).square(), leaf, _vector(spec["v"]), create_graph=True)[1]
        return torch.autograd.grad(product @ _vector(spec["u"]), leaf)

    return {
        "weighted mean thirds, reverse": thirds(jacrev, jacrev, jacrev),
        "weighted mean thirds, forward over reverse": thirds(jacfwd, jacfwd, jacrev),
        "weighted mean thirds, forward": thirds(jacfwd, jacfwd, jacfwd),
        "loss at its minimum": at_minimum,
    }


def _power(spec):
    x = _vector(spec["values"])

    def at_minimum():
        leaf = x.clone().requires_grad_()
        target = _SafePow03.apply(x)  # The same pow, so the residual is exactly zero.
        product = torch.autograd.functional.hvp(
            lambda p: (_SafePow03.apply(p) - target).square().sum(), leaf, torch.ones_like(x), create_graph=True)[1]
        return torch.autograd.grad(product.sum(), leaf)

    return {"power loss at its minimum": at_minimum}


def _detection(spec):
    p = _vector(spec["point"])

    def probability(p):
        """p[0] moves the louder bands, p[1] the quieter ones. The rest stay equal."""
        n = spec["bands_each"]
        decades = torch.cat((p[0].expand(n), -p[1].expand(n), torch.zeros(109 - 2 * n, dtype=torch.float64)))
        reference = torch.full((1, 1, 109), spec["reference"], dtype=torch.float64)
        return mcgill_detection(reference, reference * 10**decades).probability.sum()

    def extreme():
        pair = [torch.full((1, 1, 109), x, dtype=torch.float64, requires_grad=True) for x in spec["extreme"]]
        first = torch.autograd.grad(mcgill_detection(*pair).probability[0, 0, 0], pair, create_graph=True)
        return [torch.stack([g[0, 0, 0] for g in torch.autograd.grad(f[0, 0, 0], pair, retain_graph=True)])
                for f in first]

    return {
        "detection gradients": lambda: [_gradient(probability, q) for q in _around(p, _vector(spec["step"]))],
        "detection, reverse over forward": lambda: jacrev(jacfwd(probability))(p),
        "detection at extreme excitations": extreme,
    }


def _first_call(spec):
    """Start with a transform. This needs a process that has not scored anything yet."""
    function, p = _raw_score(spec), _vector(spec["point"])

    def twice():
        return torch.cat((hessian(function)(p), hessian(function)(p)))

    return {"first call inside a transform": twice}


def _observe(calls):
    results = {}
    for name, call in calls.items():
        try:
            rows = [[struct.pack(">d", x).hex() for x in row.tolist()] for row in call()]
            results[name] = {"rows": rows}
        except RuntimeError as exc:
            results[name] = {"error": str(exc)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, default=None)
    parser.add_argument("--first-call", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    check_installation(args.wheel)
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    recipe = json.loads(raw)
    if recipe["schema"] != "later-derivatives-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    if args.first_call:
        print(json.dumps(_observe(_first_call(recipe["score"]))))
        return
    fresh = subprocess.run([sys.executable, "-IB", __file__, "--first-call"],
                           input=raw, stdout=subprocess.PIPE, check=True)
    print(json.dumps({
        "schema": "later-derivatives-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "results": {**json.loads(fresh.stdout),
                    **_observe(_score(recipe["score"])),
                    **_observe(_full_scale(recipe["full_scale"])),
                    **_observe(_weighted_mean(recipe["weighted_mean"])),
                    **_observe(_power(recipe["power"])),
                    **_observe(_detection(recipe["detection"]))},
    }, allow_nan=False))


if __name__ == "__main__":
    main()
