"""Compare a fixed corpus and a fresh reproducible sample on the installed wheel."""
from collections import Counter
from fractions import Fraction
import os
from importlib.metadata import version

from beartype import beartype
from hypothesis import given, seed, settings, strategies as st
from jaxtyping import Float64, TypeCheckError, jaxtyped
import mpmath as mp
import torch

from torch2fmodel.score import FeatureScore, score_from_features


@jaxtyped(typechecker=beartype)
def same_shape(source: Float64[torch.Tensor, "n"], result: Float64[torch.Tensor, "n"]):
    return result


def controls():
    values = torch.ones(3, dtype=torch.float64)
    same_shape(values, values)
    for incorrect in (values.float(), values[:2]):
        try:
            same_shape(values, incorrect)
        except TypeCheckError:
            continue
        raise AssertionError("Output guard accepted the planted mistake")

    x = torch.tensor([0., 1., 2.], dtype=torch.float64, requires_grad=True)
    output = score_from_features(x, x.detach()).raw
    detached = output.detach().requires_grad_()
    if torch.autograd.grad(detached.sum(), x, allow_unused=True)[0] is not None:
        raise AssertionError("Detached control stayed connected")
    if not torch.autograd.grad(output.sum(), x)[0].abs().any():
        raise AssertionError("Missing modulation derivative")


cases = st.tuples(st.integers(-4096, 32768), st.integers(-4096, 4096), st.integers(0, 24))


def check(case, score=score_from_features):
    """Compare one case with the oracle and name the clipping branch its raw score reached."""
    a, b, power = case
    feature, adb = (Fraction(n, 1 << power) for n in (a, b))
    x = torch.tensor([float(feature), 0.0], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([float(adb), -2.0], dtype=torch.float64, requires_grad=True)
    actual = score(x, y)
    for result in actual:
        same_shape(x, result)
    gx, gy = torch.autograd.grad(actual.raw.sum(), (x, y), create_graph=True)
    curvature = torch.autograd.grad(gx.sum(), x)[0]

    def oracle(t):
        offset = mp.mpf("0.0282") * t + mp.mpf("0.8628")
        return mp.mpf("56.1345") / (1 + offset**2) - mp.mpf("27.1451") * float(adb) + mp.mpf("86.3515")

    t = mp.mpf(float(feature))
    raw = float(oracle(t))
    expected = [raw, min(100., max(0., raw)), float(mp.diff(oracle, t)), -27.1451,
                float(mp.diff(oracle, t, 2))]
    observed = [float(item[0].detach()) for item in (*actual, gx, gy, curvature)]
    torch.testing.assert_close(torch.tensor(observed, dtype=torch.float64),
                               torch.tensor(expected, dtype=torch.float64), rtol=2e-13, atol=1e-13)
    isolated = score(x[:1], y[:1])
    for batch, single in zip(actual, isolated, strict=True):
        torch.testing.assert_close(batch[:1], single, atol=0, rtol=0)
    value = actual.raw[0].item()
    return "below 0" if value < 0 else "above 100" if value > 100 else "unclipped"


def planted_mistakes():
    """Require the oracle to reject each mistake on a case the real scorer passes."""
    def derivative(x, y):
        raw = score_from_features(x, y).raw
        raw = raw.detach() + 1.001 * (raw - raw.detach())
        return FeatureScore(raw, raw.clamp(0, 100))

    def no_floor(x, y):
        raw = score_from_features(x, y).raw
        return FeatureScore(raw, raw.clamp(max=100))

    def no_ceiling(x, y):
        raw = score_from_features(x, y).raw
        return FeatureScore(raw, raw.clamp(min=0))

    for mistake, case, branch in ((derivative, (1, 1, 0), "unclipped"), (no_floor, (1, 8, 0), "below 0"),
                                  (no_ceiling, (1, -1, 0), "above 100")):
        if check(case) != branch:
            raise AssertionError(f"Expected {branch} for the {mistake.__name__} control")
        try:
            check(case, mistake)
        except AssertionError:
            continue
        raise RuntimeError(f"The oracle accepted the planted {mistake.__name__} mistake")


def run(number):
    seen = {}

    @seed(number)
    @settings(max_examples=256, database=None, deadline=None)
    @given(cases)
    def exercise(case):
        seen[case] = check(case)

    exercise()
    if len(seen) < 240:
        raise AssertionError("Too few different examples")
    reached = Counter(seen.values())
    print("Seed", number, "distinct inputs", len(seen), "raw scores", dict(reached))
    if len(reached) != 3:
        raise AssertionError("Missed a clipping branch")
    return set(seen)


if __name__ == "__main__":
    torch.set_num_threads(1)
    mp.mp.dps = 80
    print({name: version(name) for name in ("torch", "hypothesis", "mpmath", "jaxtyping", "beartype")})
    controls()
    planted_mistakes()
    baseline = run(20261220)
    fresh = run(int(os.environ["GITHUB_RUN_ID"]))
    print("Additional inputs", len(fresh - baseline))
    if not fresh - baseline:
        raise AssertionError("Rotating seed added no cases")
