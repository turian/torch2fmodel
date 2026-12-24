"""Plant mistakes in the scorer, and require the search to catch them and to leave them unexplained."""

import sys

import torch

import clips
import explain
import stages
from torch2fmodel import batch, excitation, reducers, waveform

SEEDS = (1007, 1000)  # The first has no detected frames. The second has some.
ROUNDED = 200243  # Its derivatives differ only because rounding flips comparisons.
CHANNELS = 200131  # Its two channels are identical.
SPLIT = 201516  # Rounding flips different comparisons in the batch and scalar scorers.
TIED = 200419  # Its channels are identical too, and the batch and scalar scorers choose differently at the tie.
power, spread, second = excitation._cpu_pow, batch._temporal_spread, reducers._scaled_log10_d2
modulation, scalar = batch._modulation, clips.scalar_score


class Slope(torch.autograd.Function):
    """Return the input, and scale its derivative by 1.001."""

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return 1.001 * g


class Shift(torch.autograd.Function):
    """Return the input, and move a multiple of the mean channel gradient from one channel to the other."""

    @staticmethod
    def forward(ctx, x, amount):
        ctx.amount = amount
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        move = ctx.amount * g.mean(0)
        return torch.stack((g[0] + move, g[1] - move)), None


def shifted(amount):
    return [(clips, "scalar_score", lambda ref, x: scalar(ref, Shift.apply(x, amount)))]


def modulation_wrong(*inputs):
    value, *rest = modulation(*inputs)
    return Slope.apply(value), *rest


def slope_wrong(b, e):
    return power(b, e).detach() if e == 0.2 / 4 else power(b, e)


PLANTS = {
    "level-dependent slope detached": [(excitation, "_cpu_pow", slope_wrong)],
    "carried temporal state detached": [(batch, "_temporal_spread", lambda e, p, r: spread(e, p.detach(), r))],
    "log10 second derivative scaled by 1.001": [
        (reducers, "_scaled_log10_d2", lambda a, b, t: 1.001 * second(a, b, t))
    ],
}
BOTH = [(batch, "_modulation", modulation_wrong), (waveform, "_modulation_detached", modulation_wrong)]
SCALED = [(clips, "scalar_score", lambda ref, x: scalar(ref, Slope.apply(x)))]
BATCH, SCALAR = BOTH[:1], BOTH[1:]


def planted(patches, check, *args):
    originals = [getattr(module, name) for module, name, _ in patches]
    for module, name, wrong in patches:
        setattr(module, name, wrong)
    try:
        return check(*args)
    finally:
        for (module, name, _), original in zip(patches, originals):
            setattr(module, name, original)


def caught(name):
    found = []
    for seed in SEEDS:
        r = clips.run(seed)
        found.append(bool(clips.wrong(r)) or not clips.agrees(r))
        print(
            f"{name} | clip {seed} | first {r['e1']:.1e} second {r['e2'] or 0:.1e}",
            "| CAUGHT" if found[-1] else "| passes",
            flush=True,
        )
    return found


def stage_caught(name, stage):
    """Return whether one second of a stage comparison in the physical range fails."""
    *_, flags, errs = stages.work((stage, False, 0, 1.0))
    print(f"{name} | {stage} stage | {sorted(flags)} {len(errs)} errors", flush=True)
    return bool(flags or errs)


def rejected(*args, **kwargs):
    raise ValueError("planted rejection")


def cause(name, r, expected, reason=""):
    found = explain.verdict(r)
    good = found[0] == expected and reason in found[1]
    print(f"{name} | {found[0]} {found[1]} | {'as required' if good else 'WRONG'}", flush=True)
    return good


ok = not any(caught("clean"))
for name, patches in PLANTS.items():
    ok &= any(planted(patches, caught, name))
ok &= not any(caught("restored"))

# A stage that returns the wrong value, or refuses every input, must not pass for lack of comparisons.
detect = stages.mcgill_detection
for name, stage, patches in (
    ("swapped detector inputs", "detection", [(stages, "mcgill_detection", lambda r, t: detect(t, r))]),
    ("excitation that rejects every input", "excite", [(stages, "mcgill_excitation", rejected)]),
    ("score that rejects every input", "scoring", [(stages, "score_from_features", rejected)]),
):
    ok &= not stage_caught("clean", stage)
    ok &= planted(patches, stage_caught, name, stage)

# The replay may excuse rounding at a kink. It must not excuse a defect, on the same clip.
rounded = explain.explain(ROUNDED)
ok &= cause("rounding", rounded, "rounding at a kink")
unfaithful = "does not return"
for name, patches, reason in (
    ("modulation derivative scaled by 1.001 in both scorers", BOTH, unfaithful),
    ("modulation derivative scaled by 1.001 in the batch scorer", BATCH, unfaithful),
    ("modulation derivative scaled by 1.001 in the scalar scorer", SCALAR, unfaithful),
):
    ok &= cause(name, planted(patches, explain.explain, ROUNDED), "unexplained", reason)
for name, change in (
    ("record without a flip", dict(flips=0)),
    ("record without a scalar flip", dict(scalar_flips=0)),
    ("record with a gap error above its limit", dict(worst=1.01)),
    ("record that still disagrees", dict(after_second=2 * clips.SECOND)),
    ("record with a NaN", dict(after_first=float("nan"))),
):
    ok &= cause(name, rounded | change, "unexplained")

# A scalar-only defect must not hide behind a flipped comparison, even if the replay reproduces the defect.
ok &= cause("rounding, different in each scorer", explain.explain(SPLIT), "rounding at a kink")
for name, patches, reason in (
    ("modulation derivative scaled by 1.001 in the scalar scorer, with flips", SCALAR, unfaithful),
    ("whole scalar gradient scaled by 1.001, with flips", SCALED, "do not restore"),
):
    r = planted(patches, explain.explain, SPLIT)
    ok &= cause(name, r, "unexplained", reason) and r["scalar_flips"] > 0

# At the tie between identical channels, the two scorers may choose differently, but only between the exact slopes.
ok &= cause("channel tie", explain.explain(TIED), explain.TIE)
outside, inside = "outside the exact slopes", "even in a shared direction"
for name, patches, reason in (
    ("scalar gradient moved far between channels", shifted(8.0), outside),
    ("whole scalar gradient scaled by 1.001, inside the slopes", SCALED, inside),
):
    ok &= cause(name, planted(patches, explain.explain, TIED), "unexplained", reason)
# This is the known limit of the rule. A shift that stays inside and cancels in a shared direction is accepted.
small = planted(shifted(1e-3), explain.explain, TIED)
ok &= (
    cause("LIMIT: scalar gradient moved slightly between channels", small, explain.TIE) and small["split"] > clips.FIRST
)

# With identical channels, a rounding-sized gap between their directions breaks the differenced second derivative.
same = None
for bump in (0.0, 2**-52):
    r = clips.run(CHANNELS, symmetric=True, bump=bump)
    print(f"identical channels, directions {bump:.1e} apart | second {r['e2']:.1e}")
    ok &= r["same_channels"] and (r["e2"] > clips.SECOND) == bool(bump)
    if bump:
        tie = r | dict(
            replay_first=0.0,
            replay_second=0.0,
            replay_scalar=0.0,
            flips=0,
            scalar_flips=0,
            worst=0.0,
            apart=bump,
            symmetric=same,
        )
        ok &= cause("identical channels", tie, "identical channels")
        ok &= cause("identical channels, wrong first derivative", tie | dict(e1=1e-3, e1s=1e-3), "unexplained")
        ok &= cause("identical channels, distant directions", tie | dict(apart=1e-9), "unexplained")
    same = r
print("CONTROLS", "PASS" if ok else "FAIL")
sys.exit(not ok)
