"""Plant mistakes in the scorer and require the clip comparison to catch them."""

import sys

import clips
from torch2fmodel import batch, excitation, reducers

SEEDS = (1007, 1000)  # The first has no detected frames. The second has some.
power, spread, second = excitation._cpu_pow, batch._temporal_spread, reducers._scaled_log10_d2
PLANTS = {
    "level-dependent slope detached": (
        excitation,
        "_cpu_pow",
        lambda b, e: power(b, e).detach() if e == 0.2 / 4 else power(b, e),
    ),
    "carried temporal state detached": (batch, "_temporal_spread", lambda e, p, r: spread(e, p.detach(), r)),
    "log10 second derivative scaled by 1.001": (reducers, "_scaled_log10_d2", lambda a, b, t: 1.001 * second(a, b, t)),
}


def caught(name, **options):
    found = []
    for seed in SEEDS:
        r = clips.run(seed, **options)
        wrong = r["eval"] > 1e-8 or r["e1"] > 1e-8 or (r["e2"] or 0) > 1e-6
        print(
            f"{name} | clip {seed} | first {r['e1']:.1e} second {r['e2'] or 0:.1e} | {'CAUGHT' if wrong else 'passes'}",
            flush=True,
        )
        found.append(wrong)
    return found


ok = not any(caught("clean"))
for name, (module, attribute, wrong) in PLANTS.items():
    original = getattr(module, attribute)
    setattr(module, attribute, wrong)
    try:
        ok &= any(caught(name))
    finally:
        setattr(module, attribute, original)
ok &= not any(caught("restored"))

# With identical channels, a rounding-sized gap between their directions breaks the differenced second derivative.
for bump in (0.0, 2**-52):
    r = clips.run(200131, symmetric=True, bump=bump)
    print(f"identical channels, directions {bump:.1e} apart | second {r['e2']:.1e}")
    ok &= r["same_channels"] and (r["e2"] > 1e-6) == bool(bump)
print("CONTROLS", "PASS" if ok else "FAIL")
sys.exit(not ok)
