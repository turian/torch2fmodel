"""Decide whether rounding at a kink explains a clip whose derivatives differ from the exact ones.

We replay the clip twice. The first replay keeps Torch's own choices in each
|.| and max, and must return the package's derivatives. The second makes the
high-precision choices, and must return the exact derivatives.
"""

import json
import sys

import torch

import clips
import rounding
from clips import FIRST, SECOND, agrees, within, wrong
from torch2fmodel import batch, waveform
from torch2fmodel.modulation import ModulationState, _SafePow03

FAITHFUL = 0.0  # The replay repeats the package's operations, so it must return the same numbers.
APART = 4 * 2.0**-52  # Two directions, each a gradient divided by its maximum, may differ by a few units.
TIE = "batch-scalar channel tie"
BATCH_STAGES = ("_modulation", "_temporal_spread")
SCALAR_STAGES = ("_modulation_detached", "temporal_spread")
KINDS = ("change", "pattern", "carry")


def channel_tie(r):
    """Return why different batch and scalar derivatives are no tie between channels, or an empty string."""
    differ = "batch and scalar derivatives differ, "
    if not r["same_channels"]:
        return differ + "without identical channels"
    if not (r["kink"] and within(r["e1"], r["allowance"]) and within(r["e1s"], r["allowance"])):
        return differ + "and one is outside the exact slopes"
    if not within(r["symmetric"]["split"], FIRST):
        return differ + "even in a shared direction"
    # In the shared direction, rounding may still explain a difference from the exact derivatives.
    if r["shared_cause"] not in ("agrees", "rounding at a kink"):
        return differ + "and the shared direction is unexplained"
    return ""


def rounding_at_kink(r):
    """Return why flipped comparisons do not explain the clip, or an empty string if they do."""
    batch_off = not (within(r["e1"], FIRST) and within(r["e2"], SECOND))
    scalar_off = not within(r["e1s"], FIRST)
    if (batch_off and not r["flips"]) or (scalar_off and not r["scalar_flips"]):
        return "no comparison went the other way"
    if not (r["flips"] or r["scalar_flips"]):
        return "no comparison went the other way"
    if not (r["worst"] <= 1 and r["scalar_worst"] <= 1):
        return "a compared gap is further from the exact one than rounding allows"
    restored = (("after_first", FIRST), ("after_second", SECOND), ("after_scalar", FIRST), ("after_split", FIRST))
    if not all(within(r[k], limit) for k, limit in restored):
        return "the exact choices do not restore agreement"
    return ""


def verdict(r):
    """Return a clip's cause, or why it stays unexplained."""
    if wrong(r):
        return "unexplained", wrong(r)
    if agrees(r):
        return "agrees", ""
    if not all(within(r[k], FAITHFUL) for k in ("replay_first", "replay_second", "replay_scalar")):
        return "unexplained", "the replay with Torch's own choices does not return the package's derivatives"
    tie = r["symmetric"]
    reason = ""
    if not within(r["split"], FIRST):
        reason = channel_tie(r)
        if not reason:
            return TIE, ""
    elif tie and within(r["e1"], FIRST) and within(r["e1s"], FIRST) and 0 < r["apart"] <= APART:
        if not wrong(tie) and agrees(tie):
            return "identical channels", ""
    unexplained = rounding_at_kink(r)
    if not unexplained:
        return "rounding at a kink", ""
    return "unexplained", unexplained + (f" ({reason})" if reason else "")


def replay(c, v, stop, exact=None, limit=None, scalar=False):
    """Differentiate the batch or scalar scorer again with the package's choices, or with the exact ones, and measure each flip."""
    module, names = (waveform, SCALAR_STAGES) if scalar else (batch, BATCH_STAGES)
    package_modulation, package_temporal = (getattr(module, name) for name in names)
    clip = ... if scalar else 0  # Only the batch scorer has a leading axis for clips.
    calls = {"modulation": 0, "temporal": 0}
    flips = dict.fromkeys(KINDS, 0)
    notes = {}
    error = [0.0]

    def choose(kind, frame, gap, size):
        """Return the sign to use for the first clip of the batch, given Torch's signed gap."""
        own = torch.sign(gap)
        if exact is None:
            return own
        true = exact[kind][:, frame]
        allowed = limit[kind][:, frame]
        missed = ((gap - true).abs() / allowed).max().item()  # Over every comparison, flipped or not.
        if not missed <= error[0]:
            error[0] = missed
        flipped = own != torch.sign(true)
        if flipped.any():
            flips[kind] += int(flipped.sum())
            total = gap.abs() + true.abs()  # Together no more than the error of the two compared values.
            for name, measure in (("closest to its limit", total / allowed), ("widest relative gap", total / size)):
                measure = torch.where(flipped, measure, 0.0)
                at = int(measure.argmax())
                if name not in notes or not measure.max().item() <= notes[name]["measure"]:
                    row = dict(gap=gap, exact_gap=true, limit=allowed, value=size)
                    row = {k: x.flatten()[at].item() for k, x in row.items()}
                    notes[name] = dict(measure=measure.max().item(), kind=kind, frame=frame, band=at % 109, **row)
        return torch.sign(true)

    def modulation(ref_es, es, ref_state, state, retention, noise_weight):
        frame = calls["modulation"]
        calls["modulation"] += 1
        with torch.no_grad():
            own_value, weight, ref_pattern, own_pattern, next_ref, own = package_modulation(
                ref_es, es, ref_state, state, retention, noise_weight
            )
            rise = torch.sign(own.compressed - state.compressed)
            above = torch.sign(own_pattern - ref_pattern)
            if frame < stop:
                rise[clip] = choose("change", frame, (own.compressed - state.compressed)[clip], own.compressed[clip])
                above[clip] = choose("pattern", frame, (own_pattern - ref_pattern)[clip], own_pattern[clip])
        update = 1 - retention
        compressed = _SafePow03.apply(es)
        change = retention * state.change + (update * (48000 / 1024)) * (rise * (compressed - state.compressed))
        average = retention * state.average + update * compressed
        pattern = change / (1 + average / 0.3)
        gap = above * (pattern - ref_pattern) / (1 + ref_pattern)
        value = (100 / 109) * gap.cumsum(-1)[..., -1]
        # Keep Torch's value. An exact choice can turn a zero sum into -1e-17, which the scorer rejects.
        value = value - value.detach() + own_value
        return value, weight, ref_pattern, pattern, next_ref, ModulationState(compressed, change, average)

    def temporal(es, previous, retention):
        out = package_temporal(es, previous, retention)
        if not torch.is_grad_enabled():
            return out
        frame = calls["temporal"]
        calls["temporal"] += 1
        if exact is None or frame >= stop:
            return out
        with torch.no_grad():
            gap = (out.filtered - es)[clip]
            side = choose("carry", frame, gap, es[clip])
            same = side == torch.sign(gap)
        filtered, instant = out.filtered[clip], es[clip]
        chosen = torch.where(side > 0, filtered, torch.where(side < 0, instant, (filtered + instant) / 2))
        pattern = out.pattern.clone()
        pattern[clip] = torch.where(same, out.pattern[clip], chosen)
        return type(out)(pattern, out.filtered)

    for name, stage in zip(names, (modulation, temporal)):
        setattr(module, name, stage)
    try:
        return (clips.scalar_side if scalar else clips.batch_side)(c, v), flips, notes, error[0]
    finally:
        for name, stage in zip(names, (package_modulation, package_temporal)):
            setattr(module, name, stage)


def explain(seed):
    return diagnose(clips.load(seed))


def diagnose(c, v=None):
    b = clips.batch_side(c, v)
    s = clips.scalar_side(c, b.v)
    trace = []
    e = clips.exact_side(c, b.v, b.plan, trace=trace)
    r = clips.compare(b, s, e)
    stop = b.plan.retained.stop
    exact = {k: torch.tensor([row[k] for row in trace], dtype=torch.float64) for k in KINDS}
    own, *_ = replay(c, b.v, stop)
    own_scalar, *_ = replay(c, b.v, stop, scalar=True)
    limit = rounding.limits(c.ref, c.t, stop)  # Both scorers perform the same operations.
    forced, flips, notes, error = replay(c, b.v, stop, exact, limit)
    forced_scalar, scalar_flips, scalar_notes, scalar_error = replay(c, b.v, stop, exact, limit, scalar=True)
    after = clips.compare(forced, forced_scalar, e)
    r.update(
        seed=c.seed,
        same_channels=c.same,
        allowance=rounding.dot_error(c.t.numel()),
        fam=c.fam,
        replay_first=abs(own.first - b.first) / r["scale"],
        replay_second=abs(own.second - b.second) / (b.second_size or 1.0),
        flips=sum(flips.values()),
        by_kind=flips,
        worst=error,
        notes=notes,
        after_first=after["e1"],
        after_second=after["e2"],
        replay_scalar=abs(own_scalar.first - s.first) / r["scale"],
        scalar_flips=sum(scalar_flips.values()),
        scalar_worst=scalar_error,
        scalar_notes=scalar_notes,
        after_scalar=after["e1s"],
        after_split=after["split"],
        symmetric=None,
        shared_cause=None,
        apart=None,
    )
    if c.same and v is None:
        v = b.v.clone()
        v[1] = v[0]
        r["apart"] = (b.v[0] - b.v[1]).abs().max().item()
        shared = diagnose(c, v)
        r["symmetric"], r["shared_cause"] = shared, shared["cause"]
    r["cause"], r["reason"] = verdict(r)
    return r


def report(results):
    """Print each clip and return the seeds that stay unexplained."""
    count = dict.fromkeys(("agrees", "rounding at a kink", "identical channels", TIE, "unexplained"), 0)
    show = lambda x: "none" if x is None else f"{x:.1e}"
    for r in results:
        count[r["cause"]] += 1
        print(
            f"CAUSE {r['seed']} {r['fam']} | {r['cause']} {r['reason']}"
            f"| batch-scalar {show(r['split'])} first {show(r['e1'])} scalar {show(r['e1s'])} second {show(r['e2'])}"
            f"| own choices {show(r['replay_first'])} {show(r['replay_second'])} scalar {show(r['replay_scalar'])}"
            f"| exact choices {show(r['after_first'])} {show(r['after_second'])} scalar {show(r['after_scalar'])} batch-scalar {show(r['after_split'])}"
            f"| flips {r['flips']} scalar {r['scalar_flips']}"
            f" largest gap error {max(r['worst'], r['scalar_worst']):.2g} of limit",
            f"| directions {r['apart']:.1e} apart" if r["symmetric"] else "",
        )
        if r["cause"] == "unexplained":
            print("UNEXPLAINED", json.dumps(r))
        elif r["flips"]:
            for name, note in r["notes"].items():
                print("   ", name, json.dumps(note))
    print("CAUSES", len(results), json.dumps(count))
    return [r["seed"] for r in results if r["cause"] == "unexplained"]


if __name__ == "__main__":
    import multiprocessing as mp

    # Comma-separated seeds, or .txt files with one seed per line.
    seeds = []
    for item in sys.argv[1].split(","):
        seeds += open(item).read().split() if item.endswith(".txt") else [item]
    with mp.Pool() as pool:
        sys.exit(bool(report(pool.map(explain, map(int, seeds), chunksize=1))))
