"""Directional derivatives from a physical PCM prefix through two McGill frames."""
from pathlib import Path

import torch

from excitation.replay import read_frames
from temporal.replay import load_trace
from torch2fmodel.excitation import mcgill_excitation
from torch2fmodel.power import mcgill_frame_power
from torch2fmodel.temporal import temporal_spread


def evaluate(waveform, retention, *, detach_power=False, detach_state=False):
    frames = waveform.unfold(0, 2048, 1024)
    power = mcgill_frame_power(frames)
    excitation = mcgill_excitation(power.detach() if detach_power else power)
    es0, es1 = excitation.unsmeared
    first = temporal_spread(es0, torch.zeros_like(es0), retention)
    state = first.filtered.detach() if detach_state else first.filtered
    second = temporal_spread(es1, state, retention)
    # Equality at the band floor is recorded separately from active bands.
    # The native fixture lets us require that every band is above the floor.
    floors = excitation.band_power == 1e-12
    maxima = torch.stack((torch.sign(first.filtered - es0), torch.sign(second.filtered - es1)))
    return (es0[63], second.pattern[63]), floors, maxima


def slopes(values, waveform, direction):
    result = []
    for value in values:
        if value.requires_grad:
            gradient, = torch.autograd.grad(value, waveform, retain_graph=True)
            result.append(torch.dot(gradient, direction).item())
        else:
            result.append(0.0)
    return result


def replay_wave_gradient():
    # One physical waveform: the shared 1,024 samples must be identical in both views.
    first, second = read_frames()[:, 1, :]
    if not torch.equal(first[1024:], second[:1024]):
        raise ValueError("Test frames disagree in their shared samples")
    waveform = torch.cat((first[:1024], second)).requires_grad_()
    direction = torch.zeros_like(waveform)
    direction[:1024] = waveform.detach()[:1024]

    native = Path(__file__).resolve().parents[1] / "temporal/mcgill-v1r0.tsv"
    retention, es, _, filtered, emitted = load_trace(native)
    a = retention[0, 1]
    margin = filtered[1, 1] - es[1, 1]
    if margin.argmax().item() != 63 or margin[63] <= 0:
        raise ValueError("Expected native test band 63 to isolate the carried state")
    values, floors, maxima = evaluate(waveform, a)
    if floors.any() or (maxima == 0).any() or maxima[1, 63] != 1:
        raise ValueError("Expected interior floor and temporal branches on the test frames")
    expected = torch.stack((es[0, 1, 63], emitted[1, 1, 63]))
    torch.testing.assert_close(torch.stack(values), expected, atol=1e-8, rtol=1e-9)
    backward = slopes(values, waveform, direction)
    if not all(value > 0 for value in backward):
        raise ValueError(f"Expected positive directional derivatives, got {backward}")

    sweep = []
    for h in (1e-3, 3e-4, 1e-4, 3e-5):
        sides = []
        for sign in (-1, 1):
            perturbed = waveform.detach() + sign * h * direction
            outputs, side_floors, side_maxima = evaluate(perturbed, a)
            if not torch.equal(side_floors, floors) or not torch.equal(side_maxima, maxima):
                raise ValueError(f"Floor or temporal maximum switched at gain perturbation {sign*h}")
            sides.append(torch.stack(outputs))
        centered = ((sides[1] - sides[0]) / (2 * h)).tolist()
        relative = [abs(fd - ad) / ad for fd, ad in zip(centered, backward, strict=True)]
        if not all(error <= 1e-5 for error in relative):
            raise ValueError(f"Derivative mismatch at gain step {h}: centered={centered}, autograd={backward}")
        sweep.append(dict(step=h, centered=centered, relative_error=relative))

    detached = {}
    for cut, options in (("power", {"detach_power": True}), ("state", {"detach_state": True})):
        outputs, _, _ = evaluate(waveform, a, **options)
        torch.testing.assert_close(torch.stack(outputs), torch.stack(values), atol=0, rtol=0)
        detached[cut] = slopes(outputs, waveform, direction)
    if detached["power"] != [0.0, 0.0] or detached["state"] != [backward[0], 0.0]:
        raise ValueError(f"Direction survived a disconnected link: {detached}")

    return {"test_band": 63, "frame_starts": [0, 1024], "active_floors": floors.sum().item(),
            "filtered_winner_bands": [torch.where(row > 0)[0].tolist() for row in maxima],
            "observables": ["first_Es", "second_Ehs"], "autograd": backward,
            "sweep": sweep, "detached": detached}
