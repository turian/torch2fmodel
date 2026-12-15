"""Compare the ordered McGill modulation trace from the original-driver observer."""
import csv
import itertools
import json
from pathlib import Path
import sys

import torch

from torch2fmodel.modulation import ModulationState, mcgill_modulation


def read_fields(path, coordinates, expected_keys, fields, shape):
    """Read exact chronological rows without silently overwriting duplicate keys."""
    values = []
    with path.open() as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row, expected in zip(reader, expected_keys, strict=True):
            actual = tuple(int(row[key]) for key in coordinates)
            if actual != expected or int(row["relative_frame"]) != expected[0] - 1:
                raise ValueError(f"{path.name}: expected ordered coordinate {expected}, got {row}")
            values.append([float(row[field]) for field in fields])
    packed = torch.tensor(values, dtype=torch.float64).reshape(*shape, len(fields))
    if not torch.isfinite(packed).all():
        raise ValueError(f"Nonfinite value in {path.name}")
    return dict(zip(fields, packed.unbind(-1), strict=True))


def read_trace(directory):
    frames = 25
    channels = 2
    bands = 109
    fields = ("es", "ehs", "in_ese", "in_de", "in_eavg", "out_ese", "out_de", "out_eavg", "pattern")
    keys = itertools.product(range(frames), range(channels), range(2), range(bands))
    observed = read_fields(directory / "bands.tsv", ("frame", "channel", "stream", "band"), keys,
                           fields, (frames, channels, 2, bands))
    # The observer loops over channels first. The production API takes streams first.
    observation = {name: values.transpose(1, 2) for name, values in observed.items()}
    keys = itertools.product(range(frames), range(channels))
    rows = read_fields(directory / "rows.tsv", ("frame", "channel"), keys, ("mt1b", "wt"),
                       (frames, channels))
    return observation, rows


def compare(name, frame, actual, expected):
    budget = 1e-10 + 2e-12 * expected.abs()
    ratio = (actual - expected).abs() / budget
    bad = (~torch.isfinite(ratio) | (ratio > 1)).nonzero()
    if bad.numel():
        pos = tuple(bad[0].tolist())
        raise ValueError(f"{name} at frame {frame}, coordinate {pos}: observed {actual[pos].item()}, "
                         f"expected {expected[pos].item()}, tolerance {budget[pos].item()}")
    index = torch.unravel_index(ratio.argmax(), ratio.shape)
    return {"fraction": ratio[index].item(), "abs_error": (actual[index] - expected[index]).abs().item(),
            "field": name, "frame": frame, "coordinate": [i.item() for i in index]}


def replay(directory):
    receipt = json.loads((directory / "receipt.json").read_text())
    required = {"first_retained_frame": 1, "first_eligible_frame": 24, "warmup_argument": 1,
                "modulation_skip": 23, "last_captured_frame": 24, "band_rows": 10900, "channel_rows": 50}
    if any(receipt.get(name) != value for name, value in required.items()):
        raise ValueError(f"Unexpected native frame clock or observation counts: {receipt}")
    if (receipt["pristine_feature_bits"] != receipt["feature_bits"]
            or not receipt["pristine_precursors_equal"]):
        raise ValueError("Observing the native modulation branch changed the original")
    observed, rows = read_trace(directory)
    worst = {}
    previous = None
    reset_witness = None
    weight_witness = None
    for frame, es in enumerate(observed["es"]):
        incoming = previous
        if incoming is None:
            zero = torch.zeros_like(es)
            incoming = ModulationState(zero, zero, zero)
        out = mcgill_modulation(es, previous)
        checkpoints = (("in_ese", incoming.compressed), ("in_de", incoming.change),
                       ("in_eavg", incoming.average), ("out_ese", out.state.compressed),
                       ("out_de", out.state.change), ("out_eavg", out.state.average),
                       ("pattern", out.pattern), ("mt1b", out.modulation), ("wt", out.weight))
        for name, value in checkpoints:
            expected = rows[name][frame] if name in rows else observed[name][frame]
            record = compare(name, frame, value, expected)
            if name not in worst or record["fraction"] > worst[name]["fraction"]:
                worst[name] = record

        # Mutate the call boundary on exactly the first retained frame.
        if frame == 1:
            reset = mcgill_modulation(es)
            different = (reset.modulation - rows["mt1b"][frame]).abs() > 1e-10 + 2e-12 * rows["mt1b"][frame].abs()
            if different.any():
                channel = different.nonzero()[0].item()
                reset_witness = (frame, channel, reset.modulation[channel].item(), rows["mt1b"][frame, channel].item())
        # Exchanging both current streams and the entire prior state makes the
        # computation use test-smoothed power for the otherwise unchanged weight.
        if frame >= 1 and weight_witness is None:
            swapped = ModulationState(*(x.flip([0]) for x in incoming))
            wrong = mcgill_modulation(es.flip([0]), swapped).weight
            different = (wrong - rows["wt"][frame]).abs() > 1e-10 + 2e-12 * rows["wt"][frame].abs()
            if different.any():
                channel = different.nonzero()[0].item()
                ref_avg, test_avg = observed["out_eavg"][frame, :, channel]
                if torch.equal(ref_avg, test_avg):
                    raise ValueError("Weight mutant did not exercise unequal smoothed levels")
                weight_witness = (frame, channel, wrong[channel].item(), rows["wt"][frame, channel].item())
        previous = out.state

    if reset_witness is None or weight_witness is None:
        raise ValueError(f"Missing mutation control: {reset_witness=}, {weight_witness=}")
    print(json.dumps({"frames": len(observed["es"]), "ordered_channel_rows": rows["mt1b"].numel(),
                      "worst_by_field": worst, "reset": reset_witness, "test_weight": weight_witness},
                     allow_nan=False))


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
