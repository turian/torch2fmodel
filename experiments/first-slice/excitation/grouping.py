"""Compare unit weighted-power bins with original PQgroupCB and exact band geometry."""

from pathlib import Path

import torch

from torch2fmodel._basic_bands import BANDS_HZ
from torch2fmodel.excitation import _group_power

FLOOR = 1e-12
ATOL = 2e-13


def exact_grouping(edges):
    # One tick = 1/4000 Hz. Every millihertz edge and half-bin is integral.
    width = 93750
    limits = [(round(low * 4000), round(high * 4000)) for low, _, high in edges]
    rows = []
    for k in range(1025):
        left = k * width - width // 2
        right = left + width
        rows.append([max(0, min(hi, right) - max(lo, left)) for lo, hi in limits])
    return torch.tensor(rows, dtype=torch.float64) / width


def check_grouping(actual, expected, label):
    if actual.shape != expected.shape:
        raise ValueError(f"{label}: shapes {actual.shape} and {expected.shape}")
    error = (actual - expected).abs()
    invalid = (~torch.isfinite(error) | (error > ATOL)
               | ((actual == FLOOR) != (expected == FLOOR)))
    if invalid.any():
        def describe(cell):
            k, b = cell
            return (f"bin {k}, band {b}, observed {actual[k, b].item()}, "
                    f"expected {expected[k, b].item()}, abs error {error[k, b].item()}")

        worst = error.nan_to_num(nan=float("inf")).argmax().item()
        first = invalid.nonzero()[0].tolist()
        raise ValueError(f"{label}, tolerance {ATOL}; first {describe(first)}; "
                         f"largest error {describe(divmod(worst, expected.shape[1]))}")
    return error.max().item()


def replay_grouping(rows):
    if [(r[0], int(r[1]), len(r) - 2) for r in rows] != [
        ("basis", k, 109) for k in range(-1, 1025)
    ]:
        raise ValueError("Expected silence then bins 0 through 1024 with 109 McGill values each")
    observations = torch.tensor([[float(x) for x in row[2:]] for row in rows], dtype=torch.float64)
    native = observations[1:]
    basis = torch.eye(1025, dtype=torch.float64)
    hz = torch.arange(1025, dtype=torch.float64) * (48000 / 2048)
    edges = list(BANDS_HZ)
    low, _, high = basis.new_tensor(edges).unbind(dim=1)
    historical = _group_power(basis, hz, low, high)
    geometry = exact_grouping(edges)
    if not torch.all(geometry[geometry > 0] > FLOOR):
        raise ValueError("A positive unit coefficient could be concealed by the floor")
    geom_error = check_grouping(native, geometry.clamp_min(FLOOR), "McGill vs integer geometry")
    native_error = check_grouping(historical, native, "Torch vs McGill")
    silence = _group_power(torch.zeros_like(hz), hz, low, high)
    if not torch.equal(observations[0], silence) or not (silence == FLOOR).all():
        raise ValueError("Original and Torch silence must have 109 exact band floors")

    effects = []
    # Change one historical edge at a time in the actual grouping function.
    for band, edge, replacement, expected_bins in (
        (28, 2, 933.119, [40]), (66, 0, 3853.348, [164]), (70, 2, 4616.482, [197, 198])
    ):
        edited = [list(row) for row in edges]
        edited[band][edge] = replacement
        low, _, high = basis.new_tensor(edited).unbind(dim=1)
        variant = _group_power(basis, hz, low, high)
        corrected_geometry = exact_grouping(edited)
        check_grouping(variant, corrected_geometry.clamp_min(FLOOR), "Edited edge vs integer geometry")
        changed = (variant != historical).nonzero().tolist()
        if changed != [[k, band] for k in expected_bins]:
            raise ValueError(f"Editing band {band} affected unexpected cells {changed}")
        for k in expected_bins:
            delta = (variant[k, band] - native[k, band]).item()
            if (delta if band != 70 else -delta) <= ATOL:
                raise ValueError(f"Unexpected magnitude or sign when editing bin {k}, band {band}")
            effects.append(dict(bin=k, band=band, native=native[k, band].item(),
                                corrected=variant[k, band].item(),
                                geometric_delta=(corrected_geometry[k, band] - geometry[k, band]).item()))
    # The Lean kernel checks these unit-power numerators before flooring.
    witnesses = Path(__file__).with_name("band-edges.tsv").read_text().splitlines()
    if len(witnesses) != len(effects):
        raise ValueError("Exact and measured band-edge witness counts differ")
    for line, measured in zip(witnesses, effects, strict=True):
        k, band, native_ticks, corrected_ticks = map(int, line.split("\t"))
        if (k, band) != (measured["bin"], measured["band"]):
            raise ValueError(f"Unexpected exact band-edge witness at bin {k}, band {band}")
        for name, ticks in (("native", native_ticks), ("corrected", corrected_ticks)):
            expected = max(ticks / 93750, FLOOR)
            observed = measured[name]
            if ((observed == FLOOR) != (expected == FLOOR)
                    or not abs(expected - observed) <= ATOL):
                raise ValueError(f"{name} bin {k}, band {band}: {observed}, expected {expected}")
    return dict(coefficients=native.numel(), positive=int((geometry > 0).sum()),
                floored=int((native == FLOOR).sum()), max_abs_torch_native=native_error,
                max_abs_native_geometry=geom_error, edge_effects=effects)
