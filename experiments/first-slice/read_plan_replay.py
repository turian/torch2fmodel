"""Exercise McGill's file-origin read plan against the sustained historical trace."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from mcgill.replay_frames import check_reads, decode_pcm
from temporal.fixture import write_signal
from temporal.replay import load_trace
from torch2fmodel.read_plan import mcgill_read_plan
from torch2fmodel.temporal import temporal_spread


HERE = Path(__file__).resolve().parent


def replay_read_plan():
    fixture = json.loads((HERE / "results/mcgill-trace-49228900211.json").read_text())["sustained"]
    row = fixture["historical"]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "signal.wav"
        write_signal(path, False)
        reference = decode_pcm(path.read_bytes(), fixture["reference_sha256"], "sustained reference")
        write_signal(path, True)
        test = decode_pcm(path.read_bytes(), fixture["test_sha256"], "sustained test")

    first, last = row["driver_frame_limits"]
    stats = check_reads(reference, test, row, list(range(first, last + 1)), "sustained")
    if stats["reads"] != 64 or stats["padded_frames_and_zero_counts"] != [[63, 1024]]:
        raise AssertionError(f"Unexpected EOF read: {stats}")
    if reference.unfold(1, 2048, 1024).shape[1] != stats["reads"] - 1:
        raise AssertionError("An unpadded unfold should lose exactly the last read")

    # Move modulation eligibility one hop while leaving physical and retained
    # reads unchanged. The native clock comparison itself must reject this.
    with patch("torch2fmodel.read_plan.MODULATION_DELAY_FRAMES", 25):
        try:
            check_reads(reference, test, row, list(range(first, last + 1)), "shifted clock")
        except AssertionError as error:
            if "modulation eligibility uses the wrong clock" not in str(error):
                raise
        else:
            raise AssertionError("One-hop eligibility shift passed the native comparison")

    plan = mcgill_read_plan(reference)
    a, es, _, _, archived = load_trace(HERE / "temporal/mcgill-v1r0.tsv")
    state = torch.zeros_like(es[0])
    for ref, deg in zip(plan.reads(reference), plan.reads(test), strict=True):
        i = ref.absolute_frame
        update = temporal_spread(es[i], state, a[i, 0])
        state = update.filtered
        if ref.retained_relative == 0:
            if not torch.equal(ref.samples, deg.samples) or not torch.equal(update.pattern, archived[i]):
                raise AssertionError("First stored frame should have identical PCM and reproduce native Ehs")
            reset = temporal_spread(es[i], torch.zeros_like(state), a[i, 0])
            if update.pattern[0, 0] == update.pattern[1, 0] or reset.pattern[0, 0] != reset.pattern[1, 0]:
                raise AssertionError("Retained-only processing should erase the observed band-zero difference")
            break
        if torch.equal(ref.samples, deg.samples):
            raise AssertionError("Expected a test-only disturbance in the pre-roll window")

    # No stored frames can coexist with reads. At a late onset the first stored
    # frame is eligible immediately because the driver already ran 24 updates.
    short = torch.zeros((1, 2500), dtype=torch.int16)
    short[0, 2300] = 400
    rows = list(mcgill_read_plan(short).reads(short))
    if [r.retained_relative for r in rows] != [-2, -1] or any(r.modulation_eligible for r in rows):
        raise AssertionError("An empty retained interval erased preroll reads")
    late = torch.zeros((1, 32768), dtype=torch.int16)
    late[:, 28 * 1024 + 4:] = 400
    rows = list(mcgill_read_plan(late).reads(late))
    if [r.absolute_frame for r in rows if r.modulation_eligible] != list(range(28, 32)):
        raise AssertionError("The 24-frame delay was restarted at the late retained onset")
    # A floating test signal keeps a derivative through the zero-padded tail.
    floating = late.to(torch.float64).requires_grad_()
    tail = list(mcgill_read_plan(late).reads(floating))[-1]
    grad, = torch.autograd.grad(tail.samples.sum(), floating)
    expected = torch.zeros_like(grad)
    expected[:, tail.sample_start:] = 1
    if not torch.equal(grad, expected):
        raise AssertionError("Padded waveform read lost its physical sample gradient")
    return stats
