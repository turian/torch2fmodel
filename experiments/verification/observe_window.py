"""Observe the installed CPU waveform caller at its read and FFT boundaries."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

import torch
from torch2fmodel import power, waveform
from torch2fmodel.read_plan import McGillReadPlan


def observe(request):
    reference, test = (torch.tensor([request[k]], dtype=torch.int16)
                       for k in ("reference", "test"))
    reads, calls, reductions = [], [], []
    real_reads = McGillReadPlan.reads
    real_power = power._frame_power
    real_fft = torch.fft.rfft
    real_calibration = waveform.score_from_features

    def record_reads(plan, signal):
        side = "reference" if signal is reference else "test" if signal is test else "unknown"
        for row in real_reads(plan, signal):
            reads.append([side, row.absolute_frame, row.sample_start,
                          row.retained_relative, row.physical_samples])
            yield row

    def record_power(frame, window):
        call = {"samples": frame.tolist(), "weighted": []}
        calls.append(call)

        def record_fft(samples, *args, **kwargs):
            call["weighted"].append(samples.tolist())
            return real_fft(samples, *args, **kwargs)

        with patch.object(torch.fft, "rfft", record_fft):
            return real_power(frame, window)

    def record_features(modulation, detection):
        reductions.append([modulation.item(), detection.item()])
        return real_calibration(modulation, detection)

    with (patch.object(McGillReadPlan, "reads", record_reads),
          patch.object(power, "_frame_power", record_power),
          patch.object(waveform, "score_from_features", record_features)):
        score = waveform.score(reference, test)

    return {"reads": reads, "calls": calls, "features": reductions,
            "scores": [score.raw.item(), score.clipped.item()],
            "pcm": [sha256(bytes(x.untyped_storage())).hexdigest() for x in (reference, test)]}


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    wheel = Path(sys.argv[1])
    owned = check_installation(wheel)
    with ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("torch2fmodel/") and name.endswith(".py"):
                path = Path(power.__file__).resolve().parent.parent / name
                if path not in owned or path.read_bytes() != archive.read(name):
                    raise RuntimeError(f"Installed source differs from wheel at {name}")
    torch.set_num_threads(1)
    print(json.dumps({"wheel": sha256(wheel.read_bytes()).hexdigest(), "torch": torch.__version__}))
    for line in sys.stdin:
        print(json.dumps(observe(json.loads(line)), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
