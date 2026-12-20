"""Observe the installed scorer on pairs of mono 48 kHz PCM16 or normalized arrays."""
from array import array
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
import torch2fmodel as product
from torch2fmodel.read_plan import mcgill_read_plan
from torch2fmodel.waveform import features as waveform_features, score as waveform_score


def signal(samples, normalized):
    if normalized:
        data = array("d", samples)
        return sha256(data).hexdigest(), torch.frombuffer(data, dtype=torch.float64)
    if not isinstance(samples, list) or not samples or any(type(x) is not int for x in samples):
        raise ValueError("Expected nonempty mono PCM16 counts")
    data = array("h", samples)
    return sha256(data).hexdigest(), torch.frombuffer(data, dtype=torch.int16).reshape(1, -1)


def observe(pair, device="cpu"):
    normalized = pair.get("normalized", False)
    ref_hash, reference = signal(pair["reference"], normalized)
    test_hash, test = signal(pair["estimate"], normalized)
    if reference.shape != test.shape:
        raise ValueError("Expected equal lengths")
    if pair.get("compare_schedules"):
        if normalized or pair["compare_schedules"] is not True:
            raise ValueError("Expected mono PCM16 for the schedule comparison")
        from torch2fmodel.experimental import compare_profiles

        inputs = dict(reference=reference[0].to(device, torch.float64) / 32768,
                      degraded=test[0].to(device, torch.float64) / 32768)
        report = compare_profiles(**inputs)
        historical, full = report.historical, report.full_clip

        def row(result, retained):
            return dict(reference_sha256=ref_hash, estimate_sha256=test_hash,
                        retained=retained.item(), avg_mod_diff_1b=result.avg_mod_diff_1b.item(),
                        adb_b=result.adb_b.item(), raw=result.raw.item(), clipped=result.clipped.item())

        return dict(profile=full.profile, historical=row(historical, historical.active_frames),
                    full_clip=row(full, full.retained_frames))
    if device != "cpu":
        raise ValueError("Device selection requires the schedule comparison")
    if normalized:
        quality = product.two_f_model(test, reference, fs=48000)
        return dict(reference_sha256=ref_hash, estimate_sha256=test_hash, clipped=quality.item())
    plan = mcgill_read_plan(reference)
    features = waveform_features(reference, test)
    score = waveform_score(reference, test)
    return dict(reference_sha256=ref_hash, estimate_sha256=test_hash,
                retained=len(plan.retained), avg_mod_diff_1b=features.avg_mod_diff_1b.item(),
                adb_b=features.adb_b.item(), raw=score.raw.item(), clipped=score.clipped.item())


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    check_installation(Path(sys.argv[1]))
    torch.set_num_threads(1)
    device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
    if device not in ("cpu", "cuda") or len(sys.argv) > 3:
        raise ValueError("Expected a wheel path and optionally cpu or cuda")
    for line in sys.stdin:
        print(json.dumps(observe(json.loads(line), device), allow_nan=False), flush=True)
