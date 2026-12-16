"""Observe the installed scorer on pairs of mono 48 kHz PCM16 arrays."""
from array import array
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
import torch2fmodel as product


def pcm(samples):
    if not isinstance(samples, list) or not samples or any(type(x) is not int for x in samples):
        raise ValueError("Expected nonempty mono PCM16 counts")
    data = array("h", samples)
    return sha256(data).hexdigest(), torch.frombuffer(data, dtype=torch.int16).reshape(1, -1)


def observe(pair):
    ref_hash, reference = pcm(pair["reference"])
    test_hash, test = pcm(pair["estimate"])
    if reference.shape != test.shape:
        raise ValueError("Expected equal lengths")
    plan = product.mcgill_read_plan(reference)
    features = product.features(reference, test)
    score = product.score(reference, test)
    return dict(reference_sha256=ref_hash, estimate_sha256=test_hash,
                retained=len(plan.retained), avg_mod_diff_1b=features.avg_mod_diff_1b.item(),
                adb_b=features.adb_b.item(), raw=score.raw.item(), clipped=score.clipped.item())


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    check_installation(Path(sys.argv[1]))
    torch.set_num_threads(1)
    for line in sys.stdin:
        print(json.dumps(observe(json.loads(line)), allow_nan=False), flush=True)
