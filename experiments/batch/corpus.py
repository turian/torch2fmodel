"""Compare the public batch score to original full-precision McGill observations."""
import json
import os
from unittest.mock import patch
import zipfile

import torch

import torch2fmodel as twof
import torch2fmodel.batch as batch
from torch2fmodel.read_plan import mcgill_read_plan

from replay_six import RESULTS, compare_rows, real_cases


def verify_corpus(directory, device, retained_rows):
    # The existing corpus decoder reads these paths at import time.
    os.environ.setdefault("DEVBOX_DATA_DIR", str(directory))
    os.environ.setdefault("DEVBOX_OUT_DIR", str(directory))
    from compare import score_matches
    from sassec import published_cases
    from stage import SASSEC
    from torch_sassec import compare_original, decode, original_rows

    cases = published_cases(directory / "ReferenceNumbers.csv")
    original = original_rows(cases)
    references = {c["reference"] for c in cases}
    identities = sum(c["reference"] == c["test"] for c in cases)
    if (len(original), len(cases), len(references), identities) != (182, 182, 14, 14):
        raise ValueError("Corpus must contain 182 original observations, 14 references and 14 identities")
    archive = directory / "SASSEC.zip"
    trace = json.loads((RESULTS / "mcgill-trace-49228900211.json").read_text())
    max_error = dict.fromkeys(("avg_mod_diff1", "adb", "raw", "clipped"), 0.)
    with torch.inference_mode():
        # real_cases checks the archive SHA and yields six aligned historical trace arrays.
        six = list(real_cases(archive, trace["anchors"]))
        refs = torch.stack([ref for _, ref, _, _, _ in six]).to(device)
        tests = torch.stack([test for _, _, test, _, _ in six]).to(device)
        rows = batch._batch_precursors(refs, tests)
        row_count = 0
        for i, (_, ref, _, expected, _) in enumerate(six):
            actual = retained_rows(rows, i, mcgill_read_plan(ref))
            compare_rows(actual, expected)
            row_count += len(expected["frames"])
        if len(six) != 6 or row_count != 2748:
            raise ValueError("Expected 2,748 retained rows across the six native traces")
        print(json.dumps(dict(device=device, native_traces=len(six), retained_rows=row_count)), flush=True)

    with zipfile.ZipFile(archive) as audio, torch.inference_mode():
        refs = {name: decode(audio, name) for name in references}
        for start in range(0, len(cases), 4):
            group = cases[start:start + 4]
            test_rows = [refs[c["test"]] if c["test"] in refs else decode(audio, c["test"]) for c in group]
            reference = torch.stack([refs[c["reference"]][0] for c in group]).to(device)
            test = torch.stack([samples for samples, _ in test_rows]).to(device)
            # Capture both MOVs actually supplied to the public calibration in this call.
            with patch.object(batch, "score_from_features", wraps=batch.score_from_features) as calibrate:
                scores = batch.score_batch(reference, test)
            calibrate.assert_called_once()
            modulation, adb = calibrate.call_args.args
            for i, case in enumerate(group):
                pair = case["reference"], case["test"]
                observed = dict(avg_mod_diff1=modulation[i].item(), adb=adb[i].item(),
                                raw=scores.raw[i].item(), clipped=scores.clipped[i].item(),
                                pcm_sha256=[refs[pair[0]][1], test_rows[i][1]])
                compare_original(pair, observed, original[pair])
                if os.environ.get("TORCH2FMODEL_EVIDENCE_ROWS") == "1":
                    print(json.dumps({"batch_observation": {**case, **observed}}), flush=True)
                if not score_matches(case, observed["clipped"])[0]:
                    raise ValueError(f"{pair}: published score mismatch at {observed['clipped']}")
                for field in max_error:
                    max_error[field] = max(max_error[field], abs(observed[field] - original[pair][field]))
    print(json.dumps(dict(device=device, pairs=len(cases), identities=identities, references=len(refs),
                          corpus_sha256=SASSEC, original_max_abs=max_error)), flush=True)
