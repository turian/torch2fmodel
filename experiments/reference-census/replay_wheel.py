"""Compare every published reference with the pinned McGill frame census."""
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

import torch

from mcgill.replay_frames import check, decode_pcm
from torch2fmodel.read_plan import mcgill_read_plan

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "six-pairs"))
from compare import DATA
from sassec import SASSEC, published_cases, require_hash

RECEIPT = "33daf4044ad07ddf2f1d5402e38433395aa8125879c152c5fae581009c800276"


def reject_omission(pcm, expected, frames, name):
    # Reuse the same selector comparison with the last stored frame omitted.
    try:
        check(pcm, expected["bounds"], frames[:-1], name)
    except AssertionError:
        pass
    else:
        raise ValueError("The selector comparison missed an omitted final frame")


def replay():
    receipt = HERE / "results.json"
    require_hash(receipt, RECEIPT)
    references = json.loads(receipt.read_bytes())["references"]
    cases = published_cases(DATA / "ReferenceNumbers.csv")
    paths = Counter(case["reference"] for case in cases)
    sources = [src for row in references for src in row["sources"]]
    if (len(cases) != 182 or len(paths) != len(sources) or len(references) != 14
            or {src["path"]: src["pair_count"] for src in sources} != paths):
        raise ValueError("Reference inventory differs from the published pairs")

    corpus = DATA / "SASSEC.zip"
    require_hash(corpus, SASSEC)
    with zipfile.ZipFile(corpus) as archive:
        for index, row in enumerate(references):
            expected = row["historical"]
            first, last = expected["stored_frames_inclusive"]
            frames = list(range(first, last + 1))
            for source in row["sources"]:
                name = source["path"]
                pcm = decode_pcm(archive.read(source["archive_member"]), source["wav_sha256"], name,
                                 pcm_digest=row["pcm_sha256"])
                if pcm.shape[1] != row["samples_per_channel"]:
                    raise ValueError(f"{name}: sample count changed")
                check(pcm, expected["bounds"], frames, name)
                if index == 0:
                    reject_omission(pcm, expected, frames, name)
                plan = mcgill_read_plan(pcm)
                if list(plan.retained) != frames or plan.bounds != tuple(expected["bounds"]):
                    raise ValueError(f"{name}: read plan differs from the McGill schedule")
                final = next(read for read in plan.reads(pcm) if read.absolute_frame == last)
                ref = expected["last_read"]
                count = ref["physical"]
                if (final.sample_start != ref["start"] or final.physical_samples != count
                        or final.samples.shape != (2, ref["requested"])
                        or final.samples.shape[1] - count != ref["right_padding"]
                        or not torch.equal(final.samples[:, :count], pcm[:, ref["start"]:ref["start"] + count])
                        or final.samples[:, count:].any()):
                    raise ValueError(f"{name}: final read or zero padding changed")

    print("Matched all 14 McGill schedules and final reads. Rejected the omitted-frame control.")


if __name__ == "__main__":
    replay()
