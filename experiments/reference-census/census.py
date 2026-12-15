"""Observe one historical McGill frame schedule per distinct SASSEC reference PCM."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import zipfile

import torch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path[:0] = [str(EXPERIMENTS.parent), str(EXPERIMENTS / "upstream-paper"),
                str(EXPERIMENTS / "paper-replay"), str(EXPERIMENTS / "six-pairs")]
from alternatives import ARCHIVES
from compare import DATA, MANIFEST, OUT, pcm
from matrix import install_mcgill_observer, observe_mcgill
from replay import expected as paper_expected
from sassec import REFERENCE_SHA256, SASSEC, published_cases, require_hash
from torch2fmodel.frames import mcgill_frames

BASELINES = EXPERIMENTS / "first-slice/results"


def observe_final_read(shims):
    # Observe the original driver's final reference read, including physical
    # samples and padding. Octave xR has channels in rows and samples in columns.
    source = shims / "PQboundsObservation.m"
    text = source.read_text()
    anchor = "    is = is + Nadv;"
    if text.count(anchor) != 1:
        raise ValueError("Unrecognized PQevalAudio read loop")
    hook = """    if i == Np - 1
        fid = fopen([getenv('REF') '.last'], 'wb', 'ieee-le');
        assert(fid >= 0);
        fwrite(fid, [StartS(1)+is, columns(xR), WAV(1).Nframe], 'int32');
        fwrite(fid, xR, 'double');
        assert(fclose(fid) == 0);
    end
"""
    source.write_text(text.replace(anchor, hook + anchor))


def first_difference(left, right, names):
    for i in range(max(len(left), len(right))):
        a = left[i] if i < len(left) else None
        b = right[i] if i < len(right) else None
        if a != b:
            return {"position": i, names[0]: a, names[1]: b}
    return None


def frame_range(frames):
    if not frames:
        return []
    if frames != list(range(frames[0], frames[-1] + 1)):
        raise ValueError(f"Cannot record a reordered or noncontiguous frame list: {frames}")
    return [frames[0], frames[-1]]


def measure(source, shims, folder, length, digest):
    raw = pcm("reference.wav", folder)
    if len(raw) != 4 * length or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Different decoded PCM entered the comparison")
    original = observe_mcgill(source, shims, folder)
    bounds, frames = original["bounds"], original["frames"]
    tensor = torch.frombuffer(bytearray(raw), dtype=torch.int16).reshape(-1, 2).T
    torch_bounds, torch_frames = mcgill_frames(tensor)
    for field, expected, actual in (("bound", bounds, list(torch_bounds)),
                                    ("stored frame", frames, torch_frames.tolist())):
        difference = first_difference(expected, actual, ("original", "torch"))
        if difference is not None:
            raise ValueError(f"{digest}: first different {field} at {difference}")
    # At length >=5 an active complete window has upper endpoint >=4, so
    # McGill's [0,0] encodes absence unambiguously for this corpus.
    if length < 5:
        raise ValueError("Historical absence here requires at least five samples")
    last = folder / "reference.wav.last"
    physical = None
    if last.exists():
        header = last.read_bytes()
        start, width, observed_length = struct.unpack("<iii", header[:12])
        if width != 2048 or start < 0 or observed_length != length:
            raise ValueError(f"Unexpected native last read at {start}, width {width}, length {observed_length}")
        if frames and start != frames[-1] * 1024:
            raise ValueError(f"{digest}: last read disagrees with final stored frame")
        content = raw[4 * start:4 * (start + width)]
        padded = content.ljust(4 * width, b"\0")
        expected = struct.unpack(f"<{2 * width}h", padded)
        if header[12:] != struct.pack(f"<{2 * width}d", *expected):
            raise ValueError(f"{digest}: original read differs in decoded samples or EOF padding")
        valid = len(content) // 4
        physical = {"start": start, "requested": width, "physical": valid, "right_padding": width - valid}
    elif frames:
        raise ValueError("Missing original final read")

    _, (paper_bounds, starts, _) = paper_expected(raw)
    paper = [s // 1024 for s in starts if s >= 0 and s + 2048 <= length]
    common = [i for i in frames if i * 1024 + 2048 <= length]
    difference = first_difference(common, paper, ("historical", "paper"))
    if bounds == [0, 0] and paper_bounds is None:
        rule = None
    elif paper_bounds is None or bounds[0] != paper_bounds[0]:
        rule = "lower_sample"
    elif bounds[1] != paper_bounds[1]:
        rule = "upper_sample"
    elif difference is not None:
        rule = "first_retained_frame" if common[:1] != paper[:1] else "end_cut"
    else:
        rule = "frame_availability" if len(frames) != len(common) else None
    return {"samples_per_channel": length, "historical": {"bounds": bounds, "absent": bounds == [0, 0],
            "stored_frames_inclusive": frame_range(frames), "empty_selection": not frames, "last_read": physical},
            "paper_complete": {"bounds": paper_bounds, "absent": paper_bounds is None,
            "retained_frames_inclusive": frame_range(paper), "empty_selection": not paper},
            "comparison": {"first_different_rule": rule, "first_common_grid_difference": difference,
                           "historical_frames_requiring_padding": len(frames) - len(common)}}


def compare_baselines(rows):
    anchors = json.loads((BASELINES / "mcgill-trace-49228900211.json").read_text())["anchors"]
    arms = json.loads((BASELINES / "sassec-reducer-arms.json").read_text())
    with (BASELINES / "sassec-reducer-inputs.tsv").open() as f:
        all_frames = [[] for _ in arms]
        for row in csv.DictReader(f, delimiter="\t"):
            all_frames[int(row["case"])].append(int(row["frame"]))
    names = {entry["path"]: (row, entry) for row in rows for entry in row["sources"]}
    for anchor, arm, case, recorded in zip(anchors, arms, MANIFEST["cases"], all_frames, strict=True):
        if any((r["reference"], r["test"]) != (case["reference"], case["test"]) for r in (anchor, arm)):
            raise ValueError("Unexpected order of anchor fixtures")
        row, entry = names[case["reference"]]
        h = row["historical"]
        indices = [i for i in recorded if arm["historical"]["first"] <= i <= arm["historical"]["last"]]
        if (h["bounds"] != anchor["bounds"] or h["stored_frames_inclusive"] != frame_range(indices)
                or h["last_read"]["start"] != arm["last_read_start"]
                or h["last_read"]["right_padding"] != arm["last_read_right_padding"][0]
                or row["samples_per_channel"] != arm["samples"][0]
                or entry["wav_sha256"] != MANIFEST["sha256"][case["reference"]]):
            raise ValueError(f"Does not reproduce six-pair evidence for {case['reference']}")
    return len({a["reference"] for a in anchors})


def run():
    require_hash(DATA / "SASSEC.zip", SASSEC)
    cases = published_cases(DATA / "ReferenceNumbers.csv")
    if len({(c["reference"], c["test"]) for c in cases}) != len(cases) or len(cases) != 182:
        raise ValueError("Expected the 182 distinct published ordered pairs")
    paths = Counter(c["reference"] for c in cases)
    with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(DATA / "SASSEC.zip") as audio:
        tmp = Path(td)
        source, shims = install_mcgill_observer(tmp)
        observe_final_read(shims)
        identities = {}
        for name, uses in sorted(paths.items()):
            member = "SASSEC/Signals/" + name
            content = audio.read(member)
            path = tmp / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
            data = pcm(name, tmp)
            digest = hashlib.sha256(data).hexdigest()
            if digest not in identities:
                folder = tmp / digest
                folder.mkdir()
                (folder / "reference.wav").symlink_to(path)
                (folder / "test.wav").symlink_to(path)
                identities[digest] = (folder, len(data) // 4, [])
            identities[digest][2].append({"path": name, "archive_member": member, "pair_count": uses,
                                          "wav_sha256": hashlib.sha256(content).hexdigest()})
        if len(identities) != 14:
            raise ValueError(f"Found {len(identities)} canonical PCM references for {len(paths)} WAV paths")
        def observe(item):
            digest, (folder, length, sources) = item
            return {"pcm_sha256": digest, "sources": sources, **measure(source, shims, folder, length, digest)}

        with ThreadPoolExecutor(max_workers=3) as workers:
            rows = list(workers.map(observe, identities.items()))
    known = compare_baselines(rows)
    if known != 5:
        raise ValueError(f"Expected five independently measured development references, found {known}")
    revisions = {str(path): hashlib.sha256((EXPERIMENTS.parent / path).read_bytes()).hexdigest()
                 for path in ("torch2fmodel/frames.py", "experiments/paper-replay/replay.py",
                              "research/publications-only/PaperBounds.lean",
                              "research/publications-only/PaperFramePolicy.lean")}
    return {"profile_source_sha256": revisions, "sassec_archive_sha256": SASSEC, "reference_csv_sha256": REFERENCE_SHA256,
            "mcgill_archive_sha256": ARCHIVES["mcgill"][0], "reference_count": len(rows),
            "ordered_pair_count": len(cases), "baseline_reference_count": known, "references": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="record a new measurement without comparing the receipt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run()
    path = HERE / "results.json"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "census.json").write_text(json.dumps(result, indent=2) + "\n")
    print("REFERENCE_CENSUS " + json.dumps(result, separators=(",", ":")), flush=True)
    if not args.capture:
        archived = json.loads(path.read_text())
        # Source digests describe the two runs. The numerical contract is the
        # same observation on the same pinned upstream material after source edits.
        archived_sources = archived.pop("profile_source_sha256")
        measured = dict(result)
        current_sources = measured.pop("profile_source_sha256")
        if measured != archived:
            raise ValueError("The census differs from its archived observation")
        if current_sources != archived_sources:
            print("Profile sources changed since the original capture; all observations reproduced.")
