"""Stage pinned McGill PQevalAudio Basic v1r0 and Octave 8.4 compatibility shims."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import urllib.request

from protocol import McGillResult, PersistentOctaveWorker, build_octave_command


MCGILL_URL = "https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz"
MCGILL_SHA256 = "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a"

HERE = Path(__file__).resolve().parent
WORKER_SCRIPT = HERE / "worker.m"

WAVREAD_SHIM = """function [y, fs, bits] = wavread(filename, selection)
  % Minimal historical wavread shim for pinned McGill PQevalAudio v1r0 on Octave 8.4.
  if ischar(selection) && strcmp(selection, 'size')
    info = audioinfo(filename);
    y = [info.TotalSamples, info.NumChannels];
    fs = info.SampleRate;
    bits = info.BitsPerSample;
    assert(bits == 16);
  else
    assert(isnumeric(selection) && numel(selection) == 2 && nargout == 1);
    y = audioread(filename, selection);
  endif
endfunction
"""

# Planted state-contamination snippet injected ONLY into a temporary copy of
# PQavgMOVB.m for the state-leakage negative control. Never used in clean runs.
# Each worker EVAL invokes PQavgMOVB twice (once inside PQevalAudio and once for
# full-precision re-averaging), so the toggle advances the persistent leak once
# per evaluation and keeps both calls within the same evaluation self-consistent.
LEAK_INJECTION_TEMPLATE = """
  % PLANTED STATE-CONTAMINATION NEGATIVE CONTROL (persistent variable leak)
  persistent leaked_state_accumulator leaked_eval_toggle;
  if isempty(leaked_state_accumulator)
    leaked_state_accumulator = 0;
    leaked_eval_toggle = false;
  endif
  leaked_eval_toggle = ~leaked_eval_toggle;
  if leaked_eval_toggle
    leaked_state_accumulator = leaked_state_accumulator + 1e-4 * (abs({ret}(5)) + 1);
  endif
  {ret}(5) = {ret}(5) + leaked_state_accumulator;
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_mcgill_archive(archive_path: Path) -> Path:
    """Download McGill PQevalAudio-v1r0.tar.gz if missing and verify its SHA-256."""
    archive_path = Path(archive_path)
    if not archive_path.exists():
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = archive_path.with_suffix(".tmp")
        with urllib.request.urlopen(MCGILL_URL, timeout=120) as resp:
            tmp.write_bytes(resp.read())
        os.replace(tmp, archive_path)
    digest = sha256_file(archive_path)
    if digest != MCGILL_SHA256:
        raise ValueError(
            f"McGill archive SHA-256 mismatch: expected {MCGILL_SHA256}, got {digest}"
        )
    return archive_path


def stage_mcgill(archive_path: Path, dest_dir: Path) -> tuple[Path, Path]:
    """Extract verified McGill PQevalAudio-v1r0 and create Octave 8.4 Linux shims."""
    archive_path = ensure_mcgill_archive(archive_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    extract_root = dest_dir / "src"
    extract_root.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            rel = PurePosixPath(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
            if member.isdir():
                (extract_root / rel).mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target = extract_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tar.extractfile(member)
                assert extracted is not None
                target.write_bytes(extracted.read())
            else:
                raise ValueError(f"Unexpected non-regular tar member: {member.name!r}")

    source = extract_root / "PQevalAudio-v1r0" / "PQevalAudio"
    if not (source / "PQevalAudio.m").is_file():
        raise FileNotFoundError(f"Expected PQevalAudio.m under {source}")

    shims = dest_dir / "shims"
    shims.mkdir(parents=True, exist_ok=True)
    (shims / "wavread.m").write_text(WAVREAD_SHIM, encoding="utf-8")
    # Case-sensitivity shims required on Linux for unmodified McGill calls.
    for alias, target_rel in (
        ("PQModPatt.m", "Patt/PQmodPatt.m"),
        ("PQSpreadCB.m", "CB/PQspreadCB.m"),
    ):
        link = shims / alias
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(source / target_rel)
    return source, shims


def stage_contaminated_source(source: Path, dest_dir: Path) -> tuple[Path, Path]:
    """Create a temporary copy of McGill source with a planted persistent-variable leak in MOV/PQavgMOVB.m.

    Copying the source tree avoids path-shadowing by PQevalAudio's own addpath calls
    and is used exclusively to prove the order-permutation state-leakage gate fails on leaks.
    """
    contaminated_root = Path(dest_dir) / "contaminated"
    if contaminated_root.exists():
        shutil.rmtree(contaminated_root)
    contaminated_source = contaminated_root / "PQevalAudio"
    shutil.copytree(source, contaminated_source)

    target_file = contaminated_source / "MOV" / "PQavgMOVB.m"
    orig_avg = target_file.read_text(encoding="utf-8")
    lines = orig_avg.splitlines()
    # Skip leading comment header to find the top-level PQavgMOVB function header,
    # then insert immediately before the first local subfunction (or EOF).
    first_fn = None
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("function "):
            first_fn = idx
            break
    if first_fn is None:
        raise ValueError("Could not locate top-level function declaration in PQavgMOVB.m")
    match = re.match(r"^\s*function\s+([A-Za-z_]\w*)\s*=", lines[first_fn])
    if match is None:
        raise ValueError(f"Unexpected PQavgMOVB header: {lines[first_fn]!r}")
    ret_var = match.group(1)

    insert_at = len(lines)
    for idx in range(first_fn + 1, len(lines)):
        if lines[idx].lstrip().startswith("function "):
            insert_at = idx
            break
    body = "\n".join(lines[first_fn + 1 : insert_at])
    if ret_var not in body:
        raise ValueError(f"Expected assignment to {ret_var!r} in top-level PQavgMOVB function")
    injection = LEAK_INJECTION_TEMPLATE.format(ret=ret_var).strip("\n")
    patched = "\n".join([*lines[:insert_at], injection, *lines[insert_at:]]) + "\n"
    target_file.write_text(patched, encoding="utf-8")

    shims = contaminated_root / "shims"
    shims.mkdir(parents=True, exist_ok=True)
    (shims / "wavread.m").write_text(WAVREAD_SHIM, encoding="utf-8")
    for alias, target_rel in (
        ("PQModPatt.m", "Patt/PQmodPatt.m"),
        ("PQSpreadCB.m", "CB/PQspreadCB.m"),
    ):
        (shims / alias).symlink_to(contaminated_source / target_rel)
    return contaminated_source, shims


def fresh_eval_pair(
    source: Path,
    shims: Path,
    ref_wav: Path,
    test_wav: Path,
    *,
    worker_script: Path = WORKER_SCRIPT,
    timeout: float = 120.0,
) -> McGillResult:
    """Evaluate a single WAV pair in a brand-new Octave process using the same worker protocol."""
    cmd = build_octave_command(worker_script, shims)
    with PersistentOctaveWorker(cmd, cwd=source, timeout=timeout) as one_shot:
        return one_shot.eval_pair(ref_wav, test_wav)
