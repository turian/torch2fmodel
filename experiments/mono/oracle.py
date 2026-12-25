"""Run the original driver and an observed copy over the same WAV paths."""
import json
import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MCGILL = HERE.parent / "first-slice" / "mcgill"
sys.path.insert(0, str(MCGILL))
# Load the McGill observer by path: the standard library has a `trace` module too.
_spec = spec_from_file_location("mcgill_trace", MCGILL / "trace.py")
_trace = module_from_spec(_spec)
_spec.loader.exec_module(_trace)
ARCHIVES, prepare_observer = _trace.ARCHIVES, _trace.prepare_observer


def prepare(directory):
    source, shims = prepare_observer(directory)
    observer = shims / "PQtraceAudio.m"
    text = observer.read_text()
    # Extend each existing read triple with the dimensions actually observed in
    # both driver buffers. The archive's PQgetData fills the right tail with zeros.
    needle = "reads(end+1,:) = [StartS(1) + is, StartS(2) + is, i];"
    replacement = """nr = min(NF, WAV(1).Nframe - StartS(1) - is);
    nt = min(NF, WAV(2).Nframe - StartS(2) - is);
    assert(all(all(xR(:,nr+1:end) == 0)) && all(all(xT(:,nt+1:end) == 0)));
    reads(end+1,:) = [StartS(1) + is, StartS(2) + is, i, ...
                      rows(xR), rows(xT), columns(xR), columns(xT), nr, nt];
    if i == 0 && strcmp(getenv('MONO_MODE'), 'reset')
      for chan = 1:Nchan
        Fmem(chan) = PQinitFMem(Nc, PQopt.PCinit);
      endfor
    endif"""
    if text.count(needle) != 1:
        raise ValueError("Unexpected pinned read observer")
    observer.write_text(text.replace(needle, replacement))
    return source, shims


def capture(original, ref, test, mode="baseline"):
    source, shims = original
    process = subprocess.run(["octave", "--quiet", "--no-gui", "--norc", "--path", shims,
                              HERE / "oracle.m"], cwd=source, env=dict(os.environ,
                              MONO_REF=str(ref), MONO_TEST=str(test), MONO_MODE=mode,
                              TRACE_MODE="historical"), capture_output=True, text=True, timeout=150)
    if process.returncode:
        raise RuntimeError(f"Original driver, {ref.name}/{test.name}, {mode}: {process.stderr[-4000:]}")
    records = [json.loads(line.removeprefix("MONO_TRACE ")) for line in process.stdout.splitlines()
               if line.startswith("MONO_TRACE ")]
    if len(records) != 1:
        raise ValueError(f"Expected one complete {mode} native trace")
    return records[0]
