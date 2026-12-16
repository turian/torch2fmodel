"""McGill v1r0 Basic feature bits with measure.evaluate's clipped 0–100 2f head."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import wave

import numpy as np


def _observer():
    # The experiment scripts prepend paths and import bare names, including
    # Python's own "trace". Keep their bindings local to this adapter.
    names = ("measure", "trace", "eof", "probe", "alternatives", "boundary", "compare", "stage")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    paths = sys.path.copy()
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "band-edge-impact"))
        import measure
        import trace

        return trace, measure.evaluate
    finally:
        sys.path[:] = paths
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def _write(trace, path, audio):
    if audio.ndim != 2 or audio.shape[0] not in (1, 2):
        raise ValueError(f"{path.name} requires mono or stereo channel-first audio")
    counts = audio.astype(np.float64) * 32768
    if not np.all((counts >= -32768) & (counts <= 32767) & (counts == np.trunc(counts))):
        raise ValueError(f"{path.name} requires exact signed PCM16 samples")
    pcm = counts.astype("<i2")
    if pcm.shape[0] == 2:
        return trace.write_fixture(path, pcm.T.tolist())
    # write_fixture hardcodes stereo. Preserve the native mono pooling path.
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 48000, 0, "NONE", ""))
        stream.writeframes(pcm.tobytes())
    return path


def prepare(engines: Path, scratch: Path):
    trace, evaluate = _observer()
    # prepare_observer verifies the archive under DEVBOX_DATA_DIR/extras.
    source, shims = trace.prepare_observer(scratch)

    def score(ref, pred) -> float:
        with TemporaryDirectory(dir=scratch) as directory:
            root = Path(directory)
            reference = _write(trace, root / "ref.wav", ref)
            test = _write(trace, root / "pred.wav", pred)
            _, scores = evaluate(source, shims, reference, test)
            return scores["clipped"]

    return score
