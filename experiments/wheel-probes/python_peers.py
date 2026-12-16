"""Native 48 kHz waveform APIs. Both peers return scores clipped to [0, 100]."""

from pathlib import Path
import subprocess
import sys

from compare import HERE, MANIFEST


def _seabass_dependencies(scratch):
    # mms imports resampy and soundfile even for arrays. Stage only those
    # dependencies and their CFFI support, keeping the scorer on the git pin.
    lock = (HERE / "seabass.lock").read_text().replace("\\\n", "").splitlines()
    packages = ("resampy==", "soundfile==", "cffi==", "pycparser==")
    requirements = scratch / "seabass-io.txt"
    requirements.write_text("".join(line + "\n" for line in lock if line.startswith(packages)))
    target = scratch / "seabass-io"
    subprocess.run(
        ["uv", "--no-config", "pip", "install", "--python", sys.executable, "--only-binary=:all:", "--require-hashes",
         "--no-deps", "--target", target, "-r", requirements],
        check=True, stdout=sys.stderr,
    )
    return target


def prepare(engines: Path, scratch: Path):
    pins = {
        "py": MANIFEST["revisions"]["PyEvalAudio"],
        "seabass": "1e4623ed42d0756f41da81a2193624b6e2e0c225",
    }
    for name, pin in pins.items():
        head = subprocess.check_output(["git", "-C", engines / name, "rev-parse", "HEAD"], text=True)
        if head.strip() != pin:
            raise ValueError(f"Expected {name} at {pin}")

    deps = _seabass_dependencies(scratch)
    paths = sys.path.copy()
    sys.path[:0] = [str(engines / "py/Installation"), str(engines / "seabass/src"), str(deps)]
    try:
        from PyEvalAudio import PEAQ
        from seabass.core.models.mms import estimated_mean_mushra_score
    finally:
        sys.path[:] = paths

    model = PEAQ(mode="basic", Amax=1, verbose=False)

    def pyeval(ref, pred) -> float:
        return float(model.compute_2fmodel_from_waveform(x_T=pred.copy(), x_R=ref.copy()))

    def seabass(ref, pred) -> float:
        # Seabass scales both signals in place, even when they alias.
        value = estimated_mean_mushra_score(
            test_signal=pred.copy(), ref_signal=ref.copy(), fs=48000, clip=True,
        )
        return float(value)

    return {"PyEvalAudio": pyeval, "Seabass": seabass}
