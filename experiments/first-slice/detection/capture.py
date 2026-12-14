"""Read native detector operands, branch values and outputs from a pinned McGill run."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1] / "six-pairs"
sys.path.insert(0, str(SIX))
sys.path.insert(0, str(HERE.parent))
from alternatives import extract
from temporal.fixture import write_signal


def observe(path, marker, addition, *, before=False):
    text = path.read_text()
    if text.count(marker) != 1:
        raise ValueError(f"Probe site in {path.name} must appear once: {marker}")
    joined = addition + "\n" + marker if before else marker + "\n" + addition
    path.write_text(text.replace(marker, joined))


def capture(output):
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = extract("mcgill", tmp) / "PQevalAudio"
        shims = tmp / "shims"
        shims.mkdir()
        for name in ("mcgill_compat.m", "wavread.m"):
            shutil.copyfile(SIX / name, shims / name)
        (shims / "PQModPatt.m").symlink_to(source / "Patt/PQmodPatt.m")
        (shims / "PQSpreadCB.m").symlink_to(source / "CB/PQspreadCB.m")
        for name in ("ref", "test"):
            write_signal(tmp / (name + ".wav"), name == "test")
        for mode in ("pristine", "observed"):
            if mode == "observed":
                driver = source / "PQevalAudio.m"
                observe(driver, "        [MOVI(j+1), Fmem(j+1)] = PQeval",
                        """        global det_active det_frame det_channel;
        det_active = (i == 0 || i == 1);
        det_frame = (StartS(1) + is - Nadv) / Nadv;
        det_channel = j;""", before=True)
                observe(driver, "PQframeMOV (i, MOVI);   % Output is in global MOVC",
                        """        if det_active
            global det_file det_template;
            det_template = MOVI;
            fprintf(det_file, 'P wave %d %s %s\\n', det_frame, ...
                    num2hex(MOVC.PD.Pc(i+1)), num2hex(MOVC.PD.Qc(i+1)));
        end""")
                observe(source / "MOV/PQmovPD.m", "    PD.q(m+1) = abs (fix(edB)) / s;           % Steps above threshold",
                        """    global det_file det_name det_active det_frame det_channel;
    if det_active
        fprintf(det_file, 'D %s %d %d %d', det_name, det_frame, det_channel, m);
        for operand = [Ehs(1,m+1), Ehs(2,m+1), edB, L, s, fix(edB), PD.p(m+1), PD.q(m+1)]
            fprintf(det_file, ' %s', num2hex(operand));
        end
        fprintf(det_file, '\\n');
    end""")
            env = dict(os.environ, DET_MODE=mode, DET_TMP=str(tmp))
            subprocess.run(["octave", "--quiet", "--no-gui", "--norc", "--path", str(shims), HERE / "native.m"],
                           cwd=source, env=env, check=True, timeout=180)
        shutil.copyfile(tmp / "detection.tsv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    capture(parser.parse_args().output)
