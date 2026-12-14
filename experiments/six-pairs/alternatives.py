"""Run public 2f and PEAQ programs against the frozen stereo files on devbox."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

from boundary import octave_boundary, write_staggered_wav
from compare import DATA, HERE, MANIFEST, OUT, record, run_rust, score

# For Git archives, verify the commit recorded by git archive at staging and extraction.
GIT = {
    "mcgill-audioread": "362996fd5041c6bfdf9a5d31d5d137d9ce29d512",
    "sori": "ef86c13e9b3f8cbe82d945a5970c05d25c066a71",
    "peaqb-fast": "2fa1c8ddf6f4ee30a0ca206944fd7b180f059400",
    "gstpeaq": "7397e49f5ede2f2429fb78f6663784e548401fec",
    "eaqual": "827130680b4871f8eaeb03f3140588e8198bb506",
}
ARCHIVES = {
    "peaqb-beta": ("8de997647fc283ac903d2e4415a7fa9ee2a7c69a70df6270adc268f2ce591752", "peaqb-1.0.beta"),
    "afsp": ("5e9c257e301b34e1fef3130046dcf9df100ac2dcf42db138aba6d6dad619b36a", "AFsp-v9r0"),
    "mcgill": ("3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a", "PQevalAudio-v1r0"),
}


def require(*tools):
    missing = [tool for tool in tools if not shutil.which(tool)]
    if missing:
        raise FileNotFoundError("Missing tools: " + ", ".join(missing))


def extract(name, tmp):
    if name in GIT:
        path = DATA / "extras" / (name + ".tar")
        with path.open("rb") as f:
            rev = subprocess.check_output(["git", "get-tar-commit-id"], stdin=f, text=True).strip()
        if rev != GIT[name]:
            raise ValueError("Unexpected source revision " + rev)
        root = tmp
    else:
        digest, folder = ARCHIVES[name]
        path = DATA / "extras" / (name + ".tar.gz")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected source archive " + name)
        root = tmp / folder
    with tarfile.open(path) as archive:
        archive.extractall(tmp, filter="data")
    # A GitHub tarball wraps the same tree in one directory. Local git archive does not.
    if name in GIT:
        children = list(tmp.iterdir())
        if len(children) == 1 and children[0].is_dir():
            root = children[0]
    return root


def cmd(args, cwd, **kwargs):
    return subprocess.run(args, cwd=cwd, check=True, timeout=600, **kwargs)


def output(args, cwd, env=None):
    result = cmd(args, cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    return result.stdout


def cases():
    for case in MANIFEST["cases"]:
        yield case, DATA / case["reference"], DATA / case["test"]


def seabass(tmp):
    require("uv")
    venv = tmp / "venv"
    cmd(["uv", "venv", "--python", "/usr/bin/python3", venv], tmp)
    py = venv / "bin/python"
    cmd(["uv", "pip", "install", "--python", py, "--require-hashes", "--only-binary", ":all:",
         "-r", HERE / "seabass.lock"], tmp)
    cmd([py, HERE / "alternatives.py", "seabass-score"], tmp)


def seabass_score():
    from seabass.core.models.mms import estimated_mean_mushra_score_file
    for case, ref, test in cases():
        value, movs = estimated_mean_mushra_score_file(str(test), str(ref), _return_movs=True)
        score("Seabass", case, float(value), adb=float(movs["adb"]), avg_mod_diff1=float(movs["avg_mod_diff1"]))


def sori(tmp):
    require("cargo", "rustc")
    root = extract("sori", tmp)
    shutil.copyfile(HERE / "sori.rs", root / "examples/compare_six.rs")
    cmd(["cargo", "build", "--offline", "--release", "--example", "compare_six"], root)
    for case, ref, test in cases():
        value, adb, mod = map(float, output([root / "target/release/examples/compare_six", ref, test], root).split())
        score("sori", case, value, adb=adb, avg_mod_diff1=mod)


def from_movs(name, case, adb, mod, basis="AudioLabs head applied to printed MOVs"):
    raw = 56.1345 / (1 + (-0.0282 * mod - 0.8628) ** 2) - 27.1451 * adb + 86.3515
    score(name, case, min(max(raw, 0.0), 100.0), raw=raw, adb=adb, avg_mod_diff1=mod,
          basis=basis)


def printed_movs(name, root, command, env=None, summary_file=None):
    for case, ref, test in cases():
        if summary_file is None:
            result = output(command(ref, test), root, env)
        else:
            summary_file.unlink(missing_ok=True)
            with open(os.devnull, "w") as quiet:
                cmd(command(ref, test), root, stdout=quiet)
            result = summary_file.read_text()

        def values(key):
            hits = re.findall(r"^\s*" + key + r":\s*([^\s]+)\s*$", result, re.I | re.M)
            return list(map(float, hits))
        adbs, mods = values("ADBB"), values("AvgModDiff1B")
        # Google's peaqb-fast wrapper averages every pair of printed fields.
        if not adbs or len(adbs) != len(mods) or (name != "peaqb-fast" and len(adbs) != 1):
            raise ValueError(f"{name} produced {len(adbs)} ADB and {len(mods)} modulation fields")
        basis = ("AudioLabs head applied to mean of printed running MOVs" if name == "peaqb-fast"
                 else "AudioLabs head applied to final printed MOVs")
        from_movs(name, case, sum(adbs) / len(adbs), sum(mods) / len(mods), basis=basis)


def peaqb(tmp, name="peaqb-fast"):
    require("cc", "make")
    root = extract(name, tmp)
    # The fast archive ships compiled FFTW objects. Rebuild them for the devbox.
    for artifact in root.rglob("*"):
        if artifact.is_file() and artifact.suffix in {".o", ".lo", ".a", ".la"}:
            artifact.unlink()
    # The bundled 2003 FFTW sources predate the current default C dialect.
    # The beta declares the pre-TLS errno symbol. Use the system header.
    cc = "cc -std=gnu89 -fcommon" + (" -include errno.h" if name == "peaqb-beta" else "")
    env = dict(os.environ, CC=cc)
    output(["./configure"], root, env)
    output(["make"], root, env)
    summary = root / "analized" if name == "peaqb-beta" else None
    printed_movs(name, root, lambda r, t: [root / "src/peaqb", "-r", r, "-t", t], summary_file=summary)


def afsp(tmp):
    require("cc", "make")
    root = extract("afsp", tmp)
    cmd(["make", "libtsp", "libAO"], root)
    (root / "bin").mkdir(exist_ok=True)
    cmd(["make"], root / "audio/PQevalAudio")
    printed_movs("AFsp-v9r0", root, lambda r, t: [root / "bin/PQevalAudio", "-i", "0", r, t])
    synthetic = write_staggered_wav(tmp)
    info = output([root / "bin/PQevalAudio", "-i", "0", synthetic, synthetic], root)
    bounds = re.search(r"PEAQ Data Boundaries: (\d+) \([^)]*\) - (\d+) ", info)
    if bounds is None:
        raise ValueError("Missing AFsp boundary report")
    start, end = map(int, bounds.groups())
    record(diagnostic="staggered stereo onset", implementation="AFsp-v9r0",
           wav_sha256=hashlib.sha256(synthetic.read_bytes()).hexdigest(), start=start, end=end,
           first_frame=start // 1024)


def eaqual(tmp):
    require("gcc", "g++", "make")
    root = extract("eaqual", tmp)
    snd = root / "src/libSndFile"
    # The public archive contains DOS shell scripts and 1990s host detection.
    for path in snd.rglob("*"):
        if path.is_file() and (path.suffix in {".sh", ".in"} or path.name in
                               {"configure", "config.guess", "config.sub", "ltconfig",
                                "install-sh", "missing", "mkinstalldirs"}):
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    for name in ("config.guess", "config.sub"):
        shutil.copyfile(Path("/usr/share/misc") / name, snd / name)
    env = dict(os.environ, CC="gcc -std=gnu89")
    output(["sh", "configure", "--disable-shared"], snd, env)
    output(["make", "-C", "src"], snd, env)
    (root / "bin").mkdir(exist_ok=True)
    output(["make", "COMPILER=g++ -std=gnu++98 -fpermissive"], root / "build/unix")
    report = root / "measure.txt"
    for case, ref, test in cases():
        report.unlink(missing_ok=True)
        cmd([root / "bin/EAQUAL", "-fref", ref, "-ftest", test, "-silent", report], root)
        lines = report.read_text().splitlines()
        idx = next(i for i, line in enumerate(lines) if line.startswith("ODG\t"))
        fields = dict(zip(lines[idx].split(), map(float, lines[idx + 1].split()), strict=True))
        from_movs("EAQUAL", case, fields["ADB"], fields["AModD1"])


def gst(tmp):
    require("cc", "make", "pkg-config", "gtkdocize", "autoreconf", "gst-launch-1.0")
    root = extract("gstpeaq", tmp)
    # doc/Makefile.am includes gtk-doc.make even when documentation is disabled.
    cmd(["gtkdocize", "--copy"], root)
    (root / "ChangeLog").touch()
    cmd(["autoreconf", "-fi"], root)
    cmd(["./configure", "--disable-gtk-doc", "--prefix=" + str(tmp / "install")], root)
    cmd(["make", "-C", "src", "-j2"], root)
    plugin = next((root / "src").rglob("libgstpeaq.so"))
    env = dict(os.environ, GST_PLUGIN_PATH=str(plugin.parent), GST_REGISTRY=str(tmp / "registry.bin"))
    def stream(path, pad):
        return ["filesrc", "location=" + str(path), "!", "wavparse", "!", "audioconvert", "!",
                "audioresample", "!", "audio/x-raw,rate=48000,channels=2", "!", pad]
    printed_movs("GstPEAQ", root, lambda r, t: ["gst-launch-1.0", "-q", "peaq", "name=p",
                 "console-output=true", *stream(r, "p.ref"), *stream(t, "p.test")], env)


def octave_quote(path):
    return "'" + str(path).replace("'", "''") + "'"


def modern_mcgill(tmp):
    require("octave")
    root = extract("mcgill-audioread", tmp)
    for case, ref, test in cases():
        expr = (f"addpath(genpath({octave_quote(root)})); "
                f"[odg,m]=PQevalAudio_fn({octave_quote(ref)},{octave_quote(test)}); "
                "printf('RESULT %.17g %.17g\\n',m(5),m(7));")
        result = output(["octave", "--quiet", "--no-gui", "--eval", expr], root)
        row = next(line for line in result.splitlines() if line.startswith("RESULT "))
        adb, mod = map(float, row.split()[1:])
        from_movs("McGill-audioread-on-Octave", case, adb, mod, basis="AudioLabs head applied to returned MOVB")


def mcgill_boundary(tmp):
    require("octave")
    octave_boundary(extract("mcgill-audioread", tmp), tmp)


def compatible_mcgill(tmp):
    require("octave")
    root = extract("mcgill", tmp) / "PQevalAudio"
    shims = tmp / "octave-compat"
    shims.mkdir()
    shutil.copyfile(HERE / "wavread.m", shims / "wavread.m")
    shutil.copyfile(HERE / "mcgill_compat.m", shims / "mcgill_compat.m")
    (shims / "PQModPatt.m").symlink_to(root / "Patt/PQmodPatt.m")
    (shims / "PQSpreadCB.m").symlink_to(root / "CB/PQspreadCB.m")
    for case, ref, test in cases():
        expr = (f"addpath(genpath({octave_quote(root)})); addpath({octave_quote(shims)}); "
                f"mcgill_compat({octave_quote(ref)},{octave_quote(test)});")
        result = output(["octave", "--quiet", "--no-gui", "--eval", expr], root)
        row = next(line for line in result.splitlines() if line.startswith("RESULT "))
        adb, mod = map(float, row.split()[1:])
        from_movs("McGill-v1r0-with-Octave-compat", case, adb, mod,
                  basis="Original reducer replay on MOVC, both printed MOVs checked")


def octave(tmp):
    require("octave")
    root = extract("mcgill", tmp) / "PQevalAudio"
    def command(ref, test):
        expr = f"addpath(genpath({octave_quote(root)})); PQevalAudio({octave_quote(ref)},{octave_quote(test)});"
        return ["octave", "--quiet", "--no-gui", "--eval", expr]
    printed_movs("McGill-MATLAB-v1r0-on-Octave", root, command)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selection = DATA / "engines.json"
    if selection.is_file() and json.loads(selection.read_text()) == ["McGill-v1r0-first-slice"]:
        return subprocess.call([sys.executable, HERE.parent / "first-slice/mcgill/probe.py"])
    (OUT / "results.jsonl").write_text("")
    for name, digest in MANIFEST["sha256"].items():
        if name.endswith(".wav") and hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected WAV bytes for {name}")
    record(git_revisions=GIT, source_archives=ARCHIVES, seabass_wheel="0.1.0")
    engines = [("Seabass", seabass), ("sori", sori), ("peaqb-fast", peaqb),
               ("peaqb-beta", lambda tmp: peaqb(tmp, "peaqb-beta")), ("AFsp-v9r0", afsp),
               ("EAQUAL", eaqual), ("GstPEAQ", gst), ("McGill-MATLAB-v1r0-on-Octave", octave)]
    engines.append(("McGill-v1r0-with-Octave-compat", compatible_mcgill))
    if (DATA / "extras/mcgill-audioread.tar").is_file():
        engines.extend([("McGill-audioread-on-Octave", modern_mcgill),
                        ("McGill-audioread-boundary", mcgill_boundary)])
    if (DATA / "audioeval-rs").is_dir():
        for name, digest in MANIFEST["sha256"].items():
            if name.startswith("audioeval-rs/") and hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected Rust source bytes for {name}")
        engines.insert(0, ("audioeval-rs", run_rust))
    # A retry can name a subset of the already enumerated public backends.
    if selection.exists():
        selected = json.loads(selection.read_text())
        available = {name for name, _ in engines}
        if (not isinstance(selected, list) or not selected or
                any(not isinstance(name, str) or name not in available for name in selected) or
                len(selected) != len(set(selected))):
            raise ValueError("engines.json must list unique names of staged engines")
        engines = [(name, run) for name, run in engines if name in selected]
    record(project_revision=output(["git", "rev-parse", "HEAD"], HERE).strip(),
           python=sys.version.split()[0], selected=[name for name, _ in engines])
    failed = False
    for name, run in engines:
        with tempfile.TemporaryDirectory() as td:
            try:
                run(Path(td))
            except Exception as e:
                detail = str(e)
                if isinstance(e, subprocess.CalledProcessError) and e.output:
                    lines = str(e.output).splitlines()
                    diagnostics = [line for line in lines if re.search(
                        r"error:|undefined reference|cannot find|not found|no such file", line, re.I)]
                    detail += "\n" + "\n".join(diagnostics[:5] or lines[-8:])[:1400]
                record(engine=name, status="BLOCKED" if isinstance(e, FileNotFoundError) else "ERROR", detail=detail)
                failed = True
    return int(failed)


if __name__ == "__main__":
    if sys.argv[1:] == ["seabass-score"]:
        seabass_score()
    else:
        sys.exit(main())
