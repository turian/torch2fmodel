"""Exercise the archive checker after uv build. All mutated archives stay in temporary directories."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
import zipfile

from packaging.metadata import Metadata
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from check_dist import PRIVATE, ROOT, check_dist, check_metadata


class MetadataTests(unittest.TestCase):
    def test_description_and_core_metadata(self):
        description = "# An audio metric\n"
        valid = (
            "Metadata-Version: 2.4\nName: example\nVersion: 1.0\n"
            "Description-Content-Type: text/markdown\n\n" + description
        ).encode()
        check_metadata(valid, description)
        for old, new in (
            (b"Version: 1.0", b"Version: invalid"),
            (b"text/markdown", b"text/plain"),
            (b"Description-Content-Type: text/markdown\n", b""),
            (description.encode(), b""),
            (description.encode(), b"Unrelated text"),
        ):
            with self.subTest(old=old, new=new), self.assertRaises((ValueError, ExceptionGroup)):
                check_metadata(valid.replace(old, new), description)


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = (ROOT / "pyproject.toml").read_text()
        project = tomllib.loads(config)["project"]
        cls.version = project["version"]
        cls.mode = "private" if PRIVATE in project["classifiers"] else "public"
        opposite = "public" if cls.mode == "private" else "private"
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        other = Path(tmp.name)
        for name in ("PACKAGE.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            shutil.copyfile(ROOT / name, other / name)
        shutil.copytree(ROOT / "torch2fmodel", other / "torch2fmodel",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if cls.mode == "private":
            config = config.replace(f'"{PRIVATE}",', "", 1)
        else:
            config = config.replace("classifiers = [", f'classifiers = [\n    "{PRIVATE}",', 1)
        (other / "pyproject.toml").write_text(config)
        # Exercise the other release mode on genuine, separate archives. Reuse the backend
        # cached by the normal build, leaving its candidate wheel and sdist untouched.
        subprocess.run(["uv", "build", "--offline", "--no-sources", "--no-create-gitignore"],
                       cwd=other, check=True)
        cls.roots = {cls.mode: ROOT, opposite: other}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dist = Path(tmp.name) / "dist"
        shutil.copytree(ROOT / "dist", self.dist)
        self.wheel, = self.dist.glob("*.whl")

    def test_each_mode_accepts_only_its_own_artifacts(self):
        for mode, root in self.roots.items():
            with self.subTest(mode=mode):
                self.assertEqual(len(check_dist(root, root / "dist", mode).splitlines()), 2)
                other = "public" if mode == "private" else "private"
                with self.assertRaisesRegex(ValueError, "private classifiers"):
                    check_dist(root, root / "dist", other)

    def test_compatibility_pins_do_not_cap_public_dependencies(self):
        source, = self.dist.glob("*.tar.gz")
        base = source.name.removesuffix(".tar.gz")
        with tarfile.open(source) as sdist, zipfile.ZipFile(self.wheel) as wheel:
            for name, data in (
                ("sdist", sdist.extractfile(f"{base}/PKG-INFO").read()),
                ("wheel", wheel.read(f"{base}.dist-info/METADATA")),
            ):
                with self.subTest(archive=name):
                    metadata = Metadata.from_email(data, validate=True)
                    self.assertEqual(metadata.provides_extra, ["metrics"])
                    self.assertEqual(
                        metadata.requires_dist,
                        [
                            Requirement("torch>=2.8; python_full_version < '3.15'"),
                            Requirement("torch>=2.15; python_full_version >= '3.15'"),
                            Requirement('torchmetrics>=1.7; extra == "metrics"'),
                        ],
                    )
                    self.assertEqual(metadata.requires_python, SpecifierSet(">=3.11"))
                    for python, old_allowed in (
                        ("3.11.0", True), ("3.14.9", True), ("3.15.0", False), ("3.16.0", False),
                    ):
                        with self.subTest(python=python):
                            torch_spec, = (
                                req.specifier for req in metadata.requires_dist
                                if req.name == "torch" and req.marker.evaluate({"python_full_version": python})
                            )
                            self.assertNotIn("2.7.99", torch_spec)
                            for version in ("2.8.0+cpu", "2.13.0+cpu", "2.14.1+cpu"):
                                self.assertEqual(version in torch_spec, old_allowed)
                            for version in ("2.15.0+cpu", "3.0.0"):
                                self.assertIn(version, torch_spec)
                    tm_req = metadata.requires_dist[2]
                    self.assertIsNotNone(tm_req.marker)
                    self.assertFalse(tm_req.marker.evaluate({"extra": ""}))
                    self.assertTrue(tm_req.marker.evaluate({"extra": "metrics"}))
                    self.assertNotIn("1.6.99", tm_req.specifier)
                    for version in ("1.7.0", "1.9.0", "2.0.0"):
                        self.assertIn(version, tm_req.specifier)
                    self.assertNotIn("3.10.99", metadata.requires_python)
                    self.assertIn("3.11", metadata.requires_python)
                    self.assertIn("3.16", metadata.requires_python)

    def change_wheel(self, change):
        original = self.wheel.rename(self.wheel.with_suffix(".original"))
        with zipfile.ZipFile(original) as source, zipfile.ZipFile(self.wheel, "w") as dest:
            for entry in source.infolist():
                value = change(entry.filename, source.read(entry))
                if value is not None:
                    dest.writestr(entry, value)
        original.unlink()

    def change_sdist(self, path, change):
        """Rebuild the scratch copy from the original, changing only the named member."""
        archive, = self.dist.glob("*.tar.gz")
        member = f"{archive.name.removesuffix('.tar.gz')}/{path}"
        with tarfile.open(ROOT / "dist" / archive.name) as source, tarfile.open(archive, "w:gz") as dest:
            before = source.extractfile(member).read()
            after = change(before)
            self.assertNotEqual(before, after)
            for item in source:
                if item.name == member:
                    if after is None:
                        continue
                    item.size = len(after)
                    # A PAX size overrides TarInfo.size and can truncate the description.
                    item.pax_headers.pop("size", None)
                    dest.addfile(item, io.BytesIO(after))
                else:
                    dest.addfile(item, source.extractfile(item) if item.isfile() else None)
        with tarfile.open(archive) as changed:
            if after is None:
                self.assertNotIn(member, changed.getnames())
            else:
                self.assertEqual(changed.extractfile(member).read(), after)

    def test_changed_classifiers_and_project_metadata(self):
        for old, new, message in (
            (b"Classifier: Topic :: Multimedia :: Sound/Audio :: Analysis",
             b"Classifier: Topic :: Utilities", "Classifier metadata"),
            (b"Requires-Dist: torch>=2.8", b"Requires-Dist: torch>=2.7", "Requires-Dist metadata"),
            (b"Requires-Dist: torch>=2.15", b"Requires-Dist: torch>=2.13", "Requires-Dist metadata"),
            (b"Requires-Dist: torchmetrics>=1.7 ; extra == 'metrics'",
             b"Requires-Dist: torchmetrics>=1.7", "Requires-Dist metadata"),
            (b"Summary: ", b"Provides-Extra: unexpected\nSummary: ", "Provides-Extra metadata"),
            (b"Summary: ", b"Home-Page: https://example.com\nSummary: ", "Unexpected metadata fields"),
        ):
            with self.subTest(old=old):
                shutil.copyfile(ROOT / "dist" / self.wheel.name, self.wheel)
                self.change_wheel(lambda name, data: data.replace(old, new)
                                  if name.endswith("/METADATA") else data)
                with self.assertRaisesRegex(ValueError, message):
                    check_dist(ROOT, self.dist, self.mode)

    def test_gpu_capabilities(self):
        path = "torch2fmodel/gpu-capabilities.json"
        check_dist(ROOT, self.dist, self.mode)
        for changed, diagnostic in ((None, "Unexpected archive contents"),
                                    (b'{"tier":"custom"}', "Unexpected GPU capability manifest")):
            with self.subTest(changed=changed):
                shutil.copyfile(ROOT / "dist" / self.wheel.name, self.wheel)
                self.change_wheel(lambda name, data: changed if name == path else data)
                with self.assertRaisesRegex(ValueError, diagnostic):
                    check_dist(ROOT, self.dist, self.mode)

    def test_sdist_gpu_capabilities_independent_of_wheel(self):
        archive, = self.dist.glob("*.tar.gz")
        path = "torch2fmodel/gpu-capabilities.json"
        wheel = self.wheel.read_bytes()
        for change, message in (
            (lambda data: None, "Unexpected archive contents"),
            (lambda data: data.replace(b'"base"', b'"test"'), "Unexpected GPU capability manifest"),
        ):
            with self.subTest(message=message):
                self.change_sdist(path, change)
                self.assertEqual(self.wheel.read_bytes(), wheel)
                with self.assertRaisesRegex(ValueError, message):
                    check_dist(ROOT, self.dist, self.mode)
        shutil.copyfile(ROOT / "dist" / archive.name, archive)
        check_dist(ROOT, self.dist, self.mode)

    def test_sdist_torch_marker(self):
        self.change_sdist("PKG-INFO", lambda data: data.replace(
            b"torch>=2.15 ; python_full_version >= '3.15'",
            b"torch>=2.15 ; python_full_version >= '3.16'",
        ))
        with self.assertRaisesRegex(ValueError, "Unexpected Requires-Dist metadata"):
            check_dist(ROOT, self.dist, self.mode)

    def test_archive_inventory(self):
        self.change_wheel(lambda name, data: None if name == "torch2fmodel/batch.py" else data)
        with self.assertRaisesRegex(ValueError, "Unexpected archive contents"):
            check_dist(ROOT, self.dist, self.mode)
        shutil.copyfile(ROOT / "dist" / self.wheel.name, self.wheel)
        with zipfile.ZipFile(self.wheel, "a") as wheel:
            wheel.writestr("unlisted/", b"")
        with self.assertRaisesRegex(ValueError, "Unexpected archive contents"):
            check_dist(ROOT, self.dist, self.mode)

    def test_typing_marker_must_ship_in_both_archives(self):
        path = "torch2fmodel/py.typed"
        check_dist(ROOT, self.dist, self.mode)
        self.change_wheel(lambda name, data: None if name == path else data)
        with self.assertRaisesRegex(ValueError, "Unexpected archive contents"):
            check_dist(ROOT, self.dist, self.mode)
        shutil.copyfile(ROOT / "dist" / self.wheel.name, self.wheel)
        self.change_sdist(path, lambda data: None)
        with self.assertRaisesRegex(ValueError, "Unexpected archive contents"):
            check_dist(ROOT, self.dist, self.mode)

    def test_observer_excluded_from_both_archives(self):
        observer = "experiments/verification/observe.py"
        with zipfile.ZipFile(self.wheel, "a") as wheel:
            wheel.writestr(observer, b"")
        with self.assertRaisesRegex(ValueError, "Unexpected archive contents") as error:
            check_dist(ROOT, self.dist, self.mode)
        self.assertIn(observer, str(error.exception))
        shutil.copyfile(ROOT / "dist" / self.wheel.name, self.wheel)

        archive, = self.dist.glob("*.tar.gz")
        base = archive.name.removesuffix(".tar.gz")
        with tarfile.open(ROOT / "dist" / archive.name) as source, tarfile.open(archive, "w:gz") as dest:
            for item in source:
                dest.addfile(item, source.extractfile(item) if item.isfile() else None)
            dest.addfile(tarfile.TarInfo(f"{base}/{observer}"))
        with self.assertRaisesRegex(ValueError, "Unexpected archive contents") as error:
            check_dist(ROOT, self.dist, self.mode)
        self.assertIn(observer, str(error.exception))

    def test_changed_sdist_version(self):
        changed_version = f"{self.version}.post1"
        self.change_sdist("PKG-INFO", lambda data: data.replace(
            f"\nVersion: {self.version}\n".encode(), f"\nVersion: {changed_version}\n".encode(), 1,
        ))
        with self.assertRaises(ValueError) as rejected:
            check_dist(ROOT, self.dist, self.mode)
        self.assertEqual(str(rejected.exception),
                         f"Unexpected Version metadata: {[changed_version]} (expected {[self.version]})")

    def test_cuda_staging(self):
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        original = self.wheel.read_bytes()
        digest = hashlib.sha256(original).hexdigest()

        # Block the Modal import so that --run cannot allocate. Reaching it means staging passed.
        launch = ("import runpy, sys; sys.modules['modal'] = None; del sys.argv[0]; "
                  "runpy.run_path(sys.argv[0], run_name='__main__')")

        def stage(wheel, *extra_args, revision=commit):
            return subprocess.run([sys.executable, "-I", "-c", launch, str(ROOT / "experiments/cuda/modal_wheel.py"),
                                   "--commit", revision, "--wheel", str(wheel), "--sha256", digest, *extra_args],
                                  cwd=self.dist, capture_output=True, text=True)

        def without_cuda_challenge():
            """Commit HEAD with the challenge's --device option removed, without touching any ref."""
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"),
                           GIT_AUTHOR_NAME="control", GIT_AUTHOR_EMAIL="control@example.invalid",
                           GIT_COMMITTER_NAME="control", GIT_COMMITTER_EMAIL="control@example.invalid")

                def git(*args, data=None):
                    return subprocess.check_output(["git", *args], cwd=ROOT, env=env, input=data).decode().strip()

                path = "experiments/frozen-challenge/native.py"
                lines = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT).splitlines(True)
                kept = [line for line in lines if b'add_argument("--device"' not in line]
                self.assertEqual(len(kept), len(lines) - 1)
                git("read-tree", commit)
                blob = git("hash-object", "-w", "--stdin", data=b"".join(kept))
                git("update-index", "--cacheinfo", f"100644,{blob},{path}")
                return git("commit-tree", git("write-tree"), "-m", "control")

        renamed = self.dist / f"torch2fmodel-{self.version}.post1-py3-none-any.whl"
        renamed.write_bytes(original)
        result = stage(renamed)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"Supply {self.wheel.name}", result.stderr)
        self.wheel.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        result = stage(self.wheel, "--run")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Wheel SHA-256 differs from the build receipt", result.stderr)
        self.assertNotIn("import of modal halted", result.stderr)
        self.wheel.write_bytes(original)
        old = without_cuda_challenge()
        result = stage(self.wheel, "--run", revision=old)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("lacks the CUDA-capable frozen challenge", result.stderr)
        self.assertNotIn("import of modal halted", result.stderr)
        result = stage(self.wheel, "--diagnose-frozen", revision=old)
        self.assertEqual(result.returncode, 0, result.stderr)
        # The same launch of a good candidate does reach the allocation step.
        result = stage(self.wheel, "--run")
        self.assertIn("import of modal halted", result.stderr)
        result = stage(self.wheel)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), f"Prepared {self.wheel.name} sha256={digest} harness={commit}")
        result = stage(self.wheel, "--gpu", "B200")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), f"Prepared {self.wheel.name} sha256={digest} harness={commit}")
        result = stage(self.wheel, "--gpu", "B200", "--image-profile", "cu126")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires image profile 'cu130'", result.stderr)

    def test_handoff_checks_both_digests(self):
        manifest = self.dist / "checksums.sha256"
        manifest.write_text(check_dist(ROOT, self.dist, self.mode))
        self.assertEqual(check_dist(ROOT, self.dist, self.mode, manifest), manifest.read_text())
        for artifact in [self.wheel, *self.dist.glob("*.tar.gz")]:
            with self.subTest(artifact=artifact.name):
                # Both formats tolerate trailing zero padding. The contents still pass
                # inspection while the bytes that were qualified have changed.
                with artifact.open("ab") as stream:
                    stream.write(b"\x00")
                with self.assertRaisesRegex(ValueError, "Distribution hashes differ"):
                    check_dist(ROOT, self.dist, self.mode, manifest)
                shutil.copyfile(ROOT / "dist" / artifact.name, artifact)
        (self.dist / "third-file").touch()
        with self.assertRaisesRegex(ValueError, "Unexpected archive contents"):
            check_dist(ROOT, self.dist, self.mode, manifest)


if __name__ == "__main__":
    unittest.main()
