"""Run the manual visibility check against stand-in ``gh`` and ``git`` commands."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/source-visibility.sh"
SHA = "a" * 40


def _command(path, body):
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "needs bash on a POSIX system")
class SourceVisibilityTests(unittest.TestCase):
    def run_script(self, work, anonymous, *args, visibility="public"):
        _command(work / "gh", f'''case "$*" in
    *commits/main*) echo {SHA} ;;
    *) echo "turian/torch2fmodel main {visibility}" ;;
esac
''')
        # ``env -i`` drops the environment, so the log path is written into the stand-in.
        _command(work / "git", f'''case "$*" in
    *rev-parse*) echo {SHA} ;;
    *ls-remote*) env > "{work}/anonymous.env"; echo "$*" > "{work}/anonymous.args"; {anonymous} ;;
esac
''')
        env = os.environ | {"PATH": f"{work}{os.pathsep}{os.environ['PATH']}", "GH_TOKEN": "stand-in-credential"}
        return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=60)

    def test_anonymous_readback_prints_a_receipt(self):
        for args in ((), ("check",), ("apply", SHA)):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as directory:
                work = Path(directory)
                result = self.run_script(work, f'printf "%s\\trefs/heads/main\\n" {SHA}', *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.splitlines()[-1].startswith(
                    "RECEIPT source-visibility repo=turian/torch2fmodel visibility=public "
                    f"anonymous_main={SHA} checked_utc="))
                seen = (work / "anonymous.env").read_text()
                self.assertNotIn("stand-in-credential", seen)
                self.assertIn("HOME=/dev/null\n", seen)
                self.assertIn("GIT_CONFIG_NOSYSTEM=1\n", seen)
                self.assertEqual((work / "anonymous.args").read_text().split(),
                                 ["-C", "/", "ls-remote", "https://github.com/turian/torch2fmodel.git", "refs/heads/main"])

    def test_a_private_repository_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_script(Path(directory), "exit 128", "check", visibility="private")
        self.assertEqual(result.returncode, 1)
        self.assertIn("has not converged", result.stderr)

    def test_failed_anonymous_readback_prints_no_receipt(self):
        for anonymous, args, message in (
            ("exit 128", ("check",), "cannot read"),
            ("true", ("check",), "no main commit"),
            (f'printf "%s\\trefs/heads/main\\n" {"b" * 40}', ("apply", SHA), "is not at"),
        ):
            with self.subTest(anonymous=anonymous), tempfile.TemporaryDirectory() as directory:
                result = self.run_script(Path(directory), anonymous, *args)
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)
                self.assertNotIn("RECEIPT", result.stdout)


if __name__ == "__main__":
    unittest.main()
