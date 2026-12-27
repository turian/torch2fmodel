"""Fast offline unit tests for the persistent Octave fuzz protocol and Modal launcher.

Runs in PR CI without GNU Octave, Modal, PyTorch, or Hypothesis.
"""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "experiments" / "octave-fuzz"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


protocol = _load("octave_fuzz_protocol_under_test", HARNESS / "protocol.py")
modal_fuzz = _load("octave_fuzz_modal_under_test", HARNESS / "modal_fuzz.py")


# Fake persistent worker implemented in pure stdlib Python to exercise
# PersistentOctaveWorker IPC guardrails offline without GNU Octave.
MOCK_WORKER_CODE = textwrap.dedent(r"""
import os, struct, sys, time

mode = sys.argv[1]
stderr_spam = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ready_version = sys.argv[3] if len(sys.argv) > 3 else "8.4.0"

if mode == "unterminated-ready":
    sys.stdout.write(f"READY\t{ready_version}\t1\testimate")
    sys.stdout.flush()
    sys.exit(0)

if mode == "full-before-ready":
    sys.stderr.write("S" * stderr_spam)
    sys.stderr.flush()

if mode == "startup-stderr-flood":
    sys.stderr.write("S" * max(stderr_spam, 2048) + "\n")
    sys.stderr.flush()
    time.sleep(5.0)
    sys.exit(0)

sys.stdout.write(f"READY\t{ready_version}\t1\testimate\n")
sys.stdout.flush()

if mode == "block-stdin":
    time.sleep(5.0)
    sys.exit(0)

acc = 0.0
for raw in sys.stdin:
    line = raw.rstrip("\r\n")
    if not line:
        continue
    parts = line.split("\t")
    cmd = parts[0]
    req_id = parts[1] if len(parts) >= 2 else ""
    if stderr_spam > 0:
        sys.stderr.write("W" * stderr_spam + "\n")
        sys.stderr.flush()
    if cmd == "QUIT":
        sys.stdout.write(f"BYE\t{req_id}\n")
        sys.stdout.flush()
        break
    if cmd == "PING":
        sys.stdout.write(f"PONG\t{req_id}\n")
        sys.stdout.flush()
        continue
    if cmd == "EVAL":
        ref_path, test_path = parts[2], parts[3]
        if "trigger-error" in ref_path:
            sys.stdout.write(f"ERR\t{req_id}\toctave:channels\tNumber of channels differ\n")
            sys.stdout.flush()
            continue
        if "trigger-mismatch" in ref_path:
            sys.stdout.write(f"OK\twrong-req-id\t0000000000000000\t0000000000000000\n")
            sys.stdout.flush()
            continue
        if "trigger-timeout" in ref_path:
            time.sleep(5.0)
            continue
        if "trigger-eof" in ref_path:
            sys.exit(0)
        if "trigger-unterminated-eof" in ref_path:
            sys.stdout.write(f"OK\t{req_id}\t0000000000000000\t0000000000000000")
            sys.stdout.flush()
            sys.exit(0)
        if "trigger-stdout-no-newline" in ref_path:
            sys.stdout.write("X" * 4096)
            sys.stdout.flush()
            time.sleep(2.0)
            continue
        if "trigger-newline-over-limit" in ref_path:
            sys.stdout.write("X" * 256 + "\n")
            sys.stdout.flush()
            continue
        if "trigger-stdout-overlong" in ref_path:
            sys.stdout.write(f"OK\t{req_id}\t" + ("0" * 512) + "\n")
            sys.stdout.flush()
            continue
        if "trigger-inflight-stderr" in ref_path:
            sys.stderr.write("E" * 2048 + "\n")
            sys.stderr.flush()
            time.sleep(5.0)
            continue
        if "trigger-partial-stdout-stderr" in ref_path:
            sys.stderr.write("E" * 2048 + "\n")
            sys.stderr.flush()
            sys.stdout.write("OK\t")
            sys.stdout.flush()
            time.sleep(5.0)
            continue
        # Deterministic value from filename hash; leaky mode adds persistent state.
        base = (sum(ord(c) for c in os.path.basename(ref_path)) % 100) / 100.0
        if mode == "leaky":
            acc += 1e-4
            adb = base + acc
        else:
            adb = base
        mod = base * 2.0
        adb_hex = struct.pack(">d", adb).hex()
        mod_hex = struct.pack(">d", mod).hex()
        sys.stdout.write(f"OK\t{req_id}\t{adb_hex}\t{mod_hex}\n")
        sys.stdout.flush()
""")


class ProtocolCodecTests(unittest.TestCase):
    def test_ieee754_hex_roundtrip_special_and_normal_values(self):
        samples = [
            (0.0, "0000000000000000"),
            (-0.0, "8000000000000000"),
            (1.0, "3ff0000000000000"),
            (-2.5, "c004000000000000"),
            (5e-324, "0000000000000001"),
            (3.35801, None),
        ]
        for value, expected_hex in samples:
            encoded = protocol.float64_to_hex(value)
            if expected_hex is not None:
                self.assertEqual(encoded, expected_hex)
            decoded = protocol.hex_to_float64(encoded)
            self.assertEqual(protocol.float64_to_hex(decoded), encoded)

    def test_hex_decoder_rejects_malformed_words(self):
        for bad in (
            "",
            "0000",
            "0" * 15,
            "0" * 17,
            "zzzzzzzzzzzzzzzz",
            "3ff000000000000g",
            "0000000000000000\n",
            "3ff0000000000000\r",
            " 0000000000000000",
            "0000000000000000 ",
        ):
            with self.subTest(bad=bad), self.assertRaises(protocol.ProtocolError):
                protocol.hex_to_float64(bad)

    def test_format_and_parse_protocol_lines_and_reject_desync(self):
        self.assertEqual(protocol.EXPECTED_OCTAVE_VERSION, "8.4.0")
        self.assertEqual(protocol.parse_ready_line("READY\t8.4.0\t1\testimate\n"), "8.4.0")
        with self.assertRaises(protocol.ProtocolError):
            protocol.parse_ready_line("NOT_READY\t8.4.0\t1\testimate\n")
        for wrong_version in ("9.4.0", "8.3.0", "8.4.1", "8.4.0-mock"):
            with self.subTest(wrong_version=wrong_version):
                with self.assertRaisesRegex(
                    protocol.ProtocolError,
                    r"Unexpected GNU Octave version: expected '8\.4\.0'",
                ):
                    protocol.parse_ready_line(f"READY\t{wrong_version}\t1\testimate\n")
        self.assertEqual(
            protocol.parse_ready_line("READY\t9.4.0\t1\testimate\n", expected_version="9.4.0"),
            "9.4.0",
        )
        with self.assertRaises(protocol.ProtocolError):
            protocol.parse_ready_line("READY\t8.4.0\t1\testimate\n", expected_version="")

        for fftw in ("\t3\testimate", "\t1\tmeasure", ""):
            with self.subTest(fftw=fftw), self.assertRaises(protocol.ProtocolError):
                protocol.parse_ready_line(f"READY\t8.4.0{fftw}\n")

        req = protocol.format_request("EVAL", "req-000001", "/tmp/a.wav", "/tmp/b.wav")
        self.assertEqual(req, "EVAL\treq-000001\t/tmp/a.wav\t/tmp/b.wav\n")
        for bad in ("a\tb", "a\nb", "a\rb", "a\x00b", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                protocol.format_request("EVAL", "req-000001", bad, "/tmp/b.wav")

        ok = protocol.parse_response_line("OK\treq-000001\t3ff0000000000000\t4000000000000000\n", "req-000001")
        self.assertEqual((ok.kind, ok.adb_hex, ok.mod_hex), ("OK", "3ff0000000000000", "4000000000000000"))

        err = protocol.parse_response_line("ERR\treq-000002\toctave:channels\tdifferent\n", "req-000002")
        self.assertEqual((err.kind, err.error_id, err.error_message), ("ERR", "octave:channels", "different"))

        with self.assertRaisesRegex(protocol.ProtocolError, "Request ID mismatch"):
            protocol.parse_response_line("OK\treq-999999\t0000000000000000\t0000000000000000\n", "req-000001")

        with self.assertRaises(protocol.ProtocolError):
            protocol.parse_response_line("OK\treq-000001\tnothex\t0000000000000000\n", "req-000001")

    def test_2f_score_formula_matches_known_identity(self):
        raw, clipped = protocol.compute_2f_scores(0.0, 0.0)
        self.assertTrue(math.isfinite(raw))
        self.assertEqual(clipped, 100.0)

    def test_worker_rejects_non_posix_before_spawning(self):
        worker = protocol.PersistentOctaveWorker(["unused"], Path.cwd())
        with patch.object(protocol.os, "name", "nt"), self.assertRaisesRegex(protocol.WorkerError, "POSIX"):
            worker.start()


@unittest.skipUnless(os.name == "posix", "requires POSIX pipe selectors")
class PersistentWorkerLifecycleTests(unittest.TestCase):
    def _mock_cmd(
        self,
        mode: str = "clean",
        stderr_spam: int = 0,
        ready_version: str = "8.4.0",
    ) -> list[str]:
        return [
            sys.executable,
            "-I",
            "-u",
            "-c",
            MOCK_WORKER_CODE,
            mode,
            str(stderr_spam),
            ready_version,
        ]

    def test_worker_startup_fails_closed_on_wrong_octave_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            for wrong_version in ("9.4.0", "8.3.0"):
                with self.subTest(wrong_version=wrong_version):
                    worker = protocol.PersistentOctaveWorker(
                        self._mock_cmd("clean", ready_version=wrong_version),
                        cwd=cwd,
                    )
                    try:
                        with self.assertRaisesRegex(
                            protocol.ProtocolError,
                            r"Unexpected GNU Octave version: expected '8\.4\.0'",
                        ):
                            worker.start()
                        self.assertFalse(worker.is_running)
                    finally:
                        worker.close()

    def test_eval_ping_and_automatic_restart_on_error_desync_timeout_eof(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentOctaveWorker(self._mock_cmd("clean"), cwd=cwd, timeout=30.0) as worker:
                self.assertEqual(worker.octave_version, "8.4.0")
                self.assertIsNotNone(worker.stderr_path)
                worker.ping()

                res1 = worker.eval_pair(cwd / "pairA.wav", cwd / "pairA_t.wav")
                self.assertEqual(worker.restart_count, 0)

                # ERR triggers automatic restart and clean recovery.
                with self.assertRaises(protocol.WorkerEvalError):
                    worker.eval_pair(cwd / "trigger-error.wav", cwd / "x.wav")
                self.assertEqual(worker.restart_count, 1)
                res_after_err = worker.eval_pair(cwd / "pairA.wav", cwd / "pairA_t.wav")
                self.assertEqual((res_after_err.adb_hex, res_after_err.mod_hex), (res1.adb_hex, res1.mod_hex))

                # Request ID mismatch triggers ProtocolError + automatic restart.
                with self.assertRaises(protocol.ProtocolError):
                    worker.eval_pair(cwd / "trigger-mismatch.wav", cwd / "x.wav")
                self.assertEqual(worker.restart_count, 2)

                # Timeout triggers WorkerTimeoutError + automatic restart.
                # Only this request gets the short limit; a loaded runner can be slow to reply.
                worker.timeout = 0.4
                with self.assertRaises(protocol.WorkerTimeoutError):
                    worker.eval_pair(cwd / "trigger-timeout.wav", cwd / "x.wav")
                worker.timeout = 30.0
                self.assertEqual(worker.restart_count, 3)

                # Unexpected EOF triggers ProtocolError + automatic restart.
                with self.assertRaises(protocol.ProtocolError):
                    worker.eval_pair(cwd / "trigger-eof.wav", cwd / "x.wav")
                self.assertEqual(worker.restart_count, 4)

                # A worker that dies between requests restarts without an error, and is counted.
                worker._proc.kill()
                worker._proc.wait()
                worker.ping()
                self.assertEqual(worker.unexpected_restart_count, 5)
                self.assertEqual(worker.unexpected_restart_reasons[-1], "process-exited")

                # Still healthy after all five failure modes.
                res_final = worker.eval_pair(cwd / "pairA.wav", cwd / "pairA_t.wav")
                self.assertEqual((res_final.adb_hex, res_final.mod_hex), (res1.adb_hex, res1.mod_hex))

    def test_full_stderr_rejects_immediate_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = protocol.PersistentOctaveWorker(
                self._mock_cmd("full-before-ready", stderr_spam=512),
                cwd=Path(tmp), max_stderr_bytes=512, stderr_poll_interval=5.0,
            )
            with self.assertRaises(protocol.StderrLimitError):
                worker.start()
            self.assertFalse(worker.is_running)
            self.assertEqual(worker.stderr_bytes_peak, 512)

    def test_full_stderr_rejects_immediate_reply_and_restarts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentOctaveWorker(
                self._mock_cmd("clean", stderr_spam=512),
                cwd=cwd,
                max_stderr_bytes=800,
            ) as worker:
                worker.eval_pair(cwd / "a.wav", cwd / "b.wav")
                self.assertEqual(worker.restart_count, 0)
                with self.assertRaises(protocol.StderrLimitError):
                    worker.eval_pair(cwd / "a.wav", cwd / "b.wav")
                self.assertEqual(worker.restart_count, 1)
                self.assertTrue(worker.restart_reasons[-1].startswith("stderr-cap-inflight:"))
                worker.ping()

    def test_a_full_log_after_the_reply_is_a_planned_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentOctaveWorker(self._mock_cmd("clean", stderr_spam=512), cwd=cwd,
                                                 max_stderr_bytes=512) as worker:
                # The log passes the limit just after the last check of this request.
                with patch.object(worker, "_check_inflight_stderr"):
                    worker.ping()
                self.assertEqual((worker.restart_count, worker.unexpected_restart_count), (1, 0))
                self.assertRegex(worker.restart_reasons[-1], r"^stderr-cap:\d+$")

    def test_unterminated_stdout_at_eof_is_rejected_and_restarted(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentOctaveWorker(self._mock_cmd("clean"), cwd=cwd, timeout=2.0) as worker:
                baseline = worker.eval_pair(cwd / "pairA.wav", cwd / "pairA_t.wav")
                with self.assertRaisesRegex(protocol.ProtocolError, "unterminated line"):
                    worker.eval_pair(cwd / "trigger-unterminated-eof.wav", cwd / "x.wav")
                self.assertEqual(worker.restart_count, 1)
                recovered = worker.eval_pair(cwd / "pairA.wav", cwd / "pairA_t.wav")
                self.assertEqual((recovered.adb_hex, recovered.mod_hex), (baseline.adb_hex, baseline.mod_hex))

            # Also reject unterminated READY line at startup.
            bad_ready = protocol.PersistentOctaveWorker(
                self._mock_cmd("unterminated-ready"),
                cwd=cwd,
                ready_timeout=2.0,
            )
            with self.assertRaisesRegex(protocol.ProtocolError, "unterminated line"):
                bad_ready.start()
            self.assertFalse(bad_ready.is_running)
            self.assertIsNone(bad_ready._stderr_fh)
            self.assertIsNone(bad_ready._stderr_tmp_dir)

    def test_stdout_buffer_strict_byte_bound_rejects_flood_and_overlong_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentOctaveWorker(
                self._mock_cmd("clean"),
                cwd=cwd,
                timeout=2.0,
                max_stdout_line_bytes=256,
            ) as worker:
                baseline = worker.eval_pair(cwd / "pairA.wav", cwd / "pairA_t.wav")

                with self.assertRaisesRegex(protocol.ProtocolError, "exceeded 256 bytes"):
                    worker.eval_pair(cwd / "trigger-stdout-no-newline.wav", cwd / "x.wav")
                self.assertEqual(worker.restart_count, 1)

                with self.assertRaisesRegex(protocol.ProtocolError, "exceeded 256 bytes"):
                    worker.eval_pair(cwd / "trigger-stdout-overlong.wav", cwd / "x.wav")
                self.assertEqual(worker.restart_count, 2)

                with self.assertRaisesRegex(protocol.ProtocolError, "stdout line exceeded 256 bytes"):
                    worker.eval_pair(cwd / "trigger-newline-over-limit.wav", cwd / "x.wav")
                self.assertEqual(worker.restart_count, 3)

                recovered = worker.eval_pair(cwd / "pairA.wav", cwd / "pairA_t.wav")
                self.assertEqual((recovered.adb_hex, recovered.mod_hex), (baseline.adb_hex, baseline.mod_hex))

    def test_inflight_stderr_cap_aborts_before_request_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentOctaveWorker(
                self._mock_cmd("clean"),
                cwd=cwd,
                timeout=4.0,
                max_stderr_bytes=512,
                stderr_poll_interval=0.02,
            ) as worker:
                baseline = worker.eval_pair(cwd / "pairA.wav", cwd / "pairA_t.wav")

                t0 = time.monotonic()
                with self.assertRaises(protocol.StderrLimitError):
                    worker.eval_pair(cwd / "trigger-inflight-stderr.wav", cwd / "x.wav")
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 2.0)
                self.assertEqual(worker.restart_count, 1)
                self.assertTrue(worker.restart_reasons[-1].startswith("stderr-cap-inflight:"))

                # Also enforce in-flight stderr cap when partial stdout bytes arrived without newline.
                t1 = time.monotonic()
                with self.assertRaises(protocol.StderrLimitError):
                    worker.eval_pair(cwd / "trigger-partial-stdout-stderr.wav", cwd / "x.wav")
                self.assertLess(time.monotonic() - t1, 2.0)
                self.assertEqual(worker.restart_count, 2)

                recovered = worker.eval_pair(cwd / "pairA.wav", cwd / "pairA_t.wav")
                self.assertEqual((recovered.adb_hex, recovered.mod_hex), (baseline.adb_hex, baseline.mod_hex))

            # Also enforce in-flight stderr cap during READY startup handshake.
            flood_start = protocol.PersistentOctaveWorker(
                self._mock_cmd("startup-stderr-flood", stderr_spam=2048),
                cwd=cwd,
                ready_timeout=4.0,
                max_stderr_bytes=512,
                stderr_poll_interval=0.02,
            )
            t2 = time.monotonic()
            with self.assertRaises(protocol.StderrLimitError):
                flood_start.start()
            self.assertLess(time.monotonic() - t2, 2.0)
            self.assertFalse(flood_start.is_running)
            self.assertIsNone(flood_start._stderr_fh)
            self.assertIsNone(flood_start._stderr_tmp_dir)

    def test_stdin_write_respects_request_deadline_without_deadlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            # Worker prints READY and sleeps 5s without reading stdin; a 1 MiB
            # request overflows the OS pipe buffer and must time out within deadline.
            worker = protocol.PersistentOctaveWorker(
                self._mock_cmd("block-stdin"),
                cwd=cwd,
                timeout=0.25,
                ready_timeout=2.0,
                stderr_poll_interval=0.02,
            )
            try:
                worker.start()
                huge_field = "a" * (1024 * 1024)
                t0 = time.monotonic()
                with self.assertRaises(protocol.WorkerTimeoutError):
                    worker._send_and_receive("EVAL", huge_field, "b.wav")
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 2.5)
                self.assertEqual(worker.restart_count, 1)
            finally:
                worker._cleanup_process(graceful=False)

    def test_popen_failure_cleans_up_stderr_file_and_tempdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            created_dirs: list[Path] = []
            orig_tempdir = tempfile.TemporaryDirectory

            def tracking_tempdir(*args, **kwargs):
                td = orig_tempdir(*args, **kwargs)
                created_dirs.append(Path(td.name))
                return td

            worker = protocol.PersistentOctaveWorker(
                ["/nonexistent-binary-for-octave-fuzz-protocol-test"],
                cwd=cwd,
            )
            with patch.object(protocol.tempfile, "TemporaryDirectory", tracking_tempdir):
                with self.assertRaises(FileNotFoundError):
                    worker.start()

            self.assertEqual(len(created_dirs), 1)
            self.assertFalse(created_dirs[0].exists())
            self.assertIsNone(worker._stderr_fh)
            self.assertIsNone(worker._stderr_tmp_dir)
            self.assertIsNone(worker._stderr_path)
            self.assertFalse(worker.is_running)

    def test_order_permutation_gate_passes_clean_and_catches_leaky_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            pairs = [
                ("p0", cwd / "alpha.wav", cwd / "alpha_t.wav"),
                ("p1", cwd / "bravo.wav", cwd / "bravo_t.wav"),
                ("p2", cwd / "charlie.wav", cwd / "charlie_t.wav"),
            ]

            def fresh_eval(mode: str):
                def _run(ref_wav: Path, test_wav: Path):
                    with protocol.PersistentOctaveWorker(self._mock_cmd(mode), cwd=cwd) as one_shot:
                        return one_shot.eval_pair(ref_wav, test_wav)
                return _run

            with protocol.PersistentOctaveWorker(self._mock_cmd("clean"), cwd=cwd) as clean_worker:
                summary = protocol.check_order_permutation_invariance(clean_worker, fresh_eval("clean"), pairs)
                self.assertEqual(summary["forward_exact_matches"], 3)
                self.assertEqual(summary["reverse_exact_matches"], 3)
                self.assertEqual(summary["max_adb_diff"], 0.0)

            with protocol.PersistentOctaveWorker(self._mock_cmd("leaky"), cwd=cwd) as leaky_worker:
                with self.assertRaises(protocol.StateLeakageError) as ctx:
                    protocol.check_order_permutation_invariance(leaky_worker, fresh_eval("leaky"), pairs)
                self.assertGreater(ctx.exception.witness["adb_abs_diff"], 0.0)


class WorkerScriptGuardrailTests(unittest.TestCase):
    def test_worker_m_contains_required_guardrails_and_only_proven_warnings(self):
        text = (HARNESS / "worker.m").read_text(encoding="utf-8")
        for required in (
            "page_screen_output(0);",
            "more off;",
            "input('', 's')",
            "num2hex(",
            "fflush(stdout);",
            "READY\\t%s\\t%d\\t%s\\n', OCTAVE_VERSION, fftw('threads'), fftw('planner'));",
        ):
            self.assertIn(required, text)
        # Match whole lines, so a commented-out pin fails too.
        for pin in (r"fftw\('threads', 1\);", r"fftw\('planner', 'estimate'\);"):
            self.assertRegex(text, rf"(?m)^{pin}$")
        for forbidden in ("fgetl(stdin)", "fgets(0)"):
            self.assertNotIn(forbidden, text)
        for proven in protocol.PROVEN_WARNING_IDS:
            self.assertIn(f"warning('error', '{proven}');", text)
        for dropped in protocol.DROPPED_WARNING_IDS:
            self.assertNotIn(f"warning('error', '{dropped}')", text)

    def test_modal_launcher_cli_defaults_and_driver_args(self):
        args = modal_fuzz.parse_args(["--mode", "hunt", "--examples", "200", "--seed", "42"])
        self.assertEqual(args.mode, "hunt")
        self.assertEqual(args.examples, 200)
        self.assertEqual(args.seed, 42)
        self.assertFalse(args.run)
        self.assertEqual((args.cpu, args.memory), (8, 16384))
        commit = "a" * 40
        driver_args = modal_fuzz.build_driver_args(args, commit)
        self.assertEqual(
            driver_args,
            [
                "--scorer-dir", "/inputs/scorer",
                "--scorer-commit", commit,
                "--mode", "hunt",
                "--examples", "200",
                "--seed", "42",
            ],
        )

    def test_modal_launcher_rejects_resources_outside_the_caps(self):
        for flag, cap in (("--cpu", 8), ("--memory", 16384), ("--timeout", 3600)):
            name = flag[2:]
            self.assertEqual(getattr(modal_fuzz.parse_args([flag, str(cap)]), name), cap)
            for bad in (str(cap + 1), "0", "-1"):
                with self.subTest(flag=flag, bad=bad), patch("sys.stderr"), self.assertRaises(SystemExit):
                    modal_fuzz.parse_args([flag, bad])

    def test_modal_launcher_pins_observer_image_and_packages(self):
        self.assertRegex(modal_fuzz.BASE_IMAGE, r"^ubuntu:24\.04@sha256:[0-9a-f]{64}$")
        self.assertIn("octave=8.4.0-1build5", modal_fuzz.APT_PACKAGES)
        self.assertIn("ffmpeg=7:6.1.1-3ubuntu5", modal_fuzz.APT_PACKAGES)
        lock = (HARNESS / "requirements.lock").read_text(encoding="utf-8")
        entries = re.findall(r"(?m)^(\S+==\S+) \\\n((?:    --hash=sha256:[0-9a-f]{64}.*\n)+)", lock)
        self.assertEqual(len(entries), len(re.findall(r"(?m)^[^#\s]", lock)))  # Every entry has a hash.
        self.assertLessEqual(set(modal_fuzz.PIP_PACKAGES), {spec for spec, _ in entries})
        self.assertIn("--require-hashes", modal_fuzz.PIP_COMMAND)


if __name__ == "__main__":
    unittest.main()
