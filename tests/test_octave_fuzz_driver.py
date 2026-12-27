"""Offline PR CI unit tests for experiments/octave-fuzz/fuzz_driver.py.

Exercises fail-closed exception handling, exit codes, >=32,768-sample
state-leakage pairs (scored through torch2fmodel), modulation-coverage guards,
and the modulation-leak planted mutant without requiring GNU Octave, NumPy, or
Hypothesis.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import wave

import torch

import torch2fmodel
from torch2fmodel import waveform


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "experiments" / "octave-fuzz"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


protocol = _load("octave_fuzz_protocol_for_driver_test", HARNESS / "protocol.py")
fuzz_driver = _load("octave_fuzz_driver_under_test", HARNESS / "fuzz_driver.py")


def _read_pcm16_wav_tensor(path: Path) -> tuple[int, int, torch.Tensor]:
    with wave.open(str(path), "rb") as wav:
        channels, sampwidth, sample_rate, nframes, _, _ = wav.getparams()
        assert sampwidth == 2 and sample_rate == 48000
        raw = bytearray(wav.readframes(nframes))
    tensor = torch.frombuffer(raw, dtype=torch.int16).reshape(nframes, channels).T.contiguous()
    return channels, nframes, tensor


def _make_result(label: str, adb: float, mod: float):
    raw, clipped = protocol.compute_2f_scores(mod, adb)
    return protocol.McGillResult(
        req_id=f"req-{label}",
        adb_hex=protocol.float64_to_hex(adb),
        mod_hex=protocol.float64_to_hex(mod),
        adb=adb,
        avg_mod_diff_1b=mod,
        raw_score=raw,
        clipped_score=clipped,
    )


class FuzzDriverFailClosedTests(unittest.TestCase):
    def test_a_failed_run_leaves_no_older_report(self):
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "report.json"
            report.write_text('{"mode": "older"}')
            with patch.object(fuzz_driver, "collect_environment_versions", side_effect=OSError("planted")):
                with self.assertRaisesRegex(OSError, "planted"):
                    fuzz_driver.main(["--output-json", str(report)])
            self.assertFalse(report.exists())

    def test_planted_control_matches_only_expected_divergence_reason(self):
        witness = {"abs_diff": 0.05}

        def matching():
            raise fuzz_driver.PlantedControlDivergenceError(
                "adbb_bias", "caught planted bias", witness=witness
            )

        exc = fuzz_driver._run_planted_control(matching, "adbb_bias")
        self.assertEqual(exc.reason, "adbb_bias")
        self.assertEqual(exc.witness, witness)

        # Unexpected AssertionError MUST propagate (never credited as a control catch).
        def unexpected_assert():
            raise AssertionError("unrelated internal bug")

        with self.assertRaisesRegex(AssertionError, "unrelated internal bug"):
            fuzz_driver._run_planted_control(unexpected_assert, "adbb_bias")

        # Mismatched divergence reason MUST propagate.
        def wrong_reason():
            raise fuzz_driver.PlantedControlDivergenceError(
                "detection_exponent", "wrong control", witness=witness
            )

        with self.assertRaises(fuzz_driver.PlantedControlDivergenceError):
            fuzz_driver._run_planted_control(wrong_reason, "adbb_bias")

        # Empty witness MUST propagate.
        def empty_witness():
            raise fuzz_driver.PlantedControlDivergenceError(
                "adbb_bias", "missing witness", witness={}
            )

        with self.assertRaises(fuzz_driver.PlantedControlDivergenceError):
            fuzz_driver._run_planted_control(empty_witness, "adbb_bias")

        # Returning cleanly without catching the planted fault MUST raise RuntimeError.
        with self.assertRaises(RuntimeError):
            fuzz_driver._run_planted_control(lambda: None, "adbb_bias")

    def test_hunt_runner_fails_closed_on_assertion_error_and_incomplete_runs(self):
        # Clean complete run succeeds.
        executed = 0

        def clean_run():
            nonlocal executed
            executed = 5

        caught, completed = fuzz_driver._execute_hunt_runner(
            clean_run,
            num_examples=5,
            get_examples_run=lambda: executed,
            divergences=[],
        )
        self.assertIsNone(caught)
        self.assertTrue(completed)

        # Recorded DifferentialDivergenceError is caught and marks run incomplete.
        divergences = [{"example_index": 2, "adb_diff": 1.0}]

        def divergent_run():
            raise fuzz_driver.DifferentialDivergenceError(
                "hypothesis_bug_hunt", "real divergence", witness=divergences[0]
            )

        caught, completed = fuzz_driver._execute_hunt_runner(
            divergent_run,
            num_examples=5,
            get_examples_run=lambda: 2,
            divergences=divergences,
        )
        self.assertIn("real divergence", caught)
        self.assertFalse(completed)

        # Unexpected AssertionError MUST NOT be swallowed.
        def unexpected_assert():
            raise AssertionError("pre-recording harness assertion")

        with self.assertRaisesRegex(AssertionError, "pre-recording harness assertion"):
            fuzz_driver._execute_hunt_runner(
                unexpected_assert,
                num_examples=5,
                get_examples_run=lambda: 1,
                divergences=[],
            )

        # DifferentialDivergenceError without recorded witness MUST propagate.
        def unrecorded_div():
            raise fuzz_driver.DifferentialDivergenceError(
                "hypothesis_bug_hunt", "missing witness", witness=None
            )

        with self.assertRaises(fuzz_driver.DifferentialDivergenceError):
            fuzz_driver._execute_hunt_runner(
                unrecorded_div,
                num_examples=5,
                get_examples_run=lambda: 1,
                divergences=[],
            )

        # Early return with fewer than requested examples MUST raise IncompleteFuzzRunError.
        with self.assertRaises(fuzz_driver.IncompleteFuzzRunError):
            fuzz_driver._execute_hunt_runner(
                lambda: None,
                num_examples=5,
                get_examples_run=lambda: 3,
                divergences=[],
            )

    def test_broad_sweep_does_not_import_the_active_cases(self):
        # Hypothesis takes constants from imported local modules, so this import changes the fixed inputs.
        code = f"import sys; sys.path.insert(0, {str(HARNESS)!r}); import fuzz_driver; print('active_cases' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "False")

    def test_nonfinite_divergence_can_be_written_as_json(self):
        report = {"hunt": {"divergences": [{"mcgill_mod": float("nan"), "diffs": (float("inf"), 1.0)}]}}
        self.assertEqual(json.loads(json.dumps(fuzz_driver.finite_json(report), allow_nan=False)),
                         {"hunt": {"divergences": [{"mcgill_mod": "nan", "diffs": ["inf", 1.0]}]}})

    def test_compute_exit_code_fails_closed(self):
        clean_report = {
            "mode": "all",
            "warnings": {"proven_warning_ids": ["Octave:neg-dim-as-zero"]},
            "state_leakage": {
                "clean_worker": {"distinct_nonzero_mod_values": 3},
                "planted_contamination_control": {
                    "caught_by_full_gate": True,
                    "caught_by_reverse_permutation": True,
                },
                "planted_modulation_contamination_control": {
                    "caught_by_full_gate": True,
                    "caught_by_reverse_permutation": True,
                },
            },
            "planted_controls": {
                "adbb_bias_control": {
                    "caught_and_shrunk": True,
                    "matched_reason": "adbb_bias",
                },
                "detection_exponent_control": {
                    "caught_and_shrunk": True,
                    "matched_reason": "detection_exponent",
                },
            },
            "subnormals": {"all_finite": True},
            "worker_metrics": {"unexpected_restart_count": 0},
            "adversarial": {"divergences": []},
            "hunt": {
                "requested_examples": 10,
                "executed_examples": 10,
                "completed": True,
                "caught_failure": None,
                "divergences": [],
            },
        }
        self.assertEqual(fuzz_driver.compute_exit_code(clean_report), 0)

        for stage in clean_report.keys() - {"mode"}:
            with self.subTest(stage=stage):
                self.assertEqual(fuzz_driver.compute_exit_code({**clean_report, stage: None}), 1)
        # A malformed extra stage cannot be excused by selecting a narrower run.
        self.assertEqual(fuzz_driver.compute_exit_code({"mode": "warnings", "warnings": {}, "hunt": []}), 1)

        # Any caught_failure even with empty divergences must exit 1.
        bad_caught = {
            **clean_report,
            "hunt": {**clean_report["hunt"], "caught_failure": "unexpected failure"},
        }
        self.assertEqual(fuzz_driver.compute_exit_code(bad_caught), 1)

        # A worker that died between comparisons must exit 1.
        restarted = {**clean_report, "worker_metrics": {"unexpected_restart_count": 1}}
        self.assertEqual(fuzz_driver.compute_exit_code(restarted), 1)

        unreported = {key: value for key, value in clean_report.items() if key != "worker_metrics"}
        self.assertEqual(fuzz_driver.compute_exit_code(unreported), 1)

        # Incomplete hunt must exit 1.
        bad_incomplete = {
            **clean_report,
            "hunt": {**clean_report["hunt"], "completed": False, "executed_examples": 4},
        }
        self.assertEqual(fuzz_driver.compute_exit_code(bad_incomplete), 1)

        # An active sweep must reach both features in at least half of its cases.
        for active, code in ((5, 0), (4, 1)):
            hunt = {**clean_report["hunt"], "profile": "active", "active_both_examples": active}
            self.assertEqual(fuzz_driver.compute_exit_code({**clean_report, "hunt": hunt}), code)

        # Missing modulation coverage (< 2 distinct nonzero AvgModDiff1B) must exit 1.
        bad_mod_cov = {
            **clean_report,
            "state_leakage": {
                **clean_report["state_leakage"],
                "clean_worker": {"distinct_nonzero_mod_values": 1},
            },
        }
        self.assertEqual(fuzz_driver.compute_exit_code(bad_mod_cov), 1)

        # Missing expected stage must exit 1.
        missing_stage = dict(clean_report)
        del missing_stage["hunt"]
        self.assertEqual(fuzz_driver.compute_exit_code(missing_stage), 1)


    def test_driver_reports_the_restarts_of_the_comparison_worker(self):
        control = {"caught_and_shrunk": True}
        controls = {"adbb_bias_control": {**control, "matched_reason": "adbb_bias"},
                    "detection_exponent_control": {**control, "matched_reason": "detection_exponent"}}
        for reasons, unexpected in (([], []), (["stderr-cap:9"], []), (["process-exited"], ["process-exited"])):
            worker = MagicMock(eval_count=3, restart_count=len(reasons), restart_reasons=reasons,
                               unexpected_restart_count=len(unexpected), unexpected_restart_reasons=unexpected)
            worker.__enter__.return_value = worker
            with self.subTest(reasons=reasons), tempfile.TemporaryDirectory() as tmp, patch.multiple(
                    fuzz_driver, collect_environment_versions=dict, ensure_mcgill_archive=lambda _: None,
                    stage_mcgill=lambda *_: (tmp, tmp), build_octave_command=lambda *_: [],
                    PersistentOctaveWorker=lambda *_, **__: worker,
                    run_planted_divergence_controls=lambda *_: controls), \
                    patch("torch.set_num_threads"), contextlib.redirect_stdout(io.StringIO()):
                report = Path(tmp) / "report.json"
                code = fuzz_driver.main(["--mode", "planted-controls", "--output-json", str(report)])
                self.assertEqual(code, int(bool(unexpected)))
                self.assertEqual(json.loads(report.read_text())["worker_metrics"], {
                    "eval_count": 3, "restart_count": len(reasons), "restart_reasons": reasons,
                    "unexpected_restart_count": len(unexpected), "unexpected_restart_reasons": unexpected})


class StateLeakageSuiteAndMutantTests(unittest.TestCase):
    def test_leakage_pairs_cover_long_mono_stereo_long_short_long_and_distinct_modulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = fuzz_driver.build_state_leakage_pairs(Path(tmp))
            meta: list[tuple[str, int, int]] = []
            results: dict[str, object] = {}
            with torch.inference_mode():
                for label, ref_wav, test_wav in pairs:
                    ch_r, n_r, ref_t = _read_pcm16_wav_tensor(ref_wav)
                    ch_t, n_t, test_t = _read_pcm16_wav_tensor(test_wav)
                    self.assertEqual((ch_r, n_r), (ch_t, n_t))
                    meta.append((label, ch_r, n_r))
                    feats = waveform.features(ref_t, test_t)
                    results[label] = _make_result(
                        label,
                        feats.adb_b.item(),
                        feats.avg_mod_diff_1b.item(),
                    )

            # Must contain >=32,768-sample mono and stereo pairs.
            self.assertTrue(any(ch == 1 and n >= 32768 for _, ch, n in meta))
            self.assertTrue(any(ch == 2 and n >= 32768 for _, ch, n in meta))

            # Must contain a contiguous long (>=32,768) -> short (<24*1024) -> long (>=32,768) sequence.
            has_long_short_long = any(
                meta[i][2] >= 32768 and meta[i + 1][2] < 24 * 1024 and meta[i + 2][2] >= 32768
                for i in range(len(meta) - 2)
            )
            self.assertTrue(has_long_short_long, f"Missing long-short-long sequence in {meta}")

            # Real torch2fmodel evaluation must exercise >=2 distinct nonzero AvgModDiff1B values.
            distinct_hexes = fuzz_driver.verify_leakage_suite_exercises_modulation(
                results, min_distinct_nonzero=2
            )
            self.assertGreaterEqual(len(distinct_hexes), 2)

            # Specifically confirm the modulation subset itself satisfies the guard.
            mod_subset = {k: results[k] for k in fuzz_driver.MODULATION_LEAKAGE_LABELS}
            self.assertGreaterEqual(
                len(fuzz_driver.verify_leakage_suite_exercises_modulation(mod_subset)),
                2,
            )

    def test_modulation_coverage_guard_rejects_insufficient_distinct_values(self):
        all_zero = {"a": _make_result("a", 0.1, 0.0), "b": _make_result("b", 0.2, 0.0)}
        with self.assertRaisesRegex(RuntimeError, "only 0 distinct nonzero"):
            fuzz_driver.verify_leakage_suite_exercises_modulation(all_zero)

        one_nonzero = {"a": _make_result("a", 0.1, 0.0), "b": _make_result("b", 0.2, 1.5)}
        with self.assertRaisesRegex(RuntimeError, "only 1 distinct nonzero"):
            fuzz_driver.verify_leakage_suite_exercises_modulation(one_nonzero)

        duplicate_nonzero = {"a": _make_result("a", 0.1, 1.5), "b": _make_result("b", 0.2, 1.5)}
        with self.assertRaisesRegex(RuntimeError, "only 1 distinct nonzero"):
            fuzz_driver.verify_leakage_suite_exercises_modulation(duplicate_nonzero)

        two_distinct = {"a": _make_result("a", 0.1, 1.5), "b": _make_result("b", 0.2, 2.25)}
        self.assertEqual(len(fuzz_driver.verify_leakage_suite_exercises_modulation(two_distinct)), 2)

    def test_stage_modulation_contaminated_source_injects_mod_only_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "PQevalAudio"
            (src / "MOV").mkdir(parents=True)
            (src / "Patt").mkdir(parents=True)
            (src / "CB").mkdir(parents=True)
            (src / "Patt" / "PQmodPatt.m").write_text("% dummy\n", encoding="utf-8")
            (src / "CB" / "PQspreadCB.m").write_text("% dummy\n", encoding="utf-8")
            orig_avg = (
                "% Comment header\n"
                "function MOV = PQavgMOVB(MOVC, Nchan, Nwup)\n"
                "  MOV = zeros(1, 11);\n"
                "  MOV(5) = 0.1;\n"
                "  MOV(7) = 0.2;\n"
                "function y = helper(x)\n"
                "  y = x;\n"
            )
            (src / "MOV" / "PQavgMOVB.m").write_text(orig_avg, encoding="utf-8")

            mod_src, mod_shims = fuzz_driver.stage_modulation_contaminated_source(src, root / "out")
            patched = (mod_src / "MOV" / "PQavgMOVB.m").read_text(encoding="utf-8")

            # Original source must remain untouched.
            self.assertEqual((src / "MOV" / "PQavgMOVB.m").read_text(encoding="utf-8"), orig_avg)

            # Patched file injects persistent modulation-only leak on index 7, before helper subfunction.
            self.assertIn("persistent leaked_mod_accumulator leaked_mod_toggle;", patched)
            self.assertIn("MOV(7) = MOV(7) + leaked_mod_accumulator;", patched)
            self.assertNotIn("MOV(5) = MOV(5) +", patched)
            self.assertLess(
                patched.index("MOV(7) = MOV(7) + leaked_mod_accumulator;"),
                patched.index("function y = helper(x)"),
            )
            self.assertTrue((mod_shims / "wavread.m").is_file())
            self.assertTrue((mod_shims / "PQModPatt.m").is_symlink())
            self.assertTrue((mod_shims / "PQSpreadCB.m").is_symlink())


class SubnormalProbeTests(unittest.TestCase):
    def test_probe_labels_normal_values_and_rejects_a_finite_score_unlike_silence(self):
        rows = fuzz_driver.run_subnormal_probe()["rows"]
        self.assertEqual(
            {row["value"]: row["kind"] for row in rows if "value" in row},
            {
                5e-324: "uniform_subnormal",
                1e-310: "uniform_subnormal",
                -5e-324: "uniform_subnormal",
                2.2250738585072014e-308: "uniform_tiny_normal",
                1e-16: "uniform_tiny_normal",
            },
        )
        real = torch2fmodel.two_f_model

        def shifted(test, ref, **kwargs):
            # A planted mistake: any nonzero tiny sample changes a still-finite score.
            tiny = any(((x != 0) & (x.abs() < 1e-15)).any() for x in (test, ref))
            return real(test, ref, **kwargs) - float(tiny)

        with patch.object(torch2fmodel, "two_f_model", shifted):
            with self.assertRaisesRegex(AssertionError, "silent-input score"):
                fuzz_driver.run_subnormal_probe()


if __name__ == "__main__":
    unittest.main()
