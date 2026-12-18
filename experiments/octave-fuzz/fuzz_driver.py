"""Persistent Octave + Hypothesis differential fuzz driver for torch2fmodel vs McGill v1r0.

Designed to run off PR CI on Linux CPU containers (e.g. Modal ubuntu:24.04 with
GNU Octave 8.4.0, ffmpeg 6.1.1, PyTorch CPU, and Hypothesis).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import wave

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mcgill import (
    MCGILL_SHA256,
    WORKER_SCRIPT,
    ensure_mcgill_archive,
    fresh_eval_pair,
    stage_contaminated_source,
    stage_mcgill,
)
from protocol import (
    DROPPED_WARNING_IDS,
    PROVEN_WARNING_IDS,
    PersistentOctaveWorker,
    StateLeakageError,
    WorkerEvalError,
    build_octave_command,
    check_order_permutation_invariance,
    float64_to_hex,
)

# Historical tolerances aligned with experiments/mono/verify.py.
TOL_ADBB = 1e-9
TOL_MOD1 = 1e-8
TOL_SCORE = 4e-8
SAMPLE_RATE = 48000


def write_pcm16_wav(path: Path, samples_i16) -> Path:
    """Write a [channels, time] int16 array to a 48 kHz PCM16 WAV file."""
    import numpy as np

    arr = np.asarray(samples_i16, dtype=np.int16)
    if arr.ndim != 2 or arr.shape[0] not in (1, 2):
        raise ValueError(f"Expected [1 or 2, time] int16 array, got shape {arr.shape}")
    channels = int(arr.shape[0])
    # Interleave [time, channels] little-endian int16.
    interleaved = np.ascontiguousarray(arr.T, dtype="<i2").tobytes()
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(interleaved)
    return path


def pcm_sha256(samples_i16) -> str:
    import numpy as np

    arr = np.ascontiguousarray(np.asarray(samples_i16, dtype="<i2"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def collect_environment_versions() -> dict:
    import hypothesis
    import numpy as np
    import torch

    def first_line(cmd: list[str]) -> str:
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15)
            return out.splitlines()[0].strip() if out.splitlines() else ""
        except Exception as exc:
            return f"unavailable ({exc})"

    return {
        "python": sys.version.split()[0],
        "octave": first_line(["octave-cli", "--version"]),
        "ffmpeg": first_line(["ffmpeg", "-version"]),
        "torch": torch.__version__,
        "hypothesis": hypothesis.__version__,
        "numpy": np.__version__,
        "mcgill_archive_sha256": MCGILL_SHA256,
    }


def make_sine_i16(channels: int, length: int, freq_hz: float, amp: int, phase: float = 0.0):
    import numpy as np

    t = np.arange(length, dtype=np.float64) / SAMPLE_RATE
    wave_1d = np.rint(amp * np.sin(2.0 * math.pi * freq_hz * t + phase))
    wave_1d = np.clip(wave_1d, -32768, 32767).astype(np.int16)
    if channels == 1:
        return wave_1d[None, :]
    wave_ch1 = np.rint(amp * np.cos(2.0 * math.pi * (freq_hz * 1.07) * t + phase))
    wave_ch1 = np.clip(wave_ch1, -32768, 32767).astype(np.int16)
    return np.stack([wave_1d, wave_ch1], axis=0)


# ---------------------------------------------------------------------------
# Stage 1: Empirical planted warning triggers on GNU Octave 8.4.0
# ---------------------------------------------------------------------------

WARNING_PROBE_OCTAVE = r"""
page_screen_output(0);
more off;

function probe_one(label, wid, expr)
  % 1. warning('off', wid): checks whether expr is already a hard error
  warning('off', wid);
  lastwarn('', '');
  off_status = 'NO_ERR';
  off_id = '';
  try
    eval(expr);
  catch err
    off_status = 'HARD_ERROR';
    off_id = err.identifier;
  end_try_catch

  % 2. warning('on', wid): checks whether expr emits a warning with id == wid
  warning('on', wid);
  lastwarn('', '');
  on_status = 'NO_WARN';
  on_id = '';
  try
    eval(expr);
    [lw_msg, lw_id] = lastwarn();
    if ~isempty(lw_id) || ~isempty(lw_msg)
      on_status = 'WARNED';
      on_id = lw_id;
    endif
  catch err
    on_status = 'HARD_ERROR';
    on_id = err.identifier;
  end_try_catch

  % 3. warning('error', wid): checks whether warning promotion turns it into an abort
  warning('error', wid);
  lastwarn('', '');
  err_status = 'NO_ABORT';
  err_id = '';
  try
    eval(expr);
  catch err
    err_status = 'ABORTED';
    err_id = err.identifier;
  end_try_catch

  warning('on', wid);
  printf('WARN_PROBE\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n', ...
         label, wid, off_status, off_id, on_status, on_id, err_status, err_id);
endfunction

probe_one('divide_1_by_0', 'Octave:divide-by-zero', 'x = 1 / 0;');
probe_one('divide_0_by_0', 'Octave:divide-by-zero', 'x = 0 / 0;');
probe_one('divide_elem_zero', 'Octave:divide-by-zero', 'x = 1 ./ [0, 1];');
probe_one('resize_grow_1d', 'Octave:invalid-resize', 'a = [1, 2]; a(5) = 3;');
probe_one('resize_linear_2d_oob', 'Octave:invalid-resize', 'a = zeros(2, 2); a(6) = 1;');
probe_one('resize_builtin_neg', 'Octave:invalid-resize', 'a = resize([1, 2], -1);');
probe_one('zeros_neg_1', 'Octave:neg-dim-as-zero', 'x = zeros(-1);');
probe_one('ones_neg_2_3', 'Octave:neg-dim-as-zero', 'x = ones(-2, 3);');
"""


def run_planted_warning_probe(source: Path, shims: Path, tmp_dir: Path) -> dict:
    probe_script = tmp_dir / "probe_warnings.m"
    probe_script.write_text(WARNING_PROBE_OCTAVE, encoding="utf-8")
    proc = subprocess.run(
        ["octave-cli", "--quiet", "--no-gui", "--norc", str(probe_script)],
        cwd=str(source),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Warning probe failed (rc={proc.returncode}): {proc.stderr[-2000:]}")

    rows = []
    by_id: dict[str, list[dict]] = {}
    for line in proc.stdout.splitlines():
        if not line.startswith("WARN_PROBE\t"):
            continue
        parts = line.split("\t")
        if len(parts) != 9:
            raise ValueError(f"Unexpected WARN_PROBE line: {line!r}")
        _, label, wid, off_st, off_id, on_st, on_id, err_st, err_id = parts
        row = {
            "label": label,
            "warning_id": wid,
            "under_off": {"status": off_st, "id": off_id},
            "under_on": {"status": on_st, "id": on_id},
            "under_error": {"status": err_st, "id": err_id},
            "proven_promotable_warning": (
                off_st == "NO_ERR"
                and on_st == "WARNED"
                and on_id == wid
                and err_st == "ABORTED"
                and err_id == wid
            ),
        }
        rows.append(row)
        by_id.setdefault(wid, []).append(row)

    observed_proven = sorted(
        wid for wid, items in by_id.items() if any(item["proven_promotable_warning"] for item in items)
    )
    if tuple(observed_proven) != PROVEN_WARNING_IDS:
        raise AssertionError(
            f"Empirically proven warning IDs {observed_proven} differ from configured "
            f"PROVEN_WARNING_IDS {list(PROVEN_WARNING_IDS)}"
        )

    # Confirm zero false positives on normal tones and silence in the persistent worker.
    tone_ref = write_pcm16_wav(tmp_dir / "warn_tone_ref.wav", make_sine_i16(1, 4096, 1000.0, 12000))
    tone_test = write_pcm16_wav(tmp_dir / "warn_tone_test.wav", make_sine_i16(1, 4096, 1000.0, 11000))
    import numpy as np

    sil_ref = write_pcm16_wav(tmp_dir / "warn_sil_ref.wav", np.zeros((1, 4096), dtype=np.int16))
    sil_test = write_pcm16_wav(tmp_dir / "warn_sil_test.wav", np.zeros((1, 4096), dtype=np.int16))

    cmd = build_octave_command(WORKER_SCRIPT, shims)
    with PersistentOctaveWorker(cmd, cwd=source) as worker:
        r_tone = worker.eval_pair(tone_ref, tone_test)
        r_sil = worker.eval_pair(sil_ref, sil_test)
        restarts = worker.restart_count

    if restarts != 0:
        raise AssertionError(f"Unexpected worker restart during warning baseline check: {restarts}")

    return {
        "proven_warning_ids": list(PROVEN_WARNING_IDS),
        "dropped_warning_ids": list(DROPPED_WARNING_IDS),
        "probes": rows,
        "baseline_zero_false_positives": {
            "tone_adb_hex": r_tone.adb_hex,
            "tone_mod_hex": r_tone.mod_hex,
            "silence_adb_hex": r_sil.adb_hex,
            "silence_mod_hex": r_sil.mod_hex,
            "restarts": restarts,
        },
    }


# ---------------------------------------------------------------------------
# Stage 2: State-leakage gate + planted state-contamination control
# ---------------------------------------------------------------------------

def build_state_leakage_pairs(tmp_dir: Path) -> list[tuple[str, Path, Path]]:
    import numpy as np

    rng = np.random.default_rng(12345)
    specs = [
        ("mono_silence_4096", np.zeros((1, 4096), dtype=np.int16), np.zeros((1, 4096), dtype=np.int16)),
        ("mono_1khz_gain", make_sine_i16(1, 4096, 1000.0, 16000), make_sine_i16(1, 4096, 1000.0, 12000)),
        ("mono_440hz_phase", make_sine_i16(1, 4096, 440.0, 20000, 0.0), make_sine_i16(1, 4096, 440.0, 20000, 0.4)),
        ("stereo_broadband_4096", rng.integers(-12000, 12000, size=(2, 4096), dtype=np.int16),
         rng.integers(-12000, 12000, size=(2, 4096), dtype=np.int16)),
        ("mono_impulse_201", np.eye(1, 4096, 1024, dtype=np.int16) * 201,
         np.eye(1, 4096, 1024, dtype=np.int16) * 20000),
        ("stereo_unequal_ch", np.stack([np.zeros(4096, dtype=np.int16), make_sine_i16(1, 4096, 1500.0, 25000)[0]]),
         np.stack([np.zeros(4096, dtype=np.int16), make_sine_i16(1, 4096, 1500.0, 18000)[0]])),
        ("mono_short_2048", make_sine_i16(1, 2048, 800.0, 15000), make_sine_i16(1, 2048, 800.0, 9000)),
        ("stereo_8192_noisy", make_sine_i16(2, 8192, 600.0, 14000),
         np.clip(make_sine_i16(2, 8192, 600.0, 14000).astype(np.int32)
                 + rng.integers(-3000, 3000, size=(2, 8192)), -32768, 32767).astype(np.int16)),
        ("mono_dc_offset", np.full((1, 4096), 5000, dtype=np.int16), np.full((1, 4096), -5000, dtype=np.int16)),
        ("stereo_clipped_sq", np.where(make_sine_i16(2, 4096, 300.0, 30000) >= 0, 30000, -30000).astype(np.int16),
         make_sine_i16(2, 4096, 300.0, 10000)),
    ]
    pairs = []
    for label, ref, test in specs:
        ref_path = write_pcm16_wav(tmp_dir / f"leak_{label}_ref.wav", ref)
        test_path = write_pcm16_wav(tmp_dir / f"leak_{label}_test.wav", test)
        pairs.append((label, ref_path, test_path))
    return pairs


def run_state_leakage_gate(source: Path, shims: Path, tmp_dir: Path) -> dict:
    pairs = build_state_leakage_pairs(tmp_dir)
    clean_cmd = build_octave_command(WORKER_SCRIPT, shims)

    # Measure fresh-process runtime vs persistent-worker runtime on the 10 pairs.
    t_fresh_start = time.perf_counter()
    fresh_cache = {}
    for label, ref_wav, test_wav in pairs:
        fresh_cache[label] = fresh_eval_pair(source, shims, ref_wav, test_wav)
    fresh_seconds = time.perf_counter() - t_fresh_start

    def cached_fresh(ref_wav: Path, test_wav: Path):
        for label, r, t in pairs:
            if r == ref_wav and t == test_wav:
                return fresh_cache[label]
        return fresh_eval_pair(source, shims, ref_wav, test_wav)

    t_persist_start = time.perf_counter()
    with PersistentOctaveWorker(clean_cmd, cwd=source) as worker:
        clean_report = check_order_permutation_invariance(worker, cached_fresh, pairs)
        persist_two_pass_seconds = time.perf_counter() - t_persist_start

        # Verify automatic restart-on-error recovery (mono ref vs stereo test).
        restarts_before = worker.restart_count
        bad_err_caught = None
        try:
            worker.eval_pair(pairs[1][1], pairs[3][2])
        except WorkerEvalError as exc:
            bad_err_caught = {"error_id": exc.error_id, "message": exc.worker_message}
        if bad_err_caught is None:
            raise AssertionError("Expected WorkerEvalError on mismatched-channel pair")
        if worker.restart_count != restarts_before + 1:
            raise AssertionError(
                f"Expected worker restart after error (before={restarts_before}, after={worker.restart_count})"
            )
        recovered = worker.eval_pair(pairs[1][1], pairs[1][2])
        expected = fresh_cache[pairs[1][0]]
        if (recovered.adb_hex, recovered.mod_hex) != (expected.adb_hex, expected.mod_hex):
            raise AssertionError("Post-restart recovery did not match fresh reference bit-exactly")
        stderr_peak = worker.stderr_bytes_peak

    # Planted state-contamination negative control:
    # 1. Full gate (fresh + forward + reverse) MUST fail with StateLeakageError.
    # 2. Pure forward-vs-reverse permutation (without fresh replay) MUST also fail.
    contaminated_source, contaminated_shims = stage_contaminated_source(source, tmp_dir)
    contaminated_cmd = build_octave_command(WORKER_SCRIPT, contaminated_shims)

    gate_caught_witness = None
    with PersistentOctaveWorker(contaminated_cmd, cwd=contaminated_source) as leaky_worker:
        try:
            check_order_permutation_invariance(
                leaky_worker,
                lambda r, t: fresh_eval_pair(contaminated_source, contaminated_shims, r, t),
                pairs[:4],
            )
        except StateLeakageError as exc:
            gate_caught_witness = exc.witness
    if gate_caught_witness is None:
        raise AssertionError("State-leakage gate FAILED to catch planted persistent-variable leak!")

    reverse_only_witness = None
    with PersistentOctaveWorker(contaminated_cmd, cwd=contaminated_source) as leaky_worker:
        fwd = {label: leaky_worker.eval_pair(r, t) for label, r, t in pairs[:4]}
        for label, r, t in reversed(pairs[:4]):
            rev = leaky_worker.eval_pair(r, t)
            if (rev.adb_hex, rev.mod_hex) != (fwd[label].adb_hex, fwd[label].mod_hex):
                reverse_only_witness = {
                    "phase": "reverse_vs_forward_only",
                    "label": label,
                    "forward_adb_hex": fwd[label].adb_hex,
                    "reverse_adb_hex": rev.adb_hex,
                    "adb_abs_diff": abs(rev.adb - fwd[label].adb),
                }
                break
    if reverse_only_witness is None:
        raise AssertionError("Reverse-order permutation check FAILED to catch planted persistent leak!")

    persist_single_pass_est = persist_two_pass_seconds / 2.0
    return {
        "clean_worker": {
            **clean_report,
            "fresh_10_cases_seconds": round(fresh_seconds, 3),
            "persistent_20_calls_seconds": round(persist_two_pass_seconds, 3),
            "estimated_speedup_vs_fresh": round(fresh_seconds / max(persist_single_pass_est, 1e-9), 2),
            "stderr_bytes_peak": stderr_peak,
        },
        "error_recovery": {
            "injected_error": bad_err_caught,
            "restarted_automatically": True,
            "post_restart_bit_exact": True,
        },
        "planted_contamination_control": {
            "caught_by_full_gate": True,
            "full_gate_witness": gate_caught_witness,
            "caught_by_reverse_permutation": True,
            "reverse_permutation_witness": reverse_only_witness,
        },
    }


# ---------------------------------------------------------------------------
# Stage 3: Planted-divergence controls (ADBB bias & detection exponent)
# ---------------------------------------------------------------------------

def run_planted_divergence_controls(worker: PersistentOctaveWorker, tmp_dir: Path) -> dict:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
    import numpy as np
    import torch
    from torch2fmodel.detection import mcgill_detection
    from torch2fmodel.excitation import _cpu_pow
    from torch2fmodel.waveform import features as waveform_features

    # Control 1: +0.05 bias on nonzero ADBB in the waveform differential harness.
    c1_calls = 0
    c1_last_failure = {}
    c1_t0 = time.perf_counter()
    c1_caught = False

    @settings(
        max_examples=40,
        deadline=None,
        database=None,
        suppress_health_check=[HealthCheck.too_slow],
        derandomize=True,
    )
    @given(
        channels=st.sampled_from([1, 2]),
        length=st.sampled_from([2048, 3072, 4096]),
        freq=st.sampled_from([200, 440, 1000, 3000]),
        amp=st.sampled_from([500, 4000, 16000]),
        noise_scale=st.sampled_from([0, 200, 2000, 8000]),
    )
    def check_adbb_bias(channels, length, freq, amp, noise_scale):
        nonlocal c1_calls, c1_last_failure
        c1_calls += 1
        ref = make_sine_i16(channels, length, float(freq), int(amp))
        if noise_scale == 0:
            test = ref.copy()
        else:
            rng = np.random.default_rng(77 + freq + amp)
            noise = rng.integers(-noise_scale, noise_scale + 1, size=ref.shape)
            test = np.clip(ref.astype(np.int32) + noise, -32768, 32767).astype(np.int16)

        ref_wav = write_pcm16_wav(tmp_dir / "ctrl1_ref.wav", ref)
        test_wav = write_pcm16_wav(tmp_dir / "ctrl1_test.wav", test)
        mcgill = worker.eval_pair(ref_wav, test_wav)
        with torch.inference_mode():
            feats = waveform_features(torch.from_numpy(ref), torch.from_numpy(test))
        buggy_adb = feats.adb_b.item() + (0.05 if feats.adb_b.item() > 0.0 else 0.0)
        diff = abs(buggy_adb - mcgill.adb)
        if diff > TOL_ADBB:
            c1_last_failure = {
                "channels": channels,
                "length": length,
                "freq_hz": freq,
                "amp": amp,
                "noise_scale": noise_scale,
                "mcgill_adb": mcgill.adb,
                "buggy_adb": buggy_adb,
                "abs_diff": diff,
            }
            raise AssertionError(f"Planted ADBB bias caught: {buggy_adb} vs {mcgill.adb}")

    try:
        check_adbb_bias()
    except AssertionError:
        c1_caught = True
    c1_wall = time.perf_counter() - c1_t0
    if not c1_caught:
        raise AssertionError("Hypothesis FAILED to catch planted +0.05 ADBB bias control")

    # Control 2: planted detection exponent bM = 4 instead of 6 when test >= ref.
    def buggy_detection_exponent(reference: torch.Tensor, test: torch.Tensor) -> torch.Tensor:
        ref_db = 10 * torch.log10(reference)
        test_db = 10 * torch.log10(test)
        signed_db = ref_db - test_db
        ref_louder = signed_db > 0
        level = torch.where(ref_louder, 0.3 * ref_db + 0.7 * test_db, test_db)
        positive = level > 0
        x = torch.where(positive, level, 1.0)
        poly = 0.0550197 + x * (-0.00102438 + x * (5.05622e-6 + x * 9.01033e-11))
        sensitivity = torch.where(
            positive,
            5.95072 * _cpu_pow(6.39468 / x, 1.71332) + (-0.198719) + x * poly,
            1e30,
        )
        # PLANTED BUG: always use exponent 4 instead of torch.where(ref_louder, 4, 6).
        probability = 1 - _cpu_pow(0.5, _cpu_pow(signed_db / sensitivity, 4))
        return probability

    c2_calls = 0
    c2_last_failure = {}
    c2_t0 = time.perf_counter()
    c2_caught = False

    @settings(max_examples=100, deadline=None, database=None, derandomize=True)
    @given(
        ref_v=st.sampled_from([0.5, 1.0, 5.0, 50.0, 500.0]),
        ratio=st.sampled_from([0.5, 1.0, 1.5, 2.0, 4.0, 10.0]),
    )
    def check_detection_exponent(ref_v, ratio):
        nonlocal c2_calls, c2_last_failure
        c2_calls += 1
        ref_t = torch.full((1, 109), float(ref_v), dtype=torch.float64)
        test_t = torch.full((1, 109), float(ref_v * ratio), dtype=torch.float64)
        good_p = mcgill_detection(ref_t, test_t).probability[0, 0].item()
        bad_p = buggy_detection_exponent(ref_t, test_t)[0, 0].item()
        diff = abs(bad_p - good_p)
        if diff > 1e-12:
            c2_last_failure = {
                "ref_v": ref_v,
                "ratio": ratio,
                "test_v": ref_v * ratio,
                "good_p": good_p,
                "bad_p": bad_p,
                "abs_diff": diff,
            }
            raise AssertionError(f"Planted detection exponent bug caught: {bad_p} vs {good_p}")

    try:
        check_detection_exponent()
    except AssertionError:
        c2_caught = True
    c2_wall = time.perf_counter() - c2_t0
    if not c2_caught:
        raise AssertionError("Hypothesis FAILED to catch planted detection-exponent control")

    return {
        "adbb_bias_control": {
            "caught_and_shrunk": c1_caught,
            "calls": c1_calls,
            "wall_seconds": round(c1_wall, 3),
            "shrunk_witness": c1_last_failure,
        },
        "detection_exponent_control": {
            "caught_and_shrunk": c2_caught,
            "calls": c2_calls,
            "wall_seconds": round(c2_wall, 3),
            "shrunk_witness": c2_last_failure,
        },
    }


# ---------------------------------------------------------------------------
# Stage 4: Targeted adversarial edge suite + 200-example Hypothesis bug-hunt
# ---------------------------------------------------------------------------

def evaluate_both_engines(
    worker: PersistentOctaveWorker,
    tmp_dir: Path,
    ref_i16,
    test_i16,
    tag: str,
) -> dict:
    import torch
    from torch2fmodel.batch import features_batch, score_batch
    from torch2fmodel.waveform import features as waveform_features, score as waveform_score

    ref_wav = write_pcm16_wav(tmp_dir / f"{tag}_ref.wav", ref_i16)
    test_wav = write_pcm16_wav(tmp_dir / f"{tag}_test.wav", test_i16)
    mcgill = worker.eval_pair(ref_wav, test_wav)

    ref_t = torch.from_numpy(ref_i16)
    test_t = torch.from_numpy(test_i16)
    with torch.inference_mode():
        s_feat = waveform_features(ref_t, test_t)
        s_score = waveform_score(ref_t, test_t)
        b_feat = features_batch(ref_t[None], test_t[None])
        b_score = score_batch(ref_t[None], test_t[None])

    s_mod = s_feat.avg_mod_diff_1b.item()
    s_adb = s_feat.adb_b.item()
    s_raw = s_score.raw.item()
    s_clip = s_score.clipped.item()

    b_mod = b_feat.avg_mod_diff_1b[0].item()
    b_adb = b_feat.adb_b[0].item()
    b_raw = b_score.raw[0].item()
    b_clip = b_score.clipped[0].item()

    adb_diff = abs(s_adb - mcgill.adb)
    mod_diff = abs(s_mod - mcgill.avg_mod_diff_1b)
    raw_diff = abs(s_raw - mcgill.raw_score)
    clip_diff = abs(s_clip - mcgill.clipped_score)
    sb_diff = max(abs(s_adb - b_adb), abs(s_mod - b_mod), abs(s_raw - b_raw), abs(s_clip - b_clip))

    all_finite = all(
        math.isfinite(v)
        for v in (mcgill.adb, mcgill.avg_mod_diff_1b, s_adb, s_mod, s_raw, s_clip, b_adb, b_mod, b_raw, b_clip)
    )
    bit_exact = (
        float64_to_hex(s_adb) == mcgill.adb_hex
        and float64_to_hex(s_mod) == mcgill.mod_hex
    )
    within_budget = (
        all_finite
        and adb_diff <= TOL_ADBB
        and mod_diff <= TOL_MOD1
        and raw_diff <= TOL_SCORE
        and clip_diff <= TOL_SCORE
        and sb_diff <= 1e-12
    )
    return {
        "within_budget": within_budget,
        "bit_exact": bit_exact,
        "all_finite": all_finite,
        "adb_diff": adb_diff,
        "mod_diff": mod_diff,
        "raw_diff": raw_diff,
        "clip_diff": clip_diff,
        "scalar_vs_batch_diff": sb_diff,
        "mcgill_adb": mcgill.adb,
        "mcgill_mod": mcgill.avg_mod_diff_1b,
        "mcgill_adb_hex": mcgill.adb_hex,
        "mcgill_mod_hex": mcgill.mod_hex,
        "torch_adb": s_adb,
        "torch_mod": s_mod,
        "torch_adb_hex": float64_to_hex(s_adb),
        "torch_mod_hex": float64_to_hex(s_mod),
        "batch_adb": b_adb,
        "batch_mod": b_mod,
    }


def run_subnormal_probe() -> dict:
    import torch
    import torch2fmodel

    subnormals = [5e-324, 1e-310, 2.2250738585072014e-308, -5e-324, 1e-16]
    rows = []
    with torch.inference_mode():
        for val in subnormals:
            ref = torch.full((1, 4096), val, dtype=torch.float64)
            test = torch.full((1, 4096), -val, dtype=torch.float64)
            score = torch2fmodel.two_f_model(test, ref, fs=SAMPLE_RATE, channel_dim=-2).item()
            if not math.isfinite(score):
                raise AssertionError(f"Non-finite two_f_model output on subnormal {val}: {score}")
            rows.append({"kind": "uniform_subnormal", "value": val, "score": score})

        # Mixed subnormal channel 0 + full-scale active tone channel 1 (past 24-frame warmup).
        t = torch.arange(26624, dtype=torch.float64) / SAMPLE_RATE
        tone = 0.5 * torch.sin(2.0 * math.pi * 1000.0 * t)
        ref_mix = torch.stack([torch.full_like(t, 5e-324), tone], dim=0)[None]
        test_mix = torch.stack([torch.full_like(t, -1e-310), 0.25 * tone], dim=0)[None]
        score_mix = torch2fmodel.two_f_model(test_mix, ref_mix, fs=SAMPLE_RATE, channel_dim=-2).item()
        if not math.isfinite(score_mix):
            raise AssertionError(f"Non-finite output on mixed subnormal/tone stereo: {score_mix}")
        rows.append({"kind": "mixed_subnormal_stereo_26624", "score": score_mix})

        # Subnormal ref vs active test, and active ref vs subnormal test.
        ref_sub = torch.full((1, 1, 4096), 5e-324, dtype=torch.float64)
        test_act = (0.5 * torch.sin(2.0 * math.pi * 1000.0 * t[:4096]))[None, None]
        s1 = torch2fmodel.two_f_model(test_act, ref_sub, fs=SAMPLE_RATE, channel_dim=-2).item()
        s2 = torch2fmodel.two_f_model(ref_sub, test_act, fs=SAMPLE_RATE, channel_dim=-2).item()
        if not (math.isfinite(s1) and math.isfinite(s2)):
            raise AssertionError(f"Non-finite asymmetric subnormal score: s1={s1}, s2={s2}")
        rows.append({"kind": "subnormal_ref_vs_active_test", "score": s1})
        rows.append({"kind": "active_ref_vs_subnormal_test", "score": s2})

    return {"cases": len(rows), "all_finite": True, "rows": rows}


def run_adversarial_edge_suite(worker: PersistentOctaveWorker, tmp_dir: Path) -> dict:
    import numpy as np

    cases: list[tuple[str, np.ndarray, np.ndarray]] = []
    # 1. Edge lengths & silence
    for n in (1, 2, 4, 5, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097):
        z = np.zeros((1, n), dtype=np.int16)
        cases.append((f"silence_len_{n}", z, z))

    # 2. Boundary threshold impulses (amp 1, 199, 200, 201, 32767, -32768)
    for amp in (1, 199, 200, 201, 32767, -32768):
        ref = np.zeros((1, 4096), dtype=np.int16)
        test = np.zeros((1, 4096), dtype=np.int16)
        ref[0, 1024] = amp
        test[0, 1024] = -amp if amp != -32768 else 32767
        cases.append((f"impulse_amp_{amp}", ref, test))

    # 3. DC offsets, Nyquist, clipped square, 1-sample 1-LSB diff
    for dc in (1, 200, 201, 32767, -32768):
        ref = np.full((1, 4096), dc, dtype=np.int16)
        test = np.full((1, 4096), max(-32768, min(32767, dc - 1 if dc > -32768 else dc + 1)), dtype=np.int16)
        cases.append((f"dc_{dc}", ref, test))

    nyq = np.tile(np.array([20000, -20000], dtype=np.int16), 2048)[None, :]
    cases.append(("nyquist_invert", nyq, (-nyq).astype(np.int16)))

    tone = make_sine_i16(1, 4096, 1000.0, 16000)
    one_lsb = tone.copy()
    one_lsb[0, 2048] = np.int16(int(one_lsb[0, 2048]) + 1)
    cases.append(("one_sample_one_lsb", tone, one_lsb))

    # 4. Unequal-amplitude stereo (ch0 silent, ch0=1 vs ch1=32767, ch0=199 vs ch1=201)
    cases.append((
        "stereo_ch0_silent_ch1_active",
        np.stack([np.zeros(4096, dtype=np.int16), make_sine_i16(1, 4096, 1000.0, 20000)[0]]),
        np.stack([np.zeros(4096, dtype=np.int16), make_sine_i16(1, 4096, 1000.0, 10000)[0]]),
    ))
    cases.append((
        "stereo_amp_1_vs_32767",
        np.stack([make_sine_i16(1, 4096, 440.0, 1)[0], make_sine_i16(1, 4096, 1000.0, 32767)[0]]),
        np.stack([make_sine_i16(1, 4096, 440.0, 1)[0], make_sine_i16(1, 4096, 1000.0, 16000)[0]]),
    ))
    ref_straddle = np.zeros((2, 4096), dtype=np.int16)
    ref_straddle[0, 500] = 199
    ref_straddle[1, 2048] = 201
    test_straddle = ref_straddle.copy()
    test_straddle[1, 2048] = 10000
    cases.append(("stereo_threshold_199_vs_201", ref_straddle, test_straddle))

    # 5. Extreme dynamic range & multi-tone transient past 24-frame warmup (26624 samples)
    t_long = np.arange(26624, dtype=np.float64) / SAMPLE_RATE
    quiet_carrier = np.rint(2.0 * np.sin(2.0 * math.pi * 500.0 * t_long)).astype(np.int16)
    extreme_ref = quiet_carrier.copy()
    extreme_ref[500:520] = 32767
    extreme_ref[25000:25020] = -32768
    extreme_test = quiet_carrier.copy()
    extreme_test[500:520] = 24000
    extreme_test[25000:25020] = -24000
    cases.append(("extreme_dynamic_range_26624", extreme_ref[None, :], extreme_test[None, :]))

    multi_ref = np.rint(
        8000.0 * np.sin(2.0 * math.pi * 330.0 * t_long)
        + 6000.0 * np.sin(2.0 * math.pi * 1320.0 * t_long)
        + 4000.0 * np.sin(2.0 * math.pi * 4400.0 * t_long)
    ).astype(np.int16)
    multi_ref[8000:12000] = 0
    multi_test = np.rint(
        8000.0 * np.sin(2.0 * math.pi * 330.0 * t_long + 0.15)
        + 4500.0 * np.sin(2.0 * math.pi * 1320.0 * t_long)
        + 2000.0 * np.sin(2.0 * math.pi * 4400.0 * t_long)
    ).astype(np.int16)
    multi_test[8000:12000] = 0
    cases.append(("multi_tone_transient_26624", multi_ref[None, :], multi_test[None, :]))

    # Unequal-amplitude stereo past 24-frame warmup so both ADBB and AvgModDiff1B are active.
    stereo_long_ref = np.stack([
        make_sine_i16(1, 26624, 440.0, 10)[0],
        multi_ref,
    ])
    stereo_long_test = np.stack([
        make_sine_i16(1, 26624, 440.0, 10)[0],
        multi_test,
    ])
    cases.append(("stereo_unequal_26624", stereo_long_ref, stereo_long_test))

    max_adb = max_mod = max_raw = max_clip = max_sb = 0.0
    bit_exact_count = 0
    active_mod_count = 0
    divergences = []
    for label, ref, test in cases:
        res = evaluate_both_engines(worker, tmp_dir, ref, test, f"adv_{label}")
        max_adb = max(max_adb, res["adb_diff"])
        max_mod = max(max_mod, res["mod_diff"])
        max_raw = max(max_raw, res["raw_diff"])
        max_clip = max(max_clip, res["clip_diff"])
        max_sb = max(max_sb, res["scalar_vs_batch_diff"])
        if res["bit_exact"]:
            bit_exact_count += 1
        if res["mcgill_mod"] != 0.0:
            active_mod_count += 1
        if not res["within_budget"]:
            divergences.append({
                "label": label,
                "channels": int(ref.shape[0]),
                "length": int(ref.shape[1]),
                "ref_pcm_sha256": pcm_sha256(ref),
                "test_pcm_sha256": pcm_sha256(test),
                **res,
            })

    return {
        "cases": len(cases),
        "bit_exact": bit_exact_count,
        "active_modulation_cases": active_mod_count,
        "max_adb_diff": max_adb,
        "max_mod_diff": max_mod,
        "max_raw_diff": max_raw,
        "max_clip_diff": max_clip,
        "max_scalar_vs_batch_diff": max_sb,
        "divergences": divergences,
    }


def synthesize_signal(spec: dict) -> "np.ndarray":
    """Deterministically materialize a Hypothesis waveform spec into [channels, time] int16."""
    import numpy as np

    channels = int(spec["channels"])
    length = int(spec["length"])
    family = spec["family"]
    seed = int(spec["seed"])
    amp = int(spec["amp"])
    freq = float(spec["freq"])
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64) / SAMPLE_RATE

    def make_channel(ch_idx: int, ch_amp: int, ch_freq: float) -> np.ndarray:
        if family == "silence":
            if ch_amp == 0:
                return np.zeros(length, dtype=np.int16)
            return rng.integers(-1, 2, size=length, dtype=np.int16)
        if family == "tone":
            phase = 0.37 * ch_idx
            sig = np.rint(ch_amp * np.sin(2.0 * math.pi * ch_freq * t + phase))
            return np.clip(sig, -32768, 32767).astype(np.int16)
        if family == "impulse":
            out = np.zeros(length, dtype=np.int16)
            n_imp = min(length, 1 + (seed + ch_idx) % 5)
            positions = rng.integers(0, length, size=n_imp)
            signs = rng.choice(np.array([-1, 1]), size=n_imp)
            for pos, sgn in zip(positions, signs):
                val = int(sgn) * ch_amp
                out[int(pos)] = np.int16(max(-32768, min(32767, val)))
            return out
        if family == "multi_tone_transient":
            f2 = min(22000.0, ch_freq * 2.31)
            f3 = min(23000.0, ch_freq * 4.13)
            raw = (
                0.5 * ch_amp * np.sin(2.0 * math.pi * ch_freq * t + 0.2 * ch_idx)
                + 0.3 * ch_amp * np.sin(2.0 * math.pi * f2 * t + 1.1)
                + 0.2 * ch_amp * np.sin(2.0 * math.pi * f3 * t + 2.3)
            )
            # Carve an abrupt silence/burst transient envelope.
            if length >= 16:
                a = length // 5
                b = (2 * length) // 5
                raw[a:b] = 0.0
            return np.clip(np.rint(raw), -32768, 32767).astype(np.int16)
        if family == "extreme_dynamic_range":
            quiet = np.rint(min(4, max(1, ch_amp // 4000)) * np.sin(2.0 * math.pi * ch_freq * t))
            out = np.clip(quiet, -32768, 32767).astype(np.int16)
            spike_len = min(length, 16)
            start = min(length - spike_len, (seed * 97 + ch_idx * 503) % max(1, length))
            out[start : start + spike_len] = np.int16(-32768 if (seed + ch_idx) % 2 else 32767)
            return out
        if family == "broadband":
            lo = max(-32768, -ch_amp)
            hi = min(32767, ch_amp)
            if lo >= hi:
                return np.zeros(length, dtype=np.int16)
            return rng.integers(lo, hi + 1, size=length, dtype=np.int16)
        raise ValueError(f"Unknown waveform family: {family}")

    if family == "unequal_stereo":
        ch0_amp = int(spec["ch0_amp"])
        ch1_amp = int(spec["ch1_amp"])
        # Mix quiet/silent channel 0 with louder channel 1 using tone/transient.
        c0 = np.clip(np.rint(ch0_amp * np.sin(2.0 * math.pi * freq * t)), -32768, 32767).astype(np.int16)
        if channels == 1:
            return c0[None, :]
        c1 = np.clip(
            np.rint(
                0.7 * ch1_amp * np.sin(2.0 * math.pi * min(20000.0, freq * 1.5) * t + 0.5)
                + 0.3 * ch1_amp * np.cos(2.0 * math.pi * min(22000.0, freq * 3.1) * t)
            ),
            -32768,
            32767,
        ).astype(np.int16)
        return np.stack([c0, c1], axis=0)

    return np.stack([make_channel(c, amp, freq * (1.0 + 0.09 * c)) for c in range(channels)], axis=0)


def apply_distortion(ref_i16, spec: dict) -> "np.ndarray":
    import numpy as np

    mode = spec["distortion"]
    rng = np.random.default_rng(int(spec["seed"]) + 99991)
    if mode == "identical":
        return ref_i16.copy()
    if mode == "additive_noise":
        scale = int(spec["noise_scale"])
        noise = rng.integers(-scale, scale + 1, size=ref_i16.shape)
        return np.clip(ref_i16.astype(np.int32) + noise, -32768, 32767).astype(np.int16)
    if mode == "gain_scale":
        gain = float(spec["gain"])
        return np.clip(np.rint(ref_i16.astype(np.float64) * gain), -32768, 32767).astype(np.int16)
    if mode == "polarity_invert":
        return np.clip(-ref_i16.astype(np.int32), -32768, 32767).astype(np.int16)
    if mode == "channel_swap":
        if ref_i16.shape[0] == 2:
            return ref_i16[::-1, :].copy()
        return np.clip(ref_i16.astype(np.int32) + 1, -32768, 32767).astype(np.int16)
    if mode == "sample_shift":
        shift = min(ref_i16.shape[1] - 1, int(spec["shift"]))
        if shift <= 0:
            return ref_i16.copy()
        return np.roll(ref_i16, shift, axis=1)
    if mode == "bit_crush":
        bits = int(spec["crush_shift"])
        return ((ref_i16.astype(np.int32) >> bits) << bits).astype(np.int16)
    if mode == "impulse_glitch":
        out = ref_i16.copy()
        pos = int(spec["seed"]) % ref_i16.shape[1]
        out[0, pos] = np.int16(32767 if out[0, pos] <= 0 else -32768)
        return out
    if mode == "independent":
        alt_spec = dict(spec, seed=int(spec["seed"]) + 424242, family="broadband", amp=min(32767, max(201, int(spec["amp"]))))
        return synthesize_signal(alt_spec)
    raise ValueError(f"Unknown distortion mode: {mode}")


def run_hypothesis_bug_hunt(
    worker: PersistentOctaveWorker,
    tmp_dir: Path,
    *,
    num_examples: int = 200,
    seed: int = 20260417,
    shrink: bool = True,
) -> dict:
    from hypothesis import HealthCheck, Phase, given, seed as hyp_seed, settings
    from hypothesis import strategies as st

    # Discrete, rich, bounded strategies covering edge lengths, short frames, and
    # post-24-frame-warmup clips (>= 26624) so both ADBB and AvgModDiff1B are heavily exercised.
    length_strategy = st.one_of(
        st.sampled_from([1, 2, 4, 5, 1023, 1024, 1025, 2047, 2048, 2049, 3072, 4095, 4096, 4097, 8192]),
        st.sampled_from([2048, 4096, 6144, 8192, 12288]),
        st.sampled_from([25600, 26624, 27648, 28672]),
    )
    spec_strategy = st.fixed_dictionaries({
        "channels": st.sampled_from([1, 2]),
        "length": length_strategy,
        "family": st.sampled_from([
            "silence",
            "tone",
            "impulse",
            "multi_tone_transient",
            "unequal_stereo",
            "extreme_dynamic_range",
            "broadband",
        ]),
        "seed": st.integers(min_value=0, max_value=10_000),
        "amp": st.sampled_from([0, 1, 10, 199, 200, 201, 500, 4000, 16000, 32767]),
        "ch0_amp": st.sampled_from([0, 1, 199, 200, 201, 2000]),
        "ch1_amp": st.sampled_from([201, 1000, 16000, 32767]),
        "freq": st.sampled_from([50, 200, 440, 1000, 2500, 6000, 12000, 23999]),
        "distortion": st.sampled_from([
            "identical",
            "additive_noise",
            "gain_scale",
            "polarity_invert",
            "channel_swap",
            "sample_shift",
            "bit_crush",
            "impulse_glitch",
            "independent",
        ]),
        "noise_scale": st.sampled_from([1, 50, 500, 4000, 16000]),
        "gain": st.sampled_from([0.0, 0.25, 0.75, 1.0, 1.5, 4.0]),
        "shift": st.sampled_from([1, 3, 16, 64]),
        "crush_shift": st.sampled_from([2, 6, 10]),
    })

    examples_run = 0
    bit_exact_count = 0
    active_mod_count = 0
    active_adb_count = 0
    post_warmup_count = 0
    family_counts: dict[str, int] = {}
    distortion_counts: dict[str, int] = {}
    max_adb = max_mod = max_raw = max_clip = max_sb = 0.0
    divergences: list[dict] = []
    restarts_start = worker.restart_count
    t0 = time.perf_counter()

    phases = (
        [Phase.explicit, Phase.reuse, Phase.generate, Phase.shrink]
        if shrink
        else [Phase.explicit, Phase.reuse, Phase.generate]
    )

    @hyp_seed(seed)
    @settings(
        max_examples=num_examples,
        deadline=None,
        database=None,
        phases=phases,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(spec=spec_strategy)
    def run_one(spec):
        nonlocal examples_run, bit_exact_count, active_mod_count, active_adb_count, post_warmup_count
        nonlocal max_adb, max_mod, max_raw, max_clip, max_sb
        examples_run += 1
        family_counts[spec["family"]] = family_counts.get(spec["family"], 0) + 1
        distortion_counts[spec["distortion"]] = distortion_counts.get(spec["distortion"], 0) + 1
        if spec["length"] >= 25600:
            post_warmup_count += 1

        ref = synthesize_signal(spec)
        test = apply_distortion(ref, spec)
        res = evaluate_both_engines(worker, tmp_dir, ref, test, "hunt")
        max_adb = max(max_adb, res["adb_diff"])
        max_mod = max(max_mod, res["mod_diff"])
        max_raw = max(max_raw, res["raw_diff"])
        max_clip = max(max_clip, res["clip_diff"])
        max_sb = max(max_sb, res["scalar_vs_batch_diff"])
        if res["bit_exact"]:
            bit_exact_count += 1
        if res["mcgill_mod"] != 0.0:
            active_mod_count += 1
        if res["mcgill_adb"] != 0.0:
            active_adb_count += 1
        if not res["within_budget"]:
            witness = {
                "example_index": examples_run,
                "spec": spec,
                "ref_pcm_sha256": pcm_sha256(ref),
                "test_pcm_sha256": pcm_sha256(test),
                **res,
            }
            divergences.append(witness)
            raise AssertionError(
                f"Differential divergence on example {examples_run}: "
                f"adb_diff={res['adb_diff']}, mod_diff={res['mod_diff']}, spec={spec}"
            )

    caught_failure = None
    try:
        run_one()
    except AssertionError as exc:
        caught_failure = str(exc)

    wall = time.perf_counter() - t0
    return {
        "requested_examples": num_examples,
        "executed_examples": examples_run,
        "seed": seed,
        "wall_seconds": round(wall, 3),
        "bit_exact": bit_exact_count,
        "post_warmup_examples": post_warmup_count,
        "active_adb_examples": active_adb_count,
        "active_mod_examples": active_mod_count,
        "family_counts": family_counts,
        "distortion_counts": distortion_counts,
        "max_adb_diff": max_adb,
        "max_mod_diff": max_mod,
        "max_raw_diff": max_raw,
        "max_clip_diff": max_clip,
        "max_scalar_vs_batch_diff": max_sb,
        "worker_restarts_during_hunt": worker.restart_count - restarts_start,
        "worker_stderr_bytes_peak": worker.stderr_bytes_peak,
        "caught_failure": caught_failure,
        "divergences": divergences,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer-dir", type=Path, default=None,
                        help="Directory containing torch2fmodel/ to prepend to sys.path")
    parser.add_argument("--scorer-commit", default="unknown",
                        help="Commit SHA of the tested torch2fmodel scorer for reporting")
    parser.add_argument("--mcgill-archive", type=Path, default=Path("/tmp/PQevalAudio-v1r0.tar.gz"),
                        help="Path to cached or downloaded PQevalAudio-v1r0.tar.gz")
    parser.add_argument("--mode", choices=("all", "warnings", "state-leakage", "planted-controls", "hunt"),
                        default="all")
    parser.add_argument("--examples", type=int, default=200, help="Hypothesis example count for bug-hunt")
    parser.add_argument("--seed", type=int, default=20260417, help="Hypothesis seed for bug-hunt")
    parser.add_argument("--no-shrink", action="store_true", help="Disable Hypothesis shrinking during bug-hunt")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write full JSON report")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    # Hypothesis 6.177 branch tracking inspects Path().absolute().parents[-1] when git is absent,
    # which raises IndexError if cwd is '/'. Ensure a non-root working directory.
    if Path.cwd() == Path("/"):
        os.chdir(tempfile.gettempdir())
    args = parse_args(argv)
    if args.scorer_dir is not None:
        sys.path.insert(0, str(args.scorer_dir.resolve()))

    import torch
    import torch2fmodel

    torch.set_num_threads(1)
    env = collect_environment_versions()
    env["scorer_commit"] = args.scorer_commit
    env["torch2fmodel_file"] = str(Path(torch2fmodel.__file__).resolve())

    report: dict = {"environment": env, "mode": args.mode}
    t_total = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="octave-fuzz-") as tmp:
        tmp_dir = Path(tmp)
        ensure_mcgill_archive(args.mcgill_archive)
        source, shims = stage_mcgill(args.mcgill_archive, tmp_dir / "mcgill")

        if args.mode in ("all", "warnings"):
            print("STAGE warnings: running planted warning triggers on GNU Octave...", flush=True)
            report["warnings"] = run_planted_warning_probe(source, shims, tmp_dir)
            print("STAGE_DONE warnings", json.dumps(report["warnings"]["proven_warning_ids"]), flush=True)

        if args.mode in ("all", "state-leakage"):
            print("STAGE state-leakage: running clean gate + planted contamination control...", flush=True)
            report["state_leakage"] = run_state_leakage_gate(source, shims, tmp_dir)
            print("STAGE_DONE state-leakage", json.dumps(report["state_leakage"]["clean_worker"]), flush=True)

        if args.mode in ("all", "planted-controls", "hunt"):
            cmd = build_octave_command(WORKER_SCRIPT, shims)
            with PersistentOctaveWorker(cmd, cwd=source) as worker:
                if args.mode in ("all", "planted-controls"):
                    print("STAGE planted-controls: running ADBB bias & detection-exponent controls...", flush=True)
                    report["planted_controls"] = run_planted_divergence_controls(worker, tmp_dir)
                    print("STAGE_DONE planted-controls", json.dumps(report["planted_controls"]), flush=True)

                if args.mode in ("all", "hunt"):
                    print("STAGE subnormals: probing float64 subnormals in torch2fmodel...", flush=True)
                    report["subnormals"] = run_subnormal_probe()
                    print("STAGE adversarial: running targeted edge-case suite...", flush=True)
                    report["adversarial"] = run_adversarial_edge_suite(worker, tmp_dir)
                    print(
                        "STAGE_DONE adversarial",
                        f"cases={report['adversarial']['cases']} "
                        f"bit_exact={report['adversarial']['bit_exact']} "
                        f"divergences={len(report['adversarial']['divergences'])}",
                        flush=True,
                    )
                    print(f"STAGE hunt: running {args.examples}-example Hypothesis differential sweep...", flush=True)
                    report["hunt"] = run_hypothesis_bug_hunt(
                        worker, tmp_dir, num_examples=args.examples, seed=args.seed, shrink=not args.no_shrink
                    )
                    print(
                        "STAGE_DONE hunt",
                        f"executed={report['hunt']['executed_examples']} "
                        f"bit_exact={report['hunt']['bit_exact']} "
                        f"max_adb={report['hunt']['max_adb_diff']} "
                        f"max_mod={report['hunt']['max_mod_diff']} "
                        f"divergences={len(report['hunt']['divergences'])}",
                        flush=True,
                    )

    report["total_wall_seconds"] = round(time.perf_counter() - t_total, 3)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(serialized + "\n", encoding="utf-8")
    print("FUZZ_REPORT_BEGIN", flush=True)
    print(serialized, flush=True)
    print("FUZZ_REPORT_END", flush=True)

    adv_div = len(report.get("adversarial", {}).get("divergences", []))
    hunt_div = len(report.get("hunt", {}).get("divergences", []))
    return 1 if (adv_div > 0 or hunt_div > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
