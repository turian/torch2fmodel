"""Observe installed end-to-end two_f_model directional derivatives, branch fingerprints, and VJP isolation without verdicts."""
import argparse
from array import array
from hashlib import sha256
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import struct
import sys
from unittest.mock import patch

import torch
import torch2fmodel as product
from torch2fmodel import batch as batch_mod
from torch2fmodel import two_f_model
from torch2fmodel.read_plan import mcgill_read_plan


def encode_f64(value: float) -> dict[str, object]:
    x = float(value)
    bits = f"{struct.unpack('>Q', struct.pack('>d', x))[0]:016x}"
    if math.isnan(x):
        return {"value": None, "bits": bits, "kind": "nan"}
    if math.isinf(x):
        return {"value": None, "bits": bits, "kind": "+inf" if x > 0 else "-inf"}
    return {"value": x, "bits": bits, "kind": "finite"}


def encode_f64_bits(value: float) -> str:
    return f"{struct.unpack('>Q', struct.pack('>d', float(value)))[0]:016x}"


def decode_f64_bits(bits_hex: str) -> float:
    if not isinstance(bits_hex, str) or len(bits_hex) != 16:
        raise ValueError(f"Expected 16-char hex IEEE-754 f64 bits, got {bits_hex!r}")
    return struct.unpack(">d", bytes.fromhex(bits_hex))[0]


def encode_f64le_bytes(tensor: torch.Tensor) -> bytes:
    flat = tensor.detach().cpu().to(torch.float64).reshape(-1)
    if flat.numel() == 0:
        return b""
    arr = array("d", flat.tolist())
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def decode_f64le_tensor(hex_str: str, shape: tuple[int, ...]) -> torch.Tensor:
    raw = bytes.fromhex(hex_str)
    expected = 8 * math.prod(shape)
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for shape {shape}, got {len(raw)}")
    if expected == 0:
        return torch.empty(shape, dtype=torch.float64)
    arr = array("d")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return torch.tensor(arr, dtype=torch.float64).reshape(shape)


def _min_margin(values: list[float]) -> float:
    if not values:
        return 1.0
    for v in values:
        if math.isnan(v):
            return float("nan")
    return min(values)


def _ternary_and_margin(
    diff: torch.Tensor, a: torch.Tensor, b: torch.Tensor | float
) -> tuple[str, float]:
    flat = diff.reshape(-1)
    if flat.numel() == 0:
        return "", 1.0
    if not torch.isfinite(flat).all():
        codes = torch.where(flat > 0, 49, torch.where(flat < 0, 48, 50)).to(torch.uint8)
        return bytes(codes.cpu().tolist()).decode("ascii"), float("nan")
    a_abs = a.abs().reshape(-1)
    if isinstance(b, torch.Tensor):
        b_abs = b.abs().reshape(-1)
        denom = torch.maximum(torch.ones_like(flat), torch.maximum(a_abs, b_abs))
    else:
        b_const = torch.full_like(flat, abs(float(b)))
        denom = torch.maximum(torch.ones_like(flat), torch.maximum(a_abs, b_const))
    margin = float((flat.abs() / denom).amin().item())
    codes = torch.where(flat > 0, 49, torch.where(flat < 0, 48, 50)).to(torch.uint8)
    return bytes(codes.cpu().tolist()).decode("ascii"), margin


def _trunc_db_and_margin(
    signed_db: torch.Tensor, trunc_db: torch.Tensor
) -> tuple[list[int], float]:
    flat_s = signed_db.reshape(-1)
    flat_t = trunc_db.reshape(-1)
    if flat_s.numel() == 0:
        return [], 1.0
    if not (torch.isfinite(flat_s).all() and torch.isfinite(flat_t).all()):
        return [0] * flat_s.numel(), float("nan")
    abs_s = flat_s.abs()
    frac = abs_s - torch.floor(abs_s)
    dist_ge1 = torch.minimum(frac, 1.0 - frac)
    dist = torch.where(abs_s < 1.0, 1.0 - abs_s, dist_ge1)
    denom = torch.maximum(torch.ones_like(abs_s), abs_s)
    margin = float((dist / denom).amin().item())
    ints = [int(v) for v in flat_t.to(torch.int64).cpu().tolist()]
    return ints, margin


def _evaluate_single(
    preds: torch.Tensor,
    target: torch.Tensor,
    *,
    channel_dim: int | None,
    chunk_frames: int,
    compute_grads: bool,
    compute_feature_grads: bool,
) -> dict[str, object]:
    x = preds.detach().clone()
    if compute_grads:
        x.requires_grad_(True)
    y = target.detach().clone()
    channels = 1 if channel_dim is None else int(x.size(channel_dim))

    with torch.no_grad():
        scaled = x.detach().reshape(-1).double() * 32768.0
        ste_clamped_indices = [
            int(idx) for idx in torch.nonzero(scaled > 32767.0, as_tuple=False).reshape(-1).tolist()
        ]
        ste_diff = (scaled - 32767.0).abs()
        ste_denom = torch.maximum(
            torch.ones_like(scaled),
            torch.maximum(scaled.abs(), torch.full_like(scaled, 32767.0)),
        )
        ste_margin = float((ste_diff / ste_denom).amin().item()) if scaled.numel() > 0 else 1.0

    temporal_calls = 0
    temporal_diffs: list[torch.Tensor] = []
    temporal_f: list[torch.Tensor] = []
    temporal_e: list[torch.Tensor] = []
    mod_change_diffs: list[torch.Tensor] = []
    mod_change_now: list[torch.Tensor] = []
    mod_change_prev: list[torch.Tensor] = []
    mod_es_mins: list[float] = []
    mod_diff_diffs: list[torch.Tensor] = []
    mod_diff_test: list[torch.Tensor] = []
    mod_diff_ref: list[torch.Tensor] = []
    det_chunks: list[dict[str, torch.Tensor]] = []
    adb_info: dict[str, torch.Tensor] = {}
    score_info: dict[str, torch.Tensor] = {}

    real_temporal = batch_mod._temporal_spread
    real_modulation = batch_mod._modulation
    real_detection = batch_mod._detection
    real_adb = batch_mod._adb_b_batch
    real_score = batch_mod.score_from_features

    def hooked_temporal(excitation, previous, retention):
        nonlocal temporal_calls
        out = real_temporal(excitation, previous, retention)
        idx = temporal_calls
        temporal_calls += 1
        if idx % 2 == 1:
            with torch.no_grad():
                f = out.filtered[0].detach().clone()
                e = excitation[0].detach().clone()
                temporal_diffs.append(f - e)
                temporal_f.append(f)
                temporal_e.append(e)
        return out

    def hooked_modulation(ref_es, test_es, ref_state, test_state, retention, noise_weight):
        out = real_modulation(ref_es, test_es, ref_state, test_state, retention, noise_weight)
        _mod_val, _wt_val, ref_pattern, test_pattern, _next_ref, next_test = out
        with torch.no_grad():
            c_now = next_test.compressed[0].detach().clone()
            c_prev = test_state.compressed[0].detach().clone()
            mod_change_diffs.append(c_now - c_prev)
            mod_change_now.append(c_now)
            mod_change_prev.append(c_prev)
            es_t = test_es[0].detach()
            es_denom = torch.maximum(torch.ones_like(es_t), es_t.abs())
            mod_es_mins.append(float((es_t / es_denom).amin().item()))
            tp = test_pattern[0].detach().clone()
            rp = ref_pattern[0].detach().clone()
            mod_diff_diffs.append(tp - rp)
            mod_diff_test.append(tp)
            mod_diff_ref.append(rp)
        return out

    def hooked_detection(ref_patterns, tst_patterns, *args, **kwargs):
        out = real_detection(ref_patterns, tst_patterns, *args, **kwargs)
        with torch.no_grad():
            det_chunks.append(
                {
                    "signed_db": out.signed_db[0].detach().clone(),
                    "level": out.level[0].detach().clone(),
                    "trunc_db": out.trunc_db[0].detach().clone(),
                    "probability": out.probability[0].detach().clone(),
                    "steps": out.steps[0].detach().clone(),
                    "pc": out.pc[0].detach().clone(),
                }
            )
        return out

    def hooked_adb(retained_mask, probability, steps):
        out = real_adb(retained_mask, probability, steps)
        with torch.no_grad():
            adb_info["retained_mask"] = retained_mask[0].detach().clone()
            adb_info["probability"] = probability[0].detach().clone()
            adb_info["steps"] = steps[0].detach().clone()
        return out

    def hooked_score(avg_mod_diff_1b, adb_b):
        out = real_score(avg_mod_diff_1b, adb_b)
        score_info["avg_mod_diff_1b"] = avg_mod_diff_1b
        score_info["adb_b"] = adb_b
        score_info["raw"] = out.raw
        score_info["clipped"] = out.clipped
        return out

    g_total = None
    g_mod = None
    g_adb = None

    with (
        patch.object(batch_mod, "_temporal_spread", hooked_temporal),
        patch.object(batch_mod, "_modulation", hooked_modulation),
        patch.object(batch_mod, "_detection", hooked_detection),
        patch.object(batch_mod, "_adb_b_batch", hooked_adb),
        patch.object(batch_mod, "score_from_features", hooked_score),
    ):
        if compute_grads:
            score = two_f_model(
                x, y, fs=48_000, channel_dim=channel_dim, chunk_frames=chunk_frames
            )
            if compute_feature_grads:
                mod_tensor = score_info["avg_mod_diff_1b"]
                adb_tensor = score_info["adb_b"]
                if mod_tensor.requires_grad:
                    (gm,) = torch.autograd.grad(
                        mod_tensor.sum(), (x,), retain_graph=True, allow_unused=True
                    )
                    g_mod = torch.zeros_like(x) if gm is None else gm
                else:
                    g_mod = torch.zeros_like(x)
                if adb_tensor.requires_grad:
                    (ga,) = torch.autograd.grad(
                        adb_tensor.sum(), (x,), retain_graph=True, allow_unused=True
                    )
                    g_adb = torch.zeros_like(x) if ga is None else ga
                else:
                    g_adb = torch.zeros_like(x)
            if score.requires_grad:
                (gt,) = torch.autograd.grad(score.sum(), (x,), allow_unused=True)
                g_total = torch.zeros_like(x) if gt is None else gt
            else:
                g_total = torch.zeros_like(x)
        else:
            with torch.no_grad():
                score = two_f_model(
                    x, y, fs=48_000, channel_dim=channel_dim, chunk_frames=chunk_frames
                )

    with torch.no_grad():
        stop = len(temporal_diffs)
        if "retained_mask" in adb_info:
            mask = adb_info["retained_mask"]
            nz = torch.nonzero(mask, as_tuple=False).reshape(-1).tolist()
            if nz:
                retained_start = int(nz[0])
                retained_stop = int(nz[-1]) + 1
            else:
                retained_start = 0
                retained_stop = 0
        else:
            retained_start = 0
            retained_stop = 0

        if stop > 0:
            temporal_max, temporal_margin = _ternary_and_margin(
                torch.stack(temporal_diffs, dim=0),
                torch.stack(temporal_f, dim=0),
                torch.stack(temporal_e, dim=0),
            )
            mod_change_sign, mod_change_margin_diff = _ternary_and_margin(
                torch.stack(mod_change_diffs, dim=0),
                torch.stack(mod_change_now, dim=0),
                torch.stack(mod_change_prev, dim=0),
            )
            mod_change_margin = _min_margin([mod_change_margin_diff, _min_margin(mod_es_mins)])
            mod_diff_sign, mod_diff_margin = _ternary_and_margin(
                torch.stack(mod_diff_diffs, dim=0),
                torch.stack(mod_diff_test, dim=0),
                torch.stack(mod_diff_ref, dim=0),
            )
        else:
            temporal_max, temporal_margin = "", 1.0
            mod_change_sign, mod_change_margin = "", 1.0
            mod_diff_sign, mod_diff_margin = "", 1.0

        if det_chunks and retained_stop > retained_start:
            signed_db = torch.cat([c["signed_db"] for c in det_chunks], dim=0)[
                retained_start:retained_stop
            ]
            level = torch.cat([c["level"] for c in det_chunks], dim=0)[
                retained_start:retained_stop
            ]
            trunc_db_t = torch.cat([c["trunc_db"] for c in det_chunks], dim=0)[
                retained_start:retained_stop
            ]
            prob = torch.cat([c["probability"] for c in det_chunks], dim=0)[
                retained_start:retained_stop
            ]
            steps_t = torch.cat([c["steps"] for c in det_chunks], dim=0)[
                retained_start:retained_stop
            ]
            pc = torch.cat([c["pc"] for c in det_chunks], dim=0)[retained_start:retained_stop]

            trunc_db, trunc_db_margin = _trunc_db_and_margin(signed_db, trunc_db_t)
            ref_louder, ref_louder_margin = _ternary_and_margin(signed_db, signed_db, 0.0)
            level_positive, level_positive_margin = _ternary_and_margin(level, level, 0.0)
            pc_detected, pc_detected_margin = _ternary_and_margin(pc - 0.5, pc, 0.5)
            if channels == 2:
                channel_p_winner, ch_p_margin = _ternary_and_margin(
                    prob[:, 0, :] - prob[:, 1, :], prob[:, 0, :], prob[:, 1, :]
                )
                channel_q_winner, ch_q_margin = _ternary_and_margin(
                    steps_t[:, 0, :] - steps_t[:, 1, :], steps_t[:, 0, :], steps_t[:, 1, :]
                )
                channel_pool_margin = _min_margin([ch_p_margin, ch_q_margin])
            else:
                channel_p_winner = ""
                channel_q_winner = ""
                channel_pool_margin = 1.0
        else:
            trunc_db, trunc_db_margin = [], 1.0
            ref_louder, ref_louder_margin = "", 1.0
            level_positive, level_positive_margin = "", 1.0
            pc_detected, pc_detected_margin = "", 1.0
            channel_p_winner, channel_q_winner, channel_pool_margin = "", "", 1.0

        if "retained_mask" in adb_info:
            detected = adb_info["retained_mask"] & (adb_info["probability"] > 0.5)
            det_count = int(detected.sum().item())
            total_val = float(torch.where(detected, adb_info["steps"], 0.0).sum().item())
            if not math.isfinite(total_val):
                adb_total_regime = "zero_with_detected"
                adb_total_margin = float("nan")
            elif total_val > 0.0:
                adb_total_regime = "positive"
                adb_total_margin = total_val / max(1.0, abs(total_val))
            elif det_count > 0:
                adb_total_regime = "zero_with_detected"
                adb_total_margin = 0.0
            else:
                adb_total_regime = "no_detected"
                adb_total_margin = 1.0
        else:
            adb_total_regime = "no_detected"
            adb_total_margin = 1.0

        raw_val = float(score_info["raw"].reshape(-1)[0].item())
        clipped_val = float(score_info["clipped"].reshape(-1)[0].item())
        mod_val = float(score_info["avg_mod_diff_1b"].reshape(-1)[0].item())
        adb_val = float(score_info["adb_b"].reshape(-1)[0].item())

        if not math.isfinite(raw_val):
            score_clip_regime = "at_boundary"
            score_clip_margin = float("nan")
        elif raw_val == 0.0 or raw_val == 100.0:
            score_clip_regime = "at_boundary"
            score_clip_margin = 0.0
        elif raw_val < 0.0:
            score_clip_regime = "below_zero"
            score_clip_margin = abs(raw_val) / max(1.0, abs(raw_val))
        elif raw_val > 100.0:
            score_clip_regime = "above_hundred"
            score_clip_margin = (raw_val - 100.0) / max(1.0, abs(raw_val), 100.0)
        else:
            score_clip_regime = "interior"
            score_clip_margin = min(raw_val, 100.0 - raw_val) / 100.0

        overall_margin = _min_margin(
            [
                ste_margin,
                trunc_db_margin,
                temporal_margin,
                mod_change_margin,
                mod_diff_margin,
                ref_louder_margin,
                level_positive_margin,
                channel_pool_margin,
                pc_detected_margin,
                adb_total_margin,
                score_clip_margin,
            ]
        )

        observation = {
            "score": encode_f64(clipped_val),
            "raw_score": encode_f64(raw_val),
            "avg_mod_diff_1b": encode_f64(mod_val),
            "adb_b": encode_f64(adb_val),
            "margin": encode_f64(overall_margin),
            "surface_margins": {
                "ste_clamp": encode_f64(ste_margin),
                "trunc_db": encode_f64(trunc_db_margin),
                "temporal_max": encode_f64(temporal_margin),
                "mod_change_abs": encode_f64(mod_change_margin),
                "mod_diff_abs": encode_f64(mod_diff_margin),
                "ref_louder": encode_f64(ref_louder_margin),
                "level_positive": encode_f64(level_positive_margin),
                "channel_pool": encode_f64(channel_pool_margin),
                "pc_detected": encode_f64(pc_detected_margin),
                "adb_total": encode_f64(adb_total_margin),
                "score_clip": encode_f64(score_clip_margin),
            },
            "branch": {
                "frames": [retained_start, retained_stop],
                "channels": channels,
                "bands": 109,
                "chunk_frames": int(chunk_frames),
                "ste_clamped_indices": ste_clamped_indices,
                "trunc_db": trunc_db,
                "temporal_max": temporal_max,
                "mod_change_sign": mod_change_sign,
                "mod_diff_sign": mod_diff_sign,
                "ref_louder": ref_louder,
                "level_positive": level_positive,
                "channel_p_winner": channel_p_winner,
                "channel_q_winner": channel_q_winner,
                "pc_detected": pc_detected,
                "adb_total_regime": adb_total_regime,
                "score_clip_regime": score_clip_regime,
            },
        }

    return {
        "observation": observation,
        "g_total": g_total,
        "g_mod": g_mod,
        "g_adb": g_adb,
    }


def observe_directional_sweep(case: dict[str, object]) -> dict[str, object]:
    channels = int(case["channels"])
    samples = int(case["samples"])
    channel_dim = case["channel_dim"]
    if channel_dim is not None:
        channel_dim = int(channel_dim)
    chunk_frames = int(case["chunk_frames"])
    shape = (samples,) if channel_dim is None else (channels, samples)

    reference = decode_f64le_tensor(str(case["reference_f64le_hex"]), shape)
    estimate = decode_f64le_tensor(str(case["estimate_f64le_hex"]), shape)
    direction = decode_f64le_tensor(str(case["direction_f64le_hex"]), shape)
    steps = [decode_f64_bits(str(bits)) for bits in case["steps_f64_bits"]]
    include_decomp = bool(case.get("include_feature_decomposition", False))
    descent_step_bits = case.get("descent_step_bits")

    ref_bytes = encode_f64le_bytes(reference)
    est_bytes = encode_f64le_bytes(estimate)
    dir_bytes = encode_f64le_bytes(direction)

    with torch.no_grad():
        unhooked = two_f_model(
            estimate, reference, fs=48_000, channel_dim=channel_dim, chunk_frames=chunk_frames
        )
        unhooked_score = encode_f64(float(unhooked.reshape(-1)[0].item()))

    orig = _evaluate_single(
        estimate,
        reference,
        channel_dim=channel_dim,
        chunk_frames=chunk_frames,
        compute_grads=True,
        compute_feature_grads=include_decomp,
    )
    g_total = orig["g_total"]
    g_total_bytes = encode_f64le_bytes(g_total)

    rows = [
        {
            "offset_bits": encode_f64_bits(0.0),
            "estimate_sha256": sha256(est_bytes).hexdigest(),
            "observation": orig["observation"],
        }
    ]
    for h in steps:
        for offset in (-h, h):
            shifted = estimate + (offset * direction)
            shifted_bytes = encode_f64le_bytes(shifted)
            eval_res = _evaluate_single(
                shifted,
                reference,
                channel_dim=channel_dim,
                chunk_frames=chunk_frames,
                compute_grads=False,
                compute_feature_grads=False,
            )
            rows.append(
                {
                    "offset_bits": encode_f64_bits(offset),
                    "estimate_sha256": sha256(shifted_bytes).hexdigest(),
                    "observation": eval_res["observation"],
                }
            )

    feature_decomposition = None
    if include_decomp:
        g_mod_bytes = encode_f64le_bytes(orig["g_mod"])
        g_adb_bytes = encode_f64le_bytes(orig["g_adb"])
        obs0 = orig["observation"]
        feature_decomposition = {
            "raw_score": obs0["raw_score"],
            "clipped_score": obs0["score"],
            "avg_mod_diff_1b": obs0["avg_mod_diff_1b"],
            "adb_b": obs0["adb_b"],
            "grad_avg_mod_diff_1b_sha256": sha256(g_mod_bytes).hexdigest(),
            "grad_avg_mod_diff_1b_f64le_hex": g_mod_bytes.hex(),
            "grad_adb_b_sha256": sha256(g_adb_bytes).hexdigest(),
            "grad_adb_b_f64le_hex": g_adb_bytes.hex(),
        }

    descent = None
    if descent_step_bits is not None:
        step_bits_str = str(descent_step_bits)
        step = decode_f64_bits(step_bits_str)
        peak = float(g_total.abs().max().item()) if g_total.numel() > 0 else 0.0
        if peak > 0.0 and math.isfinite(peak):
            x_updated = torch.clamp(estimate - (g_total / peak) * step, -1.0, 1.0)
            upd_bytes = encode_f64le_bytes(x_updated)
            no_update_eval = _evaluate_single(
                estimate,
                reference,
                channel_dim=channel_dim,
                chunk_frames=chunk_frames,
                compute_grads=False,
                compute_feature_grads=False,
            )
            updated_eval = _evaluate_single(
                x_updated,
                reference,
                channel_dim=channel_dim,
                chunk_frames=chunk_frames,
                compute_grads=False,
                compute_feature_grads=False,
            )
            descent = {
                "step_bits": step_bits_str,
                "rows": [
                    {
                        "stage": "original",
                        "estimate_sha256": sha256(est_bytes).hexdigest(),
                        "observation": orig["observation"],
                    },
                    {
                        "stage": "no_update",
                        "estimate_sha256": sha256(est_bytes).hexdigest(),
                        "observation": no_update_eval["observation"],
                    },
                    {
                        "stage": "updated",
                        "estimate_sha256": sha256(upd_bytes).hexdigest(),
                        "observation": updated_eval["observation"],
                    },
                ],
            }
        else:
            descent = {"step_bits": step_bits_str, "rows": []}

    return {
        "id": case["id"],
        "kind": case["kind"],
        "protocol": "directional-f64-v1",
        "reference_sha256": sha256(ref_bytes).hexdigest(),
        "direction_sha256": sha256(dir_bytes).hexdigest(),
        "gradient_sha256": sha256(g_total_bytes).hexdigest(),
        "gradient_f64le_hex": g_total_bytes.hex(),
        "unhooked_score": unhooked_score,
        "rows": rows,
        "feature_decomposition": feature_decomposition,
        "descent": descent,
    }


def observe_chunk_boundary_parity(case: dict[str, object]) -> dict[str, object]:
    channels = int(case["channels"])
    samples = int(case["samples"])
    channel_dim = case["channel_dim"]
    if channel_dim is not None:
        channel_dim = int(channel_dim)
    shape = (samples,) if channel_dim is None else (channels, samples)

    reference = decode_f64le_tensor(str(case["reference_f64le_hex"]), shape)
    estimate = decode_f64le_tensor(str(case["estimate_f64le_hex"]), shape)
    chunk_frames_list = [int(c) for c in case["chunk_frames_list"]]

    entries = []
    for cf in chunk_frames_list:
        ev = _evaluate_single(
            estimate,
            reference,
            channel_dim=channel_dim,
            chunk_frames=cf,
            compute_grads=True,
            compute_feature_grads=False,
        )
        g_bytes = encode_f64le_bytes(ev["g_total"])
        entries.append(
            {
                "chunk_frames": cf,
                "gradient_sha256": sha256(g_bytes).hexdigest(),
                "gradient_f64le_hex": g_bytes.hex(),
                "observation": ev["observation"],
            }
        )

    return {
        "id": case["id"],
        "kind": case["kind"],
        "entries": entries,
    }


def observe_isolation_vjp(case: dict[str, object]) -> dict[str, object]:
    shape = tuple(int(dim) for dim in case["shape"])
    channel_dim = case["channel_dim"]
    if channel_dim is not None:
        channel_dim = int(channel_dim)
    chunk_frames = int(case["chunk_frames"])
    seeds = [[int(idx) for idx in seed] for seed in case["seeds"]]

    reference = decode_f64le_tensor(str(case["reference_f64le_hex"]), shape)
    estimate = decode_f64le_tensor(str(case["estimate_f64le_hex"]), shape)

    with torch.no_grad():
        if channel_dim is None:
            ref_moved = reference.unsqueeze(-2)
        else:
            ref_moved = reference.movedim(channel_dim, -2)
        lead_shape = ref_moved.shape[:-2]
        ref_batched = (
            (ref_moved.reshape((math.prod(lead_shape), *ref_moved.shape[-2:])).double() * 32768.0)
            .round()
            .clamp_max(32767)
            .short()
        )
        active_frames = [len(mcgill_read_plan(clip).retained) for clip in ref_batched]

    x_req = estimate.clone().requires_grad_(True)
    scores = two_f_model(
        x_req, reference, fs=48_000, channel_dim=channel_dim, chunk_frames=chunk_frames
    )

    sub_channel_dim = None if channel_dim is None else -2
    seeded_vjps = []
    for seed in seeds:
        scalar = scores[tuple(seed)]
        if scalar.requires_grad:
            (bg,) = torch.autograd.grad(scalar, (x_req,), retain_graph=True, allow_unused=True)
            batch_grad = torch.zeros_like(x_req) if bg is None else bg
        else:
            batch_grad = torch.zeros_like(x_req)
        batch_grad_bytes = encode_f64le_bytes(batch_grad)

        sub_est = estimate[tuple(seed)].clone().requires_grad_(True)
        sub_ref = reference[tuple(seed)].clone()
        sub_score = two_f_model(
            sub_est, sub_ref, fs=48_000, channel_dim=sub_channel_dim, chunk_frames=chunk_frames
        )
        if sub_score.requires_grad:
            (sg,) = torch.autograd.grad(sub_score.sum(), (sub_est,), allow_unused=True)
            standalone_grad = torch.zeros_like(sub_est) if sg is None else sg
        else:
            standalone_grad = torch.zeros_like(sub_est)
        standalone_grad_bytes = encode_f64le_bytes(standalone_grad)

        seeded_vjps.append(
            {
                "output_index": seed,
                "batch_grad_sha256": sha256(batch_grad_bytes).hexdigest(),
                "batch_grad_f64le_hex": batch_grad_bytes.hex(),
                "standalone_score": encode_f64(float(sub_score.reshape(-1)[0].item())),
                "standalone_grad_sha256": sha256(standalone_grad_bytes).hexdigest(),
                "standalone_grad_f64le_hex": standalone_grad_bytes.hex(),
            }
        )

    return {
        "id": case["id"],
        "kind": case["kind"],
        "output_shape": list(scores.shape),
        "scores": [encode_f64(float(v)) for v in scores.detach().reshape(-1).tolist()],
        "active_frames": active_frames,
        "seeded_vjps": seeded_vjps,
    }


def observe_case(case: dict[str, object]) -> dict[str, object]:
    kind = case["kind"]
    if kind == "directional_sweep":
        return observe_directional_sweep(case)
    if kind == "chunk_boundary_parity":
        return observe_chunk_boundary_parity(case)
    if kind == "isolation_vjp":
        return observe_isolation_vjp(case)
    raise ValueError(f"Unsupported observation case kind: {kind!r}")


def observe_recipe(raw_bytes: bytes) -> dict[str, object]:
    recipe = json.loads(raw_bytes.decode("utf-8"))
    if recipe.get("schema") != "waveform-gradient-recipe-v1":
        raise ValueError(f"Unsupported recipe schema: {recipe.get('schema')!r}")
    return {
        "schema": "waveform-gradient-observation-v1",
        "recipe_sha256": sha256(raw_bytes).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "results": [observe_case(case) for case in recipe["cases"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, default=None)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    check_installation(args.wheel)
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    observation = observe_recipe(raw)
    print(json.dumps(observation, allow_nan=False))


if __name__ == "__main__":
    main()
