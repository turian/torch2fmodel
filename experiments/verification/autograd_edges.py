"""Observe installed detection, modulation, reducer, and ADB derivatives without verdicts."""
import argparse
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

# We import names from inside the package in the case that uses them, so an older
# build without one still reports every other case and says which name it lacks.


def encode_f64(value: float) -> dict[str, object]:
    x = float(value)
    bits = f"{struct.unpack('>Q', struct.pack('>d', x))[0]:016x}"
    if math.isnan(x):
        return {"value": None, "bits": bits, "kind": "nan"}
    if math.isinf(x):
        return {"value": None, "bits": bits, "kind": "+inf" if x > 0 else "-inf"}
    return {"value": x, "bits": bits, "kind": "finite"}


def encode_tensor(tensor: torch.Tensor):
    if tensor.ndim == 0:
        return encode_f64(tensor.item())
    return [encode_tensor(row) for row in tensor]


def encode_raw(**tensors: torch.Tensor) -> dict[str, list]:
    return {name: encode_tensor(tensor.detach().reshape(-1)) for name, tensor in tensors.items()}


def encode_error(exc: BaseException) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


def observe_detection_pow(case: dict[str, object]) -> dict[str, object]:
    from torch2fmodel import detection as detection_mod

    mode = case["pow_mode"]
    if mode == "direct_pool_negative_one_ulp":
        tiny_neg = torch.full((1, 109), -math.ldexp(1.0, -52), dtype=torch.float64)
        zeros = torch.zeros((1, 109), dtype=torch.float64)
        try:
            pooled = detection_mod.pool_detection(tiny_neg, zeros)
            return {
                "id": case["id"],
                "kind": case["kind"],
                "error": None,
                "min_probability": encode_f64(tiny_neg.min().item()),
                "max_probability": encode_f64(tiny_neg.max().item()),
                "band0_probability": encode_f64(tiny_neg[0, 0].item()),
                "pc": encode_f64(pooled.pc.item()),
                "qc": encode_f64(pooled.qc.item()),
                "g1_band0": None,
                "g1_max_abs": None,
                "g2_band0": None,
                "g2_max_abs": None,
                "hvp_band0": None,
            }
        except Exception as exc:
            return {
                "id": case["id"],
                "kind": case["kind"],
                "error": encode_error(exc),
                "min_probability": None,
                "max_probability": None,
                "band0_probability": None,
                "pc": None,
                "qc": None,
                "g1_band0": None,
                "g1_max_abs": None,
                "g2_band0": None,
                "g2_max_abs": None,
                "hvp_band0": None,
            }

    ref_val = float(case["ref_value"])
    delta_db = float(case["delta_db"])
    ref = torch.full((1, 109), ref_val, dtype=torch.float64)
    tst = (ref * (10.0 ** (-delta_db / 10.0))).clone()
    compute_grads = bool(case.get("compute_grads", False))
    if compute_grads:
        tst.requires_grad_(True)

    real_cpu_pow = detection_mod._cpu_pow
    if mode == "normal":
        patched = None
    elif mode == "plus_one_ulp_at_zero":
        def patched(base, exp):
            out = real_cpu_pow(base, exp)
            if not isinstance(base, torch.Tensor) and base == 0.5:
                return torch.where(exp == 0, torch.full_like(out, 1.0 + math.ldexp(1.0, -52)), out)
            return out
    elif mode == "grossly_negative":
        gross_delta = float(case["gross_delta"])

        def patched(base, exp):
            out = real_cpu_pow(base, exp)
            if not isinstance(base, torch.Tensor) and base == 0.5:
                return torch.full_like(out, 1.0 + gross_delta)
            return out
    else:
        raise ValueError(f"Unsupported pow_mode: {mode!r}")

    def _run():
        det = detection_mod.mcgill_detection(ref, tst)
        g1_band0 = g1_max_abs = g2_band0 = g2_max_abs = hvp_band0 = None
        if compute_grads:
            (g1,) = torch.autograd.grad(det.probability.sum(), (tst,), create_graph=True)
            (g2,) = torch.autograd.grad(g1.sum(), (tst,))
            _, hvp = torch.autograd.functional.hvp(
                lambda z: detection_mod.mcgill_detection(ref, z).probability.sum(),
                tst.detach(),
                torch.ones_like(tst),
            )
            g1_band0 = encode_f64(g1[0, 0].item())
            g1_max_abs = encode_f64(g1.abs().max().item())
            g2_band0 = encode_f64(g2[0, 0].item())
            g2_max_abs = encode_f64(g2.abs().max().item())
            hvp_band0 = encode_f64(hvp[0, 0].item())
        return {
            "id": case["id"],
            "kind": case["kind"],
            "error": None,
            "min_probability": encode_f64(det.probability.min().item()),
            "max_probability": encode_f64(det.probability.max().item()),
            "band0_probability": encode_f64(det.probability[0, 0].item()),
            "pc": encode_f64(det.pc.item()),
            "qc": encode_f64(det.qc.item()),
            "g1_band0": g1_band0,
            "g1_max_abs": g1_max_abs,
            "g2_band0": g2_band0,
            "g2_max_abs": g2_max_abs,
            "hvp_band0": hvp_band0,
        }

    try:
        if patched is None:
            return _run()
        with patch.object(detection_mod, "_cpu_pow", patched):
            return _run()
    except Exception as exc:
        return {
            "id": case["id"],
            "kind": case["kind"],
            "error": encode_error(exc),
            "min_probability": None,
            "max_probability": None,
            "band0_probability": None,
            "pc": None,
            "qc": None,
            "g1_band0": None,
            "g1_max_abs": None,
            "g2_band0": None,
            "g2_max_abs": None,
            "hvp_band0": None,
        }


def observe_safe_pow03(case: dict[str, object]) -> dict[str, object]:
    from torch2fmodel.modulation import _SafePow03

    es_val = float(case["es"])
    tangent_val = float(case["tangent"])
    grad_out_val = float(case["grad_out"])

    x = torch.tensor([es_val], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([tangent_val], dtype=torch.float64)
    go = torch.tensor([grad_out_val], dtype=torch.float64)

    y = _SafePow03.apply(x)
    (g1,) = torch.autograd.grad(y, (x,), grad_outputs=go, create_graph=True)
    (h_rev,) = torch.autograd.grad(g1, (x,), grad_outputs=v)

    scaled_fn = lambda z: (_SafePow03.apply(z) * grad_out_val).sum()
    x_det = x.detach()
    _, h_hvp = torch.autograd.functional.hvp(scaled_fn, x_det, v)
    _, h_vhp = torch.autograd.functional.vhp(scaled_fn, x_det, v)
    _, h_jvp_grad = torch.func.jvp(torch.func.grad(scaled_fn), (x_det,), (v,))
    hess = torch.func.hessian(scaled_fn)(x_det)

    return {
        "id": case["id"],
        "kind": case["kind"],
        "forward": encode_f64(y.item()),
        "grad1": encode_f64(g1.item()),
        "rev_over_rev": encode_f64(h_rev.item()),
        "functional_hvp": encode_f64(h_hvp.item()),
        "functional_vhp": encode_f64(h_vhp.item()),
        "jvp_of_grad": encode_f64(h_jvp_grad.item()),
        "hessian": encode_f64(hess.item()),
    }


def observe_modulation_hvp(case: dict[str, object]) -> dict[str, object]:
    from torch2fmodel.modulation import mcgill_modulation

    mode = case["mode"]
    mod_fn = lambda z: mcgill_modulation(z).modulation.sum()

    if mode == "identical_small":
        es_val = float(case["es"])
        es = torch.full((2, 1, 109), es_val, dtype=torch.float64, requires_grad=True)
        frame = mcgill_modulation(es)
        (g1,) = torch.autograd.grad(frame.modulation.sum(), (es,), create_graph=True)
        (h_rev,) = torch.autograd.grad(g1.sum(), (es,))
        v = torch.ones_like(es)
        _, h_hvp = torch.autograd.functional.hvp(mod_fn, es.detach(), v)
        _, h_vhp = torch.autograd.functional.vhp(mod_fn, es.detach(), v)
        _, h_jvp_grad = torch.func.jvp(torch.func.grad(mod_fn), (es.detach(),), (v,))
        return {
            "id": case["id"],
            "kind": case["kind"],
            "mode": mode,
            "modulation": encode_f64(frame.modulation.item()),
            "g1_max_abs": encode_f64(g1.abs().max().item()),
            "rev_over_rev_max_abs": encode_f64(h_rev.abs().max().item()),
            "functional_hvp_max_abs": encode_f64(h_hvp.abs().max().item()),
            "functional_vhp_max_abs": encode_f64(h_vhp.abs().max().item()),
            "jvp_of_grad_max_abs": encode_f64(h_jvp_grad.abs().max().item()),
            "functional_hvp_band0": encode_f64(h_hvp[0, 0, 0].item()),
            "sample_indices": None,
            "hvp_samples": None,
            "vhp_samples": None,
            "jvp_grad_samples": None,
            "g_plus_samples": None,
            "g_minus_samples": None,
            "raw": encode_raw(g1=g1, rev_over_rev=h_rev, functional_hvp=h_hvp, functional_vhp=h_vhp,
                              jvp_of_grad=h_jvp_grad),
        }

    if mode == "logspace_sweep":
        log10_start = float(case["log10_start"])
        log10_stop = float(case["log10_stop"])
        tangent_scale = float(case["tangent_scale"])
        fd_step = float(case["fd_step"])
        sample_indices = [int(i) for i in case["sample_indices"]]

        exps = torch.linspace(log10_start, log10_stop, 2 * 1 * 109, dtype=torch.float64).reshape(2, 1, 109)
        es = torch.pow(10.0, exps)
        v = es * tangent_scale
        _, h_hvp = torch.autograd.functional.hvp(mod_fn, es, v)
        _, h_vhp = torch.autograd.functional.vhp(mod_fn, es, v)
        _, h_jvp_grad = torch.func.jvp(torch.func.grad(mod_fn), (es,), (v,))
        g_plus = torch.func.grad(mod_fn)(es + fd_step * v)
        g_minus = torch.func.grad(mod_fn)(es - fd_step * v)

        hvp_flat = h_hvp.reshape(-1)
        vhp_flat = h_vhp.reshape(-1)
        jvp_flat = h_jvp_grad.reshape(-1)
        gp_flat = g_plus.reshape(-1)
        gm_flat = g_minus.reshape(-1)

        return {
            "id": case["id"],
            "kind": case["kind"],
            "mode": mode,
            "modulation": encode_f64(mod_fn(es).item()),
            "g1_max_abs": None,
            "rev_over_rev_max_abs": None,
            "functional_hvp_max_abs": encode_f64(h_hvp.abs().max().item()),
            "functional_vhp_max_abs": encode_f64(h_vhp.abs().max().item()),
            "jvp_of_grad_max_abs": encode_f64(h_jvp_grad.abs().max().item()),
            "functional_hvp_band0": encode_f64(hvp_flat[0].item()),
            "sample_indices": sample_indices,
            "hvp_samples": [encode_f64(hvp_flat[i].item()) for i in sample_indices],
            "vhp_samples": [encode_f64(vhp_flat[i].item()) for i in sample_indices],
            "jvp_grad_samples": [encode_f64(jvp_flat[i].item()) for i in sample_indices],
            "g_plus_samples": [encode_f64(gp_flat[i].item()) for i in sample_indices],
            "g_minus_samples": [encode_f64(gm_flat[i].item()) for i in sample_indices],
            "raw": encode_raw(functional_hvp=h_hvp, functional_vhp=h_vhp, jvp_of_grad=h_jvp_grad,
                              g_plus=g_plus, g_minus=g_minus),
        }

    raise ValueError(f"Unsupported modulation mode: {mode!r}")


def observe_weighted_channel_mean(case: dict[str, object]) -> dict[str, object]:
    from torch2fmodel.reducers import avg_mod_diff_1b

    m = torch.tensor(case["modulation"], dtype=torch.float64)
    w = torch.tensor(case["weights"], dtype=torch.float64)
    vm = torch.tensor(case["v_modulation"], dtype=torch.float64)
    vw = torch.tensor(case["v_weights"], dtype=torch.float64)
    warmup_frames = int(case["warmup_frames"])

    avg_fn = lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=warmup_frames)
    hess_obs = None
    if case.get("check_hessian", False):
        flat = torch.cat([m.reshape(-1), w.reshape(-1)])
        n = m.numel()
        shape = m.shape

        def flat_fn(z: torch.Tensor) -> torch.Tensor:
            return avg_fn(z[:n].reshape(shape), z[n:].reshape(shape))

        hess = torch.func.hessian(flat_fn)(flat)
        hess_obs = encode_tensor(hess)

    m_req = m.clone().requires_grad_(True)
    w_req = w.clone().requires_grad_(True)
    if case["kind"] == "weighted_channel_mean_derivatives":
        gm, gw = torch.autograd.grad(avg_fn(m_req, w_req), (m_req, w_req))
        primal, tangent = torch.func.jvp(avg_fn, (m, w), (vm, vw))
        return {
            "id": case["id"],
            "kind": case["kind"],
            "forward": encode_f64(primal.item()),
            "grad_m": encode_tensor(gm),
            "grad_w": encode_tensor(gw),
            "jvp": encode_f64(tangent.item()),
            "hessian": hess_obs,
        }

    fwd = avg_fn(m, w)
    gm, gw = torch.autograd.grad(avg_fn(m_req, w_req), (m_req, w_req), create_graph=True)
    rev_m, rev_w = torch.autograd.grad((gm * vm).sum() + (gw * vw).sum(), (m_req, w_req))

    _, (hvp_m, hvp_w) = torch.autograd.functional.hvp(avg_fn, (m, w), (vm, vw))
    _, (vhp_m, vhp_w) = torch.autograd.functional.vhp(avg_fn, (m, w), (vm, vw))
    _, (for_m, for_w) = torch.func.jvp(torch.func.grad(avg_fn, argnums=(0, 1)), (m, w), (vm, vw))

    return {
        "id": case["id"],
        "kind": case["kind"],
        "forward": encode_f64(fwd.item()),
        "rev_m": encode_tensor(rev_m),
        "rev_w": encode_tensor(rev_w),
        "hvp_m": encode_tensor(hvp_m),
        "hvp_w": encode_tensor(hvp_w),
        "vhp_m": encode_tensor(vhp_m),
        "vhp_w": encode_tensor(vhp_w),
        "jvp_grad_m": encode_tensor(for_m),
        "jvp_grad_w": encode_tensor(for_w),
        "hessian": hess_obs,
    }


def observe_adb_b(case: dict[str, object]) -> dict[str, object]:
    from torch2fmodel.reducers import adb_b

    prob = torch.tensor(case["probability"], dtype=torch.float64)
    steps = torch.tensor(case["steps"], dtype=torch.float64)
    grad_out = float(case["grad_out"])
    tangent = torch.tensor(case["tangent"], dtype=torch.float64)

    adb_fn = lambda s: adb_b(prob, s)
    scaled_fn = lambda s: adb_b(prob, s) * grad_out

    s_req = steps.clone().requires_grad_(True)
    fwd = adb_fn(s_req)
    (vjp1,) = torch.autograd.grad(
        fwd, (s_req,), grad_outputs=torch.tensor(grad_out, dtype=torch.float64), create_graph=True
    )
    (rev2,) = torch.autograd.grad((vjp1 * tangent).sum(), (s_req,))

    _, jvp1 = torch.func.jvp(adb_fn, (steps,), (tangent,))
    _, hvp2 = torch.autograd.functional.hvp(scaled_fn, steps, tangent)
    _, vhp2 = torch.autograd.functional.vhp(scaled_fn, steps, tangent)
    _, for2 = torch.func.jvp(torch.func.grad(scaled_fn), (steps,), (tangent,))

    hess_obs = None
    vmap_hess_obs = None
    if case.get("include_hessian", False):
        hess = torch.func.hessian(scaled_fn)(steps)
        hess_obs = encode_tensor(hess)
        # torch.func.vmap cannot batch the steps through adb_b, which branches on their
        # values. It can batch the output gradient through adb_b's own second derivative.
        grad_outs = torch.full((2,), grad_out, dtype=torch.float64)
        vmap_hess_obs = encode_tensor(torch.func.vmap(
            lambda g: torch.func.hessian(lambda s: adb_b(prob, s) * g)(steps)
        )(grad_outs))

    batch_obs = None
    if case.get("include_batch", False):
        from torch2fmodel import batch as batch_mod
        retained = torch.ones((1, prob.numel()), dtype=torch.bool)
        p_b = prob.unsqueeze(0)
        s_b = steps.unsqueeze(0)
        v_b = tangent.unsqueeze(0)

        batch_unscaled = lambda s: batch_mod._adb_b_batch(retained, p_b, s).sum()
        batch_scaled = lambda s: (batch_mod._adb_b_batch(retained, p_b, s) * grad_out).sum()

        sb_req = s_b.clone().requires_grad_(True)
        bfwd = batch_mod._adb_b_batch(retained, p_b, sb_req)
        (bvjp1,) = torch.autograd.grad(
            bfwd.sum(), (sb_req,), grad_outputs=torch.tensor(grad_out, dtype=torch.float64), create_graph=True
        )
        (brev2,) = torch.autograd.grad((bvjp1 * v_b).sum(), (sb_req,))
        _, bhvp2 = torch.autograd.functional.hvp(batch_scaled, s_b, v_b)
        _, bvhp2 = torch.autograd.functional.vhp(batch_scaled, s_b, v_b)
        _, bfor2 = torch.func.jvp(torch.func.grad(batch_scaled), (s_b,), (v_b,))
        _, bjvp1 = torch.func.jvp(batch_unscaled, (s_b,), (v_b,))

        batch_obs = {
            "forward": encode_f64(bfwd[0].item()),
            "vjp1": encode_tensor(bvjp1[0]),
            "jvp1": encode_f64(bjvp1.item()),
            "rev_over_rev": encode_tensor(brev2[0]),
            "functional_hvp": encode_tensor(bhvp2[0]),
            "functional_vhp": encode_tensor(bvhp2[0]),
            "jvp_of_grad": encode_tensor(bfor2[0]),
        }

    return {
        "id": case["id"],
        "kind": case["kind"],
        "forward": encode_f64(fwd.item()),
        "vjp1": encode_tensor(vjp1),
        "jvp1": encode_f64(jvp1.item()),
        "rev_over_rev": encode_tensor(rev2),
        "functional_hvp": encode_tensor(hvp2),
        "functional_vhp": encode_tensor(vhp2),
        "jvp_of_grad": encode_tensor(for2),
        "hessian": hess_obs,
        "vmap_hessian": vmap_hess_obs,
        "batch": batch_obs,
    }


def observe_case(case: dict[str, object]) -> dict[str, object]:
    try:
        return _observe_kind(case)
    except (ImportError, AttributeError) as exc:
        return {"id": case["id"], "kind": case["kind"], "error": encode_error(exc)}


def _observe_kind(case: dict[str, object]) -> dict[str, object]:
    kind = case["kind"]
    if kind == "detection_pow_perturbation":
        return observe_detection_pow(case)
    if kind == "safe_pow03_second_order":
        return observe_safe_pow03(case)
    if kind == "modulation_hvp":
        return observe_modulation_hvp(case)
    if kind in ("weighted_channel_mean_hvp", "weighted_channel_mean_derivatives"):
        return observe_weighted_channel_mean(case)
    if kind == "adb_b_derivatives":
        return observe_adb_b(case)
    raise ValueError(f"Unsupported observation case kind: {kind!r}")


def observe_recipe(raw_bytes: bytes) -> dict[str, object]:
    recipe = json.loads(raw_bytes.decode("utf-8"))
    if recipe.get("schema") != "autograd-edges-recipe-v1":
        raise ValueError(f"Unsupported recipe schema: {recipe.get('schema')!r}")
    return {
        "schema": "autograd-edges-observation-v2",
        "recipe_sha256": sha256(raw_bytes).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "results": [observe_case(case) for case in recipe["cases"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, default=None)
    parser.add_argument("--commit", help="source commit the caller built the wheel from, recorded as given")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    check_installation(args.wheel)
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    observation = observe_recipe(raw)
    observation["observer_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    if args.wheel is not None:
        observation["wheel_sha256"] = sha256(args.wheel.read_bytes()).hexdigest()
    if args.commit is not None:
        observation["source_commit"] = args.commit
    print(json.dumps(observation, allow_nan=False))


if __name__ == "__main__":
    main()
