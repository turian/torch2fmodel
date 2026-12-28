"""CUDA stress battery, and the ambient default-device check that needs no device.

Catalog: https://github.com/turian/torch2fmodel/issues/347.
`CudaStress` runs when CUDA is available, or on the device named by
TORCH2FMODEL_STRESS_DEVICE. One CPU CI job sets it to `cpu`, a dry run of the same code. Each check
prints one `STRESS {json}` line before it asserts, so a run records its
measurements even when a check fails. experiments/cuda/modal_stress.py runs it.
"""
import contextlib
import gc
import importlib.util
import json
import math
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import torch
from torch.func import grad, jvp, vmap
from torch.utils.checkpoint import checkpoint

import torch2fmodel as twof
from torch2fmodel import batch, detection, excitation, modulation, power, temporal, waveform
from torch2fmodel.experimental import two_f_model_details_straight_through
from torch2fmodel.read_plan import mcgill_read_plan
from torch2fmodel.score import score_from_features

DEVICE = os.environ.get("TORCH2FMODEL_STRESS_DEVICE") or ("cuda" if torch.cuda.is_available() else "")
CUDA = DEVICE.startswith("cuda")
# Preregistered CPU-versus-CUDA budgets (experiments/batch/verify.py and
# probe_gradients.py); the 4e-8 score budget also bounds batch and chunk changes (#306).
BUDGET = {"avg_mod_diff_1b": 1e-8, "adb_b": 1e-9, "raw": 4e-8, "clipped": 4e-8}
GRAD_ATOL, GRAD_RTOL = 1e-10, 1e-6
RATE = 48000


def report(check, **values):
    print("STRESS " + json.dumps(dict(check=check, device=DEVICE, **values), sort_keys=True), flush=True)


def on_grid(x):
    return (x * 32768).round().clamp(-32768, 32767) / 32768


def tones(freqs, n, amp=0.15):
    t = torch.arange(n, dtype=torch.float64) / RATE
    return sum(amp * torch.sin(2 * math.pi * f * t + k) for k, f in enumerate(freqs))


def ramp(n, width=4096):
    edge = 0.5 - 0.5 * torch.cos(math.pi * torch.arange(width, dtype=torch.float64) / width)
    out = torch.ones(n, dtype=torch.float64)
    out[:width], out[-width:] = edge, edge.flip(0)
    return out


def families():
    """Normalized [B, C, T] (preds, target) for the stress inputs of the CPU waves."""
    g = torch.Generator().manual_seed(2026)

    def randn(*shape):
        return torch.randn(shape, generator=g, dtype=torch.float64)

    m, n = 24, 72 * 1024
    level = 0.2 * 10 ** (-1.5 * torch.rand((m, 1, 1), generator=g, dtype=torch.float64))
    target = on_grid((level * randn(m, 2, n)).clamp(-1, 1))
    sigma = 10 ** (-4 + 3 * torch.rand((m, 1, 1), generator=g, dtype=torch.float64))
    preds = (target * (0.7 + 0.6 * torch.rand((m, 1, 1), generator=g, dtype=torch.float64))
             + sigma * randn(m, 2, n)).clamp(-1, 1)
    preds[:2] = target[:2]  # identity rows: every detector operand pair is tied
    out = {"random": (preds, target)}

    n = RATE  # https://github.com/turian/torch2fmodel/issues/325
    t = torch.arange(n, dtype=torch.float64) / RATE
    reference = on_grid(tones([387, 1000, 2976], n) * (1 + 0.5 * torch.sin(2 * math.pi * 4 * t))
                        + 0.003 * randn(n))
    added = [0.1 * torch.sin(2 * math.pi * 20000 * t) * ramp(n), 0.1 * ramp(n), -2 * reference,
             0.1 * torch.sin(2 * math.pi * 40 * t) * ramp(n), 0.01 * torch.sin(2 * math.pi * 18000 * t) * ramp(n)]
    out["blind spots"] = (torch.stack([(reference + a).clamp(-1, 1) for a in added])[:, None],
                          reference.expand(len(added), 1, n).clone())

    n = 32768  # https://github.com/turian/torch2fmodel/issues/335
    target = torch.stack([on_grid(0.3 * torch.sin(2 * math.pi * f * torch.arange(n, dtype=torch.float64) / RATE))
                          for f in (750, 750, 187.5)])
    preds = 0.5 * target
    preds[1] = preds[1] * (1 + 1e-12 * randn(n))
    out["hop-periodic"] = (preds[:, None], target[:, None])

    n = 16384  # https://github.com/turian/torch2fmodel/issues/336
    target = on_grid((0.1 * randn(2, n)).clamp(-1, 1))
    target[1] = on_grid(0.9 * torch.sin(2 * math.pi * 1000 * torch.arange(n, dtype=torch.float64) / RATE))
    preds = target.clone()
    preds[0, 4000], preds[0, 4100], preds[0, 4200] = 1.0, -1.0, 32767 / 32768
    preds[1] = (1.2 * target[1]).clamp(-1, 1)
    out["endpoints"] = (preds[:, None], target[:, None])

    n = 24 * 1024  # a fine gain sweep across the trunc sawtooth (#333)
    chord = on_grid(tones([200, 700, 1500, 3100, 6000], n))
    gains = 10 ** (-torch.linspace(0, 6, 128, dtype=torch.float64) / 20)
    out["level sweep"] = ((gains[:, None] * chord)[:, None], chord.expand(128, 1, n).clone())

    # Near ties (#256): predictions within a few ulps of the target, so that
    # rounding alone sets the sign of each detector difference. Rows 0-1 end in
    # silence, where both temporal states decay from nearly equal values.
    g = torch.Generator().manual_seed(256)
    n = 72 * 1024
    target = on_grid((0.05 * torch.randn((8, 2, n), generator=g, dtype=torch.float64)).clamp(-1, 1))
    target[:2, :, n // 2:] = 0
    scale = 1 + torch.tensor([1, 4, 1, 2, 4, 16, 0, 0], dtype=torch.float64)[:, None, None] * 2.0 ** -52
    preds = target * scale
    preds[6:] += torch.tensor([1e-14, 1e-12], dtype=torch.float64)[:, None, None] * torch.randn(
        (2, 2, n), generator=g, dtype=torch.float64)
    out["near ties"] = (preds.clamp(-1, 1), target)
    return out


def pcm(preds, target):
    """The conversion two_f_model applies, repeated so that raw scores stay visible."""
    return (target.double() * 32768).round().clamp_max(32767).short(), (preds.double() * 32768).clamp_max(32767)


def census(reference, estimate, chunk_frames=16):
    """Batch features and scores, with every detector cell and pooled Pc copied to the CPU."""
    plans = [mcgill_read_plan(r) for r in reference.cpu()]
    active_lanes = [i for i, plan in enumerate(plans) if plan.retained]
    batch_size = reference.size(0)
    cells, pooled = [], []
    start = 0

    def observed(ref, tst, pool=detection._pool_detection):
        nonlocal start
        d = detection._detection(ref, tst, pool)
        stacked = torch.stack((d.signed_db, d.level, d.trunc_db, d.probability, d.steps)).cpu()
        pc_chunk = d.pc.cpu()
        active = [i for i in active_lanes if plans[i].retained.stop > start]
        if pc_chunk.size(0) == batch_size:
            cells.append(stacked)
            pooled.append(pc_chunk)
        elif pc_chunk.size(0) == len(active):
            full_cells = stacked.new_zeros((stacked.size(0), batch_size, *stacked.shape[2:]))
            full_cells[:, active] = stacked
            full_pc = pc_chunk.new_zeros((batch_size, pc_chunk.size(1)))
            full_pc[active] = pc_chunk
            cells.append(full_cells)
            pooled.append(full_pc)
        else:
            raise AssertionError(
                f"Unexpected detection batch size {pc_chunk.size(0)} at frame {start} "
                f"(expected {len(active)} active or {batch_size} total)"
            )
        start += pc_chunk.size(1)
        return d

    with patch.object(batch, "_detection", observed):
        features = batch.features_batch(reference, estimate, chunk_frames=chunk_frames)
    if pooled:
        pc = torch.cat(pooled, 1)
        all_cells = torch.cat(cells, 2)
    else:
        pc = torch.empty((batch_size, 0), dtype=torch.float64)
        all_cells = torch.empty((5, batch_size, 0, reference.size(1), 109), dtype=torch.float64)
    retained = torch.zeros(pc.shape, dtype=torch.bool)
    for i, plan in enumerate(plans):
        retained[i, plan.retained.start:plan.retained.stop] = True
    return features, score_from_features(*features), all_cells, pc, retained


def values_of(features, scores):
    return dict(avg_mod_diff_1b=features[0], adb_b=features[1], raw=scores.raw, clipped=scores.clipped)


def worst(actual, expected):
    """Largest difference per field, with its row and both operands in binary64 hex."""
    out = {}
    for field, budget in BUDGET.items():
        a, e = actual[field].detach().cpu(), expected[field].detach().cpu()
        diff = (a - e).abs()
        i = int(diff.argmax())
        out[field] = dict(max=diff.max().item(), row=i, actual=a[i].item().hex(), expected=e[i].item().hex(),
                          within=bool((diff <= budget).all()))
    return out


def scores_and_gradient(preds, target, **kwargs):
    x = preds.clone().requires_grad_()
    scores = twof.two_f_model(x, target, channel_dim=-2, **kwargs)
    gradient, = torch.autograd.grad(scores.sum(), x)
    return scores.detach(), gradient


def bitwise(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.cpu(), b.cpu())


@contextlib.contextmanager
def default_dtype(dtype):
    saved = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(saved)


@contextlib.contextmanager
def default_device(device):
    # Not set_default_device(None), which breaks get_default_device() on Torch 2.8.
    with torch.device(device):
        yield


@contextlib.contextmanager
def fast_float32_matmul():
    saved = torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("medium")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved[0]
        torch.set_float32_matmul_precision(saved[1])


def outcome(call, expected):
    """'same' (bitwise, scores and gradient), 'different' or the raised exception."""
    try:
        actual = call()
    except Exception as error:  # noqa: BLE001 - every refusal is an acceptable, recorded outcome
        return f"raised {type(error).__name__}: {str(error)[:200]}"
    same = all(bitwise(a, e) for a, e in zip(actual, expected))
    return "same" if same else f"different: max {max((a.cpu() - e.cpu()).abs().max().item() for a, e in zip(actual, expected))}"


class DefaultDeviceOnCPU(unittest.TestCase):
    """Default device on CPU: a default device must not reach the scorer's internal tensors."""

    def test_default_device_leaves_cpu_scores_unchanged(self):
        preds, target = (x[:2, :, :8192] for x in families()["random"])
        expected = scores_and_gradient(preds, target)
        with default_device("meta"):  # a "cpu" default could not differ from none
            result = outcome(lambda: scores_and_gradient(preds, target), expected)
        report("default device on CPU inputs", setting="meta", outcome=result)
        self.assertEqual(result, "same")
        # Control: a window built on the default device, as a missing device=
        # argument would build it, is caught by the same probe.
        with patch.object(batch, "_calibrated_window", lambda device: power._calibrated_window(None)), \
                default_device("meta"):
            self.assertNotEqual(outcome(lambda: scores_and_gradient(preds, target), expected), "same")


@unittest.skipUnless(DEVICE, "CUDA is unavailable and TORCH2FMODEL_STRESS_DEVICE is unset")
class CudaStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.families = families()
        preds, target = cls.families["random"]
        cls.small = preds[2:6, :, :36 * 1024], target[2:6, :, :36 * 1024]  # four ordinary stereo rows
        cls.small_device = tuple(x.to(DEVICE) for x in cls.small)
        cls.expected = scores_and_gradient(*cls.small_device)

    def test_decisions_and_values_against_cpu(self):
        for name, (preds, target) in self.families.items():
            reference, estimate = pcm(preds, target)
            cpu_features, cpu_scores, cpu_cells, cpu_pc, retained = census(reference, estimate)
            features, scores, cells, pc, _ = census(reference.to(DEVICE), estimate.to(DEVICE))
            scalar = [waveform.features(r, e) for r, e in zip(reference, estimate)]
            scalar = waveform.WaveformFeatures(*(torch.stack(f) for f in zip(*scalar)))
            expected = values_of(scalar, score_from_features(*scalar))
            singles = [census(r[None].to(DEVICE), e[None].to(DEVICE))[:2] for r, e in zip(reference, estimate)]
            single = {k: torch.cat([values_of(*s)[k] for s in singles]) for k in BUDGET}
            cell = retained[:, :, None, None].expand(cpu_cells.shape[1:])
            changed = {
                "sign": torch.sign(cpu_cells[0]) != torch.sign(cells[0]),
                "exponent": (cpu_cells[0] > 0) != (cells[0] > 0),
                "level": (cpu_cells[1] > 0) != (cells[1] > 0),
                "trunc": cpu_cells[2] != cells[2],
            }
            counts = {k: int((v & cell).sum()) for k, v in changed.items()}
            exponent = changed["exponent"] & cell
            detected = ((cpu_pc > 0.5) != (pc > 0.5)) & retained
            active = (cpu_cells[3] != 0) | (cells[3] != 0) | (cpu_cells[4] != 0) | (cells[4] != 0)
            consequential = exponent & active
            batch_vs_scalar = worst(values_of(features, scores), expected)
            single_vs_scalar = worst(single, expected)
            clipping = [(r > 100, r < 0) for r in (scores.raw.cpu(), expected["raw"])]
            report("decisions and values", family=name, rows=len(reference), retained_frames=int(retained.sum()),
                   retained_cells=int(cell.sum()), changed=counts, consequential_exponent=int(consequential.sum()),
                   sign_changes_with_probability_or_steps=int((changed["sign"] & cell & active).sum()),
                   sign_changes_per_row=(changed["sign"] & cell).flatten(1).sum(1).tolist(),
                   max_abs_signed_db_at_exponent_change=float(cells[0][exponent].abs().max()) if exponent.any() else 0.0,
                   detected_frames_changed=int(detected.sum()), batch_vs_scalar=batch_vs_scalar,
                   single_vs_scalar=single_vs_scalar,
                   cpu_batch_vs_scalar_raw=(cpu_scores.raw - expected["raw"]).abs().max().item())
            # Sign and exponent changes are reported, not asserted: at near ties rounding
            # alone sets the sign of signed_db, and kernels round differently
            # (https://github.com/turian/torch2fmodel/issues/256). A changed exponent
            # matters only where a probability or step is nonzero, which we do assert.
            with self.subTest(name):
                self.assertEqual((counts["trunc"], counts["level"], int(detected.sum())), (0, 0, 0))
                self.assertEqual(int(consequential.sum()), 0)
                self.assertTrue(all(v["within"] for v in batch_vs_scalar.values()), batch_vs_scalar)
                self.assertTrue(all(v["within"] for v in single_vs_scalar.values()), single_vs_scalar)
                self.assertTrue(all(torch.equal(*pair) for pair in zip(*clipping)))

    def test_gradients_against_cpu(self):
        for name in ("random", "blind spots", "hop-periodic", "endpoints"):
            reference, estimate = pcm(*self.families[name])
            grads = []
            for device in ("cpu", DEVICE):
                x = estimate.to(device).detach().clone().requires_grad_()
                raw = batch.score_batch(reference.to(device), x).raw
                grads.append(torch.autograd.grad(raw.sum(), x)[0].cpu())
            cpu, dev = grads
            miss = ~torch.isclose(dev, cpu, atol=GRAD_ATOL, rtol=GRAD_RTOL)
            per_row = miss.flatten(1).sum(1).tolist()
            report("gradient against CPU", family=name, samples=cpu.numel(), outside_budget=int(miss.sum()),
                   outside_budget_per_row=per_row, max_abs=(dev - cpu).abs().max().item(),
                   scale=cpu.abs().max().item())
            if name != "hop-periodic":  # a characterization: https://github.com/turian/torch2fmodel/issues/335
                with self.subTest(name):
                    self.assertEqual(int(miss.sum()), 0)
        # Normalized +1 scores as 32767/32768 but sits on a plateau, so only the latter has a gradient.
        ep_preds, ep_target = (x.to(DEVICE) for x in self.families["endpoints"])
        at_one_scores, at_one_grad = scores_and_gradient(ep_preds, ep_target)
        at_cap_preds = ep_preds.clone()
        at_cap_preds[0, 0, 4000] = 32767 / 32768
        at_cap_scores, at_cap_grad = scores_and_gradient(at_cap_preds, ep_target)
        self.assertTrue(bitwise(at_one_scores, at_cap_scores))
        self.assertEqual(at_one_grad[0, 0, 4000].item(), 0.0)
        self.assertNotEqual(at_cap_grad[0, 0, 4000].item(), 0.0)
        self.assertNotEqual(at_one_grad[0, 0, 4100].item(), 0.0)

    def test_gradcheck_stages(self):
        g = torch.Generator().manual_seed(340)

        def rand(*shape, scale=1.0):
            return (scale * torch.rand(shape, generator=g, dtype=torch.float64)).to(DEVICE)

        constants = excitation._excitation_constants(DEVICE)
        window = power._calibrated_window(DEVICE)
        frames = (3000 * torch.randn((1, 2048), generator=g, dtype=torch.float64)).to(DEVICE)
        spectrum = power._frame_power(frames, window)
        es = excitation._excitation(spectrum, constants).unsmeared.expand(2, 1, 109).contiguous()
        es = es * (0.5 + rand(2, 1, 109))
        state = modulation.ModulationState(es.pow(0.3) * 1.1, es * 0.01, es.pow(0.3))
        t_ret = temporal.mcgill_retention(constants.center, 0.030)
        m_ret = temporal.mcgill_retention(constants.center, 0.050)
        noise = 100 * constants.internal_noise.pow(0.3)
        ehs = 10 ** (2 + 4 * rand(1, 2, 109))
        quieter = ehs * 10 ** (-0.1 - 2 * rand(1, 2, 109))
        stages = {
            "frame power": (lambda x: power._frame_power(x, window), frames),
            "excitation": (lambda x: excitation._excitation(x, constants).unsmeared, spectrum),
            "spreading": (lambda x: excitation._spread(x, constants.center), 1 + rand(1, 109, scale=1e4)),
            "temporal input": (lambda x: temporal._temporal_spread(x, es, t_ret).pattern, es.clone()),
            "modulation": (lambda x: torch.cat(modulation._modulation(x, state, m_ret, noise)[:2]), es.clone()),
            "detection steps": (lambda x: detection._detection(ehs, x).steps, quieter),
            "detection probability": (lambda x: detection._detection(x, quieter).probability, ehs.clone()),
            "raw score": (lambda x: score_from_features(x, x / 20).raw, rand(5, scale=40)),
        }
        reference, estimate = pcm(*(x[:1, :1, :3 * 1024] for x in self.families["random"]))
        whole = (lambda x: batch.score_batch(reference.to(DEVICE), x).raw, estimate.to(DEVICE))
        results = {}
        for name, (f, x) in [*stages.items(), ("whole call", whole)]:
            scale = f(x).detach().abs().max().clamp_min(1e-300)  # unit outputs suit the default tolerances
            for fast in (False, True) if name != "whole call" else (True,):
                try:
                    ok = torch.autograd.gradcheck(lambda y, f=f: f(y) / scale, (x.clone().requires_grad_(),),
                                                  fast_mode=fast)
                except Exception as error:  # noqa: BLE001 - recorded, then asserted below
                    ok = f"{type(error).__name__}: {str(error)[:300]}"
                results[f"{name}, {'fast' if fast else 'default'}"] = ok
        report("gradcheck", results=results)
        self.assertEqual([k for k, v in results.items() if v is not True], [])

    def test_vmap_refuses_as_on_cpu(self):
        preds, target = self.small_device
        with self.assertRaisesRegex(RuntimeError, r"torch\.func\.vmap.*two_f_model_details"):
            torch.func.vmap(lambda p: twof.two_f_model(p, target[0], channel_dim=-2))(preds)
        report("vmap", outcome="torch2fmodel vmap RuntimeError pointing to two_f_model_details, as on CPU (#344)")

    def test_repeated_calls_and_deterministic_mode(self):
        preds, target = self.small_device
        runs = {"batch": (preds, target), "scalar": (preds[:1], target[:1])}
        distinct = {}
        for name, (p, t) in runs.items():
            first = scores_and_gradient(p, t)
            distinct[name] = sum(not all(bitwise(a, b) for a, b in zip(scores_and_gradient(p, t), first))
                                 for _ in range(19))
        report("twenty calls", calls=20, differing_from_first=distinct)
        saved = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            result = outcome(lambda: scores_and_gradient(preds, target), self.expected)
        finally:
            torch.use_deterministic_algorithms(saved)
        report("use_deterministic_algorithms", outcome=result,
               cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
        cache_results = ("same", "same")
        if CUDA:
            cache = torch.backends.cuda.cufft_plan_cache
            cache.clear()
            cold = outcome(lambda: scores_and_gradient(preds, target), self.expected)
            saved_size = cache.max_size
            cache.max_size = 0
            try:
                uncached = outcome(lambda: scores_and_gradient(preds, target), self.expected)
            finally:
                cache.max_size = saved_size
            report("cuFFT plan cache", cleared=cold, disabled=uncached)
            cache_results = cold, uncached
        self.assertEqual(distinct, {"batch": 0, "scalar": 0})
        self.assertTrue(result == "same" or result.startswith("raised"), result)
        self.assertEqual(cache_results, ("same", "same"))

    def test_ambient_state(self):
        preds, target = self.small_device
        cpu_preds, cpu_target = self.small
        cpu_expected = scores_and_gradient(cpu_preds, cpu_target)
        kind = "cuda" if CUDA else "cpu"
        single = tuple(x.float() for x in (preds, target))
        single_expected = scores_and_gradient(*single)
        settings = {
            "autocast float16": (lambda: torch.autocast(kind, dtype=torch.float16), (preds, target), self.expected),
            "autocast bfloat16": (lambda: torch.autocast(kind, dtype=torch.bfloat16), (preds, target), self.expected),
            "autocast float16, float32 inputs": (lambda: torch.autocast(kind, dtype=torch.float16), single,
                                                 single_expected),
            "default dtype float32": (lambda: default_dtype(torch.float32), (preds, target), self.expected),
            "default device, CPU inputs": (lambda: default_device(DEVICE), (cpu_preds, cpu_target), cpu_expected),
            "default device, device inputs": (lambda: default_device(DEVICE), (preds, target), self.expected),
            "TF32 and medium float32 matmul": (fast_float32_matmul, (preds, target), self.expected),
        }
        def within(context, inputs):
            with context():
                return scores_and_gradient(*inputs)

        results = {name: outcome(lambda: within(context, inputs), expected)
                   for name, (context, inputs, expected) in settings.items()}
        report("ambient state", results=results)
        self.assertEqual([k for k, v in results.items() if v != "same" and not v.startswith("raised")], [])

    def test_chunk_frames(self):
        preds, target = self.small_device
        # As in test_gradient_paths.py, the bound is relative to each row's largest derivative.
        bound = 1e-9 * self.expected[1].abs().amax((1, 2), keepdim=True)
        self.assertTrue((bound > 0).any())  # a clipped row has a zero gradient and must keep it

        def compare(chunk):
            scores, gradient = scores_and_gradient(preds, target, chunk_frames=chunk)
            difference = (gradient - self.expected[1]).abs()
            return dict(scores=bitwise(scores, self.expected[0]), gradient=bitwise(gradient, self.expected[1]),
                        max_score=(scores - self.expected[0]).abs().max().item(),
                        max_gradient=difference.max().item(), gradient_in_budget=bool((difference <= bound).all()))

        chunks = {chunk: compare(chunk) for chunk in (1, 3, 7, 64)}
        report("chunk_frames against 16", chunks=chunks)
        # CPU chunk changes already move ordinary scores by ulps (#306), so we
        # hold the device to the preregistered score budget and the gradient bound.
        self.assertTrue(all(c["max_score"] <= BUDGET["clipped"] and c["gradient_in_budget"] for c in chunks.values()),
                        chunks)

        # Control: dropping the test stream's temporal history at each chunk
        # boundary leaves scores in budget, and the gradient bound must catch it.
        boundary = False

        def spread(current, filtered, retention, original=batch._temporal_spread):
            nonlocal boundary
            if boundary and torch.is_grad_enabled():  # the reference stream runs without grad
                filtered, boundary = filtered.detach(), False
            return original(current, filtered, retention)

        def detect(*args, original=batch._detection, **kwargs):
            nonlocal boundary
            boundary = True
            return original(*args, **kwargs)

        with patch.object(batch, "_temporal_spread", spread), patch.object(batch, "_detection", detect):
            mutant = compare(3)
        report("chunk_frames detach control", mutant=mutant)
        self.assertLessEqual(mutant["max_score"], BUDGET["clipped"])
        self.assertFalse(mutant["gradient_in_budget"], mutant)

    @unittest.skipUnless(CUDA, "CUDA memory statistics")
    def test_peak_memory(self):
        g = torch.Generator().manual_seed(328)
        memory = []
        for seconds, chunk in ((4, 16), (8, 16), (8, 64)):
            target = on_grid(0.1 * torch.randn((2, 2, seconds * RATE), generator=g, dtype=torch.float64)).to(DEVICE)
            preds = (target + 0.01 * torch.randn(target.shape, generator=g, dtype=torch.float64).to(DEVICE)).clamp(-1, 1)
            row = dict(channel_seconds=4 * seconds, chunk_frames=chunk)
            for mode in ("forward", "forward and backward"):
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                if mode == "forward":
                    with torch.no_grad():
                        twof.two_f_model(preds, target, channel_dim=-2, chunk_frames=chunk)
                else:
                    scores_and_gradient(preds, target, chunk_frames=chunk)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - base
                row[mode] = dict(peak_mib=peak / 2**20, mib_per_channel_second=peak / 2**20 / (4 * seconds))
            memory.append(row)
        report("peak CUDA memory", rows=memory)
        self.assertTrue(all(row["forward"]["peak_mib"] > 0 for row in memory))

    @unittest.skipUnless(CUDA, "CUDA memory limit")
    def test_out_of_memory_recovery(self):
        g = torch.Generator().manual_seed(329)
        target = on_grid(0.1 * torch.randn((2, 2, 16 * RATE), generator=g, dtype=torch.float64)).to(DEVICE)
        preds = (target + 0.01).clamp(-1, 1)
        gc.collect()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 256 * 2**20) / total)
        try:
            scores_and_gradient(preds, target)
            raised = False
        except torch.cuda.OutOfMemoryError:
            raised = True
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0)
        gc.collect()
        after = torch.cuda.memory_allocated()
        again = outcome(lambda: scores_and_gradient(*self.small_device), self.expected)
        report("forced out-of-memory", raised=raised, baseline=baseline, after=after, next_call=again)
        self.assertEqual((raised, after, again), (True, baseline, "same"))

    def test_batch_composition_and_cross_item_gradients(self):
        preds, target = (x[2:8, :, :36 * 1024].to(DEVICE) for x in self.families["random"])
        full = twof.two_f_model(preds, target, channel_dim=-2)
        perm = torch.randperm(6, generator=torch.Generator().manual_seed(6))
        cases = {
            "rows alone": (torch.cat([twof.two_f_model(preds[i:i + 1], target[i:i + 1], channel_dim=-2)
                                      for i in range(6)]), full),
            "permuted": (twof.two_f_model(preds[perm], target[perm], channel_dim=-2), full[perm]),
            "repeated": (twof.two_f_model(preds[[0, 0, 1, 1]], target[[0, 0, 1, 1]], channel_dim=-2), full[[0, 0, 1, 1]]),
        }
        results = {k: dict(bitwise=bitwise(a, e), max=(a - e).abs().max().item()) for k, (a, e) in cases.items()}
        reference, estimate = pcm(preds, target)  # raw scores keep a gradient where clipping would not
        x = estimate.clone().requires_grad_()
        scores = batch.score_batch(reference, x).raw
        leaks, own = [], []
        for i in range(6):
            gradient, = torch.autograd.grad(scores[i], x, retain_graph=True)
            own.append(gradient[i].abs().max().item())
            gradient[i] = 0
            leaks.append(gradient.abs().max().item())
        # The CPU witness of #306, tuned to the strict Pc > 0.5 test: which side does this device take?
        r = torch.zeros(8193, dtype=torch.int16)
        r[:1025] = 12000 * (2 * ((torch.arange(1025) // 17) % 2) - 1)
        r[2200] = 201
        y = (r.double() / 32768 * float.fromhex("0x1.f5ac24e108cd2p-1")).float()
        y[2048:3072] = 4000 * (2 * ((torch.arange(1024) // 3) % 2) - 1) / 32768
        y[1025], y[1027] = float.fromhex("-0x1.77883p-20"), float.fromhex("-0x1.e74648p-46")
        witness = {}
        for device in ("cpu", DEVICE):
            y, x = y.to(device), (r.float() / 32768).to(device)
            witness[device] = dict(single_chunk_1=twof.two_f_model(y, x, chunk_frames=1).item(),
                                   pair_chunk_1=twof.two_f_model(y.repeat(2, 1), x.repeat(2, 1), chunk_frames=1).tolist(),
                                   single_chunk_16=twof.two_f_model(y, x).item())
        report("batch composition", results=results, cross_item_max=max(leaks), own_min=min(own),
               issue_306_witness=witness)
        self.assertTrue(all(r["max"] <= BUDGET["clipped"] for r in results.values()), results)
        self.assertEqual(max(leaks), 0.0)
        self.assertGreater(min(own), 0.0)

    @unittest.skipUnless(
        importlib.util.find_spec("torchmetrics") is not None,
        "requires torch2fmodel[metrics]",
    )
    def test_metric_on_device(self):
        preds, target = self.small_device
        metric = twof.TwoFModel(channel_dim=-2).to(DEVICE)
        reference = twof.TwoFModel(channel_dim=-2)
        for m, (p, t) in ((metric, (preds, target)), (reference, self.small)):
            m.update(p[:2], t[:2])
            m(p[2:], t[2:])
        state = (metric.sum_score.device.type, metric.sum_score.dtype, metric.total.dtype)
        value, expected = metric.compute(), reference.compute()
        rejected = []
        if CUDA:
            before = metric.sum_score.clone(), metric.total.clone()
            for p, t, kind, message in (
                (self.small[0], self.small[1], RuntimeError, r"preds and target are on cpu\. Move TwoFModel"),
                (preds, self.small[1], ValueError, "Both inputs must share a CPU or CUDA device"),
            ):
                with self.assertRaisesRegex(kind, message) as caught:
                    metric.update(p, t)
                rejected.append(str(caught.exception))
            unchanged = torch.equal(metric.sum_score, before[0]) and torch.equal(metric.total, before[1])
            cpu_receiver = twof.TwoFModel(channel_dim=-2)
            cpu_receiver.merge_state(metric)
            self.assertEqual(cpu_receiver.sum_score.device.type, "cpu")
            self.assertEqual(cpu_receiver.total.device.type, "cpu")
            self.assertEqual(metric.sum_score.device.type, "cuda")
            self.assertEqual(metric.total.device.type, "cuda")
            cpu_receiver.update(self.small[0][:1], self.small[1][:1])
            self.assertEqual(cpu_receiver.total.item(), metric.total.item() + 1)
            self.assertEqual(cpu_receiver.sum_score.device.type, "cpu")
        else:
            unchanged = True
        torch.nn.ModuleList([metric]).half()
        half, total = metric.sum_score.dtype, metric.sum_score.item()
        moved = metric.to("cpu").sum_score.item() == total
        metric.reset()
        report("metric", state=[str(s) for s in state], difference=(value.cpu() - expected).abs().item(),
               rejected=rejected, unchanged=unchanged, after_half=str(half), moved_back_exact=moved,
               after_reset=[metric.sum_score.item(), metric.total.item()])
        self.assertEqual(state, (DEVICE.split(":")[0], torch.float64, torch.long))
        self.assertLessEqual((value.cpu() - expected).abs().item(), BUDGET["clipped"])
        self.assertEqual(len(rejected), 2 if CUDA else 0)
        self.assertTrue(unchanged and moved)
        self.assertEqual((half, metric.sum_score.item(), metric.total.item()), (torch.float64, 0.0, 0))

    def test_validation_matches_cpu(self):
        preds, target = (x[:2, :, :8192] for x in self.families["random"])

        def cases(device):
            p, t = preds.to(device), target.to(device)
            bad = p.clone()
            bad[0, 0, 7] = float("nan")
            inf, out = p.clone(), p.clone()
            inf[1, 1, 9], out[0, 1, 3] = float("inf"), 1.0 + 2**-52
            return {
                "nan": lambda: twof.two_f_model(bad, t, channel_dim=-2),
                "inf": lambda: twof.two_f_model(inf, t, channel_dim=-2),
                "out of range": lambda: twof.two_f_model(out, t, channel_dim=-2),
                "float16": lambda: twof.two_f_model(p.half(), t.half(), channel_dim=-2),
                "int16": lambda: twof.two_f_model(p.short(), t, channel_dim=-2),
                "shape": lambda: twof.two_f_model(p[..., 1:], t, channel_dim=-2),
                "chunk_frames": lambda: twof.two_f_model(p, t, channel_dim=-2, chunk_frames=0),
                "sparse": lambda: twof.two_f_model(p[0].to_sparse(), t[0].to_sparse(), channel_dim=-2),
                "sparse, chunk_frames": lambda: twof.two_f_model(p[0].to_sparse(), t[0], chunk_frames=0),
                "nested": lambda: twof.two_f_model(torch.nested.nested_tensor([p[0, 0], p[1, 0, :99]]),
                                                   torch.nested.nested_tensor([t[0, 0], t[1, 0, :99]])),
            }

        def raised(call):
            try:
                call()
            except Exception as error:  # noqa: BLE001 - the type and message are compared
                return type(error).__name__, str(error)
            return None

        on_cpu = {k: raised(v) for k, v in cases("cpu").items()}
        on_device = {k: raised(v) for k, v in cases(DEVICE).items()}
        p, t = preds.to(DEVICE), target.to(DEVICE)
        contiguous = twof.two_f_model(p, t, channel_dim=-2)
        views = {
            "transposed storage": twof.two_f_model(p.transpose(-1, -2).contiguous().transpose(-1, -2), t, channel_dim=-2),
            "channel_dim=0 view": twof.two_f_model(p.movedim(1, 0), t.movedim(1, 0), channel_dim=0),
        }
        strided = (twof.two_f_model(p[..., ::2], t[..., ::2], channel_dim=-2),
                   twof.two_f_model(p[..., ::2].contiguous(), t[..., ::2].contiguous(), channel_dim=-2))
        mixed = raised(lambda: twof.two_f_model(p, target, channel_dim=-2)) if CUDA else None
        report("validation", on_cpu=on_cpu, on_device=on_device, mixed_devices=mixed,
               views_bitwise={k: bitwise(v, contiguous) for k, v in views.items()},
               strided_bitwise=bitwise(*strided))
        self.assertEqual(on_device, on_cpu)
        self.assertNotIn(None, on_cpu.values())
        self.assertTrue(all(bitwise(v, contiguous) for v in views.values()) and bitwise(*strided))
        if CUDA:
            self.assertEqual(mixed, ("ValueError", "Both inputs must share a CPU or CUDA device"))

    def test_threads_and_streams(self):
        preds, target = self.small_device
        jobs = [(preds[i % 4:i % 4 + 1], target[i % 4:i % 4 + 1]) for i in range(8)]
        serial = [scores_and_gradient(*job) for job in jobs]
        with ThreadPoolExecutor(max_workers=2) as pool:
            threaded = list(pool.map(lambda job: scores_and_gradient(*job), jobs))
        same = [all(bitwise(a, b) for a, b in zip(s, c)) for s, c in zip(serial, threaded)]
        stream = None
        if CUDA:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                result = scores_and_gradient(preds, target)
            torch.cuda.current_stream().wait_stream(side)
            stream = all(bitwise(a, b) for a, b in zip(result, self.expected))
        report("threads and streams", threads=2, jobs=8, bitwise=same, side_stream=stream)
        self.assertTrue(all(same))
        self.assertIn(stream, (None, True))


def derivative_inputs():
    """Normalized [B, C, T] (reference, degraded) without periodic ties, by name."""
    g = torch.Generator().manual_seed(442)

    def noise(*shape):
        return torch.randn(shape, generator=g, dtype=torch.float64)

    def pair(*shape):
        reference = on_grid((0.1 * noise(*shape)).clamp(-1, 1))
        return reference, (0.6 * reference + 0.01 * noise(*shape)).clamp(-1, 1)

    n = 27 * 1024  # long enough for the modulation feature
    mono, stereo = pair(2, 1, n), pair(2, 2, n)
    silent_row = tuple(x.clone() for x in pair(2, 1, n))
    silent_row[0][1] = 0
    loud = on_grid((0.5 * noise(2, 1, n)).clamp(-1, 1))
    return {
        "mono": mono,
        "stereo": stereo,
        "silent reference in one row": silent_row,
        "silent estimate": (mono[0][:1], torch.zeros(1, 1, n, dtype=torch.float64)),
        "full scale": (loud, (1.6 * loud + 0.01 * noise(2, 1, n)).clamp(-1, 1)),
        "4,096 samples": pair(2, 1, 4096),
        "one sample": pair(1, 1, 1),
    }


def derivatives(reference, degraded, extra=lambda x: 0):
    """Raw-score derivatives of every order and mode that we support, on the inputs' device.

    extra(x) is added to the score of each row, to plant a mistake.
    """
    rows = len(reference)
    g = torch.Generator().manual_seed(7)
    u, v = (0.01 * torch.randn(degraded.shape, generator=g, dtype=torch.float64).to(degraded) for _ in range(2))
    weight = torch.linspace(1, 2, rows, dtype=torch.float64).to(degraded)

    def raw_scores(x):
        return twof.two_f_model_details(reference=reference, degraded=x, channel_dim=1).raw + extra(x)

    def score(x):
        return raw_scores(x) @ weight

    def push(f, direction):
        return lambda x: jvp(f, (x,), (direction,))[1]

    x = degraded.clone().requires_grad_()
    raw = raw_scores(x)
    out = {"score": raw.detach()}
    if not raw.requires_grad:
        return out
    first, = torch.autograd.grad(raw @ weight, x, create_graph=True)
    out["first"] = first.detach()
    if first.requires_grad:
        second, = torch.autograd.grad((first * v).sum(), x, create_graph=True)
        out["Hessian-vector"] = second.detach()
        out["third"] = torch.autograd.grad((second * u).sum(), x)[0] if second.requires_grad else second.detach()
    # One batched call per order, as torch.autograd.functional.jacobian(vectorize=True) makes.
    cotangents = torch.eye(rows, dtype=torch.float64).to(degraded)
    x = degraded.clone().requires_grad_()
    raw = raw_scores(x)
    each, = torch.autograd.grad(raw, x, cotangents, is_grads_batched=True, create_graph=True)
    out["batched first"] = each.detach()
    if each.requires_grad:
        out["second after batched first"], = torch.autograd.grad((each * v).sum(), x)
    for reentrant in (False, True):
        x = degraded.clone().requires_grad_()
        checkpoint(score, x, use_reentrant=reentrant).backward()
        out[f"checkpoint, reentrant={reentrant}"] = x.grad
    out["forward"] = push(score, v)(degraded)
    out["forward over forward"] = push(push(score, v), u)(degraded)
    out["forward over reverse"] = push(grad(score), v)(degraded)
    return out


# Largest CPU-versus-CUDA difference relative to the largest entry of the whole tensor.
# The second-order limit is the one of tools/cuda_audit.py for float64.
DERIVATIVE_RTOL = {"first": 1e-6, "second": 1e-5, "third": 1e-4}
ORDER = {"Hessian-vector": "second", "second after batched first": "second", "forward over forward": "second",
         "forward over reverse": "second", "third": "third"}


def derivative_gaps(actual, expected):
    """Return {name: (relative gap, limit)}, comparing finite patterns and zeros exactly."""
    gaps = {}
    assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
    for name, want in expected.items():
        got = actual[name].cpu()
        if not (got.isfinite().all() and want.isfinite().all()):
            gap = math.inf
        elif not want.any():
            gap = 0.0 if not got.any() else math.inf
        elif name == "score":
            gap = (got - want).abs().max().item() / BUDGET["raw"] * DERIVATIVE_RTOL["first"]
        else:
            gap = ((got - want).abs().max() / want.abs().max()).item()
        gaps[name] = gap, DERIVATIVE_RTOL[ORDER.get(name, "first")]
    return gaps


@unittest.skipUnless(DEVICE, "CUDA is unavailable and TORCH2FMODEL_STRESS_DEVICE is unset")
class CudaDerivatives(unittest.TestCase):
    """Higher derivatives, forward mode, batched derivatives and checkpoints on the device."""

    ORDERS = 3

    def outside(self, inputs, expected, **planted):
        gaps = derivative_gaps(derivatives(*(x.to(DEVICE) for x in inputs), **planted), expected)
        return gaps, [k for k, (gap, limit) in gaps.items() if not gap <= limit]

    def test_every_order_and_mode_against_cpu(self):
        for name, inputs in derivative_inputs().items():
            with self.subTest(name):
                expected = derivatives(*inputs)
                gaps, outside = self.outside(inputs, expected)
                report("derivatives against CPU", inputs=name, gaps={k: g for k, (g, _) in gaps.items()},
                       scale={k: v.abs().max().item() for k, v in expected.items()})
                self.assertEqual(outside, [], gaps)
                if "Hessian-vector" in expected:
                    # Forward mode must agree with reverse mode: both devices could share a forward-mode mistake.
                    want = expected["Hessian-vector"]
                    gap = (expected["forward over reverse"] - want).abs().max()
                    self.assertLessEqual(gap, DERIVATIVE_RTOL["second"] * want.abs().max())
                if name == "mono":
                    self.assertTrue(all(v.any() for v in expected.values()))
                    # Control: this term is zero here, and so are its first and third derivatives.
                    here = inputs[1].to(DEVICE)
                    planted = self.outside(inputs, expected, extra=lambda x: (x - here).square().sum((1, 2)))[1]
                    self.assertEqual(set(planted), {k for k, order in ORDER.items() if order == "second"})

    def test_forward_mode_against_reverse_mode(self):
        """A mistake in forward mode alone must show on one device, without the CPU as reference."""
        def gap(inputs):
            out = derivatives(*(x.to(DEVICE) for x in inputs))
            want = out["Hessian-vector"]
            return ((out["forward over reverse"] - want).abs().max() / want.abs().max()).item()

        backward = modulation._SafePow03Backward
        ordinary_jvp = backward.jvp

        def without_second_derivative(ctx, dscale, des, dout):
            return ordinary_jvp(ctx, dscale, None, dout)

        for name in ("mono", "stereo"):
            with self.subTest(name):
                inputs = derivative_inputs()[name]
                ordinary = gap(inputs)
                with patch.object(backward, "jvp", staticmethod(without_second_derivative)):
                    planted = gap(inputs)
                report("forward mode against reverse mode", inputs=name, gap=ordinary, planted=planted)
                self.assertLess(ordinary, DERIVATIVE_RTOL["second"])
                self.assertGreater(planted, 100 * DERIVATIVE_RTOL["second"])

    def test_each_order_against_differences_of_the_one_before(self):
        g = torch.Generator().manual_seed(4)
        reference, noise, v = (torch.randn(1, 1, 27 * 1024, generator=g, dtype=torch.float64).to(DEVICE)
                               for _ in range(3))
        reference, v = 0.1 * reference.clamp(-10, 10), 0.01 * v
        degraded = 0.6 * reference + 0.01 * noise

        def along(t, skew=0.0):
            """The score and its derivatives at degraded + t * v, along v."""
            t = torch.tensor(t, dtype=torch.float64, device=DEVICE, requires_grad=True)
            x = degraded + t * v
            x = x + skew * (x - x.detach())
            out = [twof.two_f_model_details(reference=reference, degraded=x, channel_dim=1).raw.sum()]
            for _ in range(self.ORDERS):
                out.append(torch.autograd.grad(out[-1], t, create_graph=True)[0])
            return torch.stack(out).detach().cpu()

        def gaps(skew=0.0):
            h = 1e-5
            want = (along(h, skew) - along(-h, skew))[:-1] / (2 * h)
            self.assertTrue((want.abs() > 1e-5).all(), want)
            return ((along(0.0, skew)[1:] - want) / want).abs().tolist()

        ordinary, planted = gaps(), gaps(1e-3)
        report("derivatives against differences", gaps=ordinary, planted=planted)
        self.assertLess(max(ordinary), 1e-5)
        self.assertGreater(min(planted), 5e-4)

    def test_vmap_refuses_under_other_transforms(self):
        reference, degraded = (x.to(DEVICE) for x in derivative_inputs()["4,096 samples"])
        for scorer in (twof.two_f_model_details, two_f_model_details_straight_through):
            def score(x, r):
                return scorer(reference=r, degraded=x, channel_dim=0).raw

            for name, call in {
                "vmap": lambda: vmap(score)(degraded, reference),
                "vmap of grad": lambda: vmap(grad(score))(degraded, reference),
                "grad of vmap": lambda: grad(lambda x: vmap(score)(x, reference).sum())(degraded),
                "vmap of jvp": lambda: vmap(lambda x, r: jvp(lambda y: score(y, r), (x,), (x,))[1])(degraded, reference),
                "vmap of the reference": lambda: vmap(score, in_dims=(None, 0))(degraded[0], reference),
            }.items():
                with self.subTest(name, scorer=scorer.__name__), self.assertRaisesRegex(
                        RuntimeError, r"does not support torch\.func\.vmap"):
                    call()


if __name__ == "__main__":
    unittest.main()
