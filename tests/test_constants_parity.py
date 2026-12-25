"""CPU structural checks and exact 0-ULP CPU-vs-CUDA parity for constant tables.

Regression coverage for https://github.com/turian/torch2fmodel/issues/428.
"""

import importlib.util
import unittest
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import _basic_bands, batch, excitation, power, temporal

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


def _clear_all_caches() -> None:
    power._calibrated_window_cpu.cache_clear()
    power._calibrated_window_cuda.cache_clear()
    excitation._excitation_constants_cpu.cache_clear()
    excitation._excitation_constants_cuda.cache_clear()
    excitation._spread_lower_cpu.cache_clear()
    excitation._spread_lower_cuda.cache_clear()
    excitation._basic_upper_base_cpu.cache_clear()
    excitation._basic_upper_base_cuda.cache_clear()
    temporal._basic_retention_cpu.cache_clear()
    temporal._basic_retention_cuda.cache_clear()
    batch._noise_weight_cpu.cache_clear()
    batch._noise_weight_cuda.cache_clear()


def _collect_constant_tables(device, *, include_metric: bool = True) -> dict[str, torch.Tensor]:
    """Return every fixed lookup table built by torch2fmodel on device."""
    target = torch.device(device)
    constants = excitation._excitation_constants(target)
    spread_lower = excitation._spread_lower(109, target)
    tables: dict[str, torch.Tensor] = {
        "_basic_bands.BANDS_HZ": torch.tensor(_basic_bands.BANDS_HZ, dtype=torch.float64, device=target),
        "power._calibrated_window": power._calibrated_window(target),
        "excitation._excitation_constants.center": constants.center,
        "excitation._excitation_constants.gain": constants.gain,
        "excitation._excitation_constants.band_bins": constants.band_bins,
        "excitation._excitation_constants.band_weights": constants.band_weights,
        "excitation._excitation_constants.internal_noise": constants.internal_noise,
        "excitation._excitation_constants.normalization": constants.normalization,
        "temporal.retention_030": temporal.mcgill_retention(constants.center, 0.030),
        "temporal.retention_050": temporal.mcgill_retention(constants.center, 0.050),
        "temporal._basic_retention_030": temporal._basic_retention(0.030, target),
        "temporal._basic_retention_050": temporal._basic_retention(0.050, target),
        "batch.noise_weight": batch._noise_weight(target),
        "excitation._basic_upper_base": excitation._basic_upper_base(target),
        "excitation._spread_lower.lower_sum": spread_lower.lower_sum,
        "excitation._spread_lower.lower_transfer": spread_lower.lower_transfer,
    }
    if include_metric and HAS_TORCHMETRICS:
        metric = twof.TwoFModel().to(target)
        tables["TwoFModel.sum_score"] = metric.sum_score
        tables["TwoFModel.total"] = metric.total
    return tables


def _max_ulp_diff_f64(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int, int]:
    """Return (mismatches, max_ulp, first_flat_index) for two CPU float64 tensors."""
    a_flat = a.contiguous().reshape(-1)
    b_flat = b.contiguous().reshape(-1)
    a_bits = a_flat.view(torch.int64)
    b_bits = b_flat.view(torch.int64)
    diff_mask = a_bits != b_bits
    mismatches = int(diff_mask.sum().item())
    if mismatches == 0:
        return 0, 0, -1
    first = int(diff_mask.nonzero(as_tuple=False)[0].item())
    # Ordered sign-magnitude to two's-complement mapping for finite IEEE-754 binary64.
    sign_mask = -(1 << 63)
    a_ord = torch.where(a_bits < 0, sign_mask - a_bits, a_bits)
    b_ord = torch.where(b_bits < 0, sign_mask - b_bits, b_bits)
    max_ulp = int((a_ord[diff_mask] - b_ord[diff_mask]).abs().max().item())
    return mismatches, max_ulp, first


class ConstantTablesCPU(unittest.TestCase):
    def test_shapes_dtypes_and_determinism(self):
        first = _collect_constant_tables("cpu")
        second = _collect_constant_tables("cpu")

        expected_shapes = {
            "_basic_bands.BANDS_HZ": (109, 3),
            "power._calibrated_window": (2048,),
            "excitation._excitation_constants.center": (109,),
            "excitation._excitation_constants.gain": (1025,),
            "excitation._excitation_constants.internal_noise": (109,),
            "excitation._excitation_constants.normalization": (109,),
            "temporal.retention_030": (109,),
            "temporal.retention_050": (109,),
            "temporal._basic_retention_030": (109,),
            "temporal._basic_retention_050": (109,),
            "batch.noise_weight": (109,),
            "excitation._basic_upper_base": (109,),
            "excitation._spread_lower.lower_sum": (109,),
            "excitation._spread_lower.lower_transfer": (109, 109),
        }
        for name, shape in expected_shapes.items():
            tensor = first[name]
            self.assertEqual(tensor.device.type, "cpu", name)
            self.assertEqual(tensor.dtype, torch.float64, name)
            self.assertEqual(tuple(tensor.shape), shape, name)
            self.assertTrue(torch.isfinite(tensor).all(), name)
            self.assertTrue(torch.equal(tensor, second[name]), name)

        bins = first["excitation._excitation_constants.band_bins"]
        weights = first["excitation._excitation_constants.band_weights"]
        self.assertEqual(bins.dtype, torch.int64)
        self.assertEqual(weights.dtype, torch.float64)
        self.assertEqual(bins.shape, weights.shape)
        self.assertEqual(bins.size(0), 109)
        self.assertTrue(torch.isfinite(weights).all())

        # _basic_retention matches public mcgill_retention at 0 ULP on CPU.
        self.assertTrue(torch.equal(first["temporal._basic_retention_030"], first["temporal.retention_030"]))
        self.assertTrue(torch.equal(first["temporal._basic_retention_050"], first["temporal.retention_050"]))

        # Independent recomputation on CPU float64 matches the cached tables bit-for-bit.
        expected_window = (
            torch.hann_window(2048, periodic=False, dtype=torch.float64, device="cpu")
            * power._calibration_gain()
        )
        self.assertTrue(torch.equal(first["power._calibrated_window"], expected_window))
        expected_noise_weight = 100 * first["excitation._excitation_constants.internal_noise"].pow(0.3)
        self.assertTrue(torch.equal(first["batch.noise_weight"], expected_noise_weight))

    def test_cpu_cache_reuse_and_ambient_isolation(self):
        baseline = {k: v.clone() for k, v in _collect_constant_tables("cpu", include_metric=False).items()}
        saved_dtype = torch.get_default_dtype()
        _clear_all_caches()
        try:
            torch.set_default_dtype(torch.float32)
            # A context, not set_default_device(None): on Torch 2.8 that call leaves
            # torch.get_default_device() raising AttributeError in later tests.
            with torch.device("meta"), torch.inference_mode(), torch.amp.autocast(device_type="cpu", enabled=True, dtype=torch.bfloat16):
                warmed = _collect_constant_tables("cpu", include_metric=False)
        finally:
            torch.set_default_dtype(saved_dtype)

        for name, expected in baseline.items():
            actual = warmed[name]
            self.assertEqual(actual.device.type, "cpu", name)
            self.assertEqual(actual.dtype, expected.dtype, name)
            self.assertTrue(torch.equal(actual, expected), name)

        # Cached private tables must never become inference tensors even when first warmed in inference_mode.
        cached_tensors = [
            power._calibrated_window("cpu"),
            *excitation._excitation_constants("cpu"),
            *excitation._spread_lower(109, "cpu"),
            excitation._basic_upper_base("cpu"),
            temporal._basic_retention(0.030, "cpu"),
            temporal._basic_retention(0.050, "cpu"),
            batch._noise_weight("cpu"),
        ]
        for tensor in cached_tensors:
            self.assertFalse(tensor.is_inference())
            self.assertFalse(tensor.requires_grad)

        # Subsequent calls hit the CPU caches without rebuilding tensors.
        self.assertIs(power._calibrated_window("cpu"), power._calibrated_window(torch.device("cpu")))
        self.assertIs(excitation._excitation_constants("cpu"), excitation._excitation_constants(torch.device("cpu")))
        self.assertIs(temporal._basic_retention(0.030, "cpu"), temporal._basic_retention(0.030, torch.device("cpu")))
        self.assertIs(batch._noise_weight("cpu"), batch._noise_weight(torch.device("cpu")))

        # A differentiable forward + backward pass succeeds after warming caches in inference_mode.
        g = torch.Generator().manual_seed(428)
        ref = torch.randint(-12000, 12001, (1, 1, 4096), generator=g, dtype=torch.int16)
        tst = (ref.double() * 0.5).detach().requires_grad_()
        raw = batch.score_batch(ref, tst).raw
        grad, = torch.autograd.grad(raw.sum(), tst)
        self.assertTrue(torch.isfinite(raw).all())
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 0.0)

    def test_ulp_helper_detects_single_ulp_drift(self):
        base = power._calibrated_window("cpu").clone()
        perturbed = base.clone()
        perturbed[89] = torch.nextafter(perturbed[89], torch.tensor(float("inf"), dtype=torch.float64))
        self.assertEqual(_max_ulp_diff_f64(base, base), (0, 0, -1))
        self.assertEqual(_max_ulp_diff_f64(base, perturbed), (1, 1, 89))

    def test_batch_precursors_uses_cached_tables(self):
        g = torch.Generator().manual_seed(429)
        ref = torch.randint(-6000, 6001, (1, 1, 4096), generator=g, dtype=torch.int16)
        tst = ref.double() + 50.0
        observed = {}

        orig_frame_power = batch._frame_power
        orig_excitation = batch._excitation
        orig_temporal = batch._temporal_spread
        orig_mod = batch._modulation

        def rec_frame_power(frame, window):
            observed.setdefault("window", window)
            return orig_frame_power(frame, window)

        def rec_excitation(pwr, constants):
            observed.setdefault("constants", constants)
            return orig_excitation(pwr, constants)

        def rec_temporal(es, prev, retention):
            observed.setdefault("temporal_retention", retention)
            return orig_temporal(es, prev, retention)

        def rec_mod(ref_es, tst_es, ref_st, tst_st, retention, noise_weight):
            observed.setdefault("modulation_retention", retention)
            observed.setdefault("noise_weight", noise_weight)
            return orig_mod(ref_es, tst_es, ref_st, tst_st, retention, noise_weight)

        with (
            patch.object(batch, "_frame_power", rec_frame_power),
            patch.object(batch, "_excitation", rec_excitation),
            patch.object(batch, "_temporal_spread", rec_temporal),
            patch.object(batch, "_modulation", rec_mod),
        ):
            batch.features_batch(ref, tst)

        self.assertIs(observed["window"], power._calibrated_window("cpu"))
        self.assertIs(observed["constants"], excitation._excitation_constants("cpu"))
        self.assertIs(observed["temporal_retention"], temporal._basic_retention(0.030, "cpu"))
        self.assertIs(observed["modulation_retention"], temporal._basic_retention(0.050, "cpu"))
        self.assertIs(observed["noise_weight"], batch._noise_weight("cpu"))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class ConstantTablesCUDA(unittest.TestCase):
    def test_cuda_tables_match_cpu_at_zero_ulp(self):
        cpu_tables = _collect_constant_tables("cpu")
        cuda_tables = _collect_constant_tables("cuda")
        self.assertEqual(set(cuda_tables), set(cpu_tables))

        for name, cpu_tensor in cpu_tables.items():
            cuda_tensor = cuda_tables[name]
            self.assertEqual(cuda_tensor.device.type, "cuda", name)
            self.assertEqual(cuda_tensor.dtype, cpu_tensor.dtype, name)
            self.assertEqual(cuda_tensor.shape, cpu_tensor.shape, name)
            cuda_on_cpu = cuda_tensor.detach().cpu()
            if cpu_tensor.dtype == torch.float64:
                mismatches, max_ulp, first_idx = _max_ulp_diff_f64(cpu_tensor, cuda_on_cpu)
                self.assertEqual(
                    mismatches,
                    0,
                    f"{name}: {mismatches} mismatches, max_ulp={max_ulp}, first_index={first_idx}",
                )
            self.assertTrue(torch.equal(cuda_on_cpu, cpu_tensor), name)

    def test_cuda_cache_reuse_device_normalization_and_ambient_isolation(self):
        idx = torch.cuda.current_device()
        dev_indexed = torch.device("cuda", idx)

        _clear_all_caches()
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=True, dtype=torch.float16):
            w_first = power._calibrated_window("cuda")
            c_first = excitation._excitation_constants("cuda")
            s_first = excitation._spread_lower(109, "cuda")
            u_first = excitation._basic_upper_base("cuda")
            r30_first = temporal._basic_retention(0.030, "cuda")
            r50_first = temporal._basic_retention(0.050, "cuda")
            nw_first = batch._noise_weight("cuda")

        # Repeated calls with "cuda" and explicit "cuda:<idx>" return the exact same cached tensors.
        self.assertIs(w_first, power._calibrated_window(dev_indexed))
        self.assertIs(c_first, excitation._excitation_constants(dev_indexed))
        self.assertIs(s_first, excitation._spread_lower(109, dev_indexed))
        self.assertIs(u_first, excitation._basic_upper_base(dev_indexed))
        self.assertIs(r30_first, temporal._basic_retention(0.030, dev_indexed))
        self.assertIs(r50_first, temporal._basic_retention(0.050, dev_indexed))
        self.assertIs(nw_first, batch._noise_weight(dev_indexed))

        for tensor in (w_first, *c_first, *s_first, u_first, r30_first, r50_first, nw_first):
            self.assertEqual(tensor.device, dev_indexed)
            self.assertFalse(tensor.is_inference())
            self.assertFalse(tensor.requires_grad)

        # Differentiable CUDA forward + backward succeeds after warming caches under inference_mode.
        g = torch.Generator().manual_seed(430)
        ref = torch.randint(-12000, 12001, (1, 1, 4096), generator=g, dtype=torch.int16).to(dev_indexed)
        tst = (ref.double() * 0.5).detach().requires_grad_()
        raw = batch.score_batch(ref, tst).raw
        grad, = torch.autograd.grad(raw.sum(), tst)
        self.assertTrue(torch.isfinite(raw).all())
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 0.0)

    def test_cuda_mcgill_retention_fresh_output_and_autograd(self):
        center_cpu = excitation._excitation_constants("cpu").center
        center_cuda = excitation._excitation_constants("cuda").center

        # Public mcgill_retention on CUDA returns a fresh tensor matching CPU at 0 ULP.
        ret_a = temporal.mcgill_retention(center_cuda, 0.030)
        ret_b = temporal.mcgill_retention(center_cuda, 0.030)
        self.assertIsNot(ret_a, ret_b)
        self.assertIsNot(ret_a, temporal._basic_retention(0.030, "cuda"))
        ret_a.zero_()
        self.assertTrue(torch.equal(temporal.mcgill_retention(center_cuda, 0.030).cpu(),
                                    temporal.mcgill_retention(center_cpu, 0.030)))
        self.assertTrue(torch.equal(temporal._basic_retention(0.030, "cuda").cpu(),
                                    temporal._basic_retention(0.030, "cpu")))

        # Passing requires_grad=True CUDA center_hz preserves gradients.
        grad_center = center_cuda.detach().clone().requires_grad_()
        ret_grad = temporal.mcgill_retention(grad_center, 0.050)
        self.assertTrue(ret_grad.requires_grad)
        grad, = torch.autograd.grad(ret_grad.sum(), grad_center)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
