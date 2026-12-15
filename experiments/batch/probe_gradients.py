"""Localize waveform derivative differences across the scalar and fixed-length batch scorers."""
import argparse
import json
from unittest.mock import patch

import torch

import torch2fmodel as twof
import torch2fmodel.batch as batch
from torch2fmodel import waveform
from verify import mixed_fixture


def observed(reference, test, *, batched, device, active):
    records = {}
    provider = batch if batched else waveform
    temporal_name = "_temporal_spread" if batched else "temporal_spread"
    modulation_name = "_modulation" if batched else "mcgill_modulation"
    temporal = getattr(provider, temporal_name)
    modulation = getattr(provider, modulation_name)

    def save(name, value, both_streams):
        if batched:
            value = value[:, active] if both_streams else value[active]
        records.setdefault(name, []).append(value.detach())

    def observe_temporal(es, *args):
        result = temporal(es, *args)
        save("temporal max", result.filtered - es, True)
        return result

    def observe_modulation(es, prior, *args):
        result = modulation(es, prior, *args)
        c = result.state.compressed
        save("envelope change", c if prior is None else c - prior.compressed, True)
        ref, tst = result.pattern.unbind(0)
        save("modulation difference", tst - ref, False)
        return result

    if batched:
        reference = reference.to(device)
        test = test.to(device)
    else:
        reference, test = reference[active], test[active]
    test = test.detach().requires_grad_()
    with patch.object(provider, temporal_name, observe_temporal), patch.object(provider, modulation_name, observe_modulation), \
            patch.object(provider, "score_from_features", wraps=provider.score_from_features) as calibrate:
        head = (twof.score_batch if batched else twof.score)(reference, test)
    calibrate.assert_called_once()
    modulation_value, adb_value = calibrate.call_args.args
    position = active if batched else 0
    gradients = {}
    for name, value in (("AvgModDiff1B", modulation_value), ("ADBB", adb_value), ("raw", head.raw)):
        grad, = torch.autograd.grad(value.flatten()[position], test, retain_graph=name != "raw")
        if batched:
            if grad[1-active].count_nonzero().item():
                raise ValueError(f"{name} gradient leaked into neighboring example")
            grad = grad[active]
        gradients[name] = grad.detach().cpu()
    return ({k: torch.stack(v).cpu() for k, v in records.items()}, gradients, head.raw.flatten()[position].item())


def asymmetric():
    # Floating test PCM counts with different per-channel gains and independent
    # broadband disturbances break the sustained fixture's exact symmetries.
    rng = torch.Generator().manual_seed(127)
    reference = torch.randint(-12000, 12001, (2, 2, 32768), generator=rng, dtype=torch.int16)
    disturbance = torch.randint(-700, 701, reference.shape, generator=rng, dtype=torch.int16)
    gains = torch.tensor([0.76, 0.89], dtype=torch.float64).view(1, 2, 1)
    return reference, reference.double() * gains + disturbance


def compare(label, reference, test, device, active=0):
    single, scalar_grads, scalar_score = observed(reference, test, batched=False, device=device, active=active)
    multi, batched_grads, batch_score = observed(reference, test, batched=True, device=device, active=active)
    report = dict(fixture=label, device=device, active=active, scalar_raw=scalar_score, batch_raw=batch_score,
                  branch_changes={}, gradients={})
    for name, cpu in single.items():
        actual = multi[name][:len(cpu)]
        changed = (cpu.sign() != actual.sign()).nonzero()
        if len(changed):
            coord = tuple(changed[0].tolist())
            report["branch_changes"][name] = dict(count=len(changed), first=coord,
                                                  scalar=cpu[coord].item(), batch=actual[coord].item())
    for name, baseline in scalar_grads.items():
        actual = batched_grads[name]
        diff = (baseline - actual).abs()
        index = torch.unravel_index(diff.argmax(), diff.shape)
        mismatched = ~torch.isclose(baseline, actual, atol=1e-10, rtol=1e-6)
        report["gradients"][name] = dict(failed=mismatched.sum().item(), max_abs=diff[index].item(),
                                         index=[a.item() for a in index], scalar=baseline[index].item(),
                                         batch=actual[index].item())
    if label == "sustained":
        direction = test[active, 0, :1024]
        report["preroll_derivative"] = [(g["raw"][0, :1024] * direction).sum().item()
                                        for g in (scalar_grads, batched_grads)]
    # Keep the historical full-vector trial visible even where absolute-value
    # ties cause different backend subgradients. Preserve its original budget.
    report["full_gradient_trial"] = "FAIL" if report["gradients"]["raw"]["failed"] else "PASS"
    print(json.dumps(report, allow_nan=False), flush=True)
    if label == "sustained":
        if report["gradients"]["ADBB"]["failed"]:
            raise ValueError("Sustained ADB gradient changed")
        if report["full_gradient_trial"] == "FAIL" and not (
            report["gradients"]["AvgModDiff1B"]["failed"] and
            report["branch_changes"].keys() & {"modulation difference", "envelope change"}
        ):
            raise ValueError("Sustained gradient diverged without the observed modulation sign difference")
    else:
        if (report["branch_changes"] or any(g["failed"] for g in report["gradients"].values())
                or not (0 < scalar_score < 100 and 0 < batch_score < 100)):
            raise ValueError("Asymmetric fixture failed its fixed-branch full-gradient trial")
        for name, gradient in scalar_grads.items():
            if gradient.abs().max().item() <= 1e-10:
                raise ValueError(f"Asymmetric {name} reference gradient is inside the absolute tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    ref, test = mixed_fixture()
    compare("sustained", ref[:2], test[:2], args.device)
    ref, test = asymmetric()
    compare("asymmetric", ref, test, args.device)
    compare("asymmetric", ref.flip(0), test.flip(0), args.device, active=1)


if __name__ == "__main__":
    main()
