"""Localize waveform derivative differences across the scalar and fixed-length batch scorers."""
import argparse
import json
from unittest.mock import patch

import torch

import twof
import twof.batch as batch
from twof import waveform
from verify import mixed_fixture


def observed(reference, test, *, batched, device):
    records = {}
    provider = batch if batched else waveform
    temporal_name = "_temporal_spread" if batched else "temporal_spread"
    modulation_name = "_modulation" if batched else "mcgill_modulation"
    temporal = getattr(provider, temporal_name)
    modulation = getattr(provider, modulation_name)

    def save(name, value, both_streams):
        if batched:
            value = value[:, 0] if both_streams else value[0]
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
        reference, test = reference[0], test[0]
    test = test.detach().requires_grad_()
    with patch.object(provider, temporal_name, observe_temporal), patch.object(provider, modulation_name, observe_modulation):
        features = (twof.features_batch if batched else twof.features)(reference, test)
    head = twof.score_from_features(*features)
    gradients = {}
    for name, value in (("AvgModDiff1B", features.avg_mod_diff_1b), ("ADBB", features.adb_b), ("raw", head.raw)):
        grad, = torch.autograd.grad(value.flatten()[0], test, retain_graph=name != "raw")
        if batched:
            if grad[1].count_nonzero().item():
                raise ValueError(f"{name} gradient leaked into neighboring example")
            grad = grad[0]
        gradients[name] = grad.detach().cpu()
    return ({k: torch.stack(v).cpu() for k, v in records.items()}, gradients, head.raw.flatten()[0].item())


def asymmetric():
    # Floating test PCM counts with different per-channel gains and independent
    # broadband disturbances break the sustained fixture's exact symmetries.
    rng = torch.Generator().manual_seed(127)
    reference = torch.randint(-12000, 12001, (2, 2, 32768), generator=rng, dtype=torch.int16)
    disturbance = torch.randint(-700, 701, reference.shape, generator=rng, dtype=torch.int16)
    gains = torch.tensor([0.76, 0.89], dtype=torch.float64).view(1, 2, 1)
    return reference, reference.double() * gains + disturbance


def compare(label, reference, test, device):
    single, scalar_grads, scalar_score = observed(reference, test, batched=False, device=device)
    multi, batched_grads, batch_score = observed(reference, test, batched=True, device=device)
    report = dict(fixture=label, device=device, scalar_raw=scalar_score, batch_raw=batch_score,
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
        direction = test[0, 0, :1024]
        report["preroll_derivative"] = [(g["raw"][0, :1024] * direction).sum().item()
                                        for g in (scalar_grads, batched_grads)]
    print(json.dumps(report, allow_nan=False), flush=True)
    if label == "asymmetric":
        if report["branch_changes"] or report["gradients"]["raw"]["failed"] or not (0 < scalar_score < 100):
            raise ValueError("Asymmetric fixture failed its fixed-branch full-gradient trial")
        if not scalar_grads["raw"].count_nonzero():
            raise ValueError("Asymmetric fixture has a zero reference gradient")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    ref, test = mixed_fixture()
    compare("sustained", ref[:2], test[:2], args.device)
    compare("asymmetric", *asymmetric(), args.device)


if __name__ == "__main__":
    main()
