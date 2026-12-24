"""Compare the fixed-length scorer with standalone CPU calls and frozen McGill results."""
import argparse
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import torch2fmodel as twof
import torch2fmodel.batch as batch
from torch2fmodel import waveform
from torch2fmodel.read_plan import mcgill_read_plan
from torch2fmodel.score import score_from_features
from torch2fmodel.detection import _pool_detection

EXPERIMENTS = Path(__file__).resolve().parents[1]
SLICE = EXPERIMENTS / "first-slice"
sys.path[:0] = [str(SLICE / "waveform"), str(SLICE)]
from gradient import load_pair
from replay_six import check_scalar, clip_branch


def branch_fields(result):
    return {
        "truncated_dB": result.trunc_db.to(torch.int32),
        "probability_winners": result.probability == result.probability.amax(-2, keepdim=True),
        "step_winners": result.steps == result.steps.amax(-2, keepdim=True),
    }


def observed_score(reference, test, chunk_frames, expected_reads, names):
    chunks = []
    start = 0
    last_active = []
    power = batch._frame_power
    detect = batch._detection
    plans = [mcgill_read_plan(clip) for clip in reference.cpu()]
    active_stops = [plan.retained.stop if plan.retained else 0 for plan in plans]
    processed = max(active_stops, default=0)

    pending_stream = []

    def observe_power(samples, window):
        # Observe what the FFT consumes, including preroll and active tails only.
        nonlocal start, last_active
        active = [lane for lane, stop in enumerate(active_stops) if stop > start]
        count = min(chunk_frames, processed - start)
        if samples.ndim == 4:
            if samples.shape[:2] != (len(active), count):
                raise ValueError(
                    f"Unexpected FFT chunk at frame {start}: {samples.shape}, "
                    f"expected {len(active)} active lanes x {count} frames"
                )
            pending_stream.append(samples)
            if len(pending_stream) == 2:
                paired = torch.stack(pending_stream)
                pending_stream.clear()
                for pos, lane in enumerate(active):
                    block = expected_reads[lane][:, start:start + count]
                    value = paired[:, pos, :block.size(1)].cpu()
                    check_samples(names[lane], "FFT read", start, value.transpose(0, 1), block.transpose(0, 1))
                last_active = active
                start += count
            return power(samples, window)
        if samples.shape[:3] != (2, len(active), count):
            raise ValueError(
                f"Unexpected FFT chunk at frame {start}: {samples.shape}, "
                f"expected {len(active)} active lanes x {count} frames"
            )
        for pos, lane in enumerate(active):
            block = expected_reads[lane][:, start:start + count]
            value = samples[:, pos, :block.size(1)].cpu()
            check_samples(names[lane], "FFT read", start, value.transpose(0, 1), block.transpose(0, 1))
        last_active = active
        start += count
        return power(samples, window)

    def observe_detection(*args, **kwargs):
        result = detect(*args, **kwargs)
        fields = branch_fields(result)
        if len(last_active) == len(names):
            chunks.append(fields)
        else:
            embedded = {}
            for key, tensor in fields.items():
                full = tensor.new_zeros((len(names), *tensor.shape[1:]))
                full[last_active] = tensor
                embedded[key] = full
            chunks.append(embedded)
        return result

    rows_seen = []
    precursors = batch._batch_precursors

    def observe(*args, **kwargs):
        value = precursors(*args, **kwargs)
        rows_seen.append(value)
        return value

    with (patch.object(batch, "_batch_precursors", observe),
          patch.object(batch, "_frame_power", observe_power),
          patch.object(batch, "_detection", observe_detection),
          patch.object(batch, "score_from_features", wraps=batch.score_from_features) as head):
        scores = batch.score_batch(reference, test, chunk_frames=chunk_frames)
    if start != processed:
        raise ValueError(f"Observed {start} FFT reads, expected {processed}")
    head.assert_called_once()
    values = waveform.WaveformFeatures(*head.call_args.args)
    rows, = rows_seen
    discrete = {k: torch.cat([d[k] for d in chunks], dim=1) for k in chunks[0]} if chunks else {}
    return values, scores, rows, discrete


def check_samples(name, field, start, actual, expected, *, atol=0, rtol=0):
    if actual.shape != expected.shape:
        raise ValueError(f"{name} {field}: shape {actual.shape}, expected {expected.shape}")
    if atol or rtol:
        equal = torch.isclose(actual, expected, atol=atol, rtol=rtol)
    else:
        equal = actual == expected
    if not equal.all():
        index = tuple((~equal).nonzero()[0].tolist())
        raise ValueError(f"{name} frame {start + index[0]} {field}{index[1:]}: "
                         f"{actual[index].item()} != {expected[index].item()}")


def standalone(reference, test):
    frames = []
    detect = waveform.mcgill_detection

    def observe(*args, **kwargs):
        result = detect(*args, **kwargs)
        frames.append(branch_fields(result))
        return result

    with patch.object(waveform, "mcgill_detection", observe):
        rows = waveform._precursors(reference, test)
    features = waveform.features(reference, test)
    score = waveform.score(reference, test)
    decisions = {k: torch.stack([d[k] for d in frames]) for k in frames[0]} if frames else {}
    return rows, features, score, decisions


def retained_rows(rows, i, native_plan):
    retained = native_plan.retained
    if not (rows.plans[i].bounds == native_plan.bounds and rows.plans[i].retained == retained):
        raise ValueError(f"Example {i} plan differs from {native_plan}")
    frames = torch.arange(rows.retained_mask.size(1))
    expected = (frames >= retained.start) & (frames < retained.stop)
    check_samples(f"Example {i}", "retained", 0, rows.retained_mask[i].cpu(), expected)
    check_samples(f"Example {i}", "eligible", 0, rows.eligible_mask[i].cpu(), expected & (frames >= 24))
    times = slice(retained.start, retained.stop)
    return waveform._Precursors(rows.plans[i], rows.modulation[i, :, times].cpu(),
                                rows.weights[i, :, times].cpu(), rows.probability[i, times].cpu(),
                                rows.steps[i, times].cpu())


def check_public(values, scores, expected, expected_score, i):
    for field, actual, baseline, budget in (
        ("AvgModDiff1B", values.avg_mod_diff_1b, expected.avg_mod_diff_1b, 1e-8),
        ("ADBB", values.adb_b, expected.adb_b, 1e-9),
        ("raw", scores.raw, expected_score.raw, 4e-8),
        ("clipped", scores.clipped, expected_score.clipped, 4e-8),
    ):
        check_scalar(actual[i].item(), baseline.item(), budget, f"Example {i} {field}")
    if clip_branch(scores.raw[i].item()) != clip_branch(expected_score.raw.item()):
        raise ValueError(f"Example {i} clipping branch changed")


def mixed_fixture():
    ref, test = load_pair()
    late = ref.clone()
    late[:, :31*1024] = 0
    late[:, 54*1024:] = 0
    return torch.stack([ref, late, torch.zeros_like(ref)]), torch.stack([test, late.double(), test])


def verify_mixed(device):
    ref, test = mixed_fixture()
    with torch.no_grad():
        oracle = [standalone(r, t) for r, t in zip(ref, test, strict=True)]
        plans = [item[0].plan.retained for item in oracle]
        if len(set(plans)) != 3 or not (0 < oracle[0][2].clipped < 100 and oracle[1][2].raw > 100):
            raise ValueError("Fixture lost its distinct read plans, interior or clipped case")
        names = ("sustained", "late-identity", "silent-reference")
        reads = []
        for i, (native, _, _, _) in enumerate(oracle):
            plan = native.plan
            streams = ([[row.samples.double() for row in plan.reads(x)] for x in (ref[i], test[i])]
                       if plan.retained else [[], []])
            reads.append(torch.stack([torch.stack(frames) for frames in streams])
                         if streams[0] else torch.empty((2, 0, ref.size(1), 2048)))
        if reads[0].size(1) != 64 or reads[0].size(1) % 7 != 1:
            raise ValueError("Expected a one-frame tail after nine seven-frame state updates")

        def check(indices, chunk, *, strided=False):
            ids = [names[j] for j in indices]
            r, t = ref[indices].to(device), test[indices].to(device)
            if strided:
                r, t = (torch.stack((x, x), -1)[..., 0] for x in (r, t))
                if r.is_contiguous() or t.is_contiguous():
                    raise ValueError("Strided inputs became contiguous")
            print(json.dumps(dict(device=device, order=ids, samples=r.size(-1), chunk=chunk, strided=strided,
                                  processed=[reads[j].size(1) for j in indices])), flush=True)
            values, scores, rows, discrete = observed_score(r, t, chunk, [reads[j] for j in indices], ids)
            if not torch.equal(r.cpu(), ref[indices]) or not torch.equal(t.cpu(), test[indices]):
                raise ValueError(f"Scoring modified an input in {ids}")
            for field in (*values, *scores):
                if field.shape != (len(indices),) or field.device != r.device:
                    raise ValueError(f"Wrong batch output shape or device: {field.shape}, {field.device}")
            for i, j in enumerate(indices):
                native, expected, expected_score, decisions = oracle[j]
                actual = retained_rows(rows, i, native.plan)
                start, stop = native.plan.retained.start, native.plan.retained.stop
                for name, field in decisions.items():
                    check_samples(ids[i], name, start, discrete[name][i, start:stop].cpu(), field)
                check_samples(ids[i], "detected", start, actual.probability > .5, native.probability > .5)
                for name, atol, rtol in (("modulation", 1e-9, 1e-9), ("weights", 1e-10, 1e-10),
                                         ("probability", 1e-10, 0), ("steps", 1e-9, 1e-9)):
                    check_samples(ids[i], name, start, getattr(actual, name).movedim(-1, 0),
                                  getattr(native, name).movedim(-1, 0), atol=atol, rtol=rtol)
                check_public(values, scores, expected, expected_score, i)

        # Swap the plans during a real extraction, retain intact waveform rows,
        # and require the verifier to reject the misassociated lane.
        with patch.object(batch, "mcgill_read_plan", side_effect=[oracle[1][0].plan, oracle[0][0].plan]):
            wrong = batch._batch_precursors(ref[:2].to(device), test[:2].to(device))
        if plans[0].start != 1 or plans[1].start != 30 or wrong.retained_mask[0, 1].item():
            raise ValueError("Plan mutation lost its distinguishing witness")
        try:
            retained_rows(wrong, 0, oracle[0][0].plan)
        except ValueError as exc:
            if not str(exc).startswith("Example 0 plan differs"):
                raise
        else:
            raise ValueError("A swapped plan passed the batch check")

        # Change one frame of the mask the reducer consumes and keep the plans.
        rows = batch._batch_precursors(ref[:2].to(device), test[:2].to(device))
        retained_rows(rows, 0, oracle[0][0].plan)
        for name in ("retained", "eligible"):
            mask = getattr(rows, f"{name}_mask").clone()
            mask[0, 40] = False
            try:
                retained_rows(rows._replace(**{f"{name}_mask": mask}), 0, oracle[0][0].plan)
            except ValueError as exc:
                if str(exc) != f"Example 0 frame 40 {name}(): False != True":
                    raise
            else:
                raise ValueError(f"A changed {name} mask passed the batch check")

        check([0, 1], 16)  # restored plans
        for order in ([0], [0, 1, 2], [2, 1, 0], [1, 0, 1]):
            check(order, 16)
        check([0, 1, 2], 16, strided=True)
        for chunk in (1, 7, 65):
            check([0], chunk)
        check([0, 1, 2], 8)
        check([2, 1, 0], 5)
        check_scalar(oracle[0][2].raw.item(), 57.23275430556345, 4e-8, "Historical synthetic")
    slopes = []
    for indices, active in (([0, 1], 0), ([1, 0], 1)):
        mixed = test[indices].to(device).requires_grad_()
        scores = batch.score_batch(ref[indices].to(device), mixed)
        gradient, = torch.autograd.grad(scores.clipped[active], mixed)
        other = gradient[1 - active]
        torch.testing.assert_close(other, torch.zeros_like(other), rtol=0, atol=0)
        g = gradient[active].cpu()
        slope = (g[0, :1024] * test[0, 0, :1024]).sum().item()
        # The standalone waveform gradient experiment checks this signed direction
        # against two centered finite differences on unchanged branches.
        if not math.isclose(slope, -2.804049439, abs_tol=1e-8, rel_tol=2e-4):
            raise ValueError(f"Fixed-direction waveform derivative changed: {slope}")
        slopes.append(slope)
    print(json.dumps(dict(device=device, retained=[(p.start, p.stop) for p in plans],
                          directional_derivatives=slopes,
                          cross_item_nonzero=0)), flush=True)


def detection_controls(device):
    # Reproduce the native.m direct fixture at the production batch detector.
    ref = torch.ones((1, 1, 2, 109), dtype=torch.float64, device=device)
    test = ref.clone()
    for channel, (r, t) in enumerate(((59.25, 60), (7.5, 10))):
        ref[..., channel, 0] = 10 ** (r / 10)
        test[..., channel, 0] = 10 ** (t / 10)
    det = batch._detection(ref, test)
    p, q = det.probability[0, 0, :, 0], det.steps[0, 0, :, 0]
    if not (p[0] > p[1] and q[0] < q[1] and det.trunc_db[0, 0, 1, 0] == -2 and det.pc.item() > .5):
        raise ValueError("Opposite-channel winner or signed truncation changed")
    if det.qc.item() != q[1].item():
        raise ValueError("Pooled steps used the wrong channel")
    p = torch.zeros((3, 1, 2, 109), dtype=torch.float64, device=device)
    q = torch.zeros_like(p)
    p[:, 0, 0, 0] = .5
    p[:, 0, 0, 1] = p.new_tensor([0, 2**-53, 2**-52])
    q[:, 0, 1, 1] = 1
    pooled = _pool_detection(p, q)
    if (pooled.pc > .5).flatten().tolist() != [False, False, True] or not (pooled.qc == 1).all():
        raise ValueError(f"Rounded-complement threshold control failed: {pooled}")



def layout_controls(device):
    for shape in ((0, 2, 1024), (2, 1, 0)):
        ref = torch.empty(shape, dtype=torch.int16, device=device)
        test = torch.empty_like(ref, dtype=torch.float64, requires_grad=True)
        expected = test.new_zeros(shape[0])
        for actual in batch.features_batch(ref, test):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        result = batch.score_batch(ref, test)
        torch.testing.assert_close(result, score_from_features(expected, expected), rtol=0, atol=0)
        grad, = torch.autograd.grad(result.raw.sum(), test)
        torch.testing.assert_close(grad, torch.zeros_like(test), rtol=0, atol=0)

    # Compare a nonempty mono disturbance and identity to independent scalar CPU
    # calls and to duplication of that same channel. The fixed length crosses
    # the 24-frame modulation averaging delay.
    ref, test = load_pair()
    ref, test = ref[:1, :32768], test[:1, :32768]
    records = ((ref, ref.double()), (ref, test))
    with torch.inference_mode():
        scalar = [(waveform.features(r, t), waveform.score(r, t)) for r, t in records]
        if not (scalar[0][1].clipped == 100 and 0 < scalar[1][1].clipped < 100):
            raise ValueError("Mono fixture lost the identity or interior distortion")
        for channels in (1, 2):
            refs = torch.stack([r.expand(channels, -1) for r, _ in records]).to(device)
            tests = torch.stack([t.expand(channels, -1) for _, t in records]).to(device)
            features = batch.features_batch(refs, tests)
            scores = batch.score_batch(refs, tests)
            for i, (expected, expected_score) in enumerate(scalar):
                check_public(features, scores, expected, expected_score, i)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--corpus-dir", type=Path, help="Directory containing SASSEC.zip and ReferenceNumbers.csv")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA parity run requires a CUDA device")
    torch.set_num_threads(1)
    detection_controls(args.device)
    layout_controls(args.device)
    verify_mixed(args.device)
    if args.corpus_dir:
        from corpus import verify_corpus
        verify_corpus(args.corpus_dir, args.device, retained_rows)


if __name__ == "__main__":
    main()
