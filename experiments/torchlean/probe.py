"""CPU float64 capture, reference execution and source emission for fixed ADB-tail inputs."""

if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import torch

OUT = Path(os.environ["DEVBOX_OUT_DIR"])
HERE = Path(__file__).resolve().parent
CHECKER = Path.cwd() / ".lake/build/bin/verify"
TOLERANCE = 1e-12


def event(stage, status, **fields):
    row = dict(stage=stage, status=status, **fields)
    print(json.dumps(row), flush=True)
    with (OUT / "probes.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


class Add(torch.nn.Module):
    def forward(self, x, y):
        return x + y


class Tail(torch.nn.Module):
    def forward(self, pd, db, scale, count, total, mod, zero, one, half, hundred,
                numerator, slope, offset, adb_weight, intercept):
        detected = pd > half
        truncated = torch.trunc(db)
        new_count = count + torch.where(detected, one, zero)
        new_sum = total + torch.where(detected, torch.abs(truncated) / scale, zero)
        # Keep the untaken logarithm defined at both McGill sentinels.
        ratio = torch.where(new_sum > zero, new_sum, one) / torch.where(new_count > zero, new_count, one)
        adb = torch.where(new_count == zero, zero, torch.where(new_sum > zero, torch.log10(ratio), -half))
        m = slope * mod + offset
        raw = numerator / (one + m * m) - adb_weight * adb + intercept
        return detected, truncated, new_count, new_sum, adb, raw, torch.minimum(hundred, torch.maximum(zero, raw))


def fixtures():
    # nd and Qsum are previous frame state. Here nd is exactly representable in binary64.
    return [(math.nextafter(0.5, 0), -2.5, 1., 0., 0., 15.),
            (0.5, -2.5, 1., 0., 0., 0.), (math.nextafter(0.5, 1), -2.5, 1., 0., 0., 15.),
            (0.75, -0.2, 1., 0., 0., 9.), (0.8, 2.7, .75, 8., 400., 50.),
            (0.95, 3.1, 1., 1., 1e8, 100.)]


def reference(row, include_equality=False, floor=False):
    pd, db, scale, count, total, mod = row
    detected = pd >= .5 if include_equality else pd > .5
    truncated = math.floor(db) if floor else math.trunc(db)
    if detected:
        count += 1
        total += abs(truncated) / scale
    adb = 0. if count == 0 else math.log10(total / count) if total > 0 else -.5
    raw = 56.1345 / (1. + (-.0282 * mod - .8628)**2) - 27.1451 * adb + 86.3515
    return detected, truncated, count, total, adb, raw, min(100., max(0., raw))


def as_tensor(seq):
    return torch.tensor(seq, dtype=torch.float64, device="cpu")


def check(outputs, expected, exact):
    outputs = (outputs,) if isinstance(outputs, torch.Tensor) else outputs
    for i, (out, column) in enumerate(zip(outputs, expected, strict=True)):
        dtype = torch.bool if isinstance(column[0], bool) else torch.float64
        assert out.dtype == dtype and tuple(out.shape) == (len(column),), (i, out.dtype, out.shape)
        for value, want in zip(out.tolist(), column, strict=True):
            assert ((value == want) if i in exact else math.isclose(value, want, rel_tol=TOLERANCE,
                                                                    abs_tol=TOLERANCE)), (i, value, want)


def emit(source, name):
    path = OUT / (name + ".py")
    p = subprocess.run(["lake", "env", "lean", "--run", str(HERE / "Emit.lean"), str(source), str(path)],
                       capture_output=True, text=True)
    text = p.stdout + p.stderr
    if p.returncode:
        if ("GRAPH_CHECKED" in text and "has no PyTorch translation" in text
                and (name != "rfft" or "rfft has no pytorch translation" in text.lower())):
            status = "UNSUPPORTED"
        elif "probe adapter:" in text:
            status = "PROBE_ADAPTER_LIMIT"
        else:
            status = "ERROR"
        event(name + " emit", status, tail=text[-1200:])
        if status == "ERROR" or (name == "rfft" and status != "UNSUPPORTED"):
            raise RuntimeError(f"{name} emitter did not reach a supported outcome")
        return None
    assert "GRAPH_CHECKED" in text and path.is_file()
    event(name + " emit", "PASS")
    return path


def emitted_outputs(path, inputs):
    spec = importlib.util.spec_from_file_location("generated_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Probe()(*inputs)


def checked(name, model, inputs, expected, exact):
    import torchlean
    cap = OUT / (name + ".json")
    requests = ("types", "execute", "compare") if name == "control" else ("types", "execute")
    result = torchlean.verify(model, *inputs, checker=CHECKER, checks=requests, export=cap)
    if not result["ok"]:
        status = "UNSUPPORTED" if any(c["status"] == "unsupported" for c in result["checks"]) else "FAILED"
        event(name + " check", status, checks=result["checks"])
        return False
    tensors = []
    for r in result["outputs"]:
        if r["element_type"] == "float64":
            values = [struct.unpack("<d", w.to_bytes(8, "little"))[0] for w in r["bits"]]
            dtype = torch.float64
        elif r["element_type"] == "bool":
            values, dtype = list(map(bool, r["bits"])), torch.bool
        else:
            raise ValueError(r["element_type"])
        tensors.append(torch.tensor(values, dtype=dtype).reshape(r["shape"]))
    check(tensors, expected, exact)
    event(name + " check", "PASS", outputs=[t.tolist() for t in tensors], checks=result["checks"])
    path = emit(cap, name)
    if path is None:
        return False
    out = emitted_outputs(path, inputs)
    check(out, expected, exact)
    event(name + " emitted module", "PASS", outputs=[x.tolist() for x in ((out,) if torch.is_tensor(out) else out)])
    return True


def main():
    mode = sys.argv[1]
    control = Add()
    args = (as_tensor([1.25, -2., 0.]), as_tensor([.5, 2., -.75]))
    expected = [[1.75, 0., -.75]]
    if mode == "capture":
        from torchlean.export import export_torchlean_graph_json
        path = OUT / "add-capture.json"
        document = export_torchlean_graph_json(control, args, path, require_torch_export=True)
        assert document == json.loads(path.read_text()) and document["frontend"] == "pytorch"
        artifact = document["artifact"]
        x, y, addition = artifact["nodes"]
        assert artifact["format"] == "torchlean.ir"
        assert (x["input"]["index"], y["input"]["index"]) == (0, 1)
        assert addition["op"]["record"]["tag"] == "add" and addition["op"]["inputs"] == [[0, 0], [1, 0]]
        assert artifact["outputs"] == [[2, 0]]
        declared = document["declared_types"]
        assert len(declared) == 3 and all(d["shape"] == [3] and d["dtype"] == "float64" for d in declared)
        check(control(*args), expected, {0})
        event("TorchLean Python capture of add", "PASS", dtype="float64", shape=[3], op="add",
              torch_version=str(torch.__version__), eager_outputs=expected[0], capture_file=path.name)
        return True
    if mode == "frontend":
        event("torch version", "OBSERVED", version=str(torch.__version__), device=str(args[0].device))
        eager = control(*args)
        check(eager, expected, {0})
        event("eager control", "PASS", outputs=eager.tolist())
        ep = torch.export.export(control, args)
        result = ep.module()(*args)
        check(result, expected, {0})
        event("torch.export control", "PASS", graph=str(ep.graph), outputs=result.tolist())
        return True
    assert mode == "interop"
    if not checked("control", control, args, expected, {0}):
        event("tail and RFFT", "SKIPPED", reason="control did not clear checker and emitter")
        return False
    rows = fixtures()
    tails = list(map(reference, rows))
    assert reference(rows[1], include_equality=True)[0] != tails[1][0]
    assert reference(rows[2], floor=True)[1] != tails[2][1]
    event("oracle fixture sensitivity", "PASS", changed_at_equality=True, changed_at_negative_fraction=True)
    constants = (0., 1., .5, 100., 56.1345, -.0282, -.8628, 27.1451, 86.3515)
    args = tuple(map(as_tensor, zip(*rows))) + tuple(as_tensor([v]*len(rows)) for v in constants)
    expected = list(zip(*tails))
    tail = Tail()
    values = tail(*args)
    check(values, expected, {0, 1, 2})
    event("eager tail", "PASS", outputs=[x.tolist() for x in values])
    # The fixed RFFT graph is an independent source-emission question.
    rfft_ok = True
    try:
        path = emit("rfft", "rfft")
        if path is not None:
            x = torch.zeros(2048, dtype=torch.float64)
            x[1] = 1
            phase = [2 * math.pi * k / 2048 for k in range(1025)]
            spectrum = as_tensor([(math.cos(w), -math.sin(w)) for w in phase])
            torch.testing.assert_close(emitted_outputs(path, (x,)), spectrum, rtol=1e-12, atol=1e-12)
            event("emitted RFFT shifted impulse", "PASS")
    except Exception as exc:
        rfft_ok = False
        event("RFFT", "FAILED", error=repr(exc))
    return checked("tail", tail, args, expected, {0, 1, 2}) and rfft_ok


if __name__ == "__main__":
    try:
        raise SystemExit(0 if main() else 1)
    except Exception as exc:
        event("execution", "FAILED", error=repr(exc))
        raise
