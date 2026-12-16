"""Public running-state probe. Run with python -I state.py on the pinned CPU wheel."""
import math
import sys
from importlib.metadata import version
from time import monotonic

start = monotonic()
import torch
import torch2fmodel as twof

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(0)
print("env", sys.version.split()[0], torch.__version__, version("torch2fmodel"),
      "threads", torch.get_num_threads(), torch.get_num_interop_threads())

# Active stereo fixture from the tagged metric test, normalized exactly.
i = torch.arange(65536)
ref = torch.stack([a * (2 * ((i // p) % 2) - 1)
                   for a, p in ((6000, 37), (4500, 53))]).float() / 32768
ref[:, :1504] = 0
pred = ref.clone()
pred[0, :1024] = 22000 * (2 * ((i[:1024] // 7) % 2) - 1) / 32768
pair = torch.stack((pred, ref)).double()
refs = ref.double().expand_as(pair)
one = twof.two_f_model(pred, ref, channel_dim=-2).item()
two = twof.two_f_model(pair, refs, channel_dim=-2).tolist()
perfect = twof.two_f_model(ref, ref, channel_dim=-2).item()
findings = []


def metric():
    return twof.TwoFModel(channel_dim=-2).to(ref.device)


def mean(values):
    return math.fsum(values) / len(values)


def check(label, ok, expected, actual):
    if not ok:
        findings.append(label)
    print("OK" if ok else "DIFF", label, "expected=", expected, "actual=", actual)


def scalar(label, value, values, grad=False):
    expected = mean(values)
    ok = (value.shape == () and value.device == ref.device and
          value.dtype == torch.float64 and value.requires_grad == grad and
          math.isclose(value.item(), expected, abs_tol=1e-10, rel_tol=0))
    actual = f"{value.item():.15g}" if value.shape == () else str(value.shape)
    if not ok:
        actual += f"/{value.device}/{value.dtype}/grad={value.requires_grad}"
    check(label, ok, f"{expected:.15g}" if ok else f"{expected:.15g}/cpu/f64/grad={grad}", actual)


def empty(label, m):
    try:
        value = m.compute()
    except RuntimeError as exc:
        check(label, "before compute" in str(exc), "RuntimeError", type(exc).__name__)
    else:
        check(label, False, "empty RuntimeError", value.item())


def ordinary():
    m = metric()
    empty("fresh", m)
    x = pred.clone().requires_grad_()
    first = m(x, ref)
    scalar("forward", first, [one], grad=True)
    saved = m.compute()
    scalar("initial", saved, [one])
    with torch.inference_mode():
        torch.nn.ModuleList([m]).to(dtype=torch.float32)
        scalar("parent-cast", m.compute(), [one])
        returned = m.update(pair, refs)
        check("update-return", returned is None, "NoneType", type(returned).__name__)
    scalar("weighted", m.compute(), [one, *two])
    scalar("snapshot", saved, [one])
    scalar("next-forward", m(ref, ref), [perfect])
    scalar("after-forward", m.compute(), [one, *two, perfect])
    m.reset()
    empty("reset", m)
    first.backward()
    peak = None if x.grad is None else x.grad.abs().max().item()
    check("backward-after-reset", peak is not None and math.isfinite(peak) and peak > 0,
          "finite nonzero peak", peak)
    empty("after-backward", m)
    m.update(ref, ref)
    scalar("reuse", m.compute(), [perfect])


def invalid():
    m = metric()
    m.update(pred, ref)
    bad = pair.clone()
    bad[-1, -1, -1] = float("nan")
    for name, call, error in (
        ("nan", lambda: m.update(bad, refs), ValueError),
        ("integer", lambda: m(ref.short(), ref), TypeError),
        ("device", lambda: m(ref.to("meta"), ref), ValueError),
    ):
        actual = None
        try:
            call()
        except Exception as exc:
            actual = type(exc).__name__
        check(name, actual == error.__name__, error.__name__, actual)
        scalar(name + "-state", m.compute(), [one])
    m.update(ref, ref)
    scalar("invalid-recovery", m.compute(), [one, perfect])


def boundary(origin, op):
    # Test a normal module, lazy allocation and a same-host indexed move.
    name = origin + "-" + op
    m = None if origin == "lazy" else metric()
    with torch.inference_mode():
        if m is None:
            m = metric()
        m.update(pred, ref)
        if origin == "move":
            m.to("cpu:0")
        scalar(name + "-before", m.compute(), [one])
    if origin == "eager-move":
        m.to("cpu:0")
    flags = tuple(torch.is_inference(b) for b in m.buffers())
    expected = [one]
    try:
        with torch.no_grad():
            if op == "reset":
                m.reset()
            else:
                m.update(ref, ref)
    except Exception as exc:
        # Only inference buffers have a known restriction on outside writes.
        if not any(flags):
            check(name, False, "success", type(exc).__name__)
        print("REJECT", name, "inference_buffers=", flags, type(exc).__name__,
              str(exc).partition("\n")[0][:105])
    else:
        print("ACCEPT", name, "inference_buffers=", flags)
        expected = [] if op == "reset" else [one, perfect]
    with torch.inference_mode():
        if expected:
            scalar(name + "-after", m.compute(), expected)
        else:
            empty(name + "-after", m)
        m.update(ref, ref)
        scalar(name + "-retry", m.compute(), [*expected, perfect])


def run(name, fn, *args):
    try:
        fn(*args)
    except Exception as exc:
        findings.append(name)
        print("ERROR", name, type(exc).__name__, str(exc).partition("\n")[0][:115])


gap = abs(mean([one, *two]) - mean([one, mean(two)]))
check("weight-control", gap > 1, "gap>1", gap)
print("functional", one, two, perfect)
run("ordinary", ordinary)
run("invalid", invalid)
for source in ("normal", "lazy", "eager-move", "move"):
    for operation in ("update", "reset"):
        run(source + "-" + operation, boundary, source, operation)
print("state", "findings=", findings, "elapsed_s=", round(monotonic() - start, 3))
sys.exit(bool(findings))
