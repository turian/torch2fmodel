"""Scratch two-rank probe, never merged."""
import datetime, os, subprocess, sys, tempfile, traceback, unittest, warnings
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from torch.nn.parallel import DistributedDataParallel as DDP


def worker(rank, store):
    import torch2fmodel as twof
    from torchmetrics import MetricCollection
    from torch2fmodel.functional import two_f_model
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=30))
    t = torch.arange(4096, dtype=torch.float64) / 48000
    target = 0.5 * torch.sin(2 * torch.pi * 1000 * t).repeat(3, 1)
    preds = torch.stack([target[0] + a * torch.sin(2 * torch.pi * 3100 * t) for a in (0.001, 0.02, 0.2)])
    s = two_f_model(preds, target)
    own = slice(0, 1) if rank == 0 else slice(1, 3)

    def report(name, got, want):
        ok = abs(float(got) - float(want)) <= 1e-8 * max(1.0, abs(float(want)))
        print(f"PROBE rank{rank} {'ok ' if ok else 'BAD'} {name}: got {float(got)!r} want {float(want)!r}", flush=True)

    def case(name, fn):
        print(f"PROBE rank{rank} start {name}", flush=True)
        try:
            fn()
        except Exception as exc:
            print(f"PROBE rank{rank} ERR {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
        dist.barrier()

    class Gain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.tensor(0.85))
        def forward(self, x):
            return self.gain * x

    g = torch.tensor(0.85, requires_grad=True)
    all_scores = two_f_model(g * preds.float(), target.float())
    full, = torch.autograd.grad(all_scores.mean(), g)
    full_sq, = torch.autograd.grad(two_f_model(g * preds.float(), target.float()).mean().square(), g)

    def ckpt(reentrant, early, on_step, square):
        def run():
            model = DDP(Gain())
            metric = twof.TwoFModel(dist_sync_on_step=on_step)
            def block(x):
                value = metric(x, target[own].float())
                return value.square() if square else value * 1
            kw = {} if reentrant else {"early_stop": early}
            y = model(preds[own].float())
            if reentrant:
                loss = checkpoint(block, y, use_reentrant=True)
            else:
                with torch.utils.checkpoint.set_checkpoint_early_stop(early):
                    loss = checkpoint(block, y, use_reentrant=False)
            loss.backward()
            n = len(preds[own])
            if on_step:
                if not square:
                    report("grad", model.module.gain.grad * 2, full)
                else:
                    report("grad", model.module.gain.grad * 2, full_sq)
            elif not square:
                report("grad", model.module.gain.grad * (2 * n / 3), full)
            report("total", metric.total, n)
            report("compute", metric.compute(), all_scores.mean())
        return run

    for reentrant in (True, False):
        for early in (True, False):
            for on_step in (False, True):
                for square in (False, True):
                    case(f"ckpt re={reentrant} early={early} step={on_step} sq={square}",
                         ckpt(reentrant, early, on_step, square))

    def collection(on_step, one_empty, use_forward):
        def run():
            col = MetricCollection({"a": twof.TwoFModel(dist_sync_on_step=on_step),
                                    "b": twof.TwoFModel(dist_sync_on_step=on_step)})
            seen = []
            for round_ in range(3):
                if not (one_empty and rank == 1):
                    if use_forward and round_ == 1:
                        col(preds[own], target[own])
                    else:
                        col.update(preds[own], target[own])
                    seen += list(range(3))[own]
                every = [None, None]
                dist.all_gather_object(every, seen)
                every = every[0] + every[1]
                for key, value in col.compute().items():
                    report(f"col {key} r{round_}", value, s[every].mean())
                report(f"col total r{round_}", col["a"].total, len(seen))
        return run

    for on_step in (False, True):
        for one_empty in (False, True):
            for use_forward in (False, True):
                if on_step and one_empty and use_forward:
                    continue
                case(f"collection step={on_step} empty={one_empty} fwd={use_forward}",
                     collection(on_step, one_empty, use_forward))

    def groups():
        singles = [dist.new_group([0]), dist.new_group([1])]
        for on_step in (False, True):
            m = twof.TwoFModel(process_group=singles[rank], dist_sync_on_step=on_step)
            report("singleton forward", m(preds[own], target[own]), s[own].mean())
            report("singleton compute", m.compute(), s[own].mean())
    case("process_group singletons", groups)

    def inside_ddp():
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gain = torch.nn.Parameter(torch.tensor(0.85))
                self.metric = twof.TwoFModel()
            def forward(self, x, y):
                return self.metric(self.gain * x, y)
        model = DDP(Model())
        for step in range(3):
            model.zero_grad()
            value = model(preds[own].float(), target[own].float())
            (value * (2 * len(preds[own]) / 3)).backward()
            report(f"ddp-held grad {step}", model.module.gain.grad, full)
            report(f"ddp-held total {step}", model.module.metric.total, len(preds[own]) * (step + 1))
        report("ddp-held compute", model.module.metric.compute(), all_scores.mean())
    case("metric inside DDP", inside_ddp)

    def resume():
        src = twof.TwoFModel()
        src.persistent(True)
        src.update(preds[own], target[own])
        src.compute()
        state = src.state_dict()
        report("state_dict is local after compute", state["total"], len(preds[own]))
        dst = twof.TwoFModel()
        dst.persistent(True)
        dst.load_state_dict(state)
        report("resumed compute", dst.compute(), s.mean())
        src.reset()
        report("reset total", src.total, 0)
        if rank == 1:
            src.update(preds[1:], target[1:])
        report("after reset one rank", src.compute(), s[1:].mean())
    case("resume and reset", resume)
    dist.destroy_process_group()


class Probe(unittest.TestCase):
    def test_probe(self):
        with tempfile.TemporaryDirectory() as work:
            store = os.path.join(work, "store")
            env = dict(os.environ, GLOO_SOCKET_IFNAME="lo")
            logs = [open(os.path.join(work, f"{r}.log"), "w+") for r in range(2)]
            procs = [subprocess.Popen([sys.executable, __file__, str(r), store], env=env,
                                      stdout=logs[r], stderr=subprocess.STDOUT) for r in range(2)]
            try:
                codes = [p.wait(timeout=300) for p in procs]
            finally:
                for p in procs:
                    p.kill()
                for log in logs:
                    log.seek(0)
                    lines = log.read().splitlines()
                    print("\n".join(l for l in lines if l.startswith("PROBE") and " ok " not in l))
                    print(sum(" ok " in l for l in lines), "ok lines")
                    print("\n".join(lines[-15:]))
            self.assertEqual(codes, [0, 0])


if __name__ == "__main__":
    worker(int(sys.argv[1]), sys.argv[2])
