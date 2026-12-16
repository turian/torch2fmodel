import gc
import weakref
import torch
import torch2fmodel as f

torch.set_num_threads(1)
t = torch.arange(8192, dtype=torch.float64)
x = .25 * (2 * ((t // 24) % 2) - 1)
def trial(mode):
    model = f.TwoFModel()
    saved, refs = [], []
    for i in range(12):
        pred = (x + .01 * (t * (.14 + i / 2000)).sin()).requires_grad_()
        refs.append(weakref.ref(pred))
        out = (f.two_f_model if mode == "function" else model)(pred, x)
        out.backward()
        assert torch.isfinite(pred.grad).all()
        with torch.no_grad():
            assert torch.equal(out, f.two_f_model(pred, x))
        if mode == "retain":
            saved.append(pred)
        del pred, out
        gc.collect()
        if i in [2, 5, 11]:
            print(mode, i+1, "live", sum(r() is not None for r in refs))
    return sum(r() is not None for r in refs)
assert [trial(k) for k in ("function", "metric", "retain")] == [0, 0, 12]
