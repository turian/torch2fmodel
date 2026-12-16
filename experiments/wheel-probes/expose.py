"""Carry a single-frame detector split into a second retained frame."""
import torch as t
import torch2fmodel as f
from torch2fmodel import batch, waveform

t.set_num_threads(1)
t.set_num_interop_threads(1)
r = t.zeros(1, 8193, dtype=t.int16)
r[0, :1025] = 12000 * (2 * ((t.arange(1025)//17)%2)-1)
r[0, 2200] = 201
long = t.full_like(r, 201)
miss = float.fromhex("0x1.f5ac24e108cd2p-1")
hit = float.fromhex("0x1.f5ac24e108cd1p-1")
for gain in (miss, hit, 0.9):
    y = r.double() * gain
    y[0, 2048:3072] = 4000 * (2 * ((t.arange(1024)//3)%2)-1)
    p = waveform._precursors(r,y)
    s = f.score(r,y)
    assert list(p.plan.retained) == [0,1]
    print("scalar", gain.hex(), p.probability.tolist(), p.steps.tolist(), [a.item() for a in s])
    scores = []
    for k in (1,16):
        single = f.two_f_model(y[0]/32768, r[0].double()/32768, chunk_frames=k).item()
        print("normalized single", k, single)
        for size in (1,2,7):
            for index in sorted({0,size-1}):
                rb = long.repeat(size,1,1)
                yb = rb.double()
                rb[index], yb[index] = r, y
                b = batch._batch_precursors(rb,yb,chunk_frames=k)
                assert list(b.plans[index].retained)==[0,1]
                v = f.score_batch(rb,yb,chunk_frames=k)
                norm = f.two_f_model(yb[:,0]/32768, rb[:,0].double()/32768,chunk_frames=k)[index].item()
                assert abs(v[1][index].item() - norm) < 4e-8
                scores.append(norm)
                print("batch", k, size, index, b.probability[index,:2].tolist(),
                      b.steps[index,:2].tolist(), v[0][index].item(),norm, "delta",norm-single)
    print("spread",gain.hex(),max(scores)-min(scores),"max scalar delta",max(abs(x-s[1].item()) for x in scores))

x = long[0].double()/32768
for method in ("update","reset"):
    with t.inference_mode():
        m = f.TwoFModel()
        m.update(x,x)
        before = m.compute().item()
    try:
        m.update(x,x) if method=="update" else m.reset()
    except RuntimeError as error:
        with t.inference_mode():
            print("rejected",method,str(error)[:80],before,m.compute().item())
