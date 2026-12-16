import torch as t
from torch2fmodel import two_f_model

t.set_num_threads(1)
t.set_num_interop_threads(1)
r = t.zeros(8193, dtype=t.int16)
r[:1025] = 12000 * (2 * ((t.arange(1025)//17) % 2) - 1)
r[2200] = 201
x = r.float() / 32768
y = (x.double() * float.fromhex("0x1.f5ac24e108cd2p-1")).float()
y[2048:3072] = 4000 * (2 * ((t.arange(1024)//3) % 2) - 1) / 32768
y[1025] = float.fromhex("-0x1.77883p-20")
y[1027] = float.fromhex("-0x1.e74648p-46")
print(two_f_model(y, x, chunk_frames=1))
print(two_f_model(y.repeat(2, 1), x.repeat(2, 1), chunk_frames=1))
print(two_f_model(y, x))

from contextlib import ExitStack
from unittest.mock import patch
from torch2fmodel import batch, excitation

def trace(n, chunk, fix):
    row = {}
    group = excitation._apply_grouping
    def grouped(power, overlap):
        # Force all calls through the same two-spectrum multiply.
        pairs=power.reshape(-1, 1025)
        return t.cat([group(b,overlap) for b in pairs.split(2)]).reshape(*power.shape[:-1],109)

    def tap(which,fn):
        def call(a,b):
            result=fn(a,b)
            if which=="power":
                row.setdefault("window",a[:,0,0].clone())
                row.setdefault("power",result[:,0,0].clone())
            elif which=="exc":
                for field,v in result._asdict().items():
                    row.setdefault(field,v[:,0,0].clone())
            else:
                row.setdefault("pattern",t.stack([a[0,0],b[0,0]]))
                for field,v in result._asdict().items():
                    row.setdefault(field,v[0,0].clone())
            return result
        return call

    with ExitStack() as stack:
        if fix:
            stack.enter_context(patch.object(excitation,"_apply_grouping",grouped))
        for label,attr in [("power","_frame_power"),("exc","_excitation"),("det","_detection")]:
            stack.enter_context(patch.object(batch,attr,tap(label,getattr(batch,attr))))
        row["score"]=two_f_model(y.repeat(n,1),x.repeat(n,1),chunk_frames=chunk)[0]
    print("trace", n, chunk, fix, row["pc"].item(), row["score"].item())
    return row

base=trace(1,1,False)
for size,k in [(2,1),(1,16),(2,16)]:
    test=trace(size,k,False)
    for name,z in test.items():
        print(name,"different",int((z!=base[name]).sum()),"peak",float((z-base[name]).abs().max()))
    forced=trace(size,k,True)
    print("intervention",[(a,float((b-base[a]).abs().max())) for a,b in forced.items() if not t.equal(base[a],b)])
    repeat=trace(size,k,False)
    assert all(t.equal(test[a],repeat[a]) for a in test)
