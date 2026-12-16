"""Functional replay only. Keep the normalized and PCM16 cases separate."""
from pathlib import Path
import hashlib
import json
import math
import sys
import tempfile
import time
import traceback

import numpy as np
import torch
import torch2fmodel

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "six-pairs")]
import octave_peer
import python_peers
import rust_peer

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def fixtures():
    i = np.arange(65536)
    def square(n):
        return 2 * ((i // n) % 2) - 1

    a = 6000 * square(37)
    b = 4500 * square(53) + 300 * square(37)
    r = np.stack([a,b])
    y = r.copy()
    y[0,:1024] = 22000 * square(7)[:1024]
    r[:,:1504] = 0
    y[:,1024:1504] = 0
    # Active nonidentical stereo pair with observable cross-channel sign.
    assert abs((y[0] @ y[1])) > 0
    yield "distorted", r, y
    yield "identity", r, r
    yield "left-flip", r, y * np.array([[-1],[1]])
    gain = y * 0.8
    yield "gain", r, gain
    flipped = gain * np.array([[-1],[1]])
    assert np.array_equal(flipped[1],gain[1]) and np.array_equal(flipped[0],-gain[0])
    assert (flipped[0] @ flipped[1]) == -(gain[0] @ gain[1]) != 0
    yield "gain-flip", r, flipped

    # Exact float32 witness from issue 306. Keep the full 8193-sample tail.
    z = np.zeros((1,8193), dtype=np.float32)
    z[0,:1025] = 12000 * square(17)[:1025]
    z[0,2200] = 201
    w = (z.astype(np.float64) * float.fromhex("0x1.f5ac24e108cd2p-1")).astype(np.float32)
    w[0,2048:3072] = 4000 * square(3)[:1024]
    w[0,1025] = float.fromhex("-0x1.77883p-20") * 32768
    w[0,1027] = float.fromhex("-0x1.e74648p-46") * 32768
    for c in (1,2):
        target = z.repeat(c, axis=0)
        pred = w.repeat(c, axis=0)
        yield f"boundary-{c}", target, pred
        yield f"rounded-{c}", target, pred.round()

    i = np.arange(131072)
    for ix,n in enumerate((128,32,0,0)):
        base = 200 * square(24)
        ref = (base + 8 * square(13)) * (i < n*1024)
        pred = base + (16+ix) * square(13)
        yield f"mixed-{ix}", ref[None], pred[None]
    t = torch.Generator().manual_seed(249)
    shape = (1,26*1024 + 317)
    v = torch.randint(500,6001,shape,generator=t) * (2*torch.randint(2,shape,generator=t)-1)
    quiet = (v.numpy() // 8).astype(np.float32)
    for name,g in [("zero",0),("tiny",2**-40),("active",.5)]:
        yield "quiet-"+name, quiet, quiet*g
    constant = np.full_like(z,201)
    yield "running-mean-input",constant,constant
    yield "repeat",r,y

def normalized(x):
    z = np.ascontiguousarray(x,dtype="<f4") / np.float32(32768)
    assert np.isfinite(z).all() and abs(z).max()<=1
    return z

def run(engines, root):
    def wheel(r,y):
        return torch2fmodel.two_f_model(torch.from_numpy(y),torch.from_numpy(r),channel_dim=0).item()
    models = {"torch2fmodel":wheel}
    failed = []
    for name,adapter in [("McGill",octave_peer),("audioeval-rs",rust_peer),("Python",python_peers)]:
        scratch = root/name
        scratch.mkdir()
        try:
            result = adapter.prepare(engines,scratch)
            models.update(result if isinstance(result,dict) else {name:result})
        except Exception:
            failed.append(name)
            traceback.print_exc()
    rows = {name:{} for name in models}
    pairs = {key:(normalized(r),normalized(y)) for key,r,y in fixtures()}
    start = time.monotonic()
    for j,(key,(r,y)) in enumerate(pairs.items(),1):
        digest = hashlib.sha256(r.tobytes()+y.tobytes()).hexdigest()
        print("INPUT",key,r.shape,digest)
        for name,score in models.items():
            if name=="McGill" and np.any(y*32768 != np.rint(y*32768)):
                rows[name][key]="requires PCM16"
                continue
            try:
                value = float(score(r.copy(),y.copy()))
                rows[name][key]=value if math.isfinite(value) else str(value)
            except Exception as exc:
                rows[name][key]=type(exc).__name__
                print("EXCEPTION",name,key,repr(exc)[:170])
        elapsed = time.monotonic()-start
        print("ROW",j,len(pairs),key,{n:v[key] for n,v in rows.items()},
              "elapsed_s",round(elapsed,1),"eta_s",round(elapsed*(len(pairs)-j)/j,1))
    for name,values in rows.items():
        print("RESULT",name,json.dumps(values,allow_nan=False))
        first,last=values["distorted"],values["repeat"]
        if not (isinstance(first,float) and isinstance(last,float) and abs(first-last)<=4e-8
                and isinstance(values["identity"],float) and abs(first-values["identity"])>4e-8):
            failed.append(name)
    for key in ("boundary-1","rounded-1","boundary-2","rounded-2"):
        r,y = [torch.from_numpy(x) for x in pairs[key]]
        for chunk in (1,16):
            one = torch2fmodel.two_f_model(y,r,channel_dim=0,chunk_frames=chunk)
            two = torch2fmodel.two_f_model(y.repeat(2,1,1),r.repeat(2,1,1),channel_dim=1,chunk_frames=chunk)
            print("DUPLICATE",key,chunk,one.item(),two.tolist())
    assert not failed and len(rows)==5,failed

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        run(Path(sys.argv[1]).resolve(),Path(folder))
