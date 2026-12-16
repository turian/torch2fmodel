"""Compare ordinary float32 controls and deliberately tuned float32 boundaries."""
import time
import torch as t
from torch2fmodel import batch, two_f_model
t.set_num_threads(1)
t.set_num_interop_threads(1)
t.manual_seed(9123)
start=time.monotonic()

def controls():
    worst=0
    scores=[]
    for k in range(6):
        n=(5120, 8193, 16448, 24736, 33600, 48000)[k]
        x=t.arange(n)/48000
        r=t.stack([(.15*t.sin(2*t.pi*(120+i*57)*x)+.02*t.randn(n)) for i in range(8)])
        r[0].zero_()
        r[1,:n//3]=0
        r[2,n//2:]=0
        y=r.clone()
        y[0]=r[3]
        y[1:3]*=.7
        y[3:5]+=.03*t.randn(2,n)
        y[5,n//2:n//2+1024]=0
        y[6]=t.nn.functional.avg_pool1d(r[6:7],7,1,3)[0]
        assert r.dtype==y.dtype==t.float32
        expected=t.stack([two_f_model(a,b,chunk_frames=1) for a,b in zip(y,r)])
        for chunk in (1,16):
            actual=two_f_model(y,r,chunk_frames=chunk)
            assert t.isfinite(actual).all() and t.isfinite(expected).all()
            worst=max(worst,float((actual-expected).abs().max()))
        scores.extend(expected.tolist())
        print("normal",len(scores),n,"worst",worst,"elapsed",time.monotonic()-start)
    assert min(scores)<99 and worst<=4e-8

def search():
    r=t.zeros(8193,dtype=t.int16)
    r[:1025]=12000*(2*((t.arange(1025)//17)%2)-1)
    r[2200]=201
    x=r.float()/32768
    y=(x.double()*float.fromhex("0x1.f5ac24e108cd2p-1")).float()
    y[2048:3072]=4000*(2*((t.arange(1024)//3)%2)-1)/32768
    def pc(size):
        a=r.repeat(size,1,1)
        b=(y.double()*32768).repeat(size,1,1)
        return batch._batch_precursors(a,b,chunk_frames=1).probability[0,0].item()
    def check():
        a,b=pc(1),pc(2)
        if (a>.5)==(b>.5):
            return False
        for _ in range(2):
            v=two_f_model(y,x,chunk_frames=1)
            w=two_f_model(y.repeat(2,1),x.repeat(2,1),chunk_frames=1)
            assert abs(float(w[0]-v))>4e-8
            print("witness",[(j,float(y[j]).hex()) for j in range(1025,2048) if y[j]!=0],
                  a,b,v.item(),w.tolist(),"default",two_f_model(y,x).item())
        return True
    print("rounded",pc(1),pc(2),two_f_model(y,x,chunk_frames=1).item(),two_f_model(y,x).item())
    if check():
        return
    for j in range(1025,1057):
        # Leave the first fitted sample in place and refine its residual.
        radius=1. if j==1025 else 1e-5
        lo,hi=-radius,radius
        y[j]=lo/32768
        left=pc(1)>.5
        y[j]=hi/32768
        if (pc(1)>.5)==left:
            y[j]=0
            continue
        for _ in range(52):
            y[j]=(lo+hi)/65536
            val=y[j].item()*32768
            if val in (lo,hi):
                break
            if (pc(1)>.5)==left:
                lo=val
            else:
                hi=val
        for z in (lo,hi):
            y[j]=z/32768
            if check():
                return
        if j!=1025:
            y[j]=0
        print("bisected",j,lo,hi,"elapsed",time.monotonic()-start)
        if time.monotonic()-start>103:
            break
    print("no float32 witness found")
with t.no_grad():
    controls()
    search()
print("total",time.monotonic()-start)
