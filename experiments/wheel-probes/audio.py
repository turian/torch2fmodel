"""Compare published CPU wheel with pristine and observed McGill on identical PCM."""
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave
import torch as t
import torch2fmodel as f
from torch2fmodel.waveform import _precursors

exp = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(exp / "band-edge-impact"))
import measure
from compare import pcm, MANIFEST
import trace

t.set_num_threads(1)
t.manual_seed(303)
def short(x):
    return x.round().clamp(-32768, 32767).short()

def excerpt(root, row, role="reference"):
    buf = bytearray(pcm(MANIFEST["cases"][row][role], root))
    x = t.frombuffer(buf, dtype=t.int16).reshape(-1, 2).T
    mid = x.shape[1] // 2
    return x[:,mid-48000:mid+48000].contiguous()

def voice(root):
    wav = root / "speech.wav"
    subprocess.run(["espeak-ng","-s","153","-w",str(wav),"Can you hear the last few seconds of the recording clearly?"],check=True)
    with wave.open(str(wav),"rb") as w:
        assert w.getsampwidth()==2 and w.getnchannels()==1
        samples=t.frombuffer(bytearray(w.readframes(w.getnframes())),dtype=t.int16).double()
        up=t.nn.functional.interpolate(samples.view(1,1,-1),size=round(samples.numel()*48000/w.getframerate()),mode="linear",align_corners=False)
        return short(up.view(1,-1)[:,12000:108000].repeat(2,1))

def cases(root):
    x = excerpt(root,0)
    v = excerpt(root,2)
    assert x.shape == v.shape == (2,96000)
    yield "identity", x, x
    yield "separation", x, excerpt(root,0,"test")
    yield "vocal", v, excerpt(root,2,"test")
    yield "gain", v, short(v.double()*.8)
    yield "noise", x, short(x.double()+t.randn(x.shape,dtype=t.double)*160)
    y=v.clone()
    y[:,45000:49800]=0
    yield "dropout",v,y
    y=v.clone()
    y[0]=short(-v[0].double())
    yield "left-inverted",v,y
    j=t.arange(-48,49,dtype=t.double)
    h=t.sinc(j*(14000/48000))*t.hann_window(97,periodic=False,dtype=t.double)
    y=short(t.nn.functional.conv1d(x[:,None].double(),(h/h.sum()).view(1,1,-1),padding=48)[:,0])
    for n in [0,1,1023,2048,24000]:
        floor=short(t.randn((2,n),dtype=t.double)*2)
        yield f"intro-{n}",t.cat([floor,x],1),t.cat([floor,y],1)
    r=voice(root)
    blur=t.nn.functional.avg_pool1d(r.double(),9,stride=1,padding=4)
    i=t.arange(r.shape[-1],dtype=t.double)
    a=((9600-(i-48000).abs())/240).clamp(0,1)
    yield "speech-recovery",r,short(blur*a+r*(1-a))
    yield "speech-blur",r,short(blur)
    for loc in (26571,26572):
        r=t.zeros((2,49152),dtype=t.short)
        r[0,24528]=201
        r[1,loc]=201
        r[:,28672:]=v[:,:20480]
        yield f"gate-{loc}",r,x[:,:49152]

def compare(root,source,shims,name,r,y):
    paths=[trace.write_fixture(root/(key+".wav"),w.T.tolist()) for key,w in (("ref",r),("test",y))]
    bits,orig=measure.evaluate(source,shims,*paths)
    obs=trace.run(source,shims,*paths,"anchor")
    assert obs["feature_bits"]==bits,"observer changed original features"
    pre=_precursors(r,y)
    frames=list(pre.plan.retained)
    exact=obs["bounds"]==list(pre.plan.bounds) and obs["stored_frames"]==frames
    diffs=[]
    for k,z in zip(["modulation","weights","pc","qc"],pre[1:]):
        measured=t.tensor(obs[k],dtype=t.double)
        assert z.shape==measured.shape,(k,z.shape,measured.shape)
        if k=="pc":
            exact=exact and t.equal(measured>.5,z>.5)
        diffs.append((measured-z).abs().max().item())
    scal=(*f.features(r,y),*f.score(r,y))
    batch=(*f.features_batch(r[None],y[None]),*f.score_batch(r[None],y[None]))
    public=f.two_f_model(y.double()/32768,r.double()/32768,channel_dim=0)
    errors=[max(abs(z.item()-orig[k]) for z in (u,b)) for u,b,k in zip(scal,batch,("avg_mod_diff1","adb","raw","clipped"))]
    errors.append(abs(public.item()-orig["clipped"]))
    ok=exact and all(math.isfinite(e) and e<=limit for e,limit in zip(errors,[1e-8,1e-9,4e-8,4e-8,4e-8]))
    print(name,"frames",len(frames),"bounds",pre.plan.bounds,"exact",exact,"clipped",round(public.item(),5),
          "errors",*[f"{e:.3g}" for e in errors],"precursors",*[f"{e:.3g}" for e in diffs], "OK" if ok else "INVESTIGATE",flush=True)
    return ok and all(math.isfinite(e) and e<=1e-7 for e in diffs),public.item(),len(frames)
with tempfile.TemporaryDirectory() as d,t.no_grad():
    root=Path(d)
    source,shims=trace.prepare_observer(root)
    measure.stage_audio(root)
    results=[]
    for name,r,y in cases(root):
        try:
            results.append(compare(root,source,shims,name,r,y))
        except Exception as exc:
            print("INCOMPLETE",name,type(exc).__name__,str(exc).splitlines()[-1][:150],flush=True)
    print("matched",sum(r[0] for r in results),"of 16","observed",len(results),"frames",sum(r[2] for r in results))
    assert len(results)==16 and all(r[0] for r in results) and min(r[1] for r in results)<99
