"""Run the five waveform scorers on the exact WAV payloads from the seven file paths."""
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import wave

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import cross
import legacy
import torch2fmodel as f
import torch as t

def decode(path,expected):
    with wave.open(str(path),"rb") as file:
        assert (file.getframerate(),file.getsampwidth(),file.getnchannels())==(48000,2,2)
        pcm=file.readframes(file.getnframes())
    assert hashlib.sha256(pcm).hexdigest()==expected
    return cross.normalized(np.frombuffer(pcm,dtype="<i2").reshape(-1,2).T)

def wheel(r,y):
    return f.two_f_model(t.from_numpy(y),t.from_numpy(r),channel_dim=0).item()

def run(engines,root):
    expected={(k,role):h for k,role,h in (s.split() for s in (HERE/"stereo.sha256").read_text().splitlines())}
    pairs={k:(decode(a,expected.pop((k,"ref"))),decode(b,expected.pop((k,"pred"))))
           for k,a,b in legacy.inputs(root)}
    assert len(pairs)==14 and not expected
    print("MATCHED 28 payloads against legacy run 49826661127")
    scores={"torch2fmodel":wheel}
    for key,adapter in (("McGill",cross.octave_peer),("audioeval-rs",cross.rust_peer),("python",cross.python_peers)):
        folder=root/key
        folder.mkdir()
        fn=adapter.prepare(engines,folder)
        scores.update(fn if isinstance(fn,dict) else {key:fn})
    start=time.monotonic()
    results={}
    for i,(key,(a,b)) in enumerate(pairs.items(),1):
        row=results[key]={}
        for engine,fn in scores.items():
            try:
                value=float(fn(a.copy(),b.copy()))
                row[engine]=value if math.isfinite(value) else str(value)
            except Exception as exc:
                row[engine]=type(exc).__name__+" "+str(exc)[:95]
        elapsed=time.monotonic()-start
        print("MATCH",key,json.dumps(row,allow_nan=False))
        print(i,len(pairs),"elapsed_s",round(elapsed),"eta_s",round(elapsed*(len(pairs)-i)/i))
    for engine in scores:
        identity,first,last,gain,flip=(results[key][engine] for key in ("identity","distorted","repeat","gain","gain-flip"))
        assert identity==100 and abs(first-last)<=4e-8
        assert 0<gain<100 and abs(gain-flip)<=4e-8 and abs(first-gain)>4e-8
        print("EARLY SIGNAL",engine,"indistinguishable" if abs(first-identity)<=4e-8 else "distinguished")
    assert len(scores)==5

with TemporaryDirectory() as d:
    run(Path(sys.argv[1]).resolve(),Path(d))
