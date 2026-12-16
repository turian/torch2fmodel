"""Change only the left prediction sign on an interior-score stereo control."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import cross
import numpy as np
import torch as t
import torch2fmodel as f
from torch2fmodel import waveform,batch

def observed(r,y):
    powers=[]
    original=waveform.mcgill_frame_power
    def tap(z):
        power=original(z)
        powers.append(power)
        return power
    with patch.object(waveform,"mcgill_frame_power",tap):
        p=waveform._precursors(r,y)
    b=batch._batch_precursors(r[None],y[None],chunk_frames=16)
    scalar=t.stack((*f.features(r,y),*f.score(r,y)))
    tiled=t.stack((*f.features_batch(r[None],y[None]),*f.score_batch(r[None],y[None]))).flatten()
    assert t.allclose(scalar,tiled,atol=4e-8,rtol=0)
    print("TORCH",scalar.tolist(),tiled.tolist(),p.plan.bounds,p.plan.retained,
          int(b.eligible_mask.sum()),int((p.probability>.5).sum()))
    assert 0 < scalar[-1] < 100
    return (t.stack(powers),*p[1:],b.retained_mask,b.eligible_mask,*b[3:],scalar,tiled)

def run(engines,tmp):
    pairs={k:(cross.normalized(r),cross.normalized(y)) for k,r,y in cross.fixtures()}
    r,y=pairs["gain"]
    other,flip=pairs["gain-flip"]
    assert np.array_equal(r,other) and np.array_equal(y[0],-flip[0]) and np.array_equal(y[1],flip[1])
    def counts(z):
        pcm=t.from_numpy(z)*32768
        assert t.equal(pcm,pcm.short().float())
        return pcm.short()
    a,b,c=map(counts,(r,y,flip))
    for z in (b,c):
        print("LEFT_RIGHT_PRODUCT",int(z[0].long()@z[1].long()))
    left,right=observed(a,b),observed(a,c)
    assert all(t.equal(u,v) for u,v in zip(left,right,strict=True))
    print("EXACT TORCH power, precursors, masks, features and scores")
    trace,evaluate=cross.octave_peer._observer()
    source,shims=trace.prepare_observer(tmp)
    ref=trace.write_fixture(tmp/"a.wav",a.T.tolist())
    native=[]
    for key,z in (("gain",b),("gain-flip",c)):
        pred=trace.write_fixture(tmp/(key+".wav"),z.T.tolist())
        bits,values=evaluate(source,shims,ref,pred)
        obs=trace.run(source,shims,ref,pred,"anchor")
        assert obs["feature_bits"]==bits
        print("MCGILL",key,bits,values,obs["bounds"],len(obs["stored_frames"]))
        assert abs(values["raw"]-left[-2][-2].item())<4e-8
        native.append(obs)
    for key in ("bounds","stored_frames","feature_bits","modulation","weights","pc","qc","filter_history_sha256"):
        print("MCGILL SAME",key,native[0][key]==native[1][key])
        assert native[0][key]==native[1][key]

    py=cross.python_peers.prepare(engines,tmp)
    rust=cross.rust_peer.prepare(engines,tmp)
    for name,score in {**py,"audioeval-rs":rust}.items():
        scores=[score(*(v.copy() for v in pairs[key])) for key in ("gain","gain-flip","identity","gain")]
        print("CONTROL",name,scores)
        assert 0<scores[0]<100 and abs(scores[0]-scores[2])>4e-8
        assert max(abs(scores[i]-scores[0]) for i in (1,3))<=4e-8

    from seabass.core.model_output_variables import PeaqModelOutputVariables
    from seabass.core.features.spectral import stft
    for key in ("distorted","identity","gain"):
        ref,pred=pairs[key]
        mov=PeaqModelOutputVariables(pred.copy(),ref.copy())
        full=stft(mov.ref_signal)
        selection=slice(mov.frame_start,mov.frame_end)
        assert np.array_equal(full[...,selection],mov.ref_stft)
        print("SEABASS",key,selection, "equal_cropped",np.array_equal(mov.ref_stft,mov.test_stft))

with TemporaryDirectory() as d:
    run(Path(sys.argv[1]).resolve(),Path(d))
