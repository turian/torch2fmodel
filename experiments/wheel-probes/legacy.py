"""Exercise the remaining pinned six-pair adapters with exact stereo PCM16 only."""
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import wave
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross import fixtures
import alternatives as alt

ENGINES = {
    "sori": alt.sori,
    "afsp": alt.afsp,
    "eaqual": alt.eaqual,
    "gstpeaq": alt.gst,
    "peaqb-fast": alt.peaqb,
    "peaqb-beta": lambda folder: alt.peaqb(folder, "peaqb-beta"),
    "audioread": alt.modern_mcgill,
}

def inputs(root):
    rows = []
    for key,ref,pred in fixtures():
        if key.startswith("boundary-") or key in ("rounded-1","quiet-tiny"):
            continue
        if key=="quiet-active":
            key,pred="quiet-active-rounded",np.rint(pred)
        paths = []
        for role,v in (("ref",ref),("pred",pred)):
            if len(v)==1:
                v = np.repeat(v,2,axis=0)
            assert np.array_equal(v, v.astype("<i2"))
            data = v.astype("<i2").T.tobytes()
            path = root/f"{key}-{role}.wav"
            with wave.open(str(path),"wb") as f:
                f.setparams((2,2,48000,0,"NONE",""))
                f.writeframes(data)
            print("PCM",key,role,hashlib.sha256(data).hexdigest())
            paths.append(path)
        rows.append((key,*paths))
    return rows

def run(name,folder,rows):
    scores = {}
    def capture(impl, key, value, **features):
        print("VALUE",name,key,value,features)
        scores[key]=value
    def ordered():
        for item in rows:
            print("CASE",name,item[0])
            yield item
    start=time.monotonic()
    try:
        with patch.object(alt,"cases",ordered),patch.object(alt,"score",capture):
            ENGINES[name](folder)
    except Exception as exc:
        print("BLOCKED",name,type(exc).__name__,str(exc)[:240])
        if isinstance(exc,subprocess.CalledProcessError) and exc.stdout:
            print(exc.stdout[-750:])
    print("LEGACY",name,len(scores),len(rows),"seconds",round(time.monotonic()-start,2),scores)
    return scores

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:

        root = Path(d)
        rows=inputs(root)
        # Keep short or empty inputs last for adapters that abort on errors.
        priority=["distorted","identity","left-flip","gain","gain-flip","mixed-0","mixed-1","repeat"]
        rows.sort(key=lambda item:priority.index(item[0]) if item[0] in priority else len(priority))
        incomplete=[]
        for name in sys.argv[1:] or ENGINES:
            folder=root/name
            folder.mkdir()
            scores=run(name,folder,rows)
            if len(scores)!=len(rows) or not all(map(math.isfinite,scores.values())):
                incomplete.append(name)
        print("INCOMPLETE",incomplete)
        if incomplete:
            raise SystemExit(1)
