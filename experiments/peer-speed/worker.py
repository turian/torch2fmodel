"""A persistent Python scorer. Usage: worker.py ENGINE THREADS REF TEST [REF TEST ...]

Each input line lists pair indices. torch2fmodel scores them as one batch. The
NumPy peers score them one at a time.
"""

import sys
import wave

engine, threads, paths = sys.argv[1], int(sys.argv[2]), sys.argv[3:]


def read(path):
    with wave.open(path, "rb") as stream:
        channels = stream.getnchannels()
        return channels, stream.readframes(stream.getnframes())


if engine == "torch2fmodel":
    import torch

    from torch2fmodel import two_f_model

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    def load(path):
        channels, data = read(path)
        pcm = torch.frombuffer(bytearray(data), dtype=torch.int16)
        return pcm.reshape(-1, channels).T.float() / 32768

    refs, tests = [load(p) for p in paths[::2]], [load(p) for p in paths[1::2]]

    def score(indices):
        with torch.no_grad():
            preds = torch.stack([tests[i] for i in indices])
            target = torch.stack([refs[i] for i in indices])
            return two_f_model(preds, target, channel_dim=1).tolist()

else:
    import numpy as np


    def load(path):
        channels, data = read(path)
        return np.frombuffer(data, "<i2").reshape(-1, channels).T.astype(np.float32) / 32768

    refs, tests = [load(p) for p in paths[::2]], [load(p) for p in paths[1::2]]
    if engine == "seabass":
        from seabass.core.models.mms import estimated_mean_mushra_score

        def one(ref, test):
            # Seabass scales its arguments in place.
            return float(estimated_mean_mushra_score(
                test_signal=test.copy(), ref_signal=ref.copy(), fs=48000, clip=True))

    elif engine == "pyevalaudio":
        from PyEvalAudio import PEAQ

        model = PEAQ(mode="basic", Amax=1, verbose=False)

        def one(ref, test):
            return float(model.compute_2fmodel_from_waveform(x_T=test.copy(), x_R=ref.copy()))

    else:
        raise ValueError(engine)

    def score(indices):
        return [one(refs[i], tests[i]) for i in indices]

reply = sys.stdout
sys.stdout = sys.stderr  # Keep peer printouts out of the reply stream.
for line in sys.stdin:
    print(*score([int(i) for i in line.split()]), file=reply, flush=True)
