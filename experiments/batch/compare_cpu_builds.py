"""One-run, same-host replay of the frozen release gradient study."""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch2fmodel

import probe_gradients as probe


def pcm_digest(tensor):
    data = tensor.contiguous().view(torch.uint8).flatten().tolist()
    return hashlib.sha256(bytes(data)).hexdigest()


def main():
    expected, temp = sys.argv[1:]
    if torch.__version__ != expected:
        raise RuntimeError(f"Expected {expected}, imported {torch.__version__}")
    print(f"Observed {sys.version.split()[0]} {torch.__version__} {torch2fmodel.__file__}", flush=True)
    torch.set_num_threads(1)
    frozen = (Path(temp) / "gradient-versions")
    frozen.mkdir(exist_ok=True)
    old = expected == "2.13.0+cpu"
    record = probe.observed
    failures = []

    def run(name, fn, ref, test, *args):
        # Retain the ordinary measurements while keeping later independent
        # tests observable if an earlier registered gate rejects a fixture.
        def observe(reference, estimate, *, batched, active, backward):
            result = record(reference, estimate, batched=batched, active=active, backward=backward)
            if backward:
                scores, branches, grads = result
                data = dict(ref=pcm_digest(reference), test=pcm_digest(estimate),
                            scores=scores, branches=branches, grads=grads)
                path = frozen / f"{name}-{'batch' if batched else 'scalar'}.pt"
                if old:
                    torch.save(data, path)
                else:
                    baseline = torch.load(path, weights_only=True, map_location="cpu")
                    if (baseline["ref"], baseline["test"]) != (data["ref"], data["test"]):
                        raise ValueError(f"{name} PCM differs between Torch builds")
                    stats = {k: probe.compare_component(k, baseline["grads"][k], grads[k]) for k in grads}
                    changes = probe.branch_changes(baseline["branches"], branches)
                    print(json.dumps(dict(cross_build=name, path="batch" if batched else "scalar",
                                          ref=data["ref"], test=data["test"], base=baseline["scores"],
                                          current=scores, gradients=stats, changed_branches=changes),
                                     allow_nan=False), flush=True)
            return result

        try:
            with patch.object(probe, "observed", observe):
                fn(ref, test, *args)
        except (RuntimeError, ValueError) as exc:
            failures.append(name)
            print(f"REGISTERED FAIL {name}: {exc}", flush=True)
        else:
            print(f"REGISTERED PASS {name}", flush=True)

    ref, test = (x[:2] for x in probe.mixed_fixture())
    run("sustained", lambda r, t: probe.compare("sustained", r, t, 0), ref, test)
    run("cross_chunk", probe.cross_chunk, ref, test)
    ref, test = probe.asymmetric()
    run("asymmetric", lambda r, t: probe.compare("asymmetric", r, t, 0), ref, test)
    run("asymmetric_flipped", lambda r, t: probe.compare("asymmetric", r, t, 1),
        ref.flip(0), test.flip(0))
    if failures:
        raise SystemExit(f"Rejected components on {expected}: {failures}")


if __name__ == "__main__":
    main()
