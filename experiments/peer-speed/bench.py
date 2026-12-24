"""Time torch2fmodel against the pinned peers built by build.sh, in interleaved rounds.

Run with the repository environment:
  uv run --locked python experiments/peer-speed/bench.py PEERS SASSEC.zip WORKDIR

latency     one pair per call in a warm process, one thread
throughput  eight pairs on two threads (torch batch) or two processes
cold        a new process per pair, including imports and WAV reads

Wall time comes from the parent. CPU time sums every thread of every worker.
"""

import argparse
import hashlib
import io
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import wave
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINES = ("torch2fmodel", "audioeval-rs", "sori", "afsp", "seabass", "pyevalaudio")


def stage(archive, work):
    manifest = json.loads((HERE.parent / "six-pairs" / "inputs.json").read_text())
    paths = []
    with zipfile.ZipFile(archive) as z:
        for i, case in enumerate(manifest["cases"]):
            for role in ("reference", "test"):
                name = case[role]
                member = "anker_mix/" + name[7:] if name.startswith("anchor/") else name
                data = z.read("SASSEC/Signals/" + member)
                if hashlib.sha256(data).hexdigest() != manifest["sha256"][name]:
                    raise ValueError("Unexpected bytes for " + name)
                # Rewrite with a plain 44-byte header, which the audioeval-rs adapter assumes.
                path = work / f"{i}-{role}.wav"
                with wave.open(io.BytesIO(data)) as source, wave.open(str(path), "wb") as staged:
                    if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (2, 2, 48000):
                        raise ValueError("Expected 48 kHz stereo PCM16")
                    staged.setparams(source.getparams())
                    staged.writeframes(source.readframes(source.getnframes()))
                paths.append(str(path))
    return paths, [float(case["target"]) for case in manifest["cases"]]


def command(engine, peers, work, paths, threads=1):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), NUMBA_NUM_THREADS=str(threads),
               MPLBACKEND="Agg")
    worker = [str(HERE / "worker.py"), engine, str(threads), *paths]
    if engine == "torch2fmodel":
        return [sys.executable, *worker], env
    if engine in ("seabass", "pyevalaudio"):
        source = "seabass/src" if engine == "seabass" else "pyeval/Installation"
        venv = "seabass-venv" if engine == "seabass" else "pyeval-venv"
        env["PYTHONPATH"] = str(peers / "src" / source)
        return [str(peers / venv / "bin/python"), *worker], env
    if engine == "afsp":
        return [str(peers / "bin/afsp"), str(work / f"afsp-{os.urandom(4).hex()}.log"), *paths], env
    return [str(peers / "bin" / {"audioeval-rs": "audioeval", "sori": "sori"}[engine]), *paths], env


def cpu_seconds(pid):
    return sum(int(p.read_text().split()[0]) for p in Path(f"/proc/{pid}/task").glob("*/schedstat")) / 1e9


class Worker:
    def __init__(self, engine, peers, work, paths, threads=1):
        args, env = command(engine, peers, work, paths, threads)
        self.log = Path(args[1]) if engine == "afsp" else None
        self.process = subprocess.Popen(args, env=env, text=True, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def send(self, indices):
        print(*indices, file=self.process.stdin, flush=True)

    def receive(self, indices):
        reply = self.process.stdout.readline()
        if not reply:
            raise RuntimeError(f"{self.process.args[:3]} exited with {self.process.wait()}")
        if not self.log:
            return [float(x) for x in reply.split()]
        text = self.log.read_text()
        adb, mod = ([float(x) for x in re.findall(key + r": (\S+)", text)][-len(indices):]
                    for key in ("ADBB", "AvgModDiff1B"))
        return [min(max(56.1345 / (1 + (-0.0282 * m - 0.8628) ** 2) - 27.1451 * a + 86.3515, 0), 100)
                for a, m in zip(adb, mod)]

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def timed(workers, jobs):
    """Send one job to each worker at once. Return wall s, CPU s and scores."""
    cpu = sum(cpu_seconds(w.process.pid) for w in workers)
    start = time.perf_counter()
    for worker, job in zip(workers, jobs):
        worker.send(job)
    scores = [s for worker, job in zip(workers, jobs) for s in worker.receive(job)]
    wall = time.perf_counter() - start
    return wall, sum(cpu_seconds(w.process.pid) for w in workers) - cpu, scores


def cold(args, env, stdin, cwd):
    start = time.perf_counter()
    process = subprocess.Popen(args, env=env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, text=True)
    process.stdin.write(stdin)
    process.stdin.close()
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode:
        raise RuntimeError(f"{args[:3]} exited with {process.returncode}")
    return time.perf_counter() - start, usage.ru_utime + usage.ru_stime


def rotate(items, by):
    by %= len(items)
    return items[by:] + items[:by]


def report(mode, samples, baseline):
    """Summarize rows keyed by engine. Each ratio pairs calls made next to each other."""
    for name, rows in samples.items():
        ratio = [row[1] / base[1] for row, base in zip(rows, samples[baseline])]
        print(json.dumps({
            "mode": mode, "engine": name, "calls": len(rows),
            "wall_median_s": round(statistics.median(r[0] for r in rows), 4),
            "wall_min_s": round(min(r[0] for r in rows), 4),
            "cpu_median_s": round(statistics.median(r[1] for r in rows), 4),
            "cpu_min_s": round(min(r[1] for r in rows), 4),
            "cpu_over_torch": round(statistics.median(ratio), 3)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("peers", type=Path)
    parser.add_argument("sassec", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--modes", nargs="+", default=["latency", "throughput", "cold"],
                        choices=["latency", "throughput", "cold"])
    parser.add_argument("--engines", nargs="+", default=list(ENGINES), choices=ENGINES)
    args = parser.parse_args()
    if "torch2fmodel" not in args.engines:
        parser.error("torch2fmodel is the baseline")
    peers, work = args.peers.resolve(), args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    paths, targets = stage(args.sassec, work)
    six = range(len(targets))

    def head():
        return subprocess.check_output(["git", "-C", HERE, "rev-parse", "HEAD"], text=True).strip()

    print(json.dumps({"commit": head(), "cpu": platform.processor() or platform.machine(),
                          "logical_cpus": os.cpu_count(), "load": os.getloadavg(), "rounds": args.rounds}))

    if "latency" in args.modes:
        workers = {n: Worker(n, peers, work, paths) for n in args.engines}
        for worker in workers.values():
            timed([worker], [[0]])  # warmup
        samples, scores = {n: [] for n in workers}, {}
        for round_ in range(args.rounds):
            for pair in six:
                for name in rotate(args.engines, round_ + pair):
                    wall, cpu, (score,) = timed([workers[name]], [[pair]])
                    samples[name].append((wall, cpu))
                    if scores.setdefault((name, pair), score) != score:
                        raise ValueError(f"{name} changed its score for pair {pair}")
        for worker in workers.values():
            worker.close()
        report("latency, 1 thread, per pair", samples, "torch2fmodel")
        for name in args.engines:
            off = [scores[name, i] - targets[i] for i in six]
            print(json.dumps({"engine": name, "scores": [round(scores[name, i], 4) for i in six],
                                  "largest_distance_from_published": round(max(map(abs, off)), 4)}))
        print(json.dumps({"load": os.getloadavg()}), flush=True)

    if "throughput" in args.modes:
        jobs = [0, 1, 2, 3, 4, 5, 0, 1]
        halves = [jobs[::2], jobs[1::2]]
        setups = {"torch2fmodel": ([Worker("torch2fmodel", peers, work, paths, threads=2)], [jobs]),
                  "torch2fmodel x2": ([Worker("torch2fmodel", peers, work, paths) for _ in halves], halves)}
        for name in args.engines:
            if name != "torch2fmodel":
                setups[name] = ([Worker(name, peers, work, paths) for _ in halves], halves)
        for workers, work_ in setups.values():
            timed(workers, work_)
        samples = {n: [] for n in setups}
        for round_ in range(args.rounds):
            for name in rotate(list(setups), round_):
                samples[name].append(timed(*setups[name])[:2])
        for workers, _ in setups.values():
            for worker in workers:
                worker.close()
        report("throughput, 8 pairs, 2 threads", samples, "torch2fmodel")
        print(json.dumps({"load": os.getloadavg()}), flush=True)

    if "cold" in args.modes:
        names = list(args.engines) + (["afsp-cli", "peaqb-fast-cli"] if "afsp" in args.engines else [])
        samples = {n: [] for n in names}
        # Round -1 is untimed. It writes Python's bytecode caches and warms the page cache.
        for round_ in range(-1, args.rounds):
            pair = round_ % len(targets)
            ref, test = paths[2 * pair : 2 * pair + 2]
            for name in rotate(names, round_):
                if name == "afsp-cli":
                    call = [str(peers / "bin/afsp-cli"), "-i", "0", ref, test], None
                elif name == "peaqb-fast-cli":
                    call = [str(peers / "bin/peaqb-cli"), "-r", ref, "-t", test], None
                else:
                    call = command(name, peers, work, [ref, test])
                seconds = cold(*call, stdin="0\n", cwd=work)  # peaqb writes files
                if round_ >= 0:
                    samples[name].append(seconds)
        report("cold process, per pair", samples, "torch2fmodel")
        print(json.dumps({"load": os.getloadavg()}), flush=True)


if __name__ == "__main__":
    main()
