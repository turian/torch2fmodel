# Is torch2fmodel faster than every reference we can run on a CPU?

No. On a shared x86-64 CPU, three native peers score the same ten-second stereo
pairs with far less CPU time than torch2fmodel: audioeval-rs about 20 times
less, sori-metrics and McGill's C program (AFsp) about 5 times less.
PyEvalAudio, in NumPy, also takes less, by about 1.2 times per pair. We are
faster than Seabass, and than McGill's MATLAB code under Octave in [earlier
measurements](../../docs/performance.md). CUDA is outside this comparison.

## What we ran

The inputs are the six [SASSEC calibration pairs](../six-pairs/inputs.json),
48 kHz stereo PCM16, 10 s each. We measured torch2fmodel at
`42a2bdbd5fb7` (source install) with Torch 2.13.0+cpu and Python 3.12, on an AMD
Ryzen 9 7950X3D with 32 logical CPUs. The machine was shared, with load averages
between 60 and 170. Each engine ran next to the others in rotating order. CPU
time sums all threads and is the figure to compare. Wall time is noisier here.

Peer revisions and build flags are in [build.sh](build.sh). The Rust peers use
`--release` (their own profiles, no `target-cpu=native`). AFsp and peaqb-fast
use `-O3`, above AFsp's shipped `-O`. We compiled C and linked Rust with clang 22
(through `zig cc`) because the machine had no system compiler. Rust was 1.100.1.

## One pair per call, warm process, one thread

Thirty calls per engine (five rounds over six pairs). "Relative" is the median of
each call's CPU time divided by that of the torch2fmodel call in the same round.

| Engine | Median CPU s | Median wall s | Relative CPU | Audio seconds per CPU second | Largest distance from published score |
| --- | ---: | ---: | ---: | ---: | ---: |
| audioeval-rs (Rust) | 0.023 | 0.028 | 0.050 | 437 | 0.0005 |
| sori-metrics (Rust) | 0.093 | 0.106 | 0.215 | 108 | 0.737 |
| AFsp PQevalAudio v9r0 (C) | 0.094 | 0.101 | 0.214 | 106 | 0.0008 |
| PyEvalAudio (NumPy) | 0.370 | 0.424 | 0.80 | 27 | 0.722 |
| **torch2fmodel** | **0.439** | **0.510** | **1** | **23** | **0.0005** |
| Seabass (NumPy) | 1.288 | 1.406 | 2.9 | 7.8 | 0.721 |

torch2fmodel and AFsp time different work at the edges: the AFsp call reads both
WAV files and builds its tables, while the other engines start from samples in
memory. That cost counts against AFsp. AFsp's distance uses its six printed
digits.

## Eight pairs on two threads

One torch2fmodel process scores a batch of eight with two threads. Every other
row is two one-thread processes with four pairs each. Five rounds.

| Engine | Median wall s | Median CPU s |
| --- | ---: | ---: |
| audioeval-rs, 2 processes | 0.147 | 0.186 |
| sori-metrics, 2 processes | 0.501 | 0.795 |
| AFsp, 2 processes | 0.550 | 0.763 |
| **torch2fmodel, 2 processes** | **1.661** | **3.064** |
| PyEvalAudio, 2 processes | 1.885 | 3.315 |
| **torch2fmodel, one batch of 8, 2 threads** | **2.442** | **4.674** |
| Seabass, 2 processes | 5.642 | 10.535 |

In CPU time, one batched two-thread process is the most expensive way we ran
torch2fmodel: 4.7 s, against 3.1 s for two one-thread processes and about 3.5 s
for eight one-thread calls in a row (eight times the warm median above). In wall
time it is slower than two processes, 2.4 s against 1.7 s, but faster than eight
calls in a row, about 4.1 s. It also lost to PyEvalAudio. This run does not
separate the cost of batching from that of the second thread. We did not measure
more than two threads.

## A new process per pair

Three timed rounds after one untimed round that writes Python bytecode caches.
Times include interpreter start, imports and WAV reads.

| Engine | Median CPU s | Median wall s |
| --- | ---: | ---: |
| audioeval-rs | 0.037 | 0.037 |
| AFsp command line | 0.098 | 0.099 |
| sori-metrics | 0.100 | 0.111 |
| PyEvalAudio | 1.25 | 1.28 |
| **torch2fmodel** | **1.59** | **1.79** |
| peaqb-fast command line | 12.3 | 12.7 |
| Seabass | 57 | 61 |

The AFsp, sori-metrics and peaqb-fast rows come from a run whose Python peers
had no bytecode caches. Native programs do not use them. peaqb-fast prints every
frame and is not comparable work. We did not investigate why a cold Seabass call
takes about a minute.

The driver printed these rows to [results](results). The warm rows are in
`warm-42a2bdb.jsonl`. They predate the final driver: we later made the cold mode
add an untimed round, keep bytecode caches and run in the work directory, and
made lint edits. The `commit` field names the scorer's base commit, not the
driver. The profile and the multiplication trial below were one-off checks and
are not part of the driver.

## Where the time goes

A profile of one warm torch2fmodel call puts 49% of operator time in `pow` and
15% in `cumsum`. The excitation stage takes 69% of the call's CPU time.

The cause is frequency spreading. For every spectrum,
[`_spread`](../../torch2fmodel/excitation.py) builds a 109 by 109 transfer matrix
with `pow`, then raises all 11,881 products to the power 0.4. The native peers
call `pow` a few times per band and apply the slopes by repeated multiplication.

The other 31%, about 0.14 s, is framing, FFT, temporal spreading, modulation,
detection and reduction, run as many small PyTorch operations in a per-frame
loop. That alone is six times audioeval-rs's whole call. Faster spreading cannot
close the gap by itself.

## What the peers do differently

None of the differences is lower precision: audioeval-rs, sori-metrics and AFsp
compute in float64 like we do.

| Peer | Spreading | Other differences |
| --- | --- | --- |
| audioeval-rs | Three fixed-exponent `pow` approximations (polynomial and table, tested to 2e-13 relative), geometric series by repeated squaring, the upper slope unrolled by eight | Streams frame by frame. Computes only what the two features need. Real FFT. Matches the published six scores |
| sori-metrics | Library `pow`, slopes and normalizing sums by repeated multiplication | Packs two real frames into one complex FFT. Also computes noise-to-mask features we do not. Misses the published scores by up to 0.74 |
| AFsp | Seven library `pow` calls per band, upper slope by repeated multiplication | Computes all eleven PEAQ Basic features and the neural network, so it does more work than we do and still takes a fifth of the time |
| PyEvalAudio, Seabass | NumPy | Both miss one published score by 0.72. [Known differences](../../research/implementation-comparison.md) |

audioeval-rs, the closest match to our scores, does not get its speed by skipping
work we need: it also runs every frame from the start of the file. We did not
trace the frame schedules of the other peers.

## Ideas to close the gap

A change that moves score bits is a release decision.

1. **Build the transfer matrix by multiplication.** We tried `a.cumprod` in place
   of `upper ** distance`, with `a = upper ** 0.4`, and `normalized ** 0.4`
   outside the matrix. On 32 spectra, spreading fell from 5.2 ms to 1.5 ms of CPU.
   The largest relative difference was 1.3e-15, so bits differ. Gradient cost,
   end-to-end time and CUDA are unmeasured. If spreading is most of the
   excitation share, we would expect a call near 0.25 s, still ten times
   audioeval-rs.
2. **A compiled kernel** for spreading and the per-frame recursions, with its own
   backward. This is the only idea here that could reach the native peers. It
   adds a build step and a second implementation to verify. Unmeasured, as is
   `torch.compile`.
3. **Use processes instead of a two-thread batch on CPU**, or investigate why the
   batch costs more CPU. This changes no code in the scorer.
4. **Keep the process alive.** A cold call is mostly start-up: 1.6 s against 0.44 s
   warm. Importing PyTorch is a cost the native programs do not have.

FFT packing is not worth it: the real FFT is about 2% of operator time.

## Run it

Needs git, curl, Rust, a C toolchain and uv. The SASSEC archive is
[published by AudioLabs](https://www.audiolabs-erlangen.de/content/resources/00_2019-WASPAA-SEBASS/SASSEC.zip).

```sh
sh experiments/peer-speed/build.sh /path/to/new-peers
uv run --locked python experiments/peer-speed/bench.py /path/to/new-peers /path/to/SASSEC.zip /path/to/work
```

## Not measured

CUDA, ARM, more than two threads, a dedicated machine, instruction counts,
memory and backward (no peer offers gradients). McGill's MATLAB code under Octave
was not installed here. GstPEAQ needs GStreamer development files and EAQUAL a
1990s build, and we ran neither. GstPEAQ, EAQUAL and peaqb miss the published
scores in the [six-pair comparison](../../research/implementation-comparison.md).
