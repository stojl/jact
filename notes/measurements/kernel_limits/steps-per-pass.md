# Several steps per cohort pass

20 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12 · `90ef027`

The [benchmark](steps_per_pass.py) times one solve of the rings of the
[hazard report](hazards.md) ([raw records](steps-per-pass.jsonl)):
per-policy initial points, annual occupancy and one discounted terminal
total per component, float32, 8,192 policies, 360 steps. Every Pallas
variant forces the cohorts into memory (`chunk_hazards=True`).

## The prototype

Commit `90ef027` added a private `steps_per_pass` hook to `_pallas.solve`.
Each chunk of lanes loads its cohorts once, advances them k steps in
registers and stores them once. On the way it keeps one value per step for
each target's raw transfers and, on a ring, for the survivors leaving the
tail cell, and it adds payments straight into the view totals. A short
vector of lanes then advances, one step at a time, the at most k + 1
cohorts born during the block. On a ring it also carries the tail mass
moved during the block, together with the initial points and the marginal
states. One store per block adds these to the rows. Records fall on block
ends, so k is reduced to divide every recording interval. The prototype
excludes events and projection. On a ring it requires k below the number
of cells. With k = 1 the path moves as many cohort bytes as the existing
sweep and pays all of its own overhead. Its difference from k = 8
therefore measures what the cohort traffic costs.

## Results

| Ring | JAX | Chunked | k = 1 | k = 2 | k = 4 | k = 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 states, 1 component | 477.13 | **79.13** | 96.75 | 83.60 | 80.19 | 78.69 |
| 8 states, 16 components | 526.44 | **102.90** | 124.98 | 115.40 | 111.35 | 110.83 |
| 8 states, 16 components, 5-year ring | 193.90 | **40.38** | 68.74 | 68.94 | 68.57 | 68.53 |
| 16 states, 16 components | 1,037.72 | **185.06** | 235.79 | | 209.71 | |

| Compilation (s) | JAX | Chunked | k = 1 | k = 2 | k = 4 | k = 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 states, 1 component | 1.7 | 5.5 | 9.8 | 10.3 | 10.4 | 10.3 |
| 8 states, 16 components | 2.5 | 9.0 | 17.8 | 18.4 | 19.0 | 19.3 |
| 8 states, 16 components, 5-year ring | 2.4 | 2.1 | 4.4 | 4.4 | 4.5 | 4.5 |
| 16 states, 16 components | 3.7 | 20.1 | 48.8 | | 49.9 | |

Medians in ms over ten samples. Scratch was unchanged (202, 26 and 412 MB).

**No k reached the 1.5× gate.** The best was k = 8 at eight states with
one component, 0.6% faster than the existing sweep. Every other case was
slower, and the ring was 70% slower. Compilation doubled, to 49–50 s at
sixteen states, because the kernel evaluates every callback both in the
sweep and in the vector of new cohorts.

**The chunked sweep is not bound by cohort traffic.** Between k = 1 and
k = 8 the same path moves one eighth of the cohort bytes. That saved 18 ms
of 97 at eight states with one component and 14 ms of 125 with sixteen
components. With sixteen states k = 4 saved 26 ms of 236 by removing
three quarters of the bytes. The 5-year ring saved nothing. The cohort
traffic therefore costs at most 10–20% of a chunked solve. The roadmap's
estimate of 34 GB in 95 ms at 80% of the device's bandwidth counted bytes
that mostly stay in the L2 cache. 384 resident programs × 8 states × 512
lanes × 4 bytes is 6 MB against 4 MB of L2, and narrower stages fit
entirely. Most of the time goes to evaluating every hazard and rate once
per lane and step. The path's own extra work (k = 1 against the existing
sweep) cost 18–51 ms, or 70% on the two-chunk ring: one reduction per target and step inside the sweep, and
one more vector of lanes per step for the new cohorts.

## Consequence

The hook was removed again. A multi-step pass cannot gain more than the
traffic it removes, 10–20% here, and its extra evaluation and compilation
cost more than that. Faster chunked solves must evaluate less per lane and
step, or hide the latency of that evaluation with more resident warps.

## Accuracy and limitations

Every Pallas leaf matched JAX within absolute tolerance 1e-4. The largest
absolute error was 3.5e-5, on totals of order 10, and the same held for
changed operands. One synthetic ring family, one device and one process.
The traffic estimate assumes the path's overhead does not depend on k.

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification)
at commit `90ef027`, which still has the hook.

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:.
export JAX_ENABLE_COMPILATION_CACHE=0 JAX_ENABLE_X64=0
d=notes/measurements/kernel_limits
python $d/steps_per_pass.py > $d/steps-per-pass.jsonl
```
