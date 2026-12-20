# Registers and resident warps of chunked solves

20 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12 · ptxas 12.9 · `384d0b4`

The [probe](occupancy_probe.py) asks whether lowering register pressure
would speed up chunked solves by fitting more resident warps on each
multiprocessor ([raw records](occupancy-probe.jsonl)). It uses the rings of
the [hazard report](hazards.md) with their default plan: cohorts in memory,
one kernel for all steps ([one-stage report](one-stage.md)), per-policy
initial points, annual occupancy and one discounted terminal total per
component, float32, 8,192 policies, 360 steps.

## Method

Each configuration runs in a fresh process. `ptxas -v` reads the kernel
from an XLA dump. Two edits of that PTX then run through
`--xla_gpu_ptx_file`, so nothing else about the solve changes:

* **cap R** adds `.maxnreg R` to the kernel. It forces more resident warps,
  at the price of spills or recomputation.
* **pad B** declares and touches B bytes of shared memory. It limits the
  resident warps, and ptxas then uses more registers.

Each program is one warp, and a multiprocessor holds at most 16 programs,
so 16 warps is the most any of these kernels can reach. Every edited
kernel's outputs were bitwise identical to the default plan's.

## Results

| Ring | Variant | Registers | Spill stores (B) | Warps per SM | Median (ms) | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 × 1 | default | 128 | 0 | 16 | 73.16 | |
| 8 × 16 | default | 128 | 4 | 16 | 97.74 | |
| | pad 8,800 B | 168 | 0 | 11 | 98.40 | +0.7% |
| | pad 12,800 B | 205 | 0 | 8 | 99.73 | +2.0% |
| 8 × 32 | default | 168 | 0 | 12 | 119.34 | |
| | cap 128 | 128 | 48 | 16 | 125.59 | +5.2% |
| 8 × 64 | default | 255 | 24 | 8 | 173.60 | |
| | cap 168 | 168 | 264 | 12 | 211.86 | +22.0% |
| | cap 128 | 128 | 572 | 16 | 242.08 | +39.4% |
| 8 × 96 | default | 255 | 48 | 8 | 271.08 | |
| 16 × 16 | default | 255 | 0 | 8 | 182.83 | |
| | cap 168 | 168 | 4 | 12 | 199.60 | +9.2% |
| | cap 128 | 128 | 80 | 16 | 226.42 | +23.8% |
| 16 × 64 | default | 255 | 152 | 8 | 317.63 | |
| 16 × 128 | default | 255 | 1,388 | 8 | 956.14 | |
| | cap 168 | 168 | 2,696 | 12 | 1,459.07 | +52.6% |

Rings are states × components. Medians of ten samples. The default timed
again after the variants was within 0.7% of the first run.

**ptxas already picks the best trade.** Without a limit it gives the eight-
state rings with up to sixteen components exactly 128 registers, the most
that keeps 16 one-warp programs resident. It goes higher only where 128
would spill. Every cap that forced more warps was slower: by 5% at
eight states with 32 components, and by 9–53% elsewhere. Even at sixteen
states with sixteen components, where 168 registers spilled only 4 bytes,
twelve warps were 9% slower than eight.

**More resident warps are worth little.** With the code unchanged, halving
the resident warps of the eight-state ring with sixteen components cost
only 2.0%. Eleven warps cost 0.7%. The chunked sweep is not bound by
latency that more warps would hide, consistent with the
[steps-per-pass report](steps-per-pass.md): its time goes to evaluating
every hazard and rate once per lane and step. A restructured kernel that
reached 16 warps without extra instructions could therefore expect a gain
of the order of 2%. Bounding live registers by evaluating payment rates in
groups adds instructions, so it is not pursued.

**Spills grow with components.** At eight states spills stay at 24–48
bytes up to 96 components. At sixteen states they grow from 152 bytes at
64 components to 1,388 at 128, where time per component more than triples
(2.8 ms per component from 16 to 64, 10.0 from 64 to 128). Exposure
projection already serves that case: 434 ms in the
[projection cost report](projection-cost.md).

## Limitations

One synthetic ring family and one device. Shared-memory padding also
shrinks the L1 cache of each multiprocessor, so the 2.0% may overstate
what residency is worth. The occupancy figures assume the largest shared
memory carveout.

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification).

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:.
export JAX_ENABLE_COMPILATION_CACHE=0 JAX_ENABLE_X64=0
d=notes/measurements/kernel_limits
python $d/occupancy_probe.py > $d/occupancy-probe.jsonl
```
