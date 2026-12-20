# One kernel for all stages

20 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12

The [benchmark](one_stage.py) times compilation and warm solves of the
rings of the [hazard report](hazards.md) ([raw records](one-stage.jsonl)):
per-policy initial points, annual occupancy and one discounted terminal
total per component, float32, 8,192 policies, 360 monthly steps unless
noted. Every case uses the default plan, which keeps the cohorts in
memory (16 grid hazards or 16 grid payment tasks). The last four cases
are those of the roadmap's compilation target.

## The change

Without a ring the persistent kernel ran stages of 64, 128, 256 and 512
lanes, each compiled as its own Triton kernel, with a checkpoint of every
cohort between stages. When the cohorts are in memory a stage's width only
bounds the chunks of lanes each step visits. Each step already visits only
the occupied chunks, so one stage at the widest width does the same work.
[`_pallas.solve`](../../../src/jact/_pallas.py) now runs every step in one
kernel when every stage would keep its cohorts in memory
(`ONE_KERNEL = True`). `explain` reports that one stage and no checkpoint.
Plans that keep any stage in registers are unchanged.

## Results

`Staged` patches `ONE_KERNEL = False`. Both variants and JAX ran in one
process with ten interleaved samples each.

| Ring | JAX | Staged | One kernel | Change | Compile (s): staged | One kernel | Scratch (MB): staged | One kernel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × 72 | 421.35 | 149.53 | 148.09 | −1.0% | 21.0 | 5.1 | 108 | 72 |
| 8 × 16 | 527.45 | 102.51 | 104.22 | +1.7% | 9.2 | 2.1 | 203 | 143 |
| 8 × 16, 720 steps | 2,061.39 | 415.61 | 424.35 | +2.1% | 11.8 | 2.1 | 404 | 286 |
| 8 × 72 | 724.10 | 195.02 | 195.98 | +0.5% | 29.8 | 5.8 | 204 | 143 |
| 12 × 16 | 780.69 | 152.33 | 159.53 | +4.7% | 13.8 | 2.8 | 307 | 214 |
| 16 × 1 | 952.03 | 189.46 | 187.33 | −1.1% | 13.8 | 2.8 | 411 | 285 |
| 16 × 16 | 1,040.21 | 185.62 | 180.94 | −2.5% | 19.9 | 3.9 | 412 | 285 |
| 8 × 64 | 699.60 | 175.21 | 176.28 | +0.6% | 26.1 | 5.3 | 204 | 143 |
| 8 × 96 | 764.30 | 261.05 | 269.85 | +3.4% | 40.6 | 7.9 | 205 | 143 |
| 16 × 64 | 1,328.03 | 315.77 | 316.42 | +0.2% | 47.9 | 7.8 | 413 | 285 |
| 16 × 128 | 1,393.84 | 970.69 | 959.21 | −1.2% | 105.7 | 14.6 | 415 | 285 |

Rings are states × components. Medians in ms.

**Compilation fell 4–7×, and every case is now within the 20–30 s
target.** Sixteen states with 128 components took 14.6 s instead of
105.7 s, and eight states with 96 took 7.9 s instead of 40.6 s. Scratch
fell by 30%, since the stages' separate cohort buffers and the checkpoint
are gone.

**Warm time changed by −2.5% to +4.7%.** The losses at twelve states
with sixteen components and at eight with 96 lie outside both sample
ranges, and so does the gain at sixteen states with sixteen. Run in
alternating fresh processes without JAX samples, the same eight- and
twelve-state queries were 1.3–2.4% faster with one kernel (three pairs
each: 96.1–98.0 against 97.5–99.3 ms and 142.3–143.7 against
145.7–146.5 ms). The small warm differences therefore depend on what else
runs on the device. The earliest point at which a loss outweighs the
compilation saved is about 1,500 batches of 8,192 policies (12 × 16:
11.0 s against 7.2 ms per batch).

The 720-step case runs at the widest stage's two warps throughout, where
the staged plan used one warp up to 512 lanes. It was 2.1% slower.

## Accuracy and limitations

Every Pallas leaf matched JAX within absolute tolerance 1e-4. The largest
absolute error was 3.8e-5, and the same held for changed operands. One
synthetic ring family, one device and one process per comparison. Plans
with a ring or density output already ran in one stage and are unchanged.

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification).

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:.
export JAX_ENABLE_COMPILATION_CACHE=0 JAX_ENABLE_X64=0
d=notes/measurements/kernel_limits
python $d/one_stage.py > $d/one-stage.jsonl
```
