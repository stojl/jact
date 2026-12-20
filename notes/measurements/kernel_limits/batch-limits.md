# Where the persistent kernel stops filling the device

20 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12 · `c33688c`

The [benchmark](batch_limits.py) times one solve against batch size
([raw records](batch-limits.jsonl)). It uses the ring of the [projection
reports](projection-cost.md): per-policy initial points, annual occupancy
and one discounted terminal total per component, float32, 360 steps. The
two-state ring with one component keeps the cohorts in registers. The
eight-state ring with sixteen components keeps them in memory (16 grid
hazards). Forced Pallas uses its default plan.

The Pallas grid has one program per policy. Every stage kernel holds
249–255 registers per thread ([registers](warp-rule.md#registers-and-occupancy)),
so each of the 48 multiprocessors keeps at most eight single-warp
programs: one wave is 384 policies.

| Policies | 2 × 1: JAX | Pallas | µs per policy | 8 × 16: JAX | Pallas | µs per policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 10.14 | 0.94 | 19.7 | 29.25 | 3.49 | 72.8 |
| 96 | 10.55 | 0.96 | 10.0 | 37.26 | 3.53 | 36.8 |
| 192 | 11.44 | 0.99 | 5.1 | 44.03 | 3.52 | 18.3 |
| 384 | 10.79 | 1.32 | 3.4 | 34.40 | 4.46 | 11.6 |
| 768 | 13.20 | 2.27 | 3.0 | 52.87 | 8.94 | 11.6 |
| 1,536 | 23.80 | 3.85 | 2.5 | 101.75 | 17.86 | 11.6 |
| 3,072 | 51.52 | 6.96 | 2.3 | 213.28 | 35.82 | 11.7 |
| 8,192 | 123.68 | 19.19 | 2.3 | 525.95 | 106.34 | 13.0 |

Medians in ms over ten samples. Up to 192 policies the Pallas time does
not change with the batch: the solve is bound by the latency of one
program, 0.94 ms at two states and 3.5 ms at eight. From one wave it grows
in proportion to the batch, at a constant 2.3 and 11.6 µs per policy.

## Consequence for duration tiling

Splitting a policy's durations across programs adds programs, but each
step's arrivals then need a sum across them, through memory and either a
grid-wide barrier or a launch per step. It can only help where programs
are missing: batches below one wave, whose whole solve takes 1–3.5 ms
here and is already 8–12× as fast as JAX. Above one wave the device is
full, the cost per policy is constant, and splitting adds traffic without
removing work. Duration tiling is therefore not pursued for throughput.
It would matter for latency-bound single-policy pricing, or for a
workload whose program exceeds the register file. In the measured rings
the largest spill was 1,192 bytes per thread (sixteen states, 128 projected
rates, two warps), where projection and chunking already apply.

## Accuracy and limitations

Every Pallas leaf matched JAX within absolute tolerance 1e-4; the largest
absolute error was 4.8e-6. One synthetic ring family, one device and one
process per sweep. The 8,192-policy eight-state cost (13.0 µs) is 12%
above the mid-range plateau, which this run does not explain.

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification).

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:.
export JAX_ENABLE_COMPILATION_CACHE=0 JAX_ENABLE_X64=0
d=notes/measurements/kernel_limits
python $d/batch_limits.py > $d/batch-limits.jsonl
```
