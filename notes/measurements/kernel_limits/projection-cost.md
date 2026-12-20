# The cost of exposure projection after chunked hazards

19 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12

[All medians, ranges, scratch and compile times](projection-cost-tables.md)
come from the [benchmark](projection_cost.py). Automatic dispatch and
whole-plan tuning are unchanged. Projection stays a private hook of forced
Pallas (`reassociate`). This report follows the [hazard report](hazards.md),
where projection made eight states with sixteen components 2.2× slower.

## Why projection lost after chunking

With [chunked hazards](hazards.md) each step loads and stores every cohort
row once per cell. Projection adds a load and a store of the exposure row
per cell and step. At eight states and sixteen components on 8,192
policies, the forced projected plan took 233.33 ms against 106.91 ms. A
probe that skipped only the exposure store took 83.94 ms, so the store
accounted for the whole loss.

Two causes contributed.

- **Load ordering.** The exposure row is indexed by duration, which is
  not affine in the lane. The compiler could not rule out that its store
  aliased the next cohort row, so every later load in the chunk waited for
  it. The sweep now issues every load of a chunk before its first store.
  This also helped the plan without projection: 106.91 against 95–100 ms
  at eight states with sixteen components in the same probe and benchmark.
  The forced projected plan fell to 190.89 ms.
- **Bandwidth.** At 8,192 policies the cohort rows already move about
  34 GB per solve, close to the 448 GB/s of the device over 95 ms. Every
  exposure row adds the same traffic again. Projection pays only when the
  rates it removes from the sweep cost more.

## Exposure rows only where they pay

With the cohorts in memory, [`_pallas.solve`](../../../src/jact/_pallas.py)
now keeps an exposure row only when it serves at least `PROJECTED_TASKS = 8`
projected rates. The others stay in the sweep, and `Projection.rejected`
records the reason. Rows kept in registers are unaffected, because there
the exposure is the only per-cell memory traffic.

| 8,192 policies, chunked hazards | Rates per row | Pallas | All rows projected | Default |
| --- | ---: | ---: | ---: | ---: |
| 8 states, 16 components | 2 | 99.69 | 188.27 | 99.55 |
| 8 states, 32 components | 4 | 121.78 | 175.98 | 118.67 |
| 8 states, 48 components | 6 | 137.58 | 171.89 | 138.84 |
| 8 states, 64 components | 8 | 170.57 | 139.39 | 140.18 |
| 8 states, 96 components | 12 | 255.77 | 138.96 | 139.19 |
| 16 states, 32 components | 2 | 216.09 | 379.05 | 215.04 |
| 16 states, 64 components | 4 | 313.02 | 377.32 | 314.77 |
| 16 states, 128 components | 8 | 961.83 | 433.82 | 433.98 |

Medians are in ms. The crossover lies between six and eight rates per row
on both rings. The default chose the faster plan in all eight cases, and
in each it was within 0.9% of the faster median. At sixteen states and 128 components it
took 434 against 962 ms, 3.2× as fast as JAX. Projected plans hold
policies × rows × cells of exposure: 95–190 MB more scratch here.

## Exact initial points in the loop

Exact initial points kept their exposure per step in a row of policies ×
steps and contracted it after the loop. Each step now writes its point
exposure into one lane of a register buffer of `32 × warps` lanes. When
the buffer is full, and at the end of each stage, a branch evaluates the
rates at those steps' exact durations, one step per lane, and adds the
products to the totals. The exposure buffer now has `cells` (plus the
tail) entries per row instead of `steps`.

Nesting the step loop in a loop over chunks of steps first slowed four
states with 72 components from 58.78 to 101.55 ms. There the cohorts are
full-width vectors carried by the loop. Without the contraction the
nested loop alone took 89.18 ms against 54.55 ms without points. A
`lax.cond` inside the flat step loop removed the slowdown.

| 8,192 policies, cohorts in registers | Before | After | Scratch before | Scratch after |
| --- | ---: | ---: | ---: | ---: |
| 2 states, 1 component | 20.09 | 21.38 | 51.3 | 39.5 |
| 2 states, 16 components | 25.20 | 25.63 | 75.9 | 52.3 |
| 2 states, 72 components | 26.81 | 27.26 | 79.6 | 56.0 |
| 4 states, 72 components | 58.78 | 55.75 | 125.7 | 102.1 |

Medians in ms, scratch in MB. *Before* is the same benchmark on `fec81c6`.
Scratch fell by 12–24 MB. Times moved by −5% to +6%. The ranges overlap
except at one component (19.3–21.0 against 20.6–22.4 ms). Compilation
rose by 0.2–6.5 s, because every stage kernel now contains the
contraction.

## Transition lumps per edge

A lump on edge `e` pays `m · h_e · f(h) · c_k(d)`. When neither `c_k` nor
its component weights read the clock, one row per edge,
`E^e_d = Σ_i W_i m_id h^e_id f(h_id)`, serves every lump on that edge. The
hazards may read the clock. Exact points follow the same series, and
chained exits contribute at the fixed chained duration.
[`_projection.plan`](../../../src/jact/_projection.py) no longer rejects
lumps, and each row is a state with an edge or `None`.

| 8,192 policies, lumps per edge | Rates per row | JAX | Pallas | Projected | All rows projected |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 states, 16 lumps | 4 | 224.00 | 40.44 | 26.98 | 28.10 |
| 2 states, 72 lumps | 18 | 346.72 | 141.54 | 30.60 | 31.75 |
| 4 states, 72 lumps | 9 | 502.45 | 141.19 | 80.35 | 79.72 |
| 8 states, 32 lumps, chunked | 2 | 843.08 | 116.52 | 115.43 | 292.68 |
| 8 states, 128 lumps, chunked | 8 | 926.92 | 576.40 | 274.98 | 274.38 |

Medians are in ms. The first three keep the cohorts in registers, where
every row is projected whatever its count. At 72 lumps on two states
projection was 4.6× as fast as the plan without it, and 1.76× on four
states. With the cohorts in memory, two lumps per row were left in the
sweep, which avoided a 2.5× slowdown. Eight per row were projected and
took 275 against 576 ms. On an intermediate revision that nested the step
loop, four states with 72 lumps had lost (162 against 140 ms); the flat
loop with `lax.cond` removed that loss.

## Accuracy

Every leaf of every variant passed against JAX with absolute tolerance
1e-4 and relative tolerance 3e-5, on the original and on changed ages and
initial durations using the same executable (largest absolute error in the
[tables](projection-cost-tables.md)). The [payment
tests](../../../tests/test_pallas_payments.py) project the disability
model's death lump together with its state rates. Disabled lives start at
exact points and receive arrivals across two stages, ending in partial
chunks of steps. They pass on both kernels in float32 and float64 against
the JAX reference.

## Limitations

- One synthetic ring family. The threshold counts rates, not their cost:
  rates far dearer than one exponential would pay earlier.
- The threshold interacts with the stage warp rule, which reads the
  payment counts that projection removes; schedules were not re-measured.
- Float64 timings were not repeated.
- The run was shortened. The 1,025-policy register case and the paired
  baseline for the threshold and lump groups were not recorded. The
  load-ordering gain rests on one paired probe and the 8 × 16 rows above.

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification).
Run serially from the repository root. *Before* runs use the same script
with `PYTHONPATH` pointing at a checkout of `fec81c6`.

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:.
export JAX_ENABLE_COMPILATION_CACHE=0 JAX_ENABLE_X64=0
d=notes/measurements/kernel_limits
python $d/projection_cost.py --group threshold > $d/projection-cost-threshold.jsonl
python $d/projection_cost.py --group register > $d/projection-cost-register.jsonl
python $d/projection_cost.py --group lumps > $d/projection-cost-lumps.jsonl
(cd $d && python projection_cost_report.py > projection-cost-tables.md)
```
