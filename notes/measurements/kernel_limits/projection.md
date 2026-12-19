# Chunked payments and exposure projection

19 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12

[All medians, ranges, scratch and compile times](projection-tables.md)
come from the [benchmark](exposure_projection.py). Automatic dispatch and
whole-plan tuning are unchanged. Forced Pallas changes in one way: from 16
grid payment tasks each step evaluates their rates a few lanes at a time.

## Compilation took minutes because of full-width rate evaluation

The persistent kernel evaluated every callback output across the whole
stage width with one vectorized call per step. With one warp and width 512
each thread holds 16 elements. Triton unrolls every rate output 16 times
into one block, and compilation grows faster than the component count. At
two states, 72 components took 148.9 s to compile and 1,743 ms to run at
8,192 policies, six times slower than JAX. An earlier unrecorded run took
337 s to compile at eight states.

**Chunked payments.** Each step now stores one weight row per state and
transition into a staging buffer: `dt · mass · exp(-h/2)` for state rates,
`mass · rate · factor` for transition lumps. After a barrier, a loop over
chunks of `32 × warps` lanes evaluates the rates at one element per thread
and accumulates every component. The full-width call keeps only the
hazards. Without a ring, the loop stops at the step's youngest occupied
cohort. The products are unchanged; only the order of summation differs.

At two states and 72 components this cut compilation from 148.9 to 20.6 s
and the warm median from 1,743 to 156 ms, now 1.8× as fast as JAX. With
36 components it went from 490 to 87 ms and with sixteen from 62 to
49 ms. At six and eight states with sixteen components it went from 357 to
145 ms and from 751 to 342 ms. Every default Pallas compilation in these
runs now takes at most 34 s in float32 and 39 s in float64.

Below eight tasks the staging store and barriers cost more than they save.
In unrecorded exploratory runs at 8,192 policies, two and four tasks were
3% slower and eight 5–9% faster. The default `CHUNKED_TASKS = 16` in
[`_pallas.py`](../../../src/jact/_pallas.py) leaves the measured disability
and asymmetric workloads on the previous kernel. The staging buffer adds
policies × rows × width scratch. At 8,192 policies this was 24–25 MB at
two states and 81–103 MB at six and eight.

## Exposure projection through the solver's own logic

The [prototype](validation.md#many-payment-components) was a separate kernel
for one fixture. The projection is now a private `reassociate` hook of
`_pallas.solve`. It reuses the kernel's hazards, transitions, sampling
contexts, cutoffs and stages. [`_projection`](../../../src/jact/_projection.py)
reads eligibility from the traced cell program, never from the model. A
state-rate task on a state with a duration grid is projected when its rate
and component weights do not read the clock or a prepared operand indexed by
step, every view is terminal and all views share one weight. Transition
lumps, events, streamed views and rates that read time stay in the loop.

Inside the loop each step adds the weighted exposure to a row per state
indexed by duration cell. Exact initial points store their exposure per
step and arrivals keep a scalar. After the last step a loop over lane
chunks evaluates every rate once per cell and once per point step, at each
point's own exact duration, then contracts. Points may start in any state
at any duration per policy.

| 8,192 policies, per-policy initial points | JAX | Pallas | Projected | Scratch over Pallas |
| --- | ---: | ---: | ---: | ---: |
| 2 states, 16 components | 178.52 | 49.10 | 25.12 | 21.9 MB |
| 2 states, 36 components | 212.87 | 87.03 | 23.10 | 22.6 MB |
| 2 states, 72 components | 282.88 | 155.57 | 24.63 | 23.8 MB |
| 4 states, 72 components | 420.60 | 252.58 | 56.00 | 17.5 MB |
| 8 states, 72 components | 722.73 | 710.99 | 388.42 | 17.7 MB |
| 2 states, 1 component | 123.75 | 19.66 | 19.98 | 23.7 MB |

Medians are in ms. Projected tasks need no staging, so the projected plan
holds the exposure rows instead: policies × (states + initial points) ×
steps. Against the former full-width kernel this is 47.3 MB more at two
states, against the chunked default 22–24 MB.

On the prototype's own fixture the generic projection took 24.56 ms
against 44.40 ms for the prototype and 269.16 ms on JAX. Per-policy initial
points first cost almost three times as much as a common one. Each step
evaluated every rate at the point as a scalar, repeated on all 32 lanes.
Moving those evaluations after the loop made the two cases equal (24.63 and
24.53 ms). One component gains nothing. Half the components reading time
left 36 projected and took 95 ms. With all of them reading time nothing was
projected and the executable matched the default in time and scratch.

**Warps.** Projection and per-stage warps combine. At eight states and 72
components 1124 brought projection from 390.22 to 137.74 ms, 5.3× as fast
as JAX. At eight states with sixteen components 1122 brought it to 121.24 ms.
At four states with 72 the default stayed fastest for both Pallas plans.
These fixed schedules are not a rule; the [stage rule](validation.md#stage-schedules)
reads payment counts that projection removes from the loop.

**Float64.** At 1,025 policies with two states and 72 components, chunked
Pallas took 1,315 ms against 440 ms on JAX, and projection 182 ms. With
eight states and sixteen, projection took 517 ms against 739 ms on JAX.

**Accuracy and reuse.** Every leaf passed against JAX with relative
tolerance 3e-5, on the original and on changed ages and initial durations
using the same executable. Maximum absolute errors were 1.4e-4 for payments
in float32 and 2.4e-13 in float64. Including compilation, projection beats
JAX after 30–32 calls at two states and 72 components with 8,192 policies,
and after 62 at eight states.

## Limitations

- Benchmarks use one synthetic ring family with duration and policy rates.
  The [tests](../../../tests/test_pallas_payments.py) also cover the mixed
  valuation model with lumps, events, compressed tails and duration limits.
- Projection reorders products and sums and requires explicit permission.
  It is private and outside dispatch. Transition lumps could be projected
  per edge; this is not built.
- The point series could be contracted every chunk of steps to remove its
  policies × points × steps scratch. This is not built.
- With eight states hazards dominate and projection alone gains about 5%.
  Chunking the hazard evaluation needs cohorts in memory, not registers.

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification).
Run serially from the repository root.

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:.
export JAX_ENABLE_COMPILATION_CACHE=0
d=notes/measurements/kernel_limits
JAX_ENABLE_X64=0 python $d/exposure_projection.py --prototype > $d/exposure-projection.jsonl
JAX_ENABLE_X64=0 python $d/exposure_projection.py --group schedules > $d/exposure-schedules.jsonl
JAX_ENABLE_X64=1 python $d/exposure_projection.py > $d/exposure-projection64.jsonl
(cd $d && python projection_report.py > projection-tables.md)
```
