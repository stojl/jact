# Validating the Pallas alternatives

19 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12

[All paired medians and ranges, scratch and reuse estimates](validation-tables.md)
follow the [first comparison](alternatives.md). The experiments use forced
Pallas. Automatic selection, the production tuner and the 4,096-operation
guard are unchanged.

## Stage schedules

**The rule helped every float32 case where it changed the schedule.
It hurt the float64 case.** At 8,192 policies the six-state ring with
sixteen outputs took 111.64 ms with 1124, 363.03 ms with the default
and 366.02 ms on JAX. At 1,025 policies and 720 steps, 11248 cut
345.06 ms to 67.66 ms against 204.37 ms on JAX. At 1,025 policies and
360 steps in float64, 1248 took 952.59 ms against 678.45 ms with the
default and 547.50 ms on JAX. Scaling the warp count by element size
is unsafe as a general performance rule.

[The benchmark](stage_validation.py) reads the actual query plan during
tracing. The rule was fixed before collecting timings. Its inputs
are the stage width, number of states with duration grids, number of
payment leaves, scalar callback operations and bytes per element.
The first applicable rule sets a target per lane in units of float32
cells. At least the default warp count is retained.

| Condition | Target | Maximum warps |
| --- | ---: | ---: |
| At least six moving states and sixteen payments | 4 | 8 |
| At least sixteen payments | 8 | 8 |
| At least 400 scalar operations | 4 | 2 |
| Otherwise | Keep the default | 8 |

Read the digits from width 64 through 128, 256, 512 and, for the long
run, 1,024. The default is 1111 or 11112. Each comparison includes
all stages, checkpoint traffic and output assembly. Scratch was equal
for both Pallas plans in every pair.

The joint case had previously been timed with default warps. The
three-state ring with 24 components (many) and the width-36 network
(wide) were held out from schedule selection. They saved 60.4% and
52.0% respectively. The two- and six-state controls (small and six)
each have one payment. Like the held-out disability and asymmetric
combined solves, both kept 1111. Separate traces of this same schedule
varied by up to 4.4% in median time. On the six-state control even
the ranges were disjoint. The paired results give no evidence for
increasing warps on these workloads. Maximum absolute differences
from JAX were below 1.34e-5 in [float32](stage-heldout.jsonl) and
1.07e-14 in [float64](stage-heldout64.jsonl).

At 8,192 policies the two disability traces took 20.17 and 20.66 ms
against 20.47 and 20.40 ms in the [historical combined comparison](../../reflections/gpu_stabilization.md).
Asymmetric took 29.85 and 30.13 ms against 30.60 and 30.64 ms.
Those historical timings come from separate runs.

## Preparation and routing

The [kernel sweep](../../../benchmarks/benchmark_kernel_limits.py)
now records failures by candidate. The JAX reference must succeed.
Each other executable must pass on both the original and changed
operands before entering the interleaved timing loop. A failed
candidate no longer discards successful candidates or restarts JAX.
The tree tests perturb all 480 runtime leaf weights independently,
using the same compiled executable for the update. They also check
probability sums and require a nonzero change in occupancy.

At [8,192 policies](tree-candidates-8192.jsonl), unprepared Pallas
was rejected at 5,470 operations for both ensembles. Prepared Pallas
passed at 41.09 ms for the repeated fixture and 57.43 ms for the
distinct routes. Ordinary JAX took 178.78 and 411.88 ms, prepared JAX
107.13 and 117.30 ms. Both prepared engines use the existing private
fixture binding and include preparation in every timed call. The
distinct case took 27.84 s to compile on Pallas, almost twice the
repeated case's 14.35 s. At [1,025 policies](tree-candidates-1025.jsonl)
prepared Pallas took 5.96 ms for repeated trees and 7.57 ms for distinct
trees. The maximum absolute error across both sizes and updates was
below 6e-7.

The distinct case is synthetic. It preserves tree sizes, varies
thresholds and missing directions, and exchanges subtrees. All 160
roots have distinct column and float32 threshold pairs. Only exact
repetitions of the eight-tree fixture can use the folded variant,
and only with explicit `--reassociate`. It sums corresponding leaf
operands within the JIT. At 8,192 policies this took 9.94 ms on Pallas
and 87.09 ms on JAX. This rearrangement changes rounding and can
change overflow behavior. Strict runs retain the written sum and
exclude folding. No model-specific rewrite was added to the compiler.

## Many payment components

[The comparison](payment_projection.py) crosses the full 72-component
solve, four groups of 18 and six groups of 12 with the same two schedules.
Each group recomputes the trajectory, the first also emits annual
occupancy, and all 72 discounted terminal totals remain separate. The
grouped versions use the [public query adapter](payment_blocks.py).

At [8,192 policies](payment-projection.jsonl), grouping 18 at a time
cut 1,307.59 ms to 311.99 ms with 1124 and 683.28 ms to 508.37 ms
with 1248. Groups of 12 were slower in both cases. Both group sizes
lost to JAX at 274.03 ms. The [earlier](alternatives.md) 1112 and
default grouped wins used different schedules. The longer run here
shows drift. For example, 18 at a time on 1124 increased from
304.5 ms to 383.7 ms. The ranges of the two group sizes overlap.

**Projection took 48.18 ms [43.18–51.64], 5.69× as fast as JAX.**
It used 69.04 MB scratch against 41.05 MB on JAX, 32.18 MB for full
Pallas and 28.25–28.64 MB for groups. At 1,025 policies with a
nonzero initial duration of 1.375 years, it took 5.89 ms against
48.38 ms on JAX. Across these comparisons the maximum absolute errors
were 5.37e-7 or less for occupancy and 1.45e-4 or less for payments.
The largest payment differences needed the relative term of the
tolerance. The grouped and full variants stayed within 3.82e-5.

The additional projection candidate is a specialized benchmark for the
two-state ring. One Pallas program per policy runs all 360 steps in one
stage with one warp. Its rotating cohorts stay in the loop. Each lane
adds discounted midpoint exposure to the appropriate duration slot,
with a barrier between steps because the lane writing a slot changes.
The program stores a private row per moving state and policy. It keeps
the initial point's exact clock separately and accumulates surviving
arrivals at half weight. Chained transfers enter the next step at
duration zero. Two matrix products with highest precision apply the 36
rate curves per state to those exposures after the recurrence.

This uses space proportional to policies times durations plus the point
series. It avoids a policy by time by duration history. It still reads
and writes the exposure rows every step. The projection changes reduction
order, stage layout and callback implementation. Its speedup is for this
whole prototype. It assumes a common discount, a common initial duration,
duration-only state rates and permission to reassociate. General joint
rates, strict arithmetic, arbitrary initial durations per policy and
event payments are outside this experiment.

## Reuse

Across [six fresh processes](plan-reuse.jsonl) the same candidates won
both searches for each workload. The largest absolute error in the
estimated 16-batch totals was 3.08% for projection. Search spent
23.84–33.17 s before delivering a result. The following crossovers
compare against ordinary JAX using 8,192-policy batches.

| Workload | Fixed choice | Estimated batches if preselected | Estimated batches including search |
| --- | --- | ---: | ---: |
| Six states, sixteen components | 1124 | 17 | 103–105 |
| 160 repeated trees | Folded Pallas | 1 | 164 |
| 72 components | Exposure projection | 1 | 88–89 |

At sixteen batches JAX still led on the six-state ring, 7.81–7.82 s
against 8.00–8.04 s with 1124. The small gap between the default
Pallas and JAX warm medians makes their long crossover unstable.
For the repeated trees, prepared Pallas alone needed an estimated
64–65 calls. Folded JAX had the lowest initial cost. Folded Pallas
overtook it at an estimated 14 calls in both runs. The unprepared
Pallas rejection alone cost 1.25–1.32 s per search. On the distinct
trees the separate paired run implies 61 batches for prepared Pallas
to beat ordinary JAX, or 268 to beat prepared JAX. At 1,025 policies
those estimates rise to 1,419 and 1,905 batches respectively.

The payment search included JAX, groups of 18 with 1124, and projection.
It excluded the other grouped and full variants. The maximum absolute
payment error on updated ages was below 1.61e-4. The projection won
even including its own compile time. The higher scratch cost and the
narrow assumptions of the prototype limit that conclusion to this
fixture.

[Each fresh process](plan_reuse.py) measures one workload at 8,192
policies. The reference goes first. A second fresh process reverses
the remaining candidates. This measures cold compilation under two
orders with the persistent compilation cache disabled. Compilations
within each search can still share in-process caches. Input creation,
Python startup and device initialization are excluded.

For a fixed choice at N batches, estimate compile + first execution +
(N − 1) × warm median. For search, charge the full elapsed time through
selection, then N × the winning median. Search includes failed traces,
every viable compile and first execution, host comparisons against
JAX and five synchronized rounds in rotating order. No trial result
counts as a delivered batch. This is a benchmark search across the
listed alternatives. The production tuner has a different candidate set.

The [reuse table](validation-tables.md#reuse) gives the first whole batch
where the estimated saving over ordinary JAX stays positive. For the
16-batch check, the measured fixed total uses the original compile
and first execution plus 15 independent warm calls. The search total
uses actual selection time plus 16 independent warm calls. Validation
uses changed ages or refitted leaves on the same executables. The
five selection samples are excluded from the validation calls.
The check tests warm extrapolation at 16 batches, with compiler
variability shown separately across processes. Longer crossovers
remain estimates.

## Method and reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification)
at the repository root. The [tables](validation-tables.md) give medians
and ranges in milliseconds. Outside the reuse run there are three warmups
and ten synchronized rounds in alternating order. All inputs are resident.
The reference check covers structure, shape, dtype, finite values and every
leaf with relative tolerance 3e-5 and absolute tolerance 1e-4 for payment
workloads or 1e-6 for trees. Scratch comes from compiler memory analysis.
Allocator peaks in the raw files are cumulative within each process.
All warm timings include any preparation and output assembly.
The first float32 schedule run used the kernel sweep and comparison
helper at `71dba0e`. Subsequent runs used the independent-candidate
changes. Each raw header records the hashes at launch. The schedule
runs use the same ring, network, query and interleaving logic.

Run serially into a fresh directory. The report script reads the files
beside it. The [raw reuse file](plan-reuse.jsonl) includes an environment
record for each process.

```bash
export PYTHONPATH=src:benchmarks:. JAX_ENABLE_COMPILATION_CACHE=0 JAX_ENABLE_X64=0
d=notes/measurements/kernel_limits
out=$(mktemp -d)
python "$d/stage_validation.py" > "$out/stage-heldout.jsonl"
JAX_ENABLE_X64=1 python "$d/stage_validation.py" > "$out/stage-heldout64.jsonl"
for n in 8192 1025; do
    python benchmarks/benchmark_kernel_limits.py --axis trees --axis trees-distinct \
        --tree-count 160 --batch "$n" --reassociate > "$out/tree-candidates-$n.jsonl"
done
python "$d/payment_projection.py" > "$out/payment-projection.jsonl"
for order in '' '--reverse'; do
    for case in joint trees payments; do
        python "$d/plan_reuse.py" "$case" $order
    done
done > "$out/plan-reuse.jsonl"
cp "$d/validation_report.py" "$out/"
python "$out/validation_report.py" > "$out/validation-tables.md"
```

## Regression checks

The full CPU suite passed 755 tests with 202 skipped. The roadmap's main
CUDA suite plus `tests/test_pallas_preparation.py` passed 265 with six
skipped. The float64 CUDA suite passed 66. Logical CPU sharding passed
ten with four native tests skipped. The 864 legacy schemas retained the
`a0ddc067` digest prefix. Pyright, Ruff and `git diff --check` passed.
