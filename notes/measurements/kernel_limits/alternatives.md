# Working around persistent Pallas limits

19 December 2026 · RTX A4000 · JAX 0.7.2 · float32

**Try a different warp count at each existing stage before splitting the
recurrence.** On the eight-state ring with sixteen payment components,
this turned a loss against JAX into a 3.03× warm speedup. It requires no
new synchronization or storage format. The right schedule depends on the
workload. These are experiments with forced Pallas. The automatic path
[requires JAX 0.4.38](../../../src/jact/_gpu_compat.py), and neither
automatic selection nor whole-plan tuning changed.

## Where the schedule matters

[Physical planning](../../../src/jact/_physical.py) already assigns a
warp count to each stage. The [kernel](../../../src/jact/_pallas.py)
runs one program per policy, keeps cohort vectors through a sequence of
steps and checkpoints between stages. In the 360-step ring each program
handles widths 64, 128, 256 and 512 for 63, 64, 128 and 105 steps.
Each digit below gives the warps for one width in that order. The
default is 1111 here. Compressed grids and density outputs can have
only one stage.

The [earlier traces](README.md#runtime-stage-traces) suggested two
different changes. At twenty components, two warps helped only at
width 512. At predictor width 40, they helped at widths 256 and 512.
The [new comparisons](stage-warps.jsonl) time those schedules end to
end, including checkpoints. All Pallas variants have four Triton calls.
Each row reports warm median [min–max] in ms at 8,192 policies.

| Workload | JAX | 1111 | 2222 | Mixed |
| --- | ---: | ---: | ---: | ---: |
| 20 components | 174.19 [173.81–174.59] | 83.88 [82.51–84.59] | 75.80 [75.43–76.63] | 1112 **59.77** [59.52–60.30] |
| Predictor width 40 | 1,362.31 [1,340.72–1,380.92] | 328.26 [322.04–331.83] | 170.08 [166.70–172.48] | 1122 **159.61** [157.65–162.29] |
| 8 states, 16 components | 479.66 [478.58–481.01] | 693.53 [690.64–696.02] | 274.73 [272.01–276.55] | 1124 **158.44** [153.90–163.00] |
| 6 states | 412.19 [411.77–412.32] | **60.11** [58.61–61.91] | — | 1112 71.14 [68.43–74.22] |
| 2 states | 123.59 [123.44–124.23] | **19.94** [18.82–20.60] | — | 1112 22.98 [21.42–23.53] |

For twenty components, 1112 saved 21% over 2222. For width 40, 1122
saved 6%. Adding a second warp at width 512 alone slowed the two
controls by 15–18%. On the joint workload 1122 took 263.58
[259.33–266.79] ms. Changing just the final digit to four saved 40%.
Compiler scratch was unchanged across schedules within each case.
The largest absolute difference from JAX was below 1.15e-5.

The joint comparison also illustrates the cost of choosing a plan.
JAX compiled in 2.14 s and first ran in 483 ms. The corresponding
figures for 1124 were 7.93 s and 168 ms, against 27.87 s and 713 ms
for 1111. At those rates a preselected 1124 would overtake JAX around
call 19. Compiling all four Pallas schedules would spend 54 s on
compilation alone. These are single compile observations in a shared
process, sensitive to order and cache effects. The estimate uses
compile + first execution + (calls − 1) × warm median.

A [fresh process](stage-confirm.jsonl) compiled 1124 first among Pallas
variants. Warm medians were 161.99 [159.47–165.46] ms for 1124,
221.40 [217.40–225.27] for 4444, 268.42 [266.24–270.53] for 1114,
172.72 [169.80–175.51] for 2224 and 481.73 [481.01–482.96] for JAX.
This isolates the benefit of two warps at width 256 against 1114 and
of keeping one warp at the first two widths against 2224. The mixed
schedule took 27% less time than four warps throughout.

## When 72 components overload one kernel

The [earlier result](README.md#warp-search-and-plan-reuse) was 1,136.85
[1,131.30–1,144.26] ms with four warps throughout, the fastest uniform
count tested there. The following [new run](payment-blocks.jsonl)
compares two alternatives with JAX. The earlier full-solve timing
is historical and no mixed schedule for the full 72 was timed here.

| Plan | Warm ms [min–max] | Compile s | First ms | Triton calls | Estimated calls to beat JAX |
| --- | ---: | ---: | ---: | ---: | ---: |
| JAX | 270.29 [269.73–270.53] | 3.76 | 274.44 | 0 | — |
| Six groups of 12, default Pallas | 240.24 [236.36–242.71] | 22.13 | 246.10 | 24 | 612 |
| Four groups of 18, Pallas 1112 | 220.36 [217.38–222.36] | 18.03 | 222.40 | 16 | 286 |

[The workaround](payment_blocks.py) uses `Payments(components=...,
group_by="component")` in separate queries inside one JIT. Each group
recomputes the full state trajectory. Payments do not feed back into
the transitions. Only the first group records occupancy, and the
per-component dictionaries have disjoint keys. All 72 outputs and
occupancy matched JAX to within 3.82e-5 absolute error. This avoids
cross-program synchronization within a time step. Splitting states or
duration cells would have to preserve raw arrivals and chained transfers
before advancing.

The six-group variant uses public options today. The four-group variant
also changes the warp schedule, so this comparison cannot isolate group
size. For short runs keep JAX. If only a subset is needed, request it
directly. The cost of returning all 72 separate streams is specific to
that output contract.

## What the 160-tree rejection means

The [original sweep](../../../benchmarks/benchmark_kernel_limits.py)
tries ordinary JAX, unprepared Pallas and prepared Pallas in sequence.
An exception in the second variant skips the third. The
[independent check](tree_budget.py) reproduced the unprepared rejection
at 5,470 scalar operations and ran prepared Pallas within the existing
[4,096-operation guard](../../../src/jact/_gpu_resources.py).

| Policies | Ordinary JAX | Prepared Pallas | Folded JAX | Folded Pallas |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 179.14 [178.72–179.75] | 41.54 [40.65–42.89] | 86.97 [86.91–87.13] | 9.82 [9.68–10.23] |
| 1,025 | 23.38 [23.27–26.51] | 6.04 [6.01–6.90] | 10.47 [10.41–11.75] | 1.50 [1.48–1.67] |

[Warm ms and refit checks](tree-budget.jsonl). Prepared times use the
fixture's internal `compile_rates` path and include 11.89 MB and 1.54 MB
of preparation respectively. At 8,192 policies preparation took the
compile time from 5.42 s for ordinary JAX to 14.09 s for prepared
Pallas. The estimated crossover was 64 calls, rising to 503 at 1,025
policies. Test each candidate independently in future sweeps.

The [fixture](../../../tests/tree_ensemble.py) repeats the same eight
trees twenty times. Each copy chooses the same leaf for a given input.
We summed corresponding runtime weights across copies inside the JIT
and evaluated eight trees before applying the exponential link. Both
engines benefit. At each batch size, outputs changed on the same
executable after adding independent noise to the weights. Maximum
absolute error against the full JAX solve stayed below 4.2e-7 across
both inputs.

This measures repeated routing. It says little about 160 distinct trees.
Any general rewrite should recognize identical predicates, branch
structure and missing-value routing in the graph, preserve runtime
operands and require permission to reassociate. Summing weights first
changes rounding and can change overflow behavior. Keep the original
ordering for strict arithmetic and test genuinely distinct structures
before estimating ensemble capacity.

## Next experiments in order

1. **Validate schedules without online search.** Record per-stage widths,
   steps, moving state count, payment leaves, callback work and dtype.
   Compare the default to one preselected alternative on unseen workloads,
   including the six-state, sixteen-component crossover, a longer horizon,
   uneven batches and float64. Test whether a cap on duration cells per
   thread is useful. For instance, 1124 caps the four widths at four cells
   per thread, while 1112 caps them at eight. The width-40 result motivates
   testing earlier increases too. A single bound across models would
   ignore the control regressions. Use end-to-end time and total cost at
   expected reuse, holding out full models. If exposed experimentally,
   pass the schedule explicitly in the physical plan and compilation key.
2. **Separate compilation savings from execution savings.** Repeat cold
   compiles in fresh processes. Price a second candidate only when the
   expected calls can pay for it. Preserve the existing legality checks,
   JAX fallback and reference comparisons. No hardware counters are needed
   to measure this. Static spills alone cannot predict a winner.
3. **Isolate payment grouping.** Cross group sizes with the same schedules
   and include a full mixed-schedule baseline. For many independent
   duration-only state rates with a common clock weight, test accumulating
   weighted exposure by state and duration once, then projecting onto
   component rate vectors outside the recurrence. Account separately for
   point masses and half-step arrivals, rounding, scratch and extra reads.
   Avoid materializing policy × time × duration histories. Keep
   duration events, arbitrary joint rates and strict arithmetic on the
   original path until equivalence is demonstrated.

## Method and reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification)
at the repository root. Run serially. Each [comparison](../../../benchmarks/compare_solvers.py)
checks all output leaves against ordinary JAX, warms up three times
and alternates execution order for ten synchronized rounds with resident
inputs. The ring and network return annual occupancy and discounted
terminal payments by component. Trees return annual occupancy. All use
360 monthly steps. The tolerance is 3e-5 relative plus 1e-4 absolute
for payment workloads or 1e-6 absolute for trees. The tree comparison
also checks probability sums. Raw files include source hashes, compile
phases, first executions, compiler scratch and cumulative process peaks.
The benchmark overrides in [stage_warps.py](stage_warps.py) and
[payment_blocks.py](payment_blocks.py) apply during tracing only.
No hardware counters were available to attribute time to spill traffic.

```bash
export PYTHONPATH=src:benchmarks:. JAX_ENABLE_COMPILATION_CACHE=0
d=notes/measurements/kernel_limits
python "$d/stage_warps.py" > /tmp/stage-warps.jsonl
python "$d/tree_budget.py" > /tmp/tree-budget.jsonl
python "$d/payment_blocks.py" > /tmp/payment-blocks.jsonl
PYTHONPATH="$PYTHONPATH:$d" python - <<'PY' > /tmp/stage-confirm.jsonl
import hashlib, json
from pathlib import Path
import stage_warps as s
info = s.environment()
info["stage_warps.py"] = hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest()
info["compilation_cache"] = s.jax.config.jax_enable_compilation_cache
print(json.dumps(info), flush=True)
s.measure("states8-components16", s.ring(8, 16), ("1124", "4444", "1114", "2224"))
PY
```

<details>
<summary>Public preparation check for the 160-tree workload</summary>

A separate check through `pointwise_solver(..., prepare=True)` gave
maximum absolute occupancy errors of 1.79e-7 before and 3.58e-7 after
refitting, rounded up. This checks correctness only. The table above
times the original benchmark's preparation path.

```bash
python - <<'PY'
import jax
import jax.numpy as jnp
import jact
from jact.experimental import Shared, pointwise, pointwise_solver
from jact.queries import Occupancy
from tests.tree_ensemble import ensemble, leaf_values, portfolio, predictor
from compare_solvers import check

predict = predictor(ensemble(160)[0], False)
model = jact.Model(states=("active", "disabled", "dead"), transitions={
    ("active", "disabled"): pointwise(lambda t, d: 0.25),
    ("disabled", "dead"): pointwise(lambda t, d: 0.03),
    ("disabled", "active"): pointwise(lambda t, d, *, features, leaves:
        0.5 * jnp.exp(predict(t, d, features, leaves))),
})
x, prior = portfolio(8192)
initial = model.state_space.initial_distribution({
    "active": {"mass": 0.4, "duration": 0.0},
    "disabled": {"mass": 0.6, "duration": prior},
})
def run(engine, leaves):
    solver = pointwise_solver(model, engine=engine, prepare=engine == "pallas")
    return solver.query(initial=initial, steps_per_unit=12, horizon=30,
        record_every=12, occupancy=Occupancy(), features=x,
        leaves=Shared(leaves)).occupancy

leaves = leaf_values(160)
ref, gpu = [jax.jit(run, static_argnums=0).lower(e, leaves).compile()
            for e in ("jax", "pallas")]
for weights in (leaves, leaves + 0.003 * jax.random.normal(jax.random.key(42), leaves.shape)):
    print(check(ref(weights), gpu(weights)))
PY
```

</details>
