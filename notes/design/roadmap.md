# Jact development roadmap

**14 December 2026 · Single-GPU baseline `c3ca008` · Output planning `4fe41de`**

**Items 1 and 2 — [experiment results](../measurements/shared/README.md).**
The private compiler shares calculations across three transitions and an
income payment. Preparing 1,024 policies at a time reduced peak memory on
the first valuation from 132.19 to 68.19 MiB. Public dispatch is unchanged.

## 15 December 2026 handoff after the token warning

The query experiment started from `d85388d` on `perf/gpu-solver-throughput`.
[Experiment notes](../measurements/queries/README.md) give the numerical
contract, reproduction commands and full-history and limited timings.

**Verified progress.** Item 3 has a private planner and execution on
JAX and forced Pallas. The public API and automatic dispatch are unchanged.
All 864 legacy schemas match. All 66 [disability rows](../measurements/queries/results.jsonl)
matched the original sample counts and preparation sizes, changed value on
the same executable after a table update and passed numerical checks.
The six [legacy profiles](../measurements/queries/profiles.jsonl) each
emitted four Triton calls. The nine-state [GPU comparison](../measurements/queries/scale-gpu.jsonl)
passed at 1,025 and 16,385 policies. At 16,385 with combined output,
inline JAX, derived JAX and Pallas took 28.15, 28.19 and 9.77 ms.

The final CUDA check passed 76 tests with four logical CPU device skips
and four gradient tests reserved for the CPU suite. The float64 boundary
test passed on both engines. In `DurationOccupancy`, convert the remaining
step count to the point duration dtype before dividing. Otherwise JAX
rounds 1/12 to float32, incorrectly excluding exact points. The disability
sweep predates this fix and never uses duration-restricted occupancy.

**Reproduction and next steps**

1. Review the [paired comparison](../measurements/queries/paired.py) before
   attributing timing differences between runs to the planner. Check both
   the median and the range, and keep GPU timings serial.
2. Use the isolated Python 3.12 environment below. The system Python has
   mismatched JAX plugins. If the RAM-backed environment has disappeared,
   recreate it using the commented commands. The pinned install did not
   fit on the root filesystem. Only regenerating the checked-in XGBoost
   fixture needs `xgboost-cpu==3.4.1`.

```bash
# python3.12 -m venv --without-pip /dev/shm/jact
# TMPDIR=/dev/shm python3.12 -m pip --python /dev/shm/jact install --no-cache-dir -r .github/cuda/0.7.2.txt typing_extensions
export PATH=/dev/shm/jact/bin:$PATH PYTHONPATH=src JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0
out=notes/measurements/queries
```

3. Recheck the duration cutoff, gradients and sharding using the commands
   below. The CPU suite includes the expensive shared-gradient comparisons
   against ordinary JAX for features, durations and runtime tables.

```bash
JAX_PLATFORMS=cpu python -m pytest -q
python -m pytest -q --require-cuda tests/test_tree_queries.py tests/test_queries.py tests/test_pallas_valuation.py tests/test_pallas_sharding.py tests/test_pointwise_compiler.py -k 'not test_shared_gradients'
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=3 python -m pytest -q tests/test_pallas_sharding.py
pyright --pythonpath /dev/shm/jact/bin/python
ruff check src tests benchmarks/benchmark_disability.py benchmarks/benchmark_query_scale.py tools/fit_tree_fixture.py notes/measurements/queries
git diff --check
```

4. Reproduce the scale, derivative and tree experiments as needed.
   For an interleaved comparison against a different baseline, set the
   reference and current paths in `paired.py` and check that all 66 case
   keys match. Save raw results and environment records to fresh files.

```bash
python benchmarks/benchmark_query_scale.py
JAX_PLATFORMS=cpu python benchmarks/benchmark_query_scale.py --cpu
python benchmarks/benchmark_gpu_fitting.py --batch 1025 --repeats 10
PYTHONPATH=src:benchmarks:. python "$out/tree_cost.py"
for precision in 0 1; do
    PYTHONPATH=benchmarks:src JAX_ENABLE_X64=$precision python "$out/paired.py"
done
```

5. Follow the design steps under item 3 before proposing public syntax.
   Multiple occupancy schedules, checkpoint groups and per-step
   rematerialization are measured. The public checkpoint interval is the
   next item 3 decision. Measure grouped tree preparation under item 4.
   Multi-GPU throughput remains open under item 5.

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/queries:.
python "$out/occupancy_schedules.py" > "$out/schedules-new.jsonl"
python "$out/checkpoint_groups.py" > "$out/checkpoint-groups-new.jsonl"
python "$out/record_gradients.py" > "$out/record-gradients-new.jsonl"
```

## What the first valuation established

The [recurrent disability benchmark](../measurements/disability/README.md)
ran 8,192 float32 policies over 360 monthly steps on one RTX A4000. Warm
medians include preparation and dispatch.

| Execution | Warm time | Peak device memory |
| --- | ---: | ---: |
| Ordinary JAX | 97.74 ms | 36.19 MiB |
| Manually prepared JAX | 77.23 ms | 132.19 MiB |
| Automatically prepared JAX | 77.54 ms | 132.19 MiB |
| Manually prepared Pallas | 15.14 ms | 132.19 MiB |
| Automatically prepared Pallas | 15.19 ms | 132.19 MiB |

Automatic Pallas came within 0.4% of manual Pallas on this model. The
original private implementation recognized a specific combination of
policy, attained-age and duration calculations on an uncompressed grid.
The prepared arrays occupied about 22.5 MiB. The [current compiler](../../src/jact/_pointwise.py)
also supports shared expressions and compressed midpoint grids.

[Output planning](../../src/jact/_planning.py) now connects existing
outputs to payment tasks, sampling, exact points, storage and accumulator
lifetimes. All 864 [output schemas](../measurements/output_planning/c3ca008-20261213T215200Z/)
matched the baseline. The [premium-only test](../../tests/test_pallas_preparation.py)
also verifies that selecting a retirement benefit restores its duration
grid and pays at the correct crossing. Keep these as regression checks.

## 1. Generalize preparation on a second valuation

1. **Build the comparison first.** Extend the [existing model](../../benchmarks/benchmark_disability.py)
   with a policy risk predictor shared by disability onset and recovery,
   attained-age interpolations used by several transitions, and duration
   effects on recovery and disabled mortality. Include a shared calculation
   used by a payment. Keep the original monthly discretization, annual
   occupancy and discounted terminal total. Establish ordinary JAX and
   hand-prepared JAX and Pallas results before changing the compiler.
2. **Share calculations across callbacks.** Trace the pointwise model
   together. Identify common pure expressions by their inputs, runtime
   parameters and [sampling context](../../src/jact/_sampling.py). Verify
   reuse with evaluation counts. Distinguish shared duration cells from
   each source's initial duration plus elapsed time. Keep the final hazard
   calculation in the loop.
3. **Support compression.** Add a compressed tail and independent intensity,
   payment and probability limits. Test jumps at cutoffs and different
   initial durations. Compare engines at identical limits, then measure
   compression error separately against full history.
4. **Reduce peak memory.** Measure live arrays and interpolation temporaries.
   Compare computing in the loop, preparing entire arrays and preparing
   blocks of policies. Use measured reuse, execution time and memory to
   choose placement. Avoid a policy × time × duration table.

**Decision to advance.** Show numerical agreement and executable reuse on
both valuations. Compare automatic and manual preparation on each engine
across repeated runs. Demonstrate a lower peak on the first valuation and
report the throughput cost. Investigate any persistent gap to manual
preparation or case where preparation costs more than it saves. Keep
the simpler execution path available for those cases.

## 2. Establish a reusable pointwise compiler

Generalize the [callback trace](../../src/jact/_callback_trace.py) into a
private representation of expressions, dependencies, sampling domains and
consumers. Use the same representation for JAX vectorization and Pallas
validation. Cover runtime tables, grouped predictors and fitted models.
Preserve general array-aware callbacks and custom reducers on JAX.

Define which changes require recompilation. Reuse fixed-shape executables
when parameter values change and recompute affected numerical values.
Explain what the planner prepares, shares, keeps in the loop or rejects,
including estimated bytes and the reason for each choice. Check those
diagnostics against the two measured valuations before expanding the
[compiler architecture](jact_compiler_architecture.md#phase-3--the-jact-compiler).

## 3. Introduce declarative queries incrementally

**15 December 2026 · [Private query experiment](../measurements/queries/README.md).**
The [query binder](../../src/jact/_queries.py) now supports reachable-state
occupancy, an inclusive minimum duration in solver steps, selected payments
grouped by component, kind or source state, individual edge counts and
state exposure. Contribution streams can record independently of each other
and the occupancy schedule. The [paired valuation](../../tests/test_pallas_valuation.py)
reconstructs the expected outputs from monthly histories and checks native
Triton lowering. The [pruning tests](../../tests/test_queries.py) exercise
multi-state components and entirely unreachable selections. All 864 legacy
output descriptions still match the original checksum. Public calls and
dispatch remain unchanged.

**Next design decisions.** Keep [occupancy](declarative_query_design.md#51-occupancy)
and [payment](declarative_query_design.md#54-payments) equivalence as
regressions. The experiment binds a single occupancy vector, stores
counts and exposure in the existing cashflow mapping and interprets a
duration threshold in grid steps. Decide how a public result should name
multiple snapshots and keep payment totals distinct from other measures.
Specify the interaction with custom reducers, legacy views and model
covariates before introducing new keywords in the [API specification](../../docs/api_spec.md).

**Multiple occupancy schedules.** The binder now accepts a mapping of
named occupancy requests, each with its own interval and minimum duration.
Snapshots share a base interval equal to the greatest common divisor.
Streams keep `record_every`. The [paired valuation](../../tests/test_pallas_valuation.py)
checks 12-, 8- and restricted 3-step schedules against the monthly
reconstruction on both engines, including boundaries on both sides of the
63-step Pallas stage transition. [Reverse-mode tests](../../tests/test_queries.py)
match separate solves. All 864 legacy schemas still match.
[Measurements](../measurements/queries/README.md#occupancy-schedules)
at 8,192 policies show the fused JAX forward at 64.34 ms against 185.65 ms
for three separate solves with nested schedules, and Pallas at 9.83 ms.

**Reverse mode.** The reference scan now rematerializes each step inside
a recorded block. [Ordinary gradients](../measurements/queries/README.md#ordinary-gradients-and-the-recording-interval)
at `record_every=12` took 32% less time and 37% less scratch on the GPU.
The fitting benchmark's three updates fell from 41.23 to 29.30 ms. A
private `checkpoint_every` option groups base blocks when several
schedules lower the base to one step. An 18-step group reduced coprime
gradient scratch from 4.44 GB to 0.60 GB for 28% more time. The default
keeps one checkpoint per base block.

**Next.** A one-step `record_every` is still the fastest ordinary
gradient and needs the most scratch. Decide whether the public solver
should offer a checkpoint interval, using the recording and group sweeps.
Then decide the public result layout for named snapshots alongside
payment naming.

## 4. Validate broader workloads

**First fitted-model check.** The [eight-tree fixture](../../tests/data/trees.json)
uses split and missing-value predictions from XGBoost 3.4.1.
[Tests](../../tests/test_tree_queries.py) compare ordinary and prepared
recurrent valuations with a shared score for recovery and income.
[Eight-tree timings](../measurements/queries/README.md#tree-placement)
showed a JAX regression in every case. At 8,192 policies with combined
outputs, automatic preparation used 82.61 MB and took 99.13 ms compared
with ordinary JAX at 93.28 ms. Do not generalize the interpolation
heuristic to cheap tree comparisons on this evidence.
The fixture is small and the tree structure is static. Follow up with
larger ensembles, parameter updates to leaves at fixed topology and a
comparison of the cost of preparing many individual tree factors against
grouping trees with identical dependencies.

The [scale comparison](../../benchmarks/benchmark_query_scale.py) uses a
nine-state portfolio with seven recurrent care states. Run the inline
reference, derived fields and forced Pallas at 1,025 and 16,385 policies
with and without contribution queries. The [tree comparison](../measurements/queries/tree_cost.py)
varies batch size, tree count and output selection separately. Compare
logical preparation bytes, scratch space and medians before reusing a
placement rule across these workloads.

## 5. Expand execution where measurements justify it

The [hybrid run](../measurements/queries/README.md#fitted-model-derivatives)
used native forward execution and JAX recomputation. Its three-update
median was 40.82 ms versus 41.26 ms for JAX. The sample ranges overlap.
After per-step rematerialization the same updates took 28.25 ms for the
hybrid and 29.30 ms for JAX. Keep JAX as the derivative reference. The nine-state CPU workload
benefited from sharing fields, reducing the larger combined median from
1,054 to 459 ms. Compare cache-sized policy blocks on additional models
before deciding whether a specialized CPU backend is warranted.
The [sharding tests](../../tests/test_pallas_sharding.py) now compare
independently scheduled outputs and duration restrictions on three
logical CPU devices. Physical multi-GPU scaling remains unmeasured on
the single RTX A4000. On a host with at least two GPUs, run the native
sharding suite, then compare one GPU and all devices at the same uneven
batch size. Check per-policy order, padding and terminal axes against JAX
before timing. Separate device-resident execution from host transfers.

## Verification for each experiment

- Use **JAX 0.7.2 on CUDA 12** with the [pinned packages](../../.github/cuda/0.7.2.txt).
  Force `engine="pallas"` for GPU comparisons because `auto` selects JAX
  on this stack. Keep dispatch and the public API unchanged during compiler
  experiments.
- Run the [paired valuation](../../tests/test_pallas_valuation.py), reducer,
  view and gradient tests. Preserve same-step arrivals and transfers,
  left-endpoint events and midpoint rates. Reduce inside the loops and
  reset only streamed totals at recording boundaries.
- Extend the [benchmark runner](../../tools/benchmark_disability.sh).
  Compare ordinary and pointwise JAX with manual and automatic preparation
  on both engines. Check occupancy and present value before timing. Change
  tables at fixed shape, verify updated results on the same executable
  and compare JAX gradients for features, initial durations and tables.
- Retain the 8,192-policy float32 comparison and 1,025-policy float32 and
  float64 controls. Save source revision and hashes, environment, raw
  timings, sample counts, preparation bytes, allocator peak and numerical
  errors. Separate compilation, cold execution and preparation from warm
  end-to-end measurements that include preparation.
- Recheck disability and asymmetric profiles against the
  [historical baseline](../reflections/gpu_stabilization.md). Report
  regressions and variability alongside speedups.
