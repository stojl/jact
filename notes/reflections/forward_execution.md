# Forward execution on the RTX A4000

The [pointwise API](../../docs/api_spec.md#experimental-pointwise-gpu-solver)
supports streamed payments, events, built-in probabilities and duration
limits on explicit Pallas. Ordinary `model.solve` keeps its JAX execution
path. This report updates the [portability baseline](gpu_portability.md)
and tracks the [execution roadmap](../design/execution_roadmap.md).
See the [callback and scale report](callback_execution.md) for updated
measurements, dtype tests and the device validation boundary.

## Execution matrix

These observations apply to one visible NVIDIA RTX A4000, driver 535.183.01,
Python 3.12.9 and CUDA 12. Performance profiles use float32 with x64 disabled unless indicated. JAX, jaxlib, the CUDA
plugin and PJRT match within each environment. The two dependency lists are
[0.4.38](../../.github/cuda/0.4.38.txt) and
[0.7.2](../../.github/cuda/0.7.2.txt). Other architectures remain unverified.

| Request | Explicit Pallas on both stacks | Auto |
|---|---|---|
| Original disability and asymmetric models, 8,192 policies, 360 monthly steps, measured output settings | Native forward solve | Native eager on 0.4.38 on this GPU, JAX on 0.7.2 |
| Default raw stream, named raw, overlapping groups, state and kind views, weighted totals, events, empty views | Native forward solve | JAX |
| State and density probabilities, density, point mass, marginal components, tail, full state, disabled probabilities | Native when a result is consumed | JAX outside the original envelope |
| Independent function and probability limits, including a one-cell grid and retained tail | Native forward solve | JAX |
| Grouped or fitted pointwise hazards in the examples below | Native forward solve | JAX |
| Custom probability reducer | Rejected, snapshot hybrid measured separately | JAX |
| Local policy sharding | Single GPU verified, multi-device interpreter only | JAX with multiple visible devices |
| Forward JIT, vmap, nested maps and cached JIT under vmap | Native | JAX |
| Float64 with x64 enabled and matching grid and carry dtypes | Native forward solve | JAX |
| Differentiation or unsupported stack | Rejected | JAX |
| Cross-policy or cross-duration callbacks | Outside the pointwise contract | Use ordinary unsharded JAX directly |

Native means the numerical time loop runs in Triton. JAX prepares inputs,
resolves input-only clocks and event indices, seeds the initial distribution
and assembles the public result. A solve with no result leaves can disappear
during compilation. It is tested for API behavior only. The benchmark
hybrids are private experiments outside dispatch.

## Implementation and conformance

The [CUDA suite](../../tests/test_pallas.py) forces the engine, checks
dispatch and compares every leaf with JAX. The [planning suite](../../tests/test_execution_plan.py)
also runs on CPU. The benchmark checks the lowered program for Triton calls.
The following test names and measurement file prefixes map to the roadmap.

| Items | Implementation | Checks and measurements |
|---|---|---|
| A5 | [CUDA workflow](../../.github/workflows/cuda.yml), [CPU workflow](../../.github/workflows/ci.yml), [CUDA guard](../../tests/conftest.py) | Missing CUDA or an empty native selection fails a required job. See reproduction below. |
| B1–B3 | [Logical preparation](../../src/jact/_planning.py), [physical choices](../../src/jact/_physical.py), [trace detection](../../src/jact/_tracing.py) | `test_storage_and_recording_are_shared_across_placements`, `test_trace_boundaries_with_captured_parameters`, `test_native_compiled_reuse`, invalid indices and recording intervals. See controls and profiles. |
| B4–B5 | [Field evaluation](../../src/jact/_derived.py), [shared arithmetic](../../src/jact/solver.py), [forward loop](../../src/jact/_pallas.py) | Sparse non-unit and dense cyclic graphs, chained exits, waiting boundaries, discontinuous clocks, scaled and shared cores. See profiles and outputs. |
| B6–B8 | [Dispatch](../../src/jact/experimental.py), [checkpoint layout](../../src/jact/_pallas.py), [scan variants](../../benchmarks/benchmark_gpu.py) | `test_decision_matches_native_checkpoint_and_failure` checks sizes and propagates launch errors. Grid-aware scan comparisons and progressive scan rejections run on CPU and GPU. See profiles and controls. |
| C1–C6 | [Cashflow binding](../../src/jact/_planning.py), [event operands and accumulation](../../src/jact/_pallas.py), [attribution](../../src/jact/solver.py) | `test_stream_intervals`, `test_mixed_cashflow_views`, `test_all_kinds_at_stage_boundary`, `test_native_event_reconciliation`. Invalid clocks, unreachable attachments, signed weights, default and explicit raw, disabled probabilities and empty mappings. See outputs. |
| D1–D2, D4–D6 | [Output leaves and grid](../../src/jact/_planning.py), [retained cohorts](../../src/jact/_pallas.py) | `test_native_probability_grids` reconstructs occupancy. `test_independent_limits` covers all six orders, zero and beyond-horizon limits. `test_native_reducers` and `test_point_cutoff_reuses_discontinuous_grid_value` check tail diagnostics and exact points. See outputs. |
| D3 | [Snapshot experiment](../../benchmarks/benchmark_gpu_reducer.py) | `test_dispatch_with_covariate_names_and_unsupported_reducers` checks public rejection and fallback. See reducer for a nested output inspecting other policies, point logs and optional tails. |
| E1–E4, E6 | [Grouped callbacks](../../src/jact/model.py), [scalar lowering](../../src/jact/_gpu_callbacks.py), [compatibility](../../src/jact/_gpu_compat.py) | `test_native_initial_order_and_zero_points`, `test_structured_inputs_and_optional_fields`, `test_compiled_fitted_parameters`, invalid output count, shape, precision and primitive. Locality counterexamples use shuffled tiles and singletons. See the [grouped comparisons](callback_execution.md). |
| E5 | [Fitted benchmark](../../benchmarks/benchmark_gpu_fitted.py) | Fused, JAX, twelve-step rate buffers and policy blocks. See the [grouped comparisons](callback_execution.md). |
| F1, F4, partial F2–F3 | [Guards and estimates](../../src/jact/experimental.py) | `test_forward_capacity_boundary` runs on both sides of each former cap. Separate x64, resource rejection, placement and transformation checks. See controls. |

### Callback support and gaps

| Example | Execution and restriction |
|---|---|
| Policy vector, scalar parameters, dictionary, named tuple or registered PyTree | Singleton policy and duration axes, preserved feature axes. Empty subtrees are allowed. |
| Static and dynamic slices, stack, feature reductions, arithmetic, `exp`, `tanh`, `softplus`, `relu`, boolean `where`, pure `lax.cond`, nested JIT constants | Lowered for bounded arrays. General control flow and arbitrary JAX primitives remain outside this subset. An unsupported `atan` reports its consuming callback. |
| Single, grouped and exit fitted wrappers | Tested with changing parameters and one JIT trace. A dot needs matching float32 or float64 operands, one contraction and `precision="highest"`. Default precision exceeded tolerance on 0.7.2. |
| Broadcasting a duration mean or dividing by a batch mean | Requires the logical context of ordinary JAX. Explicit policy sharding evaluates callbacks on each shard. Output shape alone cannot prove locality. |
| State-inspecting probability reducer | Public JAX. The private experiment records log survival explicitly to preserve metadata even at zero point mass. It reconstructs state and runs the reducer over snapshots in JAX. |

The [resource planner](../../src/jact/_gpu_resources.py) checks indexing, memory and callback expansion. Output and checkpoint byte estimates exclude
compiler temporaries and allocator overhead. Static state rows record
consumers once. The [sampling plan](../../src/jact/_sampling.py) shares grid, point,
arrival, chained exit and target contexts. Each engine specializes storage. A full account of live registers, spills and peak memory per
variant remains open, as do multiple GPUs and native differentiation.

## Reproduction

The CUDA workflow runs when the repository variable `CUDA_RUNNER` names
a suitable isolated Linux runner with one visible NVIDIA GPU. Use a fresh
ephemeral runner for each job. Same-repository pull requests run the
0.4.38 correctness job. Fork pull requests and repositories without that
variable skip the CUDA jobs. The weekly and manual matrix separates
correctness and performance on both stacks. Benchmark logs, package lists
and device details are retained for 30 days. The local runs here do not
establish that a remote runner is provisioned.

Run the following from the checkout in a fresh Python 3.12 environment
for each version, setting `stack` to `0.4.38` or `0.7.2`.

```bash
python -m pip install . -r ".github/cuda/$stack.txt"
python -m pip check
export JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=0
python -m pytest -o pythonpath= -q -rs --require-cuda tests/test_pallas*.py tests/test_execution_plan.py
JAX_ENABLE_X64=1 python -m pytest -o pythonpath= -q --require-cuda tests/test_execution_plan.py tests/test_gpu_precision.py
bash tools/benchmark_cuda.sh "measurements-$stack"
```

The [comparison harness](../../benchmarks/compare_solvers.py) checks
structure, keys, shapes, dtypes, finiteness, error and applicable mass or
cashflow identities before timing. Each fresh process runs three warmups
and 15 synchronized alternating samples per variant. Resident calls and
host round trips are separate. The JSON lines include source hashes,
input and output shapes, p95, throughput, compiler temporary bytes,
first-call latency and estimated compile break-even. Process peak bytes
are the allocator high-water mark across variants in that process.

## Earlier local results

On both CUDA stacks the installed wheel passed 165 tests and the three
additional capacity cases. Each stack passed 21 x64 checks. The CPU suites
passed 453 tests each on Python 3.10 and 3.12. GPU-only cases were skipped
there. Pyright, Ruff on source and tests, workflow lint, distribution checks
and both installed wheel typing checks passed.

The [0.4.38 records](../measurements/forward_0438/) include two runs of
each workload below. The table gives synchronized resident medians in
milliseconds for 8,192 policies over 360 monthly steps. The best JAX
variant combines paired steps with growing grids.

| Workload | JAX | Best JAX | Pallas | Prototype |
|---|---|---|---|---|
| Disability probability | 144.52 / 144.60 | 64.39 / 64.59 | 18.03 / 18.05 | 16.23 / 16.30 |
| Disability combined | 126.45 / 126.50 | 73.46 / 73.54 | 21.52 / 21.89 | 19.64 / 19.86 |
| Asymmetric probability | 152.42 / 152.50 | 72.75 / 72.58 | 26.07 / 25.89 | 24.69 / 24.58 |
| Asymmetric combined | 127.51 / 127.60 | 82.26 / 82.22 | 32.47 / 31.86 | 25.22 / 25.63 |

The prototype remained faster. At 1,024 policies the custom reducer hybrid
took 6.04 / 5.96 ms with full snapshots against 22.54 / 22.47 ms for JAX.
This is a single reducer experiment. Automatic eligibility is unchanged.

These are development measurements on top of beb6ae6. The headers record
the source hashes for each run. Profiles, controls, fitted and output runs
preceded the final cutoff and dot precision fixes. The original fitted
control measured resident calls only. The newer policy-block experiment,
split compilation timers and separate unlimited-JAX approximation metric
were smoke-tested. The full 0.7.2 performance matrix and final-source
repeats were stopped at the original handoff. The
[new report](callback_execution.md) records the follow-up runs.

### Earlier handoff

The [partial 0.7.2 run](../measurements/forward_072/disability-single-run.jsonl)
completed all three disability cases before shutdown. Each recorded 15
samples and four Triton calls in the forced executable. Source hashes
identify the original checkout at handoff. This historical run omitted the asymmetric cases and independent repeat.
