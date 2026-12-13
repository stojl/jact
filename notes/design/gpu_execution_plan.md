# Jact execution plan for multicore CPUs and GPUs

See the [Jact development roadmap](roadmap.md) for current priorities and
the [execution checklist](execution_roadmap.md) for detailed coverage.
This original plan records the baseline, experiments and acceptance targets.

**Goal** — Run the same `jact.Model` efficiently on a CPU workstation, a
multicore server or an NVIDIA GPU. Share the numerical method, model
planning and result format. Use policy sharding and cache-sized blocks on
CPU and persistent kernels on GPU. Keep ordinary JAX as the reference
and preserve its flexibility for fitting and differentiation.

This is a proposal for a 0.2 development track. The [API specification](../../docs/api_spec.md)
remains the contract for released behavior. Start from `77e1434` and preserve
the [prototype](../../benchmarks/benchmark_persistent.py) and
[measurements](../reflections/persistent_gpu_solver.md) in the first change.

## Decision that simplifies the design

**Accelerated callbacks may depend only on the current policy and duration
cell.** Make that promise explicit when the user chooses the accelerated
solver. Defer automatic analysis of arbitrary Jaxpr graphs. Keep ordinary
`model.solve(...)` available for existing callbacks, including ones that
use the whole grid or batch.

Proposed experimental interface, with each strategy available once validated:

```python
def recovery(t, d, *, age):
    return 0.8 * jnp.exp(-0.9 * d) / (1 + 0.01 * age[:, None])

# Use the same model, functions and solve arguments in both calls.
reference = model.solve(**inputs)
# On a CPU host with eight logical devices configured
solver = jact.experimental.pointwise_solver(model, engine="cpu", workers=8)
# On a compatible GPU host, use engine="pallas" and omit workers.
result = solver.solve(**inputs)
```

The example assumes `recovery` is one of the model's assigned transitions.
The factory is the opt-in. It keeps names such as `engine` and `backend`
available as covariates in `solve`. No mandatory decorator or new model type.

| Question | Contract for the accelerated path |
| --- | --- |
| What can a function read? | Clock time, the current duration, shared parameters and the current policy's covariate leaves. Derived fields, weights and payments follow the same rule. |
| Can it use feature vectors or a neural network? | Reductions over one policy's feature axes are valid. Kernel support is separate. Use ordinary JAX for unsupported operations. |
| What shapes does it see? | CPU callbacks see a local policy block. Pallas adapts one policy to a singleton batch. Both preserve feature axes, scalar leaves and existing output broadcasting rules. |
| What is excluded? | Cross-policy normalization, `d.mean()`, indexing neighboring cells, and behavior that changes with batch size, grid width, ordering or padding. Using shapes solely to broadcast a constant is fine. |
| What about custom probability reducers? | These consume solver state and may legitimately need all durations. Initially route them to JAX. |
| What if a model needs a population statistic? | Compute it before the solve when possible and pass it as a scalar covariate. Keep genuinely collective calculations on JAX. |

Test the contract by comparing batched evaluation against tiled, reordered and
single-policy evaluation. Include negative examples with identical output
shapes, such as a broadcast of `d.mean()`. Sample comparisons can catch
mistakes but cannot prove independence. Never infer consent from shape alone.
Padded slots must evaluate at valid durations and contribute zero mass.

## Implementation sequence

Each row is a separately reviewable change. Keep the standard solver usable
after each merge. Start CPU measurements in step 1. After step 2, the
[CPU track](#multicore-cpu-track), general JAX work and GPU kernel can
proceed independently. CPU improvements can ship before the Pallas backend.

| Step | Work and location | Done when |
| --- | --- | --- |
| 1. Freeze the baseline | Preserve the benchmark and report. Add a reusable comparison harness for two callables returning `ModelResult`. Capture device, versions, shapes, dtype, code revision, compile time, first call, warmed timings and memory. | Reproduce both profiles at 1,024 and 8,192 policies. Verify all result leaves before timing. Retain machine-readable results with the comparison. |
| 2. Share planning | Extract a private immutable `SolverPlan` from [solver.py](../../src/jact/solver.py) after reduction, validation and cashflow preparation. Reuse [ReducedModel](../../src/jact/model.py), the field graph and [cashflow specs](../../src/jact/_cashflow_ir.py). Separate structural decisions from runtime arrays. | Existing JAX execution consumes the plan. No public signature changes. Changing ages, parameters, initial masses, indices or durations of unchanged shape and dtype reuses the trace. Existing tests and static checks pass. |
| 3. Improve ordinary JAX | Benchmark paired scan steps and progressively wider duration grids independently and together. Preserve the full logical inputs of grid-aware callbacks. Initially restrict progressive widths to marginal outputs without limits or events. | Publish results by workload, including compile and memory costs. Keep a variant experimental wherever it regresses. The Pallas track does not depend on these wins. |
| 4. Generate a probability kernel | Add a lazily imported private Pallas module. Generate source rows, outgoing edges, reductions and chained transfers from the plan during tracing. Start with one NVIDIA GPU, float32, pointwise transition functions, `StateProbability()`, no duration limits and arbitrary valid recording intervals. | The kernel accepts an actual reduced model. No hard-coded names, rates, state count, age field or initial mixture. Match the reference on a two-state chain, illness-death, recurrent disability and a four-state graph with multiple exits and an unreachable state. |
| 5. Add cashflows and richer inputs | Lower `StateRate`, `TransitionLump` and weighted terminal `Total` from the existing specs. Support combined solves and `probability=None`. Exercise structured policy inputs, grouped hazards, shared derived fields and payment cores incrementally. | Both prototype workloads run through the model interface without duplicate callback definitions. Check midpoint, same-step, chained and point-mass payments. Unsupported declaration combinations select the whole JAX solve. |
| 6. Expose the experimental solver | Add the factory above, capability diagnostics and a choice of `jax`, `cpu`, `pallas` or `auto`. Update the API spec, typing consumers and examples together. | Explicit engines explain unsupported requests before execution. Auto chooses only validated configurations and reports the decision. CPU-only installation, JIT, model reuse and existing call sites continue to work. |
| 7. Expand coverage based on evidence | Evaluate hybrid execution for fitted models, then events, streamed views, duration limits, sharding and derivatives as independent projects. | Promote each capability only after its own correctness and performance checks. Keep the general solver available indefinitely. |

## Multicore CPU track

**First checkpoint** — Make the existing [device sharding](../../docs/api_spec.md#device-sharding)
easy to use and measure on CPU. Keep the time recurrence sequential within
each policy. Parallelize over policies, then tune how many policies each
worker advances together. Start with JAX so CPU users can benefit without
installing GPU software or maintaining a second numerical implementation.

### Evidence from the initial CPU experiment

The recurring disability workload from
[`benchmark_absorbing_states.py`](../../benchmarks/benchmark_absorbing_states.py)
used 360 monthly steps, annual probability snapshots and a terminal present
value. These exploratory runs used JAX 0.12.1, float32 and a Xeon Gold 5315Y
VM with eight virtual CPUs. The table shows medians of five warmed, synchronized
calls per configuration with all eight vCPUs available.

| Policies | Default JAX CPU | Eight logical CPU devices | Speedup |
| ---: | ---: | ---: | ---: |
| 256 | 245.56 ms | 39.22 ms | 6.26× |
| 1,024 | 550.39 ms | 173.39 ms | 3.17× |

Both comparisons matched every output element exactly. A separate affinity
sweep with 256 policies and one logical device per available vCPU took
310, 157, 70 and 39 ms at 1, 2, 4 and 8 vCPUs respectively. The default
single JAX device can already use multiple CPU threads. Keep these two
comparisons separate.

In a separate eight-device sweep, splitting 1,024 policies into two blocks
of 512 reduced the median from 174.47 to 144.34 ms. Blocks of 64 took
252.55 ms. This included merging outputs but excluded input slicing.
Treat 512 as a candidate for this workload only.

### Delivery sequence

| Step | Work | Acceptance check |
| --- | --- | --- |
| C1. Reproduce scaling | Add `benchmarks/benchmark_cpu_scaling.py` using the step 1 harness. Launch fresh processes, independently vary CPU affinity and logical device count, and record CPU model, quotas, topology, thread settings and JAX version. | Compare default JAX, one pinned vCPU, and 2, 4 and 8 workers where available. Include small, odd and large batches, compact and duration-dependent models, and probability, combined and terminal outputs. |
| C2. Expose CPU sharding | Reuse the solver's existing device selection, padding and PyTree handling. Document startup configuration and expose the effective device count in diagnostics. | A CPU-only install runs the same model with ordinary and sharded execution. Verify structured covariates, initial mixtures, gradients, uneven shards and explicit device order. |
| C3. Tune policy blocks | Sweep policies per shard, reuse compiled shapes and pad only the last partial block. Estimate the live working set from state widths, dtype, hazards, payments and intermediates. Include an unblocked candidate. | Time slicing, dispatch, synchronization, trimming and reassembly together. Preserve policy order, concatenate time-first leaves on axis 1 and terminal leaves on axis 0. Verify every leaf against the unblocked reference. |
| C4. Reduce grid work | Test cohort indexing and progressively growing widths from step 3 on CPU, independently of Pallas. Compare contiguous duration and contiguous policy layouts for SIMD vectorization. | Measure gains and memory at several horizons. Check discontinuities and stage boundaries. Keep the original layout where the alternative loses. |
| C5. Validate server scaling | Measure thread oversubscription, memory bandwidth, physical cores versus hardware threads and NUMA placement on a multi-socket host. Compare one process with one process per NUMA node. | Publish throughput and peak memory by socket and worker count. Require measured benefit before adding a native CPU implementation or changing placement defaults. |

### CPU startup and dispatch

The current package already supports this configuration on the tested JAX
version. Set the environment before Python initializes JAX, then pass
`devices=8` to `model.solve` in the valuation script.

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 python valuation.py
```

In the proposed factory, `workers` requests logical CPU devices. It does
not pin threads or reconfigure an initialized JAX runtime. Validate against
the visible CPU devices and reject conflicting worker and device requests.
If the requested count is unavailable, explain how to configure a fresh
process. Never overwrite application environment settings. Auto may use
fewer devices or ordinary JAX and must report the choice. Keep data on the
requested platform and include any required transfers in comparisons.

## GPU track

### First engineering checkpoint

Stop after step 4 to answer the highest-risk question. Can code generated
from the actual model retain a meaningful fraction of the handwritten kernel's
speed? Use the same disability callbacks and a second topology. Compare the
committed JAX baseline, best eligible JAX variant, handwritten prototype
where applicable, and generated kernel. If the generated kernel misses the
performance gate below, profile register pressure, redundant callback
evaluation and transfers before adding cashflow features.

### Kernel design

1. **Plan by state.** Retain point masses with exact per-policy starting
   durations, initial values and log survival. Skip continuous grids for
   states without incoming edges. Use a compensated marginal for eligible
   absorbing or duration-uniform states. Inspect all outgoing rates and
   relevant payments before collapsing a state. A transition payment reads
   the source state's duration. Pointwise functions can still vary with
   duration, so pointwise eligibility alone never justifies a marginal.
2. **Generate the recurrence.** Use static Python loops over each reduced
   row at trace time. Keep runtime parameters as array operands. Reuse the
   competing-risk transfer factor, midpoint split, nonnegative survival
   rule and residual accumulation. Separate raw inflows from half-step
   chained transfers so graph iteration order cannot change the math.
3. **Keep cohorts local.** A program owns one policy during a stage. At
   step `i`, cohort slot `j` has duration `(i-j)*dt`. Deposit into slots
   `i` and `i+1`. Reuse the reference grid's sample values or demonstrate
   identical boundary decisions at discontinuities. The prototype's extra
   final slot is safe for marginal output only.
4. **Grow only at capacity.** Start with 64 slots, then 128, 256, 512 and
   larger as required. Carry all live cohorts, point values, residuals,
   cashflow totals and the global step across stages. Recording intervals
   need not align with stages. Start with the measured warp heuristic and
   tune by grid width, live states and hardware. Avoid automatic dispatch
   for unmeasured resource envelopes.
5. **Preserve the result contract.** Route both engines through the same
   result formatting. Preserve reachable-state order, time zero, time-first
   snapshots, interval boundaries, terminal shapes and disabled outputs.

## Dispatch and failure policy

- Keep Pallas imports optional and isolate version-specific calls. Start with
  the measured CUDA/JAX configuration. Test the package's supported CPU and
  JAX combinations without loading the experimental module.
- For `auto` inside the opt-in factory, check device, dtype, transformations,
  outputs, model features, supported callback operations and resource bounds.
  An unknown capability selects JAX. Invalid model data and genuine kernel
  errors must surface. Never hide them behind a blanket exception handler.
- Preserve differentiability through the ordinary JAX solver. Before offering
  automatic accelerated dispatch under transformations, demonstrate correct
  `jit`, `grad`, `jvp` and batching behavior, including nested transformations.
  If safe routing cannot be guaranteed, keep acceleration explicitly
  forward-only and direct users to `model.solve` for derivatives.
- Benchmark hybrid execution for a neural network by comparing pure JAX,
  in-kernel evaluation and bounded blocks of precomputed rates. Include
  intermediate writes and reads in the timing. A full float32 hazard tensor
  for 8,192 policies, 360 times, 360 durations and four edges alone takes
  about 15.8 GiB. Keep intermediate buffers bounded.

## Proposed acceptance gates

These are development targets, not claims about the generated solver.

**Correctness.** Run `pyright`, `ruff check src tests` and `pytest` for
each package change. Add differential tests using seeded random sparse
graphs, cycles, absorbing states, individual initial indices, zero masses,
nonzero starting durations, zero and large hazards, and waiting-period
boundaries. Exercise 1, 63, 64, 65, 127, 128, 129, 255, 256, 360 and 720
steps with valid recording divisors. Compare every leaf, dtype, shape and
state name. Start with the prototype float32 tolerances of `rtol=3e-5`,
`atol=1e-6` and mass error at most `1e-5` for normalized inputs. Retain
stricter existing analytical, convergence, precision and gradient tests.
Validate non-normalized inputs against their initial total.

**CPU performance.** Use at least 15 synchronized samples after warmup and
repeat in fresh processes. Report median, p95, policies per second, peak
memory, compilation and first-call latency. Compare with default JAX at the
same CPU affinity and quota. Target at least 2× throughput for the two
combined workloads above on the eight-vCPU reference host. Enable automatic
blocking only where repeated end-to-end runs beat the best unblocked
configuration by at least 10%. Retain ordinary JAX for unproven cases.

**GPU performance.** On the RTX A4000, alternate synchronized runs after three
warmups and collect at least 15 samples per variant. Report median, p95,
policies per second, compilation, first-call latency and temporary memory.
For a first release, target at least **3×** over committed JAX on both
8,192-policy, 360-step probability profiles and **2×** for combined solves.
Compare against the best eligible JAX variant too. Only auto-select a
measured configuration when it clears that alternative by at least 20%
on repeated runs. Report the compile-cost break-even point. Keep unproven
configurations on JAX. Include small and odd batches, fully compact models
and an expensive fitted model as controls.

**Release boundary.** Ship CPU sharding guidance and validated blocking
independently of the opt-in GPU forward solver. Both share the correctness
checks above and keep a tested JAX path for every existing model. A stable
automatic default, custom backward kernels and a public pointwise decorator
are separate decisions.
