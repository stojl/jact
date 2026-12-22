# Release notes

## Unreleased

- Speed up float32 Pallas solves by evaluating transitions with polynomials
  while total hazards are at most 1 per step, and payment rates after the
  transitions. Larger hazards use the exact expressions.
- Keep the device busy while `CompiledPlan.stream` gathers per-policy
  results, by fetching each batch after the next one has been dispatched.
- Promote queries out of `jact.experimental`. `Model.query` and
  `jact.query` return a `jact.queries.QueryResult` on the JAX reference. The
  query types live in `jact.queries`, and `jact.experimental` re-exports
  them as the same objects. `probability` and `cashflow_views` keep working
  unchanged.
- Add `Occupancy(part=...)` for the diagnostic reducers: `"continuous"`,
  `"cells"`, `"point"` and `"tail"`, alone or under chosen names.
- `Exposure` and `TransitionCount` accept a payment callable as `weight`.
- Accept cashflow declarations from any state space with the same states
  and transitions as the model.
- `compile_plan` traces every declared payment once, including unselected
  ones, and reports failures before the first batch.
- Store absorbing states, and states whose rates do not depend on
  duration, as exact windows under minimum-duration occupancy on JAX.
  States without inflow stay empty on both engines.
- `explain` and `explain_query` report each output as bound, with shared
  histories, shared contributions and duplicates, in `Decision.outputs`.

- Prepare shared scalar calculations once per solve. Pointwise preparation
  can factor bounded products and combine bounded exponentials. Set
  `reassociate=False` to keep the written arithmetic.

- Extend opt-in pointwise preparation to event dates, duration targets,
  event payments and weights on JAX and Pallas. Inspect query preparation
  with `PointwiseSolver.explain_query`.
- Add cumulative flows, joint payment groups, payment filters and duration
  weights for occupancy, exposure and transition counts. Experimental
  results support policy reductions and iteration over host records.
  Use `QueryResult.coordinates`, `combine` and `ratio` to inspect recording
  grids and compose aligned results, including streamed portfolio sums.
  Duration weights require an uncompressed probability grid.
- Add experimental pointwise functions. `jact.experimental.pointwise` marks
  an intensity, payment, derived field, weight or event clock written for
  one policy at scalar time and duration. Jact maps it over only the policy
  and duration axes its result depends on, on JAX and Pallas. Array-aware
  callables remain valid and can read pointwise fields.
- Bind tables and fitted parameters whole with `jact.experimental.Shared`.
  Shared inputs do not set the batch size, are replicated across devices
  and remain runtime operands.
- Describe input roles, shapes and dtypes without data with
  `jact.experimental.InputSchema`, and check solver inputs against it.
- Add `jact.experimental.compile_plan`, which compiles one executable for
  fixed-size policy batches, pads and masks the final batch, keeps policy
  order and sums terminal totals across batches.
- Support explicit single-GPU forward `vmap` and nested maps. Add policy
  sharding for explicit device selections. Multi-GPU hardware validation
  remains open.
- Replace the state, step and feature caps with buffer and callback checks.
  Report live carry, callback and register estimates in `explain`.
- Support explicit float64 forward solves on both tested CUDA stacks with
  x64 enabled and matching grid and solver dtypes.
- Align exact-point midpoint sampling between hazards, fields and payments.
  Using the same addition order can shift a comparison by one floating-point
  rounding unit at a discontinuity.
- Validate point and compact-grid callback shapes on explicit Pallas.
  Support fitted activations, nested JIT constants, per-policy matrix
  products, feature reductions, dynamic slices and pure conditionals.
- Extend experimental single-GPU forward solves to streamed and terminal
  cashflows, attribution, events, built-in probability reducers and duration
  limits. Keep automatic selection on the measured workloads.
- Share solve preparation and grouped evaluations. Report storage, devices
  and memory estimates from `PointwiseSolver.explain`.
- Keep traced model parameters out of the eager solver cache and reject
  non-integer recording intervals before dispatch.

## 0.1.18

- Construct models directly with `jact.Model(states=..., transitions=...)`.
  The transition assignments and optional intensity groups define the topology,
  which is available as `model.state_space`.
- Refactor the JAX solver to make same-step transfers, cashflow contributions,
  and duration-grid setup easier to follow.
- Update the quickstart and notebooks to show direct model construction, and
  add a solver guide with a worked example and a convergence check.

## 0.1.17

- Reduce scatter updates in the JAX solver loop by accumulating same-step
  inflows directly by destination and advancing each state's point masses
  without packing them into shared arrays.

## 0.1.16

- Accumulate continuous probability directly in absorbing states when requested
  outputs and payments only need the duration marginal.
- Skip empty continuous duration grids for states with no incoming transitions
  while continuing to evaluate their initial point masses and payments.
- Accumulate the duration marginal for states whose exit intensities and
  payments broadcast across duration. Detect eligible states from callback
  output shapes during JIT tracing and preserve full grids for duration events
  and duration-resolved outputs.

## 0.1.15

- Accept JAX pytrees as named solve inputs, preserving their structure in
  callbacks and derived fields. Validate numeric leaves and report input paths
  when batch sizes disagree.
- Preserve structured derived-field values through dependent fields and solver
  evaluations, including JIT and multi-device solves.

## 0.1.14

- Add declaration-local named payment `cores` and `cashflows.Scaled` references.
  Compatible payments share their complete integrated core contribution before
  applying individual duration-independent weights, across all cashflow kinds.
- Preserve probability mass when initial masses or per-individual durations
  are supplied as integers.
- Keep probability and cashflow gradients finite and correct at zero initial
  mass by tracking initial mass separately from accumulated survival.

## 0.1.13

- Reuse duration-only derived fields across solver steps on fixed density grids,
  including intensity, state-rate, transition-lump, and scheduled-event
  evaluations. Point-mass fields continue to use their changing durations.
- Document how to structure shared derived fields for compiled performance.

## 0.1.12

- Add shared derived fields to models, cashflow declarations, and solves. Fields
  can depend on solve inputs, time, duration, and other fields, with dependency
  validation and reuse across intensity and payment callables. Model displays
  list their derived field names.
- Add solve-time duration limits for intensity and payment evaluation, plus
  optional compression of older continuous probability into a fixed-duration
  tail. `jact.probability.Tail()` exposes the compressed mass and duration.
- Document the duration approximation and add a derived-fields notebook.
