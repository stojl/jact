# Computing less: compiler investigation and implementation roadmap

**20 December 2026 · Working tree at `fb2df8a`**

The persistent Pallas kernel is a mature backend and the performance
baseline. Its recent experiments (items 13–16 of the
[roadmap](roadmap.md#pallas-gpu-optimization)) found diminishing returns
for one physical strategy on synthetic rings: cohort traffic, resident
warps and kernel scheduling are not where the time goes. They do not
bound what the mathematical compiler can remove. This document asks where
the compiler can reduce the work a solve has to do. It follows the
[compiler principles](mathematical_compiler.md): every capability below is
stated in terms of computation graphs, dependencies, evaluation domains,
algebraic rules and costs, never in terms of a model family. Model
families appear only as validation workloads.

The [first controlled experiments](../measurements/compute_less/README.md)
ground the priorities.

## 1. What the measurements say

On the realistic income protection model (8,192 policies, 30 years
monthly, prepared):

| Category | Pallas | JAX | Source |
| --- | ---: | ---: | --- |
| Whole solve | 16.9 ms | 85.7 ms | output shares |
| Payment evaluation and accumulation | 15% | 14% | output shares |
| Occupancy records | 5% | 5% | output shares |
| Transition dynamics on duration cells (remainder) | ~80% | ~80% | output shares |
| Tabulating every duration-only subexpression | −2.6% | +3.5% | duration tables |
| Exact duration domain (10 of 30 years) | **−20%** | **−46%** | exact domain |
| Preparation versus ordinary evaluation | required (`scan`) | −21% | duration tables |

On the synthetic ring with eight states and sixteen rates, tabulating
duration-only subexpressions saved 3.8% on Pallas at 2.6× the scratch, and
replacing every duration-only `exp` with one fused multiply-add bounded
that gain at 2–28% depending on rates per state
([prepared sweeps](../measurements/kernel_limits/prepared-sweeps.md)).

Four conclusions follow.

1. **The number of (state, duration cell, step) points dominates.** About
   80% of a realistic solve is the transition dynamics evaluated on every
   duration cell at every step. Removing cells is worth more than making
   each cell's callbacks cheaper.
2. **Removing cells exactly is possible and large.** Where every function
   a state reads is provably constant beyond a duration, cells beyond it
   collapse into one exact tail. On income protection with a 10-year
   saturation point this saved 20% on Pallas and 46% on JAX, exact to
   1.1e-16 in float64. Where a function only approaches a constant
   (`exp(-1.5 d)`), the same ring is an approximation (1.9e-9) and must
   stay an explicit user choice.
3. **Per-subexpression placement is a second-order lever, and needs
   costs.** Cutting every duration-only value gained at most 4% and could
   cost scratch, because each cut also needs exact-point tables per policy
   and step. A rule based on "heavy" operations cannot see either effect.
4. **Payment-side reorganisation is bounded by the payments' share.** In
   realistic models with a few payments per state that share is about
   15%. Exposure projection projected nothing on income protection,
   because the benefit reads the clock. Contraction planning matters
   most for portfolios with many payment components, and as one principle
   that unifies payment cores and projection.

## 2. Capability inventory

### 2.1 Implemented and integrated

* **Dependency analysis** of every intermediate value for all eight
  classes over policy, time and duration, transitively through `jit`,
  `pjit`, closed calls, remat, pure `cond` and `scan`
  ([`_analysis.dependencies`](../../src/jact/_analysis.py)), with shared
  parameter provenance, operation counts, depth, consumers and sampling
  contexts (`Annotation`).
* **Regional analysis**: a value that reads time or duration only through
  comparisons with axis-independent thresholds is constant between them
  (`_analysis.regions`). Preparation evaluates such duration cuts once per
  region (B5), on both engines.
* **Joint tracing of all eligible callbacks** (intensities, payments,
  event dates and targets, component and view weights, derived fields
  inline) into one program, with exact interning (cross-callback CSE),
  constant folding and layout simplification
  ([`Expressions.trace`](../../src/jact/_pointwise.py)).
* **Floating-point policy and algebraic rewrites**
  ([`_rewrite`](../../src/jact/_rewrite.py)): associative grouping of sums
  and products by dependency class, bounded factoring of shared products
  and combination of exponentials, under explicit `FloatPolicy`.
* **Preparation** of global, policy, time, policy-time and duration cuts,
  with sampling-context-aware sharing (grid, exact points, arrivals,
  chained exits, event clocks, targets, regions) and mixed-axis calls
  opened only along paths to selected cuts (`expose_cuts`).
* **Query-driven planning**: the canonical query IR, pruning of
  unrequested tasks and clocks, storage chosen per state (empty, marginal,
  window and duration-uniform states), shared accumulators for equal
  requests ([`_physical.storage`](../../src/jact/_physical.py),
  [`_query_ir`](../../src/jact/_query_ir.py)).
* **Implicit loop-invariant motion on Pallas**: the kernel evaluates the
  cell program under `vmap` over lanes, so global, policy, time and
  policy-time subexpressions stay scalars per program and step; only
  duration-dependent values are evaluated per lane.
* **Compiled plans** reuse one executable across fixed-shape batches
  (C10).

### 2.2 Implemented but not exercised by default or by the benchmarks

* `prepare=True` is opt-in. Without it, Pallas rejects table lookups
  (`jnp.interp` lowers to `scan`), so realistic table-based models run on
  Pallas only when the user asks for preparation.
* **Exposure projection** ([`_projection`](../../src/jact/_projection.py))
  is a private hook of the Pallas solver, off by default, and has no JAX
  counterpart.
* **The logical cost model** (`_physical.solve_costs`,
  `local_placements`) and the private step evaluator, which can recompute
  or cut an expression in all eight classes, drive benchmark adapters and
  one policy cut (`policy_cut`). Production placement uses the heuristic.
* **Duration-limited rings** (`probability_duration_limit` and the
  intensity and payment limits) exist as user options with approximation
  semantics. Nothing derives an exact limit.
* **The largest regional threshold** of every duration-dependent value is
  a proven saturation point (constant beyond it), but storage never uses
  it. Fitted trees on duration are exactly this case.
* **JAX progressive (growing) duration windows** are reachable only through
  placement trials, and are restricted to marginal outputs without limits
  or events.

### 2.3 Restricted by placement heuristics or execution contracts

* **Heaviness.** `_physical.place` cuts time-, duration- or
  policy-time-dependent values only when they contain a call, contraction,
  loop or lookup. Arithmetic chains, however long or transcendental, stay
  in the loop. Final outputs are candidates only when global, or heavy
  lookups.
* **Projection eligibility**: no clock-reading rates or component weights,
  one shared terminal view weight, Pallas only, explicit permission.
* **Pallas callback contract**: no `scan` or `while` inside the kernel,
  a 4,096-operation tracing budget, and scalar prepared operands only.
* **Pointwise eligibility**: a callback must read named inputs. A closure
  default (`lambda t, d, *, age, i=i: ...`) is read as an input `i`, which
  makes the callback ineligible for preparation. The kernel-limit rings
  were written this way; real models may be too.
* **Window storage** under minimum-duration occupancy exists on JAX only.

### 2.4 Not implemented

* **Saturation analysis**: proving that a value is constant beyond (or
  below) a point of an axis through `min`, `max`, `clip`, guarded selection
  (`where(d > c, k, f(d))`) and clamped lookups, and deriving from it the
  minimal exact duration domain of each state.
* **Separable factorization**: distributing constants over sums,
  splitting `exp` of a sum by dependency class (under bounds), and
  canonical ordering of commutative operands so that equivalent
  expressions intern. Today a policy-time factor such as
  `exp(0.085 (age + t - 20))` is one policy-time value. Split, it is one
  value per policy times one per step.
* **Contraction planning for outputs**: treating occupancy, payments,
  exposure and counts as sums over states, cells and steps of products of
  factors with known dependency classes, and choosing the summation order
  by cost. Exposure projection and payment cores are two hand-built
  instances.
* **A work-based physical cost model** across backends, which weighs
  operations by kind, counts evaluations from the evaluation domains,
  includes prepared bytes (exact-point tables) and compilation time, and
  is calibrated by measurement.
* **Reuse of prepared values across batches**: policy-independent tables
  (time, duration, region and global values) are recomputed on every
  call.

## 3. Prioritized roadmap

Each item is a general capability. The *logical* part (analysis and
rewrites) is backend-independent; the *physical* part decides per backend.
Every item reports warm throughput, compilation time, preparation cost,
peak memory, numerical accuracy, reuse across batches and parameter
updates, and the number of evaluations it eliminates (section 4).

### P1. Exact minimal evaluation domains (highest priority)

**Capability.** For each value, compute where along each axis it is
provably constant, by abstract interpretation over the joint program:
regional thresholds (already available), `min`/`max`/`clip` with
axis-independent bounds, guarded selections whose guarded branch is
constant, and composition (an operation of values that are all constant
beyond their points is constant beyond the largest). For each state,
combine the saturation points of everything evaluated on its grid
(intensities, payments, duration events, weights) and of the requests
that read its cells. If the combined point lies inside the horizon,
plan the state as an exact ring with a tail at that point; if it is
zero, the state is duration-uniform (already handled).

**Why first.** It removes the dominant cost category (cells × steps) and
needs no new execution machinery: both engines already run rings with a
tail. Measured upper bound on income protection: 20% on Pallas and 46% on
JAX for a 10-year saturation point over 30 years. The saving grows with
the horizon and with shorter select periods.

**Logical/physical split.** The saturation point is a logical fact. The
choice of ring width and tail per state is storage planning, shared by all
backends.

**First steps.**
1. Extend `_analysis` with a per-axis saturation lattice (constant beyond
   a point, unknown) beside `regions`, with tests on all eight dependency
   classes, nested calls and guarded selections.
2. Derive each state's exact domain in `_physical.storage`, behind an
   opt-in flag, and verify against the full grid in float64 to rounding.
3. Validate on: income protection with a capped loading; interpolated
   tables, whose lowering clamps at the last knot (requires seeing through
   the lowering of `jnp.interp`, or analyzing it as a lookup with a known
   constant extension); fitted trees on duration (regional, already
   provable); synthetic `min`/`clip`/`where` programs; and negative cases
   (`exp(-c d)`, joint networks of duration) that must keep the grid.

**Gate.** Identical results to rounding on every validation case (float64
≤ 1e-14 relative), no change where nothing saturates, and a measured
gain on at least two realistic workloads.

### P2. A work-based physical cost model

**Capability.** Replace the heaviness heuristic with estimated costs per
candidate and backend: evaluation counts per dependency class from the
evaluation domains (including exact-point tables, policies × steps),
operation weights by kind (transcendental, arithmetic, lookup), prepared
and scratch bytes, and compilation time. Use it for preparation, for P1's
ring choice when saturation lies near the horizon, and for P4's
contraction order. `solve_costs` and `local_placements` are the starting
point.

**Why second.** The duration-table experiment shows that the right
decision depends on costs that the heuristic cannot see. The gain was
small, and scratch grew 2.6× through exact-point tables. Every later
item produces candidates that need such decisions.

**First steps.** Calibrate operation and memory weights by ablation on
both engines (as the duration ceiling did for one category), then check
that the model ranks the measured variants of the experiments in the
right order before it makes any production decision.

### P3. Separable factorization and canonicalization

**Capability.** Under the floating-point policy and static bounds:
distribute constant factors over sums, split `exp(a + b)` into
`exp(a) · exp(b)` when `a` and `b` have different dependency classes,
and order commutative operands canonically before interning. The result
exposes rank-one structure `f(policy, time) · g(duration)` and splits
policy-time values into policy and time factors.

**Why.** It turns one policy-time evaluation per policy and step into one
per policy plus one per step. It lets P1 see saturation in the duration
factor alone, and lets P4 move time factors outside sums over cells. The
income protection model contains several such values (Gompertz mortality,
the age effect on recovery, salary escalation).

**First steps.** Measure the manual ceiling first: rewrite income
protection's policy-time exponentials by hand, compare against the written
form on both engines, and count eliminated evaluations. Then implement
the rules in `_rewrite`, with exactness tests and bounds.

### P4. Contraction planning for outputs

**Capability.** Represent each requested output as a sum over states,
duration cells and steps of a product of the probability mass and factors
with known dependency classes. Choose the summation order by cost, for
example accumulating mass over steps before applying a duration factor.
Exposure projection is the case "rate depends on duration only". With P3,
a separable time factor joins the view weight. Payment cores are shared
factors of the same sums. Extend projection to the JAX engine, to
several weights and to streamed views as segmented sums.

**Why fourth.** The measured ceiling on a realistic model is the
payments' share (about 15%), but the capability removes rate evaluation
from the loop entirely where it applies: 1.8× on Pallas at four states
with 72 lumps and 6.3× at two states with 72 components (the
[projection](../measurements/kernel_limits/projection.md) and
[projection cost](../measurements/kernel_limits/projection-cost.md)
reports).
It also replaces two special mechanisms with one principle. Do not let
extreme component counts set its priority.

### P5. Reuse across batches and repeated solves

**Capability.** Cache prepared values that do not depend on policies
(time, duration, region and global tables), keyed on the identity of the
parameters and the grid, inside compiled plans. Policy-dependent values
stay per batch.

**First step.** Measure the preparation share of a solve. It is not yet
measured separately: preparation cut the income protection JAX solve by
21% overall, but its own cost is unknown. Pursue caching only if
policy-independent preparation is a material share for repeated solves.

### P6. Eligibility and contract gaps (enablers)

* Treat closure defaults and other Python constants as constants, not
  inputs, so that such callbacks are eligible for analysis and
  preparation.
* On Pallas, prepare lookups the kernel cannot execute automatically,
  instead of rejecting the model when `prepare=False`.
* Give window storage a Pallas counterpart only if P1's measurements show
  it pays (the earlier probe found 9% at most).

### Not prioritized

* Tabulating duration-only subexpressions as a stand-alone placement
  change (at most 4% measured; reconsider under P2).
* Further tuning of the Triton kernel. The Triton backend of Pallas is
  deprecated in favour of Mosaic GPU, which requires Hopper or newer. A
  Mosaic port waits for that hardware and gains from every logical item
  above.
* Policy deduplication and model-point compression, unless a workload
  with exact duplicates appears.

## 4. Measurement protocol

For every proposed optimization, report against the same query with the
capability disabled, paired in one process:

| Metric | How |
| --- | --- |
| Warm throughput | Median and range of interleaved samples, policies per second |
| Compilation time | Fresh compilation without the persistent cache |
| Preparation cost | Time and bytes of prepared values, separately where possible |
| Peak memory | Compiler scratch (`memory_analysis`) and prepared bytes |
| Numerical accuracy | Against the unoptimized solve, in float32 and float64 |
| Reuse | Same executable with changed operands and parameters (`updated_args`) |
| Evaluations eliminated | Counted from the evaluation domains and the cost model |

Workloads: income protection, the disability benchmark with interpolated
tables, fitted trees, the nine-state care model, and synthetic stress
tests for each dependency class and for genuinely inseparable functions.
Component-count stress tests (64–128 rates) inform the cost model but do
not set priorities. Before implementing a capability, measure its
manual ceiling (as the exact-domain experiment did) so that the gate
compares the compiler with the best hand-written formulation.

## 5. Order of work

1. P1 analysis and exact rings, with the float64 gate (largest measured
   gain, no new execution machinery).
2. P3's manual ceiling on income protection, then the rewrite rules.
3. P2 calibration, then replacing the heaviness rule.
4. P4 on top of P3 and P2.
5. P5 after measuring the preparation share; P6 as each item needs it.
