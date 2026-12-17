# Q3 payment definitions: gap analysis and proposal

**17 December 2026 · Decided and implemented**

Q3 of the [query migration roadmap](jact_query_migration_roadmap.md#q3--unify-payment-definitions-and-contribution-planning)
asks for one payment-definition layer, separate from requested
calculations. This note checks each Q3 item against the code at
`79701f7` plus the working tree. It finds that the existing
`CashflowDeclaration` already is that layer in most respects. It proposes
four small changes and no new container.

## 1. What exists

A declaration is built with
`state_space.cashflows(components, derived=None, *, cores=None)`
([`cashflows.py`](../../src/jact/cashflows.py)). It holds named components
of four typed kinds: `StateRate`, `TransitionLump`, `ScheduledEvent` and
`DurationEvent`. Each maps states or transitions to payment functions.
`Scaled(core, weight=...)` references a named core, and equal references
share one integration task. Validation runs at construction and is
structural: names, callables, states and transitions of the declaring
state space, and matching duration-event keys. Binding resolves states and
edges by name ([`_prepare_cashflow_components`](../../src/jact/_planning.py)).

Queries consume a declaration unchanged. `Payments` selects, filters,
groups and weights its components. `Exposure` and `TransitionCount` bind
unit components in a separate namespace and never enter payment totals.

| Q3 item | Status | Evidence |
| --- | --- | --- |
| Single named container reusing the primitives | Met by `CashflowDeclaration` | Typed components, shared cores, derived fields |
| Lower legacy declarations into the same representation | Met: there is one representation | Views and queries bind through `_planning.bind_outputs` |
| Reuse across models with compatible topology | **Partial**: only the identical `StateSpace` object | `prepare_solve` requires `cashflows.state_space is model.state_space` |
| Monetary contributions separate from counts and exposure | Met | Measures use their own unit tasks ([test](../../tests/test_public_queries.py)) |
| Shared contribution producers, no dense records | Met | Tasks per core and attachment. `Decision.outputs` reports sharing |
| Validate all declarations, even pruned ones | **Partial**: structure only | Pruned payment functions are never traced |
| Preserve attribution, waiting periods and clocks | Met | Closed-form and legacy-parity tests on both engines |
| Named definitions and ad hoc weighted exposure or counts | **Partial**: weights are unit or duration only | `Exposure(weight="duration")` |

## 2. Gaps and options

### G1. Reuse across models with equal topology

Two models built separately with the same states and transitions cannot
share a declaration:

```python
a = jact.Model(states=("h", "d"), transitions={("h", "d"): rate_a})
b = jact.Model(states=("h", "d"), transitions={("h", "d"): rate_b})
decl = a.state_space.cashflows({...})
b.solve(..., cashflows=decl)  # ValueError: must be declared from model.state_space
```

The workaround is `Model(state_space=shared, ...)`. This is awkward when
models come from different fitting code.

- **A. Keep identity.** Document the shared `state_space` pattern.
- **B. Accept equal topology (recommended).** Accept a declaration whose
  state space has the same states in the same order and the same
  transitions. Binding already works by name, and validation already
  checked every state and edge against an equal topology. Keep identity
  as the fast path. Reject differing topologies with a message naming
  the first difference. `StateSpace.__eq__` stays unchanged, because
  it keys JIT caches.

### G2. Naming

The definition layer is `jact.cashflows`, `CashflowDeclaration` and the
`cashflows=` argument. The query that reads it is `Payments`. The roadmap
left the definition name open to avoid colliding with `Payments`.

- **A. Keep the names (recommended).** "Cashflows" names the definitions
  and "payments" names the query over them. That already reads correctly:
  `Payments(components=("benefit",))` selects declared cashflow
  components. Renaming would break every existing user and gain nothing
  structural.
- **B. Rename to a payment-definition name** (for example
  `PaymentModel`) with a compatibility alias. This needs a release
  decision and a deprecation interval.

### G3. Ad hoc weighted exposure and transition counts

An inline benefit such as "1,000 per year while disabled" currently needs
a declared `StateRate`. Measures accept only a unit weight or
`weight="duration"`.

- **A. Keep declarations for anything weighted.**
- **B. Allow a payment-shaped callable as a measure weight
  (recommended).** `Exposure(state, weight=fn)` and
  `TransitionCount(edge, weight=fn)` would lower to the same unit-namespace
  `StateRate` or `TransitionLump` with `fn` as its core. They stay
  measures, so they never enter payment totals, and they use the same
  clocks as declared payments. `"duration"` remains as shorthand.
  Equivalence with a declared component is testable row by row, like
  the legacy mapping table.

### G4. Validation of pruned components

Output-driven pruning deliberately never traces unused payment functions
(C8), so a payment function that fails on its inputs is reported only
when a query first selects it. Structural errors are always reported.

- **A. Keep lazy tracing.** Document that numerical validation follows
  selection.
- **B. Validate once at plan time (recommended).** In `compile_plan`,
  trace every declared payment function once with abstract inputs from
  the `InputSchema` (`jax.eval_shape`), and report failures as
  validation errors before the first batch. Per-solve calls keep lazy
  tracing, so pruning still removes the cost. `pointwise_solver` could
  offer the same check as an explicit method.

## 3. Steps

1. G1-B: topology compatibility in `prepare_solve`, with tests for an
   equal topology (accepted, same values as a shared state space), a
   different state order and a missing edge (both rejected).
2. G3-B: callable measure weights, with a table test against declared
   `StateRate` and `TransitionLump` components on JAX and forced Pallas,
   including gradients and exact points.
3. G4-B: plan-time validation in `compile_plan`, with a test where an
   unselected payment fails at compile time.
4. Update the specification and tick the Q3 items. The Q3 exit gate is
   met when the income protection, disability and event-payment
   workloads keep their values and gradients. That holds while the
   container is unchanged.

G2-A changes nothing. G2-B would follow Q7's deprecation policy.

## 4. Decisions

All four recommendations were accepted on 17 December and implemented.

| Gap | Decision | Implementation |
| --- | --- | --- |
| G1 | Equal topology | `_check_topology` in [`_planning.py`](../../src/jact/_planning.py) accepts equal states in the same order and equal transitions; [test](../../tests/test_cashflows.py) |
| G2 | Keep the `cashflows` names | No change |
| G3 | Callable measure weights | `ExposureMeasure.weight` and `CountMeasure.weight` in the IR; [test](../../tests/test_public_queries.py) on JAX and forced Pallas with gradients |
| G4 | Validate at `compile_plan` | One abstract trace of every declared payment in [`_compiled.py`](../../src/jact/_compiled.py); [test](../../tests/test_compiled_plan.py) |
