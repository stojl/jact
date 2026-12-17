# Q7 query promotion: proposal and syntax review

**17 December 2026 · Decided and implemented**

Q0–Q6 of the [query migration roadmap](jact_query_migration_roadmap.md)
meet their exit gates. Q7 promotes the query interface out of
`jact.experimental` once the public syntax is reviewed. This note proposes
what moves, reviews the syntax, and lists the decisions needed. Legacy
`probability` and `cashflow_views` keep working, with no deprecation
warnings in this step. Deprecation and the release interval remain
separate decisions.

## 1. What moves and what stays

| Moves to the stable surface | Stays in `jact.experimental` |
| --- | --- |
| `Occupancy`, `Payments`, `Exposure`, `TransitionCount` | `pointwise`, `Shared`, `InputSchema`, `InputSpec` |
| `QueryResult`, `QueryCoordinates` | `pointwise_solver`, `PointwiseSolver` (engine selection, `prepare`, Pallas) |
| A query entry point on the JAX reference (section 2) | `compile_plan`, `CompiledPlan`, `PortfolioResult`, `stream` |
| `checkpoint_every` on queries | `explain`, `explain_query`, `Decision`, tuning |

Queries need nothing from the experimental layer to run on the JAX
reference. Array-aware callables work, and pointwise callables keep
working through the experimental marker. The experimental names stay
as aliases of the same objects (`jact.experimental.Occupancy is
jact.queries.Occupancy`), so no existing code breaks.

## 2. Entry point

Today a query needs `pointwise_solver(model, engine="jax").query(...)`.
The stable surface has `Model.solve(...)` and `jact.solve(model, ...)`.

- **A. `Model.query(...)` and `jact.query(model, ...)` (recommended).**
  These mirror `solve`. They take the solve arguments except `probability`
  and `cashflow_views`, plus `occupancy`, `payments`, `measures` and
  `checkpoint_every`, and return a `QueryResult`. The top level gains one
  function and one submodule, `jact.queries`. CLAUDE.md's list of
  top-level names changes accordingly.
- **B. `Model.query` only.** Smaller, but asymmetric with `solve`.

## 3. Syntax review

Each finding has a recommendation. Promotion is the cheapest moment to
rename, because only experimental users are affected.

**R1. Units.** `minimum_duration` is in time units. `every` and
`checkpoint_every` are in solver steps, like `record_every`.
Recommendation: keep both. Steps match `record_every` and the stable
`solve`. Durations match duration limits and duration events. The
specification already states each unit.

**R2. The cells part is named `density`.** `Occupancy(part="density")`
returns regular cells. However, `DensityProbability` returns the
continuous marginal, which is `part="continuous"`, and
`MarginalComponents` uses the key `"density"` for that marginal.
Recommendation: rename the part to `"cells"` before promotion. The
built-in layouts keep their legacy keys, because those are result keys,
not part names.

**R3. Measure weights mix a sentinel and callables.** `weight` is
`"duration"` or a payment callable. Recommendation: keep it. It is
concise, it is validated with a clear error, and `"duration"` cannot be
mistaken for a callable.

**R4. Occupancy result shape follows the request form.** A single
`Occupancy` gives one array and a mapping gives a mapping, as in the
legacy reducers. Recommendation: keep it.

**R5. Composition uses methods.** `combine(left, "+", right)`, `ratio(...,
zero=...)` and policy reductions are `QueryResult` methods, not operators
or IR nodes. Recommendation: keep them. They require explicit zero
handling and aligned coordinates, which plain operators cannot enforce.

**R6. Module name.** Recommendation: `jact.queries`, plural like
`jact.cashflows`. It reads naturally as `jact.queries.Occupancy()`.

## 4. Steps

1. Move the query classes and `QueryResult` from `experimental.py` into
   `jact/queries.py`, and re-export them from `jact.experimental`.
2. Add `Model.query` and `jact.query` on the JAX reference. Share the
   binding path that `PointwiseSolver.query` uses, so one binder remains.
3. Apply R2 if accepted, with the old part name rejected and a clear error.
4. Move the Queries section of the specification out of the experimental
   chapter, and make query examples primary in the documentation (Q7
   item 2). Update CLAUDE.md's top-level list.
5. Add tests: alias identity, and `Model.query` equal to
   `pointwise_solver(engine="jax").query` for every row of the
   legacy-to-query table. Extend `tests/typing_consumer.py`.

## 5. Decisions

Accepted on 17 December and implemented: entry point A (`Model.query` and
`jact.query`), R2 (the cells part is `"cells"`, and `"density"` is rejected
with a message naming the new part) and R6 (`jact.queries`). R1, R3, R4
and R5 keep the current syntax. Tests check alias identity, and that
`Model.query` and `jact.query` equal the experimental JAX query bit for
bit on every row of the legacy-to-query table. The README runs a query
example that matches its legacy present value exactly. The specification
now has a top-level Queries chapter. The notebooks, README, release notes
and shipped agent skill use queries.
