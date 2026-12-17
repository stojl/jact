# Agent Guidance

This file provides guidance to coding agents when working with code in this repository.

## Commands

```bash
pip install -e ".[dev]"           # install with dev deps (pyright, ruff, pytest)
pyright                           # type check (uses pyproject include = src/jact, tests)
ruff check src tests              # lint (imports, style, unused code)
pytest                            # run all tests
pytest tests/test_state_space.py  # run one file
pytest -k test_reachable_from     # run tests matching a name
pytest -x                         # stop on first failure
```

**Quality checks:**
- **pyright** (standard mode) checks public and internal type consistency
- **ruff** enforces import order, detects unused code, and flags common errors
- Before committing, run `pyright`, `ruff check src tests`, and `pytest`

## Architecture

`jact` computes transition probabilities for semi-Markov multi-state models with
duration-dependent intensities and can evaluate cashflows in the same fused JAX
solve.

Read `docs/api_spec.md` as the public contract. It is the only normative API
specification in the repo.

- `StateSpace` is topology only. It validates state names and transitions and
  provides `build()`, `cashflows()`, and `initial_*()` helpers.
- `Model` binds intensities to transitions via `transitions`, `exits`, and
  `groups`. Every declared transition must be covered exactly once.
- `InitialDistribution` encodes the joint `(state, duration)` distribution at
  `t = 0`. The declared initial-state set is structural and part of the JIT
  boundary.
- `solve()` reduces to the reachable subgraph, advances one `StateCarry` per
  reachable state with midpoint quadrature, and can emit probability output and
  cashflows together.
- `solve()` returns a `ModelResult` dataclass with attribute access
  (`result.states`, `result.probability`, `result.cashflows`). It is registered
  as a JAX PyTree, with `states` as static aux data.
- Cashflows are declared from a `StateSpace` and aggregated per solve through
  `cashflow_views`. Streamed cashflows use interval accumulation; probability
  output uses snapshot semantics.

## Conventions

- Keep `docs/api_spec.md` aligned with the implementation and tests whenever
  the public surface changes.
- `archive/original_prototype/` and `notes/` are background material, not API.
- Time is the leading axis of every probability leaf and every streamed
  cashflow leaf. Terminal cashflow leaves drop the time axis entirely.
- `probability=None` sets `result.probability` to `None`; `cashflows=None`
  sets `result.cashflows` to `None`.
- The `probability` kwarg accepts a `jact.probability.*` output type
  (`StateProbability`, `DensityProbability`, `Density`, `PointMass`,
  `MarginalComponents`, `Tail`, `Full`), a custom callable
  `(state) -> PyTree`, or `None`. Strings are rejected.
- Public types live under five submodules: `jact.cashflows` (declarations
  and views), `jact.probability` (output reducers), `jact.queries`
  (occupancy, payment and measure queries and `QueryResult`), `jact.typing`
  (callable protocols), and `jact.wrappers` (fitted-model intensity
  helpers). The top level only exposes `StateSpace`, `Model`,
  `InitialDistribution`, `ModelResult`, `solve`, `query`, and the
  submodules. There are no flat aliases. `jact.experimental` re-exports the
  query types as the same objects.
- If `cashflows` is supplied and `cashflow_views` is omitted or `None`, the
  solver defaults to `{"raw": jact.cashflows.Raw()}`. `cashflow_views={}`
  is allowed and returns an empty mapping.
- Cashflow view weights are plain user-supplied scalars or callables evaluated
  at the inner-step midpoint for rates and lumps and the left endpoint for
  scheduled and duration events. Discount construction belongs in caller code.
- Reserved covariate names `initial` and `initial_duration` are rejected, as
  are legacy kwargs `callback` and `freeze_initial`.
- `jact.probability.StateProbability()` is the default probability reducer
  and the canonical compact output for actuarial work (continuous density
  marginalized over duration plus point-mass occupancy, summed per state).
  Pick `probability` and `record_every` before scaling batch size.
- `archive/original_prototype/prototype_8.py` is historical reference code for
  solver behavior, not public API.
- Python >= 3.10 is required.
