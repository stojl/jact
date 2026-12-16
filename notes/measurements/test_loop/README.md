# Fast test loop (A1, M0.1)

Measured on 16 December 2026 at `dc29d92` on the development host (8 CPU
cores, RTX A4000) with JAX 0.7.2 and the pinned packages,
`JAX_PLATFORMS=cpu`. Raw per-test durations of the full CPU suite are in
[durations-dc29d92.txt](durations-dc29d92.txt) (`pytest -n 4 --durations=0`;
entries under 5 ms omitted).

## Where the time goes

The full CPU suite collects 785 tests (616 run, 169 need CUDA) and took
134 s on four workers, or 455 s summed over tests. The ten largest files:

| File | Seconds |
| --- | ---: |
| test_pointwise_equivalence.py | 77.3 |
| test_pointwise_compiler.py | 76.9 |
| test_duration_limits.py | 43.0 |
| test_pallas.py | 42.8 |
| test_pointwise_contract.py | 28.8 |
| test_scaled_cashflows.py | 20.2 |
| test_solver.py | 19.9 |
| test_pallas_valuation.py | 18.3 |
| test_uniform_duration_states.py | 14.8 |
| test_public_queries.py | 13.6 |

Reverse-mode tests dominate: the four `test_shared_gradients` cases took
63.5 s and the disability gradients 26.0 s. A profile of three typical
tests (6.1 s) attributed 2.3 s to XLA compilation (78 programs), 1.9 s to
tracing and 1.5 s to lowering; execution was a small remainder. Shortening
horizons therefore buys little: most tests already use one to five years,
and the 30-year tests are those built on the benchmark workloads, whose
360-step schedules are fixed. Turning off XLA backend optimization saved
about 10% and changed numerics enough to fail a test, so it is not used.

## The fast loop

`tests/conftest.py` holds one table, `SLOW`, naming each costly module or
test and the parametrization ids that stay fast; every other case is
marked `slow`. A renamed test or id that no longer matches is a collection
error when whole files are collected. `--compile-cache=DIR` stores XLA
executables in DIR (keyed by program, options and JAX version) so a rerun
compiles only what changed.

| Command | Tests | Wall |
| --- | ---: | ---: |
| `pytest -n 4` (full CPU suite) | 616 | 134 s |
| `pytest -n 4 -m "not slow"` | 430 | 32 s |
| `pytest -n auto -m "not slow"` (8 workers) | 430 | 23–25 s |
| same, rerun with `--compile-cache=DIR` | 430 | 10.5 s |

After the A2–B5 tests were added the same day, the fast subset ran 473
tests in 26.6 s cold and 11.7 s with the cache.

Four workers already occupy all eight cores, because XLA compiles and
executes on several threads, so trimming further barely moved the
four-worker time. The full lists, the GPU lists, the 864 schemas and the
sharding command are unchanged and still run every case.

## Coverage of the slow cases

Each slow case either keeps a sibling parametrization in the fast loop or
is covered there by another test of the same feature:

| Slow | Fast coverage kept |
| --- | --- |
| Pointwise workload equivalence (`test_pointwise_equivalence.py`) | `test_pointwise_matches_array_aware[default]`; the income protection model in `test_compiled_plan.py` |
| Gradients through workloads, prepared rates, checkpoints, occupancy schedules, duration targets, uniform and absorbing states | `test_queries.py::test_gradient[4]`, `test_jit_and_gradients_match_unfactored_payments`, `test_initial_mass_derivatives…[True-0.3]`, `test_derived_fields_support_jit_and_grad`, solver autodiff tests |
| Float64 pointwise equivalence | GPU float64 list |
| Multi-device subprocess tests (`test_derived.py`, `test_duration_limits.py`) | the sharding command and GPU lists only |
| Repeated stage, interval, view, start and limit parametrizations (`test_pallas.py`, `test_duration_limits.py`, `test_pallas_valuation.py`, `test_absorbing_states.py`, `test_empty_density_states.py`, `test_uniform_duration_states.py`, `test_execution_plan.py`, `test_compiled_plan.py`, `test_public_queries.py`) | one or two ids per test, listed in `SLOW` |
| Scaled cashflows across all kinds and views | `test_jit_and_gradients_match_unfactored_payments` |
| Compiled grid transform outside the scan (HLO check) | `test_hoisted_grid_fields_match_inline_point_and_payment_contexts` (values only) |
| `compile_rates` with distinct sources on a shared grid | `test_grouped_fitted_model[jax]`, `test_cutoffs_and_changed_tables[limits1-jax]` |
| Explicit duration broadcasts on the compact path | `test_uniform_states_agree_with_full_grid[8.0-payment]` |

`test_compiled_plan.py` now builds its income protection setup once per
module, so equal reference solves compile once.
