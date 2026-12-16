from __future__ import annotations

import os

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def pytest_addoption(parser):
    parser.addoption(
        "--require-cuda",
        action="store_true",
        help="Require a CUDA device and successful native Pallas conformance tests.",
    )
    parser.addoption(
        "--compile-cache",
        metavar="DIR",
        help="Persist XLA executables in DIR so reruns skip unchanged compilations "
        "(write --compile-cache=DIR: a separate existing DIR reads as a test path).",
    )


# The fast edit loop is ``pytest -n auto -m "not slow"``. For each module, ``SLOW``
# lists costly tests with the parametrization ids that stay in the fast loop; every
# other case of those tests is marked ``slow`` (``None``: the whole module). Slow
# cases are long workloads, reverse-mode compilations and repeated parametrizations;
# the full lists (no ``-m``) run them all. Durations: ``pytest --durations=0``.
SLOW: dict[str, dict[str, tuple[str, ...]] | None] = {
    "test_pointwise_equivalence.py": None,
    "test_pointwise_compiler.py": {
        "test_shared_gradients": (),
        "test_cutoffs_and_changed_tables": ("limits1-jax",),
        "test_distinct_sources_shared_grid_and_payment": (),
    },
    "test_pointwise_contract.py": {
        "test_gradients_match_array_aware": (),
        "test_pointwise_matches_array_aware": ("default",),
        "test_pointwise_matches_array_aware_in_float64": (),
        "test_vmap_over_scenarios": (),
    },
    "test_pallas_preparation.py": {
        "test_scalar_and_prepared_valuation_gradients": (),
    },
    "test_queries.py": {
        "test_occupancy_schedule_gradient": (),
        "test_gradient": ("4",),
    },
    "test_public_queries.py": {
        "test_checkpoint_interval_keeps_gradients": (),
        "test_output_bytes_match_requirements_without_dense_history": ("everything",),
    },
    "test_scaled_cashflows.py": {
        "test_scaled_matches_unfactored_for_all_kinds_and_views": (),
    },
    "test_pallas.py": {
        "test_stages_and_waiting_boundaries": ("jax-65-5",),
        "test_stream_intervals": ("jax-12",),
        "test_mixed_cashflow_views": ("jax-probability1",),
        "test_all_kinds_at_stage_boundary": ("jax-None",),
        "test_per_policy_starts_in_author_order": ("jax-True-declared1",),
        "test_sparse_models_with_nonunit_mass": ("jax-91",),
        "test_illness_death_discontinuous_clock_and_points": ("jax",),
        "test_seeded_dense_cycle": ("jax",),
    },
    "test_duration_limits.py": {
        "test_function_limits_match_clamped_reference": ("None-None", "0.6-1.0"),
        "test_composition_reference_on_same_compressed_grid": ("0.2-0.4-0.8",),
        "test_compression_conserves_mass_and_keeps_fixed_tail": ("0.6-3",),
        "test_full_width_probability_limit_keeps_all_density_in_regular_cells": (
            "3-2-2.9",
        ),
        "test_duration_events_only_retained_cells_and_true_initial_points": ("0.75",),
        "test_padded_multi_device_batch_matches_single_device": (),
        "test_compression_preserves_constant_tail_cashflows": ("0.2",),
        "test_traced_duration_target_outer_jit_gradients_and_recording": (),
    },
    "test_pallas_valuation.py": {
        "test_annual_valuation": ("compressed-jax-Full",),
        "test_output_defaults_and_disabled": (),
        "test_private_queries": ("compressed-jax",),
    },
    "test_uniform_duration_states.py": {
        "test_uniform_states_agree_with_full_grid": ("8.0-payment",),
        "test_explicit_duration_broadcasts_share_compact_path": (),
        "test_uniform_states_support_reverse_mode": (),
    },
    "test_absorbing_states.py": {
        "test_absorbing_marginals_match_full_grid": ("1.0",),
        "test_absorbing_occupancy_agrees_with_full_grid_under_reverse_mode": (),
    },
    "test_initial_mass.py": {
        "test_initial_mass_derivatives_match_survival_and_cashflows": ("True-0.3",),
    },
    "test_compiled_plan.py": {
        "test_batches_match_one_solve": ("11",),
    },
    "test_derived.py": {
        "test_compiled_duration_grid_transform_is_outside_scan": (),
        "test_pytree_inputs_and_derived_fields_match_flat_inputs_under_jit": (),
        "test_derived_fields_on_two_cpu_devices": (),
        "test_registered_pytree_input_with_scalar_leaf_shards_across_devices": (),
    },
    "test_empty_density_states.py": {
        "test_no_incoming_state_matches_full_grid_with_cashflows": ("1.0",),
    },
    "test_execution_plan.py": {
        "test_dispatch_under_transformations": ("jax",),
        "test_scan_variants_keep_logical_grid": ("True-True",),
        "test_locality_is_a_promise_not_an_output_shape": ("1",),
    },
}


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    seen: dict[tuple[str, str], set[str]] = {}
    for item in items:
        module = item.path.name
        if module not in SLOW:
            continue
        tests = SLOW[module]
        name, _, param = item.nodeid.split("::", 1)[1].partition("[")
        param = param.removesuffix("]")
        if tests is None:
            item.add_marker(pytest.mark.slow)
        elif name in tests:
            seen.setdefault((module, name), set()).add(param)
            if param not in tests[name]:
                item.add_marker(pytest.mark.slow)
    # A renamed test or parametrization must not drop out of the table silently.
    if any("::" in arg for arg in config.args):
        return
    modules = {item.path.name for item in items}
    for module, tests in SLOW.items():
        for name, kept in (tests or {}).items() if module in modules else ():
            missing = set(kept) - seen.get((module, name), set())
            if (module, name) not in seen or missing:
                raise pytest.UsageError(
                    f"tests/conftest.py SLOW matches nothing: {module}::{name} "
                    f"{sorted(missing)}"
                )


def pytest_configure(config):
    config.addinivalue_line("markers", "native_pallas: executes a Triton GPU solve")
    config.addinivalue_line("markers", "slow: excluded from the fast edit loop")
    if cache := config.getoption("--compile-cache"):
        import jax

        jax.config.update("jax_compilation_cache_dir", cache)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    if config.getoption("--require-cuda"):
        import jax

        devices = jax.local_devices()
        if (
            not devices
            or devices[0].platform != "gpu"
            or "cuda" not in devices[0].client.platform_version.lower()
        ):
            raise pytest.UsageError("--require-cuda requires a default CUDA GPU")


def pytest_collection_finish(session):
    if session.config.getoption("--require-cuda") and not any(
        item.get_closest_marker("native_pallas") for item in session.items
    ):
        raise pytest.UsageError("--require-cuda selected no native Pallas tests")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if (
        item.config.getoption("--require-cuda")
        and item.get_closest_marker("native_pallas")
        and report.skipped
    ):
        report.outcome = "failed"
        report.longrepr = f"Required native Pallas test skipped: {item.nodeid}"
