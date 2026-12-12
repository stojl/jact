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


def pytest_configure(config):
    config.addinivalue_line("markers", "native_pallas: executes a Triton GPU solve")
    if config.getoption("--require-cuda"):
        import jax

        devices = jax.local_devices()
        if (
            len(devices) != 1
            or devices[0].platform != "gpu"
            or "cuda" not in devices[0].client.platform_version.lower()
        ):
            raise pytest.UsageError("--require-cuda requires a single default CUDA GPU")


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
