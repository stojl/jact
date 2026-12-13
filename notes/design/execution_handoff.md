# Jact GPU handoff

For current coverage, test commands and measurements, see the
[forward execution report](../reflections/forward_execution.md).
The following describes the earlier portability milestone.

**Status** — The [portability report](../reflections/gpu_portability.md)
records the two-stack A4000 results and current reproduction commands.
The instructions below describe the starting point.

**Start with [roadmap A1–A4](execution_roadmap.md#1-portability-and-a-shared-test-suite).**
Run the existing forward solver on a second JAX/CUDA stack and prove that
Pallas executed. Leave multicore CPU work for later.

The GPU implementation, tests, measurements and roadmap are uncommitted on
top of `6e6a55b`. Check `git status --short` and preserve the untracked files.
Read the [API contract](../../docs/api_spec.md#experimental-pointwise-gpu-solver)
and [benchmark results](../reflections/generated_gpu_solver.md).

## Reproduce the baseline

Run from the repository root. This host has an RTX A4000 and a temporary
Python 3.12 environment with JAX/jaxlib 0.4.38 and CUDA 12. The system Python
has mismatched JAX packages. If the temporary environment is gone, recreate
the matching stack in isolation.

```bash
export PYTHONPATH="$PWD/src" JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=0
/tmp/jact-cuda/bin/python -m pytest -q tests/test_pallas.py tests/test_execution_plan.py
/tmp/jact-cuda/bin/python benchmarks/benchmark_gpu.py --batches 8192 --variants pallas
```

The previous run passed 34 tests, including 23 GPU tests. Check the skip
count. Before the port, the GPU suite skipped every JAX version except 0.4.38.

## First change

1. Make GPU test selection independent of the exact version pin. On a
   designated GPU job, fail if the expected CUDA device or native tests are missing.
2. Isolate version checks in `src/jact/experimental.py`, Triton and trace APIs
   in `_pallas.py`, and Jaxpr differences in `_gpu_callbacks.py` behind a
   private compatibility adapter. Use a separate environment for the new stack.
3. Force `engine="pallas"` on both stacks. Compare every result leaf against
   `model.solve` for probability, combined and terminal workloads. Keep
   unsupported configurations on JAX under `auto`. Preserve explicit errors.

Record versions, hardware, test counts and timings. Run Pyright, Ruff and the
full CPU regression suite in a fresh shell. Next up are GPU CI, shared
planning and streamed `Raw()` cashflows.
