# Phase 2 output planning checks

The baseline is the [Phase 1 wheel](../../../reflections/gpu_stabilization.md).
Before changing the planner, both installed CUDA stacks passed all 34
valuation tests. The original CPU suite with the valuation added passed
507 tests with 136 skips. See the logs named `before`.

The candidate uses the same base revision with the files in
[changes.sha256](changes.sha256). Run [schemas.py](schemas.py) under each
wheel on CPU with JAX 0.4.38. The [hashes](schemas.txt) match for all 864
lines covering seven reducers, disabled and custom probability, four
cutoffs, two initial sets, three recording intervals and four view setups.

After rebuilding, Pyright and Ruff passed. The focused CPU run covers
`tests/test_execution_plan.py tests/test_pallas_valuation.py`. Each focused
CUDA run uses those files with `-o pythonpath= --require-cuda` and
`-k 'requirements or (pallas and (Full or StateProbability))'`.
The broader CPU and CUDA reruns were stopped to conserve credits.
No new performance measurements were taken.
