# Forward solver portability on the RTX A4000

For current coverage, test commands and measurements, see the
[forward execution report](../reflections/forward_execution.md).
The following describes the earlier portability milestone.

The [pointwise solver](../../docs/api_spec.md#experimental-pointwise-gpu-solver)
supports explicit Pallas on two CUDA 12 stacks. Use `engine="pallas"` on
0.7.2 to request acceleration. Automatic selection retains the
[original performance envelope](generated_gpu_solver.md). In particular,
automatic calls on 0.7.2 use the entire JAX solve, including the two large
profiles below.

## Capability matrix

All GPU runs used Python 3.12.9 on one NVIDIA RTX A4000 (compute capability
8.6, 16 GiB), driver 535.183.01, with the CPU backend also available.
No other architecture was tested. The CUDA column gives the platform
reported by PJRT and the installed CUDA runtime wheel. The four versions in
each GPU row must match. Native support is limited to the exact JAX package
versions in the first two rows.

| Python | JAX | jaxlib | CUDA 12 plugin | CUDA 12 PJRT | CUDA platform / runtime | Execution |
|---|---|---|---|---|---|---|
| 3.12.9 | 0.4.38 | 0.4.38 | 0.4.38 | 0.4.38 | 12030 / 12.4.127 | Reference, forced native and eligible eager auto |
| 3.12.9 | 0.7.2 | 0.7.2 | 0.7.2 | 0.7.2 | 12090 / 12.9.79 | Reference and forced native. Auto uses JAX |
| 3.12.9 | 0.7.1 | 0.7.1 | 0.7.1 | 0.7.1 | 12090 / 12.9.79 | Unsupported for Pallas. Auto uses JAX |
| 3.12.9 | 0.12.1 | 0.12.1 | absent | absent | CPU only | Reference and JAX dispatch |

- **Native** covers forward float32, x64 disabled, with the feature and
  resource limits in the API contract. The two benchmark profiles cover a
  probability history, a history plus a discounted terminal total, and the
  terminal total alone. Forward JIT is available with explicit Pallas.
- **JAX only** includes streamed or default raw cashflows, events, duration
  limits, custom probability reducers, sharding, x64 and automatic calls
  under transformations. Use ordinary `model.solve` for callbacks that
  depend on the full grid or batch. Explicit Pallas rejects derivatives and
  mapped calls, including a previously compiled function.
- **Hybrid** exists only in the [fitted experiment](../../benchmarks/benchmark_gpu_fitted.py).
  The public factory has no hybrid mode. The experiment precomputes rates
  using JAX and advances cohorts with a Triton call.

## Execution evidence

The [adapter](../../src/jact/_gpu_compat.py) checks versions, resolves the
Triton compiler parameters, recognizes nested `pjit` and `jit` equations and
guards operands against differentiation and batching. The
[dispatcher](../../src/jact/experimental.py) loads it only for GPU candidates.
The [kernel](../../src/jact/_pallas.py) and
[callback compiler](../../src/jact/_gpu_callbacks.py) consume these interfaces.
Unknown versions and missing plugin or Triton dependencies produce a reason
in `auto.explain` and a `ValueError` on explicit requests. Kernel errors
propagate.

The [conformance suite](../../tests/test_pallas.py) observes the execution
entry point for JAX, auto and forced Pallas. For each of the three outputs,
`test_native_compiled_reuse` checks two Triton custom calls across 65 steps,
compiles that same lowered program, synchronizes it twice with different
policy values and checks both results against `model.solve`. The
[benchmark harness](../../benchmarks/compare_solvers.py) also requires Triton
calls in every forced executable. The 360-step disability and asymmetric
runs each have four stages.
Checks cover state order, tree structure and keys, every leaf's shape,
dtype, finiteness and values (`rtol=3e-5`, `atol=1e-6`), and probability
totals (`atol=1e-5`, including non-unit initial masses in the tests).

The [GPU job option](../../tests/conftest.py) requires a single default
CUDA device and selected native tests. It turns a skipped native check into
a failure. CPU runs still exercise the reference and auto cases. The
[execution plan tests](../../tests/test_execution_plan.py) also check a
fresh CPU import with Pallas unavailable, unsupported output and limit
requests, invalid arguments during tracing and transformed JAX results.

| Run | Passed | Skipped | Seconds |
|---|---:|---:|---:|
| 0.4.38 CUDA, float32, required native tests | 88 | 0 | 80.80 |
| 0.7.2 CUDA, float32, required native tests | 88 | 0 | 83.45 |
| 0.4.38 CUDA, x64 execution plan tests | 15 | 0 | 13.34 |
| 0.7.2 CUDA, x64 execution plan tests | 15 | 0 | 14.83 |
| 0.12.1 CPU, full suite | 421 | 31 CUDA-only | 161.32 |

Pyright and Ruff passed in the CPU environment. The x64 runs check JAX
fallback and explicit rejection. The float32 suite includes 21 model
cases per engine, with steps from 1 to 1,025, plus native reuse, dispatch,
error and transformation tests.

Negative controls for `--require-cuda` returned exit code 4 on CPU and
when selecting only `tests/test_execution_plan.py` on CUDA. A deliberately
skipped `native_pallas` test returned 1 with the option and 0 without it.
On the unsupported 0.7.1 CUDA stack, `-m native_pallas` ran all three
compiled-workload tests and failed each at the version check. Separately,
a clean installation of the package on 0.7.1 ran a two-state constant-rate
model outside the checkout. Auto matched every JAX leaf exactly and
reported the installed and required versions. Forced `explain` and `solve`
both raised that diagnostic and suggested `model.solve`.

## Measurements

Before the port, the [baseline](../measurements/gpu_port_baseline.jsonl)
passed 34 tests including 23 GPU tests, with zero skips, in 48.61 s.
The original benchmark ran all six cases against ordinary JAX. Use the
separate post-port runs for performance comparisons.

Each measurement file records the parent revision and source hashes.
The first runs overlapped some CPU checks. Both repeats used fresh
processes after those checks had finished.
The runs below use 8,192 policies over 360 monthly steps. The first call
checks all outputs, then three warmups precede 15 synchronized samples
with alternating variant order. `samples_ms` uses device-resident inputs.
`round_trip_ms` adds host input transfer and retrieval of all result leaves
in a separate loop. Both include result assembly and neither requires
sharding or padding. `process_peak_bytes` is the GPU allocator high-water
mark for the process through that row, shared across variants. It differs
from each executable's compiler estimate in `temporary_bytes`.

The table gives medians in milliseconds for the first post-port runs.
Best JAX is the fastest of ordinary JAX, paired steps, growing grids and
both changes together. Round trip includes transfers for Pallas. Speedup
uses ordinary JAX and device-resident inputs.

| JAX | Profile | Output | Ordinary | Best JAX | Prototype | Pallas | Round trip | Speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 0.4.38 | Disability | Probability | 144.08 | 64.12 | 15.50 | 17.14 | 22.61 | 8.41× |
| 0.4.38 | Disability | Combined | 125.50 | 72.67 | 18.44 | 20.63 | 21.95 | 6.08× |
| 0.4.38 | Disability | Terminal | 121.20 | 83.38 | 18.19 | 19.12 | 20.08 | 6.34× |
| 0.4.38 | Asymmetric | Probability | 150.85 | 71.28 | 22.66 | 23.98 | 37.01 | 6.29× |
| 0.4.38 | Asymmetric | Combined | 126.46 | 80.51 | 24.09 | 30.33 | 31.23 | 4.17× |
| 0.4.38 | Asymmetric | Terminal | 126.92 | 93.70 | 23.30 | 29.22 | 29.72 | 4.34× |
| 0.7.2 | Disability | Probability | 143.33 | 63.46 | 15.52 | 16.72 | 21.40 | 8.57× |
| 0.7.2 | Disability | Combined | 124.59 | 71.82 | 18.54 | 20.43 | 21.23 | 6.10× |
| 0.7.2 | Disability | Terminal | 121.13 | 79.69 | 18.43 | 19.39 | 19.84 | 6.25× |
| 0.7.2 | Asymmetric | Probability | 148.70 | 68.65 | 23.15 | 25.10 | 30.14 | 5.92× |
| 0.7.2 | Asymmetric | Combined | 128.33 | 73.39 | 24.15 | 30.82 | 31.62 | 4.16× |
| 0.7.2 | Asymmetric | Terminal | 123.01 | 81.82 | 23.51 | 29.93 | 30.40 | 4.11× |

The JSONL files include the individual samples, p95, policies per second,
compile and first-call latency, temporary bytes, break-even calls and
maximum absolute error per leaf.

- JAX 0.4.38 [first run](../measurements/gpu_port_0438.jsonl) and
  [repeat](../measurements/gpu_port_0438_repeat.jsonl) include eager auto.
- JAX 0.7.2 [first run](../measurements/gpu_port_072.jsonl) and
  [repeat](../measurements/gpu_port_072_repeat.jsonl) use explicit engines.

Across both 0.7.2 runs, Pallas was 4.11–8.57× as fast as ordinary JAX
and 2.38–4.11× as fast as the best JAX variant. The largest absolute errors
were 5.96e-8 for probabilities and 1.43e-6 for terminal values. The
handwritten prototype was faster on both profiles. These explicit
measurements do not establish eager auto performance on 0.7.2.

On 0.4.38 the largest errors were 1.79e-7 for probabilities and 1.43e-6
for terminal values. Across both runs, eager auto was at least 2.44× as
fast as the best JAX variant. The highest allocator readings were 203.7 MiB
on 0.4.38 and 170.0 MiB on 0.7.2. The former also includes eager auto.

### Controls

The chain and compact runs on [0.4.38](../measurements/gpu_port_controls_0438.jsonl)
and [0.7.2](../measurements/gpu_port_controls_072.jsonl) checked 17, 1,024
and 8,192 policies. The duration-dependent chain used four Triton calls.
The compact chain used one. Both remain outside the auto envelope.

The fitted network ran at 1,024 and 8,192 policies. At 8,192 policies the
medians for JAX, forced Pallas and the benchmark-only hybrid were
114.06, 33.09 and 63.43 ms on [0.4.38](../measurements/gpu_port_fitted_0438.jsonl)
and 113.38, 32.89 and 62.79 ms on
[0.7.2](../measurements/gpu_port_fitted_072.jsonl). The hybrid's single
Triton call site is inside a JAX scan. These controls used one process
per stack per experiment and did not change automatic selection.

## Reproduction

Use separate Python 3.12 environments. The newer environment used
`jax[cuda12]==0.7.2`, `nvidia-cudnn-cu12==9.8.0.87`, NumPy 2.1.3,
SciPy 1.15.2 and pytest 9.2.0. For the original environment see the
[handoff](../design/execution_handoff.md). Run from the repository root
with the intended interpreter active.

```bash
export PYTHONPATH="$PWD/src" JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=0
python -m pytest -q -rs --require-cuda tests/test_pallas.py tests/test_execution_plan.py
JAX_ENABLE_X64=1 python -m pytest -q tests/test_execution_plan.py
# Run twice in fresh processes. Append --verify-auto only for 0.4.38 on the A4000.
python benchmarks/benchmark_gpu.py --batches 8192 --transfers
python benchmarks/benchmark_gpu.py --profiles chain compact --batches 17 1024 8192 \
  --variants pallas --scenarios probability --transfers
python benchmarks/benchmark_gpu_fitted.py
```

For the full CPU regression, start a fresh shell in a CPU environment.
The source path also lets subprocesses import the working tree.

```bash
export PYTHONPATH="$PWD/src"
pyright
ruff check src tests
python -m pytest -q -rs
```
