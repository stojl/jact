# Generated GPU forward solves

The [portability report](gpu_portability.md) extends these measurements to
JAX 0.7.2 and documents the current native execution checks.

The opt-in [pointwise solver](../../docs/api_spec.md#experimental-pointwise-gpu-solver)
generates a Pallas program from the reduced model. One program advances a
policy through a stage. It keeps point masses separate, uses compensated
marginals when no rate or payment varies with duration, and gathers the
reference grid's midpoint values for live cohorts. Checkpoints grow from 64
to 512 slots on these 360-step runs. The ordinary solver remains the default.

## Method

One NVIDIA RTX A4000, CUDA 12, Python 3.12.9, JAX and jaxlib 0.4.38, float32.
The [original prototype](../../benchmarks/benchmark_persistent.py) and
[original report](persistent_gpu_solver.md) are unchanged. The solver at
`77e1434` was unchanged in `6e6a55b`, the parent of the working-tree changes.
The [baseline run](../measurements/gpu_baseline.jsonl) predates the solver
refactor. Each JSONL file begins with the parent revision, source hashes and
environment. Subsequent lines contain the input and output metadata, errors,
all 15 samples per variant, throughput, p95, compile and first-call latency,
compiler-estimated temporary bytes and compile break-even.

The [comparison harness](../../benchmarks/compare_solvers.py) compares state
names, tree structure, shapes, dtypes, finiteness and every element on the
first invocation. Tolerances are `rtol=3e-5`, `atol=1e-6` and absolute
total mass error at most `1e-5`. Three warmups precede the timed samples.
Each round reverses the order. Calls are synchronized, inputs are already
on the device, and host result reads are excluded. Explicit variants use
a compiled JIT around the whole solve. Eager auto timings include planning,
capability checks and dispatch. Its first call includes compilation, so
separate compile time and memory are null in that column.

## Results

The [dispatch run](../measurements/gpu_dispatch.jsonl) uses 8,192 policies
and the prototype's exact rate and payment callbacks. Probability records
monthly, combined records annually plus a discounted terminal total, and
terminal returns only that total. The table gives synchronized medians in ms.
Best JAX is the faster of growing grids and growing grids with paired steps,
the winners of the [full variant comparison](../measurements/gpu_gate.jsonl).
Speedups divide the ordinary JAX median by the explicit Pallas median.

| Profile | Output | JAX | Best JAX | Pallas | Eager auto | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Disability | Probability | 143.81 | 63.16 | 15.69 | 19.95 | 9.17× |
| Disability | Combined | 125.06 | 71.94 | 19.07 | 24.53 | 6.56× |
| Disability | Terminal | 120.85 | 82.73 | 18.66 | 23.02 | 6.47× |
| Asymmetric | Probability | 150.83 | 70.37 | 23.18 | 26.93 | 6.51× |
| Asymmetric | Combined | 126.47 | 80.33 | 28.90 | 32.57 | 4.38× |
| Asymmetric | Terminal | 126.92 | 93.83 | 28.56 | 32.15 | 4.44× |

The explicit Pallas measurements below include lowering in compile time.
Break-even is the extra compile time divided by the warmed per-call saving
over ordinary JAX, rounded up. Temporary memory is the XLA executable's
estimate. It excludes inputs, outputs and register allocation.

| Profile | Output | p95 ms | Policies/s | Compile ms | First ms | Temp MiB | Break-even calls |
|---|---|---:|---:|---:|---:|---:|---:|
| Disability | Probability | 16.25 | 522,171 | 1,407 | 17.60 | 42.1 | 5 |
| Disability | Combined | 19.53 | 429,471 | 1,716 | 18.92 | 26.4 | 7 |
| Disability | Terminal | 20.65 | 438,902 | 1,717 | 18.71 | 24.4 | 8 |
| Asymmetric | Probability | 23.94 | 353,398 | 1,753 | 24.57 | 42.1 | 6 |
| Asymmetric | Combined | 31.13 | 283,482 | 2,133 | 30.69 | 26.4 | 9 |
| Asymmetric | Terminal | 29.20 | 286,817 | 1,828 | 26.15 | 24.4 | 8 |

Maximum absolute differences were 1.79e-7 for probabilities and 1.43e-6
for present values. The [small and odd batch comparison](../measurements/gpu_generated.jsonl)
also covers 17 and 1,024 policies. Auto stays on JAX for those sizes.
The [fresh process repeat](../measurements/gpu_dispatch_repeat.jsonl)
includes all three JAX experiments, explicit Pallas, the prototype and eager
auto. In the repeat, Pallas beat ordinary JAX by 8.43× and 6.30× for
probabilities and 6.07× and 4.16× for combined solves (disability first).
Across both runs, eager auto was at least 2.46× faster than the best
eligible JAX variant in each comparison. The automatic choice is restricted
to this device, grid, batch, topology, output and callback resource range.
It uses JAX under transformations.

## Checkpoints and controls

- The [probability checkpoint](../measurements/gpu_checkpoint.jsonl) preceded
  cashflows. The generated kernel took 17.31 and 23.76 ms against 15.90 and
  22.95 ms for the handwritten implementation. A different three-state chain
  took 8.25 ms against 72.85 ms for JAX. Its fully compact counterpart took
  1.22 ms against 2.72 ms. Neither control enables auto selection.
- The [scan experiments](../measurements/gpu_scans.jsonl) evaluated callbacks
  at full logical width before slicing. Pairing alone regressed the 8,192
  asymmetric terminal run from 127.02 to 145.11 ms. Growing alone took
  93.62 ms. Combining them reduced disability probability from 143.80 to
  63.85 ms but increased compilation substantially. In the full variant
  comparison the combined changes required 3,770 ms to compile versus
  759 ms for ordinary JAX. Temporary memory for disability combined increased
  from 37.1 to 59.9 MiB. Both experiments remain private.
- The [neural control](../measurements/gpu_fitted.jsonl) uses a chain with
  one duration-dependent hazard modeled by a 12-unit tanh network with
  fixed seeded weights. At 8,192 policies, ordinary JAX took 114.90 ms,
  in-kernel evaluation 33.99 ms and a hybrid 64.23 ms. At 1,024 policies
  they took 15.32, 4.60 and 7.94 ms. The hybrid includes evaluating,
  writing and reading 12 steps of rates at a time (135 MiB per block at
  8,192 policies). XLA estimated 170 MiB of temporary space for the hybrid
  and 14.2 MiB for the generated kernel. This experiment does not justify
  exposing a hybrid backend or general network support.

## Reproduction

Run from the root with a matching CUDA environment. Omit `--verify-auto`
for devices or workloads outside the measured range. No GPU dependencies
are needed for ordinary CPU use.

```bash
export PYTHONPATH="$PWD/src"
export JAX_PLATFORMS=cuda,cpu
export JAX_ENABLE_X64=0
python -m pytest -q tests/test_pallas.py
python benchmarks/benchmark_gpu.py --variants prototype
python benchmarks/benchmark_gpu.py --variants paired growing both prototype
python benchmarks/benchmark_gpu.py --profiles disability asymmetric chain compact \
    --scenarios probability --batches 8192
python benchmarks/benchmark_gpu.py --variants pallas prototype --batches 17 1024 8192
python benchmarks/benchmark_gpu.py --batches 8192
python benchmarks/benchmark_gpu.py --batches 8192 --variants both growing pallas --verify-auto
python benchmarks/benchmark_gpu.py --batches 8192 --verify-auto
python benchmarks/benchmark_gpu_fitted.py
```
