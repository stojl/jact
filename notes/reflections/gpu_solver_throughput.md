# GPU solver throughput

The largest gain came from recognizing duration-independent callbacks that
return full arrays. The simple benchmark uses `jnp.full((batch, D), rate)`.
Its output shape used to force the solver to transport every duration cell.
When the final JAX operation broadcasts the same value across duration, the
solver can carry the total mass and its rounding residual instead. A broadcast
over the batch axis alone gives no such guarantee.

When rates vary with duration, the solver still evaluates the full grid.
It advances survivors with slices and concatenation, including the two inflow
cells and the accumulating last cell. Both paths benefit from compiling grid
setup, sharing initial zero arrays and validating Python scalars on the host.

## Measurements

One NVIDIA RTX A4000, Python 3.12.9, JAX and jaxlib 0.4.38, float32.
The baseline is `b939071`. Both versions used the same benchmark driver,
30 years of monthly steps, three warmups and 15 timed solves. Each timing
includes Python dispatch and waits for all output leaves. The table shows
medians. Probability runs record every step. Cashflow runs omit probability.

| Rates | States | Topology | Output | Batch | Before (ms) | After (ms) | Throughput gain |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Constant | 12 | Sparse | Probability | 1,000 | 99.457 | 7.883 | 12.62× |
| Constant | 12 | Dense | Probability | 1,000 | 113.910 | 10.989 | 10.37× |
| Constant | 12 | Sparse | Terminal annuity | 1,000 | 86.607 | 13.035 | 6.64× |
| Constant | 12 | Dense | Terminal annuity | 1,000 | 89.930 | 14.942 | 6.02× |
| Duration-dependent | 3 | Sparse | Probability | 1,000 | 17.745 | 14.883 | 1.19× |
| Duration-dependent | 3 | Dense | Probability | 1,000 | 16.082 | 13.914 | 1.16× |
| Duration-dependent | 3 | Sparse | Involved payments | 1,000 | 16.105 | 14.767 | 1.09× |
| Duration-dependent | 3 | Dense | Involved payments | 1,000 | 17.823 | 15.121 | 1.18× |
| Duration-dependent | 3 | Dense | Probability | 8,000 | 114.071 | 98.099 | 1.16× |

Comparing every output leaf against the baseline gave maximum absolute
differences of 8.94e-7 for probability and 1.91e-6 for cashflows. The
duration-dependent examples matched exactly. No duration limits were used.

As a separate check, I wrapped the probability solve in `jax.jit` with
`age` as its argument and inspected the compiled executable. At batch 1,000
the optimized constant-rate programs no longer contained any float32 arrays
of shape `(1000, 360)`. The compiler's temporary memory estimate fell from
43.27 MB to 17.52 MB for sparse transitions and from 31.99 MB to 17.82 MB
for dense transitions. The dense duration-dependent estimate stayed at
7.25 MB. These figures exclude output buffers and allocator overhead.

The timings exclude first-call compilation. When every state has a compact
carry and every step is recorded, an even-length scan now runs two steps per
iteration. This can cost more to compile. In an isolated comparison for
12 dense states, pairing cut warmed probability latency from about 16 ms to
11 ms and increased the first call from 1.54 s to 2.61 s. Unrolling four
steps took 4.51 s on the first call for only another 0.9 ms saved per solve.

## Reproduce

Run from the repository root with a CUDA-enabled JAX installation. To compare
revisions, set `PYTHONPATH` to each revision's `src` directory and reuse the
same benchmark script.

```bash
export PYTHONPATH="$PWD/src"
python benchmarks/benchmark_solver_kernel.py --warmup-runs 3 --timed-runs 15 \
  --cashflow-scenarios unit-state-terminal
python benchmarks/benchmark_solver_kernel.py --warmup-runs 3 --timed-runs 15 \
  --state-count 3 --intensity-profile involved --cashflow-scenarios involved-payments
python benchmarks/benchmark_solver_kernel.py --warmup-runs 3 --timed-runs 15 \
  --state-count 3 --intensity-profile involved --cashflow-scenarios none \
  --topology dense --batch-size 8000
```
