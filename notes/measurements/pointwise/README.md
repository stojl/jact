# Pointwise and hand-broadcast models

Phase 2 step 6 compares each workload written for one policy and cell
([public pointwise functions](../../../docs/api_spec.md#pointwise-functions))
with the same model written for whole arrays, before any new optimization.
The [runner](../../../benchmarks/benchmark_pointwise.py) uses the
[synchronized comparison](../../../benchmarks/compare_solvers.py): the first
variant is the oracle, every leaf is checked before timing, compilation is
timed separately, and ten warm samples per variant are interleaved after
three discarded rounds. Raw results with environment, source hashes,
compile breakdown, scratch, samples and errors are in
[float32](gpu-f32.jsonl) and [float64](gpu-f64.jsonl). GPU runs were serial
on one RTX A4000 with JAX 0.7.2 and the pinned CUDA packages.

Workloads:

* **Disability, shared, limited.** The [recurrent disability valuation](../../../benchmarks/benchmark_disability.py)
  with interpolated age and duration tables, the variant sharing one risk
  predictor and the tables across three transitions and a payment, and the
  shared variant with all three duration limits. The pointwise form binds
  the tables with `Shared`; the array form closes over them. "Automatic"
  feeds the same functions to [automatic preparation](../../../src/jact/_pointwise.py).
* **Care.** The nine-state portfolio of the [scale comparison](../../../benchmarks/benchmark_query_scale.py),
  inline and with shared derived fields.
* **Trees.** The eight-tree XGBoost fixture of the [tree workload](../../../tests/tree_workload.py),
  combined valuation.
* **Income protection.** A [group income protection model](../../../tests/product_workload.py)
  following a real product's structure (deferred period, escalating
  benefit with offset, premium waiver, death in service, expiry ages,
  claim-duration recovery). Its parameters are illustrative, not fitted.

## Warm medians, float32, 8,192 policies, 360 steps

Milliseconds, with the ratio of pointwise to array-aware time.

| Workload | Array JAX | Pointwise JAX | Ratio | Array automatic JAX | Pointwise automatic JAX | Ratio | Array Pallas | Pointwise Pallas | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Disability | 97.38 | 100.50 | 1.032 | 76.89 | 77.72 | 1.011 | 14.63 | 14.71 | 1.005 |
| Shared | 125.70 | 128.40 | 1.021 | 103.83 | 105.53 | 1.016 | 15.92 | 16.10 | 1.011 |
| Limited | 64.44 | 67.71 | 1.051 | 40.28 | 42.45 | 1.054 | 9.87 | 9.66 | 0.979 |
| Care, inline | 12.18 | 12.37 | 1.016 | | | | | | |
| Care, fields | 12.34 | 12.10 | 0.981 | | | | 3.98 | 3.97 | 0.997 |
| Trees | 93.84 | 93.56 | 0.997 | 98.82 | 99.20 | 1.004 | 17.81 | 18.47 | 1.037 |
| Income protection | 107.33 | 108.86 | 1.014 | | | | | | |

Care uses shared derived fields where the table says "fields"; its
Pallas run evaluates them in the kernel rather than through automatic
preparation. Income protection interpolates shared tables, which forced
Pallas does not lower, so it runs on JAX only.

At 1,025 policies the pointwise/array ratios were 0.999 (disability),
1.040 (shared), 1.040 (limited), 0.952 and 1.002 (care) and 1.004
(trees) on ordinary JAX, 0.98–1.00 with automatic preparation and
0.98–1.03 on Pallas. Income protection was 1.024. In float64 the
ordinary-JAX ratios for the interpolating models were 1.035, 1.014 and
1.057, automatic preparation 1.00–1.03 and Pallas 1.000.

Ranges show where differences are real. On ordinary JAX the interpolating
disability models were slower in pointwise form at 8,192 policies with
non-overlapping ranges: 99.68–101.59 against 97.26–97.47 ms for
disability. The limited case varied more (60.70–65.39 against
64.32–69.18 ms), so its 5% difference with automatic preparation is within
noise (38.12–46.30 against 38.12–40.55 ms). Pallas ranges overlapped in
every case. Compiled HLO for the two disability forms had nearly the same
operation counts; the pointwise form had a few more slices and bitcasts
from its policy and duration bookkeeping. The remaining ordinary-JAX gap
on interpolating models is open.

## Float64 controls, 1,025 policies

| Workload | Array JAX | Pointwise JAX | Array automatic JAX | Pointwise automatic JAX | Array Pallas | Pointwise Pallas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Disability | 128.99 | 133.45 | 101.97 | 105.14 | 93.82 | 93.85 |
| Shared | 152.47 | 154.62 | 124.98 | 125.92 | 113.37 | 113.35 |
| Limited | 86.21 | 91.16 | 57.20 | 57.45 | 60.64 | 60.67 |
| Care, fields | 18.81 | 18.64 | | | 25.63 | 25.65 |

Prepared float64 trees fail to lower on Pallas in both forms. The same
failure occurs at the baseline revision, so it is a pre-existing Triton
issue (`tensor<64xf64>` against `tensor<64xf32>`), recorded in the
roadmap. In a [separate run](gpu-f64-trees-product.jsonl) the float64 trees
took 130.77 ms (array) and 130.84 ms (pointwise) on ordinary JAX and 127.77
and 127.74 ms with automatic preparation. Income protection took 143.66 and
144.64 ms.

**Fixed later.** The float64 tree failure came from Pallas matching a
weak-typed float64 operand to the float32 libdevice overload of functions
such as `exp`, which returned a float32 value into float64 arithmetic.
The kernel callback evaluator now makes every scalar operand strong
before binding it. In a [float64 rerun](gpu-f64-trees-pallas.jsonl) at
1,025 policies prepared trees took 104.32 ms (array) and 104.34 ms
(pointwise) on Pallas, against 130.57 and 130.59 ms on ordinary JAX.

A later probe repeated the disability comparison at 8,192 policies twice:
97.28 against 99.67 ms and 98.29 against 100.47 ms. Returning a rank-zero
value for functions that depend on neither axis gave 97.76 against 99.36
ms, so output rank is not the cause.

## Attributing the ordinary-JAX gap

Kernel profiles of the disability forms at 8,192 policies (JAX profiler,
five warm runs) found identical heavy kernels and about six extra launches
per step in pointwise form, roughly 2.9 ms of GPU time over 360 steps.
They had two causes, neither in the arithmetic.

1. **Stacked tables.** The benchmark bound its four interpolation tables
   as `Shared(tables)` with a plain tuple. Homogeneous tuples keep their
   [array-input behavior](../../../docs/api_spec.md#input-binding), so the
   tables arrived as one `(4, 5)` array and every step sliced two rows
   back out (two `wrapped_slice` kernels per step). The array form closes
   over four separate arrays. The benchmark now binds a named tuple.
2. **Copies around `jnp.interp`'s search loop.** Under `vmap`, jnp
   indexing's negative-index normalization broadcasts the constants `0`
   and `n` to the policy shape. XLA merges them with identical
   initial values of `searchsorted`'s binary-search while loops, then
   copies the loop buffers because the loops update them in place: four
   32 KB integer copies and one float copy per step. The array form's
   normalization has shape `(policies, 1)`, so nothing merges. Evaluating
   the function directly instead of replaying its traced jaxpr did not
   change the program.

[`interp_gap.py`](interp_gap.py) ([results](interp-gap.jsonl)) separates
them. A pointwise function closing over the tables, like the array form,
is as slow as the shared one, so binding no longer matters once the tables
are separate. Switching `jnp.interp` to the loop-free `compare_all` search
in both forms removes the gap and makes every form 22% faster:

| Search | Array JAX | Pointwise, shared | Pointwise, closure |
| --- | ---: | ---: | ---: |
| `scan` (default) | 98.09 (97.74–98.25) | 99.77 (99.30–100.01) | 99.67 (99.20–99.92) |
| `compare_all` | 76.04 (75.79–76.76) | 76.15 (75.94–76.42) | 76.07 (75.89–76.36) |

After the named-tuple change ([rerun](gpu-f32-gap.jsonl)) the pointwise
ratios on ordinary JAX were 1.026 (disability), 1.019 (shared), 1.060
(limited) and 1.014 (income protection) at 8,192 policies, and 1.004,
1.001, 1.045 and 1.025 at 1,025. Automatic preparation and Pallas ranges
overlapped except shared automatic JAX at 8,192 (1.017). The remaining
ordinary-JAX gap is the XLA copy pattern above. It disappears with a
loop-free search. A rewrite in jact would have to change user functions,
so it stays open as an upstream XLA issue rather than a Phase 2 defect.

The same investigation removed a redundant trace from pointwise
evaluation: each call site traced the function twice (dependencies and
output structure) on every solve. The analysis is now one trace per new
cell signature, cached on the function, which cut the disability model's
pointwise traces per solve from 26 to 6. Warm tracing fell from 91.4 to
86.6 ms; the rest of the overhead is JAX's batching trace of the user
function.

## Correctness and compilation

Maximum absolute differences from the array-aware oracle were at most
0.012 in float32 present values of order 10^5 and 1.8e-7 in occupancy,
and 1.5e-11 in float64. Pointwise compilation (tracing through
backend compilation) took up to 25% longer on ordinary JAX, because each
function is traced once more per call site to find its dependencies. With
automatic preparation it was within 7% either way. On Pallas it was within
11% except for the care fields, which took 19–38% longer to compile
(1,037 against 872 ms at 8,192 policies).

## Automatic preparation in the solve (B2)

`pointwise_solver(model, prepare=True)` traces the public model's pointwise
intensities and payments into one graph and prepares them inside the solve,
with no hand wiring. The [runner](../../../benchmarks/benchmark_pointwise.py)
adds `pointwise-prepared-*` next to the hand-wired `pointwise-automatic-*`
variants: [gpu-f32-prepared.jsonl](gpu-f32-prepared.jsonl), 20 interleaved
samples, 8,192 policies, float32, one RTX A4000.

| Workload | Hand-wired JAX | Prepared JAX | Hand-wired Pallas | Prepared Pallas |
| --- | ---: | ---: | ---: | ---: |
| Disability | 77.44 (77.19–77.72) | 77.84 (77.32–78.40) | 14.97 (14.12–15.55) | 15.24 (14.69–15.63) |
| Shared | 105.57 (105.26–105.90) | 105.81 (105.41–106.14) | 16.61 (15.75–17.36) | 17.00 (16.35–17.29) |
| Limited | 39.72 (38.91–42.47) | 44.56 (39.15–47.95) | 10.33 (9.53–11.18) | 10.26 (9.60–11.13) |

Placement decisions and prepared bytes equal the hand-wired binding
([test](../../../tests/test_pointwise_compiler.py)), and so does compiled
scratch. The limited JAX median was bimodal in the eight-variant harness
only: a [paired run](prepared_paired.py) of the three limited JAX programs
([results](prepared-paired.jsonl)) gave 38.50 ms hand-wired, 38.49 ms
hand-wired with the tables also passed as a solve input, and 38.43 ms
prepared in the solve, all with 32.45 MB of scratch.

A first run exposed a defect fixed before these results: policy blocking
counted the keys of a dict of policy inputs instead of its rows, so
preparation ran unblocked and doubled scratch (70.8 MB).

### Derived fields in the prepared graph

Pointwise derived fields are now computed inline in the prepared program, so
the [income protection model](../../../tests/product_workload.py), whose
rates read attained age, cover and benefit through derived fields, is
prepared without hand wiring. Preparation also moves its interpolated
tables out of the loop, so the model now runs on forced Pallas, which
cannot lower interpolation inside the kernel. 30 years, monthly steps,
float32, one RTX A4000, 10 interleaved samples;
[raw results](gpu-f32-income-prepared.jsonl).

| Policies | Array JAX | Pointwise JAX | Prepared JAX | Prepared Pallas |
| ---: | ---: | ---: | ---: | ---: |
| 1,025 | 43.82 (43.29–43.95) | 44.73 (44.43–45.49) | 13.04 (13.02–13.11) | 2.21 (2.18–2.28) |
| 8,192 | 105.82 (105.74–105.95) | 108.19 (107.50–108.84) | 84.06 (83.42–84.69) | 15.70 (15.48–16.52) |

Every variant passed the correctness check against the array form with an
absolute tolerance of 2e-5 for this workload (`TOLERANCE` in the runner):
its cashflow leaves reach thousands and cancel to about 0.1 in some
states, where Pallas float32 arithmetic differed by up to 7.6e-6.

### Preparation after adding events and weights

The December 17 B2 regression compares the public solver with preparation
bound by hand on the same pointwise disability models. The
[float32](events-check-x64-0.jsonl) and [float64](events-check-x64-1.jsonl)
records include the ordinary JAX reference, raw samples, compilation,
first execution, scratch and allocator peaks. Reproduce in the pinned
environment on one RTX A4000 with the following commands.

```bash
JAX_ENABLE_X64=0 python benchmarks/benchmark_pointwise.py --workloads disability shared limited --batches 8192 1025 --repeats 10
JAX_ENABLE_X64=1 python benchmarks/benchmark_pointwise.py --workloads disability shared limited --batches 1025 --repeats 10
```

Times are warm medians [minimum–maximum] in ms from ten interleaved
samples. The ratio divides public by hand-wired time. Scratch difference
is in bytes. Error is the maximum absolute difference across output leaves
of the public prepared solve against ordinary array-aware JAX.

| Bits | Policies | Workload | Engine | Hand-wired | Public | Ratio | Scratch difference | Error |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 8,192 | disability | jax | 77.57 [77.40–77.72] | 77.93 [77.41–78.38] | 1.005 | 0 | 0.00781 |
| 32 | 8,192 | disability | pallas | 14.96 [14.35–15.44] | 15.29 [15.03–15.66] | 1.022 | 0 | 0.0117 |
| 32 | 8,192 | shared | jax | 105.50 [105.26–105.92] | 105.80 [105.49–105.97] | 1.003 | 0 | 0.0117 |
| 32 | 8,192 | shared | pallas | 16.54 [15.70–17.59] | 17.03 [16.42–17.53] | 1.030 | 0 | 0.0117 |
| 32 | 8,192 | limited | jax | 39.92 [38.07–40.21] | 41.51 [37.97–47.03] | 1.040 | 0 | 0.00586 |
| 32 | 8,192 | limited | pallas | 10.27 [9.58–10.98] | 10.16 [9.56–10.88] | 0.989 | 0 | 0.00781 |
| 32 | 1,025 | disability | jax | 12.00 [11.61–12.64] | 11.81 [11.57–12.30] | 0.984 | 0 | 0.00391 |
| 32 | 1,025 | disability | pallas | 2.03 [2.01–2.05] | 2.03 [2.02–2.04] | 0.998 | 0 | 0.00586 |
| 32 | 1,025 | shared | jax | 13.98 [13.51–14.58] | 13.83 [13.59–14.23] | 0.989 | 0 | 0.00391 |
| 32 | 1,025 | shared | pallas | 2.14 [2.12–2.17] | 2.14 [2.12–2.16] | 1.000 | 0 | 0.00781 |
| 32 | 1,025 | limited | jax | 32.34 [32.01–36.93] | 32.28 [32.11–32.47] | 0.998 | 0 | 0.00391 |
| 32 | 1,025 | limited | pallas | 1.45 [1.43–1.46] | 1.45 [1.43–1.47] | 1.002 | 0 | 0.00586 |
| 64 | 1,025 | disability | jax | 105.86 [105.64–106.21] | 105.92 [105.59–106.26] | 1.001 | 0 | 1.46e-11 |
| 64 | 1,025 | disability | pallas | 94.62 [94.40–94.74] | 94.65 [94.48–94.73] | 1.000 | 0 | 1.46e-11 |
| 64 | 1,025 | shared | jax | 126.68 [126.60–127.55] | 126.63 [126.53–127.45] | 1.000 | 0 | 7.28e-12 |
| 64 | 1,025 | shared | pallas | 114.02 [113.95–114.94] | 114.00 [113.91–115.03] | 1.000 | 0 | 1.46e-11 |
| 64 | 1,025 | limited | jax | 55.17 [55.08–55.28] | 55.24 [55.06–58.97] | 1.001 | 0 | 7.28e-12 |
| 64 | 1,025 | limited | pallas | 61.01 [60.95–61.12] | 61.00 [60.96–61.06] | 1.000 | 0 | 1.09e-11 |

All comparisons passed the numerical checks and had identical compiled
scratch. The largest median increase was 4.0% on limited JAX at 8,192
policies, where the public timing range was also wider. All paired
ranges overlapped. These timings check the established workloads.
[Separate tests](../../../tests/test_pointwise_compiler.py) exercise
scheduled payments, duration targets, weights on both clocks and
streamed updates. No speedup is inferred for those event workloads.
