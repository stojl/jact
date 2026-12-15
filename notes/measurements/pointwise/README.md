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

A later probe repeated the disability comparison at 8,192 policies twice:
97.28 against 99.67 ms and 98.29 against 100.47 ms. Returning a rank-zero
value for functions that depend on neither axis gave 97.76 against 99.36
ms, so output rank is not the cause.

## Correctness and compilation

Maximum absolute differences from the array-aware oracle were at most
0.012 in float32 present values of order 10^5 and 1.8e-7 in occupancy,
and 1.5e-11 in float64. Pointwise compilation (tracing through
backend compilation) took up to 25% longer on ordinary JAX, because each
function is traced once more per call site to find its dependencies. With
automatic preparation it was within 7% either way. On Pallas it was within
11% except for the care fields, which took 19–38% longer to compile
(1,037 against 872 ms at 8,192 policies).
