# Compiler validation by computational structure

The [programs](../../../tests/compiler_workloads.py) include a GLM, a GAM,
a truncated cubic spline, linear interpolation, a one-hidden-layer neural
network, a nested shared predictor, an inseparable sine and a fitted
ensemble. [Regenerate the fixtures](../../../tools/fit_tree_fixture.py)
with xgboost-cpu 3.4.1. The 80 trees come from four successive fits of 20
rounds each, with runtime leaves. Native prediction probes cover missing
values and the adjacent float32 values on both sides of each split.
[Tests](../../../tests/test_compiler_workloads.py) compare extracted
scores and gradients with the scalar programs before and after a parameter
update. The [structure tests](../../../tests/test_compiler_structure.py)
cover the eight dependency classes and sharing across consumers.

## Valuation

Run [benchmark_compiler.py](../../../benchmarks/benchmark_compiler.py)
with the pinned CUDA environment from the roadmap. The benchmark uses
8,192 float32 policies with two recurrent states and 360 monthly steps.
It evaluates annual occupancy and discounted terminal payments. Each
case runs in a new process. The first call is checked against ordinary
JAX before seven synchronized warm executions. The allocator peak is
captured before compiling the reference. Each prepared case also times
the extracted operands separately. The standalone time includes dispatch
and cannot be subtracted from the fused solve. Empty preparations return
an empty tuple. Logical placement bytes count the compiler records.

The [first run](results.jsonl) showed a large slowdown on JAX even in
cases with zero preparation bytes. The prepared evaluator maps over the
grid even for a constant return intensity. The solver now retains the
original pointwise evaluator for every callback without a selected cut,
preserving singleton axes. The [repeat](retained.jsonl) includes
compilation, cold execution, raw warm samples, scratch, allocator peak,
placement decisions and absolute errors. Both runs used one RTX A4000.
Some CPU tests ran concurrently. These are separate runs, so small
differences should be rechecked with interleaved timing.

Warm medians [minimum–maximum] in ms. The two peak columns show ordinary
and prepared device allocator peaks in decimal MB.

| Program | Engine | Ordinary | Prepared | Peak MB | Prepared peak MB | Prepared bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| glm | jax | 64.53 [64.16–67.14] | 64.25 [64.16–68.50] | 35.75 | 35.75 | 32,768 |
| glm | pallas | 8.63 [8.57–9.10] | 8.54 [8.48–8.62] | 18.97 | 18.97 | 32,768 |
| gam | jax | 64.80 [64.44–68.37] | 65.34 [64.24–78.74] | 35.75 | 35.75 | 0 |
| gam | pallas | 10.87 [10.78–16.00] | 11.91 [10.79–15.54] | 18.97 | 18.97 | 0 |
| spline | jax | 65.31 [64.26–68.50] | 64.47 [64.38–65.94] | 35.75 | 35.75 | 0 |
| spline | pallas | 10.80 [10.75–11.40] | 10.73 [10.66–10.97] | 18.97 | 18.97 | 0 |
| interpolation | jax | 80.17 [78.40–91.36] | 66.96 [66.28–67.63] | 35.75 | 69.30 | 11,796,480 |
| interpolation | pallas | unsupported | 10.30 [10.27–15.27] | — | 35.75 | 11,796,480 |
| network | jax | 67.66 [67.27–68.73] | 64.78 [63.90–64.92] | 67.86 | 67.60 | 32,768 |
| network | pallas | 10.08 [9.95–12.50] | 10.25 [10.17–14.53] | 18.97 | 67.60 | 32,768 |
| nested | jax | 85.51 [85.40–87.40] | 85.46 [85.40–96.42] | 69.3 | 69.30 | 32,768 |
| nested | pallas | 10.84 [10.83–10.91] | 10.84 [10.78–11.65] | 18.97 | 18.97 | 32,768 |
| joint | jax | 85.05 [84.86–85.78] | 84.88 [84.81–86.58] | 69.3 | 69.30 | 0 |
| joint | pallas | 13.04 [12.39–13.09] | 13.13 [13.05–13.19] | 18.97 | 18.97 | 0 |
| trees80 | jax | 164.84 [161.94–170.45] | 89.23 [87.57–89.49] | 35.75 | 35.75 | 753,664 |
| trees80 | pallas | 24.83 [21.49–25.20] | 25.60 [22.61–25.98] | 18.97 | 35.75 | 12,053,452 |

The largest absolute error across both outputs and all successful runs was 9.06e-06.
Ordinary Pallas rejected the interpolation grid's iota operation.
Preparation moved the table work outside that kernel. A prepared plan
can still lose. The [held-out comparison](../tuning/README.md) keeps
ordinary execution as a candidate wherever supported.

## Local placement experiment

[benchmark_local_placements.py](../../../benchmarks/benchmark_local_placements.py)
compares recomputation against every eligible single cut with either all
1,025 rows or 256-row tiles at a single time on a shared 360-cell grid.
The benchmark compiles each option, checks values against the uncut
program, then rotates the order over 11 synchronized runs. It repeats
the comparison with a different time, inputs and coefficients. Records
include logical sample counts, reuse and traffic, plus backend XLA cost
estimates and executable scratch. Fusion can eliminate logical traffic.
Whole solves additionally include state updates, reductions, recording
and reuse across clocks.

Held-out medians [minimum–maximum] in microseconds. The selection uses
only the first batch. The [first CPU run](local-cpu.jsonl) overlapped
CPU tests. The table uses the [repeat](local-cpu-repeat.jsonl) after the
CPU suite finished and the [CUDA run](local-cuda.jsonl).

| Backend | Program | Options | Recompute | Selected | Best | Selected / best |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | glm | 11 | 131.34 [89.28–306.69] | 108.01 [83.51–284.36] | 108.01 [83.51–284.36] | 1.000 |
| CPU | network | 15 | 107.57 [70.89–439.10] | 102.68 [57.76–352.77] | 83.24 [69.45–379.20] | 1.234 |
| CPU | nested | 11 | 151.80 [134.16–223.12] | 150.97 [135.09–174.94] | 139.84 [134.88–211.35] | 1.080 |
| CPU | joint | 15 | 707.05 [670.56–924.11] | 687.53 [667.14–1822.79] | 687.53 [667.14–1822.79] | 1.000 |
| CUDA | glm | 11 | 79.96 [76.19–262.83] | 77.58 [75.60–103.91] | 77.58 [75.60–103.91] | 1.000 |
| CUDA | network | 15 | 93.93 [80.93–362.25] | 89.72 [81.10–105.29] | 85.39 [78.72–105.74] | 1.051 |
| CUDA | nested | 11 | 102.73 [86.98–1243.70] | 102.42 [87.10–2269.08] | 96.60 [87.50–890.76] | 1.060 |
| CUDA | joint | 15 | 101.11 [91.59–8050.37] | 101.11 [91.59–8050.37] | 99.40 [93.12–127.25] | 1.017 |

CUDA selections were within 6.1% of the best observed median. The CPU
network missed by 23.4% on the repeat. Sampling noise and backend
differences limit what can be inferred from these short runs. Local
choices remain experimental and do not change automatic dispatch.

## Applying step choices to full solves

Run the local benchmark with `--solve` and the matching local JSONL
file. [CPU results](solve-cpu.jsonl) and [CUDA results](solve-cuda.jsonl)
use the JAX solver for all variants. The Pallas rule here selects which
expressions to prepare. The local variant binds the step winner through
an array-aware rate. It does not expose a new solver option.

Each solve covers 1,025 policies and 360 steps with annual occupancy
and discounted terminal payments. After tuning on the original portfolio,
a different batch with updated parameters runs on the same executables.
All outputs are compared with ordinary JAX before eight interleaved
timings. Held-out medians [minimum–maximum] in ms. Bold indicates
the plan selected by whole-plan tuning. The last column compares the
local median with that selection. CPU runs overlapped CUDA regression
workers, so their absolute times are sensitive to host contention.

| Device | Program | Ordinary | JAX rule | Pallas rule | Local | Local / tuned |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | glm | 339.11 [288.43–383.52] | 332.33 [281.78–368.91] | **349.44 [258.48–439.55]** | 336.47 [287.91–390.66] | 0.963 |
| CPU | network | 364.65 [328.48–422.24] | 337.76 [292.46–417.27] | **348.40 [300.57–452.96]** | 378.13 [280.09–424.54] | 1.085 |
| CPU | nested | **317.73 [291.19–375.17]** | 315.16 [245.78–375.17] | 332.38 [296.28–347.77] | 309.26 [235.39–336.77] | 0.973 |
| CPU | joint | 849.25 [798.01–903.04] | **838.31 [767.11–950.26]** | 841.58 [781.52–1097.31] | 834.11 [796.65–930.75] | 0.995 |
| CUDA | glm | 8.37 [8.25–8.39] | 8.37 [8.23–8.42] | **8.38 [8.21–8.44]** | 8.37 [8.35–8.44] | 0.999 |
| CUDA | network | 11.09 [10.91–11.27] | **8.33 [8.26–8.48]** | 8.38 [8.29–8.41] | 11.13 [10.92–11.20] | 1.335 |
| CUDA | nested | 9.93 [9.87–9.96] | 9.78 [9.75–9.88] | **9.81 [9.73–9.89]** | 9.89 [9.85–9.95] | 1.007 |
| CUDA | joint | 9.96 [9.88–10.03] | **9.94 [9.79–10.05]** | 9.92 [9.88–10.09] | 9.97 [9.93–10.04] | 1.003 |

The CUDA network took 33.5% longer with the step winner than with the
selected whole plan. The network's hidden layer depends only on policy.
The whole plan can reuse it across time, whereas the local evaluator
rebuilds it at each step. A single-clock benchmark misses that opportunity.
Keep whole-plan tuning and include reuse across steps when ranking
combinations of local and pre-solve cuts.

## Combining policy preparation with local evaluation

Run `PYTHONPATH=src python benchmarks/benchmark_solve_placements.py`
in the pinned CUDA environment to reproduce the [raw records](combined.jsonl).
Each comparison uses 1,025 float32 policies, a 360-step recurrent solve,
annual occupancy and discounted terminal payments on one RTX A4000.
The new candidates use a private adapter. The split candidate ranks
policy expressions by avoided equation evaluations per stored byte.
It computes the selected expression inside the executable before the
scan and evaluates the residual on demand. The tiled candidate combines
that preparation with a local cut in 256-row tiles, choosing the largest
remaining time or duration expression by equation count. This evaluator
requires JAX. Forced Pallas records that limitation explicitly.

The counts assume a full grid and an exact point per step. They describe
logical work before fusion. For the network the scalar projection needs
1,025 evaluations and 4,100 bytes, shared across all steps. Both existing
placement rules remain controls on both engines. The benchmark checks
every output on both batches against ordinary JAX, then rotates execution
order over 12 synchronized runs per batch. Only the first batch determines
selection. The held-out batch changes policies and coefficients on the
same executables. Each plan's allocator peak comes from a separate process.
The records also include compilation, cold time, scratch and raw samples.
The [gradient tests](../../../tests/test_compiler_workloads.py) use shorter
JAX solves with independent features, initial durations and coefficients.

Held-out medians [minimum–maximum] in ms. The rule columns name the
placement heuristic, independent of the execution engine.

| Program | Engine | Ordinary | JAX rule | Pallas rule | Split | Tiled | Selected | Selected / best |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| network | jax | 10.50 [10.42–10.66] | 8.05 [8.02–8.11] | 8.06 [7.97–9.46] | 8.04 [7.96–14.31] | 22.78 [22.64–23.13] | split | 1.000 |
| network | pallas | 1.54 [1.53–1.58] | 1.58 [1.55–1.61] | 1.58 [1.56–1.60] | 1.58 [1.56–1.60] | unsupported | ordinary | 1.000 |
| glm | jax | 7.98 [7.90–8.02] | 7.95 [7.85–8.10] | 7.97 [7.85–8.07] | 7.95 [7.89–8.09] | 23.05 [22.72–23.35] | Pallas rule | 1.002 |
| glm | pallas | 1.33 [1.32–1.39] | 1.33 [1.31–1.37] | 1.34 [1.31–1.37] | 1.33 [1.31–1.37] | unsupported | split | 1.000 |
| nested | jax | 9.44 [9.41–9.57] | 9.34 [9.28–9.47] | 9.34 [9.29–9.46] | 9.33 [9.25–9.43] | 27.30 [26.96–27.49] | split | 1.000 |
| nested | pallas | 1.67 [1.62–1.69] | 1.68 [1.63–1.70] | 1.67 [1.64–1.74] | 1.66 [1.59–1.74] | unsupported | split | 1.000 |
| joint | jax | 9.48 [9.44–9.69] | 9.47 [9.41–9.68] | 9.46 [9.39–9.68] | 9.43 [9.35–9.62] | 24.86 [24.54–25.19] | split | 1.000 |
| joint | pallas | 2.04 [2.03–2.08] | 2.04 [2.03–2.07] | 2.03 [2.02–2.06] | 2.04 [2.03–2.08] | unsupported | JAX rule | 1.002 |

The largest absolute output error was 7.63e-06.
Every selection was within 0.3% of the fastest observed held-out median.
The network split recovered the cross-step reuse missed by the step-only
experiment and matched the two existing rules on JAX. Ordinary Pallas
won the network comparison. Tiling lost on all four JAX workloads. The
small differences among the other candidates overlap their timing ranges.
These results support keeping the original tuner and dispatch unchanged.
The measurements precede the grouped callback and layout rewrites.

### Placement at 8,192 policies

The [December 17 repeat](combined-8192.jsonl) used
`PYTHONPATH=src python benchmarks/benchmark_solve_placements.py --rows 8192`
on one RTX A4000 with the same float32 workloads and validation protocol.
Each entry shows held-out median [minimum–maximum] in ms over 12 samples.
The selected column records the winner on the first batch. In that column
`jax` means the JAX placement rule. Tiling remains JAX-only.

| Program | Engine | Ordinary | JAX rule | Pallas rule | Split | Tiled | Selected | Selected / best |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| network | jax | 67.45 [67.21–68.25] | 64.45 [63.96–64.59] | 64.48 [64.36–64.94] | 64.47 [64.37–64.62] | 184.55 [183.51–188.57] | jax | 1.0000 |
| network | pallas | 10.42 [10.35–10.96] | 10.56 [10.45–11.25] | 10.55 [10.44–11.19] | 10.48 [10.35–11.17] | unsupported | split | 1.0059 |
| glm | jax | 63.99 [63.94–64.46] | 64.59 [63.98–64.65] | 64.57 [64.50–64.87] | 64.41 [64.33–64.61] | 181.25 [180.68–181.37] | ordinary | 1.0000 |
| glm | pallas | 8.67 [8.59–8.76] | 8.68 [8.58–8.71] | 8.68 [8.60–8.70] | 8.63 [8.53–8.67] | unsupported | split | 1.0000 |
| nested | jax | 85.36 [85.27–85.60] | 85.45 [85.37–85.61] | 85.52 [85.37–85.61] | 85.51 [85.35–85.64] | 207.83 [207.06–208.40] | ordinary | 1.0000 |
| nested | pallas | 10.98 [10.89–11.63] | 11.04 [10.96–11.71] | 11.12 [10.92–11.62] | 10.97 [10.87–11.51] | unsupported | split | 1.0000 |
| joint | jax | 84.73 [84.64–85.32] | 84.93 [84.66–85.07] | 84.97 [84.85–85.63] | 84.84 [84.73–85.48] | 186.83 [186.30–187.27] | ordinary | 1.0000 |
| joint | pallas | 13.41 [13.28–13.70] | 13.40 [13.18–14.02] | 13.41 [13.22–14.03] | 13.39 [13.27–14.04] | unsupported | ordinary | 1.0011 |

The largest absolute output error against ordinary JAX was 9.06e-6.
All eight selections were within 0.6% of the fastest held-out median.
The JAX network benefited from preparation, with overlapping ranges
for the two rules and the split candidate. Ordinary execution won on
the other three JAX workloads. The Pallas candidates had overlapping
ranges on every workload. Tiling was slower throughout. These results
support retaining the existing tuner and automatic selection.

## Bounded products

The `products` case uses a common multiplier in two terms, a product of
two exponentials and a scalar function of a runtime parameter. The
prepared strict control keeps the written arithmetic. The default
prepared run can factor the sum and add the two exponents. Both runs
compute the parameter-only sine once and pass one float32 value (4 bytes)
to the loop. The [structure tests](../../../tests/test_compiler_structure.py)
check operation counts, gradients, NaNs, precision boundaries and cases
where cancellation or an unbounded operand prevents a rewrite.

For float32 the compiler permits each exponent in [−40, 40] and each
factor magnitude in [2⁻³⁰, 2³⁰]. For float64 the corresponding intervals
are [−340, 340] and [2⁻²⁵⁰, 2²⁵⁰]. The margins keep both original and
rewritten products normal. Terms combined after factoring must have
matching signs after accounting for subtraction. The proof uses literal
constants, bounds on `tanh`, selections, minima, maxima and scalar
addition and subtraction. It never uses observed parameter values.

Reproduce the [raw measurements](products-8192.jsonl) serially in the
pinned environment. Redirect the group to a fresh file.

```bash
export PYTHONPATH=src:. JAX_ENABLE_X64=0
{
  python -c 'from benchmarks.compare_solvers import environment; import json; print(json.dumps(dict(environment=environment())))'
  for engine in jax pallas; do
    for flags in '' '--prepare --strict' '--prepare'; do
      python benchmarks/benchmark_compiler.py --case products --engines "$engine" $flags
    done
  done
} > products-new.jsonl
```

On the RTX A4000 with 8,192 float32 policies, the scalar loop went from
six multiplications and three exponentials to four multiplications and
two exponentials, adding one addition. These are counts in the prepared
graph before backend optimization. The table gives the median and range
in milliseconds across seven warm solves.

| Engine | Ordinary | Prepared strict | Prepared default |
| --- | --- | --- | --- |
| JAX | 86.45 (86.38–86.58) | 86.22 (86.03–86.29) | 86.17 (86.11–86.32) |
| Pallas | 15.19 (15.12–15.32) | 15.24 (15.08–15.41) | 15.07 (13.79–15.29) |

The two prepared ranges overlap on each engine. This run establishes no
speedup. Maximum absolute differences from ordinary JAX were 2.45e−6
for occupancy and 1.15e−5 for present value (rounded up). Both prepared
policies had the same maximum differences. Strict mode preserves the
written arithmetic in the compiler graph. Backend fusion and placement
can still change rounding.

## Thresholds that depend on the policy

B5 left two capabilities open: regions in time, and regions whose
thresholds depend on the policy. The [threshold benchmark](policy_thresholds.py)
asks whether either has an opportunity on the income protection workload.
It covers 8,192 policies, 30 years and monthly steps, with a terminal
present value.

* **Deferred period.** The constant `DEFERRED` is compared with a
  per-policy input set to the same value. The constant makes the benefit's
  duration comparison regional, while the input makes it depend on policy
  and duration.
* **Coverage.** `age + t < expiry` is a time threshold that depends on the
  policy. With every expiry beyond the horizon, it is compared with
  coverage fixed at one. Both give identical results, so the difference is
  everything evaluating the comparison costs, and an upper bound on what
  time regions could save.

The [December 17 run](policy-thresholds.jsonl) used ten interleaved samples
on one RTX A4000 with JAX 0.7.2 in float32. Values matched within the
monetary tolerance, at most 1.6e-2 on present values near 1e5. Warm
medians [minimum–maximum] are in ms.

| Engine | Case | Control | Variant | Ratio |
| --- | --- | ---: | ---: | ---: |
| Ordinary JAX | deferred: constant, policy | 95.27 [95.07–95.90] | 95.46 [95.30–95.88] | 1.002 |
| Ordinary JAX | coverage: comparison, fixed | 95.73 [95.44–95.90] | 95.28 [95.05–95.46] | 0.995 |
| Prepared JAX | deferred: constant, policy | 74.43 [74.34–74.56] | 74.88 [74.71–75.07] | 1.006 |
| Prepared JAX | coverage: comparison, fixed | 74.62 [74.52–74.76] | 74.22 [74.15–74.49] | 0.995 |
| Forced prepared Pallas | deferred: constant, policy | 16.80 [16.59–16.89] | 16.63 [16.35–16.69] | 0.989 |
| Forced prepared Pallas | coverage: comparison, fixed | 16.67 [16.49–16.96] | 16.46 [16.29–16.61] | 0.987 |

Compiled scratch differed by less than 0.1 MB in every pair. A policy
deferred period costs at most 0.6%. Evaluating the coverage comparison
costs at most 1.3%, which bounds any saving from time regions. Both
comparisons are cheap operations kept in the loop. Region evaluation paid
off for tree splits because their prepared exact-point arrays were large
and expensive (B5). Neither capability is built until a workload with an
expensive time-regional or policy-threshold value shows a cost above the
10% threshold.
