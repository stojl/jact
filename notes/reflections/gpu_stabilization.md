# Single-GPU stabilization on the RTX A4000

**Ready for Phase 2 · 13 December 2026.** Both CPU environments and both
installed CUDA stacks passed. Every required 8,192-policy comparison
cleared its target in both fresh processes. Forced Pallas was 6.11–8.70×
as fast as ordinary JAX on probability and 4.16–6.12× on combined solves.
It was 2.39–3.87× as fast as the best eligible JAX scan on those workloads.
The handwritten prototype was still faster. No solver fix was needed.
The API, numerical rules, ordinary JAX path and dispatch restrictions
are unchanged.

## Candidate and distribution

Tested `c3ca008fd40b2523e560d0acaa32766ee9ebcf3f` on
`perf/gpu-solver-throughput`. The [starting tree][status] contained six
local design notes. [Source hashes][source] cover the package, tests,
benchmarks, tooling, manifests and CI inputs. Each timed process also
reports its revision and Python source hashes.

Both CUDA environments installed the same Python 3.12 build of
`jact-0.1.18-py3-none-any.whl`, SHA-256
`54c2e131cfa39de19d262426ae953e237a121080bb1baeee46791e4296caaca7`.
[Archive checks][dist] compared all 28 package files, including `py.typed`
and `agents/jact/SKILL.md`, byte for byte with the checkout in both wheels,
both sdists and the two installed CUDA packages. They also checked sdist
metadata inputs and exclusions. A [clean build][release] from
`git archive HEAD` passed the [release checklist](../../RELEASING.md)
local no-isolation build and Twine checks without clearing existing build
directories. Archive hashes can differ across builds. This was local
validation only. No version bump, publication or tag.

| CPU environment | Full suite | Clean wheel consumer | Build and Twine |
|---|---|---|---|
| [Python 3.10.22, JAX 0.6.2][cpu310] | 489 passed, 120 skipped | Pyright passed | Wheel and sdist passed |
| [Python 3.12.9, JAX 0.12.1][cpu312] | 489 passed, 120 skipped | Pyright passed | Wheel and sdist passed |

The CPU suites used editable installs with `JAX_PLATFORMS=cpu`. Each
skipped 106 CUDA cases, 12 CUDA x64 cases and two interpreter cases that
require multiple CPU devices and a supported JAX version. Repository
Pyright 1.1.414 reported zero errors or warnings on Python 3.12 and
Ruff 0.17.7 passed `src tests`.

## CUDA qualification

The [host][host] had eight Xeon Gold 5315Y vCPUs and one [RTX A4000][device],
16,376 MiB, compute capability 8.6, driver 535.183.01. Both environments
used Python 3.12.9, NumPy 2.1.3 and SciPy 1.15.2. JAX, jaxlib, the CUDA 12
plugin and PJRT all matched the indicated version. Both installations
passed `pip check` and the wheel import assertion. Pytest ran with
`-o pythonpath=` and `--require-cuda` for the two GPU suites.

| JAX stack | CUDA runtime wheel | Forward and plan | x64 and plan | Three logical CPUs |
|---|---|---|---|---|
| [0.4.38][cuda438] | [12.4.127][pins438] | 231 passed, 2 skipped | 43 passed | 4 passed, 2 deselected |
| [0.7.2][cuda72] | [12.9.79][pins72] | 231 passed, 2 skipped | 43 passed | 4 passed, 2 deselected |

Counts are per invocation. Both GPU invocations include planning tests.
The two skips were interpreter-only cases. Both ran with the padding
checks under `XLA_FLAGS=--xla_force_host_platform_device_count=3`.
The two deselected tests there ran on the physical GPU.

- **Native forward.** The [conformance suite](../../tests/test_pallas.py)
  observes engine calls. The compiled reuse test executes two Triton
  stages twice with different inputs. Cases cover stage boundaries through
  720 steps, 4,096-step moving cohorts, recurrent and absorbing graphs,
  exact durations, non-unit and zero masses, shared payments, events,
  limits, structured callbacks, all built-in reducers and forward maps.
  The [placement suite](../../tests/test_pallas_sharding.py) exercised
  explicit count and order on one physical GPU.
- **Precision.** The [x64 suite](../../tests/test_gpu_precision.py) compares
  double results at `rtol=1e-11`, `atol=1e-13`, tests mixed inputs and tiny
  hazards, and rejects mismatched grids and unsupported dtypes. Automatic
  solves stay on JAX with x64 enabled.
- **Rejection and fallback.** The [planning suite](../../tests/test_execution_plan.py)
  checks custom reducers, transformed calls and CPU-only import. Forced
  Pallas rejects custom reducers, unsupported operations, incompatible
  stacks and derivatives. Auto keeps the entire solve on JAX outside the
  [measured eager envelope](../../docs/api_spec.md#experimental-pointwise-gpu-solver),
  including all 0.7.2 calls. The [GPU tests](../../tests/test_pallas.py)
  spy on both dispatch paths and check that simulated launch failures surface.
- **Benchmark-only hybrids.** The fitted and grouped controls combine
  JAX evaluation with Pallas, the snapshot control runs a JAX reducer,
  and the fitting control uses the existing checkpointed JAX derivative.
  None establishes native differentiation or extends dispatch.

## Measurement protocol

Follow the [handoff](../design/gpu_stabilization_handoff.md) from the
checkout root. Here the system Python 3.12 lacked `ensurepip` and the
Python 3.10 symlink was stale. We used uv to provision CPython 3.10.22
and create fresh environments under `/dev/shm`, bootstrapped pip using
`pip --python`, and unset `PYTHONPATH` and the host CUDA 11.7
`LD_LIBRARY_PATH`. The 0.4.38 offline cache lacked cuDNN, so pip fetched
the pinned dependencies. Both stacks used the same wheel and all pins
were checked. For each installed environment run

```bash
bash tools/benchmark_cuda.sh "$out/bench-$stack"
JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=0 python "$out/profile_peaks.py" \
    > "$out/bench-$stack/profile-peaks.jsonl"
```

Copy the [supplemental peak script][peakscript] to the new output directory
first. Keep stacks and processes sequential. The [harness](../../benchmarks/compare_solvers.py)
checks the first synchronized result of every variant against ordinary
JAX before timed sampling. It compares PyTree structure (including static
state order and dictionary keys), shapes, dtypes, finiteness and every
leaf. Float32 uses `rtol=3e-5`, `atol=1e-6`. Occupancy checks use absolute
error at most `1e-5` against each policy's initial total. The reducer
controls include totals from 0 to 1.5.

Each process alternates forward and reverse variant order, with three
warmups and 15 synchronized samples per variant for each timing mode.
Resident runs use device inputs. Host round trips include input placement,
the solve, result assembly and output transfer. Blocked controls include
padding, trimming and reassembly. Single-device profiles need no sharded
merge. Round-trip and resident samples are independent.

Compilation includes tracing, lowering and backend compilation, recorded
separately in JSONL. First execution is measured after compilation except
for eager auto, whose first call includes compilation. Break-even rounds
up positive extra compilation cost divided by the resident median saving
against ordinary JAX. No saving or no separate compile measurement gives
no break-even estimate. Shared-process allocator high-water marks accumulate
across variants and cases. Isolated peaks below include inputs and results
and exclude the subsequent reference cross-check. Compiler temporary bytes
are estimates.

## Performance at 8,192 policies and 360 monthly steps

All 16 gates passed on the A4000. Probability records every step including
time zero. Combined records annual probability and a discounted terminal
total. Terminal omits probability and is a control. Each pair shows run 1
and run 2. Times are milliseconds. Speedups divide the comparator's median
by the forced Pallas median. The best eligible JAX scan paired steps and
grew the grid in all gated cases. Growing alone won the 0.4.38 asymmetric
terminal control.

| JAX | Profile | Ordinary | Best JAX | Prototype | Pallas | × ordinary | × best JAX |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.4.38 | Disability probability | 143.34 / 143.43 | 63.71 / 63.81 | 15.12 / 15.18 | 16.48 / 16.61 | 8.70 / 8.64 | 3.87 / 3.84 |
| 0.4.38 | Disability combined | 124.83 / 124.87 | 72.21 / 72.29 | 18.24 / 18.43 | 20.41 / 20.52 | 6.12 / 6.09 | 3.54 / 3.52 |
| 0.4.38 | Disability terminal | 121.02 / 121.02 | 84.00 / 83.98 | 18.35 / 18.05 | 19.48 / 19.43 | 6.21 / 6.23 | 4.31 / 4.32 |
| 0.4.38 | Asymmetric probability | 149.93 / 149.91 | 70.89 / 71.06 | 22.99 / 23.03 | 24.08 / 24.04 | 6.23 / 6.24 | 2.94 / 2.96 |
| 0.4.38 | Asymmetric combined | 125.67 / 125.73 | 78.30 / 78.35 | 24.06 / 23.73 | 29.95 / 29.95 | 4.20 / 4.20 | 2.61 / 2.62 |
| 0.4.38 | Asymmetric terminal | 126.75 / 126.76 | 93.10 / 93.08 | 23.26 / 23.10 | 29.13 / 29.11 | 4.35 / 4.35 | 3.20 / 3.20 |
| 0.7.2 | Disability probability | 143.22 / 143.32 | 63.70 / 63.67 | 15.61 / 15.71 | 16.84 / 16.93 | 8.50 / 8.47 | 3.78 / 3.76 |
| 0.7.2 | Disability combined | 123.73 / 123.73 | 70.32 / 70.46 | 18.49 / 18.47 | 20.47 / 20.40 | 6.05 / 6.06 | 3.44 / 3.45 |
| 0.7.2 | Disability terminal | 121.20 / 121.19 | 79.82 / 79.73 | 18.46 / 18.37 | 19.23 / 19.35 | 6.30 / 6.26 | 4.15 / 4.12 |
| 0.7.2 | Asymmetric probability | 148.60 / 148.75 | 68.74 / 68.83 | 23.30 / 23.31 | 24.29 / 24.35 | 6.12 / 6.11 | 2.83 / 2.83 |
| 0.7.2 | Asymmetric combined | 127.44 / 127.31 | 73.05 / 73.15 | 24.24 / 24.31 | 30.60 / 30.64 | 4.16 / 4.16 | 2.39 / 2.39 |
| 0.7.2 | Asymmetric terminal | 123.41 / 123.52 | 81.96 / 82.10 | 23.36 / 23.53 | 29.60 / 29.79 | 4.17 / 4.15 | 2.77 / 2.76 |

| JAX | Forced Pallas | Resident p95 | Host median | Host p95 | Resident policies/s | Compile | First call | Break-even calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.4.38 | Disability probability | 17.07 / 17.07 | 31.44 / 30.92 | 32.86 / 32.30 | 497,182 / 493,204 | 1,491 / 1,686 | 17.44 / 17.60 | 6 / 8 |
| 0.4.38 | Disability combined | 20.58 / 20.85 | 21.31 / 21.32 | 22.39 / 22.23 | 401,344 / 399,283 | 2,293 / 2,183 | 20.83 / 20.77 | 13 / 12 |
| 0.4.38 | Disability terminal | 19.97 / 19.87 | 19.72 / 19.81 | 20.39 / 20.47 | 420,443 / 421,684 | 1,934 / 1,980 | 19.79 / 19.75 | 10 / 11 |
| 0.4.38 | Asymmetric probability | 24.45 / 24.49 | 39.92 / 38.53 | 43.68 / 39.54 | 340,197 / 340,762 | 2,102 / 2,107 | 24.34 / 24.30 | 9 / 9 |
| 0.4.38 | Asymmetric combined | 32.59 / 32.57 | 30.90 / 31.14 | 33.54 / 33.48 | 273,531 / 273,514 | 2,422 / 2,408 | 30.84 / 30.82 | 14 / 15 |
| 0.4.38 | Asymmetric terminal | 29.62 / 29.63 | 29.70 / 29.90 | 30.36 / 30.35 | 281,254 / 281,373 | 2,716 / 2,469 | 29.92 / 30.27 | 16 / 14 |
| 0.7.2 | Disability probability | 17.03 / 17.12 | 32.84 / 31.60 | 34.85 / 33.06 | 486,377 / 484,016 | 1,703 / 1,676 | 17.57 / 17.32 | 9 / 7 |
| 0.7.2 | Disability combined | 24.36 / 20.73 | 21.33 / 21.20 | 21.72 / 22.08 | 400,290 / 401,487 | 2,185 / 2,193 | 20.52 / 20.58 | 14 / 14 |
| 0.7.2 | Disability terminal | 19.62 / 19.51 | 19.81 / 19.68 | 20.19 / 20.03 | 425,986 / 423,292 | 2,042 / 1,970 | 19.79 / 19.65 | 13 / 13 |
| 0.7.2 | Asymmetric probability | 25.16 / 25.10 | 38.53 / 39.14 | 40.16 / 39.68 | 337,204 / 336,464 | 2,087 / 2,061 | 25.47 / 24.89 | 11 / 10 |
| 0.7.2 | Asymmetric combined | 33.43 / 33.57 | 31.65 / 31.48 | 35.03 / 34.81 | 267,701 / 267,364 | 2,613 / 2,605 | 31.24 / 31.30 | 17 / 17 |
| 0.7.2 | Asymmetric terminal | 30.45 / 30.61 | 30.14 / 30.56 | 31.29 / 31.28 | 276,742 / 274,980 | 2,479 / 2,400 | 30.49 / 30.39 | 18 / 17 |

- **Throughput.** For probability, the lowest speedup over ordinary JAX
  was 6.11× against a 3× target. For combined it was 4.16× against 2×.
  Across those cases host round trips retained 4.06–5.92× over ordinary
  JAX and 2.14–3.44× over the best JAX round trip. Returning 361 snapshots
  costs more than returning 31 and a terminal total.
- **Costs.** The extra compile time paid back in 6–17 calls on the gated
  workloads. The handwritten prototype still beat generated Pallas in
  every main comparison. On gated cases the generated solver took 4–26% longer,
  with the largest gap on asymmetric combined. This gap also existed in
  the [earlier measurements](callback_execution.md#validation-handoff).
  Eager auto on 0.4.38 selected Pallas as required, with first calls of
  1.09–1.84 seconds and warmed medians of 19.95–32.91 ms on the gated
  workloads. Eager timings include dispatch. See [per-run comparisons][csv].
- **Correctness.** Each forced profile had four compiled Triton calls.
  Absolute differences from JAX across the gated runs stayed below
  1.79e-7 for occupancy and 1.44e-6 for the discounted total, within
  the existing absolute plus relative tolerance.
- **History.** Compared with the [callback snapshot][old], the mean of
  the two forced medians moved between −2.5% and +0.1% on the gated
  profiles. For asymmetric combined on 0.4.38 there was only one previous
  result, 30.01 ms. Both new runs measured 29.95 ms. The previously
  unfinished asymmetric terminal repeat also passed. No target was missed.

## Memory and controls

Isolated device allocator peaks in MiB, rounded to two decimals. A range
spans disability and asymmetric profiles. The final column is the Pallas
compiler estimate of temporaries alone. See [0.4.38 peaks][peaks438] and
[0.7.2 peaks][peaks72]. The largest absolute mass error was below
5.37e-7 across all variants.

| Stack and output | JAX | Paired + growing | Prototype | Pallas | Pallas temporary |
|---|---:|---:|---:|---:|---:|
| 0.4.38 probability | 101.94–102.04 | 94.26 | 75.94 | 76.00 | 42.13 |
| 0.7.2 probability | 90.73–90.82 | 102.07–102.30 | 75.94 | 76.00 | 42.13 |
| 0.4.38 combined | 40.04 | 62.82–63.14 | 29.22 | 29.35 | 26.38 |
| 0.7.2 combined | 39.88–40.01 | 51.74–62.95 | 29.22 | 29.35 | 26.38 |

All controls ran twice on each stack. Ranges below span the four resident
medians in ms. [0.4.38 raw data][bench438] and [0.7.2 raw data][bench72]
include the individual samples, first-call and compilation details,
round trips, throughput, output descriptions, errors and memory.

| Control | Ordinary JAX | Forced Pallas | Other results |
|---|---:|---:|---|
| Chain, 17 / 1,024 / 8,192 | 5.69–5.83 / 8.10–8.17 / 72.75–73.72 | 0.40–0.42 / 1.14–1.18 / 7.79–7.82 | Duration-dependent middle state |
| Compact, same counts | 1.98–2.11 / 1.98–2.13 / 2.91–3.11 | 0.08–0.11 / 0.23–0.26 / 1.12–1.14 | Broadcast rates |
| Raw / events / compressed, 1,024 | 16.17–16.84 / 20.40–21.05 / 30.46–31.53 | 2.65–2.81 / 3.24–3.32 / 1.76–1.84 | All three auto decisions used JAX |
| Fitted, width 12, 8,192 | 113.6–113.8 | 32.90–33.03 | Time blocks 62.80–63.14 |
| Fitted, width 32, 1,025 | 67.05–68.09 | 11.40–11.83 | Time blocks 16.15–16.25, padded policy blocks 50.12–50.50 |
| Grouped, width 20, 1,025 | 159.0–160.7 | 15.84–16.04 | Time blocks 148.0–149.2, policy blocks and lookahead 190.0–191.6 |
| 4,096 steps, three policies | 2,144–3,939 | 8.77–9.40 | Full 8,192-slot last stage |
| 4,096 steps with explicit 0.01 cutoff | 49.76–65.64 | 1.36–1.43 | 64 slots, different approximation |
| Nine states and 65 features, 65 policies / two mapped scenarios | 1.07–1.59 / 1.29–1.79 | 0.11–0.17 / 0.10–0.17 | Forward only |

- **Outputs.** At 65 policies and 65 steps all seven reducers and disabled
  probability with cashflows had maximum absolute leaf differences at most
  1.20e-7 in float32 and 5.56e-17 in float64. Custom and gradient controls
  used whole-solve JAX. Separate JAX comparisons of unlimited versus
  limited events (intensity 1.5, payment 2.5, probability 2.0) changed
  occupancy by up to 0.04332 and present value by 0.25997. Those differences
  measure the approximation. Cross-engine checks use identical limits.
- **Fitted models.** Fused execution also won at 1,024 policies with width
  12 and 1,025 with width 4. In the grouped width-20 test the fused
  allocator peak was 2.50 MiB on both stacks. Time blocks peaked at
  678.76 / 762.34 MiB, and policy blocking and lookahead at 170.63 /
  217.42 MiB in stack order. Lookahead gave no consistent advantage.
- **Private hybrids.** The snapshot experiment at 1,024 policies without
  compression took 5.67–6.47 ms against 20.38–21.64 ms for JAX. The public
  custom reducer still uses JAX. At 257 policies, the experimental hybrid
  JVP took 3–5% longer than JAX. Three fitting updates saved only 1–2%.
  The largest probe difference was below 1.20e-7. This provides no basis for a
  public derivative or dispatch change.

## Small-batch timing investigation

The earlier [callback measurements][old] for float32 on 0.4.38 had
65-policy `Tail` medians of 188 / 125 µs and `Full` of 216 / 212 µs.
This sweep gave 210 / 250 µs and 258 / 265 µs. Those earlier headers
identify intermediate sources whose hashes differ from both commits.

For a reproducible check, the [diagnostic runs][diagnostics] used
`benchmark_gpu_outputs.py --repeats 75` with the current comparison
harness against installed wheels of parent `fb4d58d` and candidate
`c3ca008`. Both versions used the same pinned dependencies per stack.
Fresh processes ran in parent, candidate, candidate, parent order with
x64 disabled. Times below are resident medians in µs.

| JAX | Output | Parent | Candidate |
|---|---|---:|---:|
| 0.4.38 | Tail | 182 / 225 | 198 / 211 |
| 0.4.38 | Full | 232 / 224 | 243 / 217 |
| 0.4.38 | DensityProbability | 116 / 142 | 148 / 181 |
| 0.4.38 | MarginalComponents | 146 / 188 | 207 / 203 |
| 0.7.2 | Tail | 203 / 241 | 221 / 189 |
| 0.7.2 | Full | 270 / 248 | 258 / 261 |
| 0.7.2 | DensityProbability | 142 / 143 | 162 / 132 |
| 0.7.2 | MarginalComponents | 122 / 189 | 199 / 192 |

The original Tail and Full gaps did not repeat consistently, but some
other medians were higher in both comparisons. Triton call counts and
compiler temporary sizes matched the parent per output. To reduce
between-process variation we also [paired the compiled executables][paired]
within a process. Run the script from the candidate checkout with the
parent environment's `site-packages` path and order flag `0`, then `1`
in a second process. It compiles each import separately, checks all
outputs against JAX, and alternates 75 synchronized resident samples
after three warmups. The flag swaps the two Pallas positions in the
alternating sequence.

For MarginalComponents, candidate minus parent medians were +10.2 / 0.0 µs
on 0.4.38 and +2.8 / −15.3 µs on 0.7.2. The 0.7.2 differences changed
sign with timing order for all six paired outputs. On 0.4.38 several
small costs persisted, including +9.7 / +7.0 µs for StateProbability.
These host-synchronized measurements cannot isolate a kernel cause.
Keep the small-batch results as a watch item. There is no small-batch
gate or automatic selection here. No tuning or threshold change was
made.

## Scope and next action

Keep automatic selection unchanged. These results cover a single RTX
A4000 on the two pinned CUDA 12 stacks. They do not establish physical
multi-GPU scaling, other hardware, calibrated register spills or native
derivatives. The large difference between full and limited 4,096-step
runs gives no reason to introduce an implicit cutoff.

For Phase 2, first capture the current recurrent disability reducer and
cashflow behavior in paired tests. Compare future changes with this
baseline before enabling any new planning or pruning. Phase 2 work has
not started.

## Artifacts

The [evidence directory][all] contains package lists, installation and
test logs, [benchmark commands for 0.4.38][cmd438] and [0.7.2][cmd72],
raw JSONL, [profile comparisons][csv] and the [audit totals][audit].
The two full sweeps contain 204 timed cases and 648 variant results,
with 19,440 synchronized samples plus 52 isolated peak measurements.
The diagnostic reruns are separate. Python environment activation traces
and terminal colors were removed from the setup and test logs.

[old]: ../measurements/callbacks/
[all]: ../measurements/stabilization/c3ca008-20261213T204104Z/
[status]: ../measurements/stabilization/c3ca008-20261213T204104Z/status.txt
[source]: ../measurements/stabilization/c3ca008-20261213T204104Z/source.sha256
[dist]: ../measurements/stabilization/c3ca008-20261213T204104Z/distribution.txt
[release]: ../measurements/stabilization/c3ca008-20261213T204104Z/release-build.log
[cpu310]: ../measurements/stabilization/c3ca008-20261213T204104Z/cpu-3.10.log
[cpu312]: ../measurements/stabilization/c3ca008-20261213T204104Z/cpu-3.12.log
[host]: ../measurements/stabilization/c3ca008-20261213T204104Z/host.txt
[device]: ../measurements/stabilization/c3ca008-20261213T204104Z/device.txt
[cuda438]: ../measurements/stabilization/c3ca008-20261213T204104Z/cuda-0.4.38.log
[cuda72]: ../measurements/stabilization/c3ca008-20261213T204104Z/cuda-0.7.2.log
[pins438]: ../measurements/stabilization/c3ca008-20261213T204104Z/cuda-0.4.38-packages.txt
[pins72]: ../measurements/stabilization/c3ca008-20261213T204104Z/cuda-0.7.2-packages.txt
[peakscript]: ../measurements/stabilization/c3ca008-20261213T204104Z/profile_peaks.py
[csv]: ../measurements/stabilization/c3ca008-20261213T204104Z/profiles.csv
[peaks438]: ../measurements/stabilization/c3ca008-20261213T204104Z/bench-0.4.38/profile-peaks.jsonl
[peaks72]: ../measurements/stabilization/c3ca008-20261213T204104Z/bench-0.7.2/profile-peaks.jsonl
[bench438]: ../measurements/stabilization/c3ca008-20261213T204104Z/bench-0.4.38/
[bench72]: ../measurements/stabilization/c3ca008-20261213T204104Z/bench-0.7.2/
[cmd438]: ../measurements/stabilization/c3ca008-20261213T204104Z/bench-0.4.38.log
[cmd72]: ../measurements/stabilization/c3ca008-20261213T204104Z/bench-0.7.2.log
[audit]: ../measurements/stabilization/c3ca008-20261213T204104Z/audit.txt
[diagnostics]: ../measurements/stabilization/c3ca008-20261213T204104Z/diagnostics/
[paired]: ../measurements/stabilization/c3ca008-20261213T204104Z/diagnostics/paired.py
