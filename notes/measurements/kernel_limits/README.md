# Persistent kernel limits (M2, Experiment B)

See the [19 December validation](validation.md) for per-stage schedules,
independent preparation candidates, payment projection and cold plan
reuse. The earlier measurements below use their original configurations.

The [projection report](projection.md) adds chunked payment rates, which
cut compilation at many components from minutes to seconds, and a generic
exposure projection. The [hazard report](hazards.md) keeps the cohorts in
memory and chunks every grid output, which removes the spills from eight
states and beats JAX by about 4× at twelve and sixteen.
The [steps-per-pass report](steps-per-pass.md) shows that cohort traffic
costs only 10–20% of a chunked solve, so advancing the cohorts several
steps per pass did not pay.
The [one-stage report](one-stage.md) runs every step in one kernel when
the cohorts are in memory, which cut compilation 4–7×.
The [occupancy report](occupancy.md) shows that more resident warps are
worth about 2% to a chunked sweep, and that ptxas already picks the best
register budget.
The [prepared-sweeps report](prepared-sweeps.md) finds that preparation
leaves chunked sweeps unchanged and bounds what duration tables could gain.

The [sweep](../../../benchmarks/benchmark_kernel_limits.py) compares forced
Pallas with ordinary JAX on the same pointwise models. It varies one axis at
a time around a recurrent disability baseline: two duration-resolved states
in a ring, an absorbing death, 360 monthly steps, 8,192 policies and one
benefit. Each solve returns annual occupancy and discounted terminal
payments. The axes are as follows.

* **States.** 1, 2, 4, 8 or 16 duration-resolved states in a ring, each
  with a duration-dependent exit to death.
* **Steps.** 120 to 1,440 monthly steps.
* **Width.** A three-state disability model whose onset rate is a joint
  neural predictor of attained age and duration with 4 to 64 hidden units.
* **Batch.** 256, 1,025, 4,097, 8,192 or 32,768 policies. The second and
  third are uneven.
* **Components.** 0, 4, 16 or 32 cashflow components, each returned as its
  own terminal stream.

The [December 17 runs](sweep-8192.jsonl) used ten interleaved samples per
engine on one RTX A4000 with JAX 0.7.2. The float32 run compared every leaf
with JAX within 2.3e-5. A [float64 control](sweep-float64-1025.jsonl) at
1,025 policies compared within 2.1e-14. Warm medians [minimum–maximum] are
in ms. Speedup is the JAX median over the Pallas median. Registers and
spill bytes per thread are the kernel's static estimates from `explain`,
not compiler measurements.

## Float32, 8,192 policies unless the axis says otherwise

| Axis | Value | JAX | Pallas | Speedup | Pallas compile (s) | Registers | Spill bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| states | 1 | 4.31 [4.16–4.44] | 1.94 [1.92–1.98] | 2.22 | 0.2 | 10 | 0 |
| states | 2 | 122.82 [122.45–123.22] | 17.87 [17.32–18.66] | 6.87 | 1.7 | 260 | 20 |
| states | 4 | 261.69 [261.40–261.88] | 35.40 [34.42–36.75] | 7.39 | 3.2 | 484 | 916 |
| states | 8 | 561.63 [560.60–562.32] | 244.29 [241.57–246.76] | 2.30 | 7.6 | 932 | 2,708 |
| states | 16 | 1,120.66 [1,118.44–1,122.97] | 1,262.98 [1,256.09–1,267.77] | 0.89 | 30.9 | 1,828 | 6,292 |
| steps | 120 | 15.95 [15.82–16.03] | 3.47 [3.39–3.50] | 4.60 | 0.7 | 68 | 0 |
| steps | 360 | 123.55 [123.37–123.76] | 19.41 [18.82–20.10] | 6.36 | 1.7 | 260 | 20 |
| steps | 720 | 477.72 [477.28–478.21] | 80.20 [79.70–80.61] | 5.96 | 2.2 | 260 | 20 |
| steps | 1,440 | 1,835.60 [1,834.39–1,839.89] | 325.60 [322.22–340.59] | 5.64 | 2.9 | 260 | 20 |
| width | 4 | 483.92 [481.61–486.40] | 31.92 [30.77–32.78] | 15.16 | 2.4 | 436 | 724 |
| width | 16 | 627.80 [623.68–629.17] | 61.98 [61.39–62.98] | 10.13 | 4.2 | 1,396 | 4,564 |
| width | 32 | 930.48 [930.19–931.09] | 144.85 [141.43–148.82] | 6.42 | 7.7 | 2,676 | 9,684 |
| width | 64 | 1,632.57 [1,631.79–1,633.31] | 1,056.75 [1,044.88–1,071.02] | 1.54 | 20.0 | 5,236 | 19,924 |
| batch | 256 | 12.32 [10.43–12.40] | 1.07 [0.91–1.12] | 11.53 | 1.6 | 260 | 20 |
| batch | 1,025 | 16.71 [15.98–16.81] | 2.83 [2.67–2.87] | 5.91 | 1.9 | 260 | 20 |
| batch | 4,097 | 66.90 [66.52–67.44] | 9.79 [9.65–10.15] | 6.84 | 1.6 | 260 | 20 |
| batch | 8,192 | 123.65 [123.30–123.74] | 19.62 [18.97–20.37] | 6.30 | 1.9 | 260 | 20 |
| batch | 32,768 | 466.18 [465.72–466.59] | 80.83 [80.15–82.37] | 5.77 | 1.6 | 260 | 20 |
| components | 0 | 122.32 [121.99–122.56] | 16.73 [16.47–17.09] | 7.31 | 1.8 | 179 | 0 |
| components | 4 | 124.22 [123.81–124.69] | 25.60 [24.76–26.27] | 4.85 | 2.1 | 359 | 416 |
| components | 16 | 176.21 [175.34–177.44] | 59.39 [57.40–62.91] | 2.97 | 5.3 | 947 | 2,768 |
| components | 32 | 205.57 [204.98–205.93] | 301.51 [299.29–303.98] | 0.68 | 15.0 | 1,731 | 5,904 |

## Float64 control, 1,025 policies

| Axis | Value | JAX | Pallas | Speedup | Pallas compile (s) | Registers | Spill bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| states | 1 | 4.99 [4.98–6.00] | 14.24 [14.22–17.14] | 0.35 | 0.2 | 20 | 0 |
| states | 2 | 175.36 [174.25–175.39] | 160.96 [159.77–161.02] | 1.09 | 2.6 | 520 | 1,060 |
| states | 4 | 346.71 [344.42–346.77] | 274.50 [272.44–274.54] | 1.26 | 4.7 | 968 | 2,852 |
| states | 8 | 694.34 [689.98–694.54] | 509.60 [505.79–511.09] | 1.36 | 11.2 | 1,864 | 6,436 |
| states | 16 | 1,378.42 [1,369.61–1,382.05] | 991.99 [976.18–1,004.80] | 1.39 | 31.8 | 3,656 | 13,604 |
| steps | 120 | 26.28 [26.21–26.29] | 26.12 [26.07–26.25] | 1.01 | 0.9 | 136 | 0 |
| steps | 360 | 175.80 [175.43–175.84] | 161.94 [161.24–162.02] | 1.09 | 2.6 | 520 | 1,060 |
| steps | 720 | 656.08 [655.99–656.83] | 567.01 [566.88–567.22] | 1.16 | 3.5 | 520 | 1,060 |
| steps | 1,440 | 2,552.87 [2,529.52–2,571.75] | 2,298.09 [2,192.33–2,324.94] | 1.11 | 4.9 | 520 | 1,060 |
| width | 4 | 794.82 [794.77–794.91] | 256.05 [255.90–258.01] | 3.10 | 4.0 | 872 | 2,468 |
| width | 16 | 1,268.57 [1,264.86–1,268.94] | 539.79 [526.06–540.02] | 2.35 | 9.0 | 2,792 | 10,148 |
| width | 32 | 1,878.47 [1,871.45–1,879.12] | 890.85 [883.27–901.38] | 2.11 | 19.5 | 5,352 | 20,388 |
| width | 64 | 2,893.66 [2,865.62–3,071.80] | 1,634.59 [1,603.77–1,797.95] | 1.77 | 56.4 | 10,472 | 40,868 |
| components | 0 | 150.28 [148.06–157.55] | 126.44 [125.09–129.88] | 1.19 | 1.9 | 358 | 412 |
| components | 4 | 183.65 [183.61–183.75] | 230.22 [230.17–230.25] | 0.80 | 3.5 | 718 | 1,852 |
| components | 16 | 213.98 [213.42–214.14] | 467.38 [465.31–468.09] | 0.46 | 9.9 | 1,894 | 6,556 |
| components | 32 | 263.68 [262.21–263.92] | 773.07 [763.89–779.67] | 0.34 | 27.4 | 3,462 | 12,828 |

## Warps, trees and interacting axes

From the [second](sweep-8192-more.jsonl) and [warp](sweep-8192-warps.jsonl)
runs at 8,192 float32 policies, the table gives the speedup over JAX and
the Pallas warm median in ms. Warps were set through the private
`_physical.WARPS` override. The default is one warp at these widths.

| Case | 1 warp | 2 warps | 4 warps | 8 warps |
| --- | ---: | ---: | ---: | ---: |
| baseline (2 states) | 6.77 (18.20) | 4.81 (25.59) | 3.26 (37.79) | 1.82 (67.80) |
| 8 states | 2.29 (245.21) | 4.89 (115.14) | 3.55 (158.92) | 1.87 (300.99) |
| 16 states | 0.89 (1,259.92) | 1.58 (710.38) | 2.86 (392.05) | — |
| 32 components | 0.68 (301.48) | 1.46 (141.08) | 1.09 (189.51) | — |

Warps should follow register pressure, not grid width. Two or four warps
turned both losing points into wins: 16 states reached 2.86× and 32
components 1.46×. Defaults and dispatch are unchanged.

Unprepared trees on Pallas were 8.09× faster at 8 trees, 6.00× at 32 and
4.31× at 80. Preparing the trees did not help. At 160 trees the kernel
exceeded the 4,096-operation tracing budget (5,470) and was rejected, so
JAX ran that case.

The interacting pairs gave the following speedups:

* 4 states over 1,440 steps: 5.31×.
* 8 states over 720 steps: 1.19×.
* 4 states with 16 components: 1.68×.
* Width 32 over 1,440 steps: 4.72×.

Pressure compounds across axes.

Actual registers and spills come from `ptxas -v` (CUDA 12.9) on the
dumped PTX ([script](ptxas_resources.py), [results](ptxas-resources.jsonl)),
because Nsight Compute 11.7 cannot attach to the CUDA 12 runtime. The
table gives the largest register count and spill stores across the stage
kernels, in bytes per thread.

| Case | Warps | Registers | Spill stores | Static estimate (words, spill bytes) |
| --- | ---: | ---: | ---: | --- |
| 2 states | 1 | 128 | 0 | 260, 20 |
| 4 states | 1 | 255 | 12 | 484, 916 |
| 8 states | 1 / 2 / 4 | 255 | 1,204 / 72 / 4 | 932, 2,708 / 468, 852 / 236, 0 |
| 16 states | 1 / 2 / 4 | 255 | 5,900 / 1,712 / 308 | 1,828, 6,292 / 916, 2,644 / 460, 820 |
| 32 components | 1 / 2 / 4 | 255 / 255 / 168 | 1,252 / 384 / 0 | 1,731, 5,904 / 883, 2,512 / 459, 816 |
| width 4 | 1 | 135 | 0 | 436, 724 |
| width 32 | 1 | 255 | 312 | 2,676, 9,684 |
| width 64 | 1 | 255 | 2,848 | 5,236, 19,924 |

Kernels that win clearly spill a few hundred bytes per thread at most. The
losing points spilled 1,252–5,900 bytes with one warp. The warp counts
that rescued them brought spills down to 308–384 bytes. Actual spill is
a better guide than the static estimate, which overstates it severalfold.
A spill bound of about 400 bytes picks the best measured warp count for 8
states (2), 16 states (4) and the baseline (1), and it permits 2 for 32
components. A rule of this kind needs validation on more workloads before
it replaces the width-based default.

## Held-out warp validation

On 18 December we tested the smallest of 1, 2 and 4 warps whose maximum
stage spill stores were at most 400 bytes per thread. If none qualify,
the rule makes no selection. We fixed the threshold from the earlier
sweep and chose three new sizes on the same RTX A4000. Each configuration
ran in a fresh process with 8,192 float32 policies and 360 monthly steps.
The [driver](validate_warps.py) checked occupancy and terminal payments
against JAX, interleaved ten warm samples per engine after three warmups,
then ran `ptxas -v` on the dumped PTX. It checked the stage count against
the number of Triton calls. The [raw records](warp-validation.jsonl)
include compilation with dumping enabled, which adds overhead.

Each cell gives maximum spill stores and Pallas median [minimum–maximum]
in ms. The penalty compares the selected median with the fastest median
in the row.

| Case | 1 warp | 2 warps | 4 warps | Selected | Fastest | Penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| states 6 | 332 B, 57.73 [55.21–60.90] | 0 B, 78.12 [77.40–78.46] | 0 B, 104.72 [102.73–106.74] | 1 | 1 | 0.0% |
| components 20 | 800 B, 85.19 [83.87–87.46] | 0 B, 78.36 [76.30–79.71] | 0 B, 125.91 [124.02–129.52] | 2 | 2 | 0.0% |
| width 40 | 684 B, 322.35 [316.85–327.32] | 328 B, 172.26 [168.66–176.01] | 0 B, 229.86 [226.37–234.30] | 2 | 2 | 0.0% |

The rule picked the fastest measured count in all three cases. The
warm ranges for the winner and runner-up were disjoint in each case.
The largest absolute difference from JAX across all nine runs was
1.15e-5 or less. At width 40 the rule cut the median by 46.6% from
one warp. Eliminating spills entirely with four warps cost 33.4% over
two warps on that workload.

These results support testing the rule as a way to stop a warp search
early on this GPU. They do not establish 400 as a unique cutoff.
The compiler counts are available only after compilation, and the
static estimates from `explain` cannot be substituted directly.
The sweep does not test other GPU architectures or the cost of tuning
relative to expected plan reuse.

Reproduce from the root with the [pinned environment](../../design/roadmap.md#environment-and-verification).

```bash
d=notes/measurements/kernel_limits
PYTHONPATH=src:benchmarks:. python "$d/validate_warps.py" > /tmp/warp-validation.jsonl
python "$d/warp_report.py" < /tmp/warp-validation.jsonl
```

## Runtime stage traces

On 18 December we traced the nine held-out configurations on the RTX
A4000 using [JAX profiling](profile_stages.py). Each fresh process
checked annual occupancy and terminal payments against JAX, warmed the
compiled Pallas solve three times in total and traced five synchronized
solves. The [records](stage-traces.jsonl) include each stage duration
and the theoretical occupancy reported by the CUDA trace. The table
gives medians [minimum–maximum] in ms. We sum the first three stage
durations within each solve before taking statistics. These durations
exclude other kernels and host work. Use the unprofiled measurements
above for end-to-end comparisons.

| Case | Warps | Widths 64–256 combined | Width 512 | Width 512 theoretical occupancy |
| --- | ---: | ---: | ---: | ---: |
| states 6 | 1 | 29.10 [27.94–29.60] | 27.96 [27.79–28.44] | 16.7% |
| states 6 | 2 | 38.06 [36.64–38.25] | 37.23 [35.97–37.44] | 16.7% |
| states 6 | 4 | 62.07 [60.62–62.09] | 39.61 [39.42–39.61] | 25.0% |
| components 20 | 1 | 27.92 [26.66–28.20] | 56.31 [56.11–56.45] | 16.7% |
| components 20 | 2 | 44.37 [42.54–44.51] | 31.96 [31.32–32.15] | 25.0% |
| components 20 | 4 | 76.91 [76.59–77.24] | 45.23 [45.08–45.78] | 33.3% |
| width 40 | 1 | 96.86 [96.08–98.22] | 214.06 [213.96–214.27] | 16.7% |
| width 40 | 2 | 95.45 [94.41–95.98] | 70.57 [70.37–70.82] | 16.7% |
| width 40 | 4 | 135.64 [133.47–136.98] | 86.34 [85.83–88.04] | 16.7% |

All nine comparisons passed with a maximum absolute error of 1.15e-5
or less. At predictor width 40, moving from one to two warps reduced
the final stage from 214.06 to 70.57 ms while theoretical occupancy
stayed at 16.7%. The earlier stages together changed by only 1.41 ms.

With twenty components, two warps saved 24.35 ms in the final stage
but cost 16.45 ms across the earlier stages at the median. Four warps
raised theoretical occupancy again while slowing both parts. With six
states, one warp won both parts despite the final stage's static spills.

### Hardware counters deferred

The driver restricted performance counters to administrators
(`RmProfilingAdminOnly: 1`). Nsight Compute returned `ERR_NVGPUCTRPERM`.
The trace cannot establish achieved occupancy, dynamic spill traffic
or DRAM traffic. On a host with counter access and CUDA 12 compatible
Nsight Compute, [the counter script](profile_counters.sh) targets one
warm Pallas solve per configuration. It requests achieved occupancy,
local load and store sectors, L2 bytes and DRAM reads and writes for
each stage. Local memory traffic can include accesses from sources
other than spills. Compare it with the per-kernel compiler records in
[warp validation](warp-validation.jsonl) before attributing a change
to spills. Counter collection remains unverified on this host.

Run from the root with the pinned environment. The trace commands
write one environment record and one result per file. The archived
JSONL keeps the common environment once.

```bash
d=notes/measurements/kernel_limits
export PYTHONPATH=src:benchmarks:.
out=$(mktemp -d)
for axis in states components width; do
    for w in 1 2 4; do
        python "$d/profile_stages.py" "$axis" "$w" > "$out/$axis-$w.jsonl"
    done
done
bash "$d/profile_counters.sh" "$out/counters"
```

## Warp search and plan reuse

On 18 December we repeated the three held-out shapes and added a
72-component stress test. The [raw records](warp-reuse.jsonl) include
the time to reassemble the dumped PTX with `ptxas -v`. The driver uses
the same device, inputs, JAX checks and warm sampling as the held-out
validation. All four shapes use one warp per stage by default.

All twelve configurations passed the JAX comparison. The largest absolute
error was 3.82e-5 rounded up. Cells show maximum stage spill stores in
bytes per thread and warm median [minimum–maximum] in ms.

| Case | 1 warp | 2 warps | 4 warps | Selected | Fastest | Penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| states 6 | 332 B, 59.40 [57.05–62.11] | 0 B, 80.45 [79.41–81.25] | 0 B, 106.51 [105.29–107.87] | 1 | 1 | 0.0% |
| components 20 | 800 B, 85.89 [84.73–87.70] | 0 B, 79.04 [76.71–80.58] | 0 B, 126.02 [124.13–128.77] | 2 | 2 | 0.0% |
| width 40 | 684 B, 323.17 [316.92–329.32] | 328 B, 172.02 [168.31–176.23] | 0 B, 229.99 [226.69–233.75] | 2 | 2 | 0.0% |
| components 72 | 4892 B, 1553.24 [1551.20–1556.35] | 2212 B, 1219.99 [1214.41–1223.02] | 1216 B, 1136.85 [1131.30–1144.26] | — | 4 | — |

The [report](warp_report.py) models two searches relative to compiling
one warp once. Each search keeps the executable it chooses.

* **Stop at the first qualifying count.** Charge compilation for each
  additional candidate through the first match and inspection for every
  candidate tried, including one warp. If none qualify, retain one warp.
  Add the difference in first-call times. The search makes no trial calls.
* **Time all three.** Charge both extra compilations and one cold call,
  three warmups and ten timed calls per candidate. Estimate each warmup
  at its candidate's median. Serve the first request at the best warm
  median and subtract the default's cold call. This search skips inspection.

Break-even counts are additional calls **after the first request**.
Divide the extra cost by the warm median saving per call and round up.
The estimates exclude process startup, JAX reference checks and host
transfers. Compilation includes tracing, lowering and XLA dumping for
both strategies. Each compile was measured once in a fresh process.
Actual reuse in one process may change the costs. The timed search uses
the same samples to select and estimate savings, so small wins are uncertain.

| Case | Extra compile (s) | Inspection (s) | Saved per call (ms) | Calls to recover | Timed search extra cost (s) | Timed search calls to recover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| states 6 | 0.00 | 1.91 | 0.00 | never | 10.58 | never |
| components 20 | 4.66 | 4.41 | 6.86 | 1322 | 12.80 | 1866 |
| width 40 | 6.76 | 7.00 | 151.15 | 90 | 22.42 | 149 |
| components 72 | 59.11 | 124.70 | 0.00 | never | 113.46 | 273 |

For width 40 the spill rule recovered its cost after an estimated 90
additional calls. With 20 components it took 1,322. Six states already
used the fastest count, so inspection only added cost.

With 72 components even four warps spilled 1,216 bytes per thread.
The rule made no selection and spent an extra 184 seconds. Timing all
three candidates would recover its cost against one warp after 273
additional calls. Even then, JAX took 271.18 [270.15–272.47] ms in
the four-warp comparison, over four times faster than the best Pallas
median. Keep warp search experimental and separate from engine selection.

Reproduce in the pinned environment from the repository root.

```bash
d=notes/measurements/kernel_limits
PYTHONPATH=src:benchmarks:. python "$d/validate_warps.py" --reuse > /tmp/warp-reuse.jsonl
python "$d/warp_report.py" < /tmp/warp-reuse.jsonl
```

## States and payment components together

On 18 December we crossed three ring sizes with two payment counts
at the default warp settings on the same RTX A4000. The [six runs](joint.jsonl)
used 8,192 float32 policies, 360 monthly steps and ten warm samples per
engine. All occupancy and payment leaves agreed within 7.63e-6 absolute
error. Times show median [minimum–maximum] in ms. Calls divide extra
Pallas compilation time by the warm median saving over JAX, rounded up.
They exclude cold execution and assume the saving persists.

| States | Components | JAX | Pallas | Speedup | Calls to recover compilation |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 243.56 [243.14–243.92] | 53.02 [51.37–56.56] | 4.59× | 19 |
| 4 | 16 | 258.01 [257.54–258.40] | 155.93 [154.23–156.72] | 1.65× | 67 |
| 6 | 8 | 360.40 [359.81–360.97] | 200.21 [197.51–203.85] | 1.80× | 37 |
| 6 | 16 | 368.29 [367.27–369.00] | 365.39 [363.19–367.42] | 1.01× | 4547 |
| 8 | 8 | 479.57 [478.81–480.26] | 322.43 [314.11–324.61] | 1.49× | 68 |
| 8 | 16 | 479.98 [479.30–480.76] | 689.41 [687.55–690.96] | 0.70× | — |

At six states and sixteen components the ranges overlap, so the implied
4,547-call recovery is uncertain. At eight states and sixteen components
Pallas lost by 44%. Each dimension individually fell inside the original
single-axis range. This rules out using those ranges together as a
dispatch criterion. The measurements cover separate component outputs,
which already require explicit selection under the current dispatch rules.

Reproduce with the pinned environment from the repository root.

```bash
PYTHONPATH=src:benchmarks:. python - <<'PY' > /tmp/joint.jsonl
import json
from benchmark_kernel_limits import environment, point

print(json.dumps(environment()), flush=True)
for states in (4, 6, 8):
    for components in (8, 16):
        row = point("combo", f"states-components-{states}-{components}", 8192, 10, "float32")
        print(json.dumps(row), flush=True)
PY
```

## Batch size and step count

The [dispatch sweep](../../../benchmarks/benchmark_dispatch.py) uses the
[original disability and asymmetric profiles](../../../benchmarks/benchmark_gpu.py).
Both start with mass in two recurrent states and have one absorbing sink.
For each profile we crossed 256, 1,025 and 8,192 policies with 120, 360
and 720 monthly steps, including the uneven 1,025-policy batch.
Each pair has three output layouts.

* **Probability** records monthly state occupancy.
* **Combined** records annual state occupancy and a discounted terminal
  total for the disability benefit and both death transitions.
* **Terminal** returns only that total.

The [full comparison](dispatch.md) and [raw samples](dispatch.jsonl)
cover one RTX A4000 with float32 and JAX 0.7.2. Automatic selection
requires [JAX 0.4.38](../../../src/jact/_gpu_compat.py), so we forced
Pallas and compared it with ordinary JAX. No preparation or warp search
was used. The [comparison harness](../../../benchmarks/compare_solvers.py)
checks each output against JAX and checks occupancy sums on both engines
before timing. It alternates engine order for three warmups and ten
synchronized rounds with resident inputs. Each executable was compiled
once with the persistent compilation cache disabled. Recovery estimates
divide extra compilation time by the warm median saving, rounded up.
They exclude first execution. The raw file records cold execution and
compiler scratch separately. Allocator peaks accumulate across the run.

All 54 comparisons passed. Maximum absolute differences were 5.97e-8
or less for monthly occupancy and 1.91e-6 or less across the payment
layouts. In each comparison the slowest warm Pallas call was faster
than the fastest JAX call. Each range below spans the six combinations
of profile and output at a fixed batch and horizon.

| Policies | Steps | JAX compile (ms) | Pallas compile (ms) | Warm speedup | Calls to recover compilation |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 120 | 601–874 | 657–968 | 8.59–12.13× | 8–57 |
| 256 | 360 | 608–823 | 1,457–2,243 | 7.49–12.14× | 73–138 |
| 256 | 720 | 663–990 | 1,925–3,021 | 3.85–7.92× | 65–140 |
| 1,025 | 120 | 636–886 | 604–914 | 5.28–6.72× | 0–61 |
| 1,025 | 360 | 650–911 | 1,399–2,255 | 4.08–7.16× | 55–113 |
| 1,025 | 720 | 657–986 | 1,896–3,052 | 4.27–8.17× | 22–42 |
| 8,192 | 120 | 634–799 | 609–955 | 4.08–5.95× | 0–18 |
| 8,192 | 360 | 601–896 | 1,368–2,285 | 4.21–8.88× | 7–15 |
| 8,192 | 720 | 623–881 | 1,934–3,119 | 3.95–8.49× | 3–7 |

At 8,192 policies and 360 steps, JAX medians stayed within 1% of the
[historical JAX 0.7.2 runs](../../reflections/gpu_stabilization.md).
The six Pallas medians were 1–5% lower. Four warm ranges include the
historical medians. Both asymmetric payment layouts ran slightly below
their historical medians. These runs cannot establish the cause of the
differences across revisions. The largest relative speedup in
this sweep came at 256 policies and 360 steps, where disability
probability saved only 11.68 ms per call. At 8,192 policies the same
layout saved 127.48 ms, recovering compilation in seven calls versus 73.
Reuse matters for dispatch, particularly at small batches. A zero in
the table means Pallas compiled at least as quickly in that observation.
Repeat compilation in fresh processes before relying on small differences.

The [reuse estimates](dispatch.md#estimated-cost-with-repeated-calls)
include one compilation, the measured first execution and the warm
median for each subsequent call. We used the two portfolio sizes from
the [streaming experiment](../streaming/README.md), rounding up to
whole batches on one executable. These projections exclude transfers,
padding work on the host and aggregation. Each comparison uses the same
batch size on both engines.

Forced Pallas won 4 of 54 single calls, all at 120 steps. We estimate
48 wins at 100,000 policies and 54 at one million. At 8,192 policies
and 360 steps, 13 calls would still leave the asymmetric combined and
terminal layouts about 135 and 133 ms behind JAX respectively. All six
layouts would recover compilation over 123 calls. Use expected reuse
when choosing an explicit engine. Each compile was measured once, so
close results are uncertain.

Reproduce in the [pinned environment](../../design/roadmap.md#environment-and-verification)
from the repository root.

```bash
export PYTHONPATH=src:benchmarks JAX_ENABLE_COMPILATION_CACHE=0
python benchmarks/benchmark_dispatch.py > /tmp/dispatch.jsonl
python notes/measurements/kernel_limits/dispatch_report.py < /tmp/dispatch.jsonl
```

## Findings

**Steps and batch size do not limit fusion.** Both engines grow roughly
quadratically with the step count, because each step advances every
retained cohort. The speedup stays between 4.6 and 6.4 from 10 to 120
years. Across batch sizes from 256 to 32,768 policies, including uneven
batches, it stays between 5.8 and 11.5. The register estimate is flat
beyond 360 steps, because stages widen the cohort ring rather than the
program.

**Carried state limits fusion first.** Each duration-resolved state adds a
cohort vector to every program's carry, and each separately returned
cashflow component adds an accumulator and its payment evaluation. The
speedup holds near 7 up to four states, falls to 2.3 at eight and becomes
a 12% loss at sixteen, where compilation takes 31 s. Separate components
fall from 7.3 with none to 3.0 at sixteen and become a 32% loss at
thirty-two. Absorbing states without payments stay marginal and do not
count against this limit.

**Predictor width degrades gradually.** The speedup falls from 15 at
width 4 to 6.4 at width 32, then to 1.5 at width 64 (compile 20 s).

**Float64 removes most of the advantage on this GPU.** The RTX A4000 runs
double precision at a small fraction of its single-precision rate. Pallas
was at most 1.4× faster across states and steps, 1.8–3.1× faster across
predictor widths, slower with a single state, and slower with four or more
components. Automatic dispatch already requires float32.

**The static estimate does not predict the crossover across axes.**
Sixteen states lose at 1,828 estimated words per thread and thirty-two
components at 1,731, while width 64 still wins at 5,236. The axes stress
different resources: carried cohort vectors and accumulators against
scalar work per cell. This supports the plan's rule not to split kernels on
a static register estimate alone.

## Supported operating region and limitations

On one RTX A4000 in float32, the fused kernel won by at least 2.2× over
these measured ranges. That covered up to eight duration-resolved states,
up to sixteen separately returned components, any measured step count
from 120 to 1,440, any measured batch size from 256 to 32,768, and joint
predictors up to width 32. It lost at sixteen states and at thirty-two
components, and in float64 it rarely helped. These are single-axis results.
On 18 December the maintainer chose
to keep the current automatic dispatch envelope pending further evidence
on interacting workloads (B6).

The compiler reports register allocation and static spill instructions.
Runtime spill traffic, achieved occupancy and DRAM traffic remain
unmeasured because counter access is unavailable.
