# Persistent kernel limits (M2, Experiment B)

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
components, and in float64 it rarely helped. Automatic dispatch is
unchanged. Whether to widen it to this region is a maintainer decision
(B6).

The runs did not record actual register allocation, spill traffic,
occupancy or DRAM traffic. Those need a profiler run kept separate from
timed samples; register and spill counts from `ptxas` are pending.
