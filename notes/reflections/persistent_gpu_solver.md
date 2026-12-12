# GPU investigation: keeping duration cohorts local

**The most promising approach for the recurring disability model is to run
many time steps inside each GPU program.** The [prototype](../../benchmarks/benchmark_persistent.py)
uses JAX Pallas with the Triton backend. Both directions between active and
disabled are present, both states have competing exits to dead, and both
carry duration-dependent hazards. No duration limits or reduced precision
were used. The production solver at `77e1434` is the reference.

## Where the time went

For 8,192 policies over 360 monthly steps with annual probability snapshots
and discounted terminal cashflows, a JAX GPU trace of two warmed reference
calls showed 5,262 timed GPU operations per call. By summed GPU duration,
`memcpy128` took 36%, two concatenation fusions took 38%, and the main
reduction fusion took 20%. The grid transport and reductions recur at every
step. Keeping the time loop local to each policy removes most of those
operations. The corresponding staged trace had five GPU operations per call,
four simulation kernels and one output concatenation. These counts describe
the GPU trace, not the number of Python or CUDA host API calls.

## What changes

For a fixed step length, an entry cohort's duration at step `i` is
`(i - j) * dt` where `j` is its slot. The cohorts stay in their slots and
the duration argument advances. The kernel applies the same competing
hazards, midpoint payments and chained transitions as the reference. It
splits surviving inflow between slots `i` and `i + 1`. Initial masses
keep their separate exact starting durations and log survivals. The absorbing
state tracks total mass and its rounding residual.

A Triton program processes one policy. Threads cooperate on the duration
reductions. Keeping the cohort vectors live across the loop avoids explicit
global density reads and writes at each step. Register placement and spills
still depend on the compiler. There are two variants.

- **Single stage** uses one simulation kernel with the full padded width.
- **Growing stages** start at 64 slots. On reaching capacity the program
  writes a checkpoint and the next kernel loads it into a wider vector.
  At 360 steps the widths are 64, 128, 256 and 512 for 63, 64, 128 and
  105 steps respectively. That reduces the number of vector elements
  processed per moving state from 184,320 to 98,752. It discards no
  occupied cohorts. Snapshots can cross stage boundaries.

## Measurements

One RTX A4000, Python 3.12.9, JAX and jaxlib 0.4.38 with CUDA 12, float32.
Each comparison compiles a JIT-wrapped public Jact solve and a Pallas solve,
checks their outputs, then alternates order and synchronizes every call.
Numbers are medians in milliseconds over 15 repetitions after three warmups.
The reference column and speedups are from the paired growing-stage runs.
The single-stage column is from a separate comparison against the same code.
These timings exclude compilation and transferring results to the host.

- **Disability** uses the rates and benefits from `benchmark_absorbing_states.py`.
- **Asymmetric** uses separate onset, mortality and recovery functions with
  non-proportional competing hazards and a three-month payment waiting period.
- **Probability** records every step including time zero. **Combined** records
  annual probabilities plus a terminal present value. **Terminal** returns
  only that present value. Payments include a disability state rate and
  lump sums on both death transitions.

| Profile | Policies | Output | Jact | Single | Growing | Growing speedup |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Disability | 1,024 | probability | 19.19 | 3.21 | 2.07 | 9.27× |
| Disability | 1,024 | combined | 16.73 | 3.85 | 2.40 | 6.98× |
| Disability | 1,024 | terminal | 15.20 | 3.80 | 2.45 | 6.20× |
| Disability | 8,192 | probability | 143.95 | 24.53 | 15.01 | 9.59× |
| Disability | 8,192 | combined | 125.08 | 29.21 | 18.17 | 6.88× |
| Disability | 8,192 | terminal | 121.63 | 28.74 | 18.15 | 6.70× |
| Asymmetric | 1,024 | probability | 22.93 | 4.91 | 2.96 | 7.76× |
| Asymmetric | 1,024 | combined | 20.11 | 5.55 | 3.24 | 6.21× |
| Asymmetric | 1,024 | terminal | 18.33 | 5.44 | 3.20 | 5.73× |
| Asymmetric | 8,192 | probability | 151.44 | 38.93 | 23.26 | 6.51× |
| Asymmetric | 8,192 | combined | 126.95 | 43.17 | 24.97 | 5.08× |
| Asymmetric | 8,192 | terminal | 127.50 | 42.28 | 24.58 | 5.19× |

For every timed configuration the driver checks the output tree, shapes,
finite values and all probability and cashflow elements against Jact
(`rtol=3e-5`, `atol=1e-6`). It also checks total probability against one.
Across the growing-stage runs, maximum absolute errors were
1.79e-07 for probabilities and 1.91e-06 for present values.
The single-stage maxima were 1.79e-07 and 2.38e-06.
Additional comparisons passed around stage boundaries at 63, 64, 65,
127, 129 and 256 total steps, plus a one-step projection.

### Longer projections

For the combined disability solve with 1,024 policies, seven timed repetitions:

| Steps | Jact (ms) | Growing, one warp (ms) | Growing, adaptive (ms) |
| ---: | ---: | ---: | ---: |
| 720 | 68.05 | 8.54 | 8.22 |
| 1,200 | 185.92 | 72.22 | 22.63 |

The default uses one warp through 512 slots, two at 1,024, four at 2,048
and eight from 4,096. This heuristic limits slots per thread on the measured
grids. It has not been tuned on other GPUs. At 1,200 steps, four warps for
every stage took 28.53 ms. The adaptive version took 2.21 s to lower and
compile versus 0.90 s for Jact. Repeated calls matter for amortizing that
cost.

## Lower-risk alternatives in ordinary JAX

I also tried two modifications to the existing scan in temporary source
trees. The table shows warmed speedups relative to the committed solver at
8,192 policies, using 11 synchronized runs after three warmups. The first
two columns use the original recurring disability benchmark. The last uses
the dense three-state `involved` model in `benchmark_solver_kernel.py`.

| Experiment | Probability | Combined | Involved probability |
| --- | ---: | ---: | ---: |
| Two steps per loop | 1.65× | 1.18× | 1.16× |
| Three successive grid widths | 1.42× | 1.41× | 1.36× |
| Both | 2.25× | 1.37× | 1.72× |

Pairing used `unroll=2` on the inner scan for even recording intervals
and on the outer scan for monthly records. It eliminated the large copy
kernels in the combined trace, but increased compiler-estimated temporary
space from 39 to 63 MB. At 1,024 policies the paired combined solve was
essentially unchanged. The grid experiment split records into three scans,
used widths 121, 241 and 360, zero-extended the density between scans and
sliced hazards and payments **after** evaluating callbacks on the original
grid. This preserved callbacks that inspect their entire input. Only
marginal outputs without limits or events were tested. Compiling both
changes for probability took 3.68 s versus 0.75 s. These tradeoffs argue
against enabling either change unconditionally.

## Scope and next decision

The prototype lives entirely in the benchmark. It specializes a forward
solve for a fixed three-state topology, two initial point masses, one age
covariate, scalar pointwise callbacks, one payment function and a single
terminal view. It computes duration midpoints from indices, so roundoff
near discontinuities deserves separate testing. It does not implement
general Jact callbacks, duration-resolved outputs, scheduled or duration
events, arbitrary views, autodiff or sharding.

A production path would need explicit eligibility checks and a fallback
to the existing solver. In particular a callback that reduces over batch
or the entire grid cannot be evaluated independently per policy and
cohort. The next design to test is generating the fixed-size transfer
expressions from the reduced graph, with explicit pointwise callback
semantics and the current solver as a numerical oracle.

## Reproduce

Run from the repository root with a matching CUDA-enabled JAX installation.
The benchmark is outside the package and adds no runtime dependency.

```bash
export PYTHONPATH="$PWD/src"
for profile in disability asymmetric; do
    python benchmarks/benchmark_persistent.py --profile "$profile"
    python benchmarks/benchmark_persistent.py --profile "$profile" --staged
done
python benchmarks/benchmark_persistent.py --staged --batches 8192 \
    --scenarios combined --trace-dir /tmp/jact-profiles
python benchmarks/benchmark_persistent.py --staged --batches 1024 \
    --scenarios combined --horizon 100 --repeats 7
```

Omit `--staged` for one simulation kernel or set `--warps 1` to hold
the warp count fixed. Each JSON row includes compile times in reference
then prototype order, maximum absolute errors, and synchronized medians.
