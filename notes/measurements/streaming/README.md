# Aggregate-only portfolio streaming (Experiment C, A4)

Measured on 16 December 2026 on the working tree based on `dc29d92`, one RTX
A4000 (driver 535.183.01), JAX 0.7.2 with the pinned CUDA packages,
float32. Raw results with environment and source hashes:
[results.jsonl](results.jsonl) and [results-repeat.jsonl](results-repeat.jsonl).
Runner: [benchmark_portfolio_stream.py](../../../benchmarks/benchmark_portfolio_stream.py).

## Workload

The [group income protection model](../../../tests/product_workload.py),
30 years at 12 steps per year, annual snapshots, engine `jax` (its
interpolation does not lower to Pallas). One query: aggregate occupancy,
discounted present value of all payments (terminal) and the expected
number of claim inceptions (terminal). The plan is compiled with
`policy_results=False`, so the executable returns only sums over valid
policies. Policies arrive as host chunks of 65,536 generated with NumPy;
the shared rate tables are transferred once and stay resident. Batch size
8,192.

Each portfolio size runs in a fresh process, so the allocator peak belongs
to that size. Before timing, the aggregate sums of the first chunk are
checked against a plan that keeps per-policy results (largest differences:
0.52 in occupancy sums near 49,000, relative 1e-5 from float32 summation
order; 0 in present value; 0.002 in claims).

## Results

Seconds; two runs each. Phases come from a synchronized replica of
`CompiledPlan.stream`: host slicing, transfer of one batch, compute of one
batch and addition of its sums, each followed by a device synchronization.
"Stream" is the unsynchronized end-to-end call.

| Policies | Batches | Compile | Stream | Host | Transfer | Compute | Aggregate | Peak device bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 13 | 1.12, 1.12 | 1.37, 1.39 | 0.020, 0.019 | 0.012, 0.009 | 1.25, 1.27 | 0.003, 0.003 | 39,417,088 |
| 1,000,000 | 123 | 1.14, 1.12 | 12.09, 12.23 | 0.19, 0.18 | 0.14, 0.10 | 12.04, 12.36 | 0.035, 0.033 | 39,417,088 |

* One compilation served every batch; the executable count is the batch
  count plus the eight batches of the correctness probe.
* Peak device memory is identical at both sizes: it depends on the batch
  and chunk size, not the portfolio. After the run 0.4–0.5 MB remain in use
  (the resident tables and sums).
* Compute is 99% of the stream time, about 98 ms per batch of 8,192
  policies over 360 steps. Transfer, host slicing and aggregation together
  stay under 3%.
* The last batch of each chunk is padded; chunks that are multiples of the
  batch size avoid that work (here 65,536 = 8 × 8,192).

## Preparation comparison

[Fresh results](comparison.jsonl) use the same portfolio and query. Run
the script once with defaults, once with `--prepare` and once with
`--prepare --engine pallas`. Each row is a single synchronized breakdown
and a separate end-to-end stream in a fresh process. Times are seconds.
Compute includes automatic preparation, solving and within-batch reductions
in one executable. Aggregate measures addition across batches. Host peak
is Linux process peak RSS including compilation and validation. Device
peak includes the ordinary JAX per-policy reference probe. MB are decimal.

| Mode | Policies | Compile | Stream | Policies/s | Host | Transfer | Compute | Aggregate | Host MB | Device MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JAX | 100,000 | 1.50 | 1.59 | 62,705 | 0.035 | 0.015 | 1.28 | 0.006 | 899 | 39.61 |
| JAX | 1,000,000 | 1.72 | 13.58 | 73,663 | 0.380 | 0.304 | 13.57 | 0.158 | 900 | 39.61 |
| Prepared JAX | 100,000 | 2.02 | 1.84 | 54,462 | 0.025 | 0.015 | 1.73 | 0.006 | 903 | 69.64 |
| Prepared JAX | 1,000,000 | 1.96 | 16.54 | 60,456 | 0.206 | 0.138 | 16.43 | 0.051 | 901 | 69.64 |
| Prepared Pallas | 100,000 | 2.93 | 0.34 | 291,100 | 0.019 | 0.016 | 0.25 | 0.003 | 904 | 70.40 |
| Prepared Pallas | 1,000,000 | 3.03 | 2.55 | 392,352 | 0.180 | 0.156 | 2.33 | 0.039 | 904 | 70.40 |

One compilation served both first-chunk probes and all 13 or 123 timed
batches. Raising recovery rates by 20% changed first-chunk present value
from 1,628,518,144 to 1,299,536,896 in every mode. Updated sums passed
comparison with ordinary JAX. All modes reported 24,795,705,344 present
value and 289,549.0625 claims at one million policies. Memory stayed
approximately flat as portfolio size increased tenfold. CPU regression
workers were active during some runs, so host timings may reflect
contention. These single observations do not establish timing variability.

## Final streaming comparison

[Repeat with the final evaluator](retained.jsonl), after the CUDA
regressions finished. Each row has three end-to-end streams and a
separate synchronized breakdown. Median [minimum–maximum] in seconds.
The phase definitions and memory accounting above apply. The synchronized
replica also checks every aggregate leaf against the last stream.

| Mode | Policies | Compile | Stream | Policies/s | Host | Transfer | Compute | Aggregate | Host MB | Device MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JAX | 100,000 | 1.21 | 1.27 [1.27–1.38] | 78,841 | 0.023 | 0.022 | 1.26 | 0.004 | 898.4 | 39.61 |
| JAX | 1,000,000 | 1.14 | 12.25 [12.16–12.53] | 81,616 | 0.208 | 0.148 | 12.43 | 0.044 | 897.8 | 39.61 |
| Prepared JAX | 100,000 | 1.51 | 0.98 [0.98–1.06] | 102,386 | 0.022 | 0.016 | 0.96 | 0.005 | 903.0 | 69.64 |
| Prepared JAX | 1,000,000 | 1.42 | 9.20 [9.18–9.26] | 108,728 | 0.200 | 0.133 | 9.19 | 0.049 | 903.4 | 69.64 |
| Prepared Pallas | 100,000 | 2.88 | 0.24 [0.24–0.31] | 421,886 | 0.021 | 0.016 | 0.22 | 0.004 | 903.6 | 70.40 |
| Prepared Pallas | 1,000,000 | 2.86 | 2.21 [2.19–2.27] | 452,978 | 0.178 | 0.136 | 2.08 | 0.036 | 904.4 | 70.46 |

All modes matched ordinary JAX for present value, claims and final
occupancy at both sizes, including the updated recovery probe. Each plan
compiled once, with 16 probe executions plus three passes over the
portfolio. Phase timings include preparation in compute. The end-to-end
runs allow overlap, so the phase times need not sum to the median.
