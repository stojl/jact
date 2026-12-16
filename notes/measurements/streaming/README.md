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

The comparison of selected against no preparation waits for B2, which
moves automatic preparation into the solve path.
