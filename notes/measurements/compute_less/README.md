# Computing less: first controlled experiments

20 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12 · `fb2df8a`

These experiments size the categories of computation that a mathematical
compiler could eliminate. They support the
[compute-less roadmap](../../design/compute_less_roadmap.md). Each script
states its method; every record here comes from the script beside it.

Workloads, 8,192 float32 policies and 360 monthly steps (30 years):

* **Income protection.** The [product model](../../../tests/product_workload.py):
  active, disabled and dead, interpolated inception and recovery tables, a
  disabled mortality loading in duration, an escalating benefit after a
  13-week deferred period, premiums and a death lump. Policies start
  active or disabled with exact claim durations. The query records annual
  occupancy and terminal PV by component (or annual flows by state).
  Prepared (`prepare=True`) unless stated.
* **Ring 8 × 16.** Eight duration-resolved states in a ring and sixteen
  payment rates, from the [kernel reports](../kernel_limits/hazards.md),
  written without closure defaults so that every hazard is eligible for
  preparation.

## Where a realistic solve spends its time

[`output_shares.py`](output_shares.py), [records](output-shares.jsonl):

| Income protection | Pallas ms | JAX ms |
| --- | ---: | ---: |
| Occupancy and payments | 16.92 | 85.65 |
| Occupancy only | 14.44 | 73.42 |
| Payments only | 16.08 | 81.00 |
| Occupancy and payments, projection permitted | 16.86 | – |

Payments cost 14–15% of the solve on both engines and occupancy records
5%. About 80% is the transition dynamics: hazards, survival and transfers
for every duration cell and step. Exposure projection projected nothing:
the only grid-state payment, the benefit, reads the clock through salary
escalation.

## Tabulating duration-only subexpressions

[`duration_tables.py`](duration_tables.py), [records](duration-tables.jsonl).
`tables` keeps the existing preparation but also cuts every nontrivial
duration-only value, whether or not the placement heuristic calls it heavy.

| Case | Variant | ms | Compile s | Scratch MB |
| --- | --- | ---: | ---: | ---: |
| Income protection | JAX ordinary | 107.33 | 1.2 | 27.0 |
| | JAX prepared | 85.20 | 1.4 | 50.7 |
| | JAX tables | 88.17 | 1.3 | 62.5 |
| | Pallas ordinary | rejected: `scan` from `jnp.interp` | | |
| | Pallas prepared | 16.29 | 2.8 | 39.8 |
| | Pallas tables | 15.86 | 3.0 | 51.6 |
| Ring 8 × 16 | JAX prepared | 526.75 | 2.4 | 115.5 |
| | JAX tables | 534.67 | 2.7 | 186.3 |
| | Pallas prepared | 104.73 | 2.2 | 143.1 |
| | Pallas tables | 100.76 | 3.3 | 379.1 |

Tables saved 2.6–3.8% on Pallas and cost 1.5–3.5% on JAX. Scratch grew by
up to 2.6×, because every duration cut also needs a table per policy and
step for the exact initial points. On Pallas, preparation is not optional
for table-based models: the unprepared kernel cannot run the `scan` inside
`jnp.interp`. Preparation alone cut the JAX solve by 21%.

## An exact duration domain

[`exact_domain.py`](exact_domain.py), [records](exact-domain.jsonl);
[`exactness.py`](exactness.py), [records](exactness.jsonl). The existing
ring keeps cells up to a duration limit and one tail cell evaluated beyond
it. If every function a state reads is constant beyond that limit, the
ring is exact. The `capped` variant makes the disabled mortality loading
read `min(d, 10)`; recovery is already constant beyond its last knot at
10 years and the benefit beyond 13 weeks.

| Income protection | Full grid | 10-year ring | Saving | Compile s | Scratch MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pallas | 17.18 | 13.68 | 20.4% | 2.7 → 1.1 | 39.0 → 32.4 |
| JAX | 81.39 | 43.83 | 46.1% | 1.2 → 1.1 | 50.7 → 39.1 |

Medians in ms (capped variant; the original model timed the same). In
float64 the capped ring matched the full grid to 1.1e-16 relative error:
exact. On the original model the ring differed by 1.9e-9, because
`exp(-1.5 d)` never becomes constant; there it is an approximation and
must not be applied silently. The two variants differ by 1.5e-8 on the
full grid. In float32 both rings matched to 1.1e-7, the rounding level.

## Limitations

One device; one realistic model; medians of ten samples in one process
per script. The capped variant is a modified model, made to demonstrate a
saturating function; the analysis that would find saturation automatically
does not exist yet.

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification).

```bash
export PYTHONPATH=src:benchmarks:tests:. JAX_ENABLE_COMPILATION_CACHE=0
d=notes/measurements/compute_less
for c in ip 8x16; do python $d/duration_tables.py $c; done > $d/duration-tables.jsonl
for e in pallas jax; do python $d/exact_domain.py $e; done > $d/exact-domain.jsonl
python $d/output_shares.py > $d/output-shares.jsonl
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python $d/exactness.py > $d/exactness.jsonl
```
