# Measured placement selection (M3)

`compile_plan(..., tune=True)` compiles three candidates (no preparation,
preparation under the JAX rule, under the Pallas rule), rejects any that
fail to lower or differ from the reference on the first batch, times the
rest interleaved and keeps the fastest; the winner is cached by structural
key. [`tune.py`](tune.py) then times every candidate on a held-out batch of
different policies. 8,192 policies, 30 years monthly, float32, one RTX
A4000; [raw results](results.jsonl). Held-out medians in ms.

| Workload | Engine | Ordinary | Prepared, JAX rule | Prepared, Pallas rule | Selected / best |
| --- | --- | ---: | ---: | ---: | ---: |
| Income protection | JAX | 108.42 | 83.45 | 83.69 | 1.000 |
| Income protection | Pallas | rejected (does not lower) | 16.42 | 16.57 | 1.009 |
| Disability, shared, limited | JAX | 65.37 | 48.44 | 48.45 | 1.000 |
| Disability, shared, limited | Pallas | rejected (does not lower) | 11.00 | 11.02 | 1.002 |
| 32 trees | JAX | 88.40 | rejected* | rejected* | 1.000 |
| 32 trees | Pallas | 15.31 | rejected* | rejected* | 1.000 |

The two historical tree ratios compare ordinary execution only. Both
prepared candidates failed while hashing literal outputs in analysis.

## Corrected tree comparison

[Fresh results](results-corrected.jsonl) include five tuning samples, ten
interleaved held-out samples, compilation times, scratch and scaled errors.
The runner now fails if a prepared candidate is missing or rejected, or if
ordinary execution fails for trees. The two interpolation workloads still
cannot lower their ordinary search loops to Pallas. Their Pallas reference
is the first prepared plan. All other comparisons use ordinary execution
on the same engine. The device high-water mark is cumulative across cases.

Held-out medians [minimum–maximum] in ms, with the selected plan in bold.

| Workload | Engine | Ordinary | JAX rule | Pallas rule | Selected / best |
| --- | --- | ---: | ---: | ---: | ---: |
| Income protection | JAX | 108.53 [108.08–108.64] | **83.55 [83.31–83.82]** | 83.75 [83.36–83.82] | 1.000 |
| Income protection | Pallas | unsupported | **16.57 [15.86–16.76]** | 16.45 [15.88–16.68] | 1.007 |
| Disability | JAX | 67.01 [65.98–79.37] | 48.87 [48.48–52.74] | **48.87 [48.57–49.34]** | 1.000 |
| Disability | Pallas | unsupported | **11.00 [10.60–19.51]** | 10.96 [10.61–11.43] | 1.003 |
| 32 trees | JAX | **88.49 [88.37–88.65]** | 144.59 [144.54–147.18] | 145.30 [145.18–152.81] | 1.000 |
| 32 trees | Pallas | 15.49 [15.08–20.06] | **15.58 [15.26–18.85]** | 15.75 [14.84–26.12] | 1.006 |

Both prepared tree candidates agreed with ordinary execution on both
batches and engines to within 2e-7 maximum scaled error. Every selection
met the 1.10 target. Preparing the public tree model on JAX added over
56 ms. The Pallas ranges overlap. These data support retaining the
ordinary candidate and keeping dispatch unchanged.

## Keeping pointwise callbacks without cuts

The [compiler suite](../compiler/README.md) exposed unnecessary grid
evaluation of constant callbacks. The [final run](results-retained.jsonl)
kept the original pointwise evaluator wherever no cut was selected.
Same setup and checks as above. Held-out medians [minimum–maximum] in ms.

| Workload | Engine | Ordinary | JAX rule | Pallas rule | Selected / best |
| --- | --- | ---: | ---: | ---: | ---: |
| Income protection | JAX | 109.82 [109.67–109.96] | **83.91 [83.72–84.19]** | 84.13 [83.72–84.28] | 1.0000 |
| Income protection | Pallas | unsupported | **16.93 [16.08–17.12]** | 16.84 [16.26–17.10] | 1.0054 |
| Disability | JAX | 64.81 [64.65–66.54] | **39.29 [39.15–39.40]** | 39.31 [39.22–39.38] | 1.0000 |
| Disability | Pallas | unsupported | **10.87 [10.77–11.00]** | 10.88 [10.77–10.98] | 1.0000 |
| 32 trees | JAX | 88.61 [88.46–88.92] | **87.86 [87.68–88.03]** | 89.18 [89.08–89.53] | 1.0000 |
| 32 trees | Pallas | 15.68 [15.34–15.73] | **14.77 [14.50–14.91]** | 15.34 [15.19–15.39] | 1.0000 |

All six selections used the JAX placement rule, including the three
forced Pallas executions. Backend selection was fixed throughout.
The largest selection penalty was 0.55% rounded up. Both preparations
of the tree model agreed with ordinary execution to within 2e-7 scaled
error. The earlier substantial JAX penalty for prepared trees did not
recur. These measurements do not establish a general winner.

## Cost of tuning over many batches

20 December 2026 · RTX A4000 · JAX 0.7.2 on CUDA 12 · `ecfa6bb`

[`reuse.py`](reuse.py) prices tuning against choosing a candidate ahead.
Each fresh process builds one plan for a workload and engine from
`tune.py`, with the persistent compilation cache disabled. It either
tunes, or compiles only one candidate. It times construction (tracing and
cold compilation), the first batch (which includes selection when tuning)
and ten held-out batches through `plan.run`. The total for N batches is
estimated as setup + (N − 1) × warm median. Two passes ran in sequence.
[Setups, medians and crossovers](reuse-tables.md) come from the [raw
records](reuse.jsonl).

**Tuning cost 1.8–8.3 s more than one candidate.** Its setup took
3.6–12.4 s against 1.7–4.4 s. It selected a prepared candidate in all
twelve runs, using the JAX rule in nine.

**Preparation is the choice that pays; the rule is not.** On JAX either
prepared candidate saved 23–29 ms per batch over ordinary execution for
income protection and disability. It beat ordinary from 1–10 batches;
tuning needed 128–195, since it pays for three compilations. The two
rules differed by at most 2.3 ms (5%) within a pass. The same preselected
candidate varied by up to 5.3 ms (12%) between passes: the JAX-rule
disability plan took 42.92 and 48.20 ms, and 45.22 ms when tuning chose it. Against the faster
preselected prepared candidate of each pass, tuning needed 2,669–20,164
batches or never paid. At 8,192 policies 2,669 batches are about 22
million policies.

**Trees gain nothing from either choice.** Ordinary and prepared plans
were within 3% of each other on both engines. The faster prepared
candidate beat ordinary from 1–202 batches or never, depending on the pass.

A reuse-aware choice therefore needs the expected batch count only to
decide whether to prepare, not which rule to prepare under. On JAX,
preselecting preparation recovered its setup within ten batches on the
two interpolation workloads; on Pallas their ordinary plans do not lower. Automatic selection and the `tune` default are
unchanged.

Limitations: three workloads at 8,192 policies; two passes; warm times
include input transfer through `plan.run`; the `prepared` candidate that
`prepare=True` selects without tuning was not timed.
