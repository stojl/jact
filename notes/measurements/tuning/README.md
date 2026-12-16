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

Every selection was within 1% of the best held-out candidate (target 10%).

\* **Open defect.** Both prepared candidates of the public 32-tree model
failed to compile with `unhashable type: 'Literal'`. The same trees bound
by hand (`tests/tree_ensemble.py`) and a reduced trace of the public form
both work, so the failure lies in the plan-level path (`prepare_plan` and
region analysis); it was not located before the session ended.
