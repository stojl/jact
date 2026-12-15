# Tree ensembles: size, leaf updates and grouping

Phase 3.4 asked for three measurements before reusing a placement rule for
trees. The [script](ensemble.py) uses the [ensemble workload](../../../tests/tree_ensemble.py):
the eight-tree XGBoost fixture topology repeated to 32 trees with scaled
leaves, leaf values bound as a runtime operand, and an occupancy query over
30 years of monthly steps. "Each" prepares the trees as written. "Grouped"
sums trees that read the same features (policy, duration, attained age, or
joint) before the link, so preparation could see one expression per
dependency class. [Raw results](ensemble.jsonl) include environment,
source hashes, preparation decisions, scratch and ten interleaved samples
per variant. RTX A4000, JAX 0.7.2, float32, serial.

Warm medians in ms (range), with JAX scratch and prepared bytes:

| Policies | Trees | Ordinary JAX | Each, JAX | Grouped, JAX | Each, Pallas | Grouped, Pallas | Prepared MB (each / grouped) | Prepared arrays |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,025 | 8 | 10.47 | 12.60 | 12.44 | 1.56 | 1.56 | 10.34 / 10.34 | 12 / 12 |
| 1,025 | 32 | 12.66 | 19.40 | 18.65 | 2.95 | 2.75 | 41.38 / 41.36 | 51 / 45 |
| 8,192 | 8 | 86.52 | 91.69 | 92.27 | 10.55 | 10.47 | 82.61 / 82.61 | 12 / 12 |
| 8,192 | 32 | 88.20 | 108.45 | 107.90 | 22.23 | 21.95 | 330.55 / 330.36 | 51 / 45 |

Findings:

* **Larger ensembles.** Ordinary JAX barely grew from 8 to 32 trees
  (86.52 to 88.20 ms at 8,192 policies; scratch stayed near 39 MB). Prepared
  storage grew linearly with the number of trees, to 331 MB, and prepared
  JAX became 23% slower than ordinary JAX. Pallas still benefited from
  preparation (22.23 ms) but doubled its time.
* **Leaf updates at fixed topology.** Replacing every leaf changed
  occupancy by up to 0.018 on the same executable for every variant and
  matched a fresh ordinary solve to 2.4e-7.
* **Grouping by dependency.** Reassociating the sum in user code removed
  six of 51 prepared arrays at 32 trees but saved only 0.06% of prepared
  bytes. Times stayed within the sample ranges except for Pallas at 1,025
  policies (2.75 against 2.95 ms, 7%). The interpolation heuristic cuts
  each tree's expensive comparisons below the sum, so grouping at the
  source cannot merge the per-tree factors. Grouping has to be a compiler
  decision: cut once at the sum of all trees with the same dependency set.

Implications: do not reuse the interpolation placement rule for trees. On
JAX, keep trees in the loop. On Pallas, preparation helps, but its storage
should scale with dependency classes, not trees. Automatic dispatch stays
within the measured envelope.
