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

## Grouping as a compiler decision

Automatic preparation now adds the terms of a scalar sum that share their
dependencies (time, duration, policy) first, then cuts once at each class
sum whose terms are expensive. A second placement rule for JAX prepares
time- and duration-dependent values only when they contain a lookup such
as interpolation, so trees stay in the loop there while interpolated
tables are still prepared. [`ensemble.py`](ensemble.py) now compares one
prepared value per tree ("tree", the sum in written order), per dependency
class ("class") and the JAX rule ("placed"). [Raw results](ensemble-grouped.jsonl);
same hardware and protocol as above.

| Policies | Trees | Ordinary JAX | Tree, JAX | Class, JAX | Placed, JAX | Tree, Pallas | Class, Pallas | Prepared MB (tree / class / placed) | Arrays |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,025 | 8 | 10.33 | 12.43 | 11.56 | 10.17 | 1.53 | 1.41 | 10.34 / 5.91 / 0.01 | 12 / 8 / 3 |
| 1,025 | 32 | 12.46 | 19.28 | 14.69 | 11.18 | 2.87 | 1.89 | 41.38 / 14.78 / 0.04 | 51 / 20 / 9 |
| 8,192 | 8 | 86.43 | 91.61 | 94.07 | 86.84 | 11.08 | 9.69 | 82.61 / 47.22 / 0.10 | 12 / 8 / 3 |
| 8,192 | 32 | 88.14 | 108.05 | 94.39 | 87.76 | 23.74 | 15.91 | 330.55 / 118.01 / 0.29 | 51 / 20 / 9 |

* **Pallas.** Grouping cut prepared storage by 64% at 32 trees and the
  8,192-policy median by 33% (23.74 to 15.91 ms; ranges 21.44–25.83
  against 14.88–16.42).
* **JAX.** The JAX rule matched ordinary JAX within its range at 8,192
  policies (87.76 against 88.14 ms at 32 trees) and was faster at 1,025
  (11.18 against 12.46 ms), preparing only policy-only values (0.29 MB).
  Grouped preparation with the Pallas rule stayed slower than ordinary JAX.
* **Leaf updates** still reuse every executable (maximum error 3.6e-7
  against a fresh ordinary solve).
* **What remains per tree.** Of the 118 MB at 32 trees, 106 MB are nine
  exact-duration arrays: the duration class plus eight duration-only
  sub-branches inside the four joint trees, which the heuristic still cuts
  separately because the joint trees cannot be prepared as a class.
  Deciding whether those sub-branches are worth their storage needs the
  measured cost model.

## Duration splits evaluated by region (B5, B6)

The analysis now finds values that read duration only through comparisons
with constants or parameters ([`_analysis.regions`](../../../src/jact/_analysis.py)).
Such a value is constant between its thresholds, so instead of a
policy-by-step array of exact-point values the compiler stores the sorted
thresholds, the value inside each interval and the value at each threshold,
and an exact point counts the thresholds below its duration (on JAX and in
the Pallas kernel). In the 32-tree fixture all nine exact-duration cuts
qualify, with 3 distinct split thresholds among them. Same protocol and
hardware as above; [raw results](ensemble-regions.jsonl).

| Policies | Trees | Ordinary JAX | Tree, JAX | Class, JAX | Placed, JAX | Tree, Pallas | Class, Pallas | Prepared MB (tree / class / placed) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,025 | 8 | 10.43 | 10.94 | 10.50 | 10.23 | 1.60 | 1.41 | 4.44 / 1.48 / 0.01 |
| 1,025 | 32 | 12.56 | 15.54 | 14.21 | 11.36 | 3.38 | 1.93 | 17.76 / 1.49 / 0.04 |
| 8,192 | 8 | 86.80 | 89.52 | 87.54 | 87.07 | 11.48 | 10.09 | 35.43 / 11.83 / 0.10 |
| 8,192 | 32 | 88.41 | 104.00 | 88.98 | 88.13 | 27.33 | 15.52 | 141.81 / 11.84 / 0.29 |

* **Storage.** With grouping by class, prepared storage at 32 trees and
  8,192 policies fell from 118.01 to 11.84 MB (90%); without grouping
  from 330.55 to 141.81 MB. What remains is the policy-time class and the
  duration grids.
* **Pallas.** The grouped solve was unchanged within noise (15.52 ms,
  14.81–15.91, against 15.91 ms, 14.88–16.42). One prepared value per tree
  regressed from 23.74 to 27.33 ms (25.13–28.94 against 21.44–25.83): its
  51 cuts each count thresholds at every exact point. It is not the
  default, but it shows the lookup is not free when many cuts share few
  thresholds; merging the region tables of cuts with common thresholds is
  the obvious next step.
* **JAX.** Grouped preparation with the Pallas rule now matches ordinary JAX
  (88.98 against 88.41 ms; it was 94.39), and the JAX rule is unchanged.
* **Exactness.** Grid values are byte-identical to the previous preparation,
  exact points agree with the unprepared function at, just below and just
  above each threshold ([test](../../../tests/test_pointwise_compiler.py)),
  and leaf updates still reuse every executable (maximum error under 1e-4
  against a fresh ordinary solve).

**Shared thresholds.** Cuts with the same thresholds now share one sorted
array, and the kernel counts thresholds once per point for all of them
([raw results](ensemble-regions-shared.jsonl)). At 32 trees and 8,192
policies one cut per tree on Pallas took 25.00 ms (23.50–26.47), down from
27.33 ms and overlapping the original point arrays (23.74, 21.44–25.83); at
1,025 policies 3.07 ms against 3.38 (originally 2.87). The grouped solve
was unchanged (15.57 ms, 15.06–15.90) and storage stayed at 11.84 MB.

