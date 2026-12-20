# Tuning reuse tables

See [the README](README.md#cost-of-tuning-over-many-batches). Setup is plan construction plus the first batch in seconds; warm is the median of ten held-out batches through `plan.run` in ms. Crossovers count whole batches of 8,192 policies; *best prepared* is the faster preselected prepared candidate of the same pass.

| Workload | Engine | Pass | Mode | Selected | Setup (s) | Warm (ms) |
| --- | --- | ---: | --- | --- | ---: | ---: |
| income_protection | jax | 1 | tune | prepared-jax-rule | 6.34 | 87.57 |
| income_protection | jax | 1 | ordinary | ordinary | 1.72 | 111.85 |
| income_protection | jax | 1 | prepared-jax-rule | prepared-jax-rule | 1.85 | 88.12 |
| income_protection | jax | 1 | prepared-pallas-rule | prepared-pallas-rule | 1.86 | 87.39 |
| income_protection | jax | 2 | tune | prepared-jax-rule | 6.41 | 87.19 |
| income_protection | jax | 2 | ordinary | ordinary | 1.72 | 111.37 |
| income_protection | jax | 2 | prepared-jax-rule | prepared-jax-rule | 1.90 | 88.01 |
| income_protection | jax | 2 | prepared-pallas-rule | prepared-pallas-rule | 1.91 | 87.69 |
| income_protection | pallas | 1 | tune | prepared-pallas-rule | 6.49 | 19.45 |
| income_protection | pallas | 1 | ordinary | does not lower | – | – |
| income_protection | pallas | 1 | prepared-jax-rule | prepared-jax-rule | 3.19 | 19.64 |
| income_protection | pallas | 1 | prepared-pallas-rule | prepared-pallas-rule | 3.19 | 19.98 |
| income_protection | pallas | 2 | tune | prepared-jax-rule | 6.62 | 19.97 |
| income_protection | pallas | 2 | ordinary | does not lower | – | – |
| income_protection | pallas | 2 | prepared-jax-rule | prepared-jax-rule | 3.16 | 21.04 |
| income_protection | pallas | 2 | prepared-pallas-rule | prepared-pallas-rule | 3.28 | 20.14 |
| disability | jax | 1 | tune | prepared-jax-rule | 6.00 | 42.34 |
| disability | jax | 1 | ordinary | ordinary | 2.25 | 71.99 |
| disability | jax | 1 | prepared-jax-rule | prepared-jax-rule | 2.16 | 42.92 |
| disability | jax | 1 | prepared-pallas-rule | prepared-pallas-rule | 2.16 | 44.43 |
| disability | jax | 2 | tune | prepared-jax-rule | 6.31 | 45.22 |
| disability | jax | 2 | ordinary | ordinary | 2.22 | 71.58 |
| disability | jax | 2 | prepared-jax-rule | prepared-jax-rule | 2.14 | 48.20 |
| disability | jax | 2 | prepared-pallas-rule | prepared-pallas-rule | 2.14 | 45.88 |
| disability | pallas | 1 | tune | prepared-pallas-rule | 3.61 | 14.60 |
| disability | pallas | 1 | ordinary | does not lower | – | – |
| disability | pallas | 1 | prepared-jax-rule | prepared-jax-rule | 1.77 | 15.49 |
| disability | pallas | 1 | prepared-pallas-rule | prepared-pallas-rule | 1.86 | 15.26 |
| disability | pallas | 2 | tune | prepared-pallas-rule | 3.59 | 15.27 |
| disability | pallas | 2 | ordinary | does not lower | – | – |
| disability | pallas | 2 | prepared-jax-rule | prepared-jax-rule | 1.79 | 16.22 |
| disability | pallas | 2 | prepared-pallas-rule | prepared-pallas-rule | 1.82 | 15.46 |
| trees | jax | 1 | tune | prepared-jax-rule | 6.60 | 92.42 |
| trees | jax | 1 | ordinary | ordinary | 1.97 | 93.07 |
| trees | jax | 1 | prepared-jax-rule | prepared-jax-rule | 1.75 | 94.36 |
| trees | jax | 1 | prepared-pallas-rule | prepared-pallas-rule | 2.04 | 93.88 |
| trees | jax | 2 | tune | prepared-jax-rule | 6.63 | 92.45 |
| trees | jax | 2 | ordinary | ordinary | 2.02 | 93.67 |
| trees | jax | 2 | prepared-jax-rule | prepared-jax-rule | 1.82 | 92.30 |
| trees | jax | 2 | prepared-pallas-rule | prepared-pallas-rule | 2.07 | 94.31 |
| trees | pallas | 1 | tune | prepared-jax-rule | 12.36 | 17.67 |
| trees | pallas | 1 | ordinary | ordinary | 4.42 | 19.61 |
| trees | pallas | 1 | prepared-jax-rule | prepared-jax-rule | 4.25 | 19.10 |
| trees | pallas | 1 | prepared-pallas-rule | prepared-pallas-rule | 4.34 | 19.17 |
| trees | pallas | 2 | tune | prepared-jax-rule | 12.43 | 18.54 |
| trees | pallas | 2 | ordinary | ordinary | 4.29 | 19.40 |
| trees | pallas | 2 | prepared-jax-rule | prepared-jax-rule | 4.15 | 19.74 |
| trees | pallas | 2 | prepared-pallas-rule | prepared-pallas-rule | 4.37 | 19.02 |

| Workload | Engine | Pass | Tuning beats ordinary from | Best prepared beats ordinary from | Tuning beats best prepared from |
| --- | --- | ---: | ---: | ---: | ---: |
| income_protection | jax | 1 | 192 | 7 | never |
| income_protection | jax | 2 | 195 | 10 | 9,011 |
| income_protection | pallas | 1 | – | – | 17,310 |
| income_protection | pallas | 2 | – | – | 20,164 |
| disability | jax | 1 | 128 | 1 | 6,539 |
| disability | jax | 2 | 157 | 1 | 6,273 |
| disability | pallas | 1 | – | – | 2,669 |
| disability | pallas | 2 | – | – | 9,212 |
| trees | jax | 1 | 7,146 | never | 3,123 |
| trees | jax | 2 | 3,786 | 1 | never |
| trees | pallas | 1 | 4,095 | 1 | 5,673 |
| trees | pallas | 2 | 9,457 | 202 | 16,823 |
