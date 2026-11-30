# rliable summary

- Training seeds: [1, 2, 3, 4, 5]
- Tasks: ['env=DiscreteCarFlag-v0 corridor_length=10', 'env=POMDP-hallway-episodic-v0 corridor_length=10', 'env=POMDP-heavenhell_3-episodic-v0 corridor_length=10', 'env=gv_memory.7x7.yaml corridor_length=10']
- Final step: 50000; evaluation steps: [10000, 20000, 30000, 40000, 50000]
- 95% stratified bootstrap CIs, 50000 replications
- Fixed-side policy: more than 90% of final evaluation episodes end in the same branch
- Code versions: [{'git_commit': '26f4a19c26eb4cb312245363525d2fa5561982b0', 'source_sha256': 'c0bb95fe8012cf106312df087c4648fdde1d8860e670131c5753c72cb6cbb031'}, {'git_commit': '32d1e1cd660f6adbec935759a3691e4e08ce400e', 'source_sha256': 'a8ad4cfe695aea58d8ce424f506e22fd620e4770ba7e5a5d0234655942d02d57'}, {'git_commit': '3969f6e479f7a381b82e0a02f332cd7a680ef4fa', 'source_sha256': 'a8ad4cfe695aea58d8ce424f506e22fd620e4770ba7e5a5d0234655942d02d57'}, {'git_commit': '6b7c709ace3eb147dfb3ee907e3b78e87b54a618', 'source_sha256': 'a8ad4cfe695aea58d8ce424f506e22fd620e4770ba7e5a5d0234655942d02d57'}, {'git_commit': 'f055eab703e9b90d37e64d99ca9613ff806ebb0d', 'source_sha256': 'c0bb95fe8012cf106312df087c4648fdde1d8860e670131c5753c72cb6cbb031'}]
- Devices: ['cuda']
- Hypothesis criteria: Beyond the window: an IQM success rate of at least 0.9 and the 95% CI of P(candidate > baseline) above 0.5. Within the window: that CI not entirely below 0.5 and an IQM at most 0.05 below the baseline (non-inferiority).

## Aggregate metrics

| algorithm | Mean | Mean CI low | Mean CI high | IQM | IQM CI low | IQM CI high | Median | Median CI low | Median CI high | Optimality Gap | Optimality Gap CI low | Optimality Gap CI high | Std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DTQN context=50 layers=2 | 0.319 | 0.213 | 0.427 | 0.307 | 0.131 | 0.484 | 0.335 | 0.198 | 0.453 | 0.681 | 0.573 | 0.787 | 0.287 |
| DTQN-kNN context=50 layers=2 | 0.32 | 0.213 | 0.432 | 0.326 | 0.148 | 0.482 | 0.309 | 0.2 | 0.447 | 0.68 | 0.568 | 0.787 | 0.276 |

## Aggregate metrics return

| algorithm | Mean | Mean CI low | Mean CI high | IQM | IQM CI low | IQM CI high | Median | Median CI low | Median CI high | Optimality Gap | Optimality Gap CI low | Optimality Gap CI high | Std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DTQN context=50 layers=2 | 0.528 | 0.4 | 0.651 | 0.526 | 0.335 | 0.712 | 0.526 | 0.335 | 0.717 | 0.472 | 0.349 | 0.6 | 0.338 |
| DTQN-kNN context=50 layers=2 | 0.579 | 0.472 | 0.679 | 0.584 | 0.438 | 0.737 | 0.577 | 0.385 | 0.747 | 0.421 | 0.321 | 0.528 | 0.331 |

## Probability of improvement

| candidate | baseline | P(candidate > baseline) | P(candidate > baseline) CI low | P(candidate > baseline) CI high |
|---|---|---|---|---|
| DTQN-kNN context=50 layers=2 | DTQN context=50 layers=2 | 0.52 | 0.335 | 0.7 |
