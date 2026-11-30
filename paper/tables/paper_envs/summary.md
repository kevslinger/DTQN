# rliable summary

- Training seeds: [1, 2, 3]
- Tasks: ['env=DiscreteCarFlag-v0 corridor_length=10', 'env=POMDP-hallway-episodic-v0 corridor_length=10', 'env=POMDP-heavenhell_3-episodic-v0 corridor_length=10', 'env=gv_memory.7x7.yaml corridor_length=10']
- Final step: 50000; evaluation steps: [10000, 20000, 30000, 40000, 50000]
- 95% stratified bootstrap CIs, 50000 replications
- Fixed-side policy: more than 90% of final evaluation episodes end in the same branch
- Code versions: [{'git_commit': '32d1e1cd660f6adbec935759a3691e4e08ce400e', 'source_sha256': 'a8ad4cfe695aea58d8ce424f506e22fd620e4770ba7e5a5d0234655942d02d57'}, {'git_commit': '3969f6e479f7a381b82e0a02f332cd7a680ef4fa', 'source_sha256': 'a8ad4cfe695aea58d8ce424f506e22fd620e4770ba7e5a5d0234655942d02d57'}]
- Devices: ['cuda']
- Hypothesis criteria: Beyond the window: an IQM success rate of at least 0.9 and the 95% CI of P(candidate > baseline) above 0.5. Within the window: that CI not entirely below 0.5 and an IQM at most 0.05 below the baseline (non-inferiority).

## Aggregate metrics

| algorithm | Mean | Mean CI low | Mean CI high | IQM | IQM CI low | IQM CI high | Median | Median CI low | Median CI high | Optimality Gap | Optimality Gap CI low | Optimality Gap CI high | Std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DTQN context=50 layers=2 | 0.286 | 0.167 | 0.413 | 0.275 | 0.103 | 0.478 | 0.258 | 0.132 | 0.433 | 0.714 | 0.587 | 0.833 | 0.255 |
| DTQN-kNN context=50 layers=2 | 0.399 | 0.252 | 0.545 | 0.457 | 0.187 | 0.545 | 0.363 | 0.228 | 0.543 | 0.601 | 0.455 | 0.748 | 0.287 |

## Aggregate metrics return

| algorithm | Mean | Mean CI low | Mean CI high | IQM | IQM CI low | IQM CI high | Median | Median CI low | Median CI high | Optimality Gap | Optimality Gap CI low | Optimality Gap CI high | Std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DTQN context=50 layers=2 | 0.432 | 0.282 | 0.588 | 0.373 | 0.2 | 0.631 | 0.339 | 0.212 | 0.569 | 0.568 | 0.412 | 0.718 | 0.35 |
| DTQN-kNN context=50 layers=2 | 0.6 | 0.441 | 0.752 | 0.631 | 0.386 | 0.856 | 0.573 | 0.318 | 0.849 | 0.4 | 0.248 | 0.559 | 0.37 |

## Probability of improvement

| candidate | baseline | P(candidate > baseline) | P(candidate > baseline) CI low | P(candidate > baseline) CI high |
|---|---|---|---|---|
| DTQN-kNN context=50 layers=2 | DTQN context=50 layers=2 | 0.625 | 0.389 | 0.847 |
