# rliable summary

- Training seeds: [1, 2, 3, 4, 5]
- Tasks: ['env=POMDP-hallway-episodic-v0 corridor_length=10']
- Final step: 50000; evaluation steps: [10000, 20000, 30000, 40000, 50000]
- 95% stratified bootstrap CIs, 50000 replications
- Fixed-side policy: more than 90% of final evaluation episodes end in the same branch
- Code versions: [{'git_commit': '32d1e1cd660f6adbec935759a3691e4e08ce400e', 'source_sha256': 'a8ad4cfe695aea58d8ce424f506e22fd620e4770ba7e5a5d0234655942d02d57'}, {'git_commit': '3969f6e479f7a381b82e0a02f332cd7a680ef4fa', 'source_sha256': 'a8ad4cfe695aea58d8ce424f506e22fd620e4770ba7e5a5d0234655942d02d57'}, {'git_commit': '6b7c709ace3eb147dfb3ee907e3b78e87b54a618', 'source_sha256': 'a8ad4cfe695aea58d8ce424f506e22fd620e4770ba7e5a5d0234655942d02d57'}]
- Devices: ['cuda']
- Hypothesis criteria: Beyond the window: an IQM success rate of at least 0.9 and the 95% CI of P(candidate > baseline) above 0.5. Within the window: that CI not entirely below 0.5 and an IQM at most 0.05 below the baseline (non-inferiority).

## Aggregate metrics

| algorithm | Mean | Mean CI low | Mean CI high | IQM | IQM CI low | IQM CI high | Median | Median CI low | Median CI high | Optimality Gap | Optimality Gap CI low | Optimality Gap CI high | Std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DTQN context=50 layers=2 | 0.492 | 0.24 | 0.744 | 0.463 | 0.153 | 0.83 | 0.492 | 0.24 | 0.744 | 0.508 | 0.256 | 0.76 | 0.333 |
| DTQN-kNN context=50 layers=2 | 0.448 | 0.288 | 0.698 | 0.343 | 0.27 | 0.76 | 0.448 | 0.288 | 0.698 | 0.552 | 0.302 | 0.712 | 0.281 |

## Aggregate metrics return

| algorithm | Mean | Mean CI low | Mean CI high | IQM | IQM CI low | IQM CI high | Median | Median CI low | Median CI high | Optimality Gap | Optimality Gap CI low | Optimality Gap CI high | Std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DTQN context=50 layers=2 | 0.485 | 0.195 | 0.775 | 0.452 | 0.096 | 0.874 | 0.485 | 0.195 | 0.775 | 0.515 | 0.225 | 0.805 | 0.383 |
| DTQN-kNN context=50 layers=2 | 0.434 | 0.251 | 0.722 | 0.314 | 0.23 | 0.793 | 0.434 | 0.251 | 0.722 | 0.566 | 0.278 | 0.749 | 0.323 |

## Probability of improvement

| candidate | baseline | P(candidate > baseline) | P(candidate > baseline) CI low | P(candidate > baseline) CI high |
|---|---|---|---|---|
| DTQN-kNN context=50 layers=2 | DTQN context=50 layers=2 | 0.52 | 0.2 | 0.88 |
