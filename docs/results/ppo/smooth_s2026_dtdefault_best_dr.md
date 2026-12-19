Test split `s2026_dtdefault_best_dr`. Success bar: 0.90. Smoothness etc.: per run the median over successful episodes, then mean over seeds (cmrl.metrics). Lipschitz: mean local Lipschitz constant of the policy at eps = 0.01 (normalised inputs). ↓ lower is better, ↑ higher is better.

| method | seeds | success | passes bar | Sm base ↓ | Sm arm ↓ | HF arm ↓ | sat base ↓ | sat arm ↓ | slew-limited ↓ | SPARC tcp ↑ | SPARC base ↑ | LDLJ tcp ↑ | arm rev/s ↓ | yaw rev/s ↓ | arm acc p99 ↓ | zone switches ↓ | hold tilt max ° ↓ | bottle ω rms ↓ | grip CV ↓ | arm track err ↓ | min clearance m ↑ | v near table ↓ | Lipschitz ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.870 | no | 0.0025 | 0.0044 | 0.082 | 0.428 | 0.027 | 0.134 | -2.17 | -2.10 | -14.1 | 1.21 | 0.14 | 4.74 | 2.0 | 25.5 | 0.278 | 0.026 | 0.010 | 0.161 | 0.000 | 0.59 |
| one network (whole-body) | 3 | 0.934 | yes | 0.0041 | 0.0032 | 0.046 | 0.324 | 0.006 | 0.251 | -2.15 | -2.01 | -14.3 | 1.00 | 0.26 | 3.38 | 2.7 | 20.2 | 0.218 | 0.019 | 0.011 | 0.177 | 0.000 | 0.68 |
