Test split `s2026_dt0.002_best`. Success bar: 0.90. Smoothness etc.: per run the median over successful episodes, then mean over seeds (cmrl.metrics). Lipschitz: mean local Lipschitz constant of the policy at eps = 0.01 (normalised inputs). ↓ lower is better, ↑ higher is better.

| method | seeds | success | passes bar | Sm base ↓ | Sm arm ↓ | HF arm ↓ | sat base ↓ | sat arm ↓ | slew-limited ↓ | SPARC tcp ↑ | SPARC base ↑ | LDLJ tcp ↑ | arm rev/s ↓ | yaw rev/s ↓ | arm acc p99 ↓ | zone switches ↓ | hold tilt max ° ↓ | bottle ω rms ↓ | grip CV ↓ | arm track err ↓ | min clearance m ↑ | v near table ↓ | Lipschitz ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.955 | yes | 0.0024 | 0.0042 | 0.076 | 0.435 | 0.028 | 0.134 | -2.18 | -2.11 | -13.8 | 0.83 | 0.12 | 4.82 | 2.0 | 25.7 | 0.246 | 0.019 | 0.010 | 0.165 | 0.000 | 0.55 |
| one network (whole-body) | 3 | 0.956 | yes | 0.0041 | 0.0032 | 0.050 | 0.334 | 0.005 | 0.260 | -2.16 | -2.02 | -14.0 | 0.76 | 0.21 | 3.30 | 2.7 | 20.1 | 0.192 | 0.037 | 0.012 | 0.180 | 0.000 | 0.68 |
