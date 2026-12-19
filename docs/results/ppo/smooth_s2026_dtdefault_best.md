Test split `s2026_dtdefault_best`. Success bar: 0.90. Smoothness etc.: per run the median over successful episodes, then mean over seeds (cmrl.metrics). Lipschitz: mean local Lipschitz constant of the policy at eps = 0.01 (normalised inputs). ↓ lower is better, ↑ higher is better.

| method | seeds | success | passes bar | Sm base ↓ | Sm arm ↓ | HF arm ↓ | sat base ↓ | sat arm ↓ | slew-limited ↓ | SPARC tcp ↑ | SPARC base ↑ | LDLJ tcp ↑ | arm rev/s ↓ | yaw rev/s ↓ | arm acc p99 ↓ | zone switches ↓ | hold tilt max ° ↓ | bottle ω rms ↓ | grip CV ↓ | arm track err ↓ | min clearance m ↑ | v near table ↓ | Lipschitz ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.956 | yes | 0.0025 | 0.0042 | 0.077 | 0.436 | 0.028 | 0.135 | -2.18 | -2.11 | -13.9 | 0.92 | 0.12 | 4.86 | 2.0 | 25.7 | 0.242 | 0.019 | 0.010 | 0.165 | 0.000 | 0.54 |
| one network (whole-body) | 3 | 0.954 | yes | 0.0041 | 0.0032 | 0.051 | 0.336 | 0.005 | 0.262 | -2.16 | -2.02 | -14.2 | 0.83 | 0.20 | 3.29 | 2.7 | 20.1 | 0.190 | 0.019 | 0.012 | 0.180 | 0.000 | 0.69 |
