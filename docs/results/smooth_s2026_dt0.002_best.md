Test split `s2026_dt0.002_best`. Success bar: 0.90. Smoothness etc.: per run the median over successful episodes, then mean over seeds (cmrl.metrics). Lipschitz: mean local Lipschitz constant of the policy at eps = 0.01 (normalised inputs). ↓ lower is better, ↑ higher is better.

| method | seeds | success | passes bar | Sm base ↓ | Sm arm ↓ | HF arm ↓ | sat base ↓ | sat arm ↓ | slew-limited ↓ | SPARC tcp ↑ | SPARC base ↑ | LDLJ tcp ↑ | arm rev/s ↓ | yaw rev/s ↓ | arm acc p99 ↓ | zone switches ↓ | hold tilt max ° ↓ | bottle ω rms ↓ | grip CV ↓ | arm track err ↓ | min clearance m ↑ | v near table ↓ | Lipschitz ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.984 | yes | 0.0020 | 0.0016 | 0.035 | 0.229 | 0.041 | 0.077 | -2.65 | -2.10 | -14.9 | 0.21 | 0.07 | 2.99 | 2.0 | 17.1 | 0.227 | 0.119 | 0.008 | 0.197 | 0.000 | 1.07 |
| two models, learned gates | 3 | 0.970 | yes | 0.0020 | 0.0022 | 0.055 | 0.162 | 0.038 | 0.078 | -2.64 | -2.11 | -15.2 | 0.26 | 0.06 | 3.54 | 2.0 | 18.3 | 0.231 | 0.037 | 0.008 | 0.196 | 0.000 | 1.03 |
| two models, step gates + gray zone | 3 | 0.981 | yes | 0.0021 | 0.0022 | 0.056 | 0.221 | 0.042 | 0.079 | -2.62 | -2.07 | -15.2 | 0.28 | 0.07 | 3.53 | 2.0 | 17.6 | 0.217 | 0.037 | 0.008 | 0.193 | 0.000 | 1.16 |
| two models, hard switch (no gray zone) | 3 | 0.976 | yes | 0.0020 | 0.0015 | 0.041 | 0.175 | 0.042 | 0.076 | -2.71 | -2.11 | -15.0 | 0.14 | 0.06 | 2.34 | 2.0 | 17.2 | 0.237 | 0.037 | 0.007 | 0.192 | 0.000 | 1.23 |
| two models, no gates | 3 | 0.977 | yes | 0.0019 | 0.0018 | 0.040 | 0.172 | 0.047 | 0.064 | -2.62 | -2.07 | -15.1 | 0.24 | 0.08 | 3.06 | 2.0 | 16.3 | 0.238 | 0.000 | 0.008 | 0.185 | 0.000 | 1.12 |
| one network, smooth gates | 3 | 0.928 | yes | 0.0018 | 0.0016 | 0.046 | 0.199 | 0.034 | 0.069 | -2.75 | -2.09 | -15.4 | 0.29 | 0.09 | 2.88 | 2.0 | 16.2 | 0.219 | 0.032 | 0.007 | 0.197 | 0.000 | 1.14 |
| one network (whole-body) | 3 | 0.980 | yes | 0.0018 | 0.0017 | 0.036 | 0.207 | 0.041 | 0.067 | -2.68 | -2.06 | -15.2 | 0.25 | 0.08 | 2.95 | 2.0 | 17.1 | 0.244 | 0.090 | 0.008 | 0.199 | 0.000 | 0.99 |
