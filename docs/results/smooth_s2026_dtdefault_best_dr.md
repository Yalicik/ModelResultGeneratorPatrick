Test split `s2026_dtdefault_best_dr`. Success bar: 0.90. Smoothness etc.: per run the median over successful episodes, then mean over seeds (cmrl.metrics). Lipschitz: mean local Lipschitz constant of the policy at eps = 0.01 (normalised inputs). ↓ lower is better, ↑ higher is better.

| method | seeds | success | passes bar | Sm base ↓ | Sm arm ↓ | HF arm ↓ | sat base ↓ | sat arm ↓ | slew-limited ↓ | SPARC tcp ↑ | SPARC base ↑ | LDLJ tcp ↑ | arm rev/s ↓ | yaw rev/s ↓ | arm acc p99 ↓ | zone switches ↓ | hold tilt max ° ↓ | bottle ω rms ↓ | grip CV ↓ | arm track err ↓ | min clearance m ↑ | v near table ↓ | Lipschitz ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.977 | yes | 0.0022 | 0.0025 | 0.066 | 0.223 | 0.037 | 0.084 | -2.59 | -2.10 | -15.6 | 0.42 | 0.10 | 3.56 | 2.0 | 17.9 | 0.244 | 0.058 | 0.008 | 0.197 | 0.000 | 0.99 |
| two models, learned gates | 3 | 0.874 | no | 0.0022 | 0.0028 | 0.077 | 0.159 | 0.036 | 0.085 | -2.59 | -2.11 | -15.6 | 0.47 | 0.09 | 3.78 | 2.0 | 18.9 | 0.241 | 0.019 | 0.008 | 0.191 | 0.000 | 1.01 |
| two models, step gates + gray zone | 3 | 0.920 | yes | 0.0023 | 0.0028 | 0.082 | 0.213 | 0.040 | 0.087 | -2.59 | -2.08 | -15.7 | 0.54 | 0.10 | 3.79 | 2.0 | 18.0 | 0.242 | 0.000 | 0.008 | 0.193 | 0.000 | 1.05 |
| two models, hard switch (no gray zone) | 3 | 0.883 | no | 0.0021 | 0.0017 | 0.045 | 0.167 | 0.039 | 0.081 | -2.66 | -2.10 | -15.4 | 0.26 | 0.08 | 3.03 | 2.0 | 17.8 | 0.239 | 0.000 | 0.007 | 0.193 | 0.000 | 1.16 |
| two models, no gates | 3 | 0.847 | no | 0.0021 | 0.0024 | 0.065 | 0.166 | 0.043 | 0.072 | -2.58 | -2.07 | -15.6 | 0.44 | 0.10 | 3.45 | 2.0 | 16.5 | 0.237 | 0.000 | 0.009 | 0.184 | 0.000 | 1.09 |
| one network, smooth gates | 3 | 0.790 | no | 0.0019 | 0.0022 | 0.075 | 0.183 | 0.032 | 0.070 | -2.74 | -2.09 | -15.7 | 0.47 | 0.09 | 3.04 | 2.0 | 16.7 | 0.225 | 0.019 | 0.007 | 0.199 | 0.000 | 1.30 |
| one network (whole-body) | 3 | 0.737 | no | 0.0020 | 0.0022 | 0.058 | 0.209 | 0.041 | 0.071 | -2.68 | -2.06 | -15.4 | 0.41 | 0.09 | 3.09 | 2.0 | 16.7 | 0.233 | 0.056 | 0.008 | 0.201 | 0.000 | 1.10 |
