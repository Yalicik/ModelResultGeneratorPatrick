Test split `s2026_dtdefault_bc`. Success bar: 0.90. Smoothness etc.: per run the median over successful episodes, then mean over seeds (cmrl.metrics). Lipschitz: mean local Lipschitz constant of the policy at eps = 0.01 (normalised inputs). ↓ lower is better, ↑ higher is better.

| method | seeds | success | passes bar | Sm base ↓ | Sm arm ↓ | HF arm ↓ | sat base ↓ | sat arm ↓ | slew-limited ↓ | SPARC tcp ↑ | SPARC base ↑ | LDLJ tcp ↑ | arm rev/s ↓ | yaw rev/s ↓ | arm acc p99 ↓ | zone switches ↓ | hold tilt max ° ↓ | bottle ω rms ↓ | grip CV ↓ | arm track err ↓ | min clearance m ↑ | v near table ↓ | Lipschitz ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 2 | 0.878 | no | 0.0018 | 0.0016 | 0.039 | 0.080 | 0.033 | 0.069 | -2.71 | -2.07 | -15.5 | 0.25 | 0.09 | 2.69 | 2.0 | 15.8 | 0.231 | 0.000 | 0.007 | 0.192 | 0.000 | 1.00 |
| two models, learned gates | 3 | 0.855 | no | 0.0017 | 0.0022 | 0.077 | 0.065 | 0.031 | 0.067 | -2.84 | -2.06 | -16.1 | 0.48 | 0.09 | 3.39 | 2.0 | 16.5 | 0.245 | 0.078 | 0.007 | 0.192 | 0.000 | 1.29 |
| two models, step gates + gray zone | 3 | 0.859 | no | 0.0017 | 0.0021 | 0.068 | 0.060 | 0.037 | 0.068 | -2.78 | -2.08 | -15.9 | 0.40 | 0.09 | 3.16 | 2.0 | 16.2 | 0.243 | 0.056 | 0.007 | 0.194 | 0.000 | 1.38 |
| two models, hard switch (no gray zone) | 2 | 0.625 | no | 0.0018 | 0.0016 | 0.052 | 0.075 | 0.020 | 0.071 | -2.70 | -2.06 | -15.4 | 0.22 | 0.06 | 2.51 | 3.0 | 16.0 | 0.216 | 0.028 | 0.007 | 0.179 | 0.000 | 1.32 |
| two models, no gates | 3 | 0.784 | no | 0.0018 | 0.0019 | 0.053 | 0.051 | 0.039 | 0.068 | -2.80 | -2.07 | -15.9 | 0.40 | 0.10 | 3.02 | 3.3 | 16.0 | 0.239 | 0.000 | 0.008 | 0.184 | 0.000 | 1.35 |
| one network, smooth gates | 3 | 0.592 | no | 0.0015 | 0.0019 | 0.076 | 0.044 | 0.026 | 0.060 | -2.94 | -2.07 | -16.3 | 0.57 | 0.08 | 2.77 | 2.0 | 16.1 | 0.241 | 0.056 | 0.007 | 0.187 | 0.000 | 1.57 |
| one network (whole-body) | 2 | 0.837 | no | 0.0017 | 0.0017 | 0.044 | 0.044 | 0.025 | 0.070 | -2.73 | -2.09 | -15.5 | 0.38 | 0.11 | 2.88 | 2.0 | 16.0 | 0.242 | 0.028 | 0.008 | 0.196 | 0.000 | 0.95 |
