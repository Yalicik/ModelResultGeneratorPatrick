Test split `s2026_dtdefault_best`. Success bar: 0.90. Smoothness etc.: per run the median over successful episodes, then mean over seeds (cmrl.metrics). Lipschitz: mean local Lipschitz constant of the policy at eps = 0.01 (normalised inputs). ↓ lower is better, ↑ higher is better.

| method | seeds | success | passes bar | Sm base ↓ | Sm arm ↓ | HF arm ↓ | sat base ↓ | sat arm ↓ | slew-limited ↓ | SPARC tcp ↑ | SPARC base ↑ | LDLJ tcp ↑ | arm rev/s ↓ | yaw rev/s ↓ | arm acc p99 ↓ | zone switches ↓ | hold tilt max ° ↓ | bottle ω rms ↓ | grip CV ↓ | arm track err ↓ | min clearance m ↑ | v near table ↓ | Lipschitz ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.982 | yes | 0.0020 | 0.0016 | 0.034 | 0.229 | 0.041 | 0.077 | -2.65 | -2.09 | -15.0 | 0.27 | 0.07 | 2.98 | 2.0 | 17.1 | 0.226 | 0.125 | 0.008 | 0.196 | 0.000 | 1.09 |
| two models, learned gates | 3 | 0.967 | yes | 0.0020 | 0.0022 | 0.055 | 0.163 | 0.038 | 0.078 | -2.64 | -2.10 | -15.2 | 0.35 | 0.06 | 3.57 | 2.0 | 18.2 | 0.230 | 0.037 | 0.008 | 0.195 | 0.000 | 1.02 |
| two models, step gates + gray zone | 3 | 0.980 | yes | 0.0021 | 0.0022 | 0.056 | 0.221 | 0.042 | 0.078 | -2.64 | -2.07 | -15.3 | 0.37 | 0.07 | 3.52 | 2.0 | 17.6 | 0.217 | 0.037 | 0.008 | 0.194 | 0.000 | 1.19 |
| two models, hard switch (no gray zone) | 3 | 0.978 | yes | 0.0020 | 0.0015 | 0.042 | 0.173 | 0.042 | 0.076 | -2.70 | -2.11 | -15.0 | 0.20 | 0.06 | 2.35 | 2.0 | 17.1 | 0.240 | 0.037 | 0.007 | 0.194 | 0.000 | 1.34 |
| two models, no gates | 3 | 0.977 | yes | 0.0019 | 0.0018 | 0.040 | 0.173 | 0.047 | 0.063 | -2.62 | -2.07 | -15.2 | 0.32 | 0.07 | 3.09 | 2.0 | 16.3 | 0.238 | 0.000 | 0.008 | 0.184 | 0.000 | 1.17 |
| one network, smooth gates | 3 | 0.929 | yes | 0.0018 | 0.0016 | 0.045 | 0.194 | 0.034 | 0.069 | -2.74 | -2.09 | -15.4 | 0.34 | 0.09 | 2.88 | 2.0 | 16.2 | 0.219 | 0.035 | 0.007 | 0.199 | 0.000 | 1.14 |
| one network (whole-body) | 3 | 0.981 | yes | 0.0018 | 0.0017 | 0.037 | 0.207 | 0.041 | 0.067 | -2.67 | -2.06 | -15.3 | 0.35 | 0.07 | 2.98 | 2.0 | 17.1 | 0.244 | 0.096 | 0.008 | 0.200 | 0.000 | 1.00 |
