Test split `s2026_dt0.002_best`. Success: mean ± std over seeds; CI: pooled Wilson 95 %. McNemar: pooled exact test vs `two_gated` (n01 = only two_gated fails, n10 = only two_gated succeeds).

| method | seeds | success | pooled CI | collisions | fell/tipped | timeouts | t_success (s) | both active | base in near | arm in far | McNemar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.984 ± 0.003 | 0.976–0.989 | 7.0 | 0.0 | 1.3 | 15.5 | 0.214 | 0.000 | 0.000 | – |
| two models, learned gates | 3 | 0.970 ± 0.009 | 0.960–0.977 | 14.3 | 0.0 | 1.0 | 15.5 | 0.201 | 0.000 | 0.000 | 15/36, p=0.0046 |
| two models, step gates + gray zone | 3 | 0.981 ± 0.006 | 0.973–0.987 | 7.7 | 0.0 | 2.0 | 15.6 | 0.200 | 0.000 | 0.000 | 17/21, p=0.63 |
| two models, hard switch (no gray zone) | 3 | 0.976 ± 0.007 | 0.967–0.982 | 5.7 | 6.0 | 0.7 | 16.2 | 0.000 | 0.000 | 0.000 | 19/31, p=0.12 |
| two models, no gates | 3 | 0.977 ± 0.013 | 0.968–0.984 | 10.3 | 0.3 | 1.0 | 16.3 | 0.370 | 0.117 | 0.255 | 16/26, p=0.16 |
| one network, smooth gates | 3 | 0.928 ± 0.072 | 0.914–0.940 | 8.3 | 2.3 | 26.0 | 17.3 | 0.205 | 0.000 | 0.000 | 21/106, p=7.5e-15 |
| one network (whole-body) | 3 | 0.980 ± 0.002 | 0.971–0.986 | 9.7 | 0.3 | 0.3 | 16.9 | 0.512 | 0.213 | 0.476 | 19/25, p=0.45 |
