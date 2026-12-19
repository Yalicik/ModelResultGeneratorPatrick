Test split `s2026_dtdefault_best`. Success: mean ± std over seeds; CI: pooled Wilson 95 %. McNemar: pooled exact test vs `two_gated` (n01 = only two_gated fails, n10 = only two_gated succeeds).

| method | seeds | success | pooled CI | collisions | fell/tipped | timeouts | t_success (s) | both active | base in near | arm in far | McNemar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.982 ± 0.010 | 0.974–0.987 | 6.0 | 0.0 | 3.3 | 15.5 | 0.214 | 0.000 | 0.000 | – |
| two models, learned gates | 3 | 0.967 ± 0.014 | 0.957–0.975 | 14.7 | 0.0 | 2.0 | 15.5 | 0.201 | 0.000 | 0.000 | 18/40, p=0.0054 |
| two models, step gates + gray zone | 3 | 0.980 ± 0.004 | 0.972–0.986 | 7.7 | 0.0 | 2.3 | 15.7 | 0.199 | 0.000 | 0.000 | 20/22, p=0.88 |
| two models, hard switch (no gray zone) | 3 | 0.978 ± 0.005 | 0.969–0.984 | 5.7 | 5.3 | 0.3 | 16.3 | 0.000 | 0.000 | 0.000 | 22/28, p=0.48 |
| two models, no gates | 3 | 0.977 ± 0.014 | 0.968–0.984 | 10.7 | 0.7 | 0.3 | 16.4 | 0.372 | 0.123 | 0.255 | 19/26, p=0.37 |
| one network, smooth gates | 3 | 0.929 ± 0.072 | 0.915–0.941 | 8.3 | 1.7 | 26.3 | 17.2 | 0.206 | 0.000 | 0.000 | 23/104, p=1.7e-13 |
| one network (whole-body) | 3 | 0.981 ± 0.005 | 0.973–0.987 | 9.7 | 0.0 | 0.0 | 16.9 | 0.513 | 0.219 | 0.476 | 24/25, p=1 |
