Test split `s2026_dtdefault_best_dr`. Success: mean ± std over seeds; CI: pooled Wilson 95 %. McNemar: pooled exact test vs `two_gated` (n01 = only two_gated fails, n10 = only two_gated succeeds).

| method | seeds | success | pooled CI | collisions | fell/tipped | timeouts | t_success (s) | both active | base in near | arm in far | McNemar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.870 ± 0.100 | 0.853–0.886 | 25.0 | 16.0 | 25.3 | 10.4 | 0.178 | 0.000 | 0.000 | – |
| one network (whole-body) | 3 | 0.934 ± 0.006 | 0.921–0.946 | 28.7 | 1.0 | 4.0 | 11.7 | 0.995 | 0.946 | 0.985 | 171/73, p=3.1e-10 |
