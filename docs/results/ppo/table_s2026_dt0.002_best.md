Test split `s2026_dt0.002_best`. Success: mean ± std over seeds; CI: pooled Wilson 95 %. McNemar: pooled exact test vs `two_gated` (n01 = only two_gated fails, n10 = only two_gated succeeds).

| method | seeds | success | pooled CI | collisions | fell/tipped | timeouts | t_success (s) | both active | base in near | arm in far | McNemar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.955 ± 0.007 | 0.944–0.964 | 21.7 | 0.7 | 0.7 | 10.3 | 0.178 | 0.000 | 0.000 | – |
| one network (whole-body) | 3 | 0.956 ± 0.007 | 0.944–0.965 | 22.3 | 0.0 | 0.3 | 11.7 | 0.995 | 0.954 | 0.983 | 59/58, p=1 |
