Test split `s2026_dtdefault_best`. Success: mean ± std over seeds; CI: pooled Wilson 95 %. McNemar: pooled exact test vs `two_gated` (n01 = only two_gated fails, n10 = only two_gated succeeds).

| method | seeds | success | pooled CI | collisions | fell/tipped | timeouts | t_success (s) | both active | base in near | arm in far | McNemar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.956 ± 0.009 | 0.944–0.965 | 21.7 | 0.3 | 0.7 | 10.3 | 0.178 | 0.000 | 0.000 | – |
| one network (whole-body) | 3 | 0.954 ± 0.012 | 0.942–0.963 | 23.0 | 0.0 | 0.7 | 11.7 | 0.995 | 0.954 | 0.983 | 58/61, p=0.85 |
