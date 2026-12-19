Test split `s2026_dtdefault_best_dr`. Success: mean ± std over seeds; CI: pooled Wilson 95 %. McNemar: pooled exact test vs `two_gated` (n01 = only two_gated fails, n10 = only two_gated succeeds).

| method | seeds | success | pooled CI | collisions | fell/tipped | timeouts | t_success (s) | both active | base in near | arm in far | McNemar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 3 | 0.977 ± 0.009 | 0.968–0.983 | 10.0 | 0.3 | 1.7 | 15.8 | 0.210 | 0.000 | 0.000 | – |
| two models, learned gates | 3 | 0.874 ± 0.051 | 0.857–0.890 | 19.7 | 19.7 | 25.3 | 15.7 | 0.210 | 0.000 | 0.000 | 18/175, p=1.7e-33 |
| two models, step gates + gray zone | 3 | 0.920 ± 0.039 | 0.905–0.932 | 14.0 | 24.7 | 2.7 | 15.7 | 0.216 | 0.000 | 0.000 | 23/110, p=8.4e-15 |
| two models, hard switch (no gray zone) | 3 | 0.883 ± 0.015 | 0.866–0.898 | 6.7 | 47.7 | 5.7 | 16.3 | 0.000 | 0.000 | 0.000 | 25/169, p=1.9e-27 |
| two models, no gates | 3 | 0.847 ± 0.091 | 0.828–0.864 | 24.7 | 37.0 | 18.0 | 16.9 | 0.454 | 0.284 | 0.300 | 22/221, p=1.6e-42 |
| one network, smooth gates | 3 | 0.790 ± 0.064 | 0.769–0.809 | 7.3 | 5.0 | 95.3 | 17.2 | 0.190 | 0.000 | 0.000 | 21/308, p=1.5e-66 |
| one network (whole-body) | 3 | 0.737 ± 0.013 | 0.714–0.758 | 35.0 | 78.3 | 23.0 | 16.8 | 0.665 | 0.436 | 0.590 | 15/383, p=1.9e-93 |
