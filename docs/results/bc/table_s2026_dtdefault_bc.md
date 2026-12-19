Test split `s2026_dtdefault_bc`. Success: mean ± std over seeds; CI: pooled Wilson 95 %. McNemar: pooled exact test vs `two_gated` (n01 = only two_gated fails, n10 = only two_gated succeeds).

| method | seeds | success | pooled CI | collisions | fell/tipped | timeouts | t_success (s) | both active | base in near | arm in far | McNemar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| two models, smooth gates (method) | 2 | 0.878 ± 0.007 | 0.856–0.897 | 62.0 | 0.5 | 0.0 | 18.2 | 0.211 | 0.000 | 0.000 | – |
| two models, learned gates | 3 | 0.855 ± 0.045 | 0.837–0.872 | 49.0 | 0.0 | 25.0 | 19.6 | 0.203 | 0.000 | 0.000 | – |
| two models, step gates + gray zone | 3 | 0.859 ± 0.046 | 0.840–0.875 | 50.0 | 0.7 | 21.7 | 18.9 | 0.185 | 0.000 | 0.000 | – |
| two models, hard switch (no gray zone) | 2 | 0.625 ± 0.104 | 0.595–0.654 | 73.0 | 89.5 | 29.5 | 18.4 | 0.000 | 0.000 | 0.000 | 42/301, p=2e-49 |
| two models, no gates | 3 | 0.784 ± 0.077 | 0.763–0.804 | 90.7 | 0.7 | 19.3 | 19.4 | 0.363 | 0.181 | 0.204 | – |
| one network, smooth gates | 3 | 0.592 ± 0.301 | 0.568–0.617 | 59.0 | 0.0 | 149.7 | 20.6 | 0.152 | 0.000 | 0.000 | – |
| one network (whole-body) | 2 | 0.837 ± 0.007 | 0.813–0.858 | 82.5 | 0.0 | 1.0 | 17.8 | 0.546 | 0.172 | 0.526 | 64/106, p=0.0016 |
