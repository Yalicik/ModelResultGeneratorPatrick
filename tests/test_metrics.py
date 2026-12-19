"""Unit tests of the smoothness metrics (no physics): scripts/py.sh -m pytest -q tests/test_metrics.py"""
import numpy as np

from cmrl.metrics import caps_sm, hf_frac, ldlj, reversals, sparc, zone_labels

FS = 10.0


def bell(n=60):
    """Minimum-jerk speed profile: the smoothest point-to-point movement."""
    t = np.linspace(0, 1, n)
    return 30 * t ** 2 * (1 - t) ** 2


def test_sparc_and_ldlj_rank_smooth_above_jerky():
    v = bell()
    rng = np.random.default_rng(0)
    jerky = np.clip(v + 0.3 * rng.standard_normal(len(v)), 0, None)
    stop_go = np.concatenate([bell(20), bell(20), bell(20)])
    assert sparc(v, FS) > sparc(jerky, FS)
    assert sparc(v, FS) > sparc(stop_go, FS)
    assert ldlj(v, FS) > ldlj(jerky, FS)
    assert np.isnan(sparc(np.zeros(50), FS))


def test_caps_and_hf_frac_detect_chatter():
    t = np.arange(100) / FS
    slow = np.sin(2 * np.pi * 0.2 * t)
    chatter = np.sign(np.sin(2 * np.pi * 4.0 * t))
    assert caps_sm(slow, FS) < caps_sm(chatter, FS)
    assert hf_frac(slow, FS) < 0.05 < 0.5 < hf_frac(chatter, FS)
    assert caps_sm(np.zeros(50), FS) == 0.0
    assert np.isnan(hf_frac(np.ones(50), FS))


def test_reversals_ignore_dead_zone():
    x = np.array([0.1, 0.2, 0.01, -0.01, 0.02, 0.3, -0.2, -0.1, 0.1])
    assert reversals(x, 0.05) == 2          # + + (dead) + - - +  ->  2 sign changes
    assert reversals(np.zeros(10), 0.05) == 0


def test_zone_labels():
    d = np.array([1.0, 0.35, 0.2, 0.006, 0.0])
    assert zone_labels(d, 0.006, 0.35).tolist() == [0, 0, 1, 2, 2]
