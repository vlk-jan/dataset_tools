import math

import numpy as np

from dataset_tools import odom_frame_online as on
from dataset_tools.transforms import rpy_deg


def _rec(n, pitch_deg=0.4):
    rng = np.random.default_rng(1)
    P = rng.normal(size=(n, 3))
    return {
        "t": np.arange(n, dtype=float),
        "P": P,
        "Q": P.copy(),
        "t_elev": np.arange(n, dtype=float),
        "elev": pitch_deg + 0.01 * rng.normal(size=n),
    }


def test_identity_until_enough_elevations_then_the_median_pitch():
    rec = _rec(60)
    assert on.running_fit(rec, on.MIN_ELEV - 1.5) is None
    f = on.running_fit(rec, on.MIN_ELEV - 1)
    assert f["n_translations"] == on.MIN_ELEV
    assert f["pitch_deg"] == np.median(rec["elev"][: on.MIN_ELEV])
    assert math.isclose(rpy_deg(np.array(f["C"]))[1], f["pitch_deg"], abs_tol=1e-9)


def test_series_never_uses_later_records():
    rec = _rec(60)
    s = on.series(rec, 0.0, 59.0, every=10.0)
    assert np.allclose(s["C"][s["n_elev"] < on.MIN_ELEV], np.eye(3))
    for t, p, n in zip(s["t"], s["pitch_deg"], s["n_elev"], strict=True):
        assert n == (rec["t_elev"] <= t).sum()
        if n >= on.MIN_ELEV:
            assert p == np.median(rec["elev"][rec["t_elev"] <= t])
