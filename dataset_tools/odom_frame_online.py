"""The odom_frame correction C, estimated causally while the robot drives.

:func:`odom_frame.measure` fits C from pairs drawn from the whole scene. Online, the
robot can use only the pairs it has already seen: :func:`pair_records` registers the
pair ending at every ``step``-th cloud (the earlier cloud ``GAP`` frames before it, same
filters as ``measure``), and :func:`running_fit` turns the records up to a time into C
the way ``measure`` does. Until ``MIN_ELEV`` travel elevations are in, C is the identity.

CLI: ``python -m dataset_tools.odom_frame_online <scene_dir> <out.npz>`` writes the
records and the series (``t``, ``C``) refitted every ``--every`` seconds; C[k] holds
from t[k] until t[k+1]. It reads the scene and writes nothing into it.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from dataset_tools import odom_frame as of

#: Frames between the two clouds of a pair (the middle of odom_frame.PAIR_GAP, about 2 s at 14.5 Hz).
GAP = 32
#: Travel elevations needed before the first fit (odom_frame.measure's minimum).
MIN_ELEV = 30


def pair_records(scene_dir: Path, step: int = 5) -> dict:
    """Register the pair (b - GAP, b) for every ``step``-th cloud b; returns per-vector
    arrays ``t`` (time of cloud b), ``P``, ``Q`` and per-elevation ``t_elev``, ``elev``."""
    pts, seg, pose, cloud = of.scene_io(scene_dir)
    tv, P, Q, te, elev = [], [], [], [], []
    for b in range(GAP, len(pts), step):
        a = b - GAP
        inside = (seg[:, 0] <= pts[a]) & (pts[a] <= seg[:, 1])
        if not inside.any() or pts[b] > seg[inside][0][1]:
            continue
        Ta, Tb = pose(a), pose(b)
        if Ta is None or Tb is None:
            continue
        Tp = np.linalg.inv(Ta) @ Tb
        if not of.moved(Tp):
            continue
        r = of.register_pair(Tp, cloud(a), cloud(b))
        if r is None:
            continue
        P += r[0]
        Q += r[1]
        tv += [pts[b]] * len(r[0])
        if r[2] is not None:
            te.append(pts[b])
            elev.append(r[2])
    return {
        "t": np.array(tv),
        "P": np.array(P).reshape(-1, 3),
        "Q": np.array(Q).reshape(-1, 3),
        "t_elev": np.array(te),
        "elev": np.array(elev),
    }


def running_fit(rec: dict, t: float) -> dict | None:
    """odom_frame.fit on the records up to time t; None before MIN_ELEV elevations."""
    e = rec["elev"][rec["t_elev"] <= t]
    if e.size < MIN_ELEV:
        return None
    v = rec["t"] <= t
    return of.fit(rec["P"][v], rec["Q"][v], e, np.random.default_rng(0))


def series(rec: dict, t0: float, t1: float, every: float = 5.0) -> dict:
    """C refitted every ``every`` s over [t0, t1]: arrays t, C (identity before the first fit), pitch, roll, n_elev."""
    out = {"t": [], "C": [], "pitch_deg": [], "roll_deg": [], "n_elev": []}
    for t in np.arange(t0, t1 + every, every):
        f = running_fit(rec, t)
        out["t"].append(t)
        out["C"].append(np.eye(3) if f is None else np.array(f["C"]))
        out["pitch_deg"].append(np.nan if f is None else f["pitch_deg"])
        out["roll_deg"].append(np.nan if f is None else f["roll_deg"])
        out["n_elev"].append(int((rec["t_elev"] <= t).sum()))
    return {k: np.array(v) for k, v in out.items()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("scene_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--step", type=int, default=5, help="a pair ends at every step-th cloud")
    p.add_argument("--every", type=float, default=5.0, help="seconds between refits")
    a = p.parse_args(argv)
    pts = np.loadtxt(a.scene_dir / "pcd_ts.txt", ndmin=1)
    pts = pts if pts.ndim == 1 else pts[:, -1]
    rec = pair_records(a.scene_dir, a.step)
    s = series(rec, float(pts[0]), float(pts[-1]), a.every)
    full = running_fit(rec, math.inf)
    np.savez(a.out, **{f"rec_{k}": v for k, v in rec.items()}, **s, scene=a.scene_dir.name)
    print(
        f"{a.scene_dir.name}: {rec['elev'].size} elevations, first fit at "
        f"{s['t'][s['n_elev'] >= MIN_ELEV][0] - pts[0] if (s['n_elev'] >= MIN_ELEV).any() else math.nan:.0f} s; "
        f"final pitch {full['pitch_deg'] if full else math.nan:+.3f} roll {full['roll_deg'] if full else math.nan:+.3f} deg"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
