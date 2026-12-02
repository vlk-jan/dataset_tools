import json
import math
import os
import sys

import numpy as np
import pytest

from dataset_tools import odom_frame
from dataset_tools.gt_io import anchor_to_first, read_trajectory, write_trajectory
from dataset_tools.transforms import euler_matrix, roll_pitch_from_matrix


def _world(n=30):
    rng = np.random.default_rng(3)
    W = []
    for k in range(n):
        T = euler_matrix(*rng.normal(0, 0.05, 2), 0.1 * k)
        T[:3, 3] = [0.3 * k, 0.05 * k, 0.01 * k]
        W.append(T)
    return np.array(W)


def _scene(tmp_path, W):
    d = tmp_path / "0000"
    d.mkdir()
    write_trajectory(d / "odometry.txt", np.arange(len(W)) * 0.1, anchor_to_first(W))
    np.save(d / "transforms.npy", anchor_to_first(W))
    g = np.array([euler_matrix(*roll_pitch_from_matrix(T), 0.0)[:3, :3] for T in W])
    np.save(d / "gravity_align.npy", g)
    return d


def test_apply_equals_rebuilding_from_the_rotated_world(tmp_path):
    W = _world()
    d = _scene(tmp_path, W)
    C = euler_matrix(math.radians(0.2), math.radians(-0.7), 0.0)[:3, :3]
    odom_frame.apply(d, {"C": C.tolist(), "roll_deg": 0.2, "pitch_deg": -0.7})
    X = np.eye(4)
    X[:3, :3] = C
    WC = W @ X
    _, poses = read_trajectory(d / "odometry.txt")
    np.testing.assert_allclose(poses, anchor_to_first(WC), atol=2e-6)
    np.testing.assert_allclose(np.load(d / "transforms.npy"), anchor_to_first(WC), atol=1e-12)
    g = np.array([euler_matrix(*roll_pitch_from_matrix(T), 0.0)[:3, :3] for T in WC])
    np.testing.assert_allclose(np.load(d / "gravity_align.npy"), g, atol=1e-12)
    rec = (d / odom_frame.RECORD).read_text().splitlines()[-1]
    assert json.loads(rec)["pitch_deg"] == -0.7


def test_apply_refuses_twice_and_through_a_link(tmp_path):
    d = _scene(tmp_path, _world())
    fit = {"C": np.eye(3).tolist()}
    odom_frame.apply(d, fit)
    with pytest.raises(RuntimeError, match="already applied"):
        odom_frame.apply(d, fit)
    e = tmp_path / "0001"
    e.mkdir()
    for f in odom_frame.FILES:
        (e / f).symlink_to(d / f)
    with pytest.raises(RuntimeError, match="symlink"):
        odom_frame.apply(e, fit)


def test_apply_refuses_a_large_rotation(tmp_path):
    d = _scene(tmp_path, _world())
    with pytest.raises(RuntimeError, match="not a calibration residual"):
        odom_frame.apply(d, {"C": euler_matrix(0, math.radians(5), 0)[:3, :3].tolist()})


def test_a_crash_mid_apply_still_blocks_a_rerun(tmp_path, monkeypatch):
    """The record lands before the files are swapped in, so a half-written scene
    refuses a second apply instead of rotating odometry.txt twice."""
    d = _scene(tmp_path, _world())
    fit = {"C": euler_matrix(0, math.radians(0.5), 0)[:3, :3].tolist()}
    transforms_before = (d / "transforms.npy").read_bytes()
    real_replace, calls = os.replace, []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("disk gone")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    with pytest.raises(OSError, match="disk gone"):
        odom_frame.apply(d, fit)
    monkeypatch.undo()
    assert (d / odom_frame.RECORD).exists()
    assert (d / "transforms.npy").read_bytes() == transforms_before
    with pytest.raises(RuntimeError, match="already applied"):
        odom_frame.apply(d, fit)


def _fake_open3d(C):
    """Just enough open3d for measure(): every ICP returns the true cloud-frame pair X^T Tp X."""
    from types import SimpleNamespace

    X = np.eye(4)
    X[:3, :3] = C

    class Cloud:
        def __init__(self, pts):
            self.points = pts

        def voxel_down_sample(self, _):
            return self

        def estimate_normals(self, _):
            pass

    def icp(_cb, _ca, dist, init, *_):
        # measure() runs a coarse ICP (0.3 m) from the poses, then a fine one from its result.
        T = X.T @ init @ X if dist == 0.3 else init
        return SimpleNamespace(transformation=T, fitness=1.0)

    reg = SimpleNamespace(
        TransformationEstimationPointToPlane=lambda: None,
        ICPConvergenceCriteria=lambda **_: None,
        registration_icp=icp,
    )
    return SimpleNamespace(
        geometry=SimpleNamespace(PointCloud=Cloud, KDTreeSearchParamHybrid=lambda **_: None),
        utility=SimpleNamespace(Vector3dVector=lambda a: a),
        pipelines=SimpleNamespace(registration=reg),
    )


def _driven_scene(tmp_path, x, y=None):
    """A scene driven along base_link x by ``x(t)`` (y by ``y(t)``) over 50 s, its clouds one file linked per frame."""
    d = tmp_path / "0000"
    (d / "clouds").mkdir(parents=True)
    t = np.arange(0, 50, 1 / 14.5)
    T = np.repeat(np.eye(4)[None], len(t), axis=0)
    T[:, 0, 3] = x(t)
    if y is not None:
        T[:, 1, 3] = y(t)
    write_trajectory(d / "odometry.txt", t, T)
    np.savetxt(d / "pcd_ts.txt", t)
    (d / "odometry_segments.txt").write_text(
        f"# segment start_ts end_ts n_poses reason\n1 {t[0]} {t[-1]} {len(t)} end\n"
    )
    np.save(d / "clouds" / "00000.npy", np.random.default_rng(0).uniform(-10, 10, (3000, 3)).astype(np.float32))
    for f in range(1, len(t)):
        (d / "clouds" / f"{f:05d}.npy").symlink_to("00000.npy")
    return d


def test_measure_pitch_holds_for_reversing_pairs(tmp_path, monkeypatch):
    """Reversing flips the sign of the travel elevation; the pitch must not average it out."""
    C = euler_matrix(0.0, math.radians(0.5), 0.0)[:3, :3]
    monkeypatch.setitem(sys.modules, "open3d", _fake_open3d(C))
    # 20 s forward at 1 m/s, then 30 s reversing: most pairs reverse.
    d = _driven_scene(tmp_path, lambda t: np.where(t < 20, t, 40 - t))
    fit = odom_frame.measure(d)
    assert fit["pitch_deg"] == pytest.approx(0.5, abs=0.01)


def test_measure_skips_sideways_pairs(tmp_path, monkeypatch):
    """Travel beyond 45 deg sideways carries no pitch; dividing by its cos(heading) ~ 0 must not happen."""
    C = euler_matrix(0.0, math.radians(0.5), 0.0)[:3, :3]
    monkeypatch.setitem(sys.modules, "open3d", _fake_open3d(C))
    # 20 s forward at 1 m/s, then 30 s straight sideways.
    d = _driven_scene(tmp_path, lambda t: np.minimum(t, 20), lambda t: np.maximum(t - 20, 0))
    fit = odom_frame.measure(d)
    assert fit["pitch_deg"] == pytest.approx(0.5, abs=0.01)


def test_measure_exit_code_tells_too_few_translations_from_a_crash(tmp_path, monkeypatch):
    """extract_v2.batch publishes an unmeasured scene only on exit 3; anything else fails the task."""
    _driven_scene(tmp_path, lambda t: 0.0 * t)  # parked: no pair travels
    args = ["measure", str(tmp_path), "--scenes", "0000", "--fits", str(tmp_path / "fits.json")]
    monkeypatch.setitem(sys.modules, "open3d", _fake_open3d(np.eye(3)))
    assert odom_frame.main(args) == odom_frame.EXIT_TOO_FEW == 3
    monkeypatch.setitem(sys.modules, "open3d", None)  # open3d missing
    with pytest.raises(ImportError):
        odom_frame.main(args)


def test_measure_and_apply_go_past_an_unmeasurable_scene(tmp_path, monkeypatch, capsys):
    """Over several scenes, one with too little travel is skipped, not the rest; apply skips it too,
    even when fits.json holds an older fit of it."""
    for s in ("0000", "0001", "0002"):
        (tmp_path / s / "clouds").mkdir(parents=True)

    def fake_measure(d):
        if d.name == "0001":
            raise odom_frame.TooFewTranslations(f"{d}: only 3 registered translations")
        return {
            "roll_deg": 0.1,
            "pitch_deg": 0.2,
            "kabsch_rpy_deg": [0] * 3,
            "kabsch_sd_deg": [0] * 3,
            "n_translations": 40,
        }

    applied = []
    monkeypatch.setattr(odom_frame, "measure", fake_measure)
    monkeypatch.setattr(odom_frame, "apply", lambda d, fit, note: applied.append(d.name))
    fits = tmp_path / "fits.json"
    fits.write_text(json.dumps({"0001": {"roll_deg": 0.0, "pitch_deg": 0.7}}))  # stale, from an earlier run
    assert odom_frame.main(["measure", str(tmp_path), "--fits", str(fits)]) == odom_frame.EXIT_TOO_FEW
    assert sorted(json.loads(fits.read_text())) == ["0000", "0002"]
    assert odom_frame.main(["apply", str(tmp_path), "--fits", str(fits)]) == 0
    assert applied == ["0000", "0002"]
    assert "0001" in capsys.readouterr().err
