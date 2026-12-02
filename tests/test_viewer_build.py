"""Viewer: the wire format and building a SimView scene (dataset_tools.viewer.wire, .build)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from helpers_viewer import make_root

from dataset_tools.transforms import poses_from_quat
from dataset_tools.viewer import loaders, windows, wire

# --------------------------------------------------------------------------
# wire format
# --------------------------------------------------------------------------


def test_write_static_bundle_lays_out_the_files_the_front_end_fetches(tmp_path):
    pytest.importorskip("simview")
    doc = {"model": {"x": "__b64__AAAA"}, "states": {"version": 4}}
    dest = tmp_path / "bundle"
    info = wire.write_static_bundle(doc, dest)
    assert info == {"blobs": 1, "bytes": 3}
    assert (dest / "model.json").is_file()
    assert (dest / "states.json").is_file()
    assert (dest / "blob" / "0").is_file()
    assert json.loads((dest / "model.json").read_text())["x"] == "/blob/0"
    # Moved into place whole: no staging directory is left beside it.
    assert [p.name for p in tmp_path.iterdir()] == ["bundle"]


def test_render_viewer_page_substitutes_urls_and_injects_the_static_base():
    pytest.importorskip("simview")
    page = wire.render_viewer_page("/simview-static", "/api/data/k", "<div id='x'></div>")
    assert 'window.__simviewStaticBase = "/api/data/k"' in page
    assert "/simview-static/js/main.js" in page
    assert '"./static/' not in page
    # SimView's modules resolve their own assets; the page needs no <base>.
    assert "<base" not in page
    assert "{{" not in page
    assert "<div id='x'></div>" in page


# --------------------------------------------------------------------------
# pose resolution and terrain
# --------------------------------------------------------------------------


def _roll_pitch(quat):
    """Roll and pitch, in degrees, of a [w, x, y, z] quaternion."""
    R = poses_from_quat(np.zeros((1, 3)), np.asarray(quat)[None])[0, :3, :3]
    return np.degrees(np.arctan2(R[2, 1], R[2, 2])), np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1)))


def _tilt_gravity(root: Path, scene: str, frames: int, roll_deg: float) -> None:
    """Rewrite gravity_align.npy so every frame carries a constant roll."""
    a = np.radians(roll_deg)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    np.save(root / scene / "gravity_align.npy", np.stack([R] * frames))


def _tilt_reference(root: Path, scene: str, frames: int, roll_deg: float) -> None:
    """Tilt gravity_align.npy, and write the same attitude as the independent
    check_attitude.npy the attitude check compares the ground truth with."""
    _tilt_gravity(root, scene, frames, roll_deg)
    np.save(root / scene / "check_attitude.npy", np.load(root / scene / "gravity_align.npy"))


def test_a_window_is_levelled_by_the_attitude_its_segment_anchor_discarded(tmp_path):
    """Re-anchoring a segment must keep its absolute roll and pitch (no fake levelling)."""
    from dataset_tools.viewer import build
    from dataset_tools.viewer import probe as probe_mod

    root_path = make_root(tmp_path, frames=12)
    _tilt_gravity(root_path, "0000", 12, 30.0)
    access = build.SceneAccess(probe_mod.DatasetRoot(root_path), "0000")
    window = access.window("seg000")
    frames = np.arange(window.frame_start, window.frame_end)
    track = build.resolve_poses(access, window, access.frame_ts[frames])

    # The anchor pose is the identity; levelled, it stands at the real attitude.
    roll, _ = _roll_pitch(track.quats[0])
    assert roll == pytest.approx(30.0, abs=0.5)


def test_a_single_frame_stands_at_its_own_attitude(tmp_path):
    """A one-frame view is robot-centric, but centred is not the same as level."""
    from dataset_tools.viewer import build
    from dataset_tools.viewer import probe as probe_mod

    root_path = make_root(tmp_path, frames=12)
    _tilt_gravity(root_path, "0000", 12, -20.0)
    access = build.SceneAccess(probe_mod.DatasetRoot(root_path), "0000")
    window = access.window(windows.frame_window_key(3))
    track = build.resolve_poses(access, window, access.frame_ts[3:4])
    assert np.allclose(track.positions, 0.0)  # still at the origin
    roll, _ = _roll_pitch(track.quats[0])
    assert roll == pytest.approx(-20.0, abs=0.5)


def test_a_scene_without_gravity_alignment_is_left_unlevelled(tmp_path):
    from dataset_tools.viewer import build
    from dataset_tools.viewer import probe as probe_mod

    root_path = make_root(tmp_path, frames=12, with_gravity=False)
    access = build.SceneAccess(probe_mod.DatasetRoot(root_path), "0000")
    window = access.window("seg000")
    frames = np.arange(window.frame_start, window.frame_end)
    track = build.resolve_poses(access, window, access.frame_ts[frames])
    assert np.allclose(track.quats[0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)


def _two_frames_apart(tmp_path, height_maps, masks=()):
    """A two-frame segment, the frames 6 m apart along x with these height maps
    (and masks); returns ``(access, frames, track, poses, opts, grid)`` for splatting."""
    from dataset_tools.viewer import build
    from dataset_tools.viewer import probe as probe_mod

    root_path = make_root(tmp_path, frames=2, with_height_maps=True)
    scene = root_path / "0000"
    ts = loaders.read_timestamps(scene / "data_ts.txt")
    with open(scene / "odometry.txt", "w") as fh:
        for i, t in enumerate(ts):
            T = np.eye(4)
            T[0, 3] = 6.0 * i
            fh.write(" ".join(f"{v:.9f}" for v in [t, *T.reshape(-1)]) + "\n")
    with open(scene / "odometry_segments.txt", "w") as fh:
        fh.write(f"0 {ts[0]:.6f} {ts[-1]:.6f} 2 end_of_run\n")
    for i, hm in enumerate(height_maps):
        np.savez_compressed(scene / "height_maps" / f"{i:05d}.npz", height_map=hm)
    for i, validity in enumerate(masks):
        np.savez_compressed(scene / "height_masks" / f"{i:05d}.npz", validity=validity)

    access = build.SceneAccess(probe_mod.DatasetRoot(root_path), "0000")
    window = access.window("seg000")
    frames = np.arange(window.frame_start, window.frame_end)
    track = build.resolve_poses(access, window, access.frame_ts[frames])
    poses = poses_from_quat(track.positions, track.quats)
    opts = build.BuildOptions().sanitized()
    grid = build._make_grid(track.positions, opts)
    return access, frames, track, poses, opts, grid


def test_terrain_under_the_robot_comes_from_the_frame_that_drove_over_it(tmp_path):
    """Height maps are distance-weighted, so drifted far observations don't lift the ground."""
    from dataset_tools.viewer import build

    # Two frames 6 m apart, each reporting flat ground at a different height.
    access, frames, track, poses, opts, grid = _two_frames_apart(
        tmp_path, [np.full((128, 128), float(i)) for i in range(2)]
    )
    build.splat_height_maps(access, grid, frames, poses, opts)
    height, _, _ = build._finish_terrain(grid, None)

    row, col, inside = grid.cell_of(track.positions[:, 0], track.positions[:, 1])
    assert inside.all()
    under = height[row[inside], col[inside]]
    # Both maps reach both robots, so a flat mean would put each on 0.5.
    assert under[0] == pytest.approx(0.0, abs=0.1)
    assert under[1] == pytest.approx(1.0, abs=0.1)


def test_validity_layer_reports_the_samples_that_decided_the_height(tmp_path):
    """A measured cell ignores extrapolations, however near they were taken."""
    from dataset_tools.viewer import build

    # Two frames 6 m apart. Each stands where the other only reaches with the
    # far edge of its map, worth ~2% of a sample directly underfoot. Frame 0
    # measured everything it saw; frame 1 extrapolated everything.
    access, frames, track, poses, opts, grid = _two_frames_apart(
        tmp_path,
        [np.full((128, 128), 1.0 if i == 0 else 0.0) for i in range(2)],
        [np.full((128, 128), 2 if i == 0 else 0, dtype=np.uint8) for i in range(2)],
    )
    build.splat_height_maps(access, grid, frames, poses, opts)
    height, layers, bounds = build._finish_terrain(grid, None)

    row, col, inside = grid.cell_of(track.positions[:, 0], track.positions[:, 1])
    under = layers["validity"][row[inside], col[inside]]
    assert bounds["validity"] == (0.0, 2.0)
    assert under[0] == pytest.approx(2.0, abs=0.1)
    # Only the distant frame measured it, and that measurement decides it.
    assert under[1] == pytest.approx(2.0, abs=0.1)
    # ... at full height: the near frame's invented ground would pull it to ~0.
    assert height[row[inside], col[inside]][1] == pytest.approx(1.0, abs=0.01)


def test_wheel_anchored_cells_do_not_read_as_measured(tmp_path):
    """Validity code 3 (DRIFT wheel anchors) counts as unmeasured, not better than 2."""
    from dataset_tools.viewer import build

    access, frames, track, poses, opts, grid = _two_frames_apart(
        tmp_path, [np.zeros((128, 128))] * 2, [np.full((128, 128), 3, dtype=np.uint8)] * 2
    )
    build.splat_height_maps(access, grid, frames, poses, opts)
    _, layers, _ = build._finish_terrain(grid, None)

    # An all-anchored scene carries no validity information at all, so the
    # layer is uniformly 0 -- and _finish_terrain drops uniform layers.
    assert "validity" not in layers or np.allclose(layers["validity"], 0.0)
    assert loaders.VALIDITY_RANK[3] == 0
    assert loaders.VALIDITY_LABELS[3] == "anchored"


def test_validity_rank_is_the_identity_on_every_published_root(tmp_path):
    """Existing masks only ever hold 0/1/2. Ranking must not move them."""
    assert list(loaders.VALIDITY_RANK[:3]) == [0, 1, 2]


def test_a_nan_in_a_height_map_does_not_poison_the_terrain(tmp_path):
    """NaN height-map cells are dropped before splatting."""
    from dataset_tools.viewer import build

    maps = [np.full((128, 128), float(i)) for i in range(2)]
    for hm in maps:
        hm[100:120, 100:120] = np.nan  # ahead and to the right of the robot
    access, frames, track, poses, opts, grid = _two_frames_apart(tmp_path, maps)
    with warnings.catch_warnings():
        # The undefined cast announces itself; the guard has to run before it.
        warnings.simplefilter("error", RuntimeWarning)
        stats = build.splat_height_maps(access, grid, frames, poses, opts)
    height, layers, _ = build._finish_terrain(grid, None)

    assert stats["used"] == 2
    assert np.isfinite(height).all()
    # The NaN cells are simply unobserved, not observed-as-nothing: they fill
    # from the trend around them and read as zero coverage.
    assert layers["coverage"].min() == 0.0
    row, col, inside = grid.cell_of(track.positions[:, 0], track.positions[:, 1])
    under = height[row[inside], col[inside]]
    assert under[0] == pytest.approx(0.0, abs=0.1)
    assert under[1] == pytest.approx(1.0, abs=0.1)


def _rewrite_odometry(scene: Path, roll_step_deg: float) -> None:
    """Straight-line odometry whose roll grows by a fixed step per frame."""
    ts = loaders.read_timestamps(scene / "data_ts.txt")
    with open(scene / "odometry.txt", "w") as fh:
        for i, t in enumerate(ts):
            a = np.radians(roll_step_deg * i)
            T = np.eye(4)
            T[:3, :3] = [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
            T[0, 3] = 0.3 * i
            fh.write(" ".join(f"{v:.9f}" for v in [t, *T.reshape(-1)]) + "\n")


def _attitude_of(root_path: Path, scene: str = "0000", key: str = "seg000") -> dict | None:
    from dataset_tools.viewer import build
    from dataset_tools.viewer import probe as probe_mod

    access = build.SceneAccess(probe_mod.DatasetRoot(root_path), scene)
    window = access.window(key)
    frames = np.arange(window.frame_start, window.frame_end)
    times = access.frame_ts[frames]
    gt = build.resolve_poses(access, window, times)
    scalars, _ = build.build_scalars(access, window, times, gt, None)
    return build.attitude_vs_reference(scalars)


def test_the_attitude_comparison_is_silent_when_the_ground_truth_agrees(tmp_path):
    """Ground truth that matches the reference scores zero in a levelled window."""
    root_path = make_root(tmp_path, frames=12)
    _tilt_reference(root_path, "0000", 12, 20.0)
    _rewrite_odometry(root_path / "0000", roll_step_deg=0.0)
    attitude = _attitude_of(root_path)
    assert attitude["median_error"] == pytest.approx(0.0, abs=0.2)
    assert attitude["gt_roll"][0] == pytest.approx(attitude["ref_roll"][0], abs=0.2)


def test_the_attitude_comparison_catches_ground_truth_that_rolls_away(tmp_path):
    """The failure this exists for: the odometry's own orientation wandering off
    while the reference, which does not depend on it, holds still."""
    root_path = make_root(tmp_path, frames=12)
    _tilt_reference(root_path, "0000", 12, 20.0)
    _rewrite_odometry(root_path / "0000", roll_step_deg=5.0)
    attitude = _attitude_of(root_path)
    assert attitude["median_error"] > 5.0
    assert attitude["error"][-1] > attitude["error"][0]
    # The reference is unmoved throughout; only the ground truth walks.
    assert attitude["ref_roll"][0] == pytest.approx(attitude["ref_roll"][-1], abs=0.2)


def test_a_scene_without_gravity_alignment_has_nothing_to_compare_against(tmp_path):
    assert _attitude_of(make_root(tmp_path, frames=12, with_gravity=False)) is None


# --------------------------------------------------------------------------
# sampling budgets against window length
# --------------------------------------------------------------------------


def test_a_short_window_gets_exactly_the_budgets_it_asked_for():
    """Most windows are short -- a median segment of a few dozen frames -- and
    nothing about them should change."""
    from dataset_tools.viewer.build import BuildOptions, budgets_for_window

    opts = BuildOptions()
    assert budgets_for_window(opts, 43) is opts
    assert budgets_for_window(opts, 1500) is opts


def test_a_long_window_samples_it_as_densely_as_a_short_one():
    """Sampling budgets scale with window length."""
    from dataset_tools.viewer.build import BuildOptions, budgets_for_window

    opts = BuildOptions()
    long = budgets_for_window(opts, 3000)
    assert long.max_hm_frames == 2 * opts.max_hm_frames
    assert long.max_cloud_frames == 2 * opts.max_cloud_frames
    assert long.max_cloud_points == 2 * opts.max_cloud_points


def test_the_budgets_stop_at_the_ceilings_the_ui_offers():
    """Budget scaling is capped at the option sliders' maxima."""
    from dataset_tools.viewer.build import BuildOptions, budgets_for_window

    huge = budgets_for_window(BuildOptions(), 17_443)
    assert huge == budgets_for_window(BuildOptions(), 6000)
    assert huge.sanitized() == huge
    # Cells are what the bundle is mostly made of, so they scale more slowly
    # than the samples do.
    assert huge.max_terrain_cells == 2 * BuildOptions().max_terrain_cells
    assert huge.max_hm_frames == 4 * BuildOptions().max_hm_frames


def test_a_long_window_keeps_the_terrain_resolution_its_parts_had(tmp_path):
    """A longer traverse gets a bigger cell budget instead of a coarser grid."""
    from dataset_tools.viewer.build import BuildOptions, _make_grid, budgets_for_window

    # A 160 m x 30 m traverse: 766k cells at 0.1 m, over the default budget and
    # inside the scaled one, which is where long merged windows land.
    positions = np.stack(
        [np.linspace(0, 160, 400), np.linspace(0, 30, 400), np.zeros(400)],
        axis=1,
    )
    opts = BuildOptions()
    assert _make_grid(positions, opts.sanitized()).res > opts.terrain_res
    assert _make_grid(positions, budgets_for_window(opts, 3000)).res == opts.terrain_res


def test_wheel_slip_is_the_commanded_speed_minus_the_measured_one(tmp_path):
    """Wheel slip (setpoint minus measured) is plotted on its own."""
    from dataset_tools.viewer import build
    from dataset_tools.viewer import probe as probe_mod

    root_path = make_root(tmp_path, frames=12)
    scene = root_path / "0000"
    setpoints = np.load(scene / "joint_states.npy").copy()
    setpoints[:, 4:7] = 2.0  # commanded, against the 1.5 rad/s the wheels did
    np.save(scene / "joint_setpoints.npy", setpoints)

    access = build.SceneAccess(probe_mod.DatasetRoot(root_path), "0000")
    window = access.window("seg000")
    times = access.frame_ts[np.arange(window.frame_start, window.frame_end)]
    gt = build.resolve_poses(access, window, times)
    scalars, _ = build.build_scalars(access, window, times, gt, None)
    for label in build.WHEEL_LABELS:
        assert scalars[f"wheel_slip_{label}"] == pytest.approx(0.5, abs=1e-6)


# --------------------------------------------------------------------------
# the window tables' verdict, without a build
# --------------------------------------------------------------------------


def _window_attitude_of(root_path: Path, key: str = "seg000") -> dict | None:
    from dataset_tools.viewer import build
    from dataset_tools.viewer import probe as probe_mod

    access = build.SceneAccess(probe_mod.DatasetRoot(root_path), "0000")
    return build.window_attitude(access, access.window(key))


def test_the_window_verdict_is_ok_when_the_ground_truth_tracks_the_reference(tmp_path):
    root_path = make_root(tmp_path, frames=12)
    _tilt_reference(root_path, "0000", 12, 20.0)
    _rewrite_odometry(root_path / "0000", roll_step_deg=0.0)
    verdict = _window_attitude_of(root_path)
    assert verdict["median"] == pytest.approx(0.0, abs=0.2)
    assert verdict["band"] == "ok"


def test_the_window_verdict_is_bad_when_the_ground_truth_rolls_away(tmp_path):
    root_path = make_root(tmp_path, frames=12)
    _tilt_reference(root_path, "0000", 12, 30.0)
    _rewrite_odometry(root_path / "0000", roll_step_deg=12.0)
    verdict = _window_attitude_of(root_path)
    assert verdict["median"] > 20.0
    assert verdict["band"] == "bad"


def test_the_window_verdict_is_the_panels_number(tmp_path):
    """One comparison, two places: the table must promise what the panel shows."""
    root_path = make_root(tmp_path, frames=12)
    _tilt_reference(root_path, "0000", 12, 20.0)
    _rewrite_odometry(root_path / "0000", roll_step_deg=5.0)
    panel = _attitude_of(root_path)
    table = _window_attitude_of(root_path)
    assert table["median"] == pytest.approx(panel["median_error"], abs=1e-6)
    assert table["band"] == panel["band"]


def test_there_is_no_window_verdict_without_gravity_alignment_or_ground_truth(tmp_path):
    assert _window_attitude_of(make_root(tmp_path, frames=12, with_gravity=False)) is None
    (tmp_path / "raw").mkdir()
    assert _window_attitude_of(make_root(tmp_path / "raw", frames=12, segments=False), "raw") is None


def test_the_attitude_comparison_has_no_nan_for_the_browser_to_choke_on():
    """meta.json is parsed by the browser, whose JSON has no NaN."""
    from dataset_tools.viewer import build

    keys = ("roll_deg_gt", "pitch_deg_gt", "roll_deg_ref", "pitch_deg_ref", "attitude_error_deg")
    scalars = {k: np.full(5, 1.0) for k in keys}
    scalars["roll_deg_ref"][2] = scalars["attitude_error_deg"][2] = np.nan  # a resample gap
    out = build.attitude_vs_reference(scalars)
    assert out["ref_roll"][2] is None and out["error"][2] is None and out["median_error"] == 1.0
    json.dumps(out, allow_nan=False)
    assert build.attitude_vs_reference({k: np.full(3, np.nan) for k in keys}) is None


def _odin1_scene(tmp_path: Path, roll_step_deg: float) -> Path:
    """A scene written as the extractor writes one since v2.3: odometry.txt
    anchored per segment and gravity_align.npy levelled from the same Odin1
    attitude, which rolls away by ``roll_step_deg`` per frame (failed GT)."""
    from dataset_tools.gt_io import anchor_to_first
    from dataset_tools.transforms import euler_matrix, level

    root_path = make_root(tmp_path, frames=12)
    scene = root_path / "0000"
    ts = loaders.read_timestamps(scene / "data_ts.txt")
    R_abs = np.stack([euler_matrix(np.radians(roll_step_deg * i), 0.0, 0.05 * i)[:3, :3] for i in range(12)])
    T = np.tile(np.eye(4), (12, 1, 1))
    T[:, :3, :3] = R_abs
    T[:, 0, 3] = 0.3 * np.arange(12)
    with open(scene / "odometry.txt", "w") as fh:
        for a, b in ((0, 6), (6, 12)):
            for t, P in zip(ts[a:b], anchor_to_first(T[a:b]), strict=True):
                fh.write(" ".join(f"{v:.9f}" for v in [t, *P.ravel()]) + "\n")
    np.save(scene / "gravity_align.npy", level(R_abs))
    meta = {"args": {"odom": "/odin1/odometry", "imu": "/odin1/odometry"}}
    (scene / "extract_meta.json").write_text(json.dumps(meta))
    return root_path


def test_gravity_from_the_odometry_itself_gives_no_attitude_verdict(tmp_path):
    """Since v2.3 gravity_align.npy is the Odin1 odometry's own attitude: against
    it, ground truth that rolls away 12 deg a frame scores 0 deg. No verdict, not a green one."""
    root_path = _odin1_scene(tmp_path, roll_step_deg=12.0)
    assert _window_attitude_of(root_path, "seg000") is None
    assert _window_attitude_of(root_path, "seg001") is None
    assert _attitude_of(root_path) is None


def test_the_gnss_ins_attitude_catches_odin1_ground_truth_that_rolls_away(tmp_path):
    """check_attitude.npy stays level while the Odin1's attitude rolls away."""
    root_path = _odin1_scene(tmp_path, roll_step_deg=12.0)
    check = np.stack([np.eye(3)] * 12)
    check[0] = np.nan  # the GNSS/INS had nothing for this frame: skipped
    np.save(root_path / "0000" / "check_attitude.npy", check)
    for key in ("seg000", "seg001"):
        assert _window_attitude_of(root_path, key)["band"] == "bad"
    attitude = _attitude_of(root_path)
    assert attitude["band"] == "bad" and attitude["error"][0] is None and attitude["ref_roll"][0] is None


def test_gravity_from_another_topic_than_the_odometry_is_a_reference(tmp_path):
    """A scene extracted with --imu other than --odom has an independent gravity_align,
    so it still checks. (No real root yet: v2.0-v2.2 took both from the Fixposition
    INS, v2.3+ both from the Odin1.)"""
    root_path = make_root(tmp_path, frames=12)
    _tilt_gravity(root_path, "0000", 12, 30.0)
    _rewrite_odometry(root_path / "0000", roll_step_deg=12.0)
    meta = root_path / "0000" / "extract_meta.json"
    assert _window_attitude_of(root_path) is None  # no extract_meta.json: unknown, no verdict
    meta.write_text(json.dumps({"args": {"odom": "/odin1/odometry", "imu": "/fixposition/odometry_enu"}}))
    assert _window_attitude_of(root_path)["band"] == "bad"


def test_a_single_frame_has_no_attitude_verdict(tmp_path):
    """A frame window's ground truth attitude is gravity_align itself: against an
    independent gravity_align it would score a green 0 deg for failed ground truth."""
    root_path = make_root(tmp_path, frames=12)
    _tilt_gravity(root_path, "0000", 12, 30.0)
    _rewrite_odometry(root_path / "0000", roll_step_deg=12.0)
    meta = {"args": {"odom": "/odin1/odometry", "imu": "/fixposition/odometry_enu"}}
    (root_path / "0000" / "extract_meta.json").write_text(json.dumps(meta))
    assert _attitude_of(root_path)["band"] == "bad"
    assert _attitude_of(root_path, key=windows.frame_window_key(8)) is None


@pytest.mark.parametrize(
    "check",
    [np.tile([1.0, 0, 0, 0], (12, 1)), np.zeros((0, 3, 3)), np.stack([np.eye(3)] * 5)],
    ids=["quaternion rows", "empty", "short"],
)
def test_a_malformed_check_attitude_gives_no_verdict_rather_than_a_crash(tmp_path, caplog, check):
    root_path = make_root(tmp_path, frames=12)
    np.save(root_path / "0000" / "check_attitude.npy", check)
    assert _window_attitude_of(root_path) is None
    assert _attitude_of(root_path) is None
    assert "check_attitude.npy of scene 0000" in caplog.text


def test_a_malformed_independent_gravity_align_gives_no_verdict(tmp_path, caplog):
    root_path = make_root(tmp_path, frames=12)
    _tilt_gravity(root_path, "0000", 5, 30.0)
    meta = {"args": {"odom": "/odin1/odometry", "imu": "/fixposition/odometry_enu"}}
    (root_path / "0000" / "extract_meta.json").write_text(json.dumps(meta))
    assert _window_attitude_of(root_path) is None
    assert "gravity_align.npy of scene 0000" in caplog.text
