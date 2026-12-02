"""validate_scene on synthetic scenes written to tmp_path."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import write_scene

from dataset_tools import validate_scene as vs


def test_clean_scene_passes(scene: Path):
    report = vs.validate_scene(scene)
    assert report.errors == []
    assert report.warnings == []
    assert report.status() == "OK"
    assert report.stats["frames"] == 4
    assert report.stats["points_mean"] == 32
    assert report.stats["cloud_dtype"] == "float32"
    assert report.extras == ["source_bag.txt", "T_cam_to_base.txt"]


def _write_gps(scene: Path, rows: np.ndarray) -> None:
    np.save(scene / "gps.npy", rows)


def _gps_rows(scene: Path, n: int = 8) -> np.ndarray:
    ts = np.loadtxt(scene / "data_ts.txt")
    rows = np.zeros((n, 8))
    rows[:, 0] = np.linspace(ts[0], ts[-1], n)
    rows[:, 1] = 50.1 + 1e-5 * np.arange(n)
    rows[:, 2] = 14.4 + 2e-5 * np.arange(n)
    rows[:, 3] = 227.0
    rows[:, 4] = 2
    rows[:, 5:8] = 0.2
    return rows


def test_a_well_formed_gps_file_is_an_extra_not_a_problem(scene: Path):
    _write_gps(scene, _gps_rows(scene))
    report = vs.validate_scene(scene)
    assert report.status() == "OK"
    assert "gps.npy" in report.extras
    assert report.stats["gps_fixes"] == 8


def test_gps_problems_are_warnings_not_errors(scene: Path):
    rows = _gps_rows(scene)
    rows[3, 1] = 120.0  # off the globe
    rows[[4, 5]] = rows[[5, 4]]  # and out of order
    _write_gps(scene, rows)
    report = vs.validate_scene(scene)
    assert report.errors == []
    assert any("coordinates outside" in w for w in report.warnings)
    assert any("not sorted" in w for w in report.warnings)


def test_gps_from_another_recording_is_flagged(scene: Path):
    rows = _gps_rows(scene)
    rows[:, 0] += 86_400.0  # a day later: this is not this scene's track
    _write_gps(scene, rows)
    report = vs.validate_scene(scene)
    assert report.errors == []
    assert any("does not overlap" in w for w in report.warnings)


def test_missing_required_file_is_an_error(scene: Path):
    (scene / "gravity_align.npy").unlink()
    report = vs.validate_scene(scene)
    assert any("gravity_align.npy is missing" in e for e in report.errors)
    assert report.status() == "FAIL"


def test_frame_count_mismatch_is_an_error(scene: Path):
    (scene / "images" / "00003.png").unlink()
    report = vs.validate_scene(scene)
    assert any("frame counts disagree" in e for e in report.errors)


def test_index_gap_is_an_error(scene: Path):
    (scene / "images" / "00001.png").rename(scene / "images" / "00009.png")
    report = vs.validate_scene(scene)
    assert any("contiguous" in e for e in report.errors)


def test_non_monotonic_timestamps_are_an_error(scene: Path):
    ts = np.loadtxt(scene / "data_ts.txt")
    ts[2], ts[3] = ts[3], ts[2]
    np.savetxt(scene / "data_ts.txt", ts)
    report = vs.validate_scene(scene)
    assert any("not monotonic" in e for e in report.errors)


def test_duplicate_timestamps_are_a_warning(scene: Path):
    ts = np.loadtxt(scene / "data_ts.txt")
    ts[2] = ts[1]
    np.savetxt(scene / "data_ts.txt", ts)
    report = vs.validate_scene(scene)
    assert report.errors == []
    assert any("duplicate timestamps" in w for w in report.warnings)


def test_bad_cloud_shape_is_an_error(scene: Path):
    np.save(scene / "clouds" / "00002.npy", np.zeros((10, 3), dtype=np.float32))
    report = vs.validate_scene(scene)
    assert any("expected (N, 4)" in e for e in report.errors)


def test_integer_cloud_dtype_is_an_error(scene: Path):
    np.save(scene / "clouds" / "00002.npy", np.zeros((10, 4), dtype=np.int32))
    report = vs.validate_scene(scene)
    assert any("float dtype" in e for e in report.errors)


def test_float64_clouds_are_accepted(tmp_path: Path):
    # The old HELHEST dataset stores float64 clouds.
    report = vs.validate_scene(write_scene(tmp_path / "0000", dtype=np.float64))
    assert report.status() == "OK"
    assert report.stats["cloud_dtype"] == "float64"


def test_nan_fraction_is_reported_and_warned(scene: Path):
    cloud = np.load(scene / "clouds" / "00000.npy")
    cloud[:16] = np.nan
    np.save(scene / "clouds" / "00000.npy", cloud)
    report = vs.validate_scene(scene)
    assert report.stats["nan_frac"] > 0.0
    assert any("non-finite" in w for w in report.warnings)


def test_odometry_jump_is_info_and_its_speed_a_warning(scene: Path):
    """A long step is no defect on its own -- across a hole in the frame clock
    it is what driving looks like; the speed it implies is what can be wrong."""
    transforms = np.load(scene / "transforms.npy")
    transforms[2, 0, 3] += 5.0
    np.save(scene / "transforms.npy", transforms)
    report = vs.validate_scene(scene, max_jump=1.0)
    assert report.errors == []
    assert any("jumps > 1.0 m" in m.text for m in report.messages if m.severity == vs.INFO)
    assert any("m/s" in w for w in report.warnings)
    assert report.stats["max_step_m"] == pytest.approx(5.2, abs=1e-6)


def test_a_step_no_robot_could_take_is_a_warning_even_when_it_is_short(scene: Path):
    """0.5 m is under max_jump, but 0.5 m in a frame period is not motion --
    it is a pose from another moment. See dataset_tools.gnss_guard."""
    transforms = np.load(scene / "transforms.npy")
    transforms[2, 0, 3] += 0.5
    np.save(scene / "transforms.npy", transforms)
    report = vs.validate_scene(scene, max_jump=1.0)

    assert report.errors == []
    assert not any("jumps >" in w for w in report.warnings)
    assert any("m/s" in w for w in report.warnings)
    assert report.stats["max_speed_mps"] > vs.MAX_SPEED


def test_non_orthonormal_transform_is_an_error(scene: Path):
    transforms = np.load(scene / "transforms.npy")
    transforms[1, :3, :3] *= 2.0
    np.save(scene / "transforms.npy", transforms)
    report = vs.validate_scene(scene)
    assert any("orthonormal" in e for e in report.errors)


def test_tilt_statistics_and_warning(scene: Path):
    from dataset_tools.transforms import euler_matrix

    gravity = np.load(scene / "gravity_align.npy")
    gravity[1] = euler_matrix(np.radians(50.0), 0.0, 0.0)[:3, :3]
    np.save(scene / "gravity_align.npy", gravity)
    report = vs.validate_scene(scene, max_tilt_deg=45.0)
    assert report.stats["tilt_max_deg"] == pytest.approx(50.0, abs=1e-6)
    assert any("tilted > 45.0 deg" in w for w in report.warnings)
    assert vs.validate_scene(scene, max_tilt_deg=60.0).warnings == []


def test_sync_offset_warning(scene: Path):
    pcd_ts = np.loadtxt(scene / "pcd_ts.txt")
    pcd_ts -= 0.2  # data_ts is the midpoint, so this is a 400 ms offset
    np.savetxt(scene / "pcd_ts.txt", pcd_ts)
    report = vs.validate_scene(scene)
    assert any("sync offset" in w for w in report.warnings)


def test_optional_extras_are_reported(scene: Path):
    # The extras are inspected, not just counted, so they have to be well formed.
    pose = " ".join(["1700000000.000000", *(f"{v:.6f}" for v in np.eye(4).ravel())])
    (scene / "odometry.txt").write_text("# Timestamp(sec) r11 ... 0 0 0 1\n" + pose + "\n")
    (scene / "height_maps").mkdir()
    (scene / "height_masks").mkdir()
    report = vs.validate_scene(scene)
    assert report.status() == "OK"
    for name in ("odometry.txt", "height_maps/"):
        assert name in report.extras


def test_strict_promotes_warnings_to_failures(scene: Path):
    ts = np.loadtxt(scene / "data_ts.txt")
    ts[2] = ts[1]
    np.savetxt(scene / "data_ts.txt", ts)
    report = vs.validate_scene(scene)
    assert report.status(strict=False) == "WARN"
    assert report.status(strict=True) == "FAIL"


def test_find_scenes_expands_a_dataset_root(tmp_path: Path):
    for name in ("0000", "0001", "0002"):
        write_scene(tmp_path / name, frames=2)
    (tmp_path / "not_a_scene").mkdir()
    (tmp_path / "scenes.csv").write_text("scene,bag,start_time,frames\n")

    scenes = vs.find_scenes([tmp_path])
    assert [s.name for s in scenes] == ["0000", "0001", "0002"]
    # An explicit scene directory is used as-is.
    assert vs.find_scenes([tmp_path / "0001"]) == [tmp_path / "0001"]
    with pytest.raises(FileNotFoundError):
        vs.find_scenes([tmp_path / "missing"])


def test_main_exit_codes_and_csv(tmp_path: Path, capsys):
    write_scene(tmp_path / "0000", frames=3)
    csv_path = tmp_path / "report.csv"
    assert vs.main([str(tmp_path), "--csv", str(csv_path)]) == 0
    header, row = csv_path.read_text().splitlines()
    assert header.split(",")[:3] == ["scene", "status", "frames"]
    assert row.split(",")[:3] == ["0000", "OK", "3"]

    (tmp_path / "0000" / "transforms.npy").unlink()
    assert vs.main([str(tmp_path)]) == 1
    assert "transforms.npy is missing" in capsys.readouterr().out


def test_main_markdown_table(tmp_path: Path, capsys):
    write_scene(tmp_path / "0000", frames=2)
    assert vs.main([str(tmp_path), "--csv", "-", "--markdown", "-q"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("| scene | status |")
    assert "| 0000 | OK | 2 |" in out.replace(" |  |", " |")


#: write_scene's first data_ts: ground truth on this clock overlaps the frames.
T0 = 1_700_000_000.0


def _write_gt(scene: Path, segments: list[tuple[float, float, int, str]], stray: int = 0) -> None:
    """Anchored ground truth at 10 Hz for the given (start, end, n_poses, reason) rows."""
    from dataset_tools import gt_io

    ts, poses = [], []
    for start, _end, n, _reason in segments:
        t = start + 0.1 * np.arange(n)
        T = np.tile(np.eye(4), (n, 1, 1))
        T[:, 0, 3] = 0.2 * np.arange(n)
        ts.append(t)
        poses.append(T)
    if stray:
        ts.append(9_000_000.0 + 0.1 * np.arange(stray))
        poses.append(np.tile(np.eye(4), (stray, 1, 1)))
    gt_io.write_trajectory(scene / "odometry.txt", np.concatenate(ts), np.concatenate(poses))
    gt_io.write_segments(
        scene / "odometry_segments.txt",
        [gt_io.SegmentRow(i, s, e, n, r) for i, (s, e, n, r) in enumerate(segments)],
    )


def test_ground_truth_that_matches_its_segment_table_is_clean(scene: Path):
    _write_gt(scene, [(T0, T0 + 1.9, 20, "gap"), (T0 + 10.0, T0 + 10.9, 10, "end_of_run")])
    report = vs.validate_scene(scene)
    assert report.status() == "OK", (report.errors, report.warnings)
    assert report.stats["gt_poses"] == 30 and report.stats["gt_segments"] == 2


def test_a_segment_pose_count_that_disagrees_with_the_poses_is_an_error(scene: Path):
    _write_gt(scene, [(T0, T0 + 1.9, 20, "gap")])
    (scene / "odometry_segments.txt").write_text(f"# h\n0 {T0:.6f} {T0 + 1.9:.6f} 25 gap\n")
    report = vs.validate_scene(scene)
    assert any("n_poses is 25" in e for e in report.errors)


def test_overlapping_segments_are_an_error(scene: Path):
    _write_gt(scene, [(T0, T0 + 1.9, 20, "gap"), (T0 + 1.5, T0 + 2.4, 10, "end_of_run")])
    report = vs.validate_scene(scene)
    assert any("overlap" in e for e in report.errors)


def test_poses_outside_every_segment_and_unanchored_segments_are_warnings(scene: Path):
    _write_gt(scene, [(T0, T0 + 1.9, 20, "gap")], stray=3)
    T = np.loadtxt(scene / "odometry.txt", comments="#")
    T[0, 4] = 7.0  # first pose of the segment: x = 7, not the identity
    np.savetxt(scene / "odometry.txt", T, fmt="%.6f", header=vs.read_trajectory.__module__)
    report = vs.validate_scene(scene)
    assert not report.errors
    assert any("3 poses lie outside" in w for w in report.warnings)
    assert any("not the identity" in w for w in report.warnings)


def test_a_segment_table_without_odometry_is_an_error(scene: Path):
    (scene / "odometry_segments.txt").write_text("# h\n0 1.0 2.0 5 gap\n")
    report = vs.validate_scene(scene)
    assert any("odometry_segments.txt is present but odometry.txt is not" in e for e in report.errors)


def test_a_malformed_camera_extrinsic_is_an_error(scene: Path):
    np.savetxt(scene / "T_cam_to_base.txt", np.ones((4, 4)))
    report = vs.validate_scene(scene)
    assert any("T_cam_to_base.txt: not a rigid transform" in e for e in report.errors)
    np.savetxt(scene / "T_cam_to_base.txt", np.eye(4))
    assert not vs.validate_scene(scene).errors


def test_a_scene_of_camera_jpegs_is_a_scene(scene: Path):
    for p in (scene / "images").iterdir():
        p.rename(p.with_suffix(".jpg"))
    report = vs.validate_scene(scene)
    assert report.errors == [] and report.stats["frames"] == 4
    assert report.stats["image_format"] == "jpg"


def test_images_other_than_the_root_declares_are_an_error(scene: Path):
    (scene.parent / "manifest.json").write_text('{"images": {"extension": "jpg"}}')
    report = vs.validate_scene(scene)
    assert any("the root declares .jpg" in e for e in report.errors)
    assert report.status() == "FAIL"


def test_two_image_formats_in_one_scene_are_an_error(scene: Path):
    (scene / "images" / "00003.png").rename(scene / "images" / "00003.jpg")
    report = vs.validate_scene(scene)
    assert any("more than one format" in e for e in report.errors)


# --------------------------------------------------------------------------
# coded messages, proprioception, holes, clouds, derived products, the root
# --------------------------------------------------------------------------
def _codes(report: vs.SceneReport, severity: str | None = None) -> set[str]:
    return {m.code for m in report.messages if severity is None or m.severity == severity}


def test_proprio_stamped_on_the_boot_clock_or_leaving_the_frames_uncovered_warns(tmp_path: Path):
    scene = write_scene(tmp_path / "0000", frames=100)  # 10 s of frames
    t0 = 1_700_000_000.0
    t = np.r_[0.12, 0.13, t0 + np.arange(0, 4, 0.01), t0 + np.arange(6, 7, 0.01)]  # boot rows, a 2 s hole, short end
    np.save(scene / "joint_states.npy", np.c_[t, np.zeros((len(t), 9))])
    np.save(scene / "cmd_vel.npy", np.c_[t0 + np.arange(0, 3, 0.1), np.zeros((30, 6))])
    report = vs.validate_scene(scene)
    assert {"PROPRIO_T0", "PROPRIO_GAP", "PROPRIO_COVERAGE"} <= _codes(report, vs.WARNING)
    # cmd_vel runs only while the autonomy drives: its coverage is not a defect.
    cmd = [m for m in report.messages if m.text.startswith("cmd_vel.npy")]
    assert cmd and all(m.severity == vs.INFO for m in cmd)


def test_a_hole_in_the_frame_clock_is_info_with_its_place(tmp_path: Path):
    scene = write_scene(tmp_path / "0000", frames=6)
    ts = np.loadtxt(scene / "data_ts.txt")
    ts[3:] += 5.0
    np.savetxt(scene / "data_ts.txt", ts)
    np.savetxt(scene / "pcd_ts.txt", ts - 0.005)
    report = vs.validate_scene(scene, max_jump=10.0)
    gap = next(m for m in report.messages if m.code == "FRAME_GAP")
    assert gap.severity == vs.INFO and gap.t0 == pytest.approx(0.2) and gap.t1 == pytest.approx(5.3)
    assert report.stats["max_frame_gap_s"] == pytest.approx(5.1)
    assert report.status() == "OK"


def test_every_cloud_header_is_read_for_empty_frames(tmp_path: Path):
    scene = write_scene(tmp_path / "0000", frames=40)
    np.save(scene / "clouds" / "00013.npy", np.empty((0, 4), dtype=np.float32))  # not among the 8 sampled
    report = vs.validate_scene(scene)
    assert "CLOUD_EMPTY" in _codes(report, vs.WARNING)
    assert report.stats["clouds_empty"] == 1


def test_derived_files_must_name_frames_of_the_scene(tmp_path: Path):
    scene = write_scene(tmp_path / "0000", frames=4)
    (scene / "height_maps").mkdir()
    for i in (0, 3, 7):
        np.savez(scene / "height_maps" / f"{i:05d}.npz", height_map=np.zeros((2, 2)))
    (scene / "height_masks.stale-20261001-120000").mkdir()
    report = vs.validate_scene(scene)
    assert "DERIVED_INDEX" in _codes(report, vs.ERROR)
    assert "DERIVED_STALE" in _codes(report, vs.INFO)


def test_a_truncated_npz_member_is_unreadable(tmp_path: Path):
    scene = write_scene(tmp_path / "0000", frames=1)
    (scene / "height_maps").mkdir()
    buf = io.BytesIO()
    np.save(buf, np.zeros((128, 128)))
    with zipfile.ZipFile(scene / "height_maps" / "00000.npz", "w") as z:  # directory intact, member cut
        z.writestr("height_map.npy", buf.getvalue()[:1000])
    assert "UNREADABLE" in _codes(vs.validate_scene(scene), vs.ERROR)


def test_root_checks_and_the_allowlist_make_strict_a_gate(tmp_path: Path, capsys):
    root = tmp_path / "root"
    write_scene(root / "0000")
    write_scene(root / "0001")  # also says synthetic_bag: two scenes from one bag
    a = vs.validate_scene(root / "0000")
    roots = vs.validate_root(root, [a, vs.validate_scene(root / "0001")])
    assert [m.code for m in roots] == ["ROOT_DUP_BAG"]
    (root / "0001" / "source_bag.txt").write_text("other_bag\n")

    gravity = np.load(root / "0000" / "gravity_align.npy")
    gravity[1] = np.diag([1.0, -1.0, -1.0])  # upside down: a roll-over
    np.save(root / "0000" / "gravity_align.npy", gravity)
    assert vs.main([str(root), "--strict", "-q"]) == 1
    (root / vs.EXPECT_FILE).write_text('{"expected": [["0000", "TILT"], ["*", "GPS"]]}')
    out = tmp_path / "v.json"
    assert vs.main([str(root), "--strict", "-q", "--json", str(out)]) == 0
    doc = json.loads(out.read_text())
    tilt = next(m for m in doc["scenes"]["0000"]["messages"] if m["code"] == "TILT")
    assert tilt["expected"] is True and tilt["severity"] == vs.WARNING
    assert [m["code"] for m in doc["root"]] == ["EXPECT_UNUSED"]


def test_the_keyframe_lists_are_checked_against_the_manifest_s_hold_out(tmp_path: Path):
    """A held-out scene in keyframes_train.lst is the one mistake the old
    one-list-per-root layout made impossible; now the validator makes it loud."""
    root = tmp_path / "root"
    write_scene(root / "0000")
    write_scene(root / "0001")
    (root / "0001" / "source_bag.txt").write_text("other_bag\n")
    (root / "manifest.json").write_text(json.dumps({"held_out": {"scenes": ["0001"]}}))
    (root / "keyframes.lst").write_text(
        "0000/clouds/00000.npy 0000/images/00000.png\n0001/clouds/00000.npy 0001/images/00000.png\n"
    )
    (root / "keyframes_train.lst").write_text("0000/clouds/00000.npy 0000/images/00000.png\n")
    (root / "keyframes_heldout.lst").write_text("0001/clouds/00000.npy 0001/images/00000.png\n")
    reports = [vs.validate_scene(root / "0000"), vs.validate_scene(root / "0001")]
    assert [m for m in vs.validate_root(root, reports) if m.code == "ROOT_KEYFRAMES"] == []

    (root / "keyframes_train.lst").write_text(
        "0000/clouds/00000.npy x\n0001/clouds/00000.npy x\n0007/clouds/00000.npy x\n"
    )
    (root / "keyframes_heldout.lst").write_text("0000/clouds/00000.npy x\n")
    msgs = [m for m in vs.validate_root(root, reports) if m.code == "ROOT_KEYFRAMES"]
    assert any(m.severity == vs.ERROR and "held-out scene(s) 0001" in m.text for m in msgs)
    assert any("not on disk: 0007" in m.text for m in msgs)
    assert any("does not hold out: 0000" in m.text for m in msgs)


def test_duplicate_segment_numbers_are_an_error(scene: Path):
    _write_gt(scene, [(T0, T0 + 1.9, 20, "gap"), (T0 + 10.0, T0 + 10.9, 10, "end_of_run")])
    (scene / "odometry_segments.txt").write_text(
        f"# h\n1 {T0:.6f} {T0 + 1.9:.6f} 20 gap\n1 {T0 + 10.0:.6f} {T0 + 10.9:.6f} 10 end_of_run\n"
    )
    report = vs.validate_scene(scene)
    assert any("not unique" in e for e in report.errors)


def test_a_repeated_stamp_does_not_inflate_the_max_speed(scene: Path):
    ts = np.loadtxt(scene / "data_ts.txt")
    ts[2] = ts[1]  # 0.2 m over dt = 0 is not 200 km/s
    np.savetxt(scene / "data_ts.txt", ts)
    report = vs.validate_scene(scene)
    assert not any("m/s" in w for w in report.warnings)
    assert report.stats["max_speed_mps"] == pytest.approx(2.0)


def test_images_without_a_camera_extrinsic_are_a_warning(scene: Path):
    (scene / "T_cam_to_base.txt").unlink()
    report = vs.validate_scene(scene)
    assert [m.code for m in report.messages if m.severity == vs.WARNING] == ["NO_CAM_EXTRINSIC"]


def test_transforms_not_anchored_at_frame_0_is_a_warning(scene: Path):
    T = np.load(scene / "transforms.npy")
    T[:, 1, 3] += 50.0
    np.save(scene / "transforms.npy", T)
    report = vs.validate_scene(scene)
    assert [m.code for m in report.messages if m.severity == vs.WARNING] == ["ODO_ANCHOR"]


def _moving_gt(scene: Path, frames: int = 140, period: float = 1 / 14) -> tuple[np.ndarray, np.ndarray]:
    """A scene whose transforms.npy is odometry.txt (one segment, 50 Hz) sampled at data_ts, as the extractor does.

    The robot drives from rest at 1.5 m/s into a left curve, so a clock offset changes the motion.
    """
    from dataset_tools import gt_io
    from dataset_tools.extract.sync import interpolate_poses
    from dataset_tools.transforms import euler_matrix

    write_scene(scene, frames=frames, period=period)
    data_ts = np.loadtxt(scene / "data_ts.txt")
    ts = np.arange(data_ts[0] - 0.5, data_ts[-1] + 0.5, 0.02)
    t = ts - ts[0]
    speed = np.minimum(t, 1.5)
    yaw = 0.05 * t**2
    xy = np.cumsum(np.stack([speed * np.cos(yaw), speed * np.sin(yaw)], axis=1) * 0.02, axis=0)
    poses = np.tile(np.eye(4), (len(ts), 1, 1))
    poses[:, :3, :3] = [euler_matrix(0.0, 0.0, a)[:3, :3] for a in yaw]
    poses[:, :2, 3] = xy
    poses = gt_io.anchor_to_first(poses)
    gt_io.write_trajectory(scene / "odometry.txt", ts, poses)
    gt_io.write_segments(scene / "odometry_segments.txt", [gt_io.SegmentRow(0, ts[0], ts[-1], len(ts), "end_of_run")])
    matched, _ = interpolate_poses(data_ts, ts, poses)
    np.save(scene / "transforms.npy", gt_io.anchor_to_first(matched))
    return ts, poses


def test_transforms_that_match_the_ground_truth_are_clean(tmp_path: Path):
    scene = tmp_path / "0000"
    _moving_gt(scene)
    report = vs.validate_scene(scene)
    assert report.status() == "OK", report.messages


def test_ground_truth_rotated_after_transforms_is_a_mismatch(tmp_path: Path):
    from dataset_tools import gt_io
    from dataset_tools.odom_frame import corrected
    from dataset_tools.transforms import euler_matrix

    scene = tmp_path / "0000"
    ts, poses = _moving_gt(scene)
    gt_io.write_trajectory(
        scene / "odometry.txt", ts, corrected(poses, euler_matrix(0.0, np.radians(0.8), 0.0)[:3, :3])
    )
    report = vs.validate_scene(scene)
    assert [m.code for m in report.messages if m.severity == vs.WARNING] == ["GT_MISMATCH"]


def test_transforms_one_frame_off_is_a_mismatch(tmp_path: Path):
    from dataset_tools import gt_io

    scene = tmp_path / "0000"
    _moving_gt(scene)
    T = np.load(scene / "transforms.npy")
    np.save(scene / "transforms.npy", gt_io.anchor_to_first(np.concatenate([T[1:], T[-1:]])))
    report = vs.validate_scene(scene)
    assert [m.code for m in report.messages if m.severity == vs.WARNING] == ["GT_MISMATCH"]


def test_heading_only_disagreement_is_a_mismatch(tmp_path: Path):
    """A pivot in place with frames off by one: the heading is wrong, the position is not."""
    from dataset_tools.transforms import euler_matrix

    scene = tmp_path / "0000"
    _moving_gt(scene)
    T = np.load(scene / "transforms.npy")
    T[5:] = T[5:] @ euler_matrix(0.0, 0.0, np.radians(1.0))[None]
    np.save(scene / "transforms.npy", T)
    report = vs.validate_scene(scene)
    assert [m.code for m in report.messages if m.severity == vs.WARNING] == ["GT_MISMATCH"]


def test_ground_truth_on_another_clock_is_a_warning(tmp_path: Path):
    from dataset_tools import gt_io

    scene = tmp_path / "0000"
    ts, poses = _moving_gt(scene)
    gt_io.write_trajectory(scene / "odometry.txt", ts + 1000.0, poses)
    gt_io.write_segments(
        scene / "odometry_segments.txt", [gt_io.SegmentRow(0, ts[0] + 1000.0, ts[-1] + 1000.0, len(ts), "end_of_run")]
    )
    report = vs.validate_scene(scene)
    assert [m.code for m in report.messages if m.severity == vs.WARNING] == ["GT_NO_OVERLAP"]


def test_check_attitude_may_hold_nan_rows_but_must_match_the_frames(scene: Path):
    att = np.tile(np.eye(3), (4, 1, 1))
    att[1] = np.nan
    np.save(scene / "check_attitude.npy", att)
    report = vs.validate_scene(scene)
    assert report.status() == "OK", report.messages
    assert "check_attitude.npy" in report.extras

    att[2, 0, 0] = np.nan  # a partly NaN matrix is not a missing frame
    np.save(scene / "check_attitude.npy", att[:3])
    codes = {m.code for m in vs.validate_scene(scene).messages if m.severity == vs.ERROR}
    assert codes == {"NONFINITE", "FRAME_COUNT"}

    att = np.tile(np.eye(3), (4, 1, 1))
    att[1] = np.nan  # dropped before the rotation test
    att[3] *= 2.0
    np.save(scene / "check_attitude.npy", att)
    codes = {m.code for m in vs.validate_scene(scene).messages if m.severity == vs.ERROR}
    assert codes == {"NOT_ROTATION"}
