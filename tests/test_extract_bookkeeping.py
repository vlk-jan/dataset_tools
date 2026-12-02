"""Bag discovery, scene selection, skip logic and scenes.csv merging."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from conftest import write_scene

from dataset_tools.extract import cli
from dataset_tools.extract.cli import _worker, build_parser, main, time_align_mode
from dataset_tools.extract.scene_io import (
    SCENES_CSV,
    SENTINEL_FILE,
    STATUS_FAILED,
    find_bags,
    merge_scenes_csv,
    parse_scene_selection,
    scene_is_complete,
)


def make_bag(root: Path, name: str) -> Path:
    bag = root / name
    bag.mkdir(parents=True)
    (bag / "metadata.yaml").write_text("rosbag2_bagfile_information:\n")
    (bag / f"{name}_0.mcap").write_bytes(b"")
    return bag


# ------------------------------------------------------------------ parser
def test_a_bad_time_align_value_is_refused_by_the_parser(tmp_path: Path, capsys):
    """Refused before any bag is opened: raised inside a worker it would take
    the whole process pool down with a BrokenProcessPool nobody can read."""
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args([str(tmp_path), str(tmp_path), "--time_align", "soon"])
    assert exc.value.code == 2
    assert "'soon'" in capsys.readouterr().err
    assert time_align_mode(" Auto ") == "auto"
    assert time_align_mode("-0.69") == "-0.69"


def test_a_keep_longer_than_the_stop_is_refused_by_the_parser(tmp_path: Path, capsys):
    """Refused before the workers start, which clear the scene's outputs before they check."""
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), str(tmp_path), "--trim_idle", "5", "10"])
    assert exc.value.code == 2 and "--trim_idle" in capsys.readouterr().err


# --------------------------------------------------------------------- bags
def test_find_bags_requires_metadata_yaml(tmp_path: Path):
    make_bag(tmp_path, "bag_b")
    make_bag(tmp_path, "bag_a")
    (tmp_path / "notes").mkdir()  # no metadata.yaml -> ignored
    (tmp_path / "loose.mcap").write_bytes(b"")

    assert [b.name for b in find_bags(tmp_path)] == ["bag_a", "bag_b"]


def test_find_bags_accepts_a_single_bag_directory(tmp_path: Path):
    bag = make_bag(tmp_path, "one_bag")
    assert find_bags(bag) == [bag]


def test_find_bags_on_empty_directory(tmp_path: Path):
    assert find_bags(tmp_path) == []


def test_find_bags_missing_path(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        find_bags(tmp_path / "nope")


# ---------------------------------------------------------------- selection
def test_scene_selection_none_selects_everything():
    assert parse_scene_selection(None) is None
    assert parse_scene_selection([]) is None


@pytest.mark.parametrize(
    "tokens, expected",
    [
        (["3"], [3]),
        (["1", "4"], [1, 4]),
        (["1,4"], [1, 4]),
        (["2-5"], [2, 3, 4, 5]),
        (["0,7-9"], [0, 7, 8, 9]),
        (["5-3"], [3, 4, 5]),  # reversed range
    ],
)
def test_scene_selection_indices(tokens, expected):
    selected = parse_scene_selection(tokens)
    assert [i for i in range(10) if selected(i, "bag")] == expected


def test_scene_selection_by_bag_name():
    selected = parse_scene_selection(["26-08-21-stromovka-roads_0", "4"])
    assert selected(0, "26-08-21-stromovka-roads_0")
    assert selected(4, "anything")
    assert not selected(1, "other_bag")


# ------------------------------------------------------------- completeness
def test_scene_is_complete(tmp_path: Path):
    scene = write_scene(tmp_path / "0000", frames=3)
    assert scene_is_complete(scene)

    (scene / SENTINEL_FILE).unlink()  # crashed before finishing
    assert not scene_is_complete(scene)


def test_scene_is_incomplete_on_count_mismatch(tmp_path: Path):
    scene = write_scene(tmp_path / "0000", frames=3)
    (scene / "clouds" / "00002.npy").unlink()
    assert not scene_is_complete(scene)


def test_scene_is_incomplete_when_empty(tmp_path: Path):
    scene = tmp_path / "0000"
    (scene / "images").mkdir(parents=True)
    (scene / "clouds").mkdir()
    (scene / "data_ts.txt").write_text("")
    (scene / "pcd_ts.txt").write_text("")
    (scene / SENTINEL_FILE).write_text("bag\n")
    assert not scene_is_complete(scene)


def test_missing_scene_dir_is_incomplete(tmp_path: Path):
    assert not scene_is_complete(tmp_path / "9999")


# ---------------------------------------------------------------- scenes.csv
def test_merge_scenes_csv_recovers_rows_of_skipped_scenes(tmp_path: Path):
    write_scene(tmp_path / "0000", frames=4, start_time=1_700_000_000.0)
    write_scene(tmp_path / "0001", frames=2, start_time=1_700_000_500.0)
    (tmp_path / "0002").mkdir()  # no source_bag.txt -> not a finished scene

    rows = merge_scenes_csv(tmp_path).read_text().splitlines()
    assert len(rows) == 3
    assert rows[1] == "0000,synthetic_bag,1700000000.000000,4"
    assert rows[2] == "0001,synthetic_bag,1700000500.000000,2"


def test_merge_scenes_csv_ignores_non_scene_entries(tmp_path: Path):
    write_scene(tmp_path / "0000", frames=4, start_time=1_700_000_000.0)
    (tmp_path / "notes").mkdir()
    (tmp_path / "0001.txt").write_text("")
    rows = merge_scenes_csv(tmp_path).read_text().splitlines()
    assert rows == ["scene,bag,start_time,frames", "0000,synthetic_bag,1700000000.000000,4"]


def test_merge_scenes_csv_replaces_a_linked_scenes_csv_instead_of_writing_through_it(tmp_path: Path):
    """Link roots share an older release's scenes.csv; rewriting it must not change that release."""
    old = tmp_path / "old" / SCENES_CSV
    old.parent.mkdir()
    old.write_text("scene,bag,start_time,frames\n0000,old_bag,1.000000,1\n0001,old_bag,2.000000,1\n")
    before = old.read_text()
    root = tmp_path / "new"
    write_scene(root / "0000", frames=4, start_time=1_700_000_000.0)
    (root / SCENES_CSV).symlink_to(old)

    rows = merge_scenes_csv(root).read_text().splitlines()
    assert old.read_text() == before
    assert not (root / SCENES_CSV).is_symlink()
    assert rows == ["scene,bag,start_time,frames", "0000,synthetic_bag,1700000000.000000,4"]


# -------------------------------------------------------------------- CLI
def test_cli_takes_explicit_topics_and_an_extrinsic():
    args = build_parser().parse_args(
        [
            "in",
            "out",
            "--cam",
            "/cam/image/compressed",
            "--lidar",
            "/lidar/points",
            "--odom",
            "/fixposition/odometry_enu",
            "--imu",
            "/odin1/imu",
            "--base_frame",
            "base_link",
            "--lidar_extrinsic",
            "0.1",
            "0",
            "0.2",
            "0",
            "0",
            "0",
            "--jobs",
            "8",
        ]
    )
    assert (args.input_dir, args.output_dir) == ("in", "out")
    assert args.lidar == "/lidar/points"
    assert args.lidar_extrinsic == [0.1, 0.0, 0.2, 0.0, 0.0, 0.0]
    assert args.jobs == 8
    # New flags default to the previous behaviour.
    assert args.overwrite is False and args.scenes is None and args.start_index == 0


def test_main_reports_missing_input(tmp_path: Path):
    assert main([str(tmp_path / "nope"), str(tmp_path / "out")]) == 2


def test_main_reports_no_bags(tmp_path: Path):
    (tmp_path / "in").mkdir()
    assert main([str(tmp_path / "in"), str(tmp_path / "out")]) == 2


def test_main_skips_complete_scenes_and_writes_index(tmp_path: Path):
    make_bag(tmp_path / "bags", "synthetic_bag")
    out = tmp_path / "out"
    write_scene(out / "0000", frames=3)  # pretend it was extracted already

    assert main([str(tmp_path / "bags"), str(out), "--jobs", "1"]) == 0
    rows = (out / SCENES_CSV).read_text().splitlines()
    assert rows[1].startswith("0000,synthetic_bag,")
    # The skipped scene was never measured, so the disk figures pick it up.
    usage = json.loads((out / "disk_usage.json").read_text())
    assert list(usage["scenes"]) == ["0000"] and usage["scenes"]["0000"]["frames"] == 3


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_main_reports_failures_with_nonzero_exit(tmp_path: Path, jobs: str):
    # A directory with a metadata.yaml but no readable bag makes the reader fail.
    make_bag(tmp_path / "bags", "broken_bag_a")
    make_bag(tmp_path / "bags", "broken_bag_b")
    out = tmp_path / "out"
    assert main([str(tmp_path / "bags"), str(out), "--jobs", jobs]) == 1
    # ... and the index only lists scenes that actually finished.
    assert (out / SCENES_CSV).read_text().splitlines() == ["scene,bag,start_time,frames"]


def _dying_worker(bag_path, output_dir, idx, args):
    os._exit(1)  # an OOM kill or a segfault in the decoder: the pool breaks, not an exception


def test_a_worker_that_dies_is_a_failure_not_an_abort(tmp_path: Path, monkeypatch):
    """A broken pool still reaches the summary and the index; every bag is accounted for."""
    make_bag(tmp_path / "bags", "bag_a")
    make_bag(tmp_path / "bags", "bag_b")
    out = tmp_path / "out"
    monkeypatch.setattr(cli, "_worker", _dying_worker)
    assert main([str(tmp_path / "bags"), str(out), "--jobs", "2"]) == 1
    assert (out / SCENES_CSV).read_text().splitlines() == ["scene,bag,start_time,frames"]


def test_worker_turns_exceptions_into_failed_results(tmp_path: Path):
    args = build_parser().parse_args([str(tmp_path), str(tmp_path)])
    result = _worker(tmp_path / "missing_bag", tmp_path / "out", 3, args)
    assert result.status == STATUS_FAILED
    assert result.index == 3 and result.message
    # A failed scene leaves no sentinel, so it cannot end up in scenes.csv.
    assert not (tmp_path / "out" / "0003" / SENTINEL_FILE).exists()


def test_main_refuses_a_scene_that_holds_another_bag(tmp_path: Path):
    """A bag added in the middle of the list moves every later bag up one index;
    resuming must not skip the new bag because its index holds a finished scene
    of the bag that used to sort there."""
    make_bag(tmp_path / "bags", "bag_a")
    out = tmp_path / "out"
    write_scene(out / "0000", frames=3)  # extracted from "synthetic_bag"
    before = sorted(p.name for p in (out / "0000").iterdir())

    assert main([str(tmp_path / "bags"), str(out), "--jobs", "1"]) == 2
    assert main([str(tmp_path / "bags"), str(out), "--jobs", "1", "--overwrite"]) == 2
    assert sorted(p.name for p in (out / "0000").iterdir()) == before
