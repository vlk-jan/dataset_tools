"""helhest-anonymize on synthetic JPEG scenes, with stand-in detectors (no model weights, no recordings)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import write_scene

from dataset_tools import anonymize as an
from dataset_tools import validate_scene as vs

H, W = 256, 320
SQUARE = (100, 80, 124, 104)  # x0 y0 x1 y1 of the white "face"


class Bright:
    """A stand-in face detector: a box round every near-white blob, score 0.9."""

    def info(self):
        return {"model": "bright"}

    def __call__(self, crops):
        out = []
        for c in crops:
            n, _, stats, _ = cv2.connectedComponentsWithStats((c.min(axis=2) > 230).astype(np.uint8))
            out.append(np.array([[x, y, x + w, y + h, 0.9] for x, y, w, h, _ in stats[1:]], np.float32).reshape(-1, 5))
        return out


class Nothing:
    def info(self):
        return {"model": "nothing"}

    def __call__(self, crops):
        return [np.zeros((0, 5), np.float32) for _ in crops]


def detectors():
    return {"face": Bright(), "plate": Nothing(), "person": Nothing()}


def write_jpeg_scene(scene: Path, frames: int = 8, with_square=(0, 1)) -> Path:
    write_scene(scene, frames=frames)
    rng = np.random.default_rng(1)
    for i in range(frames):
        (scene / "images" / f"{i:05d}.png").unlink()
        # Texture like a camera's (pure noise re-encodes far worse than any photo).
        img = cv2.GaussianBlur(rng.integers(0, 200, (H, W, 3), dtype=np.uint8), (5, 5), 1.5)
        if i in with_square:
            x0, y0, x1, y1 = SQUARE
            img[y0:y1, x0:x1] = 255
        cv2.imwrite(str(scene / "images" / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return scene


@pytest.fixture
def roots(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    write_jpeg_scene(src / "0000")
    an.anonymize_scene(src / "0000", dst / "0000", detectors(), log=lambda _: None)
    return src, dst


def test_run_fills_the_face_and_keeps_the_rest(roots):
    src, dst = roots
    s, d = src / "0000", dst / "0000"
    assert (d / "images").is_dir() and not (d / "images").is_symlink()
    assert (d / "clouds").is_symlink() and (d / "clouds").resolve() == (s / "clouds").resolve()
    assert (d / "data_ts.txt").read_text() == (s / "data_ts.txt").read_text()
    meta, rec = an.read_record(d)
    # Seen in 0 and 1, extended 2 frames past the track's end: 0-3 filled, 4-7 the camera's bytes.
    assert sorted(set(rec["boxes"][:, 0].astype(int))) == [0, 1, 2, 3]
    for i in range(8):
        same = (d / "images" / f"{i:05d}.jpg").read_bytes() == (s / "images" / f"{i:05d}.jpg").read_bytes()
        assert same == (i >= 4)
    img = cv2.imread(str(d / "images" / "00000.jpg"))
    x0, y0, x1, y1 = SQUARE
    face = img[y0:y1, x0:x1].astype(float)
    assert face.std(axis=(0, 1)).max() < 2 and face.mean() < 200  # flat, and no longer white
    assert meta["counts"]["frames_filled"] == 4
    assert an.check_scene(d, everything=True, source=s) == []
    report = vs.validate_scene(d)
    assert not [m for m in report.messages if m.code.startswith("ANON")]


def test_changed_thresholds_reuse_the_detections(roots):
    src, dst = roots

    def no_models():
        raise AssertionError("must not detect again")

    an.anonymize_scene(src / "0000", dst / "0000", no_models, sel=an.Select(face=0.95), log=lambda _: None)
    _, rec = an.read_record(dst / "0000")
    assert len(rec["boxes"]) == 0
    for i in range(8):
        assert (dst / "0000/images" / f"{i:05d}.jpg").read_bytes() == (
            src / "0000/images" / f"{i:05d}.jpg"
        ).read_bytes()
    assert an.check_scene(dst / "0000", everything=True, source=src / "0000") == []


def test_a_newer_selection_code_rewrites_an_up_to_date_scene(roots, monkeypatch):
    src, dst = roots
    said = []
    an.anonymize_scene(src / "0000", dst / "0000", detectors(), log=said.append)
    assert said[-1].endswith("up to date")
    monkeypatch.setattr(an, "select", lambda *a, **k: np.zeros((0, 8), np.float32))  # now selects nothing
    an.anonymize_scene(src / "0000", dst / "0000", detectors(), log=said.append)
    assert not said[-1].endswith("up to date") and len(an.read_record(dst / "0000")[1]["boxes"]) == 0


def test_other_detection_settings_need_overwrite(roots):
    src, dst = roots
    with pytest.raises(SystemExit, match="overwrite"):
        an.anonymize_scene(src / "0000", dst / "0000", detectors(), cfg=an.Detect(grids=(1,)), log=lambda _: None)


def test_a_linked_scene_is_never_written_through(tmp_path):
    src = write_jpeg_scene(tmp_path / "src" / "0000")
    (tmp_path / "dst").mkdir()
    (tmp_path / "dst" / "0000").symlink_to(src)
    with pytest.raises(SystemExit, match="symlink"):
        an.anonymize_scene(src, tmp_path / "dst" / "0000", detectors(), log=lambda _: None)


def _codes(found):
    return {code for _, code, _ in found}


def test_check_catches_an_original_put_back(roots):
    src, dst = roots
    (dst / "0000/images/00001.jpg").write_bytes((src / "0000/images/00001.jpg").read_bytes())
    assert "ANON_HASH" in _codes(an.check_scene(dst / "0000"))


def test_check_catches_images_linked_to_the_originals(roots):
    src, dst = roots
    import shutil

    shutil.rmtree(dst / "0000/images")
    (dst / "0000/images").symlink_to(src / "0000/images")
    assert _codes(an.check_scene(dst / "0000")) == {"ANON_LINK"}


def test_check_catches_an_unprocessed_frame_and_an_unfilled_box(roots):
    src, dst = roots
    d = dst / "0000"
    _, rec = an.read_record(d)
    rec["top_score"][5] = np.nan
    # Frame 0 back to its original pixels, its hash updated: only the flatness check can see it.
    original = (src / "0000/images/00000.jpg").read_bytes()
    (d / "images/00000.jpg").write_bytes(original)
    rec["out_sha256"][0] = an.hashlib.sha256(original).hexdigest()
    rec["src_sha256"][0] = an.hashlib.sha256(b"something else").hexdigest()
    np.savez(d / an.LEDGER_NPZ, **rec)
    found = _codes(an.check_scene(d, everything=True))
    assert {"ANON_UNPROCESSED", "ANON_FILL"} <= found


def test_root_must_be_anonymized_whole_and_say_so(roots, tmp_path):
    src, dst = roots
    write_jpeg_scene(dst / "0001")  # a scene that never went through helhest-anonymize
    scenes = [dst / "0000", dst / "0001"]
    assert _codes(an.check_root(dst, scenes)) == {"ROOT_ANON"}
    (dst / "manifest.json").write_text(json.dumps({"dataset_version": "x"}))
    found = an.check_root(dst, [dst / "0000"])
    assert any("no 'anonymization' block" in t for _, _, t in found)
    (dst / "manifest.json").write_text(json.dumps({"anonymization": {}}))
    assert [t for _, _, t in an.check_root(dst, [dst / "0000"])] == [
        "manifest.json records no human audit (anonymization.audit)"
    ]
    (dst / "manifest.json").write_text(json.dumps({"anonymization": {"audit": {"frames": 3000, "leaks": 0}}}))
    assert an.check_root(dst, [dst / "0000"]) == []


def test_anonymization_findings_cannot_be_expected_away(roots):
    src, dst = roots
    (dst / "0000/images/00001.jpg").write_bytes((src / "0000/images/00001.jpg").read_bytes())
    report = vs.validate_scene(dst / "0000")
    vs.apply_expected([report], {("*", "ANON_HASH")})
    assert report.status() == "FAIL"


def test_gaps_are_bridged_and_track_ends_extended():
    box = [100, 100, 120, 120]
    cands = np.array([[0, an.FACE, 0.9, *box], [5, an.FACE, 0.9, *box], [20, an.FACE, 0.9, *box]], np.float32)
    sel = an.Select(dilate=1.0, face_dilate=1.0)
    rows = an.select(cands, 40, (256, 320), sel)
    frames = sorted(set(rows[:, 0].astype(int)))
    # 0..5 bridged (gap of 4); 20 is 15 frames on: only extended, 2 frames each way; nothing before 0.
    assert frames == [0, 1, 2, 3, 4, 5, 6, 7, 18, 19, 20, 21, 22]
    assert (rows[rows[:, 0] == 3, 2] == an.TEMPORAL).all()

    big = [[3, an.FACE, 0.4, 60, 100, 160, 200]]  # a 5x larger box 3 frames after a face: not the same track
    rows = an.select(np.array([[0, an.FACE, 0.9, *box], *big], np.float32), 10, (256, 320), sel)
    width = rows[(rows[:, 0] == 1) | (rows[:, 0] == 2), 6] - rows[(rows[:, 0] == 1) | (rows[:, 0] == 2), 4]
    assert ((width < 40) | (width > 100)).all()  # each box's own extension, nothing interpolated between them


def test_a_person_becomes_its_head_snapped_to_the_block_grid():
    cands = np.array([[0, 2, 0.9, 40, 40, 100, 240]], np.float32)  # detector 2: a person 200 px tall
    rows = an.select(cands, 1, (256, 320), an.Select(head_frac=0.3, head_width=0.6, dilate=1.0, extend=0))
    assert rows.shape == (1, 8) and rows[0, 1] == an.HEAD
    assert rows[0, 4:8].tolist() == [48, 32, 96, 112]  # x 52..88, y 40..100, then outward to multiples of 16
    assert (rows[0, 4:8] % an.GRID == 0).all()


OPTICAL = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])  # x right, y down, z forward


def roll(deg: float) -> list:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


def test_the_head_is_at_the_persons_end_that_is_up_in_the_world(tmp_path):
    cands = np.array([[f, 2, 0.9, 40, 40, 100, 240] for f in range(4)], np.float32)  # 60 x 200 in every frame
    sel = an.Select(head_frac=0.3, head_width=0.6, dilate=1.0, extend=0)
    rows = an.select(cands, 4, (256, 320), sel, up=np.array([0, 1, 2, 3], np.int8))
    assert rows[:, 4:8].tolist() == [
        [48, 32, 96, 112],  # upright: the top, as without ``up``
        [80, 80, 112, 208],  # up is the image's right: x 82..100, y 80..200
        [48, 176, 96, 240],  # upside down: the bottom, y 180..240
        [32, 80, 64, 208],  # up is the left: x 40..58
    ]
    np.save(tmp_path / "gravity_align.npy", np.array([roll(a) for a in (0, 90, 180, -90, 30)]))
    np.savetxt(tmp_path / "T_cam_to_base.txt", OPTICAL)
    assert an.image_up(tmp_path, 5).tolist() == [0, 3, 2, 1, 0]  # rolled onto its right side, up is on the left
    assert an.image_up(tmp_path / "no_such_scene", 3).tolist() == [0, 0, 0]


def test_a_robot_on_its_roof_fills_the_lower_end_of_a_person(tmp_path):
    src, dst = write_jpeg_scene(tmp_path / "src" / "0000", frames=2), tmp_path / "dst" / "0000"
    np.save(src / "gravity_align.npy", np.array([roll(180), roll(180)]))
    np.savetxt(src / "T_cam_to_base.txt", OPTICAL)
    person = {"face": Nothing(), "plate": Nothing(), "person": Bright()}  # the square (y 80..104) as a person
    sel = an.Select(dilate=1.0, extend=0)
    an.anonymize_scene(src, dst, person, an.Detect(grids=(1,)), sel, log=lambda _: None)
    meta, rec = an.read_record(dst)
    assert rec["boxes"][:, [5, 7]].tolist() == [[96, 112], [96, 112]]  # its lower quarter, y 98..104, snapped
    assert an.anonymize_scene(src, dst, person, an.Detect(grids=(1,)), sel, log=lambda _: None) == meta  # up to date
    labels = [{"scene": "0000", "frame": 0, "boxes": [(an.FACE, True, np.array([100, 98, 124, 104]))]}]
    assert an.evaluate(tmp_path / "dst", labels, {})["face"]["all"]["recall"] == 1.0  # as run does


def test_a_person_cut_by_a_tile_edge_is_no_head_when_a_taller_box_holds_it():
    edge = an.tiles(256, 320, 2, 0.15)[2][1]  # top of the lower 2x2 tiles
    tall = [0, 2, 0.9, 100, edge - 80, 140, edge + 60]
    legs = [0, 2, 0.9, 102, edge, 141, edge + 60]  # the same person seen by a lower tile
    alone = [0, 2, 0.9, 220, edge, 260, edge + 60]  # someone whose head is at the edge
    sel = an.Select(head_frac=0.2, head_width=1.0, dilate=1.0, extend=0)
    rows = an.select(np.array([tall, legs, alone], np.float32), 1, (256, 320), sel)
    assert len(rows) == 2 and sorted(rows[:, 4].tolist()) == [96, 208]  # the tall box and the lone one


def test_the_robots_tyre_is_no_person_unless_someone_is_seen_at_it():
    tyre = [0, 82, 38, 240]  # a tile's view of the tyre, at the image's left edge
    cands = np.array(
        [
            [0, 2, 0.9, *tyre],  # the tyre alone: dropped
            [1, 2, 0.9, *tyre],
            [1, 2, 0.4, 20, 60, 50, 240],  # a weak person whose head is at the tyre's: the tyre's fill stays
            [2, 2, 0.9, 4, 82, 40, 240],  # off the edge: a person, not the tyre
        ],
        np.float32,
    )
    sel = an.Select(dilate=1.0, extend=0, tyres=((0, 80, 40, 240),))
    rows = an.select(cands, 3, (256, 320), sel)
    assert rows[:, :2].tolist() == [[1, an.HEAD], [2, an.HEAD]]
    assert len(an.select(cands, 3, (256, 320), an.Select(dilate=1.0, extend=0, tyres=()))) == 3


def test_tiles_cover_the_image_and_map_detections_back():
    for n in (1, 2, 3):
        t = an.tiles(H, W, n, 0.15)
        assert len(t) == n * n and len({(x1 - x0, y1 - y0) for x0, y0, x1, y1 in t}) == 1
        cover = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in t:
            cover[y0:y1, x0:x1] = True
        assert cover.all()
    img = np.zeros((H, W, 3), np.uint8)
    img[200:220, 280:300] = 255
    top, cands = an.detect(img, detectors(), an.Detect(grids=(1, 2, 3)))
    assert top.tolist() == pytest.approx([0.9, 0.0, 0.0])
    assert (cands[:, 2:6] == [280, 200, 300, 220]).all(axis=1).all() and len(cands) == 3


def test_evaluate_and_sample(roots, tmp_path):
    src, dst = roots
    labels = [{"scene": "0000", "frame": 0, "boxes": [(an.FACE, True, np.array(SQUARE, float))]}]
    report = json.loads(json.dumps(an.evaluate(dst, labels, {})))  # the CLI prints it as JSON
    assert report["face"]["identifiable"]["recall"] == 1.0
    assert an.evaluate(dst, labels, {"face": 0.95})["face"]["all"]["recall"] == 0.0

    skip = tmp_path / "skip.txt"
    skip.write_text("0000_00000 0000_00001\n")
    csv_path = an.sample(dst, tmp_path / "audit", 6, 0, None, [skip])
    lines = csv_path.read_text().splitlines()
    assert len(lines) == 7 and not any(",0," in x or ",1," in x for x in lines[1:])
    assert len(list((tmp_path / "audit/frames").iterdir())) == 6


def test_bound(tmp_path):
    path = tmp_path / "audit.csv"
    path.write_text("scene,frame,file,verdict,note\n" + "0000,1,f,ok,\n" * 299)
    assert an.bound(path)["leak_rate_upper"] == pytest.approx(0.01, abs=2e-4)
    path.write_text("scene,frame,file,verdict,note\n" + "0000,1,f,ok,\n" * 998 + "0000,2,f,leak,\n0000,3,f,,\n")
    with pytest.raises(SystemExit, match="verdicts"):
        an.bound(path)
    assert an.clopper_pearson_upper(1, 1000) == pytest.approx(0.0047, abs=1e-4)


def test_bad_manual_boxes_and_low_thresholds_are_refused(roots):
    src, dst = roots
    for row in ([8, 10, 10, 50, 50], [3, 50, 10, 10, 50], [2.5, 10, 10, 50, 50], [1, 400, 10, 500, 50]):
        with pytest.raises(SystemExit, match="manual"):
            an.anonymize_scene(src / "0000", dst / "0000", detectors(), manual=np.array([row], np.float32), log=print)
    with pytest.raises(SystemExit, match="floor"):
        an.anonymize_scene(src / "0000", dst / "0000", detectors(), sel=an.Select(face=0.05), log=print)


def test_other_models_need_overwrite(roots):
    src, dst = roots
    other = an.identity(
        {"face": {"model": "x", "sha256": "1"}, "plate": {"model": "nothing"}, "person": {"model": "nothing"}}
    )
    with pytest.raises(SystemExit, match="models"):
        an.anonymize_scene(src / "0000", dst / "0000", detectors(), sel=an.Select(face=0.6), models=other, log=print)
    same = an.identity({k: d.info() for k, d in detectors().items()})
    an.anonymize_scene(src / "0000", dst / "0000", detectors(), sel=an.Select(face=0.6), models=same, log=print)


def test_another_image_directory_is_never_linked(tmp_path):
    src = write_jpeg_scene(tmp_path / "src" / "0000")
    (src / "images_png").mkdir()
    (src / "images_png" / "00000.png").write_bytes(b"x")
    with pytest.raises(SystemExit, match="holds images"):
        an.anonymize_scene(src, tmp_path / "dst" / "0000", detectors(), log=print)


def test_validate_checks_images_even_without_cloud_sampling(roots):
    src, dst = roots
    import shutil

    shutil.rmtree(dst / "0000/images")
    shutil.copytree(src / "0000/images", dst / "0000/images")
    codes = {m.code for m in vs.validate_scene(dst / "0000", n_sample=0).messages}
    assert "ANON_HASH" in codes


def test_residual_selects_cuda_without_tensorrt_and_caches_face_sessions(monkeypatch):
    import sys
    import types

    preloaded = []
    plate_calls = []
    face_sessions = []

    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    fake_ort = types.SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        preload_dlls=lambda: preloaded.append(True),
    )

    class FakeCenterFace:
        def __init__(self, in_shape=None, backend="onnxrt", override_execution_provider=None):
            self.ep = override_execution_provider
            self.shapes = []
            face_sessions.append(self)

        def __call__(self, img, threshold=0.2):
            self.shapes.append(img.shape[:2])
            return np.zeros((0, 5), np.float32), np.zeros((0, 10), np.float32)

    class FakePlates:
        def predict(self, crop):
            return []

    def fake_create_detector(name, conf_thresh=0.2, providers=None):
        plate_calls.append(providers)
        return FakePlates()

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "deface", types.ModuleType("deface"))
    monkeypatch.setitem(sys.modules, "deface.centerface", types.SimpleNamespace(CenterFace=FakeCenterFace))
    monkeypatch.setitem(sys.modules, "open_image_models", types.SimpleNamespace(create_detector=fake_create_detector))

    finder = an.Residual()
    assert preloaded == [True]
    assert plate_calls[-1] == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    img = np.zeros((H, W, 3), np.uint8)
    finder(img)
    finder(img)
    # 1 full frame + 4 equal-sized 2x2 tiles -> 2 cached sessions, each called only on its own shape.
    assert len(face_sessions) == 2
    assert all(s.ep == "CUDAExecutionProvider" for s in face_sessions)
    assert all(len(set(s.shapes)) == 1 for s in face_sessions)

    an.Residual(device="cpu")
    assert plate_calls[-1] == ["CPUExecutionProvider"]


def test_max_face_px_drops_giant_faces_before_temporal():
    cands = np.array(
        [
            [2, an.FACE, 0.9, 10, 10, 210, 210],  # 200x200 giant face FP -> dropped before temporal
            [2, an.FACE, 0.9, 20, 20, 60, 60],  # 40x40 normal face -> kept
            [2, an.HEAD, 0.9, 120, 10, 310, 250],  # large person box -> unaffected by max_face_px
        ],
        np.float32,
    )
    rows = an.select(cands, 6, (256, 320), an.Select(max_face_px=180.0, dilate=1.0, extend=2))
    faces = rows[rows[:, 1] == an.FACE]
    # Only the 40x40 face and its temporal extensions remain; no >=180px face box on any frame.
    assert len(faces) == 5 and (faces[:, 6] - faces[:, 4]).max() < 100
    assert (rows[:, 1] == an.HEAD).any()
    # Setting max_face_px=0 disables the cap.
    unfiltered = an.select(cands, 6, (256, 320), an.Select(max_face_px=0.0, dilate=1.0, extend=0))
    assert (unfiltered[unfiltered[:, 1] == an.FACE][:, 6] - unfiltered[unfiltered[:, 1] == an.FACE][:, 4]).max() >= 180


def test_head_fallback_drops_redundant_head_when_face_inside():
    cands = np.array(
        [
            # Person 1: face detected inside head -> redundant head box is dropped, tight face kept
            [0, an.HEAD, 0.9, 10, 20, 110, 220],  # head: x=[20,100], y=[20,70] (80x50)
            [0, an.FACE, 0.9, 45, 25, 75, 55],  # face: 30x30 inside head (ratio <= 3)
            # Person 2: no face detected -> head fallback is kept
            [0, an.HEAD, 0.9, 160, 20, 260, 220],  # head: x=[170,250], y=[20,70]
        ],
        np.float32,
    )
    rows = an.select(cands, 1, (256, 320), an.Select(dilate=1.0, face_dilate=1.0, extend=0))
    heads = rows[rows[:, 1] == an.HEAD]
    faces = rows[rows[:, 1] == an.FACE]
    assert len(faces) == 1
    assert len(heads) == 1 and heads[0, 4] >= 160  # only Person 2's head remains

    # A wide multi-person head box (> 3x the face width) is NOT dropped by a single face inside it: the face
    # may be the neighbour's (seen on a bench in 0001).
    crowd = np.array(
        [
            [0, an.HEAD, 0.9, 10, 20, 310, 220],  # head width 240
            [0, an.FACE, 0.9, 50, 30, 120, 100],  # face width 70 -> 240 > 3 * 70
        ],
        np.float32,
    )
    rows_crowd = an.select(crowd, 1, (256, 320), an.Select(dilate=1.0, face_dilate=1.0, extend=0))
    assert (rows_crowd[:, 1] == an.HEAD).any()
