"""An atlas thumbnail older than its image is redrawn: rewritten (e.g. anonymized) images never keep old thumbnails."""

import os
from pathlib import Path

import cv2
import numpy as np
from make_atlas import THUMB_WIDTH, write_thumbs


class Access:
    scene_id = "0000"

    def __init__(self, scene: Path):
        self.scene = scene

    def frame_path(self, kind, index):
        return self.scene / kind / f"{index:05d}.jpg"

    def available_frames(self, kind):
        return {int(p.stem) for p in (self.scene / kind).glob("*.jpg")}


def test_a_thumbnail_older_than_its_image_is_redrawn(tmp_path):
    scene, atlas = tmp_path / "0000", tmp_path / "atlas"
    (scene / "images").mkdir(parents=True)
    image = scene / "images" / "00003.jpg"
    cv2.imwrite(str(image), np.full((400, 800, 3), 50, np.uint8))
    access, previous = Access(scene), {"thumbs": {"a": 3}}

    assert write_thumbs(access, atlas, {"a": 3}, {}) == (1, 0)
    assert write_thumbs(access, atlas, {"a": 3}, previous) == (0, 1)  # unchanged: kept

    cv2.imwrite(str(image), np.full((400, 800, 3), 200, np.uint8))  # the image rewritten
    thumb = atlas / "thumbs" / "0000a.jpg"
    os.utime(thumb, (image.stat().st_mtime - 10, image.stat().st_mtime - 10))
    assert write_thumbs(access, atlas, {"a": 3}, previous) == (1, 0)
    drawn = cv2.imread(str(thumb))
    assert drawn.shape[1] == THUMB_WIDTH and drawn.mean() > 150
