#!/usr/bin/env python3
"""Anonymize the camera images of a root: fill faces, licence plates and the heads of detected people.

    helhest-anonymize run    <src_root> <dst_root> --weights DIR [--scenes 0000,0001] [--manual boxes.csv]
    helhest-anonymize check  <root> [--source <src_root>] [--all] [--rerun N --weights DIR] [--residual N]
    helhest-anonymize sample <root> <out_dir> --n 3000 [--seed 0] [--exclude FILE ...]
    helhest-anonymize eval   <root> <labels_coco.json> [--set face=0.2 ...]
    helhest-anonymize bound  <audit.csv>

``run`` reads ``<src_root>/<scene>/images`` (symlinks followed, nothing in the source is written) and builds
``<dst_root>/<scene>/`` as a real directory: ``images/`` as real files, the per-scene record
``anonymization.json`` + ``anonymization.npz``, and every other entry of the source scene as a relative
symlink to where it really lives.

Detection: EgoBlur Gen2 (faces, plates) and RT-DETR (people) on the full frame and on 2x2 and 3x3 tiles.
Every raw detection down to ``floor`` (0.1) is kept in the record, so thresholds can be changed and the images
rewritten without detecting again. Selection: per-detector thresholds; a person's box gives the
``head_frac`` at its end that is up in the world (the top of an upright image; the scene's
``gravity_align.npy`` tells when the robot lies on its side or roof), central ``head_width``, as a head box; gaps of up to ``max_gap`` frames in a track are bridged and track ends extended by
``extend`` frames; every box is dilated by ``dilate`` and snapped outward to the 16 px JPEG block grid.
Filling: each connected region of boxes is set to its mean colour. A frame with no box keeps the camera's
bytes; a frame with boxes is re-encoded once (JPEG q95 4:2:0, the camera's own settings).

``check`` is the release gate (helhest-validate runs its cheap part on every scene that has a record).
``sample`` draws frames for a human audit or for labelling, ``eval`` measures recall against hand labels,
``bound`` turns an audit into an upper bound on the leak rate.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from dataset_tools import image_format

LEDGER_JSON, LEDGER_NPZ = "anonymization.json", "anonymization.npz"
SCHEMA = "dataset_tools.anonymize@1"
#: Detectors, in the order of the record's columns: candidate class = index here.
DETECTORS = ("face", "plate", "person")
#: Filled box classes (a person detection becomes a head box); ``manual`` boxes come from ``--manual``.
FACE, PLATE, HEAD, MANUAL = 0, 1, 2, 3
CLASSES = ("face", "plate", "head", "manual")
DETECTED, TEMPORAL = 0, 1
#: JPEG 4:2:0 coding unit: a fill aligned to it decodes flat, with no ringing from outside.
GRID = 16
EGOBLUR_FILES = {"face": "ego_blur_face_gen2.jit", "plate": "ego_blur_lp_gen2.jit"}
PERSON_MODEL = "PekingU/rtdetr_r101vd_coco_o365"
PERSON_REVISION = "ff44b69152a72cc752677665fb4539507d56a99d"
#: Checks: a filled box's interior (eroded by FLAT_ERODE px) varies by at most FLAT_STD; outside the boxes a
#: re-encoded frame stays within OUTSIDE_MAD of its source; a re-run top score within RERUN_TOL of the record.
FLAT_ERODE, FLAT_STD, OUTSIDE_MAD, RERUN_TOL = 2, 1.5, 3.0, 0.05

ERROR, WARNING, INFO = "ERROR", "WARN", "INFO"


@dataclass(frozen=True)
class Detect:
    """How detection runs; a record whose settings differ cannot be reused."""

    grids: tuple[int, ...] = (1, 2, 3)
    overlap: float = 0.15
    floor: float = 0.1


@dataclass(frozen=True)
class Select:
    """Which raw detections become filled boxes (cheap to change: the images are rewritten from the record)."""

    face: float = 0.5
    plate: float = 0.5
    person: float = 0.6
    head_frac: float = 0.25
    head_width: float = 0.8
    dilate: float = 1.05
    face_dilate: float = 1.25
    max_face_px: float = 180.0
    max_gap: int = 7
    extend: int = 2
    gate_px: float = 40.0
    #: Where the 3x3 middle-row tiles see the robot's own tyres as people (HELHEST, 1296x1600); see `_tyres`.
    tyres: tuple[tuple[float, float, float, float], ...] = ((0, 408, 155, 888), (1421, 408, 1600, 888))


# ---------------------------------------------------------------------------
# Detectors: callables taking same-size BGR uint8 crops, returning per crop an (N, 5) [x0 y0 x1 y1 score]
# array in crop pixels, with an ``info()`` for the record. The heavy imports happen only here.
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_PATCHED = contextlib.ExitStack()
_patched = False  # an ExitStack is always truthy
atexit.register(_PATCHED.close)  # before interpreter teardown, which the patch's cleanup needs


class EgoBlur:
    """EgoBlur Gen2 (Apache-2.0 code and weights); scores unthresholded, NMS as Meta ships it."""

    def __init__(self, path: Path, kind: str, device: str):
        from gen2.script.constants import RESIZE_MAX_GEN2, RESIZE_MIN_GEN2
        from gen2.script.detectron2.export.torchscript_patch import patch_instances
        from gen2.script.predictor import PATCH_INSTANCES_FIELDS, ClassID, EgoblurDetector

        self.path = Path(path)
        global _patched
        if not _patched:  # once per process, as Meta's demo does: each entry scripts a class and leaks ~0.5 MiB
            _PATCHED.enter_context(patch_instances(fields=PATCH_INSTANCES_FIELDS))
            _patched = True
        self._det = EgoblurDetector(
            model_path=str(self.path),
            device=device,
            detection_class=ClassID.FACE if kind == "face" else ClassID.LICENSE_PLATE,
            score_threshold=0.0,
            nms_iou_threshold=0.3,
            resize_aug={"min_size_test": RESIZE_MIN_GEN2, "max_size_test": RESIZE_MAX_GEN2},
        )
        self._info = {"model": self.path.name, "sha256": sha256_file(self.path), "egoblur": _version("egoblur")}

    def info(self) -> dict:
        return self._info

    def __call__(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        import torch

        batch = torch.from_numpy(np.ascontiguousarray(np.stack(crops).transpose(0, 3, 1, 2))).to(self._det.device)
        x, orig_hw, model_hw = self._det.pre_process(batch)
        preds = self._det.inference(x)
        boxes, scores = self._det._post_process(preds, model_input_hw_list=model_hw, target_img_hw_list=orig_hw)
        return [
            np.column_stack([b.reshape(-1, 4), s.reshape(-1)]).astype(np.float32)
            for b, s in zip(boxes, scores, strict=True)
        ]


class Persons:
    """RT-DETR (Apache-2.0) people, from the Hugging Face hub at a pinned revision."""

    def __init__(self, model: str, revision: str | None, device: str):
        import torch
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

        self._torch = torch
        self.device = device
        self.processor = RTDetrImageProcessor.from_pretrained(model, revision=revision)
        self.model = RTDetrForObjectDetection.from_pretrained(model, revision=revision).to(device).eval()
        self.label = self.model.config.label2id["person"]
        self._info = {"model": model, "revision": revision, "transformers": _version("transformers")}

    def info(self) -> dict:
        return self._info

    def __call__(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        inputs = self.processor(images=[np.ascontiguousarray(c[:, :, ::-1]) for c in crops], return_tensors="pt").to(
            self.device
        )
        with self._torch.no_grad():
            out = self.model(**inputs)
        res = self.processor.post_process_object_detection(
            out, threshold=0.0, target_sizes=[c.shape[:2] for c in crops]
        )
        result = []
        for r in res:
            keep = (r["labels"] == self.label).cpu().numpy()
            boxes, scores = r["boxes"].cpu().numpy()[keep], r["scores"].cpu().numpy()[keep]
            result.append(np.column_stack([boxes.reshape(-1, 4), scores]).astype(np.float32))
        return result


def _version(package: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return None


IDENTITY_KEYS = ("model", "sha256", "revision")


def identity(info: dict) -> dict:
    """What names a detector's model in a record (not library versions)."""
    return {k: {kk: v[kk] for kk in IDENTITY_KEYS if kk in v} for k, v in info.items()}


def requested_models(weights: Path, person_model: str = PERSON_MODEL, revision: str | None = None) -> dict:
    """The identity ``build_detectors`` would record, without loading a model."""
    return {
        **{k: {"model": f, "sha256": sha256_file(weights / f)} for k, f in EGOBLUR_FILES.items()},
        "person": {
            "model": person_model,
            "revision": revision or (PERSON_REVISION if person_model == PERSON_MODEL else None),
        },
    }


def build_detectors(weights: Path, device: str, person_model: str = PERSON_MODEL, revision: str | None = None):
    missing = [f for f in EGOBLUR_FILES.values() if not (weights / f).is_file()]
    if missing:
        raise SystemExit(f"{weights}: missing {', '.join(missing)} (EgoBlur Gen2, www.projectaria.com/tools/egoblur)")
    return {
        "face": EgoBlur(weights / EGOBLUR_FILES["face"], "face", device),
        "plate": EgoBlur(weights / EGOBLUR_FILES["plate"], "plate", device),
        "person": Persons(
            person_model, revision or (PERSON_REVISION if person_model == PERSON_MODEL else None), device
        ),
    }


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def tiles(h: int, w: int, n: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """``n`` x ``n`` equal windows ``(x0, y0, x1, y1)`` covering an ``h`` x ``w`` image, neighbours overlapping."""
    if n == 1:
        return [(0, 0, w, h)]
    th = min(h, math.ceil(h / (n - (n - 1) * overlap)))
    tw = min(w, math.ceil(w / (n - (n - 1) * overlap)))
    ys = np.linspace(0, h - th, n).round().astype(int)
    xs = np.linspace(0, w - tw, n).round().astype(int)
    return [(int(x), int(y), int(x) + tw, int(y) + th) for y in ys for x in xs]


def detect(img: np.ndarray, detectors: dict, cfg: Detect) -> tuple[np.ndarray, np.ndarray]:
    """``(top, candidates)``: per detector the highest raw score in any view (0 when it returned nothing),
    and every detection at or above ``cfg.floor`` as rows ``[detector, score, x0, y0, x1, y1]``."""
    h, w = img.shape[:2]
    top = np.zeros(len(DETECTORS), np.float32)
    rows = []
    for k, name in enumerate(DETECTORS):
        for n in cfg.grids:
            windows = tiles(h, w, n, cfg.overlap)
            outs = detectors[name]([img[y0:y1, x0:x1] for x0, y0, x1, y1 in windows])
            for (x0, y0, _, _), d in zip(windows, outs, strict=True):
                if not len(d):
                    continue
                top[k] = max(top[k], float(d[:, 4].max()))
                d = d[d[:, 4] >= cfg.floor]
                rows.append(np.column_stack([np.full(len(d), k), d[:, 4], d[:, :4] + [x0, y0, x0, y0]]))
    return top, (np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, 6), np.float32))


# ---------------------------------------------------------------------------
# Selection: raw detections -> filled boxes [frame, class, origin, score, x0, y0, x1, y1]
# ---------------------------------------------------------------------------
def _scale(b: np.ndarray, s: float) -> np.ndarray:
    c, half = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) * s / 2
    return np.concatenate([c - half, c + half])


def _near(b: np.ndarray, others: np.ndarray | None, frames: int, gate_px: float) -> np.ndarray | None:
    """The box in ``others`` whose centre is nearest ``b``'s, if within its size plus ``gate_px`` per frame
    and of a size within 2x of ``b``'s (a small face never links to a large false detection)."""
    if others is None or not len(others):
        return None
    d = np.linalg.norm((others[:, :2] + others[:, 2:]) / 2 - (b[:2] + b[2:]) / 2, axis=1)
    size = max(b[2] - b[0], b[3] - b[1])
    ratio = np.maximum(others[:, 2] - others[:, 0], others[:, 3] - others[:, 1]) / max(size, 1e-6)
    d[(ratio < 0.5) | (ratio > 2)] = np.inf
    i = int(d.argmin())
    return others[i] if d[i] <= size + gate_px * frames else None


def temporal(rows: np.ndarray, n_frames: int, sel: Select) -> np.ndarray:
    """Boxes bridging gaps of up to ``max_gap`` frames in a track (linear) and extending track ends by
    ``extend`` frames (1.2x the box), as rows ``[frame, class, score, x0, y0, x1, y1]``."""
    out = []
    for c in np.unique(rows[:, 1]):
        mine = rows[rows[:, 1] == c]
        by = {int(f): mine[mine[:, 0] == f] for f in np.unique(mine[:, 0])}
        for f, here in by.items():
            for r in here:
                b = r[3:7]
                if _near(b, _boxes(by, f + 1), 1, sel.gate_px) is None:
                    for g in range(f + 2, min(f + sel.max_gap + 2, n_frames)):
                        if (m := _near(b, _boxes(by, g), g - f, sel.gate_px)) is not None:
                            out += [[t, c, r[2], *(b + (m - b) * (t - f) / (g - f))] for t in range(f + 1, g)]
                            break
                    else:
                        out += [[t, c, r[2], *_scale(b, 1.2)] for t in range(f + 1, min(f + sel.extend + 1, n_frames))]
                if _near(b, _boxes(by, f - 1), 1, sel.gate_px) is None:
                    out += [[t, c, r[2], *_scale(b, 1.2)] for t in range(max(f - sel.extend, 0), f)]
    return np.array(out, np.float32).reshape(-1, 7)


def _boxes(by: dict, f: int) -> np.ndarray | None:
    rows = by.get(f)
    return None if rows is None else rows[:, 3:7]


def _cut_by_tile(det: np.ndarray, shape: tuple[int, int], cfg: Detect) -> np.ndarray:
    """Person rows whose top lies on an inner tile's top edge while a taller person box of the same frame
    overlaps them: a tile's view of someone's lower body, whose top is not a head."""
    edges = np.array([y for n in cfg.grids for _, y, _, _ in tiles(*shape, n, cfg.overlap) if y > 0], np.float32)
    cut = np.zeros(len(det), bool)
    if not len(edges):
        return cut
    person = det[:, 1] == HEAD
    for i in np.flatnonzero(person & (np.abs(det[:, 4, None] - edges).min(axis=1) <= 2)):
        f, (x0, y0, x1) = det[i, 0], det[i, 3:6]
        o = det[person & (det[:, 0] == f) & (det[:, 4] < y0 - 4) & (det[:, 6] > y0)]
        overlap = np.minimum(o[:, 5], x1) - np.maximum(o[:, 3], x0)
        cut[i] = bool((overlap >= 0.3 * np.minimum(o[:, 5] - o[:, 3], x1 - x0)).any())
    return cut


def _drop_covered_heads(rows: np.ndarray, max_ratio: float = 4.5) -> np.ndarray:
    """Drop a person-derived head box when a tight face box already sits inside it on the same frame
    (unless the head box is much larger, e.g. a multi-person crowd or close-up person behind a tiny face)."""
    if not len(rows):
        return rows
    keep = np.ones(len(rows), bool)
    order = np.argsort(rows[:, 0], kind="stable")
    splits = np.flatnonzero(np.diff(rows[order, 0])) + 1
    for grp in np.split(order, splits):
        f_idx = grp[rows[grp, 1] == FACE]
        h_idx = grp[rows[grp, 1] == HEAD]
        if not (len(f_idx) and len(h_idx)):
            continue
        fx = (rows[f_idx, 4] + rows[f_idx, 6]) / 2
        fy = (rows[f_idx, 5] + rows[f_idx, 7]) / 2
        fw = rows[f_idx, 6] - rows[f_idx, 4]
        fh = rows[f_idx, 7] - rows[f_idx, 5]
        for hi in h_idx:
            x0, y0, x1, y1 = rows[hi, 4:8]
            hw, hh = x1 - x0, y1 - y0
            if (
                (fx >= x0) & (fx <= x1) & (fy >= y0) & (fy <= y1) & (hw <= max_ratio * fw) & (hh <= max_ratio * fh)
            ).any():
                keep[hi] = False
    return rows[keep]


def _tyres(c: np.ndarray, up: np.ndarray, shape: tuple[int, int], sel: Select) -> np.ndarray:
    """Person candidates that are the robot's tyre: IoU >= 0.8 with a ``sel.tyres`` rect, touching the image's
    side edge, bottom within 8 px of the rect's. One at or above the person threshold stays when another person
    candidate >= 0.3 (not hugging the side edges) or a face candidate >= 0.3 has its head centre inside its
    head box grown by 16 px: someone standing at the tyre keeps the fill it gave them."""
    w = shape[1]
    drop = np.zeros(len(c), bool)
    if not sel.tyres or not len(c):
        return drop
    r, b = np.asarray(sel.tyres, np.float32), c[:, 3:7]
    inter = np.prod((np.minimum(b[:, None, 2:], r[:, 2:]) - np.maximum(b[:, None, :2], r[:, :2])).clip(0, None), axis=2)
    iou = inter / (np.prod(b[:, 2:] - b[:, :2], axis=1)[:, None] + np.prod(r[:, 2:] - r[:, :2], axis=1) - inter)
    k = iou.argmax(axis=1)
    match = (
        (c[:, 1] == HEAD)
        & (iou.max(axis=1) >= 0.8)
        & ((b[:, 0] <= 2) | (b[:, 2] >= w - 2))
        & (np.abs(b[:, 3] - r[k, 3]) <= 8)
    )
    idx = np.flatnonzero(match & (c[:, 2] >= sel.person))
    p = (c[:, 1] == HEAD) & ~match & (c[:, 2] >= 0.3) & (b[:, 0] > 12) & (b[:, 2] < w - 12)
    head = _head(b[p], up[c[p, 0].astype(int)], sel)
    f = (c[:, 1] == FACE) & (c[:, 2] >= 0.3) & (np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) < sel.max_face_px)
    seen = np.concatenate([np.c_[c[p, 0], (head[:, :2] + head[:, 2:]) / 2], np.c_[c[f, 0], (b[f, :2] + b[f, 2:]) / 2]])
    seen = seen[np.argsort(seen[:, 0], kind="stable")]
    zone = _head(b[idx], up[c[idx, 0].astype(int)], sel) + np.array([-16, -16, 16, 16], np.float32)
    lo, hi = np.searchsorted(seen[:, 0], c[idx, 0], "left"), np.searchsorted(seen[:, 0], c[idx, 0], "right")
    for i, z, a, e in zip(idx, zone, lo, hi, strict=True):
        s = seen[a:e, 1:]
        match[i] = not ((s >= z[:2]) & (s <= z[2:])).all(axis=1).any()
    return match


def image_up(scene: Path, n: int) -> np.ndarray:
    """Per frame, the image side that is up in the world (0 top, 1 right, 2 bottom, 3 left), from the scene's
    ``gravity_align.npy`` and ``T_cam_to_base.txt``. 0 without them and where the camera looks along the vertical."""
    try:
        up = np.load(scene / "gravity_align.npy")[:, 2] @ np.loadtxt(scene / "T_cam_to_base.txt")[:3, :3]
    except FileNotFoundError:
        return np.zeros(n, np.int8)
    side = np.round(np.arctan2(up[:, 0], -up[:, 1]) / (np.pi / 2)) % 4
    return np.where(np.hypot(up[:, 0], up[:, 1]) > 0.2, np.nan_to_num(side), 0).astype(np.int8)


def _head(box: np.ndarray, up: np.ndarray, sel: Select) -> np.ndarray:
    """The ``head_frac`` of each person ``[x0, y0, x1, y1]`` at its end on the image side ``up``, central
    ``head_width``: a robot on its side or roof sees people rotated."""
    side = up % 2 == 1  # the body lies along x
    lo, hi = (np.where(side, box[:, i], box[:, i + 1]) for i in (0, 2))  # along the body
    a, b = (np.where(side, box[:, i + 1], box[:, i]) for i in (0, 2))  # across it
    cut = sel.head_frac * (hi - lo)
    far = (up == 1) | (up == 2)  # the head is at the larger coordinate
    lo, hi = np.where(far, hi - cut, lo), np.where(far, hi, lo + cut)
    mid, half = (a + b) / 2, sel.head_width * (b - a) / 2
    out = np.stack([mid - half, lo, mid + half, hi], axis=1)
    out[side] = out[side][:, [1, 0, 3, 2]]
    return out


def select(
    candidates: np.ndarray,
    n_frames: int,
    shape: tuple[int, int],
    sel: Select,
    manual: np.ndarray | None = None,
    cfg: Detect = Detect(),
    up: np.ndarray | None = None,
) -> np.ndarray:
    """Filled boxes from raw ``candidates`` ``[frame, detector, score, x0, y0, x1, y1]`` and ``manual`` rows
    ``[frame, x0, y0, x1, y1]``: rows ``[frame, class, origin, score, x0, y0, x1, y1]``, snapped and clipped.
    ``cfg`` is how the candidates were detected (its tiles tell a person cut by a tile edge); ``up`` is
    `image_up` per frame (None: every frame upright)."""
    up = np.zeros(n_frames, np.int8) if up is None else up
    candidates = candidates[~_tyres(candidates, up, shape, sel)]
    thr = np.array([sel.face, sel.plate, sel.person], np.float32)
    det = candidates[candidates[:, 2] >= thr[candidates[:, 1].astype(int)]].copy()
    if sel.max_face_px > 0:
        giant = (det[:, 1] == FACE) & (np.maximum(det[:, 5] - det[:, 3], det[:, 6] - det[:, 4]) >= sel.max_face_px)
        det = det[~giant]
    det = det[~_cut_by_tile(det, shape, cfg)]
    person = det[:, 1] == HEAD
    frames = det[person, 0].astype(int)
    det[person, 3:7] = _head(det[person, 3:7], up[frames], sel)
    extra = temporal(det, n_frames, sel)
    rows = np.concatenate([np.insert(det, 2, DETECTED, axis=1), np.insert(extra, 2, TEMPORAL, axis=1)])
    for r in rows:
        r[4:8] = _scale(r[4:8], sel.face_dilate if r[1] == FACE else sel.dilate)
    rows = _drop_covered_heads(rows)
    if manual is not None and len(manual):
        m = np.zeros((len(manual), 8), np.float32)
        m[:, 0], m[:, 1], m[:, 2], m[:, 3], m[:, 4:8] = manual[:, 0], MANUAL, DETECTED, 1.0, manual[:, 1:5]
        rows = np.concatenate([rows, m])
    h, w = shape
    rows[:, 4:6] = np.floor(rows[:, 4:6] / GRID) * GRID
    rows[:, 6:8] = np.ceil(rows[:, 6:8] / GRID) * GRID
    rows[:, [4, 6]] = rows[:, [4, 6]].clip(0, w)
    rows[:, [5, 7]] = rows[:, [5, 7]].clip(0, h)
    rows = rows[(rows[:, 6] > rows[:, 4]) & (rows[:, 7] > rows[:, 5]) & (rows[:, 0] >= 0) & (rows[:, 0] < n_frames)]
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))].astype(np.float32)


def fill_mask(shape: tuple[int, int], rects: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for x0, y0, x1, y1 in rects.astype(int):
        mask[y0:y1, x0:x1] = 1
    return mask


def fill(img: np.ndarray, rects: np.ndarray) -> None:
    """Set each connected region of ``rects`` to its mean colour, in place."""
    n, labels = cv2.connectedComponents(fill_mask(img.shape[:2], rects), connectivity=4)
    for i in range(1, n):
        m = labels == i
        img[m] = img[m].mean(axis=0).round().astype(np.uint8)


def encode(img: np.ndarray, ext: str) -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
    ok, buf = cv2.imencode(ext, img, params if ext == ".jpg" else [])
    if not ok:
        raise RuntimeError(f"cannot encode {ext}")
    return buf.tobytes()


# ---------------------------------------------------------------------------
# The per-scene record
# ---------------------------------------------------------------------------
def frame_files(scene: Path, ext: str) -> list[Path]:
    """``images/NNNNN<ext>``, in order; raises unless they are exactly 0..F-1."""
    files = sorted((scene / "images").glob(f"*{ext}"))
    names = [f.stem for f in files]
    if names != [f"{i:05d}" for i in range(len(files))]:
        raise ValueError(f"{scene}/images: frames are not numbered 00000..{len(files) - 1:05d}")
    return files


def read_record(scene: Path) -> tuple[dict, dict[str, np.ndarray]]:
    meta = json.loads((scene / LEDGER_JSON).read_text())
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{LEDGER_JSON}: schema {meta.get('schema')!r}, expected {SCHEMA}")
    with np.load(scene / LEDGER_NPZ) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def read_manual(path: Path | None) -> dict[str, np.ndarray]:
    """``scene,frame,x0,y0,x1,y1`` rows (header required) -> per scene an (M, 5) array."""
    if path is None:
        return {}
    out: dict[str, list] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row["scene"].zfill(4), []).append([float(row[k]) for k in ("frame", "x0", "y0", "x1", "y1")])
    return {s: np.array(v, np.float32) for s, v in out.items()}


def _prepare(src: Path, dst: Path) -> None:
    """Make ``dst`` a real directory linking every entry of ``src`` but the images and the record."""
    if dst.is_symlink():
        raise SystemExit(f"{dst} is a symlink (a linked scene): refusing to write through it")
    if dst.exists() and dst.resolve() == src.resolve():
        raise SystemExit(f"{dst} is the source scene")
    for name in ("images", "images.tmp"):
        if (dst / name).is_symlink():
            raise SystemExit(f"{dst / name} is a symlink: remove it first, the anonymized images are real files")
    dst.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        if entry.name in ("images", "images.tmp", LEDGER_JSON, LEDGER_NPZ) or (dst / entry.name).exists():
            continue
        if entry.is_dir() and any(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in entry.iterdir()):
            raise SystemExit(f"{entry} holds images and would be published as it is: remove or anonymize it")
        if (dst / entry.name).is_symlink():
            (dst / entry.name).unlink()  # dangling
        os.symlink(os.path.relpath(entry.resolve(), dst.resolve()), dst / entry.name)


def _read_frames(files: Sequence[Path], workers: int = 8, chunk: int = 32):
    """``(bytes, decoded BGR)`` per file, decoded in threads ``chunk`` at a time."""

    def read(path):
        data = path.read_bytes()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"{path}: cannot decode")
        return data, img

    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(files), chunk):
            yield from ex.map(read, files[i : i + chunk])


def anonymize_scene(
    src: Path,
    dst: Path,
    detectors: dict | Callable[[], dict],
    cfg: Detect = Detect(),
    sel: Select = Select(),
    manual: np.ndarray | None = None,
    overwrite: bool = False,
    log: Callable[[str], None] = print,
    models: dict | None = None,
) -> dict:
    """Write ``dst`` (images, record, links) from ``src``; returns the record's JSON.

    ``detectors`` may be a callable building them, so a scene whose record is reused never loads a model;
    ``models`` (`requested_models`) is then what a record must have been made with to be reused.
    """
    if min(sel.face, sel.plate, sel.person) < cfg.floor:
        raise SystemExit(f"a threshold below the record's floor {cfg.floor}: detections under it are not kept")
    src = src.resolve()
    _prepare(src, dst)
    ext = image_format.of_scene(src)
    files = frame_files(src, ext)
    n = len(files)
    if not n:
        raise SystemExit(f"{src}: no images")
    manual = np.zeros((0, 5), np.float32) if manual is None else manual
    manual_digest = hashlib.sha256(np.ascontiguousarray(manual, np.float32).tobytes()).hexdigest()
    up = image_up(src, n)

    old_meta = old = None
    if (dst / LEDGER_JSON).is_file() and (dst / LEDGER_NPZ).is_file():
        old_meta, old = read_record(dst)
        if old_meta["frames"] != n:
            raise SystemExit(f"{dst}: the record has {old_meta['frames']} frames, the source {n}; --overwrite")
    reuse = (
        old_meta is not None
        and old_meta["detect"] == _jsonable(asdict(cfg))
        and (models is None or identity(old_meta["detectors"]) == models)
        and not overwrite
    )
    if (
        reuse
        and old_meta["select"] == _jsonable(asdict(sel))
        and old_meta["manual"]["sha256"] == manual_digest
        # the same boxes again: a newer selection code rewrites the images
        and np.array_equal(select(old["candidates"], n, tuple(old_meta["shape"]), sel, manual, cfg, up), old["boxes"])
    ):
        log(f"{dst.name}: up to date")
        return old_meta
    if old_meta is not None and not reuse and not overwrite:
        raise SystemExit(f"{dst}: recorded with other detection settings or models; --overwrite detects again")

    if reuse:
        top, candidates, info, shape = (
            old["top_score"],
            old["candidates"],
            old_meta["detectors"],
            tuple(old_meta["shape"]),
        )
        log(f"{dst.name}: reusing the recorded detections ({len(candidates)} candidates)")
    else:
        dets = detectors() if callable(detectors) and not isinstance(detectors, dict) else detectors
        info = {k: dets[k].info() for k in DETECTORS}
        top = np.full((n, len(DETECTORS)), np.nan, np.float32)
        rows, shape = [], None
        for i, (_, img) in enumerate(_read_frames(files)):
            shape = shape or img.shape[:2]
            if img.shape[:2] != shape:
                raise ValueError(f"{files[i]}: {img.shape[:2]}, the scene's first frame is {shape}")
            top[i], c = detect(img, dets, cfg)
            rows.append(np.insert(c, 0, i, axis=1))
            if i % 500 == 0:
                log(f"{dst.name}: detected {i + 1}/{n}")
        candidates = np.concatenate(rows) if rows else np.zeros((0, 7), np.float32)

    h, w = shape
    bad = [
        r.tolist()
        for r in manual
        if not (float(r[0]).is_integer() and 0 <= r[0] < n and r[1] < r[3] and r[2] < r[4])
        or r[3] <= 0
        or r[4] <= 0
        or r[1] >= w
        or r[2] >= h
    ]
    if bad:
        raise SystemExit(
            f"{dst.name}: manual box(es) not on a frame or not x0 < x1, y0 < y1 inside the image: {bad[:3]}"
        )
    boxes = select(candidates, n, shape, sel, manual, cfg, up)
    by_frame = {int(f): boxes[boxes[:, 0] == f, 4:8] for f in np.unique(boxes[:, 0])}
    (dst / LEDGER_JSON).unlink(missing_ok=True)  # the scene is unfinished until the record is written again
    tmp = dst / "images.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    src_sha, out_sha = np.empty(n, "S64"), np.empty(n, "S64")
    for i, path in enumerate(files):
        data = path.read_bytes()
        src_sha[i] = hashlib.sha256(data).hexdigest()
        if reuse and src_sha[i] != old["src_sha256"][i]:
            raise SystemExit(f"{path}: changed since it was detected on; --overwrite")
        if i in by_frame:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            fill(img, by_frame[i])
            data = encode(img, ext)
        out_sha[i] = hashlib.sha256(data).hexdigest()
        (tmp / path.name).write_bytes(data)
    if (dst / "images").exists():
        shutil.rmtree(dst / "images")
    tmp.rename(dst / "images")

    meta = {
        "schema": SCHEMA,
        "tool": _git_describe(),
        "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": str(src),
        "frames": n,
        "extension": ext,
        "shape": [int(shape[0]), int(shape[1])],
        "detectors": info,
        "detect": _jsonable(asdict(cfg)),
        "select": _jsonable(asdict(sel)),
        "manual": {"boxes": int(len(manual)), "sha256": manual_digest},
        "encode": {"jpeg_quality": 95, "sampling": "4:2:0", "unfilled_frames": "source bytes verbatim"},
        "counts": {
            "frames_filled": len(by_frame),
            "boxes": {name: int((boxes[:, 1] == k).sum()) for k, name in enumerate(CLASSES)},
            "temporal": int((boxes[:, 2] == TEMPORAL).sum()),
        },
    }
    np.savez_compressed(
        dst / LEDGER_NPZ, src_sha256=src_sha, out_sha256=out_sha, top_score=top, candidates=candidates, boxes=boxes
    )
    (dst / LEDGER_JSON).write_text(json.dumps(meta, indent=1) + "\n")  # last: the record of a finished scene
    log(f"{dst.name}: {len(by_frame)}/{n} frames filled, {len(boxes)} boxes")
    return meta


def _jsonable(d: dict) -> dict:
    return json.loads(json.dumps(d))


def _git_describe() -> str | None:
    from dataset_tools.extract.scene import git

    return git("describe", "--always", "--dirty")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def has_record(scene: Path) -> bool:
    return (scene / LEDGER_JSON).exists() or (scene / LEDGER_NPZ).exists()


def _flat(img: np.ndarray, rect: np.ndarray) -> bool:
    x0, y0, x1, y1 = rect.astype(int)
    inner = img[y0 + FLAT_ERODE : y1 - FLAT_ERODE, x0 + FLAT_ERODE : x1 - FLAT_ERODE]
    return inner.size == 0 or float(inner.reshape(-1, inner.shape[-1]).std(axis=0).max()) <= FLAT_STD


def check_scene(
    scene: Path,
    n_sample: int = 8,
    everything: bool = False,
    source: Path | None = None,
    rng: np.random.Generator | None = None,
) -> list[tuple[str, str, str]]:
    """``(severity, code, text)`` findings for one scene's anonymization; every one of them is an ERROR.

    Always: the record is there and readable, lives in the same real directory as the images, covers every
    frame, and every frame was processed. Hashes: every filled frame plus ``n_sample`` random others (all with
    ``everything``). Fills: ``n_sample`` random filled frames (all with ``everything``). With ``source`` (the
    original scene): the sources still hash as recorded and a filled frame changed only inside its boxes.
    """
    rng = rng or np.random.default_rng()
    out: list[tuple[str, str, str]] = []

    def bad(code, text):
        out.append((ERROR, code, text))

    try:
        meta, rec = read_record(scene)
    except FileNotFoundError:
        bad("ANON_MISSING", f"no {LEDGER_JSON} + {LEDGER_NPZ}: this scene's images were not anonymized")
        return out
    except (OSError, ValueError, KeyError) as exc:
        bad("ANON_MISSING", f"anonymization record unreadable: {exc}")
        return out

    images = scene / "images"
    if images.resolve().parent != (scene / LEDGER_NPZ).resolve().parent:
        bad("ANON_LINK", f"images/ is {images.resolve()}, not beside the record {(scene / LEDGER_NPZ).resolve()}")
        return out
    ext = meta["extension"]
    try:
        files = frame_files(scene, ext)
    except ValueError as exc:
        bad("ANON_FRAMES", str(exc))
        return out
    if links := [f.name for f in files if f.is_symlink()]:
        bad("ANON_LINK", f"{len(links)} image file(s) are symlinks, e.g. {links[0]}")
    n = len(files)
    src_sha, out_sha, top, boxes = rec["src_sha256"], rec["out_sha256"], rec["top_score"], rec["boxes"]
    if not (n == meta["frames"] == len(src_sha) == len(out_sha) == len(top)):
        bad("ANON_FRAMES", f"{n} images, the record covers {meta['frames']} ({len(out_sha)} hashes, {len(top)} scores)")
        return out
    if len(boxes) and (boxes[:, 0].min() < 0 or boxes[:, 0].max() >= n):
        bad("ANON_FRAMES", "the record has boxes on frames outside the scene")
    if (missed := np.isnan(top).any(axis=1)).any():
        bad(
            "ANON_UNPROCESSED",
            f"{int(missed.sum())} frame(s) never went through every detector, first {missed.argmax()}",
        )

    filled = np.unique(boxes[:, 0]).astype(int)
    changed = np.flatnonzero(src_sha != out_sha)
    if not np.array_equal(changed, filled):
        diff = np.setxor1d(changed, filled)
        bad("ANON_HASH", f"{len(diff)} frame(s) where 'has boxes' and 'bytes changed' disagree, first {diff[0]}")
    # Hashes: a sample of the filled frames and of all frames (an images/ swapped for the originals fails both).
    picks = (
        np.arange(n)
        if everything
        else np.union1d(rng.permutation(filled)[:n_sample], rng.choice(n, min(n_sample, n), replace=False))
    )
    wrong = [int(i) for i in picks if sha256_file(files[i]).encode() != out_sha[i]]
    if wrong:
        bad("ANON_HASH", f"{len(wrong)} of {len(picks)} checked image(s) differ from the record, first {wrong[0]:05d}")

    look = filled if everything else rng.permutation(filled)[:n_sample]
    unflat = []
    src_files = None
    if source is not None:
        try:
            src_files = frame_files(source, ext)
        except ValueError as exc:
            bad("ANON_SOURCE", str(exc))
        if src_files is not None and len(src_files) != n:
            bad("ANON_SOURCE", f"the source has {len(src_files)} frames, this scene {n}")
            src_files = None
    for i in look:
        img = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        rects = boxes[boxes[:, 0] == i, 4:8]
        if img is None or not all(_flat(img, r) for r in rects):
            unflat.append(int(i))
            continue
        if src_files is not None:
            orig = cv2.imread(str(src_files[i]), cv2.IMREAD_COLOR)
            outside = fill_mask(img.shape[:2], rects) == 0
            mad = float(np.abs(img.astype(np.int16) - orig)[outside].mean()) if outside.any() else 0.0
            if mad > OUTSIDE_MAD:
                bad("ANON_SOURCE", f"{i:05d}: differs from its source by {mad:.1f} grey levels outside the boxes")
    if unflat:
        bad(
            "ANON_FILL",
            f"{len(unflat)} of {len(look)} checked filled frame(s) are not flat inside a box, first {unflat[0]:05d}",
        )
    if src_files is not None:
        src_picks = np.arange(n) if everything else picks
        moved = [int(i) for i in src_picks if sha256_file(src_files[i]).encode() != src_sha[i]]
        if moved:
            bad("ANON_SOURCE", f"{len(moved)} source image(s) no longer hash as recorded, first {moved[0]:05d}")
    return out


def check_root(root: Path, scenes: Sequence[Path]) -> list[tuple[str, str, str]]:
    """A root is anonymized whole or not at all, says so in its manifest, and with one setting."""
    out = []
    recorded = [s for s in scenes if has_record(s)]
    manifest = root / "manifest.json"
    declared, block = False, None
    if manifest.is_file():
        with contextlib.suppress(OSError, ValueError):
            doc = json.loads(manifest.read_text())
            declared, block = "anonymization" in doc, doc.get("anonymization")
    if (recorded or declared) and len(recorded) < len(scenes):
        missing = sorted(s.name for s in scenes if s not in recorded)
        out.append((ERROR, "ROOT_ANON", f"scene(s) without an anonymization record: {', '.join(missing)}"))
    if recorded and manifest.is_file() and not declared:
        out.append((ERROR, "ROOT_ANON", "scenes are anonymized but manifest.json has no 'anonymization' block"))
    if declared and not (block.get("audit") if isinstance(block, dict) else None):
        out.append((WARNING, "ROOT_ANON", "manifest.json records no human audit (anonymization.audit)"))
    settings = {}
    for s in recorded:
        try:
            m = json.loads((s / LEDGER_JSON).read_text())
            settings[s.name] = json.dumps([m["detectors"], m["detect"], m["select"]], sort_keys=True)
        except (OSError, ValueError, KeyError):
            continue  # check_scene reports it
    if len(set(settings.values())) > 1:
        groups: dict[str, list[str]] = {}
        for name, key in settings.items():
            groups.setdefault(key, []).append(name)
        parts = "; ".join(" ".join(v) for v in groups.values())
        out.append((WARNING, "ROOT_ANON", f"scenes were anonymized with different settings: {parts}"))
    return out


# ---------------------------------------------------------------------------
# Independent residual detectors (checking only): CenterFace (deface, MIT) and a YOLOv9 plate detector
# (open-image-models, MIT code; weights downloaded from its GitHub release).
# ---------------------------------------------------------------------------
class Residual:
    def __init__(self, face_thr: float = 0.2, plate_thr: float = 0.2, device: str | None = None):
        import torch  # isort: skip  # load bundled CUDA 12 / cuDNN 9 libs before onnxruntime
        import onnxruntime as ort
        from deface.centerface import CenterFace
        from open_image_models import create_detector

        want_cuda = device == "cuda" if device is not None else torch.cuda.is_available()
        use_cuda = want_cuda and "CUDAExecutionProvider" in ort.get_available_providers()
        if use_cuda and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        # Omit TensorrtExecutionProvider: without TensorRT, ORT 1.23 falls straight back to CPU.
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
        self._face_ep = providers[0]
        self._centerface = CenterFace
        # One CenterFace session per crop (h, w): switching input shapes on a single CUDA session
        # re-triggers cuDNN algorithm search on every tile (~1.5 s/frame vs ~0.1 s/frame per shape).
        self._faces: dict[tuple[int, int], object] = {}
        self.plates = create_detector("yolo-v9-s-608-license-plate-end2end", conf_thresh=plate_thr, providers=providers)
        self.face_thr = face_thr

    def _face_session(self, shape: tuple[int, int]):
        if shape not in self._faces:
            self._faces[shape] = self._centerface(
                in_shape=None, backend="onnxrt", override_execution_provider=self._face_ep
            )
        return self._faces[shape]

    def __call__(self, img: np.ndarray) -> list[tuple[str, float, np.ndarray]]:
        hits = []
        h, w = img.shape[:2]
        for n in (1, 2):
            for x0, y0, x1, y1 in tiles(h, w, n, 0.15):
                crop = np.ascontiguousarray(img[y0:y1, x0:x1])
                dets, _ = self._face_session(crop.shape[:2])(
                    np.ascontiguousarray(crop[:, :, ::-1]), threshold=self.face_thr
                )
                hits += [("face", float(d[4]), d[:4] + [x0, y0, x0, y0]) for d in dets]
                for r in self.plates.predict(crop):
                    b = r.bounding_box
                    hits.append(("plate", float(r.confidence), np.array([b.x1 + x0, b.y1 + y0, b.x2 + x0, b.y2 + y0])))
        return hits


def residual_hits(
    scene: Path,
    frames: Sequence[int],
    finder,
    cover: float = 0.5,
    log: Callable[[str], None] = lambda _: None,
) -> list[dict]:
    """Hits of ``finder`` on the anonymized frames that boxes cover less than ``cover`` of."""
    meta, rec = read_record(scene)
    files = frame_files(scene, meta["extension"])
    boxes = rec["boxes"]
    out = []
    for k, i in enumerate(frames):
        img = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        mask = fill_mask(img.shape[:2], boxes[boxes[:, 0] == i, 4:8])
        for kind, score, b in finder(img):
            x0, y0, x1, y1 = np.clip(b, 0, [img.shape[1], img.shape[0]] * 2).astype(int)
            area = max((x1 - x0) * (y1 - y0), 1)
            if mask[y0:y1, x0:x1].sum() / area < cover:
                out.append(
                    {
                        "scene": scene.name,
                        "frame": int(i),
                        "kind": kind,
                        "score": round(score, 3),
                        "x0": int(x0),
                        "y0": int(y0),
                        "x1": int(x1),
                        "y1": int(y1),
                        "verdict": "",
                    }
                )
        if k % 500 == 0:
            log(f"{scene.name}: residual {k + 1}/{len(frames)}")
    return out


def rerun(scene: Path, source: Path, frames: Sequence[int], detectors: dict) -> list[tuple[str, str, str]]:
    """Detect again on the source frames: the recorded top scores must come back (catches skipped frames)."""
    meta, rec = read_record(scene)
    files = frame_files(source, meta["extension"])
    cfg = Detect(**{**meta["detect"], "grids": tuple(meta["detect"]["grids"])})
    if (info := identity({k: detectors[k].info() for k in DETECTORS})) != identity(meta["detectors"]):
        return [(ERROR, "ANON_RERUN", f"the record was made with other models: {meta['detectors']}, not {info}")]
    off = []
    for i in frames:
        img = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        top, _ = detect(img, detectors, cfg)
        if np.abs(top - rec["top_score"][i]).max() > RERUN_TOL:
            off.append(int(i))
    if off:
        return [
            (
                ERROR,
                "ANON_RERUN",
                f"{len(off)} of {len(frames)} re-detected frame(s) disagree with the record, first {off[0]:05d}",
            )
        ]
    return []


# ---------------------------------------------------------------------------
# Audit sample, evaluation against labels, bound
# ---------------------------------------------------------------------------
FRAME_REF = re.compile(r"(\d{4})_(\d{5})")


def sample(root: Path, out_dir: Path, n: int, seed: int, scenes: Sequence[str] | None, exclude: Sequence[Path]) -> Path:
    """``n`` frames drawn uniformly from the root's frames (minus ``exclude``d ones), copied as
    ``frames/NNNN_FFFFF.<ext>`` with ``audit.csv`` to fill in (verdict: ok / leak)."""
    skip = {m for p in exclude for m in FRAME_REF.findall(p.read_text())}
    pool = []
    for scene in image_format.scenes(root):
        if scenes and scene.name not in scenes:
            continue
        files = frame_files(scene, image_format.of_scene(scene, root))
        pool += [(scene.name, i, f) for i, f in enumerate(files) if (scene.name, f"{i:05d}") not in skip]
    if n > len(pool):
        raise SystemExit(f"{len(pool)} frames to draw from, {n} asked")
    pick = sorted(np.random.default_rng(seed).choice(len(pool), n, replace=False))
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    rows = []
    for k in pick:
        scene, i, f = pool[k]
        name = f"{scene}_{i:05d}{f.suffix}"
        shutil.copyfile(f, out_dir / "frames" / name)
        rows.append({"scene": scene, "frame": i, "file": f"frames/{name}", "verdict": "", "note": ""})
    path = out_dir / "audit.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "sample.json").write_text(
        json.dumps({"root": str(root), "n": n, "seed": seed, "pool": len(pool), "scenes": scenes or "all"}, indent=1)
    )
    return path


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    """One-sided upper bound on a rate after ``k`` events in ``n`` trials."""
    from scipy.stats import beta

    return 1.0 if k >= n else float(beta.ppf(confidence, k + 1, n - k))


def clopper_pearson_lower(k: int, n: int, confidence: float = 0.95) -> float:
    from scipy.stats import beta

    return 0.0 if k <= 0 else float(beta.ppf(1 - confidence, k, n - k + 1))


def bound(audit_csv: Path, confidence: float = 0.95) -> dict:
    with open(audit_csv, newline="") as fh:
        verdicts = [r["verdict"].strip().lower() for r in csv.DictReader(fh)]
    unknown = sorted({v for v in verdicts if v not in ("ok", "leak")})
    if unknown:
        raise SystemExit(f"{audit_csv}: verdicts must be ok or leak, found {unknown} (empty = not reviewed)")
    n, k = len(verdicts), verdicts.count("leak")
    return {
        "frames": n,
        "leaks": k,
        "confidence": confidence,
        "leak_rate_upper": clopper_pearson_upper(k, n, confidence),
    }


LABEL_NAMES = {"face": FACE, "plate": PLATE, "license_plate": PLATE, "licence_plate": PLATE}


def read_labels(path: Path) -> list[dict]:
    """COCO JSON (e.g. CVAT's export) over frames named ``NNNN_FFFFF.*`` (as ``sample`` writes them);
    categories face / plate; attribute ``identifiable`` (default true). Images without boxes count as labelled."""
    doc = json.loads(path.read_text())
    cats = {c["id"]: c["name"].lower() for c in doc["categories"]}
    images = {}
    for im in doc["images"]:
        if not (m := FRAME_REF.search(Path(im["file_name"]).name)):
            raise SystemExit(f"{path}: image {im['file_name']} is not named NNNN_FFFFF")
        images[im["id"]] = {"scene": m[1], "frame": int(m[2]), "boxes": []}
    for a in doc["annotations"]:
        name = cats[a["category_id"]]
        if name not in LABEL_NAMES:
            continue
        x, y, w, h = a["bbox"]
        ident = (a.get("attributes") or {}).get("identifiable", True)
        ident = ident if isinstance(ident, bool) else str(ident).lower() in ("true", "1", "yes")
        images[a["image_id"]]["boxes"].append((LABEL_NAMES[name], ident, np.array([x, y, x + w, y + h])))
    return list(images.values())


def evaluate(root: Path, labels: list[dict], overrides: dict, cover: float = 0.9) -> dict:
    """Recall of the fills against hand labels, with the record's selection settings changed by ``overrides``
    (no detection runs: the record's candidates are re-selected)."""
    by_scene: dict[str, list[dict]] = {}
    for im in labels:
        by_scene.setdefault(im["scene"], []).append(im)
    rows, filled_frac = [], []
    for name, ims in sorted(by_scene.items()):
        scene = root / name
        meta, rec = read_record(scene)
        sel = replace(Select(**meta["select"]), **overrides)
        if min(sel.face, sel.plate, sel.person) < meta["detect"]["floor"]:
            raise SystemExit(f"a threshold below the record's floor {meta['detect']['floor']}")
        manual = rec["boxes"][rec["boxes"][:, 1] == MANUAL][:, [0, 4, 5, 6, 7]]
        cfg = Detect(**{**meta["detect"], "grids": tuple(meta["detect"]["grids"])})
        up = image_up(scene, meta["frames"])
        boxes = select(rec["candidates"], meta["frames"], tuple(meta["shape"]), sel, manual, cfg, up)
        K = np.loadtxt(scene / "camera_intrinsics.txt") if (scene / "camera_intrinsics.txt").is_file() else None
        h, w = meta["shape"]
        cx, cy = (K[0, 2], K[1, 2]) if K is not None else (w / 2, h / 2)
        rmax = max(math.hypot(x - cx, y - cy) for x in (0, w) for y in (0, h))
        for im in ims:
            mask = fill_mask((h, w), boxes[boxes[:, 0] == im["frame"], 4:8])
            filled_frac.append(float(mask.mean()))
            for cls, ident, b in im["boxes"]:
                x0, y0, x1, y1 = np.clip(b, 0, [w, h, w, h]).round().astype(int)
                area = max((x1 - x0) * (y1 - y0), 1)
                r = math.hypot((x0 + x1) / 2 - cx, (y0 + y1) / 2 - cy) / rmax
                rows.append((cls, ident, x1 - x0, r, mask[y0:y1, x0:x1].sum() / area >= cover))
    report = {"frames": len(labels), "filled_fraction_mean": float(np.mean(filled_frac)) if filled_frac else 0.0}

    def recall(sub):
        k, n = int(sum(c for *_, c in sub)), len(sub)
        return {
            "n": n,
            "caught": k,
            "recall": k / n if n else None,
            "lower95": clopper_pearson_lower(k, n) if n else None,
        }

    for cls, name in ((FACE, "face"), (PLATE, "plate")):
        mine = [r for r in rows if r[0] == cls]
        report[name] = {
            "all": recall(mine),
            "identifiable": recall([r for r in mine if r[1]]),
            "by_width_px": {
                f"{lo}-{hi}": recall([r for r in mine if lo <= r[2] < hi])
                for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 10**6))
            },
            "by_radius": {
                f"{lo:.2f}-{hi:.2f}": recall([r for r in mine if lo <= r[3] < hi])
                for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))
            },
        }
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _scene_dirs(root: Path, scenes: str | None) -> list[Path]:
    dirs = image_format.scenes(root)
    if scenes:
        want = {s.strip().zfill(4) for s in scenes.split(",")}
        dirs = [d for d in dirs if d.name in want]
        if missing := want - {d.name for d in dirs}:
            raise SystemExit(f"{root}: no scene(s) {', '.join(sorted(missing))}")
    return dirs


def _device(arg: str | None) -> str:
    if arg:
        return arg
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _overrides(pairs: Sequence[str]) -> dict:
    types = {f.name: f.type for f in fields(Select)}
    out = {}
    for p in pairs:
        key, _, value = p.partition("=")
        if key not in types:
            raise SystemExit(f"--set {key}: one of {', '.join(types)}")
        out[key] = int(value) if types[key] in (int, "int") else float(value)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="action", required=True)

    r = sub.add_parser("run", help="anonymize scenes of src_root into dst_root")
    r.add_argument("src_root", type=Path)
    r.add_argument("dst_root", type=Path)
    r.add_argument("--weights", type=Path, help=f"directory with {' and '.join(EGOBLUR_FILES.values())}")
    r.add_argument("--scenes", help="comma-separated scene names (default: all)")
    r.add_argument("--manual", type=Path, help="CSV scene,frame,x0,y0,x1,y1: boxes filled by hand")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="a selection setting, e.g. face=0.2")
    r.add_argument("--person-model", default=PERSON_MODEL, help="RT-DETR model id or directory")
    r.add_argument("--device", help="torch device (default: cuda if available)")
    r.add_argument("--overwrite", action="store_true", help="detect again although a record exists")

    c = sub.add_parser("check", help="check a root's anonymization (the release gate)")
    c.add_argument("root", type=Path)
    c.add_argument("--scenes")
    c.add_argument("--source", type=Path, help="the root the images were anonymized from")
    c.add_argument("--all", action="store_true", help="hash and inspect every frame, not a sample")
    c.add_argument("--sample", type=int, default=50, help="random frames per scene when not --all")
    c.add_argument("--rerun", type=int, default=0, metavar="N", help="re-detect N random source frames per scene")
    c.add_argument("--weights", type=Path)
    c.add_argument("--device")
    c.add_argument(
        "--residual", type=int, default=0, metavar="N", help="independent detectors on N frames per scene (-1: all)"
    )
    c.add_argument("--reviewed", type=Path, help="residual CSV with verdicts: rows marked fp are not reported again")
    c.add_argument("--out", type=Path, help="directory for residual.csv, findings.csv and outlined residual frames")

    s = sub.add_parser("sample", help="draw frames for a human audit or for labelling")
    s.add_argument("root", type=Path)
    s.add_argument("out_dir", type=Path)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--scenes")
    s.add_argument("--exclude", type=Path, nargs="*", default=[], help="files naming NNNN_FFFFF frames to leave out")

    e = sub.add_parser("eval", help="recall against hand labels (COCO JSON)")
    e.add_argument("root", type=Path)
    e.add_argument("labels", type=Path)
    e.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    e.add_argument("--cover", type=float, default=0.9, help="fraction of a label box the fill must cover")

    b = sub.add_parser("bound", help="upper bound on the leak rate from a reviewed audit.csv")
    b.add_argument("audit_csv", type=Path)
    b.add_argument("--confidence", type=float, default=0.95)

    a = p.parse_args(argv)
    if a.action == "run":
        return _run(a)
    if a.action == "check":
        return _check(a)
    if a.action == "sample":
        scenes = [x.strip().zfill(4) for x in a.scenes.split(",")] if a.scenes else None
        print(sample(a.root, a.out_dir, a.n, a.seed, scenes, a.exclude))
        return 0
    if a.action == "eval":
        print(json.dumps(evaluate(a.root, read_labels(a.labels), _overrides(a.set), a.cover), indent=1))
        return 0
    print(json.dumps(bound(a.audit_csv, a.confidence), indent=1))
    return 0


def _run(a) -> int:
    sel = replace(Select(), **_overrides(a.set))
    manual = read_manual(a.manual)
    if unknown := set(manual) - {d.name for d in image_format.scenes(a.src_root)}:
        raise SystemExit(f"{a.manual}: scene(s) not in {a.src_root}: {', '.join(sorted(unknown))}")
    a.dst_root.mkdir(parents=True, exist_ok=True)
    if a.dst_root.resolve() == a.src_root.resolve():
        raise SystemExit("dst_root is src_root")
    cache: dict = {}

    def detectors():
        if not cache:
            if a.weights is None:
                raise SystemExit("--weights is required to detect")
            cache.update(build_detectors(a.weights, _device(a.device), a.person_model))
        return cache

    models = requested_models(a.weights, a.person_model) if a.weights else None
    for scene in _scene_dirs(a.src_root, a.scenes):
        anonymize_scene(
            scene, a.dst_root / scene.name, detectors, Detect(), sel, manual.get(scene.name), a.overwrite, models=models
        )
    return 0


def _check(a) -> int:
    scenes = _scene_dirs(a.root, a.scenes)
    findings: list[tuple[str, str, str, str]] = []
    if not a.scenes:  # a per-scene check (an array task) must not fail on scenes still being written
        for sev, code, text in check_root(a.root, image_format.scenes(a.root)):
            findings.append(("root", sev, code, text))
            print(f"root: {sev} {code}: {text}")
    dev = _device(a.device) if (a.rerun or a.residual) else None
    detectors = build_detectors(a.weights, dev) if a.rerun else None
    if a.rerun and a.source is None:
        raise SystemExit("--rerun needs --source")
    finder = Residual(device=dev) if a.residual else None
    reviewed = set()
    if a.reviewed:
        with open(a.reviewed, newline="") as fh:
            reviewed = {
                (r["scene"], int(r["frame"]), r["kind"], int(r["x0"]), int(r["y0"]))
                for r in csv.DictReader(fh)
                if r["verdict"].strip().lower() == "fp"
            }
    residual = []
    for scene in scenes:
        src = a.source / scene.name if a.source else None
        found = check_scene(scene, a.sample, a.all, src)
        if detectors and not found:
            n = json.loads((scene / LEDGER_JSON).read_text())["frames"]
            found += rerun(scene, src, np.random.default_rng().choice(n, min(a.rerun, n), replace=False), detectors)
        if finder and not found:
            n = json.loads((scene / LEDGER_JSON).read_text())["frames"]
            frames = (
                range(n) if a.residual < 0 else np.random.default_rng().choice(n, min(a.residual, n), replace=False)
            )
            hits = [
                h
                for h in residual_hits(scene, sorted(frames), finder, log=print)
                if (h["scene"], h["frame"], h["kind"], h["x0"], h["y0"]) not in reviewed
            ]
            residual += hits
            if hits:
                found.append(
                    (
                        WARNING,
                        "ANON_RESIDUAL",
                        f"{len(hits)} detection(s) by the independent detectors outside the fills",
                    )
                )
        findings += [(scene.name, *f) for f in found]
        print(f"{scene.name}: " + ("ok" if not found else "; ".join(f"{s} {c}: {t}" for s, c, t in found)), flush=True)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / "findings.csv", "w", newline="") as fh:
            csv.writer(fh).writerows([("scene", "severity", "code", "msg"), *findings])
        if residual:
            with open(a.out / "residual.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(residual[0]))
                w.writeheader()
                w.writerows(residual)
            _outline(a.root, residual, a.out / "residual")
    errors = sum(f[1] == ERROR for f in findings)
    print(
        f"\n{len(scenes)} scene(s): {errors} error(s), {sum(f[1] == WARNING for f in findings)} warning(s), "
        f"{len(residual)} residual detection(s) to review"
    )
    return 1 if errors else 0


def _outline(root: Path, hits: list[dict], out: Path) -> None:
    """The anonymized frames with residual hits drawn, for review (they show nothing the release does not)."""
    out.mkdir(parents=True, exist_ok=True)
    by: dict[tuple[str, int], list[dict]] = {}
    for h in hits:
        by.setdefault((h["scene"], h["frame"]), []).append(h)
    for (scene, frame), hs in by.items():
        meta = json.loads((root / scene / LEDGER_JSON).read_text())
        img = cv2.imread(str(root / scene / "images" / f"{frame:05d}{meta['extension']}"), cv2.IMREAD_COLOR)
        for h in hs:
            cv2.rectangle(img, (h["x0"], h["y0"]), (h["x1"], h["y1"]), (0, 0, 255), 2)
        cv2.imwrite(str(out / f"{scene}_{frame:05d}.jpg"), img)


if __name__ == "__main__":
    sys.exit(main())
