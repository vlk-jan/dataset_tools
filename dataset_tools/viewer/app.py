"""The viewer's web application.

Pages (``/``, ``/scene/{id}``, ``/view/{id}/{window}``), the on-demand SimView
bundle (``/api/data/...``) and per-frame renders (``/api/scene/{id}/frame/...``).
Dataset reads run in worker threads: the root is usually on network storage.
"""

from __future__ import annotations

import asyncio
import bisect
import csv
import dataclasses
import functools
import hashlib
import io
import json
import logging
import os
import re
import shutil
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

import cv2
import numpy as np
import simview
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..transforms import roll_pitch_from_matrix
from . import geo, remote, render
from .build import META_VERSION, BuildOptions, SceneAccess, build_scene, read_driven_similarity
from .index_page import THUMB_SLOTS, build_index, split_mark, thumb_index
from .loaders import (
    HM_EXTENT,
    HM_RES,
    VALIDITY_LABELS,
    load_cloud,
    load_npz_key,
    read_timestamps,
)
from .notes import NoteStore, NotesUnavailable
from .probe import BUNDLE_DIR_NAME, COUNTED_DIRS, DEFAULT_CACHE_MAX_GB, DatasetRoot, _npy_shape, scene_fingerprint
from .scene_page import build_scene_page, map_card, poses_between
from .segment_page import COLUMN_TITLES, attitude_per_window, build_segment_page, segment_windows
from .signals import MAX_GT_SPEED, signal_charts
from .splits import SPLIT_NAMES, SPLIT_ORDER
from .windows import (
    DEFAULT_MAX_FRAMES,
    DEFAULT_MAX_SECONDS,
    Window,
    describe_reason,
    frame_window_key,
    neighbour_windows,
)
from .wire import render_viewer_page, scene_document, write_static_bundle


class _CachedStatic(StaticFiles):
    """StaticFiles that sends one ``Cache-Control`` with every file it serves."""

    def __init__(self, *, cache_control: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.cache_control = cache_control

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = self.cache_control
        return response


logger = logging.getLogger("dataset_tools.viewer.app")

HERE = Path(__file__).parent
#: Pixel size of a frame-page BEV tile; the page's zoom asks for up to 1536.
TILE_SIZE = 384
#: Per-frame renders and thumbnails: revalidated by ETag every time, since their
#: URLs survive a re-extraction that changes the pictures.
SCENE_ASSET_RE = re.compile(r"^/api/scene/(\d+)/(frame/\d+/[a-z]+\.(jpg|png|json)|thumb/[a-z]+\.jpg)$")
#: Allowed window keys; the options key must be canonical. Both end up in a cache path.
WINDOW_KEY_RE = re.compile(r"^(seg\d+(\.\d+)?|raw(\.\d+)?|frame\d+)$")
#: Scene handles kept at once, least recently used dropped first.
CACHE_SCENES = 4
#: Seconds between two walks of the bundle cache for eviction.
EVICT_INTERVAL = 60.0


def _warm_build_imports() -> None:
    """Import SimView's authoring API and torch in the background, so the first
    build doesn't pay ~1 s for them."""
    try:
        import simview.scene  # noqa: F401
        import simview.state  # noqa: F401
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - the build reports it properly on demand
        logger.debug("build imports not warmed: %s", exc)


class ViewerState:
    """Shared, per-process state: the dataset root, caches and build locks."""

    def __init__(self, root: DatasetRoot, max_frames: int, max_seconds: float, cache_max_bytes: float) -> None:
        self.root = root
        self.max_frames = max_frames
        self.max_seconds = max_seconds
        self.cache_max_bytes = cache_max_bytes
        self._access: OrderedDict[str, SceneAccess] = OrderedDict()
        self._access_lock = threading.Lock()
        self._locks: dict[str, asyncio.Lock] = {}
        self.bundle_dir = root.cache_dir / BUNDLE_DIR_NAME
        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        #: The scene page's prefetch of its first window; one at a time, so
        #: clicking through scenes does not queue a build per page.
        self.scene_prefetch: asyncio.Future | None = None
        #: The view page's prefetch of the next window, one at a time likewise.
        self.view_prefetch: asyncio.Future | None = None
        #: When ``_evict_bundles`` may next walk the cache (``time.monotonic``).
        self.next_evict = 0.0

    def access(self, scene_id: str) -> SceneAccess:
        """A cached (LRU) per-scene handle, renewed when the scene directory changed."""
        # Probe outside the lock, the handle staying cached meanwhile: requests in
        # other threads must not find it gone and rebuild a cold one.
        probe = self.root.probe(scene_id)
        with self._access_lock:
            cached = self._access.get(scene_id)
            if cached is None or probe is not cached.probe:
                cached = self._access[scene_id] = SceneAccess(
                    self.root, scene_id, probe, self.max_frames, self.max_seconds
                )
            self._access.move_to_end(scene_id)
            while len(self._access) > CACHE_SCENES:
                self._access.popitem(last=False)
        return cached

    def lock(self, key: str) -> asyncio.Lock:
        return self._locks.setdefault(key, asyncio.Lock())


def create_app(
    root_path: str | Path,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    cache_dir: str | Path | None = None,
    notes_dir: str | Path | None = None,
    notes: bool = True,
    author: str = "",
    clear_cache: bool = False,
    allowed_hosts: Sequence[str] | None = None,
    prefetch: bool = True,
    cache_max_gb: float = DEFAULT_CACHE_MAX_GB,
) -> FastAPI:
    """The viewer as an ASGI app.

    ``allowed_hosts`` restricts the ``Host`` header (DNS-rebinding guard for an
    unauthenticated server); ``None`` answers every host. ``prefetch`` builds
    the next window after the one just opened.
    """
    root = DatasetRoot(root_path, cache_dir=Path(cache_dir) if cache_dir else None, clear_cache=clear_cache)
    state = ViewerState(root, max_frames=max_frames, max_seconds=max_seconds, cache_max_bytes=cache_max_gb * 1e9)
    # Resolved once: probing writability per request would put a write on the hot path.
    notes_store = NoteStore(
        root.path,
        notes_dir=Path(notes_dir) if notes_dir else None,
        enabled=notes,
        author=author,
        dataset_version=str((root.manifest() or {}).get("dataset_version") or ""),
    )
    if notes_store.enabled and not notes_store.writable:
        logger.warning("notes are read-only: %s", notes_store.reason)

    app = FastAPI(title="dataset_tools viewer", docs_url=None, redoc_url=None)
    if allowed_hosts is not None:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    templates = Jinja2Templates(directory=str(HERE / "templates"))
    templates.env.globals["reason_text"] = describe_reason
    templates.env.globals["column_titles"] = COLUMN_TITLES

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        """An HTML error page for browsers, JSON for everything else."""
        if request.url.path.startswith("/api/") or "text/html" not in request.headers.get("accept", ""):
            return await http_exception_handler(request, exc)
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context={"status": exc.status_code, "detail": exc.detail},
            status_code=exc.status_code,
        )

    app.mount(
        "/viewer-static",
        # ``no-cache``: always revalidate, so an upgrade is picked up at once.
        _CachedStatic(directory=str(HERE / "static"), cache_control="no-cache"),
        name="viewer_static",
    )

    simview_static = str(files("simview") / "static")
    simview_ver = simview.__version__
    # SimView's modules live under a stamped, immutable path so the browser never
    # mixes old and new ones. The stamp includes a file fingerprint because an
    # editable install changes files without changing the version.
    simview_stamp = f"{simview_ver}-{_static_fingerprint(Path(simview_static))}"
    app.mount(
        f"/simview-static/{simview_stamp}",
        _CachedStatic(directory=simview_static, cache_control="public, max-age=31536000, immutable"),
        name="simview_static_versioned",
    )
    threading.Thread(target=_warm_build_imports, name="warm-build-imports", daemon=True).start()

    @app.middleware("http")
    async def same_origin_writes(request: Request, call_next):
        """Refuse a write sent by another site's page (CSRF): the browser names that page in ``Origin``.
        The note routes have no other guard, and a loopback bind does not stop a page the user has open."""
        origin = request.headers.get("origin")
        if (
            request.method not in ("GET", "HEAD", "OPTIONS")
            and origin
            and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return JSONResponse({"detail": "cross-origin write refused"}, status_code=403)
        return await call_next(request)

    # ------------------------------------------------------------------ pages

    # Stamp in every /api/data URL, from every file of the package: a code change
    # makes old browser-cached responses unaddressable.
    stamp = _static_fingerprint(HERE)

    @app.middleware("http")
    async def revalidate_scene_assets(request: Request, call_next):
        """ETag + ``no-cache`` on per-frame renders and thumbnails (``SCENE_ASSET_RE``),
        computed before rendering from scene fingerprint, atlas, code stamp and URL."""
        match = SCENE_ASSET_RE.match(request.url.path)
        if not match:
            return await call_next(request)
        try:
            fingerprint = await run_in_threadpool(scene_fingerprint, root.path / match.group(1))
        except OSError:
            return await call_next(request)  # unknown scene: the route says so
        try:
            atlas = (root.atlas_dir / "atlas.json").stat().st_mtime_ns
        except OSError:
            atlas = 0
        key = f"{fingerprint}|{atlas}|{stamp}|{request.url.path}?{request.url.query}"
        etag = f'"{hashlib.sha1(key.encode()).hexdigest()[:20]}"'
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        response = await call_next(request)
        if response.status_code == 200:
            response.headers.update(headers)
        return response

    @app.get("/", response_class=HTMLResponse)
    async def index(
        request: Request,
        status: str | None = Query(None, pattern="^(ok|warn|fail)$"),
        verdict: str | None = Query(None, pattern="^(keep|drop|fix)$"),
        split: str = Query("", pattern=f"^({'|'.join(SPLIT_ORDER)})?$"),
    ):
        def work():
            return build_index(root, root.probe_all(), status, notes_store.list_all(), verdict, split)

        page = await run_in_threadpool(work)
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "root": root,
                "manifest": root.manifest(),
                "simview_version": simview_ver,
                "notes_enabled": notes_store.enabled,
                **page,
            },
        )

    @app.get("/notes", response_class=HTMLResponse)
    async def notes_index(request: Request, topic: str | None = Query(None, max_length=32)):
        """Every note in the root on one page, grouped by topic."""
        page = await run_in_threadpool(_notes_index, state, notes_store, topic)
        return templates.TemplateResponse(request=request, name="notes.html", context=page)

    #: How the segments table can be ordered: key -> (label, sort key, descending).
    segment_sorts = {
        "scene": ("scene", lambda r: (r["scene"], r["window"].frame_start), False),
        "att": ("GT attitude", lambda r: r["att"]["median"] if r["att"] else -1.0, True),
        "rate": ("pose rate", lambda r: r["window"].pose_rate or 0.0, False),
        "duration": ("duration", lambda r: r["window"].duration, True),
    }

    @functools.lru_cache(maxsize=1)
    def segment_rows(key: tuple) -> list[dict]:
        """The ``/segments`` rows for ``key``, ``((scene, fingerprint), ...)``."""
        rows = []
        for sid, _ in key:
            access = state.access(sid)
            wins = [w for w in access.windows() if w.kind == "segment"]
            att = attitude_per_window(access, wins)
            rows += [{"scene": sid, "window": w, "att": att.get(w.key)} for w in wins]
        return rows

    @app.get("/segments", response_class=HTMLResponse)
    async def segments_page(
        request: Request,
        sort: str = Query("scene", pattern="^(scene|att|rate|duration)$"),
        split: str = Query("", pattern=f"^({'|'.join(SPLIT_ORDER)})?$"),
    ):
        """Every ground-truth window of the root in one table. Rows are cached
        until a scene fingerprint moves; notes are read fresh."""

        def work() -> list[dict]:
            ids = root.scene_ids(refresh=True)
            key = tuple((sid, root.probe(sid).fingerprint) for sid in ids)
            notes = notes_store.list_all()
            # Read fresh like the notes: splits.json is not in any scene's fingerprint.
            marks = {sid: split_mark(root, sid) for sid in ids}
            out = []
            for r in segment_rows(key):
                w = r["window"]
                touching = [n for n in notes.get(r["scene"], []) if n.overlaps(w.frame_start, w.frame_end)]
                verdicts = sorted({n.verdict for n in touching if n.verdict})
                out.append({**r, "notes": touching, "verdicts": verdicts, "split": marks[r["scene"]]})
            return out

        rows = await run_in_threadpool(work)
        # Which sides the menu offers: the ones some row is on, in drawing order.
        sides = [s for s in SPLIT_ORDER if any(r["split"] and r["split"]["which"] == s for r in rows)]
        if split:
            rows = [r for r in rows if r["split"] and r["split"]["which"] == split]
        _, by, descending = segment_sorts[sort]
        rows.sort(key=by, reverse=descending)
        return templates.TemplateResponse(
            request=request,
            name="segments.html",
            context={
                "rows": rows,
                "n_scenes": len({r["scene"] for r in rows}),
                "sort": sort,
                "sorts": [(k, v[0]) for k, v in segment_sorts.items()],
                "split": split,
                "splits": [(s, SPLIT_NAMES[s]) for s in sides],
            },
        )

    def scene_context(access: SceneAccess) -> dict[str, Any]:
        """What every scene, segment and frame page shows: the clock warning and the notes."""
        notes, stale = notes_store.read(access.scene_id)
        return {
            "data_problem": access.clock_problem,
            "scene_id": access.scene_id,
            "probe": access.probe,
            "notes": notes,
            "notes_status": notes_store.status(),
            "notes_stale": stale,
        }

    @app.get("/scene/{scene_id}", response_class=HTMLResponse)
    async def scene_page(
        request: Request,
        scene_id: str,
        tab: str = Query("windows", pattern="^(windows|frames)$"),
        page: int = Query(0, ge=0),
    ):
        access = await _access_or_404(state, scene_id)

        def work() -> dict[str, Any]:
            context = scene_context(access)
            windows = access.windows()
            return {
                **context,
                "scene_ids": root.scene_ids(),
                "windows": windows,
                "tab": tab,
                # Only on its own tab: it may list a directory.
                "frames": _frame_page(access, page) if tab == "frames" else None,
                "page": build_scene_page(root, access),
                "atlas": root.atlas_scene(scene_id),
                "notes_per_window": _notes_per_window(context["notes"], windows),
                "attitude_per_window": attitude_per_window(access, windows),
            }

        context = await run_in_threadpool(work)
        busy = state.scene_prefetch is not None and not state.scene_prefetch.done()
        if prefetch and context["windows"] and not busy:
            # The first window is the likely next click: build it while the page is read.
            first = context["windows"][0].key
            state.scene_prefetch = asyncio.ensure_future(
                _prefetch(state, scene_id, first, _options_from_query({}).cache_key())
            )
        return templates.TemplateResponse(request=request, name="scene.html", context=context)

    @app.get("/scene/{scene_id}/segment/{segment_index}", response_class=HTMLResponse)
    async def segment_detail(
        request: Request,
        scene_id: str,
        segment_index: int,
        page: int = Query(0, ge=0),
    ):
        """One ground-truth segment, by its number in ``odometry_segments.txt``."""
        access = await _access_or_404(state, scene_id)

        def work() -> dict[str, Any]:
            seg = access.segment(segment_index)
            if seg is None:
                raise HTTPException(404, f"scene {scene_id} has no segment {segment_index}")
            context = scene_context(access)
            detail = build_segment_page(access, seg)
            lo, hi = detail["frames"]
            return {
                **context,
                "seg": seg,
                "page": detail,
                "frames": _frame_page(access, page, (lo, hi)),
                # Only the notes that touch this segment.
                "notes": [n for n in context["notes"] if n.overlaps(lo, hi)],
                "attitude_per_window": attitude_per_window(access, detail["windows"]),
            }

        return templates.TemplateResponse(request=request, name="segment.html", context=await run_in_threadpool(work))

    @app.get("/scene/{scene_id}/jump")
    async def frame_jump(scene_id: str, index: int = Query(0, ge=0)):
        """The frames tab's jump box: clamp to the scene and go to that frame."""
        access = await _access_or_404(state, scene_id)
        last = max(0, access.probe.n_frames - 1)
        return RedirectResponse(f"/scene/{scene_id}/frame/{min(index, last)}", status_code=303)

    @app.get("/scene/{scene_id}/frame/{index}", response_class=HTMLResponse)
    async def frame_page(request: Request, scene_id: str, index: int):
        access = await _access_or_404(state, scene_id)
        if index < 0 or index >= access.probe.n_frames:
            raise HTTPException(404, f"scene {scene_id} has no frame {index}")

        def work() -> dict[str, Any]:
            context = scene_context(access)
            details = _frame_details(access, index)
            # None past the end of data_ts.txt: no window to offer.
            single = access.window(frame_window_key(index))
            return {
                **context,
                "index": index,
                "details": details,
                "frame_window": single.key if single is not None else None,
                # None without gps.npy.
                "map": map_card(access, None, index),
                "signals": _frame_signals(access, details.get("timestamp")),
                # Only the notes whose range holds this frame.
                "notes": [n for n in context["notes"] if n.overlaps(index, index + 1)],
            }

        return templates.TemplateResponse(request=request, name="frame.html", context=await run_in_threadpool(work))

    @app.get("/view/{scene_id}/{window_key}", response_class=HTMLResponse)
    async def viewer_page(request: Request, scene_id: str, window_key: str):
        access = await _access_or_404(state, scene_id)
        window = await run_in_threadpool(access.window, window_key)
        if window is None:
            raise HTTPException(404, f"scene {scene_id} has no window {window_key!r}")

        opts = _options_from_query(request.query_params)
        bundle_key = f"{scene_id}/{window.key}/{opts.cache_key()}"
        # Neighbours, for paging through the scene from the panel.
        windows = await run_in_threadpool(access.windows)
        prev_window, next_window = neighbour_windows(windows, window)
        # ?frame=N opens the playhead on that frame.
        try:
            initial_frame = int(request.query_params["frame"])
        except (KeyError, TypeError, ValueError):
            initial_frame = None
        overlay = templates.get_template("overlay.html").render(
            scene_id=scene_id,
            window=window,
            prev_window=prev_window,
            next_window=next_window,
            # Build options carry over when paging; ?frame= does not.
            view_query=_view_query(request.query_params),
            probe=access.probe,
            cloud_on_image=await run_in_threadpool(_overlay_possible, access),
            n_segments=len(access.segments),
            segment_position=next((i for i, s in enumerate(access.segments) if s.index == window.segment_index), None),
            scene_url=f"/scene/{scene_id}",
            notes=notes_store.status(),
        )
        config = json.dumps(
            {
                "frameBase": f"/api/scene/{scene_id}/frame",
                "framePage": f"/scene/{scene_id}/frame",
                "metaUrl": f"/api/data/{bundle_key}/{stamp}/meta.json",
                "initialFrame": initial_frame,
                "notesUrl": f"/api/scene/{scene_id}/notes",
                "notes": notes_store.status(),
                "frameStart": window.frame_start,
                "frameEnd": window.frame_end - 1,
            }
        )
        # Escape "<" so a "</script>" in any value can't end the block.
        config = config.replace("<", "\\u003c")
        head = (
            '<link rel="icon" href="/viewer-static/favicon.svg" type="image/svg+xml">'
            '<link rel="stylesheet" href="/viewer-static/overlay.css">'
            f"<script>window.__dtViewer = {config};</script>"
        )
        body = overlay + '<script type="module" src="/viewer-static/overlay.js"></script>'
        page = await run_in_threadpool(
            render_viewer_page,
            f"/simview-static/{simview_stamp}",
            f"/api/data/{bundle_key}/{stamp}",
            body,
            head,
            f"Scene {scene_id} {window_key} - 3D view",
        )
        busy = state.view_prefetch is not None and not state.view_prefetch.done()
        if prefetch and next_window is not None and not busy:
            # Prebuild the next window under the same per-bundle lock; errors are swallowed.
            state.view_prefetch = asyncio.ensure_future(_prefetch(state, scene_id, next_window.key, opts.cache_key()))
        return HTMLResponse(page)

    # ------------------------------------------------------------------- api

    @app.get("/api/scene/{scene_id}/gps.json")
    async def api_scene_gps(
        scene_id: str,
        segment: int | None = Query(None, ge=0),
        frame: int | None = Query(None, ge=0),
        max_points: int = Query(2000, ge=2, le=20000),
    ):
        """This scene's GNSS track, thinned for drawing; 404 without ``gps.npy``.

        ``segment`` highlights one segment over the scene as ``context``;
        ``frame`` adds a marker.
        """
        access = await _access_or_404(state, scene_id)
        payload = await run_in_threadpool(_gps_payload, access, segment, frame, max_points)
        if payload is None:
            raise HTTPException(404, f"scene {scene_id} has no gps.npy")
        return payload

    @app.get("/api/scene/{scene_id}/frame/{index}/image.jpg")
    async def api_frame_image(scene_id: str, index: int, w: int = Query(640, ge=64, le=1920)):
        access = await _access_or_404(state, scene_id)

        def work():
            path = access.frame_path("images", index)  # lists images/ once, for the suffix
            return path, _safe_render(render.render_camera_image, path, w)

        path, data = await run_in_threadpool(work)
        if data is None:
            return _absent_or_unreadable(path, f"image for frame {index}")
        return Response(data, media_type="image/jpeg")

    @app.get("/api/scene/{scene_id}/frame/{index}/overlay.jpg")
    async def api_frame_overlay(scene_id: str, index: int, w: int = Query(1280, ge=64, le=1920)):
        """The frame's cloud projected into its image: a check on the extrinsic.

        404 without ``T_cam_to_base.txt`` and ``K``, or without the image or cloud.
        """
        access = await _access_or_404(state, scene_id)

        def work():
            if not _overlay_possible(access):
                raise HTTPException(404, f"scene {scene_id} has no camera calibration to project with")
            image = access.frame_path("images", index)
            cloud_path = access.frame_path("clouds", index)
            cloud = load_cloud(cloud_path)
            if cloud is None or not remote.is_file(image):
                return cloud_path if cloud is None else image
            info = access.camera_info or {}
            return (
                _safe_render(
                    render.render_cloud_on_image,
                    image,
                    cloud,
                    access.K,
                    access.T_cam,
                    w,
                    distortion_model=info.get("distortion_model"),
                    distortion_coeffs=info.get("distortion_coefficients"),
                )
                or image  # a decode failure is "unreadable" (422), not "absent"
            )

        data = await run_in_threadpool(work)
        if data is None or isinstance(data, Path):
            return _absent_or_unreadable(data, f"image and cloud to overlay for frame {index}")
        jpeg, span = data
        # Depth range of the colours, for the page's legend.
        headers = {"X-Depth-Range": f"{span[0]:.2f} {span[1]:.2f}"} if span else {}
        return Response(jpeg, media_type="image/jpeg", headers=headers)

    @app.get("/api/scene/{scene_id}/thumb/{slot}.jpg")
    async def api_scene_thumb(scene_id: str, slot: str):
        """One index thumbnail: the curated atlas file if any, else a live frame."""
        access = await _access_or_404(state, scene_id)
        if slot not in THUMB_SLOTS:
            raise HTTPException(404, f"no thumbnail slot {slot!r}")
        # Off the event loop: on a URL root the stored thumbnail is a download.
        stored = await run_in_threadpool(root.atlas_thumb, scene_id, slot)
        if stored is not None:
            return FileResponse(await run_in_threadpool(remote.local, stored), media_type="image/jpeg")

        n_frames = access.probe.n_frames
        if not n_frames or not access.probe.has("images"):
            raise HTTPException(404, f"scene {scene_id} has no images to thumbnail")
        index = thumb_index(root.atlas_scene(scene_id), slot, n_frames)

        def work():
            nearest = access.nearest_frame("images", index)
            if nearest is None:
                return None
            return _safe_render(render.render_camera_image, access.frame_path("images", nearest), 384)

        data = await run_in_threadpool(work)
        if data is None:
            raise HTTPException(404, f"no image to thumbnail for scene {scene_id}")
        return Response(data, media_type="image/jpeg")

    # ``size``: tile pixel size; click-to-zoom asks for a bigger one.
    @app.get("/api/scene/{scene_id}/frame/{index}/{layer}.png")
    async def api_frame_tile(scene_id: str, index: int, layer: str, size: int = Query(TILE_SIZE, ge=128, le=1536)):
        if layer not in TILES:
            raise HTTPException(404, "Not Found")
        access = await _access_or_404(state, scene_id)
        return await _frame_png(access, index, size, *TILES[layer])

    @app.get("/api/scene/{scene_id}/frame/{index}/grid.json")
    async def api_frame_grid(scene_id: str, index: int):
        """The frame's BEV layers as numbers, for the zoomed tile's probe."""
        access = await _access_or_404(state, scene_id)
        grid = await run_in_threadpool(_frame_grid, access, index)
        if grid is None:
            raise HTTPException(404, f"no BEV grid for frame {index}")
        return Response(json.dumps(grid, separators=(",", ":")), media_type="application/json")

    # ------------------------------------------------------------------ notes

    # Not under /api/data/: notes must not be cached with, or invalidate, bundles.

    @app.get("/api/notes.csv")
    async def api_notes_csv():
        """Every note in the root as CSV, with frame ranges also as ``data_ts.txt`` times."""

        def cell(s: str) -> str:
            """A leading = + - @ makes a spreadsheet run the cell as a formula; a ' keeps it text."""
            return f"'{s}" if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s

        def work() -> str:
            out = io.StringIO()
            writer = csv.writer(out)
            writer.writerow("scene frame_start frame_end t_start t_end topic verdict author created text".split())
            for scene_id, scene_notes in notes_store.list_all().items():
                ts = read_timestamps(root.path / scene_id / "data_ts.txt")
                for n in scene_notes:
                    span = ["", ""]
                    if ts is not None and len(ts):
                        last = len(ts) - 1
                        span = [f"{ts[min(n.frame_start, last)]:.6f}", f"{ts[min(n.frame_end, last)]:.6f}"]
                    writer.writerow(
                        [
                            scene_id,
                            n.frame_start,
                            n.frame_end,
                            *span,
                            n.topic,
                            n.verdict,
                            cell(n.author),
                            n.created,
                            cell(n.text),
                        ]
                    )
            return out.getvalue()

        return Response(
            await run_in_threadpool(work),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="notes.csv"'},
        )

    @app.get("/api/scene/{scene_id}/notes")
    async def api_notes(scene_id: str):
        access = await _access_or_404(state, scene_id)
        scene_notes, stale = await run_in_threadpool(notes_store.read, scene_id)
        return {
            "scene": scene_id,
            "n_frames": access.probe.n_frames,
            "notes": [n.to_json() for n in scene_notes],
            "status": notes_store.status(),
            "stale_version": stale,
        }

    @app.post("/api/scene/{scene_id}/notes", status_code=201)
    async def api_add_note(scene_id: str, payload: dict = Body(...)):
        access = await _access_or_404(state, scene_id)
        note = await _notes_write(
            state,
            scene_id,
            notes_store.add,
            scene_id,
            payload.get("frames"),
            payload.get("text", ""),
            topic=payload.get("topic", "other"),
            author=payload.get("author", ""),
            n_frames=access.probe.n_frames,
            verdict=payload.get("verdict", ""),
        )
        return note.to_json()

    @app.patch("/api/scene/{scene_id}/notes/{note_id}")
    async def api_edit_note(scene_id: str, note_id: str, payload: dict = Body(...)):
        access = await _access_or_404(state, scene_id)
        note = await _notes_write(
            state,
            scene_id,
            notes_store.update,
            scene_id,
            note_id,
            text=payload.get("text"),
            topic=payload.get("topic"),
            frames=payload.get("frames"),
            n_frames=access.probe.n_frames,
            verdict=payload.get("verdict"),
        )
        if note is None:
            raise HTTPException(404, f"scene {scene_id} has no note {note_id!r}")
        return note.to_json()

    @app.delete("/api/scene/{scene_id}/notes/{note_id}")
    async def api_delete_note(scene_id: str, note_id: str):
        await _access_or_404(state, scene_id)
        removed = await _notes_write(state, scene_id, notes_store.delete, scene_id, note_id)
        if not removed:
            raise HTTPException(404, f"scene {scene_id} has no note {note_id!r}")
        return {"deleted": note_id}

    # ------------------------------------------------------------ scene data

    @app.get("/api/data/{scene_id}/{window_key}/{opts_key}/{stamp}/{name}")
    async def api_bundle_json(
        scene_id: str,
        window_key: str,
        opts_key: str,
        stamp: str,
        name: str = PathParam(pattern=r"^(meta|model|states)\.json$"),
    ):
        bundle = await _ensure_bundle(state, scene_id, window_key, opts_key)
        return FileResponse(bundle / name, media_type="application/json")

    @app.get("/api/data/{scene_id}/{window_key}/{opts_key}/{stamp}/blob/{blob_id}")
    async def api_blob(scene_id: str, window_key: str, opts_key: str, stamp: str, blob_id: str):
        if not blob_id.isdigit():
            raise HTTPException(404, "bad blob id")
        bundle = await _ensure_bundle(state, scene_id, window_key, opts_key)
        path = bundle / "blob" / blob_id
        if not path.is_file():
            raise HTTPException(404, f"no blob {blob_id}")
        # FileResponse handles Range. no-cache: a rebuild can keep the URL, and a
        # stale blob with a fresh model.json mangles the robot.
        return FileResponse(
            path,
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-cache", "Accept-Ranges": "bytes"},
        )

    @app.get("/healthz")
    async def healthz():
        return {
            "ok": True,
            "root": str(root.path),
            "scenes": len(root.scene_ids()),
            "notes": notes_store.status(),
        }

    return app


# ---------------------------------------------------------------- helpers


async def _notes_write(state: ViewerState, scene_id: str, fn, *args, **kwargs):
    """Run one note mutation in a worker thread under the scene's lock (every
    write replaces the whole file)."""
    async with state.lock(f"notes:{scene_id}"):
        try:
            return await run_in_threadpool(fn, *args, **kwargs)
        except NotesUnavailable as exc:
            raise HTTPException(403, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except OSError as exc:
            raise HTTPException(500, f"could not save the note: {exc}") from None


def _notes_per_window(notes: list, windows: list) -> dict[str, list]:
    """Which notes overlap each window, keyed by window key."""
    return {w.key: [n for n in notes if n.overlaps(w.frame_start, w.frame_end)] for w in windows}


def _bundle_path(state: ViewerState, scene_id: str, window_key: str, opts_key: str) -> Path:
    """The on-disk bundle directory for a request, after checking its parts.

    The options key must be canonical (``BuildOptions.cache_key``), which refuses
    ``..`` and stops variant spellings from minting fresh builds.
    """
    if (
        not scene_id.isdigit()
        or not WINDOW_KEY_RE.match(window_key)
        or _options_from_key(opts_key).cache_key() != opts_key
    ):
        raise HTTPException(404, f"no bundle {scene_id}/{window_key}/{opts_key}")
    return state.bundle_dir / scene_id / window_key / opts_key


async def _access_or_404(state: ViewerState, scene_id: str) -> SceneAccess:
    """The scene handle, probed in a worker thread: a stale probe re-walks the scene directory."""
    try:
        return await run_in_threadpool(state.access, scene_id)
    except KeyError:
        raise HTTPException(404, f"unknown scene {scene_id!r}") from None


def _options_from_query(params) -> BuildOptions:
    def get_int(name: str, default: int) -> int:
        try:
            return int(params.get(name, default))
        except (TypeError, ValueError):
            return default

    return BuildOptions(
        max_cloud_frames=get_int("cloud_frames", BuildOptions.max_cloud_frames),
        max_cloud_points=get_int("cloud_points", BuildOptions.max_cloud_points),
        max_hm_frames=get_int("hm_frames", BuildOptions.max_hm_frames),
        max_terrain_cells=get_int("terrain_cells", BuildOptions.max_terrain_cells),
        cloud_color=params.get("cloud_color", BuildOptions.cloud_color),
    ).sanitized()


def _view_query(params) -> str:
    """This view's query string minus ``frame``, as ``?...`` or empty."""
    kept = [(k, v) for k, v in params.multi_items() if k != "frame"]
    return f"?{urlencode(kept)}" if kept else ""


def _options_from_key(opts_key: str) -> BuildOptions:
    """Recover the build options a bundle path encodes (see ``BuildOptions.cache_key``)."""
    parts = opts_key.split("-")
    fields = dataclasses.fields(BuildOptions)
    if len(parts) != len(fields):
        return BuildOptions()
    try:
        # Each field parsed as the type of its default: int, float or str.
        return BuildOptions(**{f.name: type(f.default)(v) for f, v in zip(fields, parts, strict=True)}).sanitized()
    except ValueError:
        return BuildOptions()


@functools.lru_cache(maxsize=1024)
def _meta_summary(dest: Path, mtime_ns: int) -> tuple:
    """What :func:`_bundle_is_current` compares, from ``dest/meta.json`` as of ``mtime_ns``
    (memoised: re-parsing per blob was slow). Raises when unreadable, so that is not memoised."""
    meta = json.loads((dest / "meta.json").read_text())
    cached = meta.get("window") or {}
    return (
        meta.get("meta_version"),
        cached.get("frame_start"),
        cached.get("frame_end"),
        (meta.get("build") or {}).get("data", ""),
    )


def _bundle_is_current(dest: Path, window: Window | None, data: str) -> bool:
    """Is this cached bundle complete and still valid?

    It must match ``META_VERSION``, the window's current frame range (a key can
    change range, e.g. with ``--max-seconds``; ``window=None`` is never current)
    and ``data``, the scene's fingerprint now.
    """
    if window is None:
        return False
    if not (dest / "model.json").is_file():
        return False
    try:
        summary = _meta_summary(dest, (dest / "meta.json").stat().st_mtime_ns)
    except (OSError, ValueError):
        return False
    if summary != (META_VERSION, window.frame_start, window.frame_end, data):
        return False
    os.utime(dest)  # _evict_bundles reads the directory's mtime as last use
    return True


async def _ensure_bundle(state: ViewerState, scene_id: str, window_key: str, opts_key: str) -> Path:
    """Return the on-disk bundle for a window, building it if necessary (one
    lock per bundle key, so concurrent fetches share one build)."""
    access = await _access_or_404(state, scene_id)
    window = await run_in_threadpool(access.window, window_key)
    if window is None:
        # Before taking a lock: each key would leave one behind for good.
        raise HTTPException(404, f"scene {scene_id} has no window {window_key!r}")
    window_key = window.key  # one bundle per window, however its key was spelled (frame3, frame00003)
    dest = _bundle_path(state, scene_id, window_key, opts_key)
    data = access.probe.fingerprint
    if await run_in_threadpool(_bundle_is_current, dest, window, data):
        return dest

    async with state.lock(f"{scene_id}/{window_key}/{opts_key}"):
        if await run_in_threadpool(_bundle_is_current, dest, window, data):
            return dest
        opts = _options_from_key(opts_key)

        def work() -> Path:
            started = time.time()
            scene, meta = build_scene(access, window_key, opts)
            doc = scene_document(scene)
            info = write_static_bundle(doc, dest)
            meta["build"]["seconds"] = round(time.time() - started, 2)
            meta["build"]["bundle"] = info
            meta["build"]["data"] = data
            # The browser's JSON parser rejects a bare NaN: better to fail here, in the log.
            (dest / "meta.json").write_text(json.dumps(meta, allow_nan=False))
            # The walk stats every cached file: at most once a minute, a soft limit is fine with that.
            if time.monotonic() >= state.next_evict:
                state.next_evict = time.monotonic() + EVICT_INTERVAL
                try:
                    _evict_bundles(state.bundle_dir, dest, state.cache_max_bytes)
                except Exception:  # noqa: BLE001 - housekeeping must not fail the build it follows
                    logger.exception("cache eviction failed")
            logger.info(
                "built %s/%s in %.1fs (%d blobs, %.1f MB)",
                scene_id,
                window_key,
                time.time() - started,
                info["blobs"],
                info["bytes"] / 1e6,
            )
            return dest

        try:
            return await run_in_threadpool(work)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - logged in full, named to the browser
            # Only the type to the browser: the message may carry file paths.
            logger.exception("build failed for %s/%s", scene_id, window_key)
            raise HTTPException(500, f"build failed ({type(exc).__name__}); see the viewer's log") from exc


def _evict_bundles(bundle_dir: Path, keep: Path, max_bytes: float) -> None:
    """Delete the least recently used built windows until the cache is under
    ``max_bytes``; ``keep`` (the one just built) is never removed."""
    ages, sizes = {}, {}
    for d in bundle_dir.glob("*/*/*"):
        if d.name.startswith(".") or not d.is_dir():
            continue  # a build's staging dir (wire.py mkdtemp), renamed or removed any moment
        try:
            ages[d] = d.stat().st_mtime
            sizes[d] = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        except OSError:
            continue  # gone while we looked: nothing to free
    total = sum(sizes.values())
    for d in sorted(ages, key=ages.get):
        if total <= max_bytes:
            break
        if d == keep:
            continue
        shutil.rmtree(d, ignore_errors=True)
        total -= sizes[d]
        logger.info("cache over %.1f GB: removed %s", max_bytes / 1e9, d.relative_to(bundle_dir))


async def _prefetch(state: ViewerState, scene_id: str, window_key: str, opts_key: str) -> None:
    """Build a window nobody has asked for yet, quietly."""
    try:
        await _ensure_bundle(state, scene_id, window_key, opts_key)
    except Exception as exc:  # noqa: BLE001 - the request that wants it will report properly
        logger.debug("prefetch of %s/%s skipped: %s", scene_id, window_key, exc)


#: The ``{layer}.png`` tiles: ``(kind, load, renderer, what)`` for :func:`_frame_png`.
TILES = {
    "heightmap": ("height_maps", functools.partial(load_npz_key, key="height_map"), render.render_height_map, None),
    "validity": ("height_masks", functools.partial(load_npz_key, key="validity"), render.render_validity, None),
    # Three keys of one small npz, one image.
    "driven": (
        "driven_similarity",
        read_driven_similarity,
        lambda s, size: render.render_driven_similarity(s["driven"], s["max_sim"], s["threshold"], size=size),
        None,
    ),
    "cloud": ("clouds", load_cloud, render.render_cloud_bev, "cloud"),
}


async def _frame_png(
    access: SceneAccess, index: int, size: int, kind: str, load, renderer, what: str | None = None
) -> Response:
    """One frame's ``kind`` file as a PNG tile: ``renderer(load(path), size=size)``,
    absent or unreadable (as ``what``, default ``kind``) when ``load`` gives None."""
    path = access.frame_path(kind, index)

    def work():
        data = load(path)
        return None if data is None else renderer(data, size=size)

    data = await run_in_threadpool(work)
    if data is None:
        return _absent_or_unreadable(path, f"{what or kind} for frame {index}")
    return Response(data, media_type="image/png")


def _frame_grid(access: SceneAccess, index: int) -> dict[str, Any] | None:
    """Every BEV layer of one frame, flattened row-major in the files'
    ``[row=x forward, col=y left]`` layout, NaN as null; None without layers.
    Layers whose shape disagrees with the first are dropped."""
    layers: dict[str, np.ndarray] = {}
    out: dict[str, Any] = {"res": HM_RES, "x0": HM_EXTENT[0], "validity_labels": VALIDITY_LABELS}
    hm = (
        load_npz_key(access.frame_path("height_maps", index), "height_map") if access.probe.has("height_maps") else None
    )
    if hm is not None:
        layers["height"] = hm
        finite = hm[np.isfinite(hm)]
        if finite.size:
            # The same 2nd-98th percentile span render.colorize stretches the tile over.
            out["height_range"] = [round(float(np.percentile(finite, q)), 3) for q in (2, 98)]
    if access.probe.has("height_masks"):
        validity = load_npz_key(access.frame_path("height_masks", index), "validity")
        if validity is not None:
            layers["validity"] = validity
    if access.probe.has("driven_similarity"):
        sidecar = read_driven_similarity(access.frame_path("driven_similarity", index))
        if sidecar is not None:
            out["threshold"] = sidecar.pop("threshold")
            layers.update(sidecar)
    if not layers:
        return None
    shape = next(iter(layers.values())).shape
    if len(shape) != 2:
        return None
    out["rows"], out["cols"] = shape
    out["layers"] = {}
    for name, arr in layers.items():
        if arr.shape != shape:
            continue
        vals = np.round(np.asarray(arr, dtype=np.float64), 3)
        flat = vals.ravel().astype(object)
        flat[~np.isfinite(vals.ravel())] = None
        out["layers"][name] = flat.tolist()
    return out


def _overlay_possible(access: SceneAccess) -> bool:
    """Can this scene's clouds be drawn on its images? Needs ``K`` and ``T_cam_to_base.txt``."""
    p = access.probe
    if not (p.has("images") and p.has("clouds") and p.has("camera_intrinsics") and p.has("T_cam_to_base")):
        return False
    return access.K is not None and access.T_cam is not None


def _static_fingerprint(root: Path) -> str:
    """A short hash of every file's path, size and mtime under ``root``."""
    h = hashlib.sha1()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            st = path.stat()
            h.update(f"{path.relative_to(root)}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:10]


def _safe_render(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (OSError, ValueError) as exc:
        logger.debug("render failed: %s", exc)
        return None


@functools.cache
def _unreadable_tile() -> bytes:
    """A red square that says so, drawn where a file exists but cannot be read."""
    tile = np.full((96, 96, 3), (40, 40, 190), dtype=np.uint8)  # BGR
    cv2.putText(tile, "unreadable", (6, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.imencode(".png", tile)[1].tobytes()


def _absent_or_unreadable(path: Path | None, what: str) -> Response:
    """404 for a missing file; 422 with a red tile for one that exists but won't load."""
    if path is not None and remote.is_file(path):
        logger.warning("%s: %s exists but cannot be read", what, path)
        return Response(_unreadable_tile(), status_code=422, media_type="image/png")
    raise HTTPException(404, f"no {what}")


#: Fixes drawn for the faint whole-scene context track behind a highlighted stretch.
GPS_CONTEXT_POINTS = 800


def _gps_payload(
    access: SceneAccess,
    segment_index: int | None,
    frame_index: int | None,
    max_points: int,
) -> dict[str, Any] | None:
    """What the map draws for one scene: the track (thinned server-side), its
    bounds, a marker and the context."""
    gps = access.gps
    if not geo.is_track(gps):
        return None

    track = gps
    if segment_index is not None:
        seg = access.segment(segment_index)
        if seg is None:
            raise HTTPException(404, f"scene {access.scene_id} has no segment {segment_index}")
        track = geo.slice_time(gps, seg.start_ts, seg.end_ts)

    marker = None
    if frame_index is not None:
        ts = access.frame_ts
        if ts is not None and 0 <= frame_index < len(ts):
            marker = geo.locate(gps, float(ts[frame_index]))

    return {
        "points": geo.points(geo.decimate(track, max_points)),
        "bounds": geo.bounds(track),
        "marker": marker,
        "context": (
            geo.points(geo.decimate(gps, GPS_CONTEXT_POINTS)) if track is not gps and len(gps) > len(track) else None
        ),
    }


#: Thumbnails per page of the frame browser (one lazy request each).
FRAMES_PER_PAGE = 100


def _frame_indices(access: SceneAccess, frame_range: tuple[int, int] | None = None) -> list[int]:
    """Every frame index this scene can show, in order, optionally within the
    half-open ``frame_range``.

    ``range(n_frames)`` unless a non-empty per-frame directory is incomplete,
    in which case it is listed.
    """
    probe = access.probe
    indices = list(range(probe.n_frames))
    for kind in ("images", "clouds"):
        if not probe.has(kind) or not probe.counts.get(kind):
            continue
        if probe.counts[kind] != probe.n_frames:
            indices = sorted(access.available_frames(kind))
        break
    if frame_range is not None:
        lo, hi = frame_range
        indices = [i for i in indices if lo <= i < hi]
    return indices


def _page_of(indices: list[int], index: int) -> int:
    """Which page of a frame strip over ``indices`` holds ``index`` (0 when empty);
    by position, since a sparse strip pages through the frames that exist."""
    if not indices:
        return 0
    position = min(bisect.bisect_left(indices, index), len(indices) - 1)
    return position // FRAMES_PER_PAGE


def _frame_page(access: SceneAccess, page: int, frame_range: tuple[int, int] | None = None) -> dict[str, Any]:
    """One page of the frame browser, over the scene or over one segment."""
    indices = _frame_indices(access, frame_range)
    n_pages = max(1, -(-len(indices) // FRAMES_PER_PAGE))
    page = min(max(page, 0), n_pages - 1)
    start = page * FRAMES_PER_PAGE
    shown = indices[start : start + FRAMES_PER_PAGE]
    ts = access.frame_ts
    t0 = float(ts[0]) if ts is not None and len(ts) else None
    return {
        "page": page,
        "n_pages": n_pages,
        "per_page": FRAMES_PER_PAGE,
        "total": len(indices),
        "first": shown[0] if shown else None,
        "last": shown[-1] if shown else None,
        "entries": [
            {
                "index": i,
                "t": round(float(ts[i]) - t0, 2) if ts is not None and t0 is not None and i < len(ts) else None,
            }
            for i in shown
        ],
        # Links to nearby pages only.
        "page_links": sorted({0, n_pages - 1, *range(max(0, page - 3), min(n_pages, page + 4))}),
    }


def _frame_details(access: SceneAccess, index: int) -> dict[str, Any]:
    """Everything the per-frame page states about one frame. Cheap: no cloud,
    image or height map is decoded here."""
    probe = access.probe
    details: dict[str, Any] = {"strip_page": _page_of(_frame_indices(access), index)}

    ts = access.frame_ts
    if ts is not None and 0 <= index < len(ts):
        details["timestamp"] = float(ts[index])
        details["t_since_start"] = float(ts[index] - ts[0])
    pcd = access.pcd_ts
    if pcd is not None and 0 <= index < len(pcd):
        details["lidar_timestamp"] = float(pcd[index])
        if "timestamp" in details:
            details["camera_lidar_offset_ms"] = round((details["timestamp"] - float(pcd[index])) * 1000, 2)

    present: dict[str, bool] = {}
    for kind in COUNTED_DIRS:
        present[kind] = probe.has(kind) and remote.is_file(access.frame_path(kind, index))
    details["present"] = present
    # The cloud-on-image check needs both per-frame files and the calibration.
    details["overlay"] = present["images"] and present["clouds"] and _overlay_possible(access)

    if present["clouds"]:
        shape = _npy_shape(access.frame_path("clouds", index))
        if shape:
            details["cloud_points"] = int(shape[0])
            details["cloud_columns"] = int(shape[1]) if len(shape) > 1 else 1

    ga = access.gravity_align
    if ga is not None and 0 <= index < len(ga):
        roll, pitch = roll_pitch_from_matrix(np.asarray(ga[index])[None])
        details["roll_deg"] = round(float(np.degrees(roll[0])), 2)
        details["pitch_deg"] = round(float(np.degrees(pitch[0])), 2)

    seg = access.segment_of_frame(index)
    if seg is not None:
        # The segment page's strip covers the frames of the segment's windows.
        wins = segment_windows(access, seg)
        strip = _frame_indices(access, (wins[0].frame_start, wins[-1].frame_end)) if wins else []
        details["segment"] = {
            "index": seg.index,
            "reason": seg.reason,
            "duration": round(seg.duration, 2),
            "n_poses": seg.n_poses,
            # Clamped: a frame in the boundary slack can sit just before the first pose.
            "t_into_segment": max(
                0.0,
                round(float(details.get("timestamp", seg.start_ts)) - seg.start_ts, 2),
            ),
            "strip_page": _page_of(strip, index),
        }
    else:
        details["segment"] = None

    if "timestamp" in details:
        details["motion"] = _frame_motion(access, index, details["timestamp"], seg)

    best = _window_of_frame(access, index)
    if best is not None:
        details["window"] = {
            "key": best.key,
            "label": best.label,
            "pose_source": best.pose_source,
            "n_frames": best.n_frames,
        }
    else:
        details["window"] = None
    return details


#: How much of the recording either side of a frame its signal charts cover (s).
FRAME_SIGNAL_SECONDS = 15.0

#: Half-span (s) a frame's speed and turn rate are differenced over.
FRAME_MOTION_HALF = 0.25


def _frame_signals(access: SceneAccess, t: float | None) -> dict[str, Any] | None:
    """The scene's signal charts around one frame; ``now`` is its position in percent."""
    ts = access.frame_ts
    if t is None or ts is None or len(ts) < 2:
        return None
    t0, t1 = max(float(ts[0]), t - FRAME_SIGNAL_SECONDS), min(float(ts[-1]), t + FRAME_SIGNAL_SECONDS)
    # Times read from the scene's start, as "Into the scene" does, not from the charts' edge.
    signals = signal_charts(access, t0, t1, offset=t0 - float(ts[0]))
    if signals is not None:
        signals["now"] = (t - t0) / (t1 - t0) * 100
    return signals


def _frame_motion(access: SceneAccess, index: int, t: float, seg) -> dict[str, Any]:
    """How the robot was moving at one frame, and what the GNSS said there.

    GT speed and turn rate stay within the frame's segment (segments share no
    anchor); missing sources leave their numbers out.
    """
    out: dict[str, Any] = {}
    if seg is not None and (
        stretch := poses_between(
            access.odometry, max(seg.start_ts, t - FRAME_MOTION_HALF), min(seg.end_ts, t + FRAME_MOTION_HALF)
        )
    ):
        order = np.argsort(stretch[0], kind="stable")
        st, sp = stretch[0][order], stretch[1][order]
        dt = float(st[-1] - st[0])
        speed = float(np.linalg.norm(sp[-1, :2, 3] - sp[0, :2, 3])) / dt if dt > 0.05 else None
        if speed is not None and speed <= MAX_GT_SPEED:
            yaw = np.arctan2(sp[[0, -1], 1, 0], sp[[0, -1], 0, 0])
            dyaw = (yaw[1] - yaw[0] + np.pi) % (2 * np.pi) - np.pi
            out["gt_speed"] = round(speed, 2)
            out["gt_yaw_rate"] = round(float(np.degrees(dyaw)) / dt, 1)
    tf, ts = access.transforms, access.frame_ts
    if tf is not None and ts is not None and np.ndim(tf) == 3:
        lo, hi = max(0, index - 1), min(len(tf), len(ts)) - 1
        hi = min(hi, index + 1)
        if hi > lo and ts[hi] - ts[lo] > 1e-3:
            out["odom_speed"] = round(float(np.linalg.norm(tf[hi][:2, 3] - tf[lo][:2, 3]) / (ts[hi] - ts[lo])), 2)
    gps = access.gps
    if geo.is_track(gps) and gps.shape[1] > geo.STATUS:
        k = int(np.argmin(np.abs(gps[:, geo.T] - t)))
        if abs(gps[k, geo.T] - t) <= geo.MAX_INTERP_GAP:
            status = int(gps[k, geo.STATUS])
            fix = {"status": geo.FIX_LABELS.get(status, str(status)), "alt": round(float(gps[k, geo.ALT]), 1)}
            var = geo.horizontal_var(gps[k : k + 1])
            if var is not None and np.isfinite(var[0]):
                fix["sigma"] = round(float(np.sqrt(var[0])), 2)
            out["gnss"] = fix
    return out


def _window_of_frame(access: SceneAccess, index: int) -> Window | None:
    """The enumerated window a frame sits in, preferring a ground-truth one."""
    containing = [w for w in access.windows() if w.frame_start <= index < w.frame_end]
    return next((w for w in containing if w.kind == "segment"), None) or (containing[0] if containing else None)


def _notes_index(state: ViewerState, notes_store: NoteStore, topic: str | None) -> dict[str, Any]:
    """Every note in the root, grouped by topic, for the ``/notes`` page.
    Notes for scenes the root lacks are kept and marked orphaned."""
    by_scene = notes_store.list_all()
    known = set(state.root.scene_ids(refresh=True))
    rows: list[dict[str, Any]] = []
    for scene_id, notes in by_scene.items():
        access = state.access(scene_id) if scene_id in known else None
        for note in notes:
            window = _window_of_frame(access, note.frame_start) if access else None
            rows.append(
                {
                    **note.to_json(),
                    "scene": scene_id,
                    "orphan": access is None,
                    "view_url": f"/view/{scene_id}/{window.key}?frame={note.frame_start}" if window else None,
                }
            )
    # The UI's own topics in their own order, then anything hand-written after.
    offered = notes_store.status()["topics"]
    topics = sorted({r["topic"] for r in rows}, key=lambda t: (offered.index(t) if t in offered else len(offered), t))
    if topic:
        rows = [r for r in rows if r["topic"] == topic]
    groups = [{"topic": t, "notes": [r for r in rows if r["topic"] == t]} for t in topics]
    return {
        "topic": topic,
        "topics": topics,
        "groups": [g for g in groups if g["notes"]],
        "n_notes": len(rows),
        "n_scenes": len({r["scene"] for r in rows}),
        "status": notes_store.status(),
    }
