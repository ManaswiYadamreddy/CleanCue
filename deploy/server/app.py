"""Web app: a page where anyone can upload a photo and see it restored, plus a JSON API.

  GET  /              the demo page (static/index.html); served at once, even while the model is loading
  GET  /health        {"status": "ok"|"loading"|"error", ...}
  POST /api/restore   multipart: file, mode=faithful|realistic, align=true|false
                      -> JSON with base64 PNGs (face_in, face_out, photo_out) and timings
  POST /api/restore.png  same inputs -> the restored face (or photo) as a PNG, for curl and scripts

Public link, so: uploads <= MAX_UPLOAD_MB, one photo at a time on the GPU, at most MAX_WAITING queued (503 beyond),
RATE_PER_MIN requests per visitor per minute and DAILY_LIMIT requests per day in total (429 beyond).
Load testing (opt-in): if the server has env LOADTEST_TOKEN set, a request whose X-Loadtest-Token header equals it
skips the per-visitor and daily limits only (queue and size limits still apply). Unset = no bypass at all.
Photos are processed in memory and never written to disk or logged.
Run: BUNDLE_DIR=/path/to/bundle uvicorn deploy.server.app:app --host 0.0.0.0 --port 8000 --workers 1
"""
from __future__ import annotations

import asyncio
import base64
import collections
import datetime as dt
import hmac
import io
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from deploy.server.faces import NoFaceError
from deploy.server.page import render_page

log = logging.getLogger("restore")
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 15))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", 40_000_000))      # ~ 7700 x 5200; refuses decompression bombs
MAX_WAITING = int(os.environ.get("MAX_WAITING", 8))             # requests queued beyond this get HTTP 503
# All GPU work (model load, warm-up, every restore) runs on this one thread. With a thread pool, the first
# request on each new thread paid per-thread CUDA/cuBLAS setup again (load test 2026-12-09: A10G 415 vs 203 ms,
# A10 PyTorch 1.65 s vs 0.25 s), and the warm-up on another thread did not help visitors. The Restorer's lock
# already allows one restore at a time, so a single thread costs no throughput.
GPU_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
RATE_PER_MIN = int(os.environ.get("RATE_PER_MIN", 6))           # per visitor (IP)
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", 300))           # all visitors together, per UTC day
# The demo page may be served by a separate CPU server (deploy/server/page.py) and call this API from there.
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()]
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

state: dict = {}


def build_restorer():
    from deploy.server.pipeline import Restorer
    return Restorer(os.environ.get("BUNDLE_DIR", "/bundle"), device=os.environ.get("DEVICE") or None,
                    verify_hashes=os.environ.get("VERIFY_HASHES", "0") == "1",
                    backend=os.environ.get("BACKEND", "auto"), engine_root=os.environ.get("ENGINE_ROOT"))


def _warm_up(r) -> None:
    """Load the face detector and MUSIQ and run each mode once (cuDNN autotuning), so no visitor waits for that.
    Measured on Modal L4 without this: first aligned photo 16.6 s, first request per mode 2-3 s."""
    from deploy.server import bundle as B
    with open(os.path.join(r.root, B.REFERENCE_JSON)) as f:
        items = json.load(f)["items"]
    if not items:
        return
    img = Image.open(os.path.join(r.root, items[0]["input"])).convert("RGB")
    t0 = time.time()
    for mode in ("faithful", "realistic"):
        try:
            r.restore(img, mode, align=True)
        except NoFaceError:
            r.restore(img, mode, align=False)
    log.info("warm-up done in %.1f s", time.time() - t0)


def _load_in_background():
    try:
        r = build_restorer()
        _warm_up(r)
        state["restorer"] = r                 # /health says ok only once the model is warm
    except Exception as e:                    # shown by /health; the page reports it
        log.exception("model failed to load")
        state["load_error"] = f"{type(e).__name__}: {e}"


class Limits:
    """In-memory request limits (per container; the deployment runs a single container)."""

    def __init__(self, per_min: int, per_day: int):
        self.per_min, self.per_day = per_min, per_day
        self.recent: dict[str, collections.deque] = {}
        self.day, self.count = None, 0
        self.lock = threading.Lock()

    def check(self, who: str) -> str | None:
        now, today = time.time(), dt.datetime.now(dt.timezone.utc).date()
        with self.lock:
            if today != self.day:
                self.day, self.count, self.recent = today, 0, {}
            q = self.recent.setdefault(who, collections.deque())
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_min:
                return f"too many requests: at most {self.per_min} per minute, please wait a moment"
            if self.count >= self.per_day:
                return "the demo has reached its daily limit; please try again tomorrow"
            q.append(now)
            self.count += 1
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    state["slots"] = asyncio.Semaphore(MAX_WAITING + 1)
    state["limits"] = Limits(RATE_PER_MIN, DAILY_LIMIT)
    if "restorer" not in state:          # tests put a restorer in `state` before starting the app
        GPU_EXECUTOR.submit(_load_in_background)
    yield


app = FastAPI(title="Faithful face restoration", lifespan=lifespan, docs_url="/docs")
app.mount("/examples", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static", "examples")),
          name="examples")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"],
                   expose_headers=["X-Timestep", "X-Total-Ms"])


def _b64png(img: Image.Image | None) -> str | None:
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _loadtest_bypass(request: Request) -> bool:
    """True only if LOADTEST_TOKEN is set on the server and the request carries the same X-Loadtest-Token."""
    token = os.environ.get("LOADTEST_TOKEN", "")
    given = request.headers.get("x-loadtest-token")
    if not token or given is None:
        return False
    return hmac.compare_digest(given.encode(), token.encode())


def _client(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


async def _run(request: Request, file: UploadFile, mode: str, align: bool):
    restorer = state.get("restorer")
    if restorer is None:
        if state.get("load_error"):
            raise HTTPException(500, "the model failed to load")
        raise HTTPException(503, "the model is still starting up (about a minute); please try again shortly")
    data = await file.read(int(MAX_UPLOAD_MB * 1e6) + 1)
    if len(data) > MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"file is larger than {MAX_UPLOAD_MB:g} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as e:
        raise HTTPException(400, f"not a readable image ({type(e).__name__})")
    refused = None if _loadtest_bypass(request) else state["limits"].check(_client(request))
    if refused:
        raise HTTPException(429, refused)
    slots: asyncio.Semaphore = state["slots"]
    if slots.locked():
        raise HTTPException(503, "the server is busy; try again in a minute")
    async with slots:
        try:
            res = await asyncio.get_running_loop().run_in_executor(
                GPU_EXECUTOR, partial(restorer.restore, img, mode, align))
        except NoFaceError:
            raise HTTPException(422, "no face found; try a photo where the face is clearly visible, "
                                     "or untick 'find the face' if the photo is already a square face crop")
        except ValueError as e:
            raise HTTPException(400, str(e))
    log.info("restored mode=%s align=%s %s", mode, align,
             {k: v for k, v in res.info.items() if k.endswith("_ms") or k in ("timestep", "input_musiq")})
    return res


@app.get("/", response_class=HTMLResponse)
def index():
    return render_page("")          # same server: the page calls /health and /api/... here


@app.get("/health")
def health():
    r = state.get("restorer")
    if r is not None:
        import torch
        gpu = torch.cuda.get_device_name(r.device) if r.device.type == "cuda" else None
        return {"status": "ok", "device": str(r.device), "gpu": gpu, "modes": ["faithful", "realistic"],
                "backends": r.backends, "precision": getattr(r, "precisions", {}),
                "trt_profile": getattr(r, "trt_profiles", {}), "load_seconds": r.load_seconds}
    if state.get("load_error"):
        return JSONResponse({"status": "error"}, status_code=500)
    return JSONResponse({"status": "loading"}, status_code=503)


@app.post("/api/restore")
async def restore(request: Request, file: UploadFile = File(...), mode: str = Form("faithful"),
                  align: bool = Form(True)):
    res = await _run(request, file, mode, align)
    return {"face_in": _b64png(res.face_in), "face_out": _b64png(res.face_out),
            "photo_out": _b64png(res.photo_out), "info": res.info}


@app.post("/api/restore.png")
async def restore_png(request: Request, file: UploadFile = File(...), mode: str = Form("faithful"),
                      align: bool = Form(True), output: str = Form("face")):
    if output not in ("face", "photo"):
        raise HTTPException(400, "output must be face or photo")
    res = await _run(request, file, mode, align)
    img = res.photo_out if output == "photo" and res.photo_out is not None else res.face_out
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png",
                    headers={"X-Timestep": str(res.info["timestep"]), "X-Total-Ms": str(res.info["total_ms"])})
