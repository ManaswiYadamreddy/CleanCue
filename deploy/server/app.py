"""Web app: a page where anyone can upload a photo and see it restored, plus a JSON API.

  GET  /              the demo page (static/index.html)
  GET  /health        {"status": "ok", ...} once the model is loaded
  POST /api/restore   multipart: file, mode=faithful|realistic, align=true|false
                      -> JSON with base64 PNGs (face_in, face_out, photo_out) and timings
  POST /api/restore.png  same inputs -> the restored face (or photo) as a PNG, for curl and scripts

Photos are processed in memory and never written to disk or logged.
Run: BUNDLE_DIR=/path/to/bundle uvicorn deploy.server.app:app --host 0.0.0.0 --port 8000 --workers 1
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, UnidentifiedImageError

from deploy.server.faces import NoFaceError
from deploy.server.pipeline import Restorer

log = logging.getLogger("restore")
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 15))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", 40_000_000))      # ~ 7700 x 5200; refuses decompression bombs
MAX_WAITING = int(os.environ.get("MAX_WAITING", 8))             # requests queued beyond this get HTTP 503
STATIC = os.path.join(os.path.dirname(__file__), "static")
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

state: dict = {}


def build_restorer() -> Restorer:
    return Restorer(os.environ.get("BUNDLE_DIR", "/bundle"), device=os.environ.get("DEVICE") or None,
                    verify_hashes=os.environ.get("VERIFY_HASHES", "0") == "1")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if "restorer" not in state:          # tests put a restorer in `state` before starting the app
        state["restorer"] = build_restorer()
    state["slots"] = asyncio.Semaphore(MAX_WAITING + 1)
    yield


app = FastAPI(title="Faithful face restoration", lifespan=lifespan, docs_url="/docs")


def _b64png(img: Image.Image | None) -> str | None:
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


async def _run(file: UploadFile, mode: str, align: bool):
    data = await file.read(int(MAX_UPLOAD_MB * 1e6) + 1)
    if len(data) > MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"file is larger than {MAX_UPLOAD_MB:g} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as e:
        raise HTTPException(400, f"not a readable image ({type(e).__name__})")
    slots: asyncio.Semaphore = state["slots"]
    if slots.locked():
        raise HTTPException(503, "the server is busy; try again in a minute")
    async with slots:
        try:
            res = await run_in_threadpool(state["restorer"].restore, img, mode, align)
        except NoFaceError:
            raise HTTPException(422, "no face found; try a photo where the face is clearly visible, "
                                     "or untick 'find the face' if the photo is already a square face crop")
        except ValueError as e:
            raise HTTPException(400, str(e))
    log.info("restored mode=%s align=%s %s", mode, align,
             {k: v for k, v in res.info.items() if k.endswith("_ms") or k in ("timestep", "input_musiq")})
    return res


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/health")
def health():
    r: Restorer | None = state.get("restorer")
    if r is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "device": str(r.device), "modes": ["faithful", "realistic"],
            "load_seconds": r.load_seconds}


@app.post("/api/restore")
async def restore(file: UploadFile = File(...), mode: str = Form("faithful"), align: bool = Form(True)):
    res = await _run(file, mode, align)
    return {"face_in": _b64png(res.face_in), "face_out": _b64png(res.face_out),
            "photo_out": _b64png(res.photo_out), "info": res.info}


@app.post("/api/restore.png")
async def restore_png(file: UploadFile = File(...), mode: str = Form("faithful"), align: bool = Form(True),
                      output: str = Form("face")):
    if output not in ("face", "photo"):
        raise HTTPException(400, "output must be face or photo")
    res = await _run(file, mode, align)
    img = res.photo_out if output == "photo" and res.photo_out is not None else res.face_out
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png",
                    headers={"X-Timestep": str(res.info["timestep"]), "X-Total-Ms": str(res.info["total_ms"])})
