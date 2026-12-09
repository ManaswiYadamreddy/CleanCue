"""The demo page on its own small CPU server, so it opens at once even while Modal is still finding a GPU.

The page calls the GPU app (deploy/server/app.py) directly; its address is put into the page as API_BASE.
No torch, no model: this module imports only FastAPI.
"""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

STATIC = os.path.join(os.path.dirname(__file__), "static")
PLACEHOLDER = "__API_BASE__"


def render_page(api_base: str) -> str:
    with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as f:
        html = f.read()
    if PLACEHOLDER not in html:
        raise RuntimeError(f"index.html has no {PLACEHOLDER} placeholder")
    return html.replace(PLACEHOLDER, api_base.rstrip("/"))


def make_app(api_base: str) -> FastAPI:
    page = render_page(api_base)
    app = FastAPI(title="Faithful face restoration (page)", docs_url=None, redoc_url=None)
    app.mount("/examples", StaticFiles(directory=os.path.join(STATIC, "examples")), name="examples")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return page

    @app.get("/page-health")
    def page_health():
        return {"status": "ok", "api_base": api_base}

    return app
