"""Serverless GPU deployment on Modal (https://modal.com). Run every command from the repo root on the Mac.

  modal run deploy/modal_app.py::check       # deploy check: 9 reference faces vs the evaluated outputs (GPU)
  modal run deploy/modal_app.py::benchmark   # latency on the deployment GPU -> printed + saved in the volume
  modal deploy deploy/modal_app.py           # the public web app (prints its URL)
  MODAL_GPU=L4 modal run deploy/modal_app.py::build_trt     # ONNX export (once) + TensorRT engines for this GPU
                                                            # type + reference check -> engines used only if it passes
  MODAL_GPU=L4 modal run deploy/modal_app.py::benchmark --backend tensorrt
  MODAL_GPU=L4 modal run deploy/modal_app.py::build_fast    # fp16 "fast" engines (L4 only) + their gate (>= 35 dB vs
                                                            # the research outputs) + fast-vs-exact on the examples
  MODAL_GPU=L4 modal run deploy/modal_app.py::benchmark --backend auto --breakdown 10

The weights are NOT in the image: they live in the Modal Volume `face-restore-bundle` under /bundle, uploaded once
with `modal volume put face-restore-bundle ~/CleanCue_deploy/bundle /bundle`.
The container starts on the first request and stops after SCALEDOWN_S idle seconds (no cost while stopped).
max_containers=1 means at most one GPU ever runs, whatever the traffic.
GPU: an L4, or an A10G when no L4 is free (both bf16 and supported by torch 2.4 + cu121; reference check passed on
both). Override with MODAL_GPU, e.g. MODAL_GPU=A10G to force one type. Not Blackwell (B200, RTX PRO 6000): torch 2.4
has no kernels for it.
Two web functions: `page` (label face-restore, the public link) serves the page from a small CPU container, so it opens
at once; `web` (label face-restore-gpu) is the GPU API the page calls.
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
_GPUS = [g.strip() for g in os.environ.get("MODAL_GPU", "L4,A10G").split(",") if g.strip()]
GPU = _GPUS if len(_GPUS) > 1 else _GPUS[0]
VOLUME = "face-restore-bundle"
MOUNT = "/vol"
BUNDLE = f"{MOUNT}/bundle"
ONNX_ROOT = f"{MOUNT}/onnx"          # shared by every GPU type
ENGINES = f"{MOUNT}/engines"         # one folder per GPU type + TensorRT version
SCALEDOWN_S = 60

image = (
    modal.Image.from_registry("pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime")
    .apt_install("libgl1", "libglib2.0-0")
    .add_local_file(str(ROOT / "deploy/server/requirements.txt"), "/tmp/requirements.txt", copy=True)
    .add_local_file(str(ROOT / "deploy/server/requirements-trt.txt"), "/tmp/requirements-trt.txt", copy=True)
    .run_commands(
        # keep the base image's torch/torchvision (the evaluated versions); pip must not replace them
        "python -c \"import torch, torchvision; print(f'torch=={torch.__version__}'); "
        "print(f'torchvision=={torchvision.__version__}')\" > /tmp/constraints.txt",
        "pip install --no-cache-dir -r /tmp/requirements.txt -c /tmp/constraints.txt",
        "pip install --no-cache-dir -r /tmp/requirements-trt.txt -c /tmp/constraints.txt",
    )
    .env({"BUNDLE_DIR": BUNDLE, "ENGINE_ROOT": ENGINES, "BACKEND": "auto", "HOME": "/tmp", "MPLCONFIGDIR": "/tmp/mpl", "PYTHONUNBUFFERED": "1"})
    # default ignore drops non-.py files; the web page (deploy/server/static/index.html) must be included
    .add_local_python_source("hqprompt", "deploy", ignore=["**/__pycache__/**", "**/*.pyc"])
)

app = modal.App("face-restore", image=image)
vol = modal.Volume.from_name(VOLUME)


# LOADTEST_TOKEN (Modal secret): requests carrying it in X-Loadtest-Token skip the per-visitor/daily limits, so
# deploy/loadtest.py can measure the service from one machine. Create with
#   modal secret create face-restore-loadtest LOADTEST_TOKEN=<random token>
@app.function(gpu=GPU, volumes={MOUNT: vol}, scaledown_window=SCALEDOWN_S, timeout=600, max_containers=1,
              secrets=[modal.Secret.from_name("face-restore-loadtest")])
@modal.concurrent(max_inputs=16)
@modal.asgi_app(label="face-restore-gpu")
def web():
    from deploy.server.app import app as fastapi_app
    return fastapi_app


page_image = (modal.Image.debian_slim(python_version="3.11").pip_install("fastapi==0.115.6")
              .add_local_python_source("deploy", ignore=["**/__pycache__/**", "**/*.pyc"]))


@app.function(image=page_image, scaledown_window=300, timeout=60)
@modal.concurrent(max_inputs=100)
@modal.asgi_app(label="face-restore")
def page():
    from deploy.server.page import make_app
    return make_app(modal.Function.from_name("face-restore", "web").get_web_url())


@app.function(gpu=GPU, volumes={MOUNT: vol}, timeout=1800)
def check(backend: str = "pytorch", write_status: bool = False, profile: str = "exact") -> None:
    """Reference check. With --backend tensorrt --write-status it re-records which modes may use TensorRT
    (--profile fast: the fp16 engines and their stricter gate)."""
    from deploy.server import check_reference
    code = check_reference.main(["--bundle", BUNDLE, "--backend", backend, "--engine_root", ENGINES]
                                + (["--profile", profile] if backend == "tensorrt" else [])
                                + (["--write_status"] if write_status else []))
    vol.commit()
    if code != 0:
        raise RuntimeError("deploy check FAILED (see the table above)")


@app.function(gpu=GPU, volumes={MOUNT: vol}, timeout=3 * 3600, memory=49152)
def build_trt(force_export: bool = False) -> dict:
    """ONNX export (only if missing, or force_export) -> TensorRT engines for this GPU type -> reference check with
    the engines; status.json records per mode whether they passed (the web app uses TensorRT only for those)."""
    import json
    import subprocess
    import sys
    import torch
    from deploy.trt.engines import build_all
    summary = {}
    if force_export or not os.path.exists(f"{ONNX_ROOT}/export.json"):
        from deploy.server.pipeline import Restorer
        from deploy.trt.export_onnx import export_all
        r = Restorer(BUNDLE, musiq_fn=lambda x: 0.0, detect_fn=lambda a: None)
        summary["export"] = export_all(r, ONNX_ROOT)
        print(json.dumps(summary["export"], indent=2), flush=True)
        del r
        torch.cuda.empty_cache()
        vol.commit()
    from deploy.trt import profile_engines
    summary["build"] = build_all(ONNX_ROOT, ENGINES, only=profile_engines("exact"))     # fast: see build_fast
    vol.commit()
    proc = subprocess.run([sys.executable, "-m", "deploy.server.check_reference", "--bundle", BUNDLE,
                           "--backend", "tensorrt", "--engine_root", ENGINES, "--write_status"])
    vol.commit()
    summary["check_exit_code"] = proc.returncode
    return json.loads(json.dumps(summary, default=str))


@app.function(gpu="L4", volumes={MOUNT: vol}, timeout=2400, memory=49152)
def build_fast(skip_build: bool = False) -> dict:
    """L4 only. fp16 engines of the "fast" profile (the exact engines and status.json are left alone) -> gate
    (check_reference --profile fast --write_status: every reference face >= 35 dB, no NaN/Inf -> status_fast.json)
    -> fast vs exact on the 10 example faces (report) -> /vol/fast_profile_<gpu>.json."""
    import json
    import subprocess
    import sys
    import torch
    from deploy.trt import profile_engines
    from deploy.trt.engines import build_all
    name = torch.cuda.get_device_name(0)
    if "L4" not in name:
        raise RuntimeError(f"build_fast is for the L4 only; got {name!r}")
    summary = {"gpu": name}
    if not skip_build:
        summary["build"] = build_all(ONNX_ROOT, ENGINES, only=profile_engines("fast"))
        vol.commit()
    proc = subprocess.run([sys.executable, "-m", "deploy.server.check_reference", "--bundle", BUNDLE,
                           "--backend", "tensorrt", "--profile", "fast", "--engine_root", ENGINES, "--write_status"])
    vol.commit()
    summary["gate_exit_code"] = proc.returncode
    tag = name.replace("NVIDIA ", "").replace(" ", "_")
    cmp_out = f"{MOUNT}/fast_vs_exact_{tag}.json"
    if os.path.exists(cmp_out):
        os.remove(cmp_out)
    proc = subprocess.run([sys.executable, "-m", "deploy.server.compare_profiles", "--bundle", BUNDLE,
                           "--engine_root", ENGINES, "--a", "exact", "--b", "fast", "--out", cmp_out])
    summary["compare_exit_code"] = proc.returncode
    try:
        with open(cmp_out) as f:
            c = json.load(f)
        summary["compare"] = {m: {k: v for k, v in d.items() if k != "faces"} for m, d in c["modes"].items()}
    except (OSError, ValueError) as e:        # the comparison is a report; its failure is recorded, not hidden
        summary["compare_error"] = f"{type(e).__name__}: {e}"
    from deploy.trt.engines import read_status
    summary["status_fast"] = read_status(ENGINES, "fast")
    summary["status_exact"] = read_status(ENGINES, "exact")
    with open(f"{MOUNT}/fast_profile_{tag}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    vol.commit()
    return json.loads(json.dumps(summary, default=str))


@app.function(gpu=GPU, volumes={MOUNT: vol}, timeout=1800)
def benchmark(n: int = 30, align: bool = False, backend: str = "pytorch", trt_profile: str = "",
              breakdown: int = 0) -> dict:
    from deploy.server import benchmark as bm
    import torch
    name = torch.cuda.get_device_name(0).replace("NVIDIA ", "").replace(" ", "_")
    out = (f"{MOUNT}/benchmark_{name}_{backend}{'_' + trt_profile if trt_profile else ''}"
           f"{'_align' if align else ''}.json")
    res = bm.main(["--bundle", BUNDLE, "--n", str(n), "--out", out, "--backend", backend, "--engine_root", ENGINES,
                   "--breakdown", str(breakdown)]
                  + (["--trt_profile", trt_profile] if trt_profile else []) + (["--align"] if align else []))
    vol.commit()
    return res
