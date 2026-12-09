"""Build TensorRT engines from the ONNX files, and run them on torch CUDA tensors."""
from __future__ import annotations

import json
import os
import time

import torch

from deploy.trt import ENGINES, ONNX, STATUS_FILES, gpu_tag, profiles_using


def build_engine(onnx_path: str, engine_path: str, precision: str, workspace_gb: int = 8) -> dict:
    """Fixed-shape engine. precision: fp32 | bf16 | fp16 (TensorRT may keep some layers in fp32). TF32 off.
    Engine inputs/outputs stay fp32 (as in the ONNX file); bf16/fp16 only allow those types inside."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed for {onnx_path}: {errs[:5]}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    if precision == "bf16":
        config.set_flag(trt.BuilderFlag.BF16)
    elif precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision != "fp32":
        raise ValueError(f"precision must be fp32, bf16 or fp16, got {precision!r}")
    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path} ({precision})")
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    tmp = engine_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(plan)
    os.replace(tmp, engine_path)
    return {"precision": precision, "build_s": round(time.time() - t0, 1), "bytes": os.path.getsize(engine_path)}


def guard_build_dir(out_dir: str, gpu_name: str) -> dict | None:
    """Refuse to build into a folder whose engines were built on another GPU model (two models of one compute
    capability, e.g. A10G and A10, share a folder tag). Returns the existing build.json (or None)."""
    p = os.path.join(out_dir, "build.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        old = json.load(f)
    if old.get("gpu") != gpu_name:
        raise RuntimeError(f"{out_dir} holds engines built on {old.get('gpu')!r}; this GPU is {gpu_name!r}. "
                           f"Refusing to build here (engines are only valid on the GPU model they were built on).")
    return old


def merge_build_record(old: dict | None, tag: str, gpu_name: str, built: dict) -> dict:
    """build.json after building some engines: earlier entries are kept, rebuilt ones replaced."""
    rec = {"gpu_tag": tag, "gpu": gpu_name, "engines": dict((old or {}).get("engines", {}))}
    rec["engines"].update(built)
    return rec


def drop_stale_status(out_dir: str, rebuilt) -> list[str]:
    """Delete the status file of every profile that uses a rebuilt engine (its check no longer applies); the other
    profiles' status files are kept. Returns the removed file names."""
    removed = []
    for prof in profiles_using(rebuilt):
        p = os.path.join(out_dir, STATUS_FILES[prof])
        if os.path.exists(p):
            os.remove(p)
            removed.append(STATUS_FILES[prof])
    return removed


def build_all(onnx_root: str, engine_root: str, only=None) -> dict:
    """Build the engines (all, or just the names in `only`) for this GPU type into {engine_root}/{gpu_tag()}/."""
    names = list(ENGINES) if only is None else list(only)
    unknown = [n for n in names if n not in ENGINES]
    if unknown:
        raise ValueError(f"unknown engines {unknown}; known: {list(ENGINES)}")
    tag, gpu_name = gpu_tag(), torch.cuda.get_device_name(0)
    out_dir = os.path.join(engine_root, tag)
    os.makedirs(out_dir, exist_ok=True)
    old = guard_build_dir(out_dir, gpu_name)
    removed = drop_stale_status(out_dir, names)      # before building: a half-built set must never look checked
    built = {}
    for eng in names:
        onnx_name, precision = ENGINES[eng]
        print(f"building {eng} ({precision}) ...", flush=True)
        built[eng] = build_engine(os.path.join(onnx_root, ONNX[onnx_name]), os.path.join(out_dir, f"{eng}.plan"),
                                  precision)
        print(f"  {built[eng]}", flush=True)
    res = merge_build_record(old, tag, gpu_name, built)
    tmp = os.path.join(out_dir, "build.json.tmp")
    with open(tmp, "w") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, os.path.join(out_dir, "build.json"))
    return {**res, "built_now": sorted(built), "status_removed": removed}


_TORCH_DTYPE = None


def _dtype(trt_dtype):
    import tensorrt as trt
    global _TORCH_DTYPE
    if _TORCH_DTYPE is None:
        _TORCH_DTYPE = {trt.float32: torch.float32, trt.float16: torch.float16, trt.bfloat16: torch.bfloat16,
                        trt.int32: torch.int32, trt.int64: torch.int64, trt.bool: torch.bool}
    return _TORCH_DTYPE[trt_dtype]


class TRTModule:
    """Runs one engine on the current CUDA stream. Inputs/outputs are torch tensors (fixed shapes)."""

    def __init__(self, engine_path: str, device):
        import tensorrt as trt
        self.device = torch.device(device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not load engine {engine_path} (built for another GPU or TensorRT version?)")
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(self.device)
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dtypes = {n: _dtype(self.engine.get_tensor_dtype(n)) for n in names}
        self.shapes = {n: tuple(self.engine.get_tensor_shape(n)) for n in names}

    def __call__(self, **feeds) -> dict[str, torch.Tensor]:
        keep = []
        for n in self.inputs:
            t = feeds[n].to(self.device, self.dtypes[n]).contiguous()
            if tuple(t.shape) != self.shapes[n]:
                raise ValueError(f"{n}: shape {tuple(t.shape)} != engine shape {self.shapes[n]}")
            keep.append(t)
            self.ctx.set_tensor_address(n, t.data_ptr())
        outs = {n: torch.empty(self.shapes[n], dtype=self.dtypes[n], device=self.device) for n in self.outputs}
        for n, t in outs.items():
            self.ctx.set_tensor_address(n, t.data_ptr())
        # TensorRT adds extra syncs on the legacy default stream, so run on a side stream ordered with the caller's.
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        cur.wait_stream(self.stream)
        for t in keep + list(outs.values()):
            t.record_stream(self.stream)
        return outs


def built_on(engine_root: str) -> str | None:
    """GPU name the engines in this folder were built on (from build.json), or None."""
    p = os.path.join(engine_root, gpu_tag(), "build.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f).get("gpu")


def check_same_gpu(engine_root: str, device=0) -> None:
    """Engines are only valid on the exact GPU model they were built on. Two GPUs of one compute capability
    (e.g. A10G and A10) share a folder tag, but a plan from one can hang or fail on the other."""
    have, built = torch.cuda.get_device_name(device), built_on(engine_root)
    if built != have:
        raise RuntimeError(f"engines in {gpu_tag()} were built on {built!r}, this GPU is {have!r}")


def status_path(engine_root: str, profile: str = "exact", tag: str | None = None) -> str:
    return os.path.join(engine_root, tag or gpu_tag(), STATUS_FILES[profile])


def read_status(engine_root: str, profile: str = "exact", tag: str | None = None) -> dict:
    p = status_path(engine_root, profile, tag)
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def write_status(engine_root: str, per_mode: dict, profile: str = "exact", tag: str | None = None) -> str:
    p = status_path(engine_root, profile, tag)
    with open(p, "w") as f:
        json.dump(per_mode, f, indent=2)
    return p
