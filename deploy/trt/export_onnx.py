"""Export the UNets and the VAE to ONNX (fp32, fixed shapes, batch 1) and check each export with ONNX Runtime (CPU)
against PyTorch fp32 on the same input. An export whose output differs by more than MAX_REL is refused.

Called from the Modal function `build_trt` (deploy/modal_app.py); usable on its own with a loaded Restorer.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn

from deploy.trt import N_TOKENS, ONNX

OPSET = 17
MAX_REL = 1e-2          # max|onnx - torch| / max|torch|; a correct fp32 export is ~1e-5
LATENT = (1, 4, 64, 64)
IMAGE = (1, 3, 512, 512)


class UNetWrap(nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, sample, timestep, encoder_hidden_states):
        return self.unet(sample, timestep, encoder_hidden_states=encoder_hidden_states, return_dict=False)[0]


class VAEEncWrap(nn.Module):
    """image in [-1,1] -> moments (mean | logvar), exactly what AutoencoderKL.encode builds its distribution from."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, image):
        return self.vae.quant_conv(self.vae.encoder(image))


class VAEDecWrap(nn.Module):
    """unscaled latent -> image in about [-1,1] (not clamped), = AutoencoderKL.decode(z).sample."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latent):
        return self.vae.decode(latent, return_dict=False)[0]


def merged_faithful_unet(adapter_unet):
    """Plain UNet with the row 6 LoRA merged into its weights (W + scale * B A), fp32, same device.
    adapter_unet: the Restorer's UNet (official merged weights + peft LoRA adapter)."""
    from diffusers import UNet2DConditionModel
    from peft.tuners.lora import LoraLayer
    u = copy.deepcopy(adapter_unet)
    u.enable_adapters()
    n = 0
    for m in u.modules():
        if isinstance(m, LoraLayer):
            m.merge()
            n += 1
    sd = {k.replace(".base_layer", ""): v for k, v in u.state_dict().items() if "lora_" not in k}
    del u
    plain = UNet2DConditionModel.from_config(adapter_unet.config)
    plain.load_state_dict(sd, strict=True)
    return plain.to(next(adapter_unet.parameters()).device).float().eval().requires_grad_(False), n


def _inputs(name: str, device, seed: int = 0) -> dict:
    g = torch.Generator("cpu").manual_seed(seed)
    if name.startswith("unet"):
        return {"sample": torch.randn(LATENT, generator=g).to(device),
                "timestep": torch.tensor([399], dtype=torch.int64, device=device),
                "encoder_hidden_states": (torch.randn((1, N_TOKENS[name], 1024), generator=g) * 0.03).to(device)}
    if name == "vae_enc":
        return {"image": (torch.rand(IMAGE, generator=g) * 2 - 1).to(device)}
    return {"latent": (torch.randn(LATENT, generator=g) * 5).to(device)}


OUTPUT_NAME = {"vae_enc": "moments", "vae_dec": "image", "unet_faithful": "eps", "unet_official": "eps"}


def export_one(module: nn.Module, name: str, onnx_root: str, device) -> dict:
    """Export, consolidate weights into one external-data file, and compare ONNX Runtime (CPU) with PyTorch."""
    import onnx
    import onnxruntime as ort
    final = os.path.join(onnx_root, ONNX[name])
    work = final + ".work"
    shutil.rmtree(os.path.dirname(final), ignore_errors=True)
    os.makedirs(os.path.dirname(work), exist_ok=True)
    feeds = _inputs(name, device)
    t0 = time.time()
    with torch.no_grad():
        ref = module(*feeds.values()).float().cpu().numpy()
        kw = dict(input_names=list(feeds), output_names=[OUTPUT_NAME[name]], opset_version=OPSET,
                  do_constant_folding=True)
        try:        # TorchScript exporter (the default in torch 2.4; newer torch defaults to the dynamo one)
            torch.onnx.export(module, tuple(feeds.values()), work, dynamo=False, **kw)
        except TypeError:
            torch.onnx.export(module, tuple(feeds.values()), work, **kw)
    model = onnx.load(work, load_external_data=True)
    for f in os.listdir(os.path.dirname(work)):          # the exporter may leave one file per weight
        p = os.path.join(os.path.dirname(work), f)
        if p != final:
            os.remove(p)
    onnx.save_model(model, final, save_as_external_data=True, all_tensors_to_one_file=True,
                    location="model.onnx.data", size_threshold=1024)
    del model
    export_s = time.time() - t0
    sess = ort.InferenceSession(final, providers=["CPUExecutionProvider"])
    got = sess.run(None, {k: v.cpu().numpy() for k, v in feeds.items()})[0]
    del sess
    rel = float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-12))
    info = {"name": name, "onnx": ONNX[name], "export_s": round(export_s, 1), "ort_cpu_max_rel_diff": rel,
            "output_shape": list(ref.shape), "passed": rel <= MAX_REL}
    if not info["passed"]:
        raise RuntimeError(f"ONNX export of {name} differs from PyTorch: max rel diff {rel:.2e} > {MAX_REL}")
    return info


def export_all(restorer, onnx_root: str) -> dict:
    """All four ONNX models from a loaded Restorer (its UNet, VAE; official UNet re-read from the bundle)."""
    from diffusers import UNet2DConditionModel
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = restorer.device
    out = {"opset": OPSET, "torch": str(torch.__version__), "models": {}}
    out["models"]["vae_enc"] = export_one(VAEEncWrap(restorer.vae).eval(), "vae_enc", onnx_root, dev)
    out["models"]["vae_dec"] = export_one(VAEDecWrap(restorer.vae).eval(), "vae_dec", onnx_root, dev)
    official = UNet2DConditionModel.from_pretrained(os.path.join(restorer.root, "unet"), torch_dtype=torch.float32)
    official = official.to(dev).eval().requires_grad_(False)
    out["models"]["unet_official"] = export_one(UNetWrap(official), "unet_official", onnx_root, dev)
    del official
    torch.cuda.empty_cache()
    faithful, n_lora = merged_faithful_unet(restorer.unet)
    # merged weights must give the same output as the evaluated (unmerged adapter) UNet
    feeds = _inputs("unet_faithful", dev, seed=1)
    with torch.no_grad():
        restorer.unet.enable_adapters()
        a = restorer.unet(*feeds.values(), return_dict=False)[0]
        b = faithful(*feeds.values(), return_dict=False)[0]
    merge_rel = float((a - b).abs().max() / a.abs().max())
    if merge_rel > 1e-3:
        raise RuntimeError(f"merged faithful UNet differs from the adapter UNet: max rel diff {merge_rel:.2e}")
    out["models"]["unet_faithful"] = export_one(UNetWrap(faithful), "unet_faithful", onnx_root, dev)
    out["models"]["unet_faithful"].update({"lora_layers_merged": n_lora, "merge_max_rel_diff": merge_rel})
    del faithful
    torch.cuda.empty_cache()
    with open(os.path.join(onnx_root, "export.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out
