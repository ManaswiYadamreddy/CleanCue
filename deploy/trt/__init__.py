"""ONNX export and TensorRT engines for the two deployed modes.

Each mode keeps the precision it was evaluated with:
  faithful   VAE encoder fp32, UNet (row 6 LoRA merged in) bf16, VAE decoder bf16   (= bf16 autocast in training/eval)
  realistic  VAE encoder fp32, UNet (official) fp32, VAE decoder fp32                 (= official OSDFace, fp32)
TF32 is off in every engine (it was off in the evaluation). The codebook lookup, prompt, x0 formula (float64), VAE
sampling, MUSIQ and face detection stay in PyTorch.

An engine only runs on the GPU type (compute capability) and TensorRT version it was built with, so engines live in
{ENGINE_ROOT}/{gpu_tag()}/ and a mode uses TensorRT only if status.json there says its reference check passed.

Two engine profiles:
  exact  the precisions above (= the evaluated models); check: >= 30 dB vs the saved research outputs -> status.json
  fast   every engine of a mode in fp16 (TF32 still off); a speed/accuracy trade-off, used only if its stricter gate
         passed: every reference face >= FAST_GATE_DB vs the saved research outputs and no NaN/Inf -> status_fast.json
backend=auto picks per mode: fast if status_fast.json says it passed, else exact if status.json says so, else PyTorch.
"""
from __future__ import annotations

ONNX = {                       # name -> path under the ONNX folder (shared by every GPU type)
    "vae_enc": "vae_enc/model.onnx",
    "vae_dec": "vae_dec/model.onnx",
    "unet_faithful": "unet_faithful/model.onnx",
    "unet_official": "unet_official/model.onnx",
}
# engine file -> (onnx name, precision)
ENGINES = {
    "vae_enc_fp32": ("vae_enc", "fp32"),
    "vae_dec_bf16": ("vae_dec", "bf16"),
    "vae_dec_fp32": ("vae_dec", "fp32"),
    "unet_faithful_bf16": ("unet_faithful", "bf16"),
    "unet_official_fp32": ("unet_official", "fp32"),
    "vae_enc_fp16": ("vae_enc", "fp16"),
    "vae_dec_fp16": ("vae_dec", "fp16"),
    "unet_faithful_fp16": ("unet_faithful", "fp16"),
    "unet_official_fp16": ("unet_official", "fp16"),
}
# mode -> component -> engine file
MODE_ENGINES = {
    "faithful": {"vae_enc": "vae_enc_fp32", "unet": "unet_faithful_bf16", "vae_dec": "vae_dec_bf16"},
    "realistic": {"vae_enc": "vae_enc_fp32", "unet": "unet_official_fp32", "vae_dec": "vae_dec_fp32"},
}
PROFILES = {
    "exact": MODE_ENGINES,
    "fast": {
        "faithful": {"vae_enc": "vae_enc_fp16", "unet": "unet_faithful_fp16", "vae_dec": "vae_dec_fp16"},
        "realistic": {"vae_enc": "vae_enc_fp16", "unet": "unet_official_fp16", "vae_dec": "vae_dec_fp16"},
    },
}
# label shown in /health and the page: the precision of the UNet engine of that mode/profile
PRECISION = {p: {m: ENGINES[e["unet"]][1] for m, e in modes.items()} for p, modes in PROFILES.items()}
AUTO_ORDER = ("fast", "exact")          # backend=auto: first profile whose status says the mode passed
FAST_GATE_DB = 35.0                     # fast profile gate (stricter than the 30 dB deploy check)
N_TOKENS = {"unet_faithful": 256, "unet_official": 77}
STATUS = "status.json"
STATUS_FILES = {"exact": STATUS, "fast": "status_fast.json"}


def profile_engines(profile: str) -> list[str]:
    """Engine files a profile uses (any mode)."""
    return sorted({e for modes in PROFILES[profile].values() for e in modes.values()})


def profiles_using(engines) -> list[str]:
    """Profiles that use any of these engine files (their check results go stale when the engines are rebuilt)."""
    engines = set(engines)
    return [p for p in PROFILES if engines & set(profile_engines(p))]


def select_profiles(status_by_profile: dict, modes, order=AUTO_ORDER) -> dict:
    """backend=auto: mode -> first profile in `order` whose status says that mode passed (modes absent = PyTorch)."""
    out = {}
    for m in modes:
        for p in order:
            if (status_by_profile.get(p) or {}).get(m, {}).get("passed") is True:
                out[m] = p
                break
    return out


def gpu_tag() -> str:
    """e.g. sm89_trt10.3.0 (L4) or sm86_trt10.3.0 (A10G)."""
    import tensorrt
    import torch
    major, minor = torch.cuda.get_device_capability()
    return f"sm{major}{minor}_trt{tensorrt.__version__}"
