"""Restore one face with the bundle. The two modes are the two configurations that were evaluated, unchanged:

  faithful   row 6 (our LoRA fine-tune with the 3D face-shape loss, lambda 0.3, seed 0, step 10000):
             VAE latent = mean, prompt = all 256 LQ codes -> our projection + positions, one UNet step at t=399
             with our LoRA active, bf16 autocast around UNet/VAE decode (as in training and in hqprompt/infer.py).
  realistic  official OSDFace (hqprompt/infer_official.py): official 77-code prompt, VAE latent = sample (seeded),
             fp32, one UNet step at t chosen per image by the timestep rule (input MUSIQ > edge -> t=299, else 399).

The UNet holds the official OSDFace weights; our LoRA is a peft adapter on top. faithful runs with the adapter
enabled (exactly the evaluated, unmerged setup), realistic with it disabled (exactly the official merged UNet).
Every numeric step calls the same hqprompt functions the evaluation used.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms import ToPILImage

from deploy.server import bundle as B
from deploy.server import faces
from hqprompt import osdface
from hqprompt.prompt import PromptEncoder
from hqprompt.vre import LQ_INPUT_MODE, VQBranch, VREConfig, nearest_codes, official_prompt_indices, prepare_input

log = logging.getLogger(__name__)


@dataclass
class Result:
    face_in: Image.Image                  # the 512x512 face the model saw
    face_out: Image.Image                 # the restored 512x512 face
    photo_out: Image.Image | None         # the whole photo with the restored face pasted back (align=True only)
    info: dict = field(default_factory=dict)


def choose_t(rule: dict, musiq: float) -> int:
    """Same as hqprompt/transfer_t.choose_t: bin = searchsorted(edges, musiq, side='right'); t = t_per_bin[bin]."""
    b = int(np.searchsorted(np.asarray(rule["edges"], dtype=np.float64), float(musiq), side="right"))
    return int(rule["t_per_bin"][b])


def pil_to_01(img: Image.Image, size: int = faces.FACE_SIZE) -> torch.Tensor:
    """PIL -> (3,size,size) float in [0,1], exactly like hqprompt.data.load_image_01(resize='official')."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0
    h, w = x.shape[1:]
    if (h, w) != (size, size):
        if h != w:
            raise ValueError(f"a cropped face must be square, got {w}x{h}; turn on face alignment instead")
        x = F.interpolate(x[None], size=(size, size), mode="bilinear", align_corners=True)[0]
    return x


def _read_json(root: str, rel: str) -> dict:
    with open(os.path.join(root, rel)) as f:
        return json.load(f)


def _split(tensors: dict, prefix: str) -> dict:
    return {k[len(prefix) + 1:]: v for k, v in tensors.items() if k.startswith(prefix + ".")}


class Restorer:
    def __init__(self, bundle_dir: str, device: str | None = None, musiq_fn=None, detect_fn=None,
                 verify_hashes: bool = False, backend: str = "pytorch", engine_root: str | None = None,
                 trt_modes=None, trt_profile: str | None = None):
        """musiq_fn(img01 (1,3,H,W) on device) -> float and detect_fn(uint8 HxWx3) -> landmarks are built from the
        bundle when not given (tests pass stubs). verify_hashes re-hashes every file (~1 min for 4 GB).
        backend: pytorch | tensorrt (all trt_modes, default both, on TensorRT; fails if engines are missing) |
        auto (TensorRT only for modes whose reference check passed on this GPU type, see deploy/trt/__init__.py).
        trt_profile: exact | fast | None. tensorrt: None = exact. auto: None = per mode fast if its gate passed, else
        exact if its check passed, else PyTorch; a named profile = only that profile's status is considered."""
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from peft import LoraConfig
        from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

        t0 = time.time()
        self.root = bundle_dir
        problems = B.verify_manifest(bundle_dir, check_hash=verify_hashes)
        if problems:
            raise RuntimeError(f"bundle {bundle_dir} is incomplete or changed: {problems[:10]}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fcfg = _read_json(bundle_dir, B.FAITHFUL_CONFIG)
        self.rcfg = _read_json(bundle_dir, B.REALISTIC_CONFIG)
        self.rule = _read_json(bundle_dir, B.RULE)

        # UNet (official OSDFace, merged) + our LoRA as an adapter
        unet = UNet2DConditionModel.from_pretrained(os.path.join(bundle_dir, B.UNET_DIR), torch_dtype=torch.float32)
        unet.add_adapter(LoraConfig(r=self.fcfg["lora_rank"], lora_alpha=self.fcfg["lora_alpha"], lora_dropout=0.0,
                                    init_lora_weights=True, target_modules=self.fcfg["lora_targets"]))
        trainable = load_file(os.path.join(bundle_dir, B.FAITHFUL_TRAINABLE))
        lora_sd, prompt_sd = _split(trainable, "lora"), _split(trainable, "prompt")
        if len(lora_sd) + len(prompt_sd) != len(trainable):
            raise KeyError("faithful/trainable.safetensors has keys other than lora.* and prompt.*")
        expected = set(get_peft_model_state_dict(unet))
        if set(lora_sd) != expected:
            raise KeyError(f"LoRA keys differ: missing {sorted(expected - set(lora_sd))[:3]}, "
                           f"unexpected {sorted(set(lora_sd) - expected)[:3]}")
        set_peft_model_state_dict(unet, lora_sd)
        back = get_peft_model_state_dict(unet)
        bad = [k for k in lora_sd if not torch.equal(back[k], lora_sd[k].to(back[k].dtype))]
        if bad:
            raise RuntimeError(f"LoRA load did not round-trip for {len(bad)} tensors")
        self.unet = unet.requires_grad_(False).eval().to(self.device)

        self.vae = AutoencoderKL.from_pretrained(os.path.join(bundle_dir, B.VAE_DIR), torch_dtype=torch.float32)
        assert abs(self.vae.config.scaling_factor - osdface.SCALING_FACTOR) < 1e-9
        self.vae = self.vae.requires_grad_(False).eval().to(self.device)
        sch = DDIMScheduler.from_pretrained(bundle_dir, subfolder=B.SCHEDULER_DIR)
        assert sch.config.prediction_type == "epsilon" and sch.config.num_train_timesteps == 1000
        self.alphas = sch.alphas_cumprod.clone().to(self.device)

        # codebook encoder (LQ branch)
        vcfg = _read_json(bundle_dir, B.VQ_CONFIG)
        vq = VQBranch(VREConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in vcfg.items()}))
        vq.load_state_dict(load_file(os.path.join(bundle_dir, B.VQ_WEIGHTS)), strict=True)
        self.vq = vq.float().requires_grad_(False).eval().to(self.device)
        codebook = self.vq.codebook.detach().float().cpu()

        # prompt encoders
        ec = load_file(os.path.join(bundle_dir, B.OFFICIAL_PROMPT))
        pe = PromptEncoder(self.fcfg["prompt"], codebook, ec, trainable=True,
                           token_gain=self.fcfg.get("token_gain"), token_norm=bool(self.fcfg.get("token_norm")))
        pe.load_trainable_state_dict(prompt_sd, strict=True)
        self.pe_faithful = pe.requires_grad_(False).eval().to(self.device)
        self.pe_official = PromptEncoder("official", codebook, ec).requires_grad_(False).eval().to(self.device)

        self.amp_faithful = (torch.bfloat16 if self.fcfg["amp"] == "bf16" and self.device.type == "cuda" else None)
        if self.amp_faithful is not None and torch.cuda.get_device_capability(self.device)[0] < 8:
            log.warning("GPU has no bf16 (needs Ampere or newer); faithful mode runs in fp32")
            self.amp_faithful = None
        self._musiq_fn, self._detect_fn = musiq_fn, detect_fn
        self._lock = threading.Lock()
        self._to_pil = ToPILImage()
        self.trt_profiles = {}                # mode -> TensorRT profile (exact | fast), only for modes on TensorRT
        self.trt = self._load_engines(backend, engine_root, trt_modes, trt_profile)
        self.backends = {m: ("tensorrt" if m in self.trt else "pytorch") for m in B.MODES}
        self.precisions = {m: self._precision(m) for m in B.MODES}
        self.load_seconds = round(time.time() - t0, 1)
        log.info("bundle loaded in %.1f s on %s; backends %s", self.load_seconds, self.device, self.backends)

    def _precision(self, mode: str) -> str:
        """Precision label of the mode's UNet as it runs here (fp32 | bf16 | fp16)."""
        if mode in self.trt_profiles:
            from deploy.trt import PRECISION
            return PRECISION[self.trt_profiles[mode]][mode]
        if mode == "faithful":
            return "bf16" if self.amp_faithful else "fp32"
        return "fp32"

    def _load_engines(self, backend: str, engine_root: str | None, trt_modes, trt_profile: str | None) -> dict:
        if backend == "pytorch":
            return {}
        if backend not in ("tensorrt", "auto"):
            raise ValueError(f"backend must be pytorch, tensorrt or auto, got {backend!r}")
        from deploy.trt import PROFILES
        if trt_profile is not None and trt_profile not in PROFILES:
            raise ValueError(f"trt_profile must be one of {list(PROFILES)} or None, got {trt_profile!r}")
        try:
            from deploy.trt import gpu_tag, select_profiles
            from deploy.trt.engines import TRTModule, check_same_gpu, read_status
            if self.device.type != "cuda" or not engine_root:
                raise RuntimeError("TensorRT needs a CUDA device and an engine folder")
            check_same_gpu(engine_root, self.device)
            if backend == "tensorrt":
                chosen = {m: trt_profile or "exact" for m in (trt_modes or B.MODES)}
            else:
                order = (trt_profile,) if trt_profile else None
                status = {p: read_status(engine_root, p) for p in (order or PROFILES)}
                chosen = select_profiles(status, B.MODES, **({"order": order} if order else {}))
            cache, out = {}, {}
            for m, prof in chosen.items():
                out[m] = {}
                for comp, eng in PROFILES[prof][m].items():
                    if eng not in cache:
                        cache[eng] = TRTModule(os.path.join(engine_root, gpu_tag(), f"{eng}.plan"), self.device)
                    out[m][comp] = cache[eng]
            self.trt_profiles = dict(chosen)
            return out
        except Exception:
            if backend == "tensorrt":
                raise
            log.exception("TensorRT not used (backend=auto)")
            self.trt_profiles = {}
            return {}

    # ------------------------------------------------------------------ lazy helpers (real weights from the bundle)
    def musiq(self, img01: torch.Tensor) -> float:
        if self._musiq_fn is None:
            import pyiqa
            m = pyiqa.create_metric("musiq", device=self.device, as_loss=False,
                                    pretrained_model_path=os.path.join(self.root, B.MUSIQ_WEIGHTS))
            m.eval()
            self._musiq_fn = lambda x: float(m(x.clamp(0, 1).float()).reshape(-1)[0])
        with torch.no_grad():
            return self._musiq_fn(img01)

    def detect(self, arr: np.ndarray):
        if self._detect_fn is None:
            os.environ["TORCH_HOME"] = os.path.join(self.root, B.TORCH_HOME)   # weights are in the bundle
            import face_alignment
            fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=str(self.device),
                                              flip_input=False, compile=False)
            self._detect_fn = fa.get_landmarks_from_image
        return self._detect_fn(arr)

    # ------------------------------------------------------------------ the two evaluated configurations
    def _codes(self, lq01: torch.Tensor):
        return nearest_codes(self.vq.encode_features(prepare_input(lq01, LQ_INPUT_MODE)), self.vq.codebook)

    # The three model calls, on PyTorch (exactly hqprompt.osdface) or on this mode's TensorRT engines.
    def _encode(self, mode: str, x_pm1, latent: str, generator=None):
        e = self.trt.get(mode)
        if e is None:
            return osdface.vae_encode(self.vae, x_pm1, latent, generator=generator)
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        dist = DiagonalGaussianDistribution(e["vae_enc"](image=x_pm1)["moments"].float())
        lat = dist.mean if latent == "mean" else dist.sample(generator)
        return lat.float() * self.vae.config.scaling_factor

    def _step(self, mode: str, lat, prompt, t: int, amp_dtype):
        e = self.trt.get(mode)
        if e is None:
            return osdface.one_step(self.unet, lat, prompt, self.alphas, t=t, amp_dtype=amp_dtype)
        ts = torch.full((lat.shape[0],), t, device=lat.device, dtype=torch.long)
        eps = e["unet"](sample=lat, timestep=ts, encoder_hidden_states=prompt)["eps"]
        return osdface.get_x0_from_noise(lat, eps.float(), self.alphas, t)

    def _decode(self, mode: str, x0, amp_dtype):
        e = self.trt.get(mode)
        if e is None:
            return osdface.vae_decode(self.vae, x0, amp_dtype=amp_dtype, clamp=True)
        return e["vae_dec"](latent=x0 / self.vae.config.scaling_factor)["image"].float().clamp(-1, 1)

    @torch.no_grad()
    def run_faithful(self, lq01: torch.Tensor) -> tuple[torch.Tensor, dict]:
        t = int(self.fcfg["timestep"])
        lat = self._encode("faithful", lq01 * 2 - 1, "mean")
        idx = self._codes(lq01)[0]
        prompt = self.pe_faithful(idx)
        self.unet.enable_adapters()
        x0 = self._step("faithful", lat, prompt, t, self.amp_faithful)
        out = self._decode("faithful", x0, self.amp_faithful) * 0.5 + 0.5
        return out, {"timestep": t, "dtype": self.precisions["faithful"], "precision": self.precisions["faithful"],
                     "backend": self.backends["faithful"], "trt_profile": self.trt_profiles.get("faithful")}

    @torch.no_grad()
    def run_realistic(self, lq01: torch.Tensor, timestep: int | None = None, seed: int | None = None):
        info = {}
        if timestep is None:
            info["input_musiq"] = round(self.musiq(lq01), 3)
            timestep = choose_t(self.rule, info["input_musiq"])
        info["timestep"] = int(timestep)
        idx, dmin = self._codes(lq01)
        prompt = self.pe_official(official_prompt_indices(idx, dmin))
        seed = int(self.rcfg["seed"] if seed is None else seed)
        gen = torch.Generator(self.device).manual_seed(seed)
        lat = self._encode("realistic", lq01 * 2 - 1, self.rcfg["vae_latent"], generator=gen)
        self.unet.disable_adapters()
        try:
            x0 = self._step("realistic", lat, prompt, int(timestep), None)
            out = self._decode("realistic", x0, None) * 0.5 + 0.5
        finally:
            self.unet.enable_adapters()
        info.update({"dtype": self.precisions["realistic"], "precision": self.precisions["realistic"], "seed": seed,
                     "backend": self.backends["realistic"], "trt_profile": self.trt_profiles.get("realistic")})
        return out, info

    # ------------------------------------------------------------------ public entry point
    def restore(self, img: Image.Image, mode: str = "faithful", align: bool = True, timestep: int | None = None,
                seed: int | None = None) -> Result:
        """img: any photo with a face (align=True) or an already cropped square face (align=False).
        timestep/seed: realistic mode only; None = the rule / the evaluated seed."""
        if mode not in B.MODES:
            raise ValueError(f"mode must be one of {B.MODES}, got {mode!r}")
        if mode == "faithful" and timestep is not None:
            raise ValueError("faithful mode runs at the trained timestep only")
        with self._lock:      # one request at a time on the GPU (the adapter switch is model state)
            times, t0 = {}, time.time()
            photo, quad = None, None
            if align:
                face, quad, photo = faces.align(img, self.detect)
            else:
                face = img.convert("RGB")
            times["align_ms"] = round((time.time() - t0) * 1000, 1)
            lq01 = pil_to_01(face)[None].to(self.device)
            t1 = time.time()
            out, info = (self.run_faithful(lq01) if mode == "faithful"
                         else self.run_realistic(lq01, timestep=timestep, seed=seed))
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            times["model_ms"] = round((time.time() - t1) * 1000, 1)
            info["finite"] = bool(torch.isfinite(out).all())        # NaN/Inf would be hidden by the uint8 image
            face_out = self._to_pil(out[0].clamp(0, 1).cpu())     # same conversion as the evaluation
            photo_out = faces.paste_back(photo, face_out, quad) if align else None
            times["total_ms"] = round((time.time() - t0) * 1000, 1)
        face_in = self._to_pil(lq01[0].cpu())
        gpu = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None
        return Result(face_in, face_out, photo_out, {"mode": mode, "align": align, "gpu": gpu, **info, **times})
