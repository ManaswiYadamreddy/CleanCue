"""Proposal 2 (plan.md step 6): D3DFR 3D facial-structure loss.

A frozen Deep3DFaceRecon_pytorch (D3DFR) coefficient regressor (ResNet-50 -> 257 BFM coefficients) is run on
224x224 crops of the restored image and of the ground truth. The loss is

    structure = mean_b [ (1 - cos(id_out, id_gt)) + (1 - cos(exp_out, exp_gt)) ]

with id = coefficients[:, 0:80] (BFM shape/identity) and exp = coefficients[:, 80:144] (expression). One
fixed distance, 1 - cosine, as the plan says. Texture, pose, lighting and translation are not compared.
The loss is differentiable w.r.t. the restored image only: the GT branch runs under no_grad, and the
regressor is frozen in eval mode (BatchNorm uses running stats) and always runs in fp32 with autocast off,
like the ArcFace ID loss in losses.py.

Crop / alignment (deviation from the plan, documented in docs/code_plan.md section 8):
The plan asks to align both images with the GT 5-point transform. Our training and val images are
FFHQ-aligned 512x512 crops, i.e. every GT was already warped onto the same 5-point FFHQ template. So we
compute ONE crop from that template (facexlib's 512 FFHQ template, the same one GFPGAN/CodeFormer use) with
D3DFR's own `align_img` math (POS fit to the BFM 5-point template, rescale_factor 102, target 224) and apply
it to both images. This keeps the property the plan cares about: output and GT go through the identical
transform, so drift of the output is not hidden. For FFHQ-512 the crop is: bicubic resize 512 -> 258, then
x in [17, 241), y in [36, 260) (2 zero rows at the bottom, as PIL's crop pads). The transform is the same
for every image, so there is no per-image landmark detection and nothing to cache. GT coefficients are
recomputed every step (one ResNet-50 forward under no_grad, cheap). `python -m hqprompt.structure_loss
--check` measures how far this fixed crop is from a per-image (FAN-detected) D3DFR crop on real GT images.

Files: only the regressor `epoch_20.pth` is needed. The Basel Face Model (01_MorphableModel.mat, license
request) is only needed to render meshes, which this loss does not do. The 5-point 3D template is
hard-coded below (from BFM/similarity_Lm3D_all.mat, which ships in the public Deep3DFaceRecon_pytorch repo);
`--check` compares it with the file if the file is present.

Prior work: LAFR (arXiv 2505.23462) already uses a D3DFR structure loss for one-step restoration; the loss
itself is not claimed as new.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hqprompt.paths import Paths, add_path_args, assert_writable, file_fingerprint, paths_from_args, safe_torch_load

log = logging.getLogger(__name__)

# 257 coefficients in the order of ReconNetWrapper.final_layers (Deep3DFaceRecon_pytorch models/networks.py)
COEFF_SIZES = {"id": 80, "exp": 64, "tex": 80, "angle": 3, "gamma": 27, "xy": 2, "z": 1}
N_COEFFS = sum(COEFF_SIZES.values())
_OFF = np.cumsum([0] + list(COEFF_SIZES.values()))
COEFF_SLICES = {k: slice(int(_OFF[i]), int(_OFF[i + 1])) for i, k in enumerate(COEFF_SIZES)}

# sha256 of the files we checked (the HF mirror of the official epoch_20.pth, used by SadTalker; and the repo .mat)
D3DFR_CKPT_SHA256 = "6d17a6b23457b521801baae583cb6a58f7238fe6721fc3d65d76407460e9149b"
D3DFR_CKPT_SIZE = 288860037
LM3D_SHA256 = "53b83ce6e35c50ddc3e97603650cef4970320c157e75c241c844f29c1dcba65a"

# D3DFR load_lm3d(): 5 points (left eye, right eye, nose, left mouth, right mouth) from the 68x3 template
LM3D_5P = np.array([[-0.31148657, 0.29036078, 0.13377953],
                    [0.30979887, 0.28972036, 0.13179526],
                    [0.0032534988, -0.046179324, 0.55244243],
                    [-0.25216928, -0.38133916, 0.22405732],
                    [0.2484662, -0.38128236, 0.22235769]], dtype=np.float32)

# facexlib FaceRestoreHelper template for 512x512 FFHQ-aligned faces (x, y; y down). Same point order.
FFHQ512_LM5 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                        [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float64)

TARGET_SIZE, RESCALE_FACTOR = 224, 102.0


# --------------------------------------------------------------------------- alignment (port of D3DFR util/preprocess.py)
def lm3d_5p_from_68(lm68: np.ndarray) -> np.ndarray:
    """D3DFR load_lm3d: 68x3 template -> 5x3."""
    i = np.array([31, 37, 40, 43, 46, 49, 55]) - 1
    lm = np.stack([lm68[i[0]], lm68[i[[1, 2]]].mean(0), lm68[i[[3, 4]]].mean(0), lm68[i[5]], lm68[i[6]]], axis=0)
    return lm[[1, 2, 0, 3, 4]]


def lm5_from_68(lm68: np.ndarray) -> np.ndarray:
    """D3DFR extract_5p: 68x2 image landmarks -> 5x2 (left eye, right eye, nose, left mouth, right mouth)."""
    i = np.array([31, 37, 40, 43, 46, 49, 55]) - 1
    lm = np.stack([lm68[i[0]], lm68[i[[1, 2]]].mean(0), lm68[i[[3, 4]]].mean(0), lm68[i[5]], lm68[i[6]]], axis=0)
    return lm[[1, 2, 0, 3, 4]]


def _pos(xp: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """D3DFR POS: least-squares scaled orthographic fit of 2-D points xp (2,n) to 3-D points x (3,n)."""
    n = xp.shape[1]
    A = np.zeros([2 * n, 8])
    A[0:2 * n - 1:2, 0:3] = x.T
    A[0:2 * n - 1:2, 3] = 1
    A[1:2 * n:2, 4:7] = x.T
    A[1:2 * n:2, 7] = 1
    b = np.reshape(xp.T, [2 * n, 1])
    k = np.linalg.lstsq(A, b, rcond=None)[0]
    s = (np.linalg.norm(k[0:3]) + np.linalg.norm(k[4:7])) / 2
    return np.array([k[3, 0], k[7, 0]]), float(s)


@dataclass(frozen=True)
class CropParams:
    """resize (in_h, in_w) -> (resize_h, resize_w) with bicubic, then take [up:up+size, left:left+size]
    (zero-padded outside), exactly like D3DFR resize_n_crop_img."""
    in_h: int
    in_w: int
    resize_h: int
    resize_w: int
    left: int
    up: int
    size: int = TARGET_SIZE


def crop_params(lm5_xy: np.ndarray, h0: int, w0: int, lm3d_5p: np.ndarray = LM3D_5P,
                target_size: int = TARGET_SIZE, rescale_factor: float = RESCALE_FACTOR) -> CropParams:
    """D3DFR align_img for 5 image landmarks (x, y with y pointing down, as detectors return them)."""
    lm = np.asarray(lm5_xy, dtype=np.float64).copy()
    assert lm.shape == (5, 2), lm.shape
    lm[:, 1] = h0 - 1 - lm[:, 1]                       # D3DFR flips y before POS (test.py)
    t, s = _pos(lm.T, np.asarray(lm3d_5p, dtype=np.float64).T)
    s = rescale_factor / s
    w, h = int(np.int32(w0 * s)), int(np.int32(h0 * s))
    left = int(np.int32(w / 2 - target_size / 2 + float((t[0] - w0 / 2) * s)))
    up = int(np.int32(h / 2 - target_size / 2 + float((h0 / 2 - t[1]) * s)))
    return CropParams(h0, w0, h, w, left, up, target_size)


FFHQ512_CROP = crop_params(FFHQ512_LM5, 512, 512)


def apply_crop(img01: torch.Tensor, cp: CropParams) -> torch.Tensor:
    """Differentiable resize + crop. img01: (B,3,H,W) in [0,1] -> (B,3,size,size) in [0,1].
    Bicubic with antialias (matches PIL's BICUBIC resize), clamped to [0,1] like PIL's uint8 output."""
    B, C, H, W = img01.shape
    if (H, W) != (cp.in_h, cp.in_w):
        raise ValueError(f"crop was computed for {(cp.in_h, cp.in_w)} images, got {(H, W)}")
    x = F.interpolate(img01, size=(cp.resize_h, cp.resize_w), mode="bicubic", align_corners=False,
                      antialias=True).clamp(0, 1)
    pad_l, pad_t = max(0, -cp.left), max(0, -cp.up)
    pad_r, pad_b = max(0, cp.left + cp.size - cp.resize_w), max(0, cp.up + cp.size - cp.resize_h)
    if pad_l or pad_t or pad_r or pad_b:
        x = F.pad(x, (pad_l, pad_r, pad_t, pad_b))
    l, u = cp.left + pad_l, cp.up + pad_t
    return x[:, :, u:u + cp.size, l:l + cp.size]


# --------------------------------------------------------------------------- regressor
class D3DFRRegressor(nn.Module):
    """ReconNetWrapper without the BFM: backbone -> (B, feat_dim) pooled features -> 7 1x1-conv heads -> 257.
    Parameter names match Deep3DFaceRecon_pytorch's 'net_recon' state dict (backbone.*, final_layers.*)."""

    def __init__(self, backbone: nn.Module, feat_dim: int):
        super().__init__()
        self.backbone = backbone
        self.final_layers = nn.ModuleList([nn.Conv2d(feat_dim, n, 1, bias=True) for n in COEFF_SIZES.values()])

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        """x01: (B,3,224,224) RGB in [0,1] (D3DFR does no mean/std normalization)."""
        f = self.backbone(x01).reshape(x01.shape[0], -1, 1, 1)
        return torch.cat([h(f) for h in self.final_layers], dim=1).flatten(1)


def resnet50_regressor() -> D3DFRRegressor:
    """torchvision ResNet-50 (same module names as D3DFR's copy) with the fc removed: outputs avgpool features."""
    import torchvision
    bb = torchvision.models.resnet50(weights=None)
    bb.fc = nn.Identity()
    return D3DFRRegressor(bb, 2048)


def tiny_regressor(seed: int = 0) -> D3DFRRegressor:
    """Seeded small stand-in for tests and --dry_run (same heads, BatchNorm included so eval mode matters)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        bb = nn.Sequential(nn.Conv2d(3, 16, 5, stride=4, padding=2), nn.BatchNorm2d(16), nn.ReLU(),
                           nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                           nn.AdaptiveAvgPool2d(1), nn.Flatten())
        m = D3DFRRegressor(bb, 32)
        for h in m.final_layers:  # default init gives tiny coefficients; make them O(1) so cosines are informative
            nn.init.normal_(h.weight, std=0.5)
            nn.init.normal_(h.bias, std=0.5)
    return m


def missing_files_message(paths: Paths) -> str:
    return (f"D3DFR regressor not found: {paths.d3dfr_ckpt}\n"
            f"The structure loss (--lambda_3d > 0, Proposal 2) needs Deep3DFaceRecon_pytorch's "
            f"checkpoints/face_recon/epoch_20.pth. Fetch it with jobs/prefetch_d3dfr.sh (user approval "
            f"required), or point HQP_D3DFR_DIR / --d3dfr_dir at a folder that holds epoch_20.pth. "
            f"The Basel Face Model is NOT needed for this loss.")


def load_regressor(paths: Paths, device="cpu") -> D3DFRRegressor:
    """Strict load of the 'net_recon' state dict into resnet50_regressor(); frozen, eval, fp32."""
    if not os.path.isfile(paths.d3dfr_ckpt):
        raise FileNotFoundError(missing_files_message(paths))
    ck = safe_torch_load(paths.d3dfr_ckpt, paths)
    if not isinstance(ck, dict) or "net_recon" not in ck:
        raise KeyError(f"{paths.d3dfr_ckpt}: expected a dict with 'net_recon', got "
                       f"{sorted(ck)[:10] if isinstance(ck, dict) else type(ck).__name__}")
    sd = ck["net_recon"]
    if any(k.startswith("module.") for k in sd):
        raise KeyError(f"{paths.d3dfr_ckpt}: 'module.'-prefixed keys (DataParallel save); not the released file")
    m = resnet50_regressor()
    m.load_state_dict(sd, strict=True)
    for i, n in enumerate(COEFF_SIZES.values()):
        assert m.final_layers[i].weight.shape == (n, 2048, 1, 1)
    return freeze(m.to(device))


def freeze(m: nn.Module) -> nn.Module:
    for p in m.parameters():
        p.requires_grad_(False)
    return m.float().eval()


def cosine_distance(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-row 1 - cos(a, b)."""
    return 1.0 - F.cosine_similarity(a, b, dim=1, eps=eps)


class StructureLoss(nn.Module):
    """structure_fn(out01, hq01, batch) for finetune.compute_losses. After each call, `self.last` holds the
    detached batch means of the id and exp terms (for logging)."""

    def __init__(self, regressor: D3DFRRegressor, crop: CropParams = FFHQ512_CROP):
        super().__init__()
        self.regressor = freeze(regressor)
        self.crop = crop
        self.last: dict[str, float] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.regressor.eval()          # never let BatchNorm leave eval mode
        return self

    def coeffs(self, img01: torch.Tensor) -> torch.Tensor:
        with torch.autocast(img01.device.type, enabled=False):
            return self.regressor(apply_crop(img01.float(), self.crop))

    def terms(self, out01: torch.Tensor, hq01: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            c_gt = self.coeffs(hq01)
        c_out = self.coeffs(out01)
        return {k: cosine_distance(c_out[:, COEFF_SLICES[k]], c_gt[:, COEFF_SLICES[k]]) for k in ("id", "exp")}

    def forward(self, out01: torch.Tensor, hq01: torch.Tensor, batch: dict | None = None) -> torch.Tensor:
        t = self.terms(out01, hq01)
        self.last = {"structure_id": float(t["id"].detach().mean()), "structure_exp": float(t["exp"].detach().mean())}
        return (t["id"] + t["exp"]).mean()


def build_structure_loss(paths: Paths, device, dry_run: bool) -> StructureLoss:
    reg = tiny_regressor(seed=0) if dry_run else load_regressor(paths, device)
    return StructureLoss(reg).to(device)


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- --check (GPU job: jobs/check_d3dfr.sh)
def jaw_warp(img01: torch.Tensor, strength: float, y0_px: float = 314.0) -> torch.Tensor:
    """Widen the face below the nose line: horizontal stretch around the image centre by up to (1+strength)
    at the bottom edge, ramping linearly from 0 at y0_px. Pure geometry, no photometric change."""
    B, _, H, W = img01.shape
    ys = torch.linspace(-1, 1, H, device=img01.device)
    xs = torch.linspace(-1, 1, W, device=img01.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    y0 = (y0_px + 0.5) / H * 2 - 1
    wgt = ((gy - y0) / (1 - y0)).clamp(0, 1)
    grid = torch.stack([gx / (1 + strength * wgt), gy], dim=-1).expand(B, H, W, 2)
    return F.grid_sample(img01, grid, mode="bilinear", padding_mode="border", align_corners=True)


@torch.no_grad()
def run_check(args, paths: Paths) -> int:
    from hqprompt import data
    from hqprompt.common import get_device, set_numerics

    set_numerics(deterministic=True, tf32=False)
    device = get_device(args.dry_run)
    out_dir = assert_writable(paths.checks_dir, paths)
    os.makedirs(out_dir, exist_ok=True)
    res: dict = {"crop_ffhq512": asdict(FFHQ512_CROP), "n": args.n}
    if args.dry_run:
        reg = tiny_regressor(0).to(device)
        from hqprompt import finetune
        paths = finetune.prepare_dry_run(paths)
    else:
        reg = load_regressor(paths, device)
        res["d3dfr_ckpt"] = file_fingerprint(paths.d3dfr_ckpt)
        res["d3dfr_ckpt"]["sha256"] = sha256_file(paths.d3dfr_ckpt)
        res["d3dfr_ckpt"]["sha256_matches_known"] = res["d3dfr_ckpt"]["sha256"] == D3DFR_CKPT_SHA256
        if os.path.isfile(paths.d3dfr_lm3d):
            import scipy.io as sio
            lm68 = sio.loadmat(paths.d3dfr_lm3d)["lm"]
            d = float(np.abs(lm3d_5p_from_68(lm68) - LM3D_5P).max())
            res["lm3d_template"] = {"max_abs_diff_vs_hardcoded": d, "pass": d < 1e-6}
    sl = StructureLoss(reg).to(device)

    splits = data.load_splits(paths.splits_json)
    ids = data.split_ids(splits, "val")[:args.n]
    imgs = torch.stack([data.load_image_01(data.ffhq_hq_path(paths, int(i))) for i in ids])

    def batched(fn, *xs):
        outs = [fn(*(x[k:k + args.batch_size].to(device) for x in xs)) for k in range(0, len(xs[0]), args.batch_size)]
        return {key: torch.cat([o[key] for o in outs]).cpu() for key in outs[0]}

    # (a) identical images -> 0
    ident = batched(sl.terms, imgs, imgs)
    max_ident = max(float(ident["id"].abs().max()), float(ident["exp"].abs().max()))
    res["identical"] = {"max_loss": max_ident, "pass": max_ident <= 1e-5}

    # (b) jaw warp of growing strength must raise the median loss monotonically
    med = {}
    for st in args.jaw_strengths:
        t = batched(lambda a, b: sl.terms(jaw_warp(a, st), b), imgs, imgs)
        med[str(st)] = {"median_id": float(t["id"].median()), "median_exp": float(t["exp"].median()),
                        "median_total": float((t["id"] + t["exp"]).median()),
                        "frac_above_identical": float(((t["id"] + t["exp"]) > (ident["id"] + ident["exp"]) + 1e-6).float().mean())}
    tot = [med[str(st)]["median_total"] for st in args.jaw_strengths]
    res["jaw_warp"] = {"by_strength": med,
                       "pass": all(b > a for a, b in zip([0.0] + tot[:-1], tot))}

    # (c) informative: coefficient magnitudes and predicted pose on the fixed crop
    c = batched(lambda a: {"c": sl.coeffs(a)}, imgs)["c"]
    res["coeff_stats"] = {k: {"median_norm": float(c[:, COEFF_SLICES[k]].norm(dim=1).median())} for k in ("id", "exp")}
    res["coeff_stats"]["median_abs_angle_rad"] = [float(v) for v in c[:, COEFF_SLICES["angle"]].abs().median(0).values]
    res["coeff_stats"]["median_abs_xy"] = [float(v) for v in c[:, COEFF_SLICES["xy"]].abs().median(0).values]

    # (d) informative, real weights only: fixed crop vs per-image D3DFR crop from FAN 68-point landmarks
    if not args.dry_run and not args.skip_fan:
        from hqprompt.metrics.landmark import LandmarkDistance
        fan = LandmarkDistance(device=device)
        cos_id, cos_exp, lm_err, fails = [], [], [], 0
        for k in range(len(ids)):
            lm68 = fan._landmarks(fan._to_uint8_hwc(imgs[k]))
            if lm68 is None:
                fails += 1
                continue
            lm5 = lm5_from_68(lm68)
            lm_err.append(float(np.linalg.norm(lm5 - FFHQ512_LM5, axis=1).mean()))
            cp = crop_params(lm5, 512, 512)
            x = imgs[k:k + 1].to(device)
            c_img = reg(apply_crop(x, cp))
            c_fix = sl.coeffs(x)
            for lst, key in ((cos_id, "id"), (cos_exp, "exp")):
                lst.append(float(F.cosine_similarity(c_img[:, COEFF_SLICES[key]], c_fix[:, COEFF_SLICES[key]])))
        q = lambda v: {"median": float(np.median(v)), "p10": float(np.percentile(v, 10))} if v else None
        res["fixed_vs_per_image_crop"] = {"cos_id": q(cos_id), "cos_exp": q(cos_exp),
                                          "lm5_offset_px_vs_template": q(lm_err), "fan_failures": fails,
                                          "note": "informative, no threshold: 1.0 means the fixed crop gives "
                                                  "the same coefficients as D3DFR's own per-image alignment"}

    # (e) cost of the loss at the training batch size (fwd on GT + fwd/bwd on output)
    with torch.enable_grad():
        x = imgs[:args.train_batch].to(device).clone().requires_grad_(True)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        t0 = time.time()
        for _ in range(args.timing_iters):
            sl(x, imgs[:args.train_batch].to(device)).backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        res["cost"] = {"batch": args.train_batch, "ms_per_step": 1000 * (time.time() - t0) / args.timing_iters,
                       "peak_extra_mem_gb": (torch.cuda.max_memory_allocated() - base) / 2**30 if device.type == "cuda" else None}

    # crops for eyeballing
    from PIL import Image
    crops = apply_crop(imgs[:8], FFHQ512_CROP)
    grid = (crops.permute(0, 2, 3, 1).reshape(-1, crops.shape[-1], 3).numpy() * 255).round().astype(np.uint8)
    png = assert_writable(f"{out_dir}/d3dfr_crops.png", paths)
    Image.fromarray(np.concatenate(np.split(grid, min(8, len(crops)), axis=0), axis=1)).save(png)
    res["crops_png"] = png

    checks = ["identical", "jaw_warp"] + (["lm3d_template"] if "lm3d_template" in res else [])
    res["passed"] = all(res[k]["pass"] for k in checks)
    from hqprompt.common import atomic_write_json
    atomic_write_json(f"{out_dir}/d3dfr_check.json", res, paths)
    log.info("d3dfr check: %s", json.dumps(res, indent=1, default=str))
    if not res["passed"]:
        log.error("D3DFR CHECK FAILED: %s", [k for k in checks if not res[k]["pass"]])
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", required=True, help="run the D3DFR sanity checks on val GT")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--train_batch", type=int, default=2)
    ap.add_argument("--timing_iters", type=int, default=20)
    ap.add_argument("--jaw_strengths", type=float, nargs="+", default=[0.04, 0.08, 0.16])
    ap.add_argument("--skip_fan", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    add_path_args(ap)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run_check(args, paths_from_args(args))


if __name__ == "__main__":
    sys.exit(main())
