"""Step 1 of the deployment: package every weight the server needs into one folder (CPU only, no GPU).

    python -m deploy.export_bundle                      # -> work/deploy/bundle (about 4.3 GB)

What it does, in order (nothing here trains or evaluates a model):
  1. merges the official OSDFace LoRA into the SD 2.1 UNet (hqprompt.osdface.load_merged_unet, with its 278-pair /
     rank-16 checks) and saves it; reloads the saved file and checks every tensor is identical;
  2. saves the SD 2.1 VAE and scheduler, the LQ codebook encoder, OSDFace's prompt projection;
  3. copies row 6's trainable weights (our LoRA + prompt) and writes how row 6 / official OSDFace were run;
  4. copies the timestep rule, the MUSIQ weights and the face_alignment weights;
  5. copies a few test inputs with the outputs the evaluated runs saved for them (for the check on the server);
  6. writes manifest.json (sha256 of every file) and loads the finished bundle with the server's own loader
     (deploy.server.pipeline.Restorer, on CPU, no forward pass) so a bundle the server cannot load never ships.
Writes only under work/ (assert_writable). Builds in a .tmp folder and renames it at the end.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import shutil
import sys
import zlib

import torch
from safetensors.torch import save_file

from deploy.server import bundle as B
from hqprompt import data, osdface, prompt as prompt_lib, vre
from hqprompt.common import code_fingerprint, env_info
from hqprompt.paths import Paths, assert_writable, get_paths

RUN_DEFAULT = "runs/lq_l3d0.3_s0"          # row 6, seed 0 (the model on the slides)
STEP_DEFAULT = 10000
RULE_DEFAULT = "eval/transfer_t/rule_lpips.json"
OFFICIAL_SEED = 114                         # infer_official default; per image seed = 114 + crc32(stem)
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]   # = hqprompt.finetune.LORA_TARGETS (checked below)

NOTICE_TEXT = """# What is in this bundle

| Part | Source | License |
|---|---|---|
| unet/, vae/, scheduler/ | Stable Diffusion 2.1 (stabilityai/stable-diffusion-2-1-base), UNet with the official OSDFace LoRA merged in | CreativeML Open RAIL++-M (use restrictions apply; keep them with any copy) |
| vq_lq.*, official_prompt.*, the merged LoRA | OSDFace (Wang et al., CVPR 2025), official release | see the OSDFace repository; check before any public release |
| faithful/ | our fine-tune (row 6: LoRA + prompt projection, trained with a D3DFR 3D face-shape loss) | ours |
| weights/musiq_* | MUSIQ (KonIQ-10k) via pyiqa | see pyiqa / MUSIQ |
| torch/hub/checkpoints/ | face_alignment (S3FD, 2DFAN4), Adrian Bulat | BSD-3-Clause (code); see face_alignment for the weights |
| reference/ | 3 FFHQ faces (inputs and saved outputs) | FFHQ: CC BY-NC-SA 4.0 for the dataset; images under their own licenses |

Keep this bundle in private storage.
"""


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", default=None, help=f"default: work/{RUN_DEFAULT}")
    ap.add_argument("--step", type=int, default=STEP_DEFAULT)
    ap.add_argument("--rule", default=None, help=f"default: work/{RULE_DEFAULT}")
    ap.add_argument("--out", default=None, help="default: work/deploy/bundle")
    ap.add_argument("--n_ref", type=int, default=3, help="reference faces per configuration (3 configurations)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing bundle")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- pieces (also used by the tests)
def save_unet_checked(unet, out_dir: str) -> None:
    from diffusers import UNet2DConditionModel
    unet.save_pretrained(out_dir, safe_serialization=True)
    back = UNet2DConditionModel.from_pretrained(out_dir, torch_dtype=torch.float32).state_dict()
    ref = unet.state_dict()
    if set(back) != set(ref):
        raise RuntimeError("saved UNet has different keys")
    bad = [k for k in ref if not torch.equal(back[k], ref[k].float())]
    if bad:
        raise RuntimeError(f"saved UNet differs from the merged one in {len(bad)} tensors, e.g. {bad[:3]}")


def faithful_config(run_cfg: dict, step: int) -> dict:
    a = run_cfg["args"]
    if a.get("id_prompt"):
        raise ValueError("identity-prompt runs need a clean photo of the person; not deployable here")
    if a["prompt"] not in ("lq", "null"):
        raise ValueError(f"prompt {a['prompt']!r} needs codes the server cannot compute from the input alone")
    t = int(run_cfg.get("cache_settings", {}).get("t", osdface.T_FIXED))
    if t != osdface.T_FIXED:
        raise ValueError(f"run trained at t={t}, expected {osdface.T_FIXED}")
    return {"prompt": a["prompt"], "lora_rank": int(a["lora_rank"]), "lora_alpha": int(a["lora_alpha"]),
            "lora_targets": LORA_TARGETS, "token_gain": a.get("token_gain"), "token_norm": bool(a.get("token_norm")),
            "amp": a["amp"], "timestep": t, "vae_latent": "mean", "run_name": a["run_name"], "step": step,
            "lambda_3d": a.get("lambda_3d"), "w_anchor": a.get("w_anchor"), "seed": a.get("seed")}


def realistic_config() -> dict:
    return {"prompt": "official", "amp": "none", "vae_latent": "sample", "seed": OFFICIAL_SEED,
            "timestep_fixed": osdface.T_FIXED, "rule": B.RULE}


def check_rule(rule: dict) -> None:
    if len(rule["t_per_bin"]) != len(rule["edges"]) + 1 or list(rule["edges"]) != sorted(rule["edges"]):
        raise ValueError("rule: edges must be sorted and t_per_bin must have one more entry than edges")


def write_core(tmp: str, unet, vae, scheduler_dir: str, vq_branch, vq_cfg, ec_sd: dict, trainable_file: str,
               fcfg: dict, rule: dict) -> None:
    os.makedirs(tmp, exist_ok=True)
    save_unet_checked(unet, os.path.join(tmp, B.UNET_DIR))
    vae.save_pretrained(os.path.join(tmp, B.VAE_DIR), safe_serialization=True)
    shutil.copytree(scheduler_dir, os.path.join(tmp, B.SCHEDULER_DIR))
    sd = {k: v.detach().float().contiguous().cpu() for k, v in vq_branch.state_dict().items()}
    if any(k.startswith(("decoder.", "post_quant_conv.")) for k in sd):
        raise ValueError("the codebook encoder must be saved without its decoder")
    save_file(sd, os.path.join(tmp, B.VQ_WEIGHTS))
    with open(os.path.join(tmp, B.VQ_CONFIG), "w") as f:
        json.dump(dataclasses.asdict(vq_cfg), f, indent=2)
    save_file({k: v.float().contiguous() for k, v in ec_sd.items()}, os.path.join(tmp, B.OFFICIAL_PROMPT))
    for rel in (B.FAITHFUL_TRAINABLE, B.REALISTIC_CONFIG, B.MUSIQ_WEIGHTS):
        os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
    shutil.copy2(trainable_file, os.path.join(tmp, B.FAITHFUL_TRAINABLE))
    with open(os.path.join(tmp, B.FAITHFUL_CONFIG), "w") as f:
        json.dump(fcfg, f, indent=2)
    with open(os.path.join(tmp, B.REALISTIC_CONFIG), "w") as f:
        json.dump(realistic_config(), f, indent=2)
    check_rule(rule)
    with open(os.path.join(tmp, B.RULE), "w") as f:
        json.dump(rule, f, indent=2)
    with open(os.path.join(tmp, B.NOTICE), "w") as f:
        f.write(NOTICE_TEXT)


def copy_file(src: str, dst: str) -> None:
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def reference_sets(paths: Paths, run_dir: str, step: int) -> list[dict]:
    """The three configurations a server check can reproduce, with where their saved outputs live."""
    root = paths.out_root
    return [
        {"name": "faithful_lq", "mode": "faithful", "timestep": None,
         "input": lambda i: data.ffhq_lq_path(paths, i),
         "output": lambda i: f"{run_dir}/outputs/step_{step}/lq/val/images/{i:05d}.png",
         "note": "row 6 on FFHQ val (LQ); the evaluation read the VAE latent and codes from the cache built from "
                 "the same files"},
        {"name": "realistic_lq_t399", "mode": "realistic", "timestep": 399,
         "input": lambda i: data.ffhq_lq_path(paths, i),
         "output": lambda i: f"{root}/outputs/official/ffhq_val_normal/images/{i:05d}.png",
         "note": "official OSDFace, fp32, seed 114 + crc32(stem)"},
        {"name": "realistic_clean_t299", "mode": "realistic", "timestep": 299,
         "input": lambda i: f"{root}/sweep/hq_val/{i:05d}.png",
         "output": lambda i: f"{root}/outputs/official/clean_val_normal_t299/images/{i:05d}.png",
         "note": "official OSDFace on the clean face at t=299 (what the rule picks for good photos)"},
    ]


def write_reference(tmp: str, paths: Paths, run_dir: str, step: int, n: int) -> dict:
    ids = [int(i) for i in sorted(data.split_ids(data.load_splits(paths.splits_json), "val"))]
    items = []
    for s in reference_sets(paths, run_dir, step):
        picked = [i for i in ids if os.path.isfile(s["input"](i)) and os.path.isfile(s["output"](i))][:n]
        if len(picked) < n:
            raise FileNotFoundError(f"reference {s['name']}: only {len(picked)} faces have both files")
        for i in picked:
            stem = f"{i:05d}"
            rin, rout = f"reference/inputs/{s['name']}/{stem}.png", f"reference/outputs/{s['name']}/{stem}.png"
            copy_file(s["input"](i), os.path.join(tmp, rin))
            copy_file(s["output"](i), os.path.join(tmp, rout))
            items.append({"set": s["name"], "mode": s["mode"], "timestep": s["timestep"], "stem": stem,
                          "seed": OFFICIAL_SEED + zlib.crc32(stem.encode()) if s["mode"] == "realistic" else None,
                          "input": rin, "output": rout, "note": s["note"]})
    ref = {"items": items, "how": "Restorer.restore(Image.open(input), mode, align=False, timestep, seed) vs output"}
    with open(os.path.join(tmp, B.REFERENCE_JSON), "w") as f:
        json.dump(ref, f, indent=2)
    return ref


def finish(tmp: str, out: str, extra: dict, overwrite: bool) -> dict:
    man = B.write_manifest(tmp, extra)
    from deploy.server.pipeline import Restorer
    Restorer(tmp, device="cpu", musiq_fn=lambda x: 0.0, detect_fn=lambda a: None, verify_hashes=True)
    if os.path.exists(out):
        if not overwrite:
            raise FileExistsError(f"{out} exists; pass --overwrite to replace it")
        shutil.rmtree(out)
    os.replace(tmp, out)
    return man


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    args = parse_args(argv)
    paths = get_paths()
    run_dir = args.run_dir or f"{paths.out_root}/{RUN_DEFAULT}"
    rule_path = args.rule or f"{paths.out_root}/{RULE_DEFAULT}"
    out = assert_writable(args.out or f"{paths.out_root}/deploy/bundle", paths)
    tmp = assert_writable(out + ".tmp", paths)
    if os.path.exists(out) and not args.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite to replace it")
    shutil.rmtree(tmp, ignore_errors=True)
    ckpt = f"{run_dir}/ckpt/step_{args.step:06d}"
    with open(f"{run_dir}/config.json") as f:
        run_cfg = json.load(f)
    fcfg = faithful_config(run_cfg, args.step)
    from hqprompt import finetune
    if list(finetune.LORA_TARGETS) != LORA_TARGETS:
        raise RuntimeError(f"finetune.LORA_TARGETS {finetune.LORA_TARGETS} != {LORA_TARGETS}")
    with open(rule_path) as f:
        rule = json.load(f)
    musiq_src = f"{paths.model_cache}/home/.cache/pyiqa/{os.path.basename(B.MUSIQ_WEIGHTS)}"
    fan_src = [f"{paths.model_cache}/torch/hub/checkpoints/{n}" for n in B.FAN_FILES]
    for p in [f"{ckpt}/trainable.safetensors", musiq_src, *fan_src]:
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    print("[1/6] merging the official LoRA into the UNet and saving it", flush=True)
    unet, report = osdface.load_merged_unet(paths)
    print(f"      merge report: {report}", flush=True)
    print("[2/6] VAE, scheduler, codebook encoder, prompt projection", flush=True)
    vae = osdface.load_vae(paths)
    vq_branch = vre.load_branch(paths.associate_ckpt, "lq", paths, with_decoder=False)
    ec_sd = prompt_lib.load_embedding_change(paths)
    print("[3/6] row 6 weights and run settings", flush=True)
    write_core(tmp, unet, vae, f"{paths.sd21}/scheduler", vq_branch, vre.VREConfig(), ec_sd,
               f"{ckpt}/trainable.safetensors", fcfg, rule)
    del unet, vae
    print("[4/6] MUSIQ and face_alignment weights", flush=True)
    copy_file(musiq_src, os.path.join(tmp, B.MUSIQ_WEIGHTS))
    for src in fan_src:
        copy_file(src, os.path.join(tmp, B.TORCH_HOME, "hub", "checkpoints", os.path.basename(src)))
    print("[5/6] reference faces", flush=True)
    ref = write_reference(tmp, paths, run_dir, args.step, args.n_ref)
    print("[6/6] manifest (sha256 of every file) and a load test with the server's loader (CPU)", flush=True)
    extra = {"created": dt.datetime.now().isoformat(timespec="seconds"), "run_dir": run_dir, "checkpoint": ckpt,
             "rule_source": rule_path, "merge_report": report, "faithful": fcfg,
             "n_reference": len(ref["items"]), "env": env_info(), "code": code_fingerprint()["_all"]}
    man = finish(tmp, out, extra, args.overwrite)
    print(f"DONE: {out}  ({len(man['files'])} files, {man['total_gb']} GB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
