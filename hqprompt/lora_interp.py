"""Exact interpolation between two fine-tuned runs (row 2 <-> row 6) for the perception-distortion study (CPU only).

For a LoRA, interpolating A and B separately does NOT interpolate the weight update (B A is bilinear). Instead
we build a rank-2r LoRA whose update is exactly
    dW(alpha) = (1 - alpha) * B_a A_a + alpha * B_b A_b
by stacking: A = [A_a; A_b] (rows) and B = [(1 - alpha) B_a, alpha B_b] (columns), with lora_alpha doubled so the
peft scaling lora_alpha / r is unchanged. alpha > 1 extrapolates past run b. The prompt-encoder parameters
(projection and positional tokens) are interpolated linearly; that part is only approximately linear in output.

Each alpha becomes a normal run dir that `infer.py` loads strictly:
  {out_root}/runs/{name}_a{alpha:g}/config.json        (copied from run b, rank and lora_alpha doubled)
  {out_root}/runs/{name}_a{alpha:g}/ckpt/step_{S:06d}/{trainable.safetensors,state.json}
  {out_root}/runs/{name}_a{alpha:g}/interp.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file

from hqprompt.common import atomic_write_json
from hqprompt.paths import add_path_args, assert_writable, paths_from_args

MATCH_ARGS = ("prompt", "lora_rank", "lora_alpha", "amp", "dry_run")


def interp_tensors(ta: dict, tb: dict, alpha: float) -> dict:
    """ta/tb: trainable.safetensors dicts ('lora.*lora_A*', 'lora.*lora_B*', 'prompt.*')."""
    if set(ta) != set(tb):
        raise KeyError(f"key sets differ: {sorted(set(ta) ^ set(tb))[:5]}")
    out = {}
    for k in ta:
        a, b = ta[k].float(), tb[k].float()
        if a.shape != b.shape:
            raise ValueError(f"{k}: shapes {tuple(a.shape)} vs {tuple(b.shape)}")
        if k.startswith("lora."):
            if "lora_A" in k:
                out[k] = torch.cat([a, b], dim=0).contiguous()
            elif "lora_B" in k:
                out[k] = torch.cat([(1 - alpha) * a, alpha * b], dim=1).contiguous()
            else:
                raise KeyError(f"unexpected LoRA tensor {k}")
        elif k.startswith("prompt."):
            out[k] = ((1 - alpha) * a + alpha * b).contiguous()
        else:
            raise KeyError(f"unexpected key {k}")
    return out


def delta(tensors: dict, key_a: str) -> torch.Tensor:
    """B @ A for one LoRA module (linear or 1x1/kxk conv flattened), for checks."""
    A, B = tensors[key_a].float(), tensors[key_a.replace("lora_A", "lora_B")].float()
    return B.flatten(1) @ A.flatten(1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_a", required=True, help="alpha = 0 (e.g. row 2)")
    ap.add_argument("--run_b", required=True, help="alpha = 1 (e.g. row 6)")
    ap.add_argument("--step", type=int, default=10000)
    ap.add_argument("--alphas", type=float, nargs="+", required=True)
    ap.add_argument("--name", required=True, help="run dirs are {out_root}/runs/{name}_a{alpha:g}")
    add_path_args(ap)
    args = ap.parse_args(argv)
    paths = paths_from_args(args)

    cfg_a, cfg_b = (json.load(open(f"{r}/config.json")) for r in (args.run_a, args.run_b))
    diff = {k: (cfg_a["args"][k], cfg_b["args"][k]) for k in MATCH_ARGS if cfg_a["args"][k] != cfg_b["args"][k]}
    if diff:
        raise ValueError(f"runs differ in {diff}")
    if any(c["args"].get("token_gain") is not None or c["args"].get("token_norm") for c in (cfg_a, cfg_b)):
        raise ValueError("scaled-token runs (token_gain/token_norm) are not supported by lora_interp")
    ck = f"ckpt/step_{args.step:06d}"
    ta, tb = (load_file(f"{r}/{ck}/trainable.safetensors") for r in (args.run_a, args.run_b))

    for alpha in args.alphas:
        t = interp_tensors(ta, tb, alpha)
        for ka in [k for k in t if "lora_A" in k][:20]:     # exactness check on 20 modules
            want = (1 - alpha) * delta(ta, ka) + alpha * delta(tb, ka)
            got = delta(t, ka)
            if not torch.allclose(got, want, rtol=1e-5, atol=1e-7):
                raise RuntimeError(f"interpolation check failed for {ka}: max err {(got - want).abs().max():.3g}")
        run = assert_writable(f"{paths.runs_dir}/{args.name}_a{alpha:g}", paths)
        cdir = f"{run}/{ck}"
        if os.path.isfile(f"{cdir}/trainable.safetensors"):
            print(f"exists, skipping: {run}")
            continue
        os.makedirs(cdir, exist_ok=True)
        cfg = json.loads(json.dumps(cfg_b))
        cfg["args"]["lora_rank"] = 2 * cfg_b["args"]["lora_rank"]
        cfg["args"]["lora_alpha"] = 2 * cfg_b["args"]["lora_alpha"]
        cfg["args"]["run_name"] = os.path.basename(run)
        cfg["interp"] = {"run_a": args.run_a, "run_b": args.run_b, "alpha": alpha, "step": args.step}
        tmp = f"{cdir}/trainable.safetensors.tmp"
        save_file(t, tmp)
        os.replace(tmp, f"{cdir}/trainable.safetensors")
        with open(f"{cdir}/state.json", "w") as f:
            json.dump({"step": args.step}, f)
        atomic_write_json(f"{run}/config.json", cfg, paths)
        atomic_write_json(f"{run}/interp.json", cfg["interp"], paths)
        print(f"wrote {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
