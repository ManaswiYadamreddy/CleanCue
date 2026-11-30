"""VAE ceiling: encode -> decode the clean HQ val faces with the frozen SD-2.1 VAE (posterior mean, fp32).

Every OSDFace output passes through this decoder, so no restoration can beat this reconstruction on
full-reference metrics (up to how well a latent can be chosen). Scoring it shows how much of the remaining
error is the latent bottleneck and how much is restoration.
Writes {out_root}/outputs/vae_bound/ffhq_val/images/{id:05d}.png and meta.json.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from torchvision.transforms import ToPILImage

from hqprompt import data, osdface
from hqprompt.common import atomic_write_json, env_info, get_device, set_numerics
from hqprompt.paths import add_path_args, assert_writable, paths_from_args


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch_size", type=int, default=4)
    add_path_args(ap)
    args = ap.parse_args(argv)
    paths = paths_from_args(args)
    device = get_device(False)
    set_numerics(deterministic=True, tf32=False)
    ids = [int(i) for i in data.split_ids(data.load_splits(paths.splits_json), "val")]
    out_dir = assert_writable(f"{paths.outputs_dir}/vae_bound/ffhq_val", paths)
    os.makedirs(f"{out_dir}/images", exist_ok=True)
    vae = osdface.load_vae(paths).to(device)
    to_pil = ToPILImage()
    with torch.no_grad():
        for s in range(0, len(ids), args.batch_size):
            b = ids[s:s + args.batch_size]
            x = torch.stack([data.load_image_01(data.ffhq_hq_path(paths, i)) for i in b]).to(device)
            z = osdface.vae_encode(vae, x * 2 - 1, "mean")
            y = osdface.vae_decode(vae, z, clamp=True) * 0.5 + 0.5
            for i, img in zip(b, y.clamp(0, 1).cpu()):
                to_pil(img).save(assert_writable(f"{out_dir}/images/{i:05d}.png", paths))
    atomic_write_json(f"{out_dir}/meta.json", {"n": len(ids), "vae_mode": "mean", "dtype": "fp32",
                                               "source": paths.ffhq_hq, "env": env_info()}, paths)
    print(f"wrote {len(ids)} images to {out_dir}/images")
    return 0


if __name__ == "__main__":
    sys.exit(main())
