# FaceAnchor: 3D-structure-guided one-step diffusion face restoration

[![tests](https://github.com/ManaswiYadamreddy/FaceAnchor/actions/workflows/tests.yml/badge.svg)](https://github.com/ManaswiYadamreddy/FaceAnchor/actions/workflows/tests.yml)

FaceAnchor studies OSDFace (Wang et al., CVPR 2025), a model that restores a damaged face photo (blur, low
resolution, noise, JPEG) in a single diffusion step. It started from one hypothesis carried over from an
earlier project (CRAFT): better image codes in the model's prompt should give better restorations. That
hypothesis failed, and the experiments explain why. Two other changes did make restored faces closer to the
real person: a 3D face-shape training loss, and a per-image timestep rule that needs no retraining. Both are
now served as a public web demo on a serverless GPU.

- **Project blog (final report):** https://manaswiyadamreddy.github.io/FaceAnchor/ (the full write-up: every
  experiment, result and figure)
- **Live demo:** https://manaswiyadamreddy--face-restore.us-east.modal.run (public, no login; the GPU starts
  on the first visit, which takes about a minute)
- **Earlier project (Stage 1):** https://github.com/ManaswiYadamreddy/CRAFT
- **This repo:** https://github.com/ManaswiYadamreddy/FaceAnchor

<p align="center"><img src="docs/readme/hero_before_after.jpg" width="560" alt="Clean original, degraded input and OSDFace output for three FFHQ test faces"></p>
<p align="center"><sub>Three FFHQ test faces. Top: clean original. Middle: the damaged input the model sees. Bottom: official OSDFace output.
It looks sharp, but it is not exactly the same person. Making it more faithful is the goal of this project.</sub></p>

**Terms used below**
- **VQ codebook:** a learned dictionary of image patches. An image is described by the index ("code") of the
  closest dictionary entry at each position.
- **LPIPS:** how different two images look, measured with deep features. 0 means identical. Lower is better.
- **Identity distance (Deg):** the angle in degrees between face-recognition (ArcFace) vectors of the output
  and the true face. Lower means "more like the same person".
- **MUSIQ:** a 0 to 100 image-quality score from a network trained on human ratings. Needs no reference. Higher is better.
- **FID:** distance between the feature statistics of a set of outputs and a set of real faces. Lower is better.
- **Significant:** the 95% confidence interval of the paired difference over the test faces excludes 0.

## Stage 1: CRAFT (team course project, trained from scratch)

CRAFT ("Conditioned Region-Aware Face Restoration") was a five-person course project at Boston University
(CS 585, Spring 2026). We trained the VQ part of an OSDFace-style pipeline from scratch on FFHQ, since no
official training code was available:

- an HQ encoder, codebook and decoder trained on clean faces;
- an LQ encoder for damaged faces with **region-aware residual quantization**: a face parser (BiSeNet)
  splits the face into skin, eyes, hair, lips and background, and each region has its own three-level codebook;
- an HQ-LQ association loss that pulls the codes of a damaged face toward those of its clean version;
- multi-phase training (HQ self-reconstruction, then LQ, then association), plus a reimplementation of
  OSDFace's codebook module (the "Visual Representation Embedder") as a baseline in the same codebase.

**Result.** The region-aware codebook rebuilt the clean face from the damaged input better than the
reimplemented OSDFace codebook module: PSNR 21.22 dB vs 20.91 dB, and L1 error 0.0623 vs 0.0654, on 128
evaluation faces. This idea, that better codes give a better description of the face, is what Stage 2
tested inside the full diffusion model.

![CRAFT qualitative result on a CelebA test face](docs/readme/craft_celeba.jpg)
<sub>CelebA test face. Columns: clean, damaged, our OSDFace reimplementation, CRAFT, published OSDFace.</sub>

## Stage 2: FaceAnchor research on OSDFace

**How OSDFace works.** It is Stable Diffusion 2.1 run for one step, with a LoRA. The damaged face goes two
ways: a VAE encoder turns it into an image latent, and a codebook encoder turns it into 77 VQ codes that
replace the text prompt and enter the UNet through cross-attention. Every model I trained changes only about
4 M parameters (a new LoRA plus the prompt projection), on 10,000 FFHQ faces for 10,000 steps, and is tested
on 500 held-out FFHQ faces.

### Hypothesis from CRAFT: cleaner codes, better faces. Result: NO-GO

OSDFace builds its prompt from a codebook learned on damaged faces. I tested the best case first: codes taken
from the **clean** original (which a real system never has). Before training I set a rule: only build a code
predictor if this best case wins clearly on at least 2 of LPIPS, identity and landmarks. It won on 1.

| Prompt (three fine-tunes, trained identically) | LPIPS | Deg | MUSIQ |
|---|---|---|---|
| Codes from the damaged face (as in OSDFace) | 0.2408 | 31.62 | 74.28 |
| One fixed prompt for every face | 0.2407 | 31.62 | 74.24 |
| Codes from the clean original (best case) | 0.2397 | 31.61 | 74.22 |

The official model barely reacts to its prompt at all. Giving each face another face's codes changes the
output by 0.002 LPIPS; an all-zero prompt by 0.022. The remaining error to the true face is about 0.24.

### Why the prompt is ignored (three probes)

<img src="docs/readme/prompt_ignored.png" width="420" alt="How much the output changes when the prompt is changed"> <img src="docs/readme/token_size.png" width="420" alt="Size of the tokens entering cross-attention">

1. **The code tokens are too quiet.** They are about 39x smaller than the CLIP text tokens Stable Diffusion
   was trained on (rms 0.027 vs 1.05), and cross-attention over them is almost flat (entropy ratio 0.97, where
   1 means equal weight on every token; text prompts: 0.12 to 0.14). Each layer just averages the codes.
   Making them 3x louder and letting training learn the gain did not help: training turned the gain back
   down to 0.85 (damaged-face codes) and 0.75 (clean-face codes).
2. **The codes add no new information.** I trained the same small decoder to rebuild the clean face from each
   code set. From the damaged photo, clean-face codes are no better than OSDFace's own (LPIPS 0.399 vs 0.381).
   The 1.45 dB gap I measured at the start between the two codebooks came from their decoders, not the codes.
3. **The prompt channel itself works.** Optimizing the prompt directly per face (prompt inversion, 32 faces) recovered
   65% of the improvement that optimizing the whole latent achieved, while the best mix of real codes reached
   only 4%. So the bottleneck is the code vocabulary, not the prompt pathway.

<p align="center"><img src="docs/readme/code_information.png" width="600" alt="Small decoder rebuilding the clean face from each code set"></p>

So CRAFT's goal (better codes) and this result do not contradict each other: FaceAnchor tested whether better
codes help a diffusion model that already sees the damaged photo, found they do not as used, and explained why.
A follow-up confirmed the lesson: 4 prompt tokens built from the identity vector of the **clean** photo
brought faces 0.21 degrees closer to the real person (significant), and the gain vanished when swapped with
another person's identity. The same tokens built from the damaged photo did nothing. A prompt helps only when
it carries information the input lacks (and this one needs a clean photo of the person, so it is not shipped).

### What worked 1: a 3D face-shape loss

During training only, a frozen 3D face network (D3DFR) turns the output and the true face into 80 identity
and 64 expression coefficients, and the loss penalizes their difference. Results on 500 FFHQ test faces
(weight 0.3, vs the same fine-tune without the loss):

| Metric | Baseline | + 3D loss | Change |
|---|---|---|---|
| Identity distance (Deg), lower is better | 31.62 | 31.40 | -0.22, significant |
| LPIPS, lower is better | 0.2408 | 0.2404 | -0.0004, significant but negligible |
| MUSIQ, higher is better | 74.28 | 74.12 | -0.16, significantly worse |
| Landmark error (px) | 4.67 | 5.49 | not significant |

The identity gain held on a second training seed (-0.223, CI [-0.260, -0.187]) and is about 15 times the
seed-to-seed noise (-0.002, CI [-0.016, 0.012]). A stronger loss gave a larger gain (-0.11 at weight 0.1).
It is still small next to the 31 degrees that remain, and it shrinks on CelebA.

![Three FFHQ test faces with and without the 3D loss](docs/readme/loss3d_faces.jpg)
<sub>The 3 FFHQ test faces with the largest identity gain (best case, not typical). Last column: difference between the 3D-loss model and the baseline, x8.</sub>

### What worked 2: OSDFace alters clean faces, and a per-image timestep fixes it

Fed a face that is already clean, OSDFace moves its identity by 16.5 degrees (the VAE alone: 4.6), and the
face keeps drifting when the output is fed back (16.5, 25.7, 33.6). MUSIQ stays near 77.5, so quality scores do
not notice. The cause: OSDFace always uses diffusion timestep t = 399, tuned for heavy damage. On clean faces,
t = 99 gives LPIPS 0.089 instead of 0.214 and identity 8.6 instead of 16.5 degrees.

<p align="center"><img src="docs/readme/clean_input_drift.jpg" width="560" alt="OSDFace run repeatedly on clean FFHQ faces"></p>
<p align="center"><sub>Random FFHQ test faces, clean input, OSDFace applied 1, 2 and 3 times.</sub></p>

**The rule:** score the input with MUSIQ. If it is above 50.68, run at t = 299; otherwise keep t = 399. Fitted
with 2-fold cross-validation on FFHQ: clean faces LPIPS -0.040 and identity -2.9 degrees; mild damage -0.013 and
-0.98 degrees (MUSIQ -0.19); heavier damage unchanged by design.

![Effect of the timestep rule by damage level](docs/readme/timestep_rule.png)

**It transfers without refitting:**

| Applied to | LPIPS | Identity | MUSIQ | FID |
|---|---|---|---|---|
| CelebA, clean (3,000 faces) | 0.235 to 0.193 | 2.84 degrees closer | +0.05 | 18.8 to 16.3 |
| CelebA, mild damage | -0.012 | 1.01 degrees closer | -0.13 (worse) | 15.6 to 14.8 |
| My fine-tune, FFHQ clean | 0.185 to 0.151 | 2.37 degrees closer | +0.03 | |

### Other datasets: more faithful, slightly less realistic

On CelebA-Test (3,000 faces, my own synthetic damage) the fine-tunes beat official OSDFace on LPIPS (-0.011)
and identity (-0.6 degrees), but lose about 1 MUSIQ point and FID (17.06 official vs 17.52 and 17.66). On LFW
(1,711 real low-quality photos, no clean originals) official OSDFace is best on every realism measure (MUSIQ
75.35 vs 73.33 to 73.60). The fine-tunes trade a little realism for faithfulness; they do not win on both.

## Stage 3: Deployment

<p align="center"><img src="docs/readme/demo_page.jpg" width="640" alt="Demo page restoring an example face"></p>

Two evaluated configurations ship, nothing new:
- **Faithful:** the 3D-loss fine-tune (weight 0.3, t = 399, bf16).
- **Realistic:** official OSDFace (fp32) plus the timestep rule.

How it is served:
- **Weights bundle** (about 4.3 GB): merged UNet, VAE, codebook encoder, LoRA, rule, MUSIQ and face-landmark
  weights, plus 9 reference faces, with a `manifest.json` holding the sha256 of every file. The exporter
  reloads the bundle with the server's own loader before it ships.
- **FastAPI service** (`deploy/server/`): demo page, `/health`, `/api/restore` (JSON) and `/api/restore.png`.
  Face detection and FFHQ-style alignment, paste-back into the full photo, rate limits (6 requests per minute
  per visitor, 300 per day), upload size limit, photos kept in memory only. Packaged with Docker: the live GPU
  service on Modal is built from the repo's own `deploy/server/Dockerfile`, so the same image also runs with
  `docker run --gpus all`.
- **Modal serverless GPU:** L4 by default with A10G as fallback, at most one container, stops after 60 s idle.
  A small CPU function serves the page instantly; the GPU warms up (landmarks, MUSIQ, one restore per mode)
  before reporting ready.
- **Reference check:** on each GPU type, the server must reproduce the saved research outputs of the 9 reference
  faces at 30 dB PSNR or more. PyTorch passed 9/9 on L4 and on A10G.
- **ONNX and TensorRT:** each part (VAE encoder, VAE decoder, both UNets) is exported to ONNX and compared with
  PyTorch in ONNX Runtime; export is refused above a 1e-2 max relative difference (actual: 1e-4 or less).
  TensorRT 10.3 engines are used for a mode only if that mode passes the reference check on that GPU type,
  and only on the exact GPU model they were built on (a plan built on an A10G hung on an A10, which shares its
  compute capability; the server now falls back to PyTorch instead). The TensorRT check passed 9/9 on L4
  (faithful 46.6 to 51.6 dB, realistic 85.5 to 89.0 dB) and on A10G (46.5 to 51.7 dB, 85.3 to 88.8 dB).

**Latency on one L4** (n = 30 requests, face alignment off; realistic includes the MUSIQ score):

| Backend | Faithful p50 / p95 | Realistic p50 / p95 |
|---|---|---|
| PyTorch | 374 / 379 ms | 442 / 445 ms |
| TensorRT, research precision (bf16 / fp32) | 348 / 352 ms | 427 / 434 ms |
| TensorRT fp16, behind a quality gate | **166 / 171 ms** | **180 / 183 ms** |

Keeping the research precision gave only 3 to 7%. Switching every engine to fp16 made both modes about 2.3 to
2.5 times faster than PyTorch. The fp16 engines are used only because they passed a quality gate stricter
than the deploy check: every reference face must still match the saved research output at 35 dB PSNR or
more, with no NaN or Inf values (min 46.4 dB faithful, 48.2 dB realistic). On the 10 example faces the fp16
output matches the research-precision output at 42 dB or more (mean 48 dB). Most of the saving came from the
VAE encoder and decoder (about 240 ms down to about 95 ms per face).

The server picks per mode: fp16 if its gate passed on that exact GPU model, else research precision, else
PyTorch. On an A10G, PyTorch takes 277 / 278 ms (faithful) and 340 / 340 ms (realistic).

**Load test of the live service** (2026-12-09, over the internet; Modal gave an A10G, which runs the
research-precision engines): cold start from zero to first result 34 to 77 s; warm requests 532 ms p50 end to
end (203 ms of it on the GPU, the rest is upload, PNG encoding and download); throughput levels off at about
4.6 images/s with one container, as expected for one GPU serving one request at a time. GPU cost is about
$0.06 per 1,000 images at full use on the A10G and about $0.03 to $0.04 on an L4 with the fp16 engines. For a
demo with occasional visitors, cold starts and the 60 s idle time dominate the cost, not the model. Details and
arithmetic: [docs/loadtest.md](docs/loadtest.md).

## Repository map

| Folder | Contents |
|---|---|
| `hqprompt/` | Research code: OSDFace loading, prompt and codebook modules, fine-tuning, losses (incl. the 3D loss), inference, evaluation and metrics, probes, timestep rule |
| `jobs/` | Batch scripts for the Boston University SCC GPU cluster (setup, training, evaluation, probes, bundle export) |
| `deploy/` | `export_bundle.py` (weights bundle), `server/` (FastAPI app, pipeline, Dockerfile, reference check, benchmark), `modal_app.py` (Modal deployment), `trt/` (ONNX export and TensorRT engines) |
| `tests/` | pytest suite (research code and deployment, using tiny models where possible) |
| `docs/` | Code design notes and the images in this README |

Run the server locally (needs a GPU with bf16 and the weights bundle):

```bash
pip install -r deploy/server/requirements.txt
BUNDLE_DIR=/path/to/bundle uvicorn deploy.server.app:app --host 0.0.0.0 --port 8000 --workers 1
# or: docker build -f deploy/server/Dockerfile -t face-restore .
#     docker run --gpus all -p 80:8000 -v /path/to/bundle:/bundle:ro face-restore
```

Deploy on Modal (weights uploaded once to the volume `face-restore-bundle`):

```bash
modal run deploy/modal_app.py::check        # reference check on the deployment GPU
modal deploy deploy/modal_app.py            # public web app
MODAL_GPU=L4 modal run deploy/modal_app.py::build_trt   # optional: ONNX + TensorRT engines
```

## Limitations

- The model invents plausible detail (skin texture, text on clothing). The output is not evidence of what a
  person looks like. Do not use it for identification.
- All gains are small: tenths of a degree out of about 31 degrees of remaining identity error.
- The timestep rule helps good photos only, and costs 0.1 to 0.4 MUSIQ on mildly damaged ones. It was not
  tested with the faithful model, so it is not applied there.
- The fine-tunes cost 1 to 2 MUSIQ points of realism, and the CelebA damage is my own synthetic version.
- Research and non-commercial use only: FFHQ is licensed CC BY-NC-SA 4.0, and the other datasets and weights have their own terms.

## Credits

OSDFace (Wang et al., CVPR 2025) for the base model and weights; Stable Diffusion 2.1 (Stability AI); FFHQ
(NVIDIA, CC BY-NC-SA 4.0); CelebA; LFW; D3DFR (Deng et al., CVPRW 2019) for the 3D face network; MUSIQ and
other metrics via pyiqa (IQA-PyTorch); ArcFace for identity. CRAFT was a team project with Hanna Tadesse,
Neha Nikam, Samhita Ghanta and Samyuktha Kathirvel.
