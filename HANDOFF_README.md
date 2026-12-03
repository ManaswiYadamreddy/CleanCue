# CleanCue: handoff README

**Read this first in a new session.** This file covers the whole project: what we set out to do, how it is built, every experiment, every result, what the results mean, and a slide-by-slide guide to the final presentation. It was written on 2026-12-02, after all experiments finished.

The user's next request will probably be **"explain each slide of the final presentation to me one by one"**. Section 11 is written for that. The deck is `~/Downloads/CleanCue_final_presentation.pptx`. Read its text and speaker notes with the pptx skill (`scripts/slide_text.py`), and render it to images if you need to see a slide.

---

## 0. Rules for working in this project (from the user; they override everything)

- **No git operations at all.** Don't branch, commit or push. The user does all git work from the Mac, then runs `git pull` in the SCC clone.
- **SCC writes only** inside `/projectnb/cs599bg/manaswi/CleanCue/work/` (plus `env/`). `craft/ivc_checkpoints` and `craft/data` are read-only. Never touch other users' folders or `/projectnb/cs585`.
- **No GPU or heavy work on the login node.** Show each job script and get approval before telling the user to run it. The user picks the GPU; never hard-code a GPU type.
- Report failed checks as failures and never loosen a check.
- SSH is read-only: `ssh -o BatchMode=yes scc '...'`. It works only while the user's tunnel (`ssh -fN scc`) is open.
- Give the user single command blocks, with no `cd` and no tmux.
- Treat the user's personal information as private.
- `CLAUDE.md` in the repo holds the operational rules, SCC layout, environment fixes and run-status table. This file is the narrative and results companion to it.

---

## 1. The project in one paragraph

**Course:** CS 599 Deep Visual Generative Models, Fall 2026 (BU). **Title in the proposal:** *Faithful One-Step Face Restoration*.

The base model is **OSDFace** (CVPR 2025), a one-step diffusion face restorer. It runs Stable Diffusion 2.1 plus a LoRA for **one UNet step at t = 399** and prompts the UNet with codebook codes taken from the degraded face. We proposed two fixes:

- **Proposal 1:** prompt with codes from a codebook learned on **clean (HQ)** faces instead of degraded (LQ) faces, predicted from the LQ face at test time. The aim is a more informative prompt.
- **Proposal 2:** add a **3D facial-structure loss** (D3DFR identity and expression coefficients) during fine-tuning, so the restored face keeps its true shape and identity.

**Outcome:**
- **Proposal 1 is a negative result.** Even the oracle version, which uses true HQ codes from the clean image, gives no useful gain. We then found out *why*. OSDFace's code tokens are about 39× smaller than the text tokens SD-2.1 was trained with, so cross-attention is nearly uniform and simply averages the codes. Which codes you give barely matters. Even the best possible per-face mix of real codes could only gain 0.007 LPIPS, yet a free (non-code) prompt can reach 65% of a direct latent edit. The bottleneck is the prompt pathway and the code vocabulary, not the information in the codes.
- **Proposal 2 works, modestly.** Identity improves (Deg −0.22°, replicated on 2 seeds, with a dose-response), with a small realism cost (MUSIQ −0.08 to −0.16). LMD did not change significantly.

---

## 2. Background you need to explain the slides

### 2.1 OSDFace pipeline
1. **LQ face** (512×512) → **VQ encoder + LQ codebook** (the "visual representation embedder", VRE). It gives code indices; the codebooks are 1024 × 512-d.
2. The codes become **77 prompt tokens** (512-d each), padded with a "padding" token. They are projected 512 → 256 → 1024 (TokenProjection, SiLU) to match the CLIP text-embedding width SD-2.1 expects.
3. Separately, the LQ face goes through the **VAE encoder**. That latent z_lq is fed in **as if it were the noisy latent z_t at t = 399**; no noise is added.
4. **SD-2.1 UNet + official LoRA**, one step: it predicts noise ε̂. Then x0 = (z − √(1−ᾱ)·ε̂)/√ᾱ.
5. **VAE decoder** → restored HQ face.

The official prompt is a **position-free bag of codes**: the 77 tokens have no positional encoding. On our val set there are about 156 distinct codes in use, and shuffling the codes keeps 65% of them in place.

### 2.2 Datasets and splits
- FFHQ 70k at 512×512: HQ in `craft/data/train/images512x512`, LQ in `craft/data/train/LQ_images_512x512` (the official OSDFace degradation).
- `work/splits.json` (seed 0, random permutation): **pred_train 59,000** (for the code predictor), **ft_train 10,000** (fine-tuning), **val 500** (every evaluation), spare 500.
- The proposal planned CelebA-Test and LFW. These were **not reached**, and everything is evaluated on the 500-face FFHQ val split.

### 2.3 Metrics (all on 500 val faces, via pyiqa 0.1.12 / facexlib)
| Metric | Meaning | Better |
|---|---|---|
| LPIPS | Learned perceptual distance to ground truth (AlexNet features) | lower |
| DISTS | Structure + texture perceptual distance to GT | lower |
| **Deg** | Angle in degrees between ArcFace embeddings of output and GT (identity) | lower |
| LMD | Mean landmark distance (FAN detector), output vs GT (geometry) | lower |
| MUSIQ | No-reference image quality (realism), about 0–100 | higher |

- **Statistics:** paired bootstrap over the 500 faces, 10k resamples, 95% CI. A difference is "significant" if the CI excludes 0.
- **No FID:** 500 faces is too few.

### 2.4 The seven "rows" (results table design, from `plan.md` §6)
| Row | Prompt | Fine-tuned | 3D loss | Purpose | Status |
|---|---|---|---|---|---|
| 1 | LQ codes (official, 77 tokens) | no | no | official OSDFace | done |
| 2 | LQ codes | yes | no | fair baseline | done, 2 seeds |
| 3 | none (learned constant tokens) | yes | no | does the prompt matter? | done |
| 4 | true HQ codes (from the clean image) | yes | no | upper bound for P1 (not a method) | done → gate NO-GO |
| 5 | predicted HQ codes | yes | no | Proposal 1 | **not run** (gate failed) |
| 6 | LQ codes | yes | yes (λ = 0.1, 0.3) | Proposal 2 | done, 2 seeds |
| 7 | predicted HQ codes | yes | yes | both | **not run** |

Rows 2–7 share the same setup: data (ft_train), 10k steps, batch 2, LR, a new LoRA (rank 16 on to_q/k/v/out.0, added on top of the merged official LoRA), and 256 prompt tokens (16×16) with learned positions, trained in bf16. Only the prompt content or the loss differs.

**Training loss:** MSE 1.0 + EA-DISTS 1.0 + ArcFace identity 0.1 + **anchor 1.0** (latent MSE to the official model's output) + λ·structure (Proposal 2). Gradients flow through the frozen VAE decoder; there is no GAN.
- **Frozen:** HQ/LQ encoders, both codebooks, the UNet with the official LoRA merged, the VAE.
- **Trained:** the new LoRA and the prompt projection (plus the code predictor for row 5, never trained).

**Go / no-go gate (before building row 5):** row 4 must beat **both** rows 2 and 3 on at least 2 of LPIPS / Deg / LMD (CI excludes 0), with MUSIQ not clearly worse. If the oracle can't win, a predictor can't either.

### 2.5 History and prior work (from the proposal deck `~/Downloads/proposal_final (1).pptx`)
- **CRAFT (Spring 2026, earlier project):** a region-aware codebook (one codebook per facial region) on a *re-implemented* OSDFace. It gave better FID and sharper texture but **worse identity and landmarks** (Deg, LMD).
- Our re-implementation was far from the paper: CelebA-Test LPIPS 0.536 vs 0.337 official, FID 108 vs 45. That is why this project fine-tunes **from the official OSDFace checkpoints** instead.
- The proposal's reasoning: OSDFace's own Table 4 shows a constant prompt gives FID 45.40 vs 41.95 with the full VRE, so the prompt carries little information. We hypothesised this was because "codes learned on degraded faces describe the damage". **This hypothesis was ruled out**: row 4 with true clean codes doesn't help either.
- The proposal also listed stretch goals: K-sample uncertainty maps, token-reliability gating, region-aware HQ variant. **None were done.**

---

## 3. Repository layout (`/Users/manaswiyadamreddy/Documents/CleanCue`, cloned on SCC at `/projectnb/cs599bg/manaswi/CleanCue`)

- `plan.md`: research plan (spec). `docs/code_plan.md`: code design. `CLAUDE.md`: rules, SCC layout, environment fixes, run status.
- `hqprompt/` (Python package):
  - **Model and data:** `osdface.py` (load OSDFace, merge LoRA), `vre.py` (VQ encoders/codebooks), `prompt.py` (prompt encoders: official / lq / hq_true / hq_pred / null), `data.py`, `build_cache.py` (cached latents and prompts), `paths.py` (paths, write guard `assert_writable`, `safe_torch_load`), `common.py`, `_steps.py`.
  - **Checks:** `check_500.py` (checks C1–C3).
  - **Training:** `finetune.py` (LoRA fine-tune), `losses.py` (MSE, EA-DISTS, ArcFace, anchor), `structure_loss.py` (D3DFR loss, Proposal 2), `train_predictor.py` (HQ-code predictor, unused).
  - **Inference and evaluation:** `infer.py` / `infer_official.py` (inference; official prompt variants normal/shuffled/zero_code/zero_embed; `--timestep`), `evaluate.py` (score / compare / diff), `metrics/` (iqa, identity, landmark, fid).
  - **Overnight analyses:** `degrade.py` (severity ladder), `vae_bound.py` (VAE ceiling), `lora_interp.py` (exact LoRA interpolation), `overnight_report.py`, `panels.py` (face comparison panels).
  - **Probes A/B/C:** `probe_common.py` (shared helpers), `attn_probe.py` (A), `invert.py` (B), `eps_probe.py` (C).
- `jobs/*.sh`: one script per step (setup_env, prefetch_models, check_500, build_cache, verify_cache, smoke, finetune, infer, infer_official, evaluate, gate, structure_ratio, check_d3dfr, prefetch_d3dfr, overnight, panels, probes_abc, train_predictor). `env.sh` sets paths and caches.
- `tests/`: pytest suite with dry-run models. The last full run was 124 passed, 3 skipped (2026-11-29); `tests/test_probes.py` has 15 passing tests (2026-12-02).
- **Environment (SCC):** Python 3.10, torch 2.4.0+cu121, diffusers 0.27.2, transformers 4.37.2, peft 0.12.0, pyiqa 0.1.12. Conda env at `CleanCue/env`. The fixes for known environment problems are listed in CLAUDE.md.

**SCC outputs** (all under `work/`):
- **Training and inference:** `runs/<prompt>_l3d<L>_s<seed>/` (checkpoints and outputs), `outputs/official/...` (official-model outputs), `sweep/` (severity-ladder inputs).
- **Evaluation:** `eval/rowN/{summary.json, per_image.csv}`, `eval/*_vs_*.json` (paired bootstrap comparisons), `eval/diag/` (output-difference diagnostics), `eval/overnight_report/report.md` (+ csv/png), `eval/tsweep/`, `eval/sweep/`, `eval/interp/`, `eval/vae_bound/`.
- **Checks, panels and probes:** `checks/` (C1–C3, D3DFR checks), `panels/p1`, `panels/p2` (face panels), `probes/{attn,eps,invert}/summary.json`.

---

## 4. Timeline of what was done

| Date | What |
|---|---|
| 2026-11-26 | Environment built on SCC; prefetch; **checks C1–C3** (pass); cache built and verified (100/100). |
| 2026-11-27 | Smoke test (pass, peak 20 GB, 2.39 it/s on L40S); **rows 2/3/4** fine-tuned (10k steps), inferred, scored → **gate NO-GO**. |
| 2026-11-29 | **Diagnosis:** official prompt variants (shuffled / zero_code / zero_embed) barely change outputs. **Proposal 2:** D3DFR prefetch and check, structure-ratio λ choice, smoke, **row 6** (λ = 0.1 and 0.3, seed 0, on an A40). |
| 2026-11-30 | Seed 1 for rows 2 and 6 (Deg gain confirmed). **Overnight analyses** (about 9 h): VAE ceiling, severity sweep, anchor-free rows, LoRA interpolation, official timestep probe. Ideas review → `~/Downloads/dgm_project_ideas.md`. |
| 2026-12-02 | **Probes A/B/C** (one L40S job, 62 min, 0 failures). Final presentation built. |

**Other documents** (in `~/Downloads`):
- `dgm_project_ideas.md`: idea list. A/B/C come from its Tier 1; A came from `dgm_ideas_verification.md` and B/C from `dgm_ideas_new.md`.
- `CleanCue_technical_report.pdf`, `CleanCue_progress_report.pdf`, `CleanCue_results.pptx` / `CleanCue_speaker_notes.pdf` (an earlier results deck), `proposal1_report.md`.
- `proposal_final (1).pptx`: the original proposal.

---

## 5. Sanity checks before training (C1–C3, `work/checks/`)
- **C1 (PASS):** decoding a **clean** face from **HQ** codes beats LQ codes by **+1.45 dB PSNR [1.24, 1.67]** (100 faces). Recommended HQ input mode: `single` normalisation. Image: `checks/c1_grid_clean.png`; its columns are input, HQ-single, LQ-single, HQ-double, LQ-double.
- **Side finding:** on LQ inputs, the HQ branch also reconstructs better (23.1 vs 21.9 dB).
- **C3:** a linear probe predicts the HQ code at each position from LQ features with **top-1 0.361 / top-5 0.744**. Baselines: 0.010 (global mode), 0.073 (per-position mode), 0.126 (nearest HQ code).
- **Conclusion:** HQ codes carry more information and are partly predictable, so the premise of Proposal 1 looked sound.

---

## 6. Proposal 1 results (rows 2/3/4) and diagnosis

| | LPIPS ↓ | DISTS ↓ | Deg ↓ | LMD ↓ | MUSIQ ↑ |
|---|---|---|---|---|---|
| Row 2 (LQ codes) | 0.2408 | 0.1361 | 31.62 | 4.67 | 74.28 |
| Row 3 (no prompt) | 0.2407 | 0.1362 | 31.62 | 4.67 | 74.24 |
| Row 4 (true HQ codes) | 0.2397 | 0.1356 | 31.61 | 5.49 | 74.22 |
| VAE ceiling (HQ → VAE → HQ) | 0.0374 | 0.0356 | 4.56 | 2.82 | 73.45 |

**Gate, row 4 minus row 2** (paired bootstrap):

| Metric | Mean diff | 95% CI | Result |
|---|---|---|---|
| LPIPS | −0.0011 | [−0.0014, −0.0009] | win, but tiny |
| Deg | −0.013 | [−0.029, 0.003] | no win |
| LMD | +0.83 | [−0.01, 2.17] | no win (driven by 2 detector outliers, faces 13195 and 47720) |
| MUSIQ | −0.055 | [−0.081, −0.029] | clearly worse |

Against row 3, LPIPS is −0.0010 (a win); nothing else wins. **NO-GO** under both the strict and lenient rule (1 joint win, 2 needed).

**Diagnosis** (mean LPIPS *between two output sets* for the same inputs; `eval/diag`):

| Comparison | LPIPS between outputs |
|---|---|
| Official: normal vs shuffled codes | **0.002** |
| Official: normal vs zero_code (all codes = padding) | 0.008 |
| Official: normal vs zero_embed (whole prompt = 0) | **0.022** |
| Row 2 vs row 3 | 0.003 |
| Row 2 vs row 4 | 0.004 |

For scale, the error to ground truth is about 0.24, so the prompt changes the output 10–100× less than the remaining error. Row 2 vs row 3 differs by at most 0.003 LPIPS on any single image. **Conclusion:** OSDFace largely ignores which codes are in the prompt, and Proposal 1 as designed is a negative result.

---

## 7. Proposal 2 results (row 6, D3DFR structure loss)

**Method:**
- D3DFR (Deep3DFaceRecon, `epoch_20.pth`, a ResNet-50 regressor of 257 3DMM coefficients) is kept frozen.
- Loss = λ·(1 − cos) on the identity (80) and expression (64) coefficients of output vs GT.
- Both images get the same **fixed FFHQ-512 → 224 crop**. No Basel Face Model is needed.
- The weights are the HuggingFace copy redistributed by SadTalker, verified by sha256. LAFR (arXiv 2505.23462) already uses a D3DFR loss, so we do **not** claim the loss is new.

**Checks (A40):**
- GT vs GT loss is 2e-7.
- Widening the jaw by 4 / 8 / 16% gives loss 0.0008 / 0.0031 / 0.0113, above identical for every face.
- The fixed crop agrees with a per-image crop: cosine 0.983 (identity) / 0.991 (expression), with 0 landmark failures.
- Cost: +126 ms/step and +1.2 GB.
- **Choosing λ:** the ratio of structure-loss to base-loss gradients (median 1.34 at init, 1.66 at the row-2 checkpoint) gave λ = 0.1 (~17% of the gradient) and λ = 0.3 (~50%).
- Structure loss on real outputs is about 0.2, vs 0.011 for a 16% jaw warp.

**Results (paired vs row 2, 95% CI):**

| Comparison | Deg | MUSIQ | LPIPS | DISTS | LMD |
|---|---|---|---|---|---|
| λ 0.1, s0 | −0.113 [−0.134, −0.093]* | −0.068* | −0.0002* | n.s. | n.s. |
| λ 0.3, s0 | **−0.223 [−0.259, −0.188]*** | −0.156 [−0.177, −0.136] | −0.0004* | n.s. | +0.82 n.s. |
| λ 0.3, s1 vs row 2 s1 | −0.223 [−0.260, −0.187]* | −0.083 | −0.0003* | −0.0001* | n.s. |
| row 6 s0 vs row 2 s1 (cross-seed) | −0.221 | −0.111 | −0.0003* | | n.s. |
| **Seed noise: row 2 s1 vs s0** | −0.002 [−0.016, 0.012] | −0.045 (sig.) | | | |

\* = 95% CI excludes 0; n.s. = not significant.

**Interpretation:**
- There is a dose-response (bigger λ, bigger Deg gain), it replicates across seeds, and it sits well outside seed noise (about 15× the noise CI half-width).
- The MUSIQ drop is real but small; seed and GPU noise alone moves MUSIQ by about 0.045.
- LMD does not move.
- Row 6 seed 0 ran on an A40, while row 2 seed 0 ran on an L40S; the all-A40 seed-1 comparison agrees.
- Training structure loss stayed roughly flat (0.19 → 0.18), which is within batch-2 noise.
- **Against the proposal's expected outcome** ("lower LMD and Deg at roughly unchanged MUSIQ"): Deg is met, LMD is not, and MUSIQ shows a small drop. Proposal 2 pushes identity in the direction CRAFT lacked.

---

## 8. Overnight analyses (2026-11-30): testing simple explanations for the null result

The source is `work/eval/overnight_report/report.md`.

1. **VAE ceiling:** pushing the clean face through the VAE alone gives LPIPS 0.037 and Deg 4.56, vs row 2's 0.241 and 31.6. **The VAE is not the bottleneck.**
2. **Severity sweep:** our own ladder (blur σ / downscale / noise / JPEG quality) on top of the training degradation (sev0):

   | Level | Blur σ | Downscale | Noise | JPEG |
   |---|---|---|---|---|
   | sev1 | 1 | 2× | 3 | 90 |
   | sev2 | 2 | 4× | 8 | 70 |
   | sev3 | 4 | 8× | 12 | 50 |
   | sev4 | 6 | 12× | 18 | 40 |
   | sev5 | 8 | 16× | 25 | 30 |

   - The prompt's effect grows a little on harder inputs (official real vs zero prompt: 0.006 at sev1 → 0.039 at sev5).
   - Code identity never matters: real vs shuffled stays ≤ 0.0043, and row 2 vs row 4 ≤ 0.0065.
   - Row 6's Deg gain holds at every level (−0.15 to −0.25).
   - **"The input is too informative" is ruled out.**
3. **Timestep probe** (official model run at t ≠ 399):

   | t | 99 | 199 | 299 | 399 | 499 | 599 | 799 |
   |---|---|---|---|---|---|---|---|
   | LPIPS | 0.447 | 0.312 | 0.251 | 0.255 | 0.294 | 0.347 | 0.458 |
   | MUSIQ | 25.0 | 49.3 | 70.7 | 75.5 | 74.4 | 70.7 | 61.2 |
   | Prompt effect (normal vs zero_embed LPIPS) | 0.004 | 0.009 | 0.016 | 0.022 | 0.025 | 0.025 | 0.021 |

   - t = 399 is near-optimal. Small t barely changes the input (it stays blurry); large t hallucinates.
   - The prompt matters little at every t.
4. **Anchor-free fine-tunes** (`--w_anchor 0`):
   - Row 2 and row 4 outputs differ by **0.0218** LPIPS without the anchor vs 0.004 with it: **6× more prompt effect**.
   - Row 4 vs row 2 without the anchor: LPIPS −0.0018*, DISTS −0.0008*, Deg n.s., MUSIQ n.s.
   - Dropping the anchor itself (row 2): LPIPS −0.0033*, Deg −0.378*, but MUSIQ −0.278.
   - **The anchor loss (w = 1) pulls every fine-tune towards the prompt-ignoring official model.** This is a partial cause.
5. **Exact LoRA interpolation** between row 2 (α = 0) and row 6 (α = 1), extrapolated to α = 2 (seed 1):
   - Deg: 31.61 → 31.54 → 31.48 → 31.43 → 31.39 → 31.34 → 31.33
   - MUSIQ: 74.24 → 74.04

   Sanity check: α = 0 and α = 1 reproduce rows 2 and 6 (0.001 LPIPS). This gives a smooth identity-vs-realism dial; extrapolating beyond λ = 0.3 adds little.

---

## 9. Probes A / B / C (2026-12-02): finding the actual cause

The job was `bash jobs/probes_abc.sh` (one L40S, 62 min, 0 failures). Outputs are in `work/probes/{attn,eps,invert}/`. Each probe had its prediction written before the run.

### A: cross-attention mechanism (100 val faces; `attn_probe.py`)
- **Token sizes (rms):**

  | Token | rms |
  |---|---|
  | CLIP text tokens | 1.05 |
  | CLIP BOS (start) token | 0.54 |
  | **OSDFace code tokens** | **0.027** |
  | Padding token | 0.018 |
  | Row 2 learned tokens | **0.027** (never grew) |

  Code tokens are about 39× smaller than CLIP tokens. Their keys (W_k·c) are about 30× smaller too.
- **Attention flatness** (entropy ÷ max entropy; 1 = uniform):

  | Prompt | Flatness |
  |---|---|
  | Official prompt | **0.97** (15 of 16 attn2 layers above 0.95) |
  | Zero prompt | 1.00 |
  | Prompt ×3 | 0.89 |
  | Prompt ×10 | 0.68 |
  | Prompt ×30 | 0.47 |
  | CLIP "" | 0.12 |
  | CLIP "a face" | 0.14 |

  Nearly uniform attention means each layer just **averages** the code tokens.
- **Cross-attention output ÷ residual stream:** 0.09 with the code prompt vs 0.30 with CLIP prompts.
- **Exact ablations:**
  - Zero prompt ≡ replacing attn2 by its output bias (max |Δx0| = 0.0, an exact sanity check).
  - LPIPS vs the official output: shuffled 0.002, zero prompt 0.023, attn2 removed entirely 0.070, CLIP "a face" 0.158, CLIP "" 0.164.
  - LPIPS to GT: official 0.259, zero 0.258, attn2 removed 0.269, CLIP 0.298–0.308. The LoRA is adapted to the tiny-prompt regime.
- **Prompt gain sweep** (prompt × g before cross-attention, official model; the prediction was supported):

  | Gain | Real vs shuffled LPIPS | Change in LPIPS to GT vs ×1 |
  |---|---|---|
  | ×1 | 0.002 | 0 |
  | ×3 | **0.016 (8×)** | +0.005 |
  | ×10 | 0.088 (44×) | +0.145 (breaks) |
  | ×30 | 0.036 | +0.388 |

  Row 2 shows the same pattern.
- **Meaning:** the UNet *can* tell codes apart if they arrive loudly enough; at the trained scale it can't.

### B: prompt inversion vs latent inversion (32 val faces, 100 Adam steps, lr 1e-2, bf16; `invert.py`)
Each method is optimised **per face against the ground truth** (an oracle and upper bound), starting from LPIPS 0.234.

| Method | LPIPS gain | Share of free latent |
|---|---|---|
| Free latent edit | 0.181 | 100% |
| Latent with ‖δz‖ ≤ 0.1‖z‖ | 0.165 | |
| **Free prompt** | **0.118** | **65%** (tokens grow to rms 0.25, ~10× the code tokens) |
| Prompt, each token capped at the face's largest official token norm | 0.051 | 28% |
| One shared "universal" prompt trained on 400 ft_train faces, tested on val | 0.017 | 10% |
| **Best mix of real codes** (softmax over the 156 val codes + zero, through the frozen projection) | **0.007** | **4%** |

- Verdict: "capable" (free prompt > 0.03), not "collapse", not "starved by scale".
- **Meaning:** the prompt channel can steer the output a lot, but only once it leaves the code space. The code vocabulary caps any HQ-code prompt at about 0.007, which explains row 4's 0.001.
- **Caveat:** small (32 faces), optimises LPIPS directly (it may partly overfit LPIPS), and DISTS / images were not checked.

### C: ε̂_t timestep probe (100 val faces; `eps_probe.py`)
Drift = ‖ε̂_t − ε̂_399‖ / ‖ε̂_399‖, using the cached mean latents.

| Model | t = 99 | 199 | 299 | 499 | 599 | 799 |
|---|---|---|---|---|---|---|
| Official | 0.50 | **0.32** | 0.15 | 0.14 | 0.24 | 0.39 |
| Base SD-2.1 (no LoRA) | 0.80 | 0.47 | 0.21 | 0.16 | 0.28 | 0.45 |

Row 2 is almost the same as official.

- **Prediction** (official drift < 0.1 within ±200 of 399, base > 0.3): **not supported**. Fine-tuning reduced t-sensitivity only partly.
- **Prompt effect on ε̂** (c vs null, relative):
  - official 0.089 at t = 399;
  - base SD with the code prompt 0.003 (base ignores the tiny tokens);
  - base SD with CLIP "" vs zero 0.069.

  So OSDFace's LoRA learned to react about 30× more to the code tokens, but (per A) mostly to their *presence*, not their content.
- **Prompt effect in images:** at most 0.026 LPIPS at any t.
- The probe reproduces the earlier timestep sweep (`eval/tsweep`) with correlation 0.9999998 over 100 faces.

### Candidate causes, summarised (this is deck slide 21)

| # | Candidate cause | Test | Verdict |
|---|---|---|---|
| 0 | The codes describe the damage (the proposal's diagnosis) | Row 4 | **Ruled out** |
| 1 | The input is so informative the prompt isn't needed | Severity sweep | **Ruled out** |
| 2 | The UNet ignores t / the prompt | Probe C | **Not supported** |
| 3 | The anchor loss pins fine-tunes to OSDFace | Anchor-free rows | **Partly** (6×) |
| 4 | The code tokens are too quiet for cross-attention | Probe A | **Supported** |
| 5 | The channel works but real codes can't use it | Probe B | **Supported** |

---

## 10. Overall conclusions, limitations, next steps

**Takeaways:**
1. Proposal 1 is a negative result, now explained: the code tokens are about 39× too quiet, attention averages them, and the best real-code mix is capped at 0.007 LPIPS.
2. Proposal 2 works modestly: Deg −0.22°, 2 seeds, MUSIQ −0.08 to −0.16, with a smooth trade-off.
3. The prompt is a usable control channel if it can grow: a free prompt reaches 65% of a latent edit, and one shared learned prompt beats per-face code choice.
4. The anchor loss locks fine-tunes onto OSDFace's behaviour; without it, prompt effects are 6× larger.

**Limitations:**
- One base model, one dataset (FFHQ val 500) plus our own severity ladder. No CelebA-Test, LFW or FID.
- Effects are small (3rd–4th decimal), handled with paired CIs and second seeds.
- Probe B is an oracle on 32 faces.
- GPU mix (L40S vs A40).
- Rows 5 and 7 were not run.

**Next steps:**
- A learned free prompt (not tied to codes, allowed to grow), starting from the universal prompt.
- Training with a ~3× prompt gain.
- An anchor-weight sweep.
- Proposal 2 on CelebA-Test / real LQ, plus a perceptual term to recover MUSIQ.

---

## 11. Slide-by-slide guide to `~/Downloads/CleanCue_final_presentation.pptx` (45 slides)

The deck is plain (white background, minimal styling); the user will restyle it. It was built on the course template (`~/Downloads/Final Project Presentation template.pptx`). Every content slide has speaker notes. The charts are native PowerPoint charts with the numbers from sections 5–9. Face images come from SCC (`work/panels`, `work/probes/attn/samples`, `work/sweep`, `work/outputs`).

- **1–7: course template slides, kept unchanged.** They are the course's instructions: project overview, literature, approach, experiment design, experiment results, marked "Template. Don't edit."
- **8: Title.** "Faithful One-Step Face Restoration: what we set out to fix, and what we found" (name from git user; check the spelling).

**Setup**
- **9: Project overview.**
  - The teaser grid shows HQ / LQ / OSDFace output for 3 faces.
  - The objective is quoted from the proposal.
  - **Problem 1 → Proposal 1** (blue) and **Problem 2 → Proposal 2** (green). That colour code runs through the whole deck.
- **10: How OSDFace works.** The pipeline diagram from §2.1, with where P1 (swap the codebook) and P2 (loss on the output) plug in. The footer gives the training loss and what is frozen vs trained (§2.4).
- **11: Literature table (from the proposal):**
  - one-step diffusion (OSDFace, OSEDiff, HonestFace);
  - multi-step (PGDiff, DifFace, DiffBIR);
  - HQ-codebook priors for P1 (VQFR, RestoreFormer, CodeFormer, DAEFR);
  - 3D face priors for P2 (D3DFR, Hu et al., SGPN, LAFR).
- **12: Approach.**
  - The core ideas, input/output, and the evaluation table (§2.3).
  - What changed from the proposal: official checkpoints instead of a re-implementation; FFHQ val instead of CelebA-Test/LFW; no region-aware variant or stretch goals.
  - The alternatives (the rows) and the go/no-go gate.
- **13: Experiment design.** The 7-row table (§2.4), with status colours.
- **14: From plan to findings.** A timeline of boxes (Goal → Checks → P1 oracle (red) → Diagnosis → P2 (green) → Why? (1), (2)) plus the dated bullets from §4.

**Proposal 1: goal and finding**
- **15: Section header.** "Expected (proposal): the clean-code prompt beats the official LQ prompt; if not, a clean negative result."
- **16: Why we expected HQ codes to help.** A crop of the C1 grid (clean face / decoded from HQ codes / decoded from LQ codes) and the C1/C3 numbers (§5).
- **17: Rows 2/3/4 table and gate table, NO-GO.** Bar charts of LPIPS and Deg (§6). The VAE ceiling row is included for scale.
- **18: Face panel.** HQ, LQ, Official, Rows 2/3/4, and |row 4 − row 2| × 8, which is almost black. Random val faces, with per-image metrics under each.
- **19: Diagnosis.**
  - A horizontal bar chart of output changes (0.002 / 0.008 / 0.022 / 0.003 / 0.004) vs the error to GT (0.241).
  - A montage: GT, real codes, shuffled, zero prompt, and diff maps.
  - The closing line: "Problem 1 is real, but clean codes do not fix it. What is causing it?"

**Proposal 1: what is causing it**
- **20: Section header.**
- **21: Six candidate causes**, each tested (the table at the end of §9). This is the roadmap for slides 22–29.
- **22: Harder inputs.** A severity montage (LQ / Official / Row 2 at sev0–5 for one face) and a line chart of the prompt effect vs severity. Bullets cover the VAE ceiling (§8.1–8.2).
- **23: Timestep.**
  - Montage: GT + official outputs at t = 99…799.
  - Three line charts: LPIPS vs t, MUSIQ vs t, and prompt effect vs t (§8.3 and probe C's image-space prompt effect).
- **24: Anchor loss.** A bar chart (0.004 vs 0.022) and a table of the anchor-free comparisons (§8.4).
- **25: A, token sizes and attention flatness.** Two horizontal bar charts (§9 A).
- **26: A, gain sweep.**
  - Montage: real / shuffled / diff × 8 at gains ×1, 3, 10, 30 for face 00221.
  - A line chart of the shuffle effect vs the quality loss.
- **27: A, ablations.**
  - Montage: GT, official, zero prompt, cross-attn removed, CLIP "", CLIP "a face".
  - Two bar charts: change vs official, and LPIPS to GT.
- **28: C.** Drift-vs-t lines (official, row 2, base SD) and prompt effect on ε̂ vs t. Prediction not supported.
- **29: B.** Bars of the LPIPS gain per method, and the mean optimisation curves (free latent, free prompt, capped prompt, real-code mix).
- **30: Proposal 1 verdict.**
  - A chain diagram: code tokens are tiny (0.027 vs 1.05) → attention ~uniform (0.97) → codes get averaged (shuffle 0.002) → better codes can't help (0.007 / 0.001).
  - A bar chart of what the prompt can buy: real-code mix 0.007, shared prompt 0.017, capped prompt 0.051, free prompt 0.118.
  - The point: the fix is a learned prompt that can grow, not cleaner codes.

**Proposal 2**
- **31: Section header.** "Expected (proposal): lower Deg and LMD at roughly unchanged MUSIQ."
- **32: Method.** A strip of D3DFR 224 crops, the loss definition, the sanity checks, λ choice and cost, and a bar chart of loss vs jaw warp (0.0008 / 0.0031 / 0.0113).
- **33: Results.**
  - Bar charts with 95% CI error bars, sign-flipped so that taller is a bigger effect: Deg reduction (0.113, 0.223, 0.223 vs seed noise 0.002) and MUSIQ drop (0.068, 0.156, 0.083 vs noise 0.045).
  - Bullets on dose-response and cost.
- **34: Face panel p2.** The best Deg improvements: HQ, LQ, Official, Row 2, Row 6 λ 0.1, Row 6 λ 0.3, and the diff map. This is a best-case selection; say so.
- **35: LoRA interpolation.** Deg and MUSIQ vs α line charts (§8.5).
- **36: Proposal 2 verdict.** Table of metric / expected / row 6 vs row 2 / seed noise / verdict: Deg met, LMD not met, MUSIQ small drop, LPIPS tiny gain. Ties back to CRAFT's identity problem; LMD is the open question.

**Wrap-up**
- **37: Section header** "Back to the proposal".
- **38: Expected vs found table** for P1 and P2 (problem targeted, expected, found, why).
- **39: Takeaways** (4 numbered points, §10).
- **40: Limitations** (§10).
- **41: Next steps** (4 boxes, §10).
- **42: Backup header.**
- **43: Backup: worst-LPIPS faces** for rows 2–4. Failures are shared across rows (pose, occlusion).
- **44: Backup:** gain sweep on a second face (00314), plus a severity table (LPIPS for LQ / official / row 2 / row 6 and Deg for rows 2 and 6, per sev).
- **45: Backup: metric definitions and setup.**

**Deck build scripts:**
- `build_deck.py` (python-pptx, native charts, reorders slides) and `make_figs.py` (PIL montages).
- Location: `/private/tmp/claude-501/-Users-manaswiyadamreddy-Documents-CleanCue/291032e1-e840-4476-ae2b-9986af5f0dc1/scratchpad/deck/`, a temporary scratch folder that may be gone.
- If you need to rebuild the deck, re-download from SCC: `work/panels`, `work/eval`, `work/checks`, `work/probes`, `work/sweep`, and sample images from `work/outputs` / `work/runs/.../outputs`.

---

## 12. Glossary
- **HQ / LQ:** high-quality (clean) / low-quality (degraded) face.
- **Codebook / codes:** VQ dictionary of 1024 vectors (512-d); each image patch maps to its nearest code.
- **VRE:** OSDFace's visual representation embedder (the VQ encoder and codebook that produce the prompt).
- **LoRA:** low-rank adapter on the UNet's attention projections.
- **Cross-attention (attn2):** where the prompt tokens enter the UNet.
- **Entropy ratio:** attention entropy ÷ log(number of tokens); 1 = uniform.
- **zero_embed:** a prompt of all zeros. **zero_code:** every code set to padding. **shuffled:** codes permuted between positions.
- **Anchor loss:** latent MSE pulling a fine-tune's output towards the official model's output (weight 1).
- **Oracle:** uses ground-truth information unavailable at test time (row 4; the inversions in probe B).
- **ε̂ (eps):** the UNet's noise prediction. **k(t)** = √(1−ᾱ)/√ᾱ converts ε̂ errors into x0 errors (1.161 at t = 399).
- **Gate:** the go/no-go rule before building the HQ-code predictor (row 5).
- **3DMM / D3DFR:** 3D Morphable Model / Deep3DFaceRecon, which regresses identity (80), expression (64), and other coefficients.
