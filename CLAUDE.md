# CleanCue: HQ-code prompts for OSDFace (Proposal 1)

Spec: `plan.md` (research plan) and `docs/code_plan.md` (code design). Only **Proposal 1** is in scope.
The old repo `/Users/manaswiyadamreddy/Documents/CRAFT` is reference only.

## Rules (from the user; these override plan.md)
- **No git operations at all.** Do not branch, commit or push. The user does all git work. Edit the working tree only.
- **Workflow:** the user pushes from the Mac, then runs `git pull` in the SCC clone. Claude does not rsync code to SCC.
- **SCC writes:** write only inside `/projectnb/cs599bg/manaswi/CleanCue/work/` (plus `env/`). `craft/ivc_checkpoints` and `craft/data` are read-only. Never touch other users' folders or `/projectnb/cs585`.
- **No GPU or heavy work on the login node.** Show each job script and get approval before telling the user to run it. Report failed checks as failures and never loosen a check.
- **The user picks the GPU when requesting a session.** Do not hard-code GPU types in the scripts.

## SCC layout
| What | Path |
|---|---|
| Repo clone (HTTPS; SCC has no GitHub SSH key) | `/projectnb/cs599bg/manaswi/CleanCue` |
| Conda env (git-ignored) | `/projectnb/cs599bg/manaswi/CleanCue/env` |
| `HQP_ROOT` write area (git-ignored): cache, runs, outputs, checks, eval, logs, model_cache | `/projectnb/cs599bg/manaswi/CleanCue/work` |
| OSDFace weights (read-only) | `/projectnb/cs599bg/manaswi/craft/ivc_checkpoints/osdface_official/pretrained` |
| Datasets (read-only) | `/projectnb/cs599bg/manaswi/craft/data/{train,test}` |

Path defaults live in `hqprompt/paths.py` (`SCC_BASE`, `HQP_ROOT_DEFAULT`) and `jobs/env.sh`.
The old `craft/hqprompt/` folder is no longer used.

## Environment: built and working (2026-11-26)
- Built with `jobs/setup_env.sh`: Python 3.10, torch 2.4.0+cu121, diffusers 0.27.2, transformers 4.37.2, peft 0.12.0, accelerate 0.31.0, huggingface_hub 0.24.7, pyiqa 0.1.12, `numpy<2`, `setuptools<70`.
- Known pip warnings that are harmless: the `pkg_resources` DeprecationWarning, the timm `models.layers` FutureWarning, and the `.condarc` warning (the script sets `CONDA_PKGS_DIRS`).

**Problems already solved; do not re-diagnose:**
1. `git clone git@github.com:...` gave "Permission denied (publickey)". Fix: clone over HTTPS.
2. The `academic-ml/fall-2026` module env was active in the shell. Fix: run `conda deactivate; module purge` before sourcing `env.sh`.
3. `pyiqa` raised `No module named 'pkg_resources'` because setuptools 84 removed it. Fix: `pip install "setuptools<70"`. This is now pinned in `setup_env.sh`.
4. `basicsr` breaks with torchvision 0.19 and is unused, so it was removed. `xformers` is not used.
5. `associate_2.ckpt` pickles a `pytorch_lightning.callbacks.ModelCheckpoint`, so loading it raised `No module named 'pytorch_lightning'`. Fix: `paths.safe_torch_load` falls back to a pickle module that turns any `pytorch_lightning`/`lightning` class into a placeholder stub. Do NOT install pytorch_lightning, because it can move torch.
6. pyiqa, openai-clip and face_alignment hard-code `~/.cache`, so prefetch first wrote about 1 GB to `/usr3/graduate/manaswiy/.cache`. Fix: `env.sh` exports `HQP_HOME_CACHE=work/model_cache/home`, and `hqprompt/__init__.py` sets `HOME` to it inside Python processes only. The files were moved there.
7. face_alignment 1.5's `torch.compile` fails with the old SCC g++ (`[[unlikely]]` errors) and falls back to eager. Fix: `FaceAlignment(..., compile=False)`, with face-alignment pinned to 1.5.0.

## Every new shell or session on SCC
```bash
conda deactivate 2>/dev/null; module purge
cd /projectnb/cs599bg/manaswi/CleanCue
export HQP_CODE=/projectnb/cs599bg/manaswi/CleanCue
source /projectnb/cs599bg/manaswi/CleanCue/jobs/env.sh
```
- Batch jobs: `qsub -l gpus=1 -l gpu_c=8.0 -v HQP_CODE=/projectnb/cs599bg/manaswi/CleanCue,VAR=... jobs/X.sh`. `HQP_CODE` must be exported, because under qsub `BASH_SOURCE` points at the spool directory.
- Logs go to `work/logs/`.
- GPU: needs bf16 (Ampere or newer) AND compute capability ≤ sm_90: torch 2.4.0+cu121 has no kernels for Blackwell (RTX PRO 6000, sm_120, queue `rp6k`) → "CUDA error: no kernel image is available" (seen 2026-12-04). Use L40S / A40 / A6000 / A100 / H100. The user has used an **L40S (46 GB)** session. If fine-tuning hits out-of-memory, add `--grad_ckpt_vae`.
- Fixed 2026-11-27: `finetune.load_lora_state_dict` compared GPU vs CPU tensors (crashed infer/resume on GPU); now compares on the model's device.
- `verify_cache.sh` must run on the same GPU type as `build_cache.sh`.

## Run order and status
Steps marked *once* save their results in `work/` and are not rerun unless the related code changes.

| # | Command | Once? | Status |
|---|---|---|---|
| env | `bash jobs/setup_env.sh` | once | DONE |
| pre | `bash jobs/prefetch_models.sh` (GPU session) | once | DONE (rerun once after fixes 6–7 to confirm) |
| 0 | `bash jobs/check_500.sh` → `work/checks/c1.json`. Exit 2 means C1 failed: STOP. | once | DONE 2026-11-26: C1 PASS, **HQ_INPUT_MODE=single**, mapping pm1, HQ−LQ clean PSNR +1.45 dB [1.24, 1.67]. C3 linear top1 0.361 / top5 0.744 vs baselines 0.010 (global mode), 0.073 (per-position mode), 0.126 (nearest HQ code) |
| 1 | `bash jobs/infer_official.sh`, plus `PROMPT_VARIANT={shuffled,zero_code,zero_embed}` | once | DONE (outputs in work/outputs/official/ffhq_val_{normal,shuffled,zero_code,zero_embed}); not scored yet |
| 2 | `HQ_INPUT_MODE=<c1.json recommended_hq_input_mode> bash jobs/build_cache.sh` (resumable, about 20 GB; run `pquota -u cs599bg` first), then `bash jobs/verify_cache.sh` (must exit 0) | once | DONE 2026-11-26 (verify 100/100, exit 0) |
| 3 | `PROMPT=lq bash jobs/smoke.sh` | once | DONE: all checks pass, peak 20 GB, 2.39 it/s (10k steps ≈ 67 min on L40S) |
| 4 | finetune `PROMPT=lq/null/hq_true` (rows 2/3/4, 10k steps, qsub) → `infer.sh --codes P --split val` → `evaluate.sh score ... --out_dir work/eval/row{2,3,4}` → `gate.sh` | per run | DONE 2026-11-27: **NO-GO** (strict and lenient). Rows 2/3/4 nearly identical: LPIPS 0.2408/0.2407/0.2397, Deg 31.62/31.62/31.61, MUSIQ 74.28/74.24/74.22. Row 4 wins only LPIPS (−0.001, significant but tiny); MUSIQ significantly lower than row 2 (−0.05); LMD gap is 2 detector outliers (13195, 47720). Row 2 vs 3 max per-image LPIPS diff 0.003 → prompt barely affects output. Step 5 on hold. Diagnosis 2026-11-29 (`evaluate.sh diff`, work/eval/diag, mean LPIPS between outputs): official normal vs shuffled codes 0.002, vs zero_code 0.008, vs zero_embed 0.022; row2 vs row3 0.003, row2 vs row4 0.004 (LPIPS to GT ≈ 0.24). → OSDFace largely ignores which codes are in the prompt; Proposal 1 as designed is a negative result. Lead with Proposal 2 |
| 5 | `train_predictor.sh` (about 32 GB RAM) → finetune `PROMPT=hq_pred --hq_pred_run work/predictor/tf_s0` (row 5) | per run | pending |

## Proposal 2: D3DFR structure loss (rows 6/7). Code written; checks run 2026-11-29. Row 6 is now the main comparison (vs row 2)
Design: `docs/code_plan.md` section 9. Loss = (1−cos) on D3DFR id (80) + exp (64) coefficients, using a fixed FFHQ-512 → 224 crop shared by the output and GT. Only `epoch_20.pth` is needed; **no BFM, no license form**. Not on SCC yet: goes to `work/model_cache/d3dfr/`.

| # | Command (approval needed for each) | Status |
|---|---|---|
| p2-0 | `bash jobs/prefetch_d3dfr.sh` (no GPU; downloads + sha256 + strict load) | DONE 2026-11-29 (sha256 ok, strict load, template diff 0) |
| p2-1 | `bash jobs/check_d3dfr.sh` (GPU) → `work/checks/d3dfr_check.json`, `d3dfr_crops.png`. Exit 1 = failure: STOP | DONE 2026-11-29 (A40): PASS. GT-vs-GT 2e-7; jaw warp 4/8/16% → 0.0008/0.0031/0.0113 (100% above identical); fixed vs per-image crop cos id 0.983 / exp 0.991 (p10 0.976/0.973), 0 FAN failures; cost +126 ms/step, +1.2 GB at batch 2 |
| p2-2 | `bash jobs/structure_ratio.sh` and `RATIO_CKPT=work/runs/lq_l3d0_s0/ckpt/step_010000 bash jobs/structure_ratio.sh` → `work/checks/structure_ratio/*.json`. Pick 2-3 L with share 10-50% | DONE 2026-11-29: ratio median 1.34 (init), 1.66 (row-2 ckpt) → L range 0.06–0.30. Chosen L = 0.1 (~17% share) and 0.3 (~50%). Note: structure loss on real outputs ≈ 0.2 vs 0.011 for a 16% jaw warp |
| p2-3 | `PROMPT=lq LAMBDA_3D=L bash jobs/smoke.sh` (run `smoke_lq_l3dL_s0`) | DONE 2026-11-29 (L=0.1, A40): passed |
| p2-4 | row 6: `qsub ... -v HQP_CODE=...,PROMPT=lq,LAMBDA_3D=L jobs/finetune.sh` → `infer.sh --run_dir work/runs/lq_l3dL_s0 --codes lq --split val` → `evaluate.sh score --restored_dir work/runs/lq_l3dL_s0/outputs/step_10000/lq/val/images --split val --metrics lpips dists deg lmd musiq --out_dir work/eval/row6_l3dL` → `evaluate.sh compare --a work/eval/row6_l3dL --b work/eval/row2 --out work/eval/row6_l3dL_vs_row2.json` | DONE 2026-11-29 seed 0 on **A40** (row 2 was L40S): vs row 2, Deg −0.113 [−0.134,−0.093] (L=0.1) / −0.223 [−0.259,−0.188] (L=0.3), LPIPS −0.0002/−0.0004 (sig.), DISTS n.s., LMD n.s., MUSIQ −0.07/−0.16 (sig. worse). Dose-response monotonic. Train structure loss ~flat (0.19→0.18; within batch-2 noise, seed 1 flat — not evidence either way). A40 speed 1.38 it/s (~2 h/10k). Chosen L=0.3. Seed 1 DONE 2026-11-30 (all A40): row6 s1 vs row2 s1 Deg −0.223 [−0.260,−0.187], row6 s0 vs row2 s1 −0.221; noise row2 s1 vs s0 Deg −0.002 [−0.016,0.012] → **Deg gain confirmed** (~15× noise). LPIPS/DISTS −0.0003/−0.0001 (sig., negligible), LMD n.s., MUSIQ −0.08/−0.11 (sig. worse; seed/GPU noise alone −0.045). Next: Step 7 |
| p2-5 | row 7 (secondary, needs step 5): `PROMPT=hq_pred LAMBDA_3D=L` + `--hq_pred_run work/predictor/tf_s0` | pending |

Review 2026-11-30 (`~/Downloads/dgm_project_ideas.md`, final draft): row 4 LPIPS −0.0011 is ~10–20× seed gap (not a pure null); MUSIQ gaps ≈0.05 are run-to-run noise (row2 s0 vs s1 −0.045 'significant'); loss is DISTS-dominated (not MSE); official prompt is a position-free bag (156 codes on val; shuffled keeps 65%); pad token rms 0.018 vs CLIP O(1); official model never scored on val (sev0 off_normal fixes this).

Overnight analyses (2026-11-30, GPU, ~9 h, resumable, failures logged not fatal): `bash jobs/overnight.sh` → VAE ceiling (`vae_bound.py`), severity sweep sev0–5 (`degrade.py`, work/sweep, official normal/shuffled/zero_embed + rows 2/3/4/6, eval/sweep/sev*), anchor-free rows 2/4 (`--w_anchor 0`, runs `{lq,hq_true}_noanchor_s0`, time-guarded by BUDGET_MIN), exact rank-2r LoRA interpolation row2↔row6 (`lora_interp.py`, runs interp_s{0,1}_a*), official timestep probe (`infer_official --timestep`), report → `work/eval/overnight_report/`. Ideas report: ~/Downloads/dgm_project_ideas.md (note: anchor loss w=1 pulls all fine-tunes toward the prompt-ignoring official model).

Ideas A/B/C probes — RAN 2026-12-02 on L40S, 62 min, 0 failures. Results: **A** code tokens rms 0.027 (pad 0.018) vs CLIP 1.05 (~39×); attn2 near-uniform at g=1 (entropy ratio 0.97, 15/16 layers >0.95; CLIP 0.12–0.14); attn2 out/residual 0.09 (CLIP 0.30); zero_embed ≡ bias ablation exactly; gain g=3 → shuffled diff 8× (0.002→0.016) with LPIPS-to-GT +0.005, g=10 breaks (+0.145) → prediction supported; row 2 learned tokens stayed at rms 0.027. **C** official drift 0.32 (t=199)/0.15 (299)/0.14 (499) vs base 0.47/0.21/0.16 → "UNet ignores t" NOT supported (only partly reduced); prompt c-vs-null LPIPS ≤0.026 at every t; matches eval/tsweep r=0.9999998. **B** (32 faces, oracle per-face, LPIPS 0.234 start): ΔLPIPS prompt_free 0.118 (65% of latent_free 0.181; tokens grow to rms 0.25), prompt_ball 0.051, simplex over real codes 0.007 (4%), universal prompt 0.017 on val → prompt channel is capable, code vocabulary is the bottleneck. Original note: `bash jobs/probes_abc.sh` in a GPU session (~2 h on A40, resumable, failures logged not fatal; sizes via env N_FACES_A/N_FACES_C [100], N_FACES_B [32], STEPS_B [100], CHUNK_B [3], B_MAX_MIN [120], ROW2). Order A → C → B. A `attn_probe.py` → `work/probes/attn/{summary.json,per_layer.csv,per_face.csv,key_rms_per_layer.csv,samples/}` (token norms vs CLIP, attn2 entropy and ‖out‖/‖residual‖ per layer, exact attn2 ablations, gain sweep g=1/3/10/30 real vs shuffled). C `eps_probe.py` → `work/probes/eps/{summary.json,per_t.csv,per_face.csv}` (ε̂_t drift for official/row 2/base SD, prompt effect raw and ×k(t), t-ignorant x0 vs actual and vs eval/tsweep, read only). B `invert.py` → `work/probes/invert/{summary.json,per_face/*.json,curves.csv,universal/}` (prompt_free, prompt_ball, latent_free, latent_ball ρ=0.1, simplex over val codes, universal prompt on 400 ft_train faces; controllability share Δ_prompt/Δ_latent). Shared helpers: `probe_common.py`. B is incomplete until summary.json says `"complete": true`; rerun the script to continue. If B runs out of memory: `CHUNK_B=1`.

Code-information check — RAN 2026-12-02 (both modes, ~15 min each). Result (500 val faces, LPIPS to clean 128 px; paired 95% CI): same input, HQ − LQ codebook: clean input +0.001 [−0.002, 0.004] n.s. (PSNR −0.19 dB, sig.), LQ input +0.017 [0.015, 0.020] (HQ worse). With `--lq_input_mode single` LQ is better still (clean +0.022). Oracle codes (HQ of clean) vs official prompt codes (LQ of LQ): −0.027 LPIPS, PSNR n.s. — gain comes from the clean input, not the codebook. No codes: 0.68. → C1's +1.45 dB gap came from the decoders; **HQ codes carry no more face information than LQ codes**. Caveat: small readout, coarse (blurry) reconstructions. Deck slide 10 shows it. Original note: `bash jobs/code_info.sh` → `work/checks/code_info/lq_double/{summary.json,per_face.csv,grid.png}`. Decoder-independent version of C1: identical small readouts (trained from scratch, same batches) reconstruct the clean face (128 px) from each code map: lq/hq codes of the LQ image, lq/hq codes of the clean image, no codes. Fair pairs: hq−lq on the same input. Optional `--lq_input_mode single` → `lq_single/`. Code: `hqprompt/code_info.py`, tests `tests/test_code_info.py` (4 pass).

Scaled-token experiment (code written 2026-12-04; NOT run yet). Goal (user): show that true HQ codes help more than LQ codes once the prompt is made to matter. It is an oracle/upper-bound result (hq_true = codes of the clean image); a method needs row 5 (predictor). Independent review: a plain x3 gain will make outputs depend on codes, but LQ-code runs are unlikely to beat row 2 (codes are a function of the LQ input the UNet already sees). Code: `PromptEncoder(token_gain=G, token_norm=bool)` → learnable scalar `log_gain` (init log G) on the tokens, after `pos`; with token_norm each token is rms-normalised first (rms = gain). `finetune.py --token_gain G [--token_norm] --prompt_lr LR` (separate AdamW group for proj/pos/gain); default run name `{prompt}_l3d0_tg{G}[n]_wa{w}_plr{lr}_s{seed}`; train log has `token_gain`, `lr_prompt`, `grad_norm_gain`. `infer.py --swap_codes` (val only: face k gets face k−1's codes; out dir `{codes}_swap`). Env passthrough in finetune.sh/smoke.sh: TOKEN_GAIN, TOKEN_NORM, PROMPT_LR, W_ANCHOR, RUN_NAME. Eval: `LQ_RUN=… HQ_RUN=… TAG=… bash jobs/scaled_tokens_eval.sh` → `work/eval/scaled_tokens/TAG/` (gate HQ vs LQ, cmp vs row2/row4/row2_noanchor, diff own vs swapped codes; "matters" goal ≥0.01 LPIPS). Plan: smoke, then lq + hq_true at TOKEN_GAIN=3 PROMPT_LR=1e-3 W_ANCHOR=0.3, both on the same GPU type. All-in-one job: `jobs/scaled_tokens_all.sh` (smoke → train lq → train hq_true → eval, one GPU job, rerun-safe, resumes interrupted fine-tunes; ~3.5 h L40S / ~5.5 h A40). Dry-run note: token_norm with rms 3 failed the smoke loss check; use small target rms (≈0.08–0.1) if token_norm is tried.

Panels (CPU, no GPU): `PANEL=p1|p2 bash jobs/panels.sh` → `work/panels/{p1,p2}/` (HQ | LQ | Official | rows | |A−B|×8 diff; 12 random + 6 best + 6 worst faces, captions from per_image.csv).

Run directories are named `work/runs/{prompt}_l3d{L:g}_s{seed}` (Proposal 1: `l3d0`). Inference writes to `{run_dir}/outputs/step_N/{codes}/{dataset}/images`.

## Verified on SCC (2026-11-26)
- `associate_2.ckpt`: the hq and lq branches both strict-load with their decoders, and each codebook is (1024, 512).
- The official LoRA merge gives 278 pairs (64 conv, 214 linear) at rank 16, with nothing unprocessed.
- The pyiqa 0.1.12 functions `fid_arch.get_folder_features` and `frechet_distance` exist.

## Not yet verified
- C1 side observations: on LQ inputs the HQ branch also reconstructs better than the LQ branch (23.1 vs 21.9 dB, `lq_beats_hq=false`). Both branches reconstruct best with single normalization, but the official LQ prompt path keeps its double normalization, because embedding_change and the LoRA were trained with it.
- Whether the pyiqa FID function signatures match what `metrics/fid.py` calls. This is first exercised in Step 7.
- Memory use at batch size 2 on an L40S.
- Proposal 2: the D3DFR weights have not been run on SCC. Unverified: the fixed FFHQ crop vs a per-image crop (`check_d3dfr.sh` reports it, with no threshold), the jaw-warp sensitivity on FFHQ val, and the extra cost (estimated <1 GB and ~3-5% time). The 1−cos on `exp` may be noisy for neutral faces. The weights come from the HF copy redistributed by SadTalker, which is byte-identical to what we checked (sha256 in the script); the official copy is a Google Drive folder.

## Local testing (Mac)
- Env: `/private/tmp/claude-501/-Users-manaswiyadamreddy-Documents-CleanCue/<session>/scratchpad/localenv`. This lives in the scratchpad, so it may be gone; rebuild it from `requirements.txt` if needed.
- Run: `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/`
- Last full run (2026-11-29, with Proposal 2): 124 passed, 3 skipped (the pyiqa and facexlib tests), about 14 min.
