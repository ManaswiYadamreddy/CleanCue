# Blog brief: final project report as a long-form research blog post

Shared by every agent. The orchestrator assembles the result into `docs/index.html` in the repo
`/Users/manaswiyadamreddy/Documents/CleanCue` (served by GitHub Pages from `/docs`).

## Rules for every agent
- **No git operations.** Never commit, branch or push.
- **SCC** (`ssh scc`, connection already open): read anything under `/projectnb/cs599bg/manaswi/CleanCue/work/`.
  Do NOT write on SCC, do NOT run GPU or heavy jobs there. Copy files down with `scp`/`rsync` to the scratchpad
  and do all processing on the Mac (python3 with PIL, matplotlib, numpy is at /opt/anaconda3/bin/python3).
- **Privacy:** do NOT use any image from `work/class_faces/` (classmates' and the professor's photos) and do not
  reuse deck images `s14_299.png`. FFHQ / CelebA / LFW dataset faces are fine.
- Every number must come from a file (CLAUDE.md in the repo, `src/deck.txt`, `src/overnight_report.md`,
  `src/final_report.md`, or a JSON/CSV on SCC). Never invent or round a number into a different claim.
  Never overstate: gains are small and the post must say so.
- Audience: a course grader and ML readers who do NOT know this project. Define every term on first use
  (LoRA, latent, cross-attention, codebook, LPIPS, Deg, MUSIQ, FID, paired bootstrap...). No undefined jargon,
  no internal names like "row 2", "sev3", "l3d0.3", "tg3" in reader-facing text (say "baseline fine-tune",
  "3D-loss model", "damage level 3" etc.). Internal names are fine in file names.
- Source material: `/private/tmp/claude-501/s/623273832236/scratchpad/blog/src/` (deck text + extracted deck
  images, two result reports) and the repo's `CLAUDE.md` and `README.md`.

## Format
Long-form blog in the style of Lilian Weng / Yang Song / Sander Dieleman: one page, a TL;DR, numbered sections
with a table of contents, narrative prose (not slide bullets), figures with numbered captions ("Fig. 3."),
inline math with MathJax (`\( ... \)`, display `\[ ... \]`), small HTML tables, references `[n]` at the end,
a BibTeX citation block. Tone: first person ("I"), honest, explains *why* and *when it would not work*.
Including negative results is a feature: the story is "the hypothesis failed, here is why, here is what worked".

## Model names in reader-facing text
| internal | say |
|---|---|
| official / off_normal | official OSDFace |
| row 2 (`lq_l3d0_s0`) | baseline fine-tune (same training as all my models, OSDFace's own codes) |
| row 3 (null) | fixed-prompt fine-tune |
| row 4 (hq_true) | clean-code fine-tune (oracle: codes of the clean image) |
| row 6 (`lq_l3d0.3_s0`, λ=0.3) | 3D-loss model |
| idhq / idlq | identity prompt from the clean photo / from the damaged photo (control) |
| sev0 | the training damage (OSDFace's random recipe); sev1..sev5 = "damage level 1 (mild) ... 5 (severe)" |
| anchor loss | "anchor term: stay close to official OSDFace's output" |

## Outline (section ids are fixed; writers produce exactly these)
0. `tldr` TL;DR box (orchestrator)
1. `intro` Introduction: the faithfulness problem in one-step face restoration; hero figure; what this post covers; the three findings. (Writer A)
2. `background` Background: diffusion in one paragraph (forward noising, \(x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon\), one-step \(\hat x_0\) formula); latent diffusion/Stable Diffusion; LoRA; VQ codebooks (CodeFormer etc.); how OSDFace works (pipeline figure); related work table condensed. (Writer A)
3. `setup` Experimental setup: data (FFHQ 10k train / 500 test, OSDFace damage recipe, CelebA-Test 3000 self-generated, LFW 1711), the training recipe shared by all models (losses with weights, ~4 M params, 10k steps, batch 2), metrics with definitions, significance (paired bootstrap 95% CI) and the *chance level* = gap between two training runs (seed noise). (Writer A)
4. `prompt` Proposal 1: cleaner codes, and why it failed. Hypothesis (from CRAFT); pre-registered gate (win 2 of 3 metrics); result table; swap test; then the "why" investigation: (a) tokens ~39× quieter than CLIP text, flat attention, exact ablation; (b) louder at inference (gain sweep) and learnable gain in training decays 3→0.85; (c) code information test (decoder-independent readout: HQ codes carry no more info than LQ codes; and the earlier C1 check that passed for the wrong reason — a short "lesson" box); (d) prompt inversion probe: an optimised free prompt gets 65% of the improvement an optimised latent gets, but any mixture of real codes gets only 4% → the channel works, the vocabulary is the bottleneck. Conjecture: a prompt helps only if it carries information the damaged image lacks. (Writer B)
5. `identity` Testing the conjecture: identity prompt (ArcFace tokens from the clean photo vs from the damaged photo as control; swap test; CelebA). Honest framing: oracle, needs a clean photo of the person. (Writer B)
6. `loss3d` Proposal 2: a 3D face-shape loss (D3DFR; loss formula \(\mathcal{L}_{3D} = (1-\cos(s,\hat s)) + (1-\cos(x,\hat x))\)), choice of λ from a gradient-ratio check, results vs baseline with chance column, seed-1 replication, dose-response (λ 0.1, 0.3) and the LoRA interpolation / extrapolation (α 0..2: identity improves, MUSIQ drops = a perception–distortion trade-off), severity dependence (gain 0.25° at mild → 0.15° at severe), faces. (Writer C)
7. `timestep` Finding: OSDFace changes clean faces (16.5° identity drift; fed back 25.7°, 33.6°; VAE ceiling 4.6°), cause = fixed timestep t=399 (sweep), the per-image rule from input MUSIQ (cross-validated), transfer check (CelebA, baseline fine-tune), when it does not help. Also the "UNet does not ignore t" check (ε probe) in one or two sentences. (Writer C)
8. `benchmarks` Other datasets: CelebA-Test and LFW table, faithfulness vs realism trade-off; anchor-free fine-tunes as an informative side result (dropping the anchor term gives Deg −0.38 but MUSIQ −0.28; the anchor pulls every fine-tune toward the prompt-ignoring official model). (Writer C)
9. `deploy` From research to a demo: Modal serverless GPU, two shipped configs (faithful = 3D-loss model, realistic = official + timestep rule), reference check ≥30 dB PSNR vs research outputs, TensorRT fp16 2.3×/2.5× speed-up with a 35 dB gate, load-test numbers, cost. Short. (Writer C)
10. `conclusion` What I learned / limitations / future work (orchestrator)
11. `references`, `citation` (orchestrator)

## Figures (fixed file names, in `docs/figures/`; reference them as `figures/<name>`)
Faces agent (JPEG, ≤ 250 KB each, width ≤ 1600 px, labelled columns in a clean sans font):
- `hero.jpg` — 3 FFHQ test faces: clean | damaged input | official OSDFace | 3D-loss model, identity angle under each output.
- `degradation.jpg` — one FFHQ face: clean, training damage, damage levels 1–5.
- `swap_faces.jpg` — official OSDFace on 3 faces with own codes | another face's codes | prompt removed (zero embedding), plus |difference|×8 maps.
- `loss3d_faces.jpg` — clean | damaged | baseline fine-tune | 3D-loss model on the 3 faces with largest identity gain (reuse/redo `docs/readme/loss3d_faces.jpg` or deck `s10_246.jpg`).
- `drift.jpg` — clean input → official OSDFace pass 1, 2, 3 (identity angle under each), 2 faces.
- `timestep_clean.jpg` — clean original, t=399/299/199/99 (deck `s11_260.png` converted to JPEG is acceptable).
- `celeba_lfw.jpg` — 2 CelebA + 2 LFW faces: input | official | baseline fine-tune | 3D-loss model.
- `demo.jpg` — `docs/readme/demo_page.jpg` copied.
Charts agent (PNG at 2× for retina, ≤ 200 KB each, one consistent style):
- `prompt_sensitivity.png` — how much the output changes (LPIPS between outputs) when the prompt is swapped/zeroed/changed vs the error to the true face (0.24); include across damage levels if useful.
- `token_attention.png` — (left) token RMS: code tokens 0.027, pad 0.018, CLIP text 1.05 (log scale); (right) attention flatness per cross-attention layer (16 layers), code prompt vs CLIP text.
- `gain.png` — (left) inference gain sweep g=1,3,10,30: output change under shuffled codes and LPIPS-to-GT; (right) learned gain during training decays from 3 (curves for LQ-code and clean-code runs) — from the scaled-token run logs.
- `code_info.png` — readout reconstruction LPIPS for each code set (code_info summary).
- `inversion.png` — prompt-inversion probe: improvement in LPIPS for free prompt / bounded prompt / free latent / mixture of real codes / one universal prompt (+ optimisation curves if available).
- `idprompt.png` — identity prompt: Deg change vs no-identity training with CIs (clean-photo id, damaged-photo id), and own vs swapped identity.
- `loss3d_tradeoff.png` — identity (Deg) vs realism (MUSIQ) for baseline, λ=0.1, λ=0.3, and the LoRA interpolation α ∈ {0,0.25,…,2} (both seeds); plus seed-noise marker.
- `severity.png` — 3D-loss Deg gain vs damage level with CIs (and/or prompt sensitivity vs level).
- `timestep_sweep.png` — LPIPS / Deg / MUSIQ vs t for clean, training damage, levels 1–5 (official OSDFace).
- `timestep_rule.png` — rule minus fixed t=399 per input level (LPIPS, Deg, MUSIQ) with CIs.
- `latency.png` — L4 p50 latency: PyTorch vs TensorRT exact vs TensorRT fp16, both modes.
Diagram agent (inline-ready SVG, saved as files, text as real `<text>` in a sans font, ~760 px wide):
- `pipeline.svg` — OSDFace: damaged face → VAE encoder → latent → UNet (one step at t=399, +LoRA) → VAE decoder → restored face; damaged face → codebook encoder → 77 codes → projection MLP → prompt tokens → cross-attention. Mark where Proposal 1 (swap codebook) and Proposal 2 (3D loss, training only) plug in.
- `training.svg` — training setup: trained parts (green) vs frozen (grey), the loss terms with weights.
- `timestep.svg` — schematic: z treated as x_t at fixed t=399; one-step x̂0 = (z − √(1−ᾱ_t) ε̂)/√ᾱ_t; small t = keep more of the input, large t = redraw more; the rule picks t from input MUSIQ.

## HTML conventions for section fragments
Write plain HTML fragments (no <html>/<head>), saved to `/private/tmp/claude-501/s/623273832236/scratchpad/blog/sections/<NN>_<id>.html`:
```html
<section id="prompt">
<h2>4. Proposal 1: ...</h2>
<p>...</p>
<h3 id="prompt-quiet">4.1 ...</h3>
<figure><img src="figures/token_attention.png" alt="..." loading="lazy"><figcaption><b>Fig. N.</b> ...</figcaption></figure>
<table class="results"> ... </table>
<div class="callout">Key point / lesson box</div>
<aside class="note">small aside</aside>
<p>... as shown by OSDFace <a class="cite" href="#ref-osdface">[1]</a> ...</p>
</section>
```
- Use `Fig. ?` placeholders; the orchestrator renumbers. h3 ids: `<sectionid>-<slug>`.
- Inline SVGs: reference with `<img src="figures/pipeline.svg">`.
- Better/worse: write "lower is better" etc. in table headers (↓/↑ allowed).

## Reference keys (use only these; `href="#ref-<key>"`)
osdface (Wang et al., OSDFace, CVPR 2025) · osediff (Wu et al., OSEDiff, NeurIPS 2024) · ldm (Rombach et al., Stable Diffusion, CVPR 2022) · ddpm (Ho et al., NeurIPS 2020) · lora (Hu et al., ICLR 2022) · vqgan (Esser et al., CVPR 2021) · codeformer (Zhou et al., NeurIPS 2022) · restoreformer (Wang et al., CVPR 2022) · vqfr (Gu et al., ECCV 2022) · daefr (Tsai et al., ICLR 2024) · diffbir (Lin et al., ECCV 2024) · difface (Yue & Loy, TPAMI 2024) · pgdiff (Yang et al., NeurIPS 2023) · d3dfr (Deng et al., CVPRW 2019) · sgpn (Zhu et al., CVPR 2022) · arcface (Deng et al., CVPR 2019) · lpips (Zhang et al., CVPR 2018) · dists (Ding et al., TPAMI 2020) · musiq (Ke et al., ICCV 2021) · fid (Heusel et al., NeurIPS 2017) · ffhq (Karras et al., CVPR 2019) · celeba (Liu et al., ICCV 2015) · lfw (Huang et al., 2007) · clip (Radford et al., ICML 2021) · pd (Blau & Michaeli, perception–distortion trade-off, CVPR 2018) · tensorrt (NVIDIA TensorRT) · modal (Modal) · craft (the earlier CRAFT project repo)
