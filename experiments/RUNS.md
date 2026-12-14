# Run registry: tag → config

Every checkpoint is named by a tag: `base_checkpoints/<tag>`, `chatsft_checkpoints/<tag>`, `chatrl_checkpoints/<tag>`
(in `/scratch/<user>/nanochat`, team copies in `/work/cs-433/ghost-summoners/ckpt/{base,chatsft,chatrl}/<tag>`).
This page explains how tags are built and lists every tag with what it ran. Scores and conclusions live in the
experiment docs and `STATUS.md`.

## Reading a tag

`<base>[-s<seed>]` · `[-s<step>]` · `[-r2]` · `-<sft variant>` · `[<rl suffix>]`, e.g. `d14-333-s4000-ncsh`,
`p1d-333-s1-codegsm-r3`.

**Base** (pretraining):

| Base | What | Doc |
|---|---|---|
| `v0` | course baseline: d12, web only (`runs/baseline.sh`) | `STATUS.md` |
| `d12-333` | `v0` with the ⅓ mix instead of web only (same shape, steps, schedule and init seed) | `core-recipe.md` |
| `p1a-web` … `p1f-055` | P1 mix grid, d8 at 20 tok/param. Digits = web / math / code in tenths (`333` = ⅓ each, `532`, `244`, `055`); `wmc` = .35/.35/.30 | `pt-p1-mix.md` |
| `p2-fn` | P1-d mix with the `codeparrot_fn` filter | `best-model.md` |
| `p1d-w8` | `p1d-333` with the loader fix (`--doc-windows 8`) | `r8-breadth.md` |
| `sh12`, `sh16` | H2 shape test at the d8 FLOPs: d12 × 448, d16 × 384 | `r5-capacity.md` |
| `d14-333` | final size: d14, ⅓ mix with all of codeparrot, 92.9% of B | `best-model.md` |
| `d20-333` | H2 at the d14 FLOPs: d20 × 768 | `r5-capacity.md` |
| `d14-web` | `v0`'s pretraining at 14 layers: web only, 12 tok/param (3759 steps), full schedule | `r11-scale-last.md` |
| `d14-mix` | `d14-web` with the ⅓ mix of `d14-333` instead of web only | `r12-simplify.md` |
| `d14-3k` | `d14-mix` with a 3000-step schedule run to its end (the compute of `d14-333` step 3000) | `r13-plain-schedule.md` |

**Modifiers:**

| Part | Meaning |
|---|---|
| `-s1`, `-s2` right after the base | pretraining seed (`NANOCHAT_SEED`); none = 42. Same data order |
| `-s4000`, `-s3000`, `-s2000`, `-s1000` | SFT started from that base step instead of the last one |
| `-r2-` before the SFT variant | post-training repeat with `NANOCHAT_SEED=1`, which changes nothing once a checkpoint is loaded: same data order and RL problems, differs by GPU nondeterminism only |
| SFT tag equal to the base tag | readout SFT with the V0 recipe, run inside the pretraining job |
| SFT on `v0`, `d12-333`, `d14-web`, `d14-mix` or `d14-3k` (except V0's SFT) | `--weight-decay 0.053`, the Muon weight decay `d14-333` has at step 3000 (these bases end their schedule at 0) |

Careful: `-r2-` before the variant is a repeat, while `-r1` / `-r3` after the variant are RL token budgets.

**SFT variants** (full mixtures in the table below; each defined in the doc that introduced it):

| Variant | Idea | Doc |
|---|---|---|
| `ref`, `code`, `codegsm`, `tg100`, `x2`, `mm`, `lr04`, `lr16`, `gsm12`, `nochat` | post-training scout on d8 | `post-sft-scout.md` |
| `cgnm` | `codegsm` with SmolTalk minus math conversations (`smoltalk_nm`) | `best-model.md` |
| `cgst`, `cgsh` | stricter SmolTalk filter; short GSM8K solutions | `best-model.md` round 2 |
| `nc`, `ncsh` | no SmolTalk; plus short GSM8K. best recipe until round 5 | `best-model.md` round 3 |
| `c1` – `c4` | GSM8K weightings without SmolTalk, d8 | `best-model.md` round 4 |
| `x350`, `x700`, `x700m2`, `x700m3` | large SFT: TinyGSM 350K / 700K, Magicoder ×2 / ×3 | `r5-capacity.md` |
| `x700m2inv` | `x700m2` + inverse TinyGSM questions ×5 (`tinygsm_inv`) | `r7-plan.md` |
| `x1400m2` | TinyGSM 700K × 2 epochs, Magicoder ×2 | `r7-plan.md` |
| `x1400m2mm`, `x1400m2b128` | `x1400m2` + MetaMath forward questions; `x1400m2` with batch 128, LR 0.5 | `r8-breadth.md` |
| `pyfirst`, `pyfirstmm` | Python data only, no GSM8K or MBPP; plus MetaMath without GSM8K questions (`metamath_new`) | `r8-breadth.md` |
| `-st2` after a variant | short second SFT on GSM8K and MBPP, started from that variant | `r8-breadth.md` |
| `pyfirstmm6`, `pyfirstmmb` | `pyfirstmm` with `metamath_new:6`; plus MetaMath backward questions (`metamath_bwd:1`) | `r9-explore.md` |
| `-st2c` after a variant | `-st2` plus `magicoder:0.1,smoltalk_py:0.1` | `r9-explore.md` |
| `ref1400` | `ref` (V0's SFT) with `tinygsm_xl:2` in place of TinyGSM 21K and SmolTalk | `core-recipe.md` |
| `pyfirstm2` | `pyfirst` with `magicoder:2` in place of `magicoder:1,smoltalk_py:1` | `core-recipe.md` |
| `hlite`, `hmin` | `pyfirstmmb` without SmolTalk-Python; also without Magicoder. Their `-st2` is `gsm8k:5,mbpp:4` | `r12-simplify.md` |
| `gcopies` | `pyfirstmm` with `metamath_fwd:1` (GSM8K copies left in) in place of `metamath_new:2` | `r12-simplify.md` |
| `calcfirst` | `pyfirstmmb` with its two stages swapped: the `-st2` mix first, then the Python mix (each with its own LR and batch) | `r14-stage-order.md` |

**RL suffixes** (exact tokens in the RL table):

| Suffix | RL |
|---|---|
| none | the round's default: 1e7 + 1e7 at d8 (`code`, `cgnm`, `cgst`, `cgsh`), 3e7 + 3e7 at d14; except `d14-333-s4000-ncsh` (run D: 9e7 + 9e7 planned, failed after step 2100 ≈ 5e7 + 5e7) |
| `-r06`, `-r1`, `-r3` | 6e6 + 6e6, 1e7 + 1e7, 3e7 + 3e7 (math + code tokens) |
| `-avg4`, `-avg9`, `x700m2-cross` | averages of RL checkpoints (from step 400, from step 900, of two seeds), for `scripts/probe.py` only |
| `-m2` | 2e7 math only |
| `-m4c2` | 4e7 math + 2e7 code |
| `-f9` | 9e7 + 9e7, rerun of D with checkpoints every 100 steps (the table shows the last checkpoint saved) |

**Data sources** named in mixtures are built by `runs/prep_data.sh` from `configs/data/`: `pt_mix.json` (fineweb,
finemath, codeparrot; gsm8k, mbpp, tinygsm, smoltalk), `post_sft.json` (+ tinygsm_l, metamathqa, magicoder), `best.json`
(+ codeparrot_all, codeparrot_fn, tinygsm_xl, smoltalk_nm, smoltalk_st, gsm8k_short, gsm8k_1c, tinygsm_inv), `breadth.json` (+ metamath_fwd, metamath_new, smoltalk_py, metamath_bwd, metamath_neg); filters in `my_filters.py`.
The tokenizer is the same for every tag (vocab 32768, `$NANOCHAT_BASE_DIR/tokenizer`, team copy in `tokenizer/`).

## All tags

Generated from each tag's last `meta_*.json`, so shape, steps, mixture and RL tokens are what actually ran. % of B is
the cumulative training FLOPs of the lineage (B = 3e18). Shared = a copy is in the team folder. Refresh by
pasting the output of `tools/kuma-runs`; `--write` also copies to the team folder, so only on request.

<!-- generated -->

Generated 2026-12-14 by `tools/kuma-runs` (local copy only; the team folder's copy is from 2026-12-03).

### Base (pretraining)

| Tag | Layers × width (heads × dim) | Steps × batch | Tokens | Mixture | val bpb | % of B | Shared |
|---|---|---|---|---|---|---|---|
| `d12-333` | 12 × 768 (6 × 128) | 2520 × 512 | 1.32B | `d14_web_math_code_33_33_33.json` | 0.931 | 34.1 |  |
| `d14-333` | 14 × 896 (7 × 128) | 4666 × 512 | 2.45B | `d14_web_math_code_33_33_33.json` | 0.878 | 92.9 | yes |
| `d14-3k` | 14 × 896 (7 × 128) | 3000 × 512 | 1.57B | `d14_web_math_code_33_33_33.json` | 0.901 | 59.7 |  |
| `d14-mix` | 14 × 896 (7 × 128) | 3759 × 512 | 1.97B | `d14_web_math_code_33_33_33.json` | 0.888 | 74.9 |  |
| `d14-web` | 14 × 896 (7 × 128) | 3759 × 512 | 1.97B | `baseline.json` | 0.976 | 74.9 |  |
| `d16-w8` | 16 × 1024 (8 × 128) | 2288 × 512 | 1.20B | `d14_web_math_code_33_33_33.json` | 0.936 | 64.4 |  |
| `d20-333` | 20 × 768 (12 × 64) | 4470 × 512 | 2.34B | `d14_web_math_code_33_33_33.json` | 0.876 | 92.9 |  |
| `p1a-web` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `baseline.json` | 1.094 | 8.4 |  |
| `p1b-wmc` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_web_math_code_35_35_30.json` | 1.019 | 8.4 |  |
| `p1c-532` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_web_math_code_50_30_20.json` | 1.053 | 8.4 |  |
| `p1d-333` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_web_math_code_33_33_33.json` | 1.015 | 8.4 | yes |
| `p1d-333-s1` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_web_math_code_33_33_33.json` | 1.014 | 8.4 |  |
| `p1d-333-s2` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_web_math_code_33_33_33.json` | 1.014 | 8.4 |  |
| `p1d-w8` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_web_math_code_33_33_33.json` | 1.049 | 8.4 |  |
| `p1d-w8-s1` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_web_math_code_33_33_33.json` | 1.050 | 8.4 |  |
| `p1e-244` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_web_math_code_20_40_40.json` | 0.955 | 8.4 |  |
| `p1f-055` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_math_code_50_50.json` | 0.740 | 8.4 |  |
| `p1f-055-s1` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_math_code_50_50.json` | 0.740 | 8.4 |  |
| `p1f-055-s2` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p1_math_code_50_50.json` | 0.739 | 8.4 |  |
| `p2-fn` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p2_web_math_codefn_33_33_33.json` | 0.981 | 8.4 |  |
| `p2-fn-s1` | 8 × 512 (4 × 128) | 3200 × 256 | 0.84B | `p2_web_math_codefn_33_33_33.json` | 0.980 | 8.4 |  |
| `sh12` | 12 × 448 (7 × 64) | 2946 × 256 | 0.77B | `p1_web_math_code_33_33_33.json` | 1.008 | 8.4 |  |
| `sh12-s1` | 12 × 448 (7 × 64) | 2946 × 256 | 0.77B | `p1_web_math_code_33_33_33.json` | 1.007 | 8.4 |  |
| `sh12-s2` | 12 × 448 (7 × 64) | 2946 × 256 | 0.77B | `p1_web_math_code_33_33_33.json` | 1.008 | 8.4 |  |
| `sh16` | 16 × 384 (6 × 64) | 3010 × 256 | 0.79B | `p1_web_math_code_33_33_33.json` | 1.007 | 8.4 |  |
| `sh16-s1` | 16 × 384 (6 × 64) | 3010 × 256 | 0.79B | `p1_web_math_code_33_33_33.json` | 1.008 | 8.4 |  |
| `sh16-s2` | 16 × 384 (6 × 64) | 3010 × 256 | 0.79B | `p1_web_math_code_33_33_33.json` | 1.008 | 8.4 |  |
| `v0` | 12 × 768 (6 × 128) | 2520 × 512 | 1.32B | `baseline.json` | 1.015 | 34.1 | yes |

### SFT

| Tag | Base (step) | Steps | Mixture (source:epochs) | LR frac | Job | % of B | Shared |
|---|---|---|---|---|---|---|---|
| `d12-333` | `d12-333` (2520) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 35.2 |  |
| `d12-333-pyfirst` | `d12-333` (2520) | 746 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1` | 0.8 | 5271818 | 44.2 |  |
| `d12-333-pyfirst-st2` | `d12-333-pyfirst` (2520) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5271818 | 44.5 |  |
| `d12-333-r2-pyfirst` | `d12-333` (2520) | 746 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1` | 0.8 | 5271819 | 44.2 |  |
| `d12-333-r2-pyfirst-st2` | `d12-333-r2-pyfirst` (2520) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5271819 | 44.5 |  |
| `d12-333-x1400m2` | `d12-333` (2520) | 779 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2` | 0.8 | 5267747 | 44.6 |  |
| `d14-333` | `d14-333` (4666) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 94.6 |  |
| `d14-333-cgnm` | `d14-333` (4666) | 191 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_nm:1` | 0.8 | 5136165 | 96.7 | yes |
| `d14-333-nc` | `d14-333` (4666) | 130 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5164969 | 95.5 |  |
| `d14-333-ncsh` | `d14-333` (4666) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5164971 | 95.4 |  |
| `d14-333-r2-ncsh` | `d14-333` (4666) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171537 | 95.4 |  |
| `d14-333-s1000-x1400m2` | `d14-333` (1000) | 779 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2` | 0.8 | 5228315 | 35.4 |  |
| `d14-333-s2000-x1400m2` | `d14-333` (2000) | 779 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2` | 0.8 | 5228318 | 55.3 |  |
| `d14-333-s3000-calcfirst` | `d14-333` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5312259 | 60.3 |  |
| `d14-333-s3000-calcfirst-st2` | `d14-333-s3000-calcfirst` (3000) | 840 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5312259 | 77.0 |  |
| `d14-333-s3000-gcopies` | `d14-333` (3000) | 793 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_fwd:1` | 0.8 | 5285461 | 75.5 |  |
| `d14-333-s3000-gcopies-st2` | `d14-333-s3000-gcopies` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5285461 | 76.0 |  |
| `d14-333-s3000-hlite` | `d14-333` (3000) | 805 | `tinygsm_xl:2,magicoder:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5285700 | 75.8 |  |
| `d14-333-s3000-hlite-st2` | `d14-333-s3000-hlite` (3000) | 52 | `gsm8k:5,mbpp:4` | 0.3 | 5285700 | 76.0 |  |
| `d14-333-s3000-hmin` | `d14-333` (3000) | 754 | `tinygsm_xl:2,metamath_new:2,metamath_bwd:1` | 0.8 | 5285702 | 74.8 |  |
| `d14-333-s3000-hmin-st2` | `d14-333-s3000-hmin` (3000) | 52 | `gsm8k:5,mbpp:4` | 0.3 | 5285702 | 75.0 |  |
| `d14-333-s3000-pyfirst` | `d14-333` (3000) | 746 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1` | 0.8 | 5228743 | 74.6 |  |
| `d14-333-s3000-pyfirst-st2` | `d14-333-s3000-pyfirst` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5228743 | 75.1 |  |
| `d14-333-s3000-pyfirstm2` | `d14-333` (3000) | 761 | `tinygsm_xl:2,magicoder:2` | 0.8 | 5271813 | 74.9 |  |
| `d14-333-s3000-pyfirstm2-st2` | `d14-333-s3000-pyfirstm2` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5271813 | 75.4 |  |
| `d14-333-s3000-pyfirstmm` | `d14-333` (3000) | 793 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2` | 0.8 | 5233863 | 75.5 |  |
| `d14-333-s3000-pyfirstmm-st2` | `d14-333-s3000-pyfirstmm` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5233863 | 76.0 |  |
| `d14-333-s3000-pyfirstmm-st2c` | `d14-333-s3000-pyfirstmm` (3000) | 136 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05,magicoder:0.1,smoltalk_py:0.1` | 0.3 | 5250020 | 76.2 |  |
| `d14-333-s3000-pyfirstmm6` | `d14-333` (3000) | 894 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:6` | 0.8 | 5250019 | 77.5 |  |
| `d14-333-s3000-pyfirstmm6-st2` | `d14-333-s3000-pyfirstmm6` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5250019 | 78.1 |  |
| `d14-333-s3000-pyfirstmmb` | `d14-333` (3000) | 840 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5250021 | 76.5 |  |
| `d14-333-s3000-pyfirstmmb-st2` | `d14-333-s3000-pyfirstmmb` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5250021 | 77.0 |  |
| `d14-333-s3000-r2-calcfirst` | `d14-333` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5312260 | 60.3 |  |
| `d14-333-s3000-r2-calcfirst-st2` | `d14-333-s3000-r2-calcfirst` (3000) | 840 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5312260 | 77.0 |  |
| `d14-333-s3000-r2-gcopies` | `d14-333` (3000) | 793 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_fwd:1` | 0.8 | 5285462 | 75.5 |  |
| `d14-333-s3000-r2-gcopies-st2` | `d14-333-s3000-r2-gcopies` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5285462 | 76.0 |  |
| `d14-333-s3000-r2-hlite` | `d14-333` (3000) | 805 | `tinygsm_xl:2,magicoder:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5285701 | 75.8 |  |
| `d14-333-s3000-r2-hlite-st2` | `d14-333-s3000-r2-hlite` (3000) | 52 | `gsm8k:5,mbpp:4` | 0.3 | 5285701 | 76.0 |  |
| `d14-333-s3000-r2-hmin` | `d14-333` (3000) | 754 | `tinygsm_xl:2,metamath_new:2,metamath_bwd:1` | 0.8 | 5285703 | 74.8 |  |
| `d14-333-s3000-r2-hmin-st2` | `d14-333-s3000-r2-hmin` (3000) | 52 | `gsm8k:5,mbpp:4` | 0.3 | 5285703 | 75.0 |  |
| `d14-333-s3000-r2-pyfirst` | `d14-333` (3000) | 746 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1` | 0.8 | 5236082 | 74.6 |  |
| `d14-333-s3000-r2-pyfirst-st2` | `d14-333-s3000-r2-pyfirst` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5236082 | 75.1 |  |
| `d14-333-s3000-r2-pyfirstm2` | `d14-333` (3000) | 761 | `tinygsm_xl:2,magicoder:2` | 0.8 | 5271814 | 74.9 |  |
| `d14-333-s3000-r2-pyfirstm2-st2` | `d14-333-s3000-r2-pyfirstm2` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5271814 | 75.4 |  |
| `d14-333-s3000-r2-pyfirstmm` | `d14-333` (3000) | 793 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2` | 0.8 | 5236083 | 75.5 |  |
| `d14-333-s3000-r2-pyfirstmm-st2` | `d14-333-s3000-r2-pyfirstmm` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5236083 | 76.0 |  |
| `d14-333-s3000-r2-pyfirstmm-st2c` | `d14-333-s3000-r2-pyfirstmm` (3000) | 136 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05,magicoder:0.1,smoltalk_py:0.1` | 0.3 | 5251231 | 76.2 |  |
| `d14-333-s3000-r2-pyfirstmmb` | `d14-333` (3000) | 840 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5263076 | 76.5 |  |
| `d14-333-s3000-r2-pyfirstmmb-st2` | `d14-333-s3000-r2-pyfirstmmb` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5263076 | 77.0 |  |
| `d14-333-s3000-r2-ref1400` | `d14-333` (3000) | 668 | `gsm8k:4,mbpp:8,tinygsm_xl:2` | 0.8 | 5267742 | 73.0 |  |
| `d14-333-s3000-r2-x1400m2` | `d14-333` (3000) | 779 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2` | 0.8 | 5267740 | 75.3 |  |
| `d14-333-s3000-ref` | `d14-333` (3000) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | 5267743 | 61.4 |  |
| `d14-333-s3000-ref1400` | `d14-333` (3000) | 668 | `gsm8k:4,mbpp:8,tinygsm_xl:2` | 0.8 | 5267741 | 73.0 |  |
| `d14-333-s3000-x1400m2` | `d14-333` (3000) | 779 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2` | 0.8 | 5211530 | 75.3 |  |
| `d14-333-s3000-x1400m2b128` | `d14-333` (3000) | 3115 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2` | 0.5 | 5228559 | 75.3 |  |
| `d14-333-s3000-x1400m2mm` | `d14-333` (3000) | 878 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2,metamath_fwd:2` | 0.8 | 5228558 | 77.2 |  |
| `d14-333-s3000-x1400m2mm-st2` | `d14-333-s3000-x1400m2mm` (3000) | 32 | `gsm8k:2,gsm8k_short:4,mbpp:4` | 0.2 | 5228558 | 77.4 |  |
| `d14-333-s4000-ncsh` | `d14-333` (4000) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171542 | 82.1 |  |
| `d14-333-s4000-r2-x700` | `d14-333` (4000) | 399 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:1,magicoder:1` | 0.8 | 5178130 | 87.6 |  |
| `d14-333-s4000-r2-x700m2` | `d14-333` (4000) | 450 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:1,magicoder:2` | 0.8 | 5186228 | 88.6 |  |
| `d14-333-s4000-x350` | `d14-333` (4000) | 236 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:0.5,magicoder:1` | 0.8 | 5178128 | 84.4 |  |
| `d14-333-s4000-x700` | `d14-333` (4000) | 399 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:1,magicoder:1` | 0.8 | 5176065 | 87.6 |  |
| `d14-333-s4000-x700m2` | `d14-333` (4000) | 450 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:1,magicoder:2` | 0.8 | 5178129 | 88.6 |  |
| `d14-333-s4000-x700m2inv` | `d14-333` (4000) | 473 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:1,magicoder:2,tinygsm_inv:5` | 0.8 | 5211529 | 89.1 |  |
| `d14-333-s4000-x700m3` | `d14-333` (4000) | 501 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:1,magicoder:3` | 0.8 | 5186229 | 89.6 |  |
| `d14-3k` | `d14-3k` (3000) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 61.4 |  |
| `d14-3k-pyfirstmmb` | `d14-3k` (3000) | 840 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5311527 | 76.5 |  |
| `d14-3k-pyfirstmmb-st2` | `d14-3k-pyfirstmmb` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5311527 | 77.0 |  |
| `d14-3k-r2-pyfirstmmb` | `d14-3k` (3000) | 840 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5311528 | 76.5 |  |
| `d14-3k-r2-pyfirstmmb-st2` | `d14-3k-r2-pyfirstmmb` (3000) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5311528 | 77.0 |  |
| `d14-mix` | `d14-mix` (3759) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 76.6 |  |
| `d14-mix-pyfirstmmb` | `d14-mix` (3759) | 840 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5309160 | 91.6 |  |
| `d14-mix-pyfirstmmb-st2` | `d14-mix-pyfirstmmb` (3759) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5309160 | 92.1 |  |
| `d14-mix-r2-pyfirstmmb` | `d14-mix` (3759) | 840 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1` | 0.8 | 5309161 | 91.6 |  |
| `d14-mix-r2-pyfirstmmb-st2` | `d14-mix-r2-pyfirstmmb` (3759) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5309161 | 92.1 |  |
| `d14-web` | `d14-web` (3759) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 76.6 |  |
| `d14-web-pyfirstmm` | `d14-web` (3759) | 793 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2` | 0.8 | 5277463 | 90.7 |  |
| `d14-web-pyfirstmm-st2` | `d14-web-pyfirstmm` (3759) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5277463 | 91.2 |  |
| `d14-web-r2-pyfirstmm` | `d14-web` (3759) | 793 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2` | 0.8 | 5277464 | 90.7 |  |
| `d14-web-r2-pyfirstmm-st2` | `d14-web-r2-pyfirstmm` (3759) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5277464 | 91.2 |  |
| `d16-w8-pyfirstmm` | `d16-w8` (2288) | 793 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2` | 0.8 | 5250018 | 86.7 |  |
| `d16-w8-pyfirstmm-st2` | `d16-w8-pyfirstmm` (2288) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5250018 | 87.4 |  |
| `d20-333` | `d20-333` (4470) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | – | 95.4 |  |
| `d20-333-s4000-r2-x700m2` | `d20-333` (4000) | 450 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:1,magicoder:2` | 0.8 | 5211528 | 92.5 |  |
| `d20-333-s4000-x700m2` | `d20-333` (4000) | 450 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:1,magicoder:2` | 0.8 | 5186231 | 92.5 |  |
| `p1a-web` | `p1a-web` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p1b-wmc` | `p1b-wmc` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p1c-532` | `p1c-532` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p1d-333` | `p1d-333` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p1d-333-c1` | `p1d-333` (3200) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171543 | 9.1 |  |
| `p1d-333-c2` | `p1d-333` (3200) | 117 | `gsm8k:4,gsm8k_short:8,gsm8k_1c:16,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171545 | 9.1 |  |
| `p1d-333-c3` | `p1d-333` (3200) | 108 | `gsm8k_short:8,gsm8k_1c:24,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171546 | 9.0 |  |
| `p1d-333-c4` | `p1d-333` (3200) | 118 | `gsm8k:6,gsm8k_1c:24,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171549 | 9.1 |  |
| `p1d-333-cgnm` | `p1d-333` (3200) | 191 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_nm:1` | 0.8 | 5133437 | 9.5 |  |
| `p1d-333-cgsh` | `p1d-333` (3200) | 176 | `gsm8k_short:24,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_nm:1` | 0.8 | 5162838 | 9.4 |  |
| `p1d-333-cgst` | `p1d-333` (3200) | 190 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_st:1` | 0.8 | 5162837 | 9.4 |  |
| `p1d-333-code` | `p1d-333` (3200) | 174 | `gsm8k:4,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1` | 0.8 | 5121757 | 9.4 |  |
| `p1d-333-codegsm` | `p1d-333` (3200) | 193 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1` | 0.8 | 5123964 | 9.5 |  |
| `p1d-333-gsm12` | `p1d-333` (3200) | 105 | `gsm8k:12,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | 5121755 | 9.0 |  |
| `p1d-333-lr04` | `p1d-333` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.4 | 5121760 | 8.9 |  |
| `p1d-333-lr16` | `p1d-333` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 1.6 | 5121761 | 8.9 |  |
| `p1d-333-mm` | `p1d-333` (3200) | 107 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,metamathqa:0.5` | 0.8 | 5121756 | 9.0 |  |
| `p1d-333-nochat` | `p1d-333` (3200) | 21 | `gsm8k:4,mbpp:8,tinygsm:1` | 0.8 | 5121758 | 8.6 |  |
| `p1d-333-ref` | `p1d-333` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | 5121754 | 8.9 |  |
| `p1d-333-s1` | `p1d-333-s1` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p1d-333-s1-c1` | `p1d-333-s1` (3200) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171543 | 9.1 |  |
| `p1d-333-s1-c2` | `p1d-333-s1` (3200) | 117 | `gsm8k:4,gsm8k_short:8,gsm8k_1c:16,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171545 | 9.1 |  |
| `p1d-333-s1-c3` | `p1d-333-s1` (3200) | 108 | `gsm8k_short:8,gsm8k_1c:24,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171546 | 9.0 |  |
| `p1d-333-s1-c4` | `p1d-333-s1` (3200) | 118 | `gsm8k:6,gsm8k_1c:24,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171549 | 9.1 |  |
| `p1d-333-s1-cgnm` | `p1d-333-s1` (3200) | 191 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_nm:1` | 0.8 | 5133437 | 9.5 |  |
| `p1d-333-s1-cgsh` | `p1d-333-s1` (3200) | 176 | `gsm8k_short:24,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_nm:1` | 0.8 | 5162838 | 9.4 |  |
| `p1d-333-s1-cgst` | `p1d-333-s1` (3200) | 190 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_st:1` | 0.8 | 5162837 | 9.4 |  |
| `p1d-333-s1-code` | `p1d-333-s1` (3200) | 174 | `gsm8k:4,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1` | 0.8 | 5121757 | 9.4 |  |
| `p1d-333-s1-codegsm` | `p1d-333-s1` (3200) | 193 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1` | 0.8 | 5123964 | 9.5 |  |
| `p1d-333-s1-gsm12` | `p1d-333-s1` (3200) | 105 | `gsm8k:12,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | 5121755 | 9.0 |  |
| `p1d-333-s1-lr04` | `p1d-333-s1` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.4 | 5121760 | 8.9 |  |
| `p1d-333-s1-lr16` | `p1d-333-s1` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 1.6 | 5121761 | 8.9 |  |
| `p1d-333-s1-mm` | `p1d-333-s1` (3200) | 107 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,metamathqa:0.5` | 0.8 | 5121756 | 9.0 |  |
| `p1d-333-s1-nochat` | `p1d-333-s1` (3200) | 21 | `gsm8k:4,mbpp:8,tinygsm:1` | 0.8 | 5121758 | 8.6 |  |
| `p1d-333-s1-ref` | `p1d-333-s1` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | 5121754 | 8.9 |  |
| `p1d-333-s1-tg100` | `p1d-333-s1` (3200) | 122 | `gsm8k:4,mbpp:8,tinygsm_l:1,smoltalk:1` | 0.8 | 5123965 | 9.1 |  |
| `p1d-333-s1-x2` | `p1d-333-s1` (3200) | 169 | `gsm8k:8,mbpp:16,tinygsm:2,smoltalk:2` | 0.8 | 5121759 | 9.3 |  |
| `p1d-333-s2` | `p1d-333-s2` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p1d-333-s2-c1` | `p1d-333-s2` (3200) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171543 | 9.1 |  |
| `p1d-333-s2-c2` | `p1d-333-s2` (3200) | 117 | `gsm8k:4,gsm8k_short:8,gsm8k_1c:16,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171545 | 9.1 |  |
| `p1d-333-s2-c3` | `p1d-333-s2` (3200) | 108 | `gsm8k_short:8,gsm8k_1c:24,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171546 | 9.0 |  |
| `p1d-333-s2-c4` | `p1d-333-s2` (3200) | 118 | `gsm8k:6,gsm8k_1c:24,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | 5171549 | 9.1 |  |
| `p1d-333-s2-cgnm` | `p1d-333-s2` (3200) | 191 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_nm:1` | 0.8 | 5133437 | 9.5 |  |
| `p1d-333-s2-cgsh` | `p1d-333-s2` (3200) | 176 | `gsm8k_short:24,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_nm:1` | 0.8 | 5162838 | 9.4 |  |
| `p1d-333-s2-cgst` | `p1d-333-s2` (3200) | 190 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk_st:1` | 0.8 | 5162837 | 9.4 |  |
| `p1d-333-s2-code` | `p1d-333-s2` (3200) | 174 | `gsm8k:4,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1` | 0.8 | 5121757 | 9.4 |  |
| `p1d-333-s2-codegsm` | `p1d-333-s2` (3200) | 193 | `gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1` | 0.8 | 5123964 | 9.5 |  |
| `p1d-333-s2-gsm12` | `p1d-333-s2` (3200) | 105 | `gsm8k:12,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | 5121755 | 9.0 |  |
| `p1d-333-s2-lr04` | `p1d-333-s2` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.4 | 5121760 | 8.9 |  |
| `p1d-333-s2-lr16` | `p1d-333-s2` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 1.6 | 5121761 | 8.9 |  |
| `p1d-333-s2-mm` | `p1d-333-s2` (3200) | 107 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,metamathqa:0.5` | 0.8 | 5121756 | 9.0 |  |
| `p1d-333-s2-nochat` | `p1d-333-s2` (3200) | 21 | `gsm8k:4,mbpp:8,tinygsm:1` | 0.8 | 5121758 | 8.6 |  |
| `p1d-333-s2-ref` | `p1d-333-s2` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | 5121754 | 8.9 |  |
| `p1d-333-s2-tg100` | `p1d-333-s2` (3200) | 122 | `gsm8k:4,mbpp:8,tinygsm_l:1,smoltalk:1` | 0.8 | 5123965 | 9.1 |  |
| `p1d-333-s2-x2` | `p1d-333-s2` (3200) | 169 | `gsm8k:8,mbpp:16,tinygsm:2,smoltalk:2` | 0.8 | 5121759 | 9.3 |  |
| `p1d-333-tg100` | `p1d-333` (3200) | 122 | `gsm8k:4,mbpp:8,tinygsm_l:1,smoltalk:1` | 0.8 | 5123965 | 9.1 |  |
| `p1d-333-x2` | `p1d-333` (3200) | 169 | `gsm8k:8,mbpp:16,tinygsm:2,smoltalk:2` | 0.8 | 5121759 | 9.3 |  |
| `p1d-w8` | `p1d-w8` (3200) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | – | 9.1 |  |
| `p1d-w8-s1` | `p1d-w8-s1` (3200) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | – | 9.1 |  |
| `p1e-244` | `p1e-244` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p1f-055` | `p1f-055` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p1f-055-s1` | `p1f-055-s1` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p1f-055-s2` | `p1f-055-s2` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p2-fn` | `p2-fn` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `p2-fn-s1` | `p2-fn-s1` (3200) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 8.9 |  |
| `sh12` | `sh12` (2946) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | – | 9.1 |  |
| `sh12-s1` | `sh12-s1` (2946) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | – | 9.1 |  |
| `sh12-s2` | `sh12-s2` (2946) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | – | 9.1 |  |
| `sh16` | `sh16` (3010) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | – | 9.1 |  |
| `sh16-s1` | `sh16-s1` (3010) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | – | 9.1 |  |
| `sh16-s2` | `sh16-s2` (3010) | 123 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_l:1,magicoder:1` | 0.8 | – | 9.1 |  |
| `v0` | `v0` (2520) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | – | 35.2 | yes |
| `v0-pyfirst` | `v0` (2520) | 746 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1` | 0.8 | 5271815 | 44.2 |  |
| `v0-pyfirst-st2` | `v0-pyfirst` (2520) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5271815 | 44.5 |  |
| `v0-pyfirstmm` | `v0` (2520) | 793 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2` | 0.8 | 5277460 | 44.8 |  |
| `v0-pyfirstmm-st2` | `v0-pyfirstmm` (2520) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5277460 | 45.2 |  |
| `v0-r2-pyfirst` | `v0` (2520) | 746 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1` | 0.8 | 5271816 | 44.2 |  |
| `v0-r2-pyfirst-st2` | `v0-r2-pyfirst` (2520) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5271816 | 44.5 |  |
| `v0-r2-pyfirstmm` | `v0` (2520) | 793 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2` | 0.8 | 5277461 | 44.8 |  |
| `v0-r2-pyfirstmm-st2` | `v0-r2-pyfirstmm` (2520) | 102 | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | 0.3 | 5277461 | 45.2 |  |
| `v0-r2-ref` | `v0` (2520) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | 5277457 | 35.2 |  |
| `v0-r2-x1400m2` | `v0` (2520) | 779 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2` | 0.8 | 5277459 | 44.6 |  |
| `v0-ref` | `v0` (2520) | 85 | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | 0.8 | 5277456 | 35.2 |  |
| `v0-x1400m2` | `v0` (2520) | 779 | `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2` | 0.8 | 5267745 | 44.6 |  |

### RL

| Tag | From SFT | Steps | Math / code tokens | Job | % of B | Shared |
|---|---|---|---|---|---|---|
| `d12-333-pyfirst-st2-r1` | `d12-333-pyfirst-st2` | 424 | 1.0e7 / 1.0e7 | 5271818 | 45.2 |  |
| `d12-333-r2-pyfirst-st2-r1` | `d12-333-r2-pyfirst-st2` | 420 | 1.0e7 / 1.0e7 | 5271819 | 45.2 |  |
| `d12-333-x1400m2` | `d12-333-x1400m2` | 1357 | 3.0e7 / 3.0e7 | 5267747 | 46.7 |  |
| `d14-333-cgnm` | `d14-333-cgnm` | 1358 | 3.0e7 / 3.0e7 | 5136165 | 99.8 | yes |
| `d14-333-nc` | `d14-333-nc` | 1318 | 3.0e7 / 3.0e7 | 5164969 | 98.7 |  |
| `d14-333-ncsh` | `d14-333-ncsh` | 1344 | 3.0e7 / 3.0e7 | 5164971 | 98.5 |  |
| `d14-333-ncsh-m4c2` | `d14-333-ncsh` | 1352 | 4.0e7 / 2.0e7 | 5171541 | 98.5 |  |
| `d14-333-r2-ncsh` | `d14-333-r2-ncsh` | 1332 | 3.0e7 / 3.0e7 | 5171537 | 98.5 |  |
| `d14-333-s1000-x1400m2-r1` | `d14-333-s1000-x1400m2` | 424 | 1.0e7 / 1.0e7 | 5228315 | 36.5 |  |
| `d14-333-s2000-x1400m2-r1` | `d14-333-s2000-x1400m2` | 423 | 1.0e7 / 1.0e7 | 5228318 | 56.4 |  |
| `d14-333-s3000-calcfirst-st2-r1` | `d14-333-s3000-calcfirst-st2` | 373 | 1.0e7 / 1.0e7 | 5312259 | 78.0 |  |
| `d14-333-s3000-gcopies-st2-r1` | `d14-333-s3000-gcopies-st2` | 421 | 1.0e7 / 1.0e7 | 5285461 | 77.1 |  |
| `d14-333-s3000-hlite-st2-r1` | `d14-333-s3000-hlite-st2` | 409 | 1.0e7 / 1.0e7 | 5285700 | 77.1 |  |
| `d14-333-s3000-hmin-st2-r1` | `d14-333-s3000-hmin-st2` | 355 | 1.0e7 / 1.0e7 | 5285702 | 76.1 |  |
| `d14-333-s3000-pyfirst-st2-r1` | `d14-333-s3000-pyfirst-st2` | 423 | 1.0e7 / 1.0e7 | 5228743 | 76.1 |  |
| `d14-333-s3000-pyfirst-st2-r3` | `d14-333-s3000-pyfirst-st2` | 1395 | 3.0e7 / 3.0e7 | 5233887 | 78.2 |  |
| `d14-333-s3000-pyfirstm2-st2-r1` | `d14-333-s3000-pyfirstm2-st2` | 420 | 1.0e7 / 1.0e7 | 5271813 | 76.4 |  |
| `d14-333-s3000-pyfirstmm-st2-r1` | `d14-333-s3000-pyfirstmm-st2` | 420 | 1.0e7 / 1.0e7 | 5233863 | 77.1 |  |
| `d14-333-s3000-pyfirstmm-st2-r3` | `d14-333-s3000-pyfirstmm-st2` | 1467 | 3.0e7 / 3.0e7 | 5236114 | 79.3 |  |
| `d14-333-s3000-pyfirstmm-st2c-r1` | `d14-333-s3000-pyfirstmm-st2c` | 421 | 1.0e7 / 1.0e7 | 5250020 | 77.2 |  |
| `d14-333-s3000-pyfirstmm6-st2-r1` | `d14-333-s3000-pyfirstmm6-st2` | 419 | 1.0e7 / 1.0e7 | 5250019 | 79.1 |  |
| `d14-333-s3000-pyfirstmmb-st2-r1` | `d14-333-s3000-pyfirstmmb-st2` | 420 | 1.0e7 / 1.0e7 | 5250021 | 78.0 |  |
| `d14-333-s3000-pyfirstmmb-st2-r3` | `d14-333-s3000-pyfirstmmb-st2` | 1391 | 3.0e7 / 3.0e7 | 5267518 | 80.1 |  |
| `d14-333-s3000-r2-calcfirst-st2-r1` | `d14-333-s3000-r2-calcfirst-st2` | 378 | 1.0e7 / 1.0e7 | 5312260 | 78.0 |  |
| `d14-333-s3000-r2-gcopies-st2-r1` | `d14-333-s3000-r2-gcopies-st2` | 420 | 1.0e7 / 1.0e7 | 5285462 | 77.1 |  |
| `d14-333-s3000-r2-hlite-st2-r1` | `d14-333-s3000-r2-hlite-st2` | 414 | 1.0e7 / 1.0e7 | 5285701 | 77.1 |  |
| `d14-333-s3000-r2-hmin-st2-r1` | `d14-333-s3000-r2-hmin-st2` | 336 | 1.0e7 / 1.0e7 | 5285703 | 76.1 |  |
| `d14-333-s3000-r2-pyfirst-st2-r1` | `d14-333-s3000-r2-pyfirst-st2` | 422 | 1.0e7 / 1.0e7 | 5236082 | 76.1 |  |
| `d14-333-s3000-r2-pyfirstm2-st2-r1` | `d14-333-s3000-r2-pyfirstm2-st2` | 418 | 1.0e7 / 1.0e7 | 5271814 | 76.4 |  |
| `d14-333-s3000-r2-pyfirstmm-st2-r1` | `d14-333-s3000-r2-pyfirstmm-st2` | 419 | 1.0e7 / 1.0e7 | 5236083 | 77.1 |  |
| `d14-333-s3000-r2-pyfirstmm-st2c-r1` | `d14-333-s3000-r2-pyfirstmm-st2c` | 421 | 1.0e7 / 1.0e7 | 5251231 | 77.2 |  |
| `d14-333-s3000-r2-pyfirstmmb-st2-r1` | `d14-333-s3000-r2-pyfirstmmb-st2` | 419 | 1.0e7 / 1.0e7 | 5263076 | 78.0 |  |
| `d14-333-s3000-r2-ref1400` | `d14-333-s3000-r2-ref1400` | 1339 | 3.0e7 / 3.0e7 | 5267742 | 76.2 |  |
| `d14-333-s3000-r2-x1400m2` | `d14-333-s3000-r2-x1400m2` | 1334 | 3.0e7 / 3.0e7 | 5267740 | 78.3 |  |
| `d14-333-s3000-r2-x1400m2-r1` | `d14-333-s3000-r2-x1400m2` | 422 | 1.0e7 / 1.0e7 | 5271821 | 76.3 |  |
| `d14-333-s3000-ref` | `d14-333-s3000-ref` | 1424 | 3.0e7 / 3.0e7 | 5267743 | 64.7 |  |
| `d14-333-s3000-ref-r1` | `d14-333-s3000-ref` | 444 | 1.0e7 / 1.0e7 | 5271820 | 62.5 |  |
| `d14-333-s3000-ref1400` | `d14-333-s3000-ref1400` | 1267 | 3.0e7 / 3.0e7 | 5267741 | 76.2 |  |
| `d14-333-s3000-x1400m2` | `d14-333-s3000-x1400m2` | 1331 | 3.0e7 / 3.0e7 | 5211530 | 78.3 |  |
| `d14-333-s3000-x1400m2-avg4` | `d14-333-s3000-x1400m2` | 1300 | 2.9e7 / 2.9e7 | 5211530 | 78.2 |  |
| `d14-333-s3000-x1400m2-avg9` | `d14-333-s3000-x1400m2` | 1300 | 2.9e7 / 2.9e7 | 5211530 | 78.2 |  |
| `d14-333-s3000-x1400m2-r06` | `d14-333-s3000-x1400m2` | 249 | 6.0e6 / 6.0e6 | 5228640 | 75.9 |  |
| `d14-333-s3000-x1400m2-r1` | `d14-333-s3000-x1400m2` | 420 | 1.0e7 / 1.0e7 | 5228319 | 76.3 |  |
| `d14-333-s3000-x1400m2b128-r1` | `d14-333-s3000-x1400m2b128` | 385 | 1.0e7 / 1.0e7 | 5228559 | 76.3 |  |
| `d14-333-s3000-x1400m2mm-st2-r1` | `d14-333-s3000-x1400m2mm-st2` | 413 | 1.0e7 / 1.0e7 | 5228558 | 78.4 |  |
| `d14-333-s4000-ncsh` | `d14-333-s4000-ncsh` | 2100 | 4.8e7 / 4.8e7 | 5171542 | 87.1 |  |
| `d14-333-s4000-ncsh-f9` | `d14-333-s4000-ncsh` | 1800 | 4.1e7 / 4.1e7 | 5178131 | 86.4 |  |
| `d14-333-s4000-ncsh-r3` | `d14-333-s4000-ncsh` | 1290 | 3.0e7 / 3.0e7 | 5178127 | 85.3 |  |
| `d14-333-s4000-r2-x700` | `d14-333-s4000-r2-x700` | 1271 | 3.0e7 / 3.0e7 | 5178130 | 90.8 |  |
| `d14-333-s4000-r2-x700m2` | `d14-333-s4000-r2-x700m2` | 1313 | 3.0e7 / 3.0e7 | 5186228 | 91.7 |  |
| `d14-333-s4000-r2-x700m2-avg4` | `d14-333-s4000-r2-x700m2` | 1300 | 3.0e7 / 3.0e7 | 5186228 | 91.7 |  |
| `d14-333-s4000-x350` | `d14-333-s4000-x350` | 1270 | 3.0e7 / 3.0e7 | 5178128 | 87.5 |  |
| `d14-333-s4000-x700` | `d14-333-s4000-x700` | 1149 | 3.0e7 / 3.0e7 | 5176065 | 90.7 |  |
| `d14-333-s4000-x700m2` | `d14-333-s4000-x700m2` | 1325 | 3.0e7 / 3.0e7 | 5178129 | 91.7 |  |
| `d14-333-s4000-x700m2-avg4` | `d14-333-s4000-x700m2` | 1300 | 2.9e7 / 2.9e7 | 5178129 | 91.6 |  |
| `d14-333-s4000-x700m2inv` | `d14-333-s4000-x700m2inv` | 1181 | 3.0e7 / 3.0e7 | 5211529 | 92.2 |  |
| `d14-333-s4000-x700m3` | `d14-333-s4000-x700m3` | 1316 | 3.0e7 / 3.0e7 | 5186229 | 92.7 |  |
| `d14-3k-pyfirstmmb-st2-r1` | `d14-3k-pyfirstmmb-st2` | 422 | 1.0e7 / 1.0e7 | 5311527 | 78.0 |  |
| `d14-3k-r2-pyfirstmmb-st2-r1` | `d14-3k-r2-pyfirstmmb-st2` | 421 | 1.0e7 / 1.0e7 | 5311528 | 78.0 |  |
| `d14-mix-pyfirstmmb-st2-r1` | `d14-mix-pyfirstmmb-st2` | 418 | 1.0e7 / 1.0e7 | 5309160 | 93.1 |  |
| `d14-mix-r2-pyfirstmmb-st2-r1` | `d14-mix-r2-pyfirstmmb-st2` | 420 | 1.0e7 / 1.0e7 | 5309161 | 93.1 |  |
| `d14-web-pyfirstmm-st2-r1` | `d14-web-pyfirstmm-st2` | 422 | 1.0e7 / 1.0e7 | 5277463 | 92.2 |  |
| `d14-web-r2-pyfirstmm-st2-r1` | `d14-web-r2-pyfirstmm-st2` | 423 | 1.0e7 / 1.0e7 | 5277464 | 92.2 |  |
| `d16-w8-pyfirstmm-st2-r1` | `d16-w8-pyfirstmm-st2` | 418 | 1.0e7 / 1.0e7 | 5250018 | 88.9 |  |
| `d20-333-s4000-r2-x700m2` | `d20-333-s4000-r2-x700m2` | 975 | 3.0e7 / 3.0e7 | 5211528 | 95.7 |  |
| `d20-333-s4000-r2-x700m2-r06` | `d20-333-s4000-r2-x700m2` | 247 | 6.0e6 / 6.0e6 | 5228745 | 93.1 |  |
| `d20-333-s4000-x700m2` | `d20-333-s4000-x700m2` | 893 | 3.0e7 / 3.0e7 | 5186231 | 95.6 |  |
| `d20-333-s4000-x700m2-r06` | `d20-333-s4000-x700m2` | 247 | 6.0e6 / 6.0e6 | 5228744 | 93.1 |  |
| `p1d-333-cgnm` | `p1d-333-cgnm` | 476 | 1.0e7 / 1.0e7 | 5133437 | 9.7 |  |
| `p1d-333-cgnm-m2` | `p1d-333-cgnm` | 532 | 2.0e7 / 0.0e0 | 5162836 | 9.8 |  |
| `p1d-333-cgsh` | `p1d-333-cgsh` | 488 | 1.0e7 / 1.0e7 | 5162838 | 9.7 |  |
| `p1d-333-cgst` | `p1d-333-cgst` | 480 | 1.0e7 / 1.0e7 | 5162837 | 9.7 |  |
| `p1d-333-code` | `p1d-333-code` | 448 | 1.0e7 / 1.0e7 | 5123966 | 9.6 |  |
| `p1d-333-codegsm-r1` | `p1d-333-codegsm` | 476 | 1.0e7 / 1.0e7 | 5133438 | 9.8 |  |
| `p1d-333-codegsm-r3` | `p1d-333-codegsm` | 1195 | 3.0e7 / 3.0e7 | 5133439 | 10.3 |  |
| `p1d-333-s1-cgnm` | `p1d-333-s1-cgnm` | 478 | 1.0e7 / 1.0e7 | 5133437 | 9.7 |  |
| `p1d-333-s1-cgnm-m2` | `p1d-333-s1-cgnm` | 541 | 2.0e7 / 0.0e0 | 5162836 | 9.8 |  |
| `p1d-333-s1-cgsh` | `p1d-333-s1-cgsh` | 507 | 1.0e7 / 1.0e7 | 5162838 | 9.7 |  |
| `p1d-333-s1-cgst` | `p1d-333-s1-cgst` | 483 | 1.0e7 / 1.0e7 | 5162837 | 9.7 |  |
| `p1d-333-s1-code` | `p1d-333-s1-code` | 451 | 1.0e7 / 1.0e7 | 5123966 | 9.6 |  |
| `p1d-333-s1-codegsm-r1` | `p1d-333-s1-codegsm` | 482 | 1.0e7 / 1.0e7 | 5133438 | 9.8 |  |
| `p1d-333-s1-codegsm-r3` | `p1d-333-s1-codegsm` | 1291 | 3.0e7 / 3.0e7 | 5133439 | 10.3 |  |
| `p1d-333-s2-cgnm` | `p1d-333-s2-cgnm` | 492 | 1.0e7 / 1.0e7 | 5133437 | 9.7 |  |
| `p1d-333-s2-cgnm-m2` | `p1d-333-s2-cgnm` | 543 | 2.0e7 / 0.0e0 | 5162836 | 9.7 |  |
| `p1d-333-s2-cgsh` | `p1d-333-s2-cgsh` | 512 | 1.0e7 / 1.0e7 | 5162838 | 9.7 |  |
| `p1d-333-s2-cgst` | `p1d-333-s2-cgst` | 496 | 1.0e7 / 1.0e7 | 5162837 | 9.7 |  |
| `p1d-333-s2-code` | `p1d-333-s2-code` | 453 | 1.0e7 / 1.0e7 | 5123966 | 9.6 |  |
| `p1d-333-s2-codegsm-r1` | `p1d-333-s2-codegsm` | 498 | 1.0e7 / 1.0e7 | 5133438 | 9.8 |  |
| `p1d-333-s2-codegsm-r3` | `p1d-333-s2-codegsm` | 1134 | 3.0e7 / 3.0e7 | 5133439 | 10.3 |  |
| `v0-pyfirst-st2-r1` | `v0-pyfirst-st2` | 423 | 1.0e7 / 1.0e7 | 5271815 | 45.2 |  |
| `v0-pyfirstmm-st2-r1` | `v0-pyfirstmm-st2` | 422 | 1.0e7 / 1.0e7 | 5277460 | 45.8 |  |
| `v0-r2-pyfirst-st2-r1` | `v0-r2-pyfirst-st2` | 422 | 1.0e7 / 1.0e7 | 5271816 | 45.2 |  |
| `v0-r2-pyfirstmm-st2-r1` | `v0-r2-pyfirstmm-st2` | 420 | 1.0e7 / 1.0e7 | 5277461 | 45.8 |  |
| `v0-r2-ref-r1` | `v0-r2-ref` | 446 | 1.0e7 / 1.0e7 | 5277457 | 36.0 |  |
| `v0-r2-x1400m2-r1` | `v0-r2-x1400m2` | 427 | 1.0e7 / 1.0e7 | 5277459 | 45.3 |  |
| `v0-ref-r1` | `v0-ref` | 451 | 1.0e7 / 1.0e7 | 5277456 | 36.0 |  |
| `v0-x1400m2` | `v0-x1400m2` | 1362 | 3.0e7 / 3.0e7 | 5267745 | 46.7 |  |
| `v0-x1400m2-r1` | `v0-x1400m2` | 427 | 1.0e7 / 1.0e7 | 5277458 | 45.3 |  |
| `x700m2-cross` | `d14-333-s4000-r2-x700m2` | 1325 | 3.0e7 / 3.0e7 | 5186228 | 103.7 |  |
