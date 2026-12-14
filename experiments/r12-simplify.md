# Round 12: a simpler H4, and two open comparisons

**Done 2026-12-13.** H4's SFT and `d14-333` step 3000 stay (Results). Next: `r13-plain-schedule.md`, `r14-stage-order.md`.

Written 2026-12-12, before any result. Index: `STATUS.md`.

**Changed 2026-12-12 ~17:20, while every job was still queued:** the model to submit is H4 again (48.59 ± 1.85), not G. H4 = G plus MetaMath's
backward questions (`metamath_bwd:1`). Under round 9's last rule H4 had replaced G (2-run mean 48.59 ≥ 48.41, second run an exception);
G was then preferred for simplicity, for a lead of 2.18. So `glite` and `gmin`, which simplified G, are cancelled before starting and
replaced by `hlite` and `hmin`, the same cuts on H4. Rules 1 and 2 move with H4's score; rule 3 is unchanged.

## Questions

H4 (48.59 ± 1.85, 14.3 / 69.5 / 69.8 / 40.8, 78.0% of B, 2 runs) is the recipe to submit. Before the freeze:

1. Can it use fewer datasets at a similar score?
2. Is the mixed pretraining data better at 14 layers once the model runs its full schedule? So far: mixed, stopped at step 3000 of
   4666, 46.41; web only, full 3759 steps, 39.70. At 12 layers mixed data loses by 4.01.
3. Do MetaMath's GSM8K copies hurt? The only run with them (28.47, after 38.08 before RL) also used another stage 1 mix.

## Runs

All SFT runs: G's settings (`d14-333` step 3000, stage 1 LR 0.8 and batch 512; stage 2 LR 0.3, batch 128, unembedding LR 0.008;
RL 1e7 math + 1e7 code; `breadth.json`). Run 2 of each pair is `-r2` with `NANOCHAT_SEED=1`: same data order and RL problems, so
the two differ by GPU nondeterminism only.

| Name | Stage 1 | Stage 2 | Base | % of B (est.) |
|---|---|---|---|---|
| H4 (reference) | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1` | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` | `d14-333` step 3000 | 78.0 |
| G (reference for `gcopies`) | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2` | as H4 | same | 77.1 |
| `hlite` ×2 | `tinygsm_xl:2,magicoder:1,metamath_new:2,metamath_bwd:1` | `gsm8k:5,mbpp:4` | same | ~77 |
| `hmin` ×2 | `tinygsm_xl:2,metamath_new:2,metamath_bwd:1` | `gsm8k:5,mbpp:4` | same | ~76 |
| `gcopies` ×2 | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_fwd:1` | as G | same | ~77 |
| `d14-mix` ×1 | pretraining: ⅓ web / math / code, 14 layers, 3759 steps × 512 × 1024 (12 tokens per parameter), full schedule; V0's SFT as readout | – | – | 74.9 |
| final SFT on `d14-mix` ×2 | by rule 2 below, with `--weight-decay 0.053` (the value G inherited at step 3000) | same | `d14-mix` step 3759 | ≤ 92 |

- `metamath_fwd` is `metamath_new` plus the questions that are GSM8K train problems word for word: 148,095 rows, against
  2 × 75,722 = 151,444 for `metamath_new:2`. Same amount of MetaMath, only the copies differ.
- Stage 2 of `hlite` and `hmin` loses its TinyGSM share, about two thirds of the stage's text: expect about 50 steps instead of 102.
  A large arithmetic or python_math change can come from that as well as from the dropped sources.

## Rules, fixed before the results

1. A simpler SFT passes if its 2-run mean is at least 46.6 (within 2 of H4). The simplest that passes replaces H4's: `hmin`, then
   `hlite`, then H4.
2. `d14-mix` gets the SFT chosen by rule 1. It replaces `d14-333` step 3000 if its 2-run mean is at least 46.6; otherwise
   `d14-333` stays, whatever the two readouts say.
3. `gcopies` does not change the recipe. The claim "the copies hurt" holds if its mean is at least 2 below G's and its math reward
   starts higher (first 10 math steps, G 0.58) and falls during RL: a 50-step math bin at least 0.1 below that start (bins as in
   `r9-explore.md`; G's lowest bin is 0.62). Otherwise the report drops the claim. (Threshold added 2026-12-12 while every job was queued.)
4. Every run counts, a collapse included.

Expected: `hlite` 44–49, `hmin` 42–49 (mbpp_easy at risk), `gcopies` 30–42; no estimate for `d14-mix`.

## Results

Read 2026-12-13 03:55 (`gcopies` 04:45, `d14-mix` with H4's SFT 07:50). Scores after stage 1 → stage 2 → RL; subsets mbpp_easy / python_math / arithmetic / gsm8k_easy.

| Run | Run 1 | Run 2 | Mean after RL | Subsets (mean) | % of B |
|---|---|---|---|---|---|
| H4 (reference) | – | – | 38.05 → 43.09 → 48.59 ± 1.85 | 14.3 / 69.5 / 69.8 / 40.8 | 78.0 |
| `hlite` | 32.20 → 25.64 → 24.98 | 31.71 → 16.46 → 34.16 | 31.96 → 21.05 → 29.57 ± 6.49 | 3.3 / 29.3 / 53.8 / 32.0 | 77.1 |
| `hmin` | 30.89 → 20.63 → 5.06 | 31.19 → 18.11 → 2.34 | 31.04 → 19.37 → 3.70 ± 1.92 | 1.1 / 0.0 / 8.3 / 5.4 | 76.1 |
| G (reference for `gcopies`) | – | – | 32.56 → 41.44 → 46.41 ± 1.79 | 8.8 / 77.8 / 62.0 / 37.1 | 77.1 |
| `gcopies` | 33.07 → 44.29 → 45.43 | 34.42 → 37.19 → 45.20 | 33.75 → 40.74 → 45.31 ± 0.17 | 9.9 / 72.0 / 60.3 / 39.1 | 77.1 |
| `d14-mix`, V0's SFT (readout) | 13.23 | – | – | 6.6 / 31.5 / 6.0 / 8.8 | 76.6 |
| `d14-mix`, H4's SFT | 34.55 → 43.31 → 41.30 | 33.29 → 37.66 → 40.89 | 33.92 → 40.48 → 41.09 ± 0.29 | 13.7 / 68.8 / 38.0 / 43.9 | 93.1 |

- **Rule 1:** neither passes 46.6, so H4's SFT stays. `d14-mix` gets H4's SFT (rule 2): `mix-h4` and `mix-h4-r2`, jobs 5309160 and
  5309161, submitted 2026-12-13 03:53 (`PART=2 SFT=h4`, tags `d14-mix-pyfirstmmb-st2-r1` and `d14-mix-r2-pyfirstmmb-st2-r1`).
- Stage 1 without SmolTalk-Python ends about 6 below H4's stage 1 (31.96 and 31.04 against 38.05), with or without Magicoder.
- The shorter stage 2 (`gsm8k:5,mbpp:4`, no `gsm8k_short` and no TinyGSM) lowers the score instead of raising it: python_math goes from
  79.0 / 76.0 to 24.0 / 0.0 for `hlite` and from 70.5 / 74.0 to 0.0 / 0.0 for `hmin`. Stage 2 had 52 steps (102 in H4).
- After RL `hmin` collapses (about 520 answer tokens a problem, against 200 to 230 for `hlite`); it counts (rule 4).
- Stage 1 and stage 2 changed together, so these runs do not say which dropped source matters. The report can only say that this
  simpler SFT loses about 19 points.
- **Rule 3:** `gcopies` is 1.10 below G, not 2, and its math reward does not fall: first 10 math steps 0.593 and 0.603 (G 0.58),
  lowest bin the first one both times (0.633 and 0.636, steps 1–50), last bin 0.713 and 0.654. The report drops the claim that the
  copies hurt. The earlier drop during RL (38.08 → 28.47) came with another stage 1 mix and did not repeat.
- **Rule 2:** `d14-mix` with H4's SFT reaches 41.09 ± 0.29, below 46.6, so `d14-333` step 3000 stays and the recipe does not
  change. The gap is in arithmetic (38.0 against H4's 69.8); mbpp_easy and python_math are within 1, gsm8k_easy is 3.1 higher. Stage 1 ends
  4 below H4's (33.92 against 38.05). Same mix, size and SFT as `d14-333` step 3000; the differences are the full schedule (3759
  steps, learning rate down to 0, against step 3000 of 4666) and 25% more pretraining steps. Each was pretrained once.
- `d14-mix` pretraining: 3759 steps, val bpb 0.888 (`d14-333`, 4666 steps: 0.878). Source bpb at the end: web 1.016, math 0.709,
  code 0.485.

## Job index

Submitted 2026-12-12 at commit f21a9e9 with `experiments/r12-submit.sh`: `d14-mix` and `gcopies` at 16:30 (`PART=1`), `hlite` and `hmin` at 17:24
(`PART=h`). `glite` (5285456, 5285457) and `gmin` (5285459, 5285460) were cancelled at 17:24, before starting. Results: `~/wt/f21a9e9ded/results/<tag>-rl.json` on
Kuma; after each SFT stage `<tag without -st2-r1>.json` and `<tag without -r1>.json`. Logs: `~/cs433-llm/logs/<name>-<job>.out`.

| Job | Name | Final tag |
|---|---|---|
| 5285455 | d14-mix | base `d14-mix` (checkpoints every 1000 steps and 3759); readout SFT `d14-mix` |
| 5285700 | hlite | `d14-333-s3000-hlite-st2-r1` |
| 5285701 | hlite-r2 | `d14-333-s3000-r2-hlite-st2-r1` |
| 5285702 | hmin | `d14-333-s3000-hmin-st2-r1` |
| 5285703 | hmin-r2 | `d14-333-s3000-r2-hmin-st2-r1` |
| 5285461 | gcopies | `d14-333-s3000-gcopies-st2-r1` |
| 5285462 | gcopies-r2 | `d14-333-s3000-r2-gcopies-st2-r1` |
| 5309160 | mix-h4 | `d14-mix-pyfirstmmb-st2-r1` |
| 5309161 | mix-h4-r2 | `d14-mix-r2-pyfirstmmb-st2-r1` |

The last two were submitted 2026-12-13 03:53 with `PART=2 SFT=h4` (rule 1 kept H4's SFT): `mix-h4` 5309160, `mix-h4-r2` 5309161.
