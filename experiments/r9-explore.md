# Round 9: exploring around G

**History.** Superseded: the current model and next steps are in `STATUS.md`. H4, kept here, is the current model again since 2026-12-12 (it had been set aside for a day in favour of G).

Written 2026-12-09, before any result. Index: `STATUS.md`. Freeze moved to ~Dec 11.

Reference: G (`r8-breadth.md`), **46.41 ± 1.79** (45.14, 47.67), 8.8 / 77.8 / 62.0 / 37.1, 77.1% of B. Stages: pretraining 59.7%, SFT 15.8%,
calculator stage 0.5%, RL 1.0%; 22.9% unused.

## Where G loses points

Both seeds, val suite, from the completion dumps (`tools/math_diagnosis.py`, `tools/code_diagnosis.py`). Gains are upper bounds.

| Gap | Evidence | Up to |
|---|---|---|
| Math in the calculator format | gsm8k_easy 37.1, the same problems as Python 60.2 (`scripts/probe.py`). Wrong plan in 35% of gsm8k_easy | ~+6 |
| Negative answers | 25 of 200 arithmetic questions; 0 and 1 right. 7 and 11 compute the value with the calculator, then drop the sign. The catalog has almost nothing to teach it (below) | ~+3 |
| Inverse questions ("had some… now has 91… at first?") | 46 of 200 python_math; 18 and 22 right, against 87% for the others | ~+2.5 |
| mbpp | 14.3 / 15.4 after SFT stage 1, 7.7 / 7.7 after the calculator stage, 5.5 / 12.1 after RL. 45% fail the test shown in the prompt | ~+1.5 |

MetaMath is about 7% of the stage 1 text and gave +5.0 (F → G). Averaging two RL seeds did not help in round 8 (x700m2: 35.55 against 39.01 / 35.64).

## Arms

One seed each, seed 42. G's own seed 42 run is 45.14.

| Arm | Change from G | Tag | Question |
|---|---|---|---|
| H1 | `metamath_new:6` instead of `:2` in stage 1 (about +2% of B) | `d14-333-s3000-pyfirstmm6-st2-r1` | does more MetaMath keep helping? |
| H2 | stage 2 also `magicoder:0.1,smoltalk_py:0.1`, from G's stage 1 checkpoint | `d14-333-s3000-pyfirstmm-st2c-r1` | can stage 2 keep mbpp? |
| H4 | `metamath_bwd:1` added to stage 1 (MetaMath backward questions, 76,710 rows) | `d14-333-s3000-pyfirstmmb-st2-r1` | do backward questions fix inverse python_math? |
| H5 | d16 × 1024 (235M scaling params), 1.2B pretraining tokens (2288 steps, schedule planned for that length), `--doc-windows 8`; then G's SFT with `--weight-decay 0.053` (the value G inherited at step 3000) and RL 1e7/1e7. 88.9% of B | base `d16-w8`, final `d16-w8-pyfirstmm-st2-r1` | a larger model with less pretraining |

- Round 7 found nothing from repeating TinyGSM inverse questions (`tinygsm_inv`, 1 seed); H4 uses prose solutions instead.
- H5 changes three things (size, schedule, loader). The loader fix alone gave no gain at d8 (round 8, D).
- H2 reuses `d14-333-s3000-pyfirstmm`: compare it with G seed 42 (stage 2: 41.72, mbpp 7.7; RL: 45.14, mbpp 5.5).
- H1 and H4 show the RL math problems more often: H1 triples MetaMath's paraphrases of GSM8K questions, and every backward row of H4 is a GSM8K
  train problem with its answer given (round 8, B: such copies start RL at 0.90 and it collapses). Hence the validity check below.
- H5's pretraining weight decay is scaled by `base_train` for 12 tokens per parameter (0.131, as for 2.8B tokens), while it trains on 1.2B;
  d14-333 got 0.188 for 2.45B. Left at the code's default.
- Not run: negative answers (H3 in the first draft). The MetaMath catalog source is GSM8K-derived, and GSM8K train has 3 problems with a negative
  answer (two temperature averages, one sum of odd numbers), so `my_filters:metamath_negative` only finds rewrites of those 3. The source stays
  in `breadth.json`; it is not used.

## Rules, fixed before the results

- Second seed: score ≥ 47.7 (above both G seeds), or the arm's own check passes with a score ≥ 44.6 (G mean − 1 sd). For H2 it starts from
  G seed 1's stage 1 (`d14-333-s3000-r2-pyfirstmm`, compared with 47.67).
- Replaces G: 2-seed mean at least 2 above 46.41, as in round 8.
- Dropped otherwise. A subset on one seed has a standard error of 3–4 points (46 items for the inverse questions).
- Checks, G in brackets: H1 gsm8k_easy ≥ 42 [37.1]. H2 mbpp ≥ 12 after stage 2 [seed 42: 7.7]. H4 ≥ 28 of 46 inverse python_math right [18, 22]. H5 python_math and mbpp after SFT stage 1
  above G's [75.5, 14.8].
- Validity, all arms (G's check in round 8): mean math reward over the first 10 RL math steps below 0.7 and no math bin under 0.4 [G: 0.58, 0.62].
  An arm that fails it is read as memorising the RL problems; its score does not count for or against its idea.
- Winners are combined next (H2 is a stage-2 change and combines with any of the others).

## Jobs

Submitted 2026-12-09, commit 53895c2. Every arm ends with RL 1e7/1e7 and `PROBE=1`.

| Job | Name | Arm | Setup |
|---|---|---|---|
| 5248606 | prep-r9 | – | builds `metamath_bwd` (76,710 train rows) and `metamath_neg` (74, not used) |
| 5250017 | d16-pt | H5 | pretrains `d16-w8`, 2288 steps × 512 × 1024, no readout SFT |
| 5250018 | d16-g | H5 | after 5250017: `d16-w8-pyfirstmm`, then `-st2`, RL |
| 5250019 | h1-mm6 | H1 | `d14-333-s3000-pyfirstmm6`, then `-st2`, RL |
| 5250020 | h2-st2c | H2 | `-st2c` from `d14-333-s3000-pyfirstmm`, RL |
| 5250021 | h4-mmb | H4 | `d14-333-s3000-pyfirstmmb`, then `-st2`, RL |
| 5251231 | h2-st2c-r2 | H2 | second run (commit 94dd14e): `-st2c` from `d14-333-s3000-r2-pyfirstmm`, RL; compared with 47.67 |
| 5263076 | h4-mmb-r2 | H4 | second run (commit 919dfa4), **an exception to the rules** asked for on 2026-12-10: H4 missed its bar (47.28 < 47.7) and its check; counts only if the 2-run mean is ≥ 48.41 |

## Results: H1, H2, H4

Official scores, seed 42; three scores = after SFT stage 1 → stage 2 → RL. Subsets: mbpp_easy / python_math / arithmetic / gsm8k_easy, after RL.

| Arm | Score | Subsets | % of B |
|---|---|---|---|
| G seed 42 (reference) | 32.36 → 41.72 → 45.14 | 5.5 / 75.5 / 63.5 / 36.1 | 77.1 |
| H1 `metamath_new:6` | 30.92 → 38.36 → 42.06 | 17.6 / 74.0 / 44.0 / 32.7 | 79.1 |
| H2 stage 2 + Python data | (G's) → 39.54 → 45.75 | 16.5 / 70.0 / 55.0 / 41.5 | 77.2 |
| H4 + `metamath_bwd:1` | 39.09 → 38.99 → 47.28 | 12.1 / 69.0 / 64.5 / 43.5 | 78.0 |

| Arm | Validity: first 10 math steps, lowest bin | Own check | Inverse right (of 46) | Probe, 8 samples at T=1 | Rule |
|---|---|---|---|---|---|
| G seeds 42 / 1 | 0.58, 0.62 | – | 18 / 22 | 42.36 / 41.29 | – |
| H1 | 0.60, 0.64 | gsm8k_easy 32.7 < 42 ✗ | 28 | 38.72 | dropped |
| H2 | 0.57, 0.63 | mbpp after stage 2 12.1 ≥ 12 ✓ (11 of 91) | 19 | 39.63 | second seed |
| H4 | 0.63, 0.65 | 23 < 28 ✗ | 23 | 44.30 | dropped (47.28 < 47.7) |

Inverse counts are from the completion dumps (`tools/dump_summary.py`); the probe is a diagnostic, not a rule. Three independent readings of the rules
gave the same calls.

- H1: more MetaMath helps the inverse questions (28 of 46) but not gsm8k_easy, and the calculator stage teaches far less arithmetic
  (23.5 after stage 2, G 51.0 / 48.0; 44.0 after RL). Answer to its question: no.
- H2: stage 2 keeps mbpp (12.1 against 7.7; 16.5 after RL against 5.5) and gsm8k_easy rises, but arithmetic (−8.5) and python_math (−5.5)
  fall: +0.61 over G seed 42 on the same stage 1. The check passes by one problem.
- H4: backward questions do not fix inverse python_math (23 of 46), and the other python_math questions fall (114 of 154, G 132 / 135).
  The gain is elsewhere: gsm8k_easy 43.5, the best so far, already 45.6 after stage 1 (G 32.7); stage 1 scores 39.09 (G 32.36). Its probe
  score is the only one of the round above both G seeds. Dropped by the rules.
- All three H arms lost python_math during RL (−6.0, −3.5, −0.5) while both G runs gained (+2.0, +8.5); same code and data (checked from 7669cf0).
- Seeds: `NANOCHAT_SEED` only sets the weight init, which a run loading a checkpoint never uses. SFT order is fixed (`random.Random(42)`),
  RL problems and rollouts are seeded per problem. Every post-training "second seed" so far, G's included, is the same run again, apart from
  GPU nondeterminism: G's 45.14 / 47.67 is that spread.

## Results: H2 second run, H5

| Arm | Score | Subsets (after RL) | % of B | Validity | Check |
|---|---|---|---|---|---|
| H2, from G's second stage 1 | 41.66 → 46.96 | 14.3 / 70.0 / 60.0 / 43.5 | 77.2 | 0.61, 0.65 | mbpp after stage 2 11.0 (< 12 this time) |
| H2, 2 runs | **46.36 ± 0.86** (45.75, 46.96) | 15.4 / 70.0 / 57.5 / 42.5 | 77.2 | | G 46.41 ± 1.79 |
| H5 `d16-w8` (val bpb 0.936) | 31.85 → 34.71 → 36.39 | 7.7 / 70.5 / 32.0 / 35.4 | 88.9 | 0.62, 0.66 | after stage 1 python_math 71.0 < 75.5 ✗, mbpp 17.6 > 14.8 |

- H2 is neutral: same mean as G, paired differences +0.61 and −0.71. It moves points from arithmetic and python_math to mbpp and
  gsm8k_easy. Dropped (needs ≥ 48.41).
- H5 is far below G (36.39): python_math and arithmetic are lower at every stage, and the calculator stage teaches little arithmetic
  (30.0 after stage 2, G 51.0). 1.2B tokens are too few for 235M parameters here; it also uses 12% more of B. Dropped.
- After H1, H2 and H5, G stays the best; the H4 repeat is the only run left.

## Results: H4 second run

| Arm | Score | Subsets (after RL) | % of B | Validity | Check |
|---|---|---|---|---|---|
| H4, second run (`d14-333-s3000-r2-pyfirstmmb`) | 37.01 → 47.18 → 49.89 | 16.5 / 70.0 / 75.0 / 38.1 | 78.0 | 0.605, 0.66 | inverse 18 of 46 < 28 ✗ (others 122 of 154) |
| H4, 2 runs | **48.59 ± 1.85** (47.28, 49.89) | 14.3 / 69.5 / 69.8 / 40.8 | 78.0 | | G 46.41 ± 1.79 |

- The exception's bar (2-run mean ≥ 48.41) is met by 0.18: H4 replaces G under the rules.
- Its own check fails on both runs (23 and 18 of 46): backward questions do not fix the inverse questions. The gain is in a different
  subset each time (gsm8k_easy 43.5 in the first run, arithmetic 75.0 in the second, the best so far); python_math is lower in both
  (69.0, 70.0; G 75.5, 80.0).
- The two runs differ by GPU nondeterminism only: 47.28 / 49.89 after RL, 38.99 / 47.18 after stage 2. The gap to G (+2.18) is the size
  of that spread.

## H4 with RL 3e7

Written 2026-12-10 and committed while 5267518 was still pending (no RL step run). H4's RL 1e7/1e7 comes from G and was never tested
on H4. On the same SFT checkpoint, 1e7 → 3e7 gave +7.57 (`x1400m2`), +1.99 (F) and −22.10 (G, collapse).

- Setup: RL 3e7/3e7 from the existing `d14-333-s3000-pyfirstmmb-st2` (H4's first run), tag `…-st2-r3`, `PROBE=1`; about 80% of B (78.0%
  with 1e7). Commit f21a9e9: since 53895c2 only the SFT row order became seedable (default unchanged); the RL, evaluation and probe code
  are the same.
- Compared with the same checkpoint at RL 1e7: 47.28 (12.1 / 69.0 / 64.5 / 43.5). Final checkpoint only.
- The math bins decide stability: from the job log's `Step N | math | mean reward R` lines, bins of 50 RL steps counted over math and
  code together (1–50, 51–100, …; the last, shorter bin counts), each the plain mean of R over its math steps, compared with 0.4
  unrounded. Lowest bins with 1e7: H4 0.654 and 0.655, G 0.620 and 0.627. Code bins the same way, reported only. The first 10 math steps
  (mean R of the first 10 math lines) are reported only: the run starts like the 1e7 one (0.63).
- Second run if the score is ≥ 50.48 (+3.2, above every after-RL gap between repeat d14 runs; largest 3.15, `x700m2`) and no math bin is
  under 0.4 [lowest with 3e7: `x1400m2` 0.17, f-long 0.01, g-long 0.02]: the same from H4's second checkpoint
  (`d14-333-s3000-r2-pyfirstmmb-st2`, 49.89 with 1e7).
- RL 3e7 enters the recipe if the 2-run mean is ≥ 50.59 (2 above 48.59, as in rounds 8 and 9) and neither run has a math bin under 0.4.
  Scores compare at 2 decimals; a 2-run mean is the mean of the two rounded scores, rounded half up (46.405 → 46.41). Two runs, because
  the graders may re-run the runner and compare the validation score (README §9). Every d14 log at 3e7 so far dips (`r8-breadth.md`), so
  keeping 1e7 is the expected outcome.
- Otherwise H4 keeps RL 1e7. Read as: ≥ 50.48 with a math bin under 0.4, a gain on an unstable run; ≥ 50.48 without one but no second
  score, unconfirmed; 44.08 to under 50.48, a tie; under 44.08, a loss; two runs that miss the entry rule, not confirmed.
- H4 also keeps RL 1e7 if this job, or a due second run, has no score when the rebuild's first job is submitted; that RL length then stays
  through resubmissions and later stages. A score is the job's own evaluation at the end of its budget (`…-st2-r3-rl.json`); a run that
  stops early has none (its 100-step checkpoints do not count) and is rerun under a new tag.
- If 3e7 enters, the rebuild keeps its stage-2 checkpoint. A math bin under 0.4 in its RL (training reward, not val) means RL 1e7 from
  that checkpoint in a second job, submitted instead, with the runner's RL set to 1e7 before `make_submission` so that it rebuilds what is
  submitted (README §9). A rebuild RL job that fails is rerun.
- Reported in every case: score, subsets and their change from 47.28, % of B, math and code reward per 50 steps (first 10 math steps,
  lowest bin and its steps, e.g. 301–350, last bin and its steps).

| Job | Name | Setup |
|---|---|---|
| 5267518 | h4-long | RL 3e7/3e7 from `d14-333-s3000-pyfirstmmb-st2`, tag `…-st2-r3`; submitted 2026-12-10, commit f21a9e9 |

## Result: H4 with RL 3e7 (2026-12-11)

| Run | Score | Subsets (change from 47.28) | % of B |
|---|---|---|---|
| `d14-333-s3000-pyfirstmmb-st2-r3` | 44.67 | 14.3 / 72.5 / 47.0 / 44.9 (+2.2 / +3.5 / −17.5 / +1.4) | 80.1 |

- Math reward: first 10 math steps 0.636; lowest bin 0.014 (steps 601–650); last bin 0.503 (1351–1391). Code: first bin 0.471, lowest
  0.207 (501–550), last 0.692.
- 44.67 is in 44.08 to under 50.48, a tie, with a math bin under 0.4: no second run, and H4 keeps RL 1e7.
