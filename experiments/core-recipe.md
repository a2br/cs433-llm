# Core recipe: the baseline plus four changes

**Done 2026-12-11.** The recipe being submitted is H4 (F plus MetaMath and its backward questions), see `STATUS.md`. Still current here: the leave-one-out table.

Design and rules of each batch written before its results (2026-12-10, 2026-12-11); results 2026-12-11. Index: `STATUS.md`.
Official scores; subsets mbpp / python_math / arithmetic / gsm8k (%); n = runs (`-r2-` repeats: same data order, GPU nondeterminism only).

## Summary

**Problem.** H4 (48.59 ± 1.85) stacks many changes on the course baseline V0 (8.00). Which few changes give a score in the 40s, and what
is each worth?

**Tried.** Two candidate cores, each change left out once, with rules fixed before the results.
- One SFT stage (`x1400m2`) + RL 3e7: 37.90 ± 5.15 (41.54, 34.25). Not reliably in the 40s (annex A).
- F (round 8): two SFT stages + RL 1e7: 41.36 ± 0.66 (40.89, 41.82). Its simplification `split` (38.95 ± 0.36) misses the bar of 40 (annex B).

**Kept: F as the core**, 76.1% of B, catalog data only.

| Change | V0 | Core (F) |
|---|---|---|
| Pretraining data | web only | ⅓ web / math / code |
| Size and length | d12 × 768, 2520 steps, full schedule | d14 × 896, step 3000 of a 4666-step schedule |
| SFT | one stage: `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | stage 1, Python only: `tinygsm_xl:2,magicoder:1,smoltalk_py:1`; stage 2: `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` (LR 0.3, batch 128) |
| RL | none | 1e7 math + 1e7 code tokens |

Ladder, one change added at a time (V0 SFT until the SFT step):

| Step | Model | Score | Subsets | n | % of B |
|---|---|---|---|---|---|
| V0 | `v0` | 8.00 | 1.1 / 26.5 / 1.0 / 3.4 | 1 | 35.2 |
| + data | `d12-333` | 11.98 | 1.1 / 31.5 / 8.5 / 6.8 | 1 | 35.2 |
| + size and length | `d14-333-s3000-ref` | 13.92 | 4.4 / 40.5 / 4.0 / 6.8 | 1 | 61.4 |
| + SFT | F after stage 2 | 33.57 ± 0.49 | 11.0 / 68.0 / 32.5 / 22.8 | 2 | 75.1 |
| + RL | F | **41.36 ± 0.66** | 11.5 / 71.5 / 46.0 / 36.4 | 2 | 76.1 |

Leave-one-out, each change taken out of F:

| Left out | Model | Score | Subsets | n | % of B | Cost |
|---|---|---|---|---|---|---|
| SFT change | `d14-333-s3000-ref-r1` (V0's SFT, F's RL) | 20.64 | 7.7 / 46.0 / 10.5 / 18.4 | 1 | 62.5 | 20.72 |
| Size and length | `d12-333-pyfirst-st2-r1` (F on the d12 mix base) | 32.45 ± 0.64 | 9.3 / 73.5 / 19.8 / 27.2 | 2 | 45.2 | 8.91 |
| RL | F after stage 2 | 33.57 ± 0.49 | 11.0 / 68.0 / 32.5 / 22.8 | 2 | 75.1 | 7.79 |
| Data, size and length | `v0-pyfirst-st2-r1` (F on V0's base) | 36.46 ± 1.53 | 11.0 / 64.8 / 40.5 / 29.6 | 2 | 45.2 | 4.90 |

On top of the core:

| Change | Model | Score | Subsets | n | % of B | vs F |
|---|---|---|---|---|---|---|
| One SFT stage on the same sources | `d14-333-s3000(-r2)-x1400m2-r1` | 31.80 ± 3.08 | 5.5 / 71.0 / 24.5 / 26.2 | 2 | 76.3 | −9.56 |
| Magicoder ×2 instead of SmolTalk-Python | `d14-333-s3000(-r2)-pyfirstm2-st2-r1` (`split`) | 38.95 ± 0.36 | 6.6 / 71.2 / 48.0 / 29.9 | 2 | 76.4 | −2.41 |
| + MetaMath without GSM8K questions (G) | `d14-333-s3000(-r2)-pyfirstmm-st2-r1` | 46.41 ± 1.79 | 8.8 / 77.8 / 62.0 / 37.1 | 2 | 77.1 | +5.05 |
| + MetaMath backward questions (H4) | `d14-333-s3000(-r2)-pyfirstmmb-st2-r1` | 48.59 ± 1.85 | 14.3 / 69.5 / 69.8 / 40.8 | 2 | 78.0 | +7.23 |

**Recommendation.**
- The core is F's four changes. What each is worth, by leaving it out: SFT 20.7, size and length 8.9, RL 7.8, the whole pretraining change
  4.9. Within the SFT change, two stages are worth 7.2 on the same sources (`split` 38.95 against one stage 31.80).
- Report the pretraining change as one step. The data mix is not shown to help once the model is post-trained. At d12 it costs 4.0
  with F's SFT (32.45 against 36.46, mostly arithmetic: 19.8 against 40.5) and 0.5 with one stage (32.16 against 32.67). It helps only
  with V0's SFT (8.00 → 11.98; at d8, 5.35 → 9.39). At d14, rounds 11 and 12 (`STATUS.md`).
- MetaMath (G, +5.05) and its backward questions (H4, +2.18 more, within the run-to-run spread) are refinements on top of the core.
- Use RL 1e7, not 3e7. Every RL 3e7 run here dipped (lowest math bin 0.01–0.28 in 7 of 7; `h4-long` 0.014). No RL 1e7 run here fell
  more than 0.05 below its first 10 math steps (8 of 8).

## Annex A: the one-stage core (first batch)

### Question (as written 2026-12-10)

H4 (48.59 ± 1.85, 2 runs) stacks many changes on the course baseline V0 (8.00, 1.1 / 26.5 / 1.0 / 3.4, 35.2% of B). Which few
changes give most of it, and what is each worth? Candidate core: `d14-333-s3000-x1400m2` + RL 3e7/3e7, **41.54** (13.2 / 76.5 / 44.5 / 32.0),
78.3% of B, one run (job 5211530), the best arm of round 7. After SFT alone: 27.84 (11.0 / 74.0 / 8.0 / 18.4).

| # | Change | V0 | Core |
|---|---|---|---|
| 1 | Pretraining data | web only | ⅓ web / math / code (trained on ~56 / 34 / 10: the loader drops the tails of long documents) |
| 2 | Size and length | d12 × 768, 2520 steps, 1.32B tokens, full schedule | d14 × 896, step 3000 of a 4666-step schedule, 1.57B tokens; SFT inherits Muon weight decay 0.053 |
| 3 | SFT | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`, 85 steps | `x1400m2`: `gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2`, 779 steps (LR 0.8 in both) |
| 4 | RL | none | 3e7 math + 3e7 code |

Each was measured only inside other recipes: mix +4.0 at d8 (5.35 → 9.39, V0 SFT); d8 → d14 +9.7 after the `cgnm` SFT (12.12 → 21.79),
with 11× the pretraining compute; TinyGSM 100K → 700K +2.3 before RL, +7.4 to +10.7 after; this SFT 27.84 → 33.97 (RL 1e7) → 41.54 (RL 3e7).

### Design

Leave each change out of the core, RL 3e7/3e7 throughout; the add-one-in ladder comes from the same runs. All from commit f21a9e9 (the SFT
code of 5211530's commit, with default flags), `runs/sft_proxy.sh`, `configs/data/best.json` (defines all seven sources; `breadth.json` has
no `tinygsm` or `smoltalk`), SFT LR 0.8 × pretraining (v0 and d14-333 share 0.02 / 0.3 / 0.008), batch 512.

| Job | Name | Tag | Base | SFT | Gives | % of B (est.) |
|---|---|---|---|---|---|---|
| 5267740 | core-rep | `d14-333-s3000-r2-x1400m2` | d14-333 step 3000 | `x1400m2` | core and no-RL rows, n = 2 | 78.3 |
| 5267741, 5267742 | core-ref1400, core-ref1400-r2 | `d14-333-s3000-ref1400`, `d14-333-s3000-r2-ref1400` | step 3000 | `gsm8k:4,mbpp:8,tinygsm_xl:2` | change 3 as one knob on V0's SFT | ~76 |
| 5267743 | core-ref | `d14-333-s3000-ref` | step 3000 | V0 (`ref`) | no SFT change; after SFT: V0 + pretraining | ~64 |
| 5267745 | core-v0 | `v0-x1400m2` | v0, `--weight-decay 0.053` | `x1400m2` | no pretraining change | ~47 |
| 5267746 | d12-333-pt | `d12-333` | v0's settings, ⅓ mix | V0 (readout, no RL) | V0 + mix | 35.2 |
| 5267747 | core-d12 | `d12-333-x1400m2` | `d12-333`, `--weight-decay 0.053` (after 5267746) | `x1400m2` | no size change | ~47 |

- Ladder: V0 → + mix (`d12-333`) → + size and length (`d14-333-s3000-ref` after SFT) → + SFT (`x1400m2` after SFT) → + RL.
- Mix = `d12-333-x1400m2` − `v0-x1400m2`; size and length = core − `d12-333-x1400m2`. `d12-333` is v0 with only the data changed (same depth,
  steps, batch, init seed; the code added since v0 is off by default); its readout SFT inherits weight decay 0, as V0's did.
- Submitted 2026-12-10 behind h4-long, nice 100 to 200. All ran in parallel from 21:23; 5211530 had taken 4 h 45 min.

### Rules, fixed before the results

1. core-rep counts whatever it scores, a collapse included: the core's score is its mean with 41.54.
2. `ref1400` replaces `x1400m2` as change 3 if its 2-run mean is at most 2 below `x1400m2`'s (ties go to the simpler SFT). Otherwise
   `x1400m2` stays and the gap is reported per subset. If it wins, the no-pretraining row needs `v0-ref1400` (asked first).
3. A change is in the core if leaving it out costs ≥ 4 points (the resolution of 2-run means). Leave-out arms run once (expected effects
   10–25); a second run only if one lands under 6.
4. Expected: core-rep 36–41; `ref1400` 33–39 (fewer calculator-format rows, no Magicoder); `ref` 12–16 after SFT, 16–24 after RL;
   `v0-x1400m2` 18–24 / 24–32; `d12-333` readout 10–13; `d12-333-x1400m2` 28–34.

### Results

| Run | n | After SFT | After RL 3e7 | Subsets after RL | % of B |
|---|---|---|---|---|---|
| Core (`x1400m2`) | 2 | 27.56 ± 0.40 (27.84, 27.28) | **37.90 ± 5.15** (41.54, 34.25) | 10.4 / 73.8 / 35.8 / 31.6 | 78.3 |
| `ref1400` | 2 | 27.69 ± 0.98 (27.00, 28.38) | 35.16 ± 0.91 (35.80, 34.52) | 0.0 / 67.5 / 28.2 / 44.9 | 76.2 |
| No SFT change (`ref`) | 1 | 13.92 | 25.07 | 2.2 / 46.0 / 31.0 / 21.1 | 64.7 |
| No pretraining change (`v0-x1400m2`) | 1 | 25.49 | 32.67 | 3.3 / 68.0 / 31.5 / 27.9 | 46.7 |
| No size change (`d12-333-x1400m2`) | 1 | 27.06 | 32.16 | 7.7 / 69.0 / 22.0 / 29.9 | 46.7 |
| V0 + mix (`d12-333`, V0 SFT, no RL) | 1 | 11.98 (1.1 / 31.5 / 8.5 / 6.8) | – | – | 35.2 |

- Rule 1: the core is 37.90 ± 5.15, not reliably in the 40s. The two runs end 7.29 apart, the largest gap between two d14 runs so far
  (previous 3.15).
- Rule 2: `ref1400` is 2.74 below the core (margin 2): `x1400m2` stays. Best gsm8k_easy so far (44–46%), mbpp 0 in both runs.
- Rule 3: no SFT change costs 12.83, no RL 10.34, no size change 5.74, no pretraining change 5.23; the mix is worth −0.51
  (32.16 against 32.67). The pretraining arm's second run (under 6) was dropped by rule 8.
- Rule 4: above the expected range `v0-x1400m2` (25.49 / 32.67) and `ref` after RL (25.07); below it core-rep (34.25); the others inside.
- Math reward: every run dips. The four `x1400m2` runs reach 0.20–0.28 around steps 300–350 (5211530 0.23, core-rep 0.25,
  `v0-x1400m2` 0.28, `d12-333-x1400m2` 0.20) and recover to 0.56–0.9. Both `ref1400` runs fall to 0.04–0.05 around step 650 and end at
  0.33 and 0.46. `ref` starts at 0.10.
- `d12-333` (val bpb web / math / code 1.058 / 0.755 / 0.528) matches d14-333 at step 3000 (1.064 / 0.760 / 0.537).

## Annex B: F as the core (second batch)

### Design (submitted 2026-12-11 ~01:45)

The one-stage core misses the 40s. The simplest recipe measured in the 40s is F (round 8): the same four changes, with the SFT in two stages
(Python data first, GSM8K and MBPP last) and RL 1e7: **41.36 ± 0.66** (40.89, 41.82), 11.5 / 71.5 / 46.0 / 36.4, 76.1% of B; after stage 2
33.57 (33.92, 33.22). F becomes the candidate core; this batch runs its leave-one-outs and one simplification. F's settings throughout
(`breadth.json`; stage 2 `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05`, LR 0.3, batch 128, unembedding LR 0.008; RL 1e7/1e7), commit
f21a9e9, no probe, nice 0 (round 10 not launched).

| Job | Name | Final tag | What | % of B (est.) |
|---|---|---|---|---|
| 5271813, 5271814 | split, split-r2 | `d14-333-s3000-pyfirstm2-st2-r1`, `d14-333-s3000-r2-pyfirstm2-st2-r1` | F with `smoltalk_py` replaced by a second Magicoder epoch (stage 1 `tinygsm_xl:2,magicoder:2`): the one-stage core's sources, split in two stages | ~76 |
| 5271815, 5271816 | f-v0, f-v0-r2 | `v0-pyfirst-st2-r1`, `v0-r2-pyfirst-st2-r1` | F on v0, `--weight-decay 0.053`: no pretraining change | ~45 |
| 5271818, 5271819 | f-d12, f-d12-r2 | `d12-333-pyfirst-st2-r1`, `d12-333-r2-pyfirst-st2-r1` | F on `d12-333`, `--weight-decay 0.053`: no size change | ~45 |
| 5271820 | ref-r1 | `d14-333-s3000-ref-r1` | RL 1e7 from `d14-333-s3000-ref`: no SFT change | ~62 |
| 5271821 | x2-r1 | `d14-333-s3000-r2-x1400m2-r1` | RL 1e7 from the core repeat's SFT: one stage at RL 1e7, n = 2 with 33.97 | ~76 |

### Rules, fixed before the results

5. `split` replaces F as the core if its 2-run mean is ≥ 40 (it drops a filtered source; ties go to the simpler).
6. A change belongs in the core if leaving it out of F costs ≥ 4 (2-run means; `ref-r1` runs once, expected effect 15–20).
7. Two stages are worth `split` − one stage at RL 1e7 (33.97 and `x2-r1`): the two use the same sources.
8. Rule 3's second `v0-x1400m2` run is dropped: the one-stage table above becomes an annex, since that recipe misses the 40s, and `f-v0` ×2
   answers the same question on F.
9. Expected: `split` 38–42; `f-v0` 33–37; `f-d12` 35–39; `ref-r1` 18–24; `x2-r1` 30–36.

### Results

All jobs ran in parallel from ~01:36 and finished by 04:11 (1–2.5 h each).

| Run | n | After stage 1 | After stage 2 | After RL 1e7 | Subsets after RL | % of B |
|---|---|---|---|---|---|---|
| F (round 8) | 2 | 23.04 | 33.57 ± 0.49 | **41.36 ± 0.66** (40.89, 41.82) | 11.5 / 71.5 / 46.0 / 36.4 | 76.1 |
| `split` | 2 | 21.76 | 32.50 ± 0.26 | 38.95 ± 0.36 (39.20, 38.69) | 6.6 / 71.2 / 48.0 / 29.9 | 76.4 |
| `f-v0` (no pretraining change) | 2 | 20.47 | 31.43 ± 3.58 | 36.46 ± 1.53 (35.38, 37.54) | 11.0 / 64.8 / 40.5 / 29.6 | 45.2 |
| `f-d12` (no size change) | 2 | 22.32 | 28.32 ± 0.73 | 32.45 ± 0.64 (32.90, 32.00) | 9.3 / 73.5 / 19.8 / 27.2 | 45.2 |
| `ref-r1` (no SFT change) | 1 | 13.92 (V0 SFT) | – | 20.64 | 7.7 / 46.0 / 10.5 / 18.4 | 62.5 |
| `x2-r1` (one stage) | 1 | 27.28 | – | 29.62 | 5.5 / 70.0 / 18.5 / 24.5 | 76.3 |

- Rule 5: `split` is 38.95 < 40: F stays the core.
- Rule 6: every change clears 4: SFT 20.72 (one run), size and length 8.91, RL 7.79, the whole pretraining change 4.90.
- Rule 7: two stages are worth 7.15 (38.95 against one stage 31.80 ± 3.08: 33.97, 29.62).
- Rule 9: `split`, `f-v0` and `ref-r1` inside their ranges; `f-d12` (32.45) below 35–39 and `x2-r1` (29.62) just below 30–36.
- Mix at d12 = `f-d12` − `f-v0` = −4.01. After stage 1 the mix base leads (22.32 against 20.47); after RL it trails, almost all on
  arithmetic (19.8 against 40.5; python_math 73.5 against 64.8).
- Math reward: no dip. In all 8 runs the lowest 50-step bin is the first one or within 0.05 of the first 10 math steps
  (`f-d12-r2` flat at 0.36). Ends: `split` 0.59 / 0.57, `f-v0` 0.41 / 0.46, `f-d12` 0.51 / 0.36, `x2-r1` 0.76, `ref-r1` 0.11 → 0.20.
