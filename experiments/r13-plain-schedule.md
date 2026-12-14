# Round 13: a plain 3000-step schedule

**Done 2026-12-14.** The recipe stays (Results).

Submitted 2026-12-13 16:03 with `experiments/r13-submit.sh` (commit f21a9e9, same remote command as round 12).

## Question

H4's model stops pretraining at step 3000 of a 4666-step schedule, with the learning rate still at 57% of its peak. `d14-mix`, the
same model and text run to the end of a 3759-step schedule (LR down to 5%), scores 41.09 ± 0.29 with H4's SFT, 7.5 below H4. Is the
stop mid-schedule what matters, or the length? A schedule of exactly 3000 steps, run to its end, uses the same compute as H4's
pretraining and would make the recipe plainer (no stop mid-schedule).

## Jobs

| Job | Tag | What | % of B |
|---|---|---|---|
| 5311526 | `d14-3k` | `d14-mix`'s pretraining with `ITERS=3000` (14 layers, ⅓ web / math / code, batch 512 × 1024), to the end of its schedule; V0's SFT as readout | 59.7 |
| 5311527 | `d14-3k-pyfirstmmb-st2-r1` | H4's SFT (both stages, `--weight-decay 0.053` as for `d14-mix`) and RL 1e7 + 1e7, after 5311526 | 78 |
| 5311528 | `d14-3k-r2-pyfirstmmb-st2-r1` | the same, `NANOCHAT_SEED=1` | 78 |

## Rule (set before the results)

- 2-run mean ≥ 46.6: the recipe becomes a plain 3000-step schedule (the stop mid-schedule goes).
- Below: the recipe stays. The report may then say that the stop mid-decay, not the length, is what separates H4 from `d14-mix`.

Expected: below H4, about 41–45, like `d14-mix`.

## Results

Read 2026-12-14. Scores ×100, mbpp_easy / python_math / arithmetic / gsm8k_easy (%).

| Checkpoint | Run 1 | Run 2 | Mean | Subsets (mean) |
|---|---|---|---|---|
| `d14-3k`, V0's SFT (5311526) | 13.42 | – | 13.42 | 3.3 / 35.0 / 4.5 / 10.9 |
| SFT stage 1 | 33.07 | 32.94 | 33.01 ± 0.09 | 13.2 / 70.5 / 6.5 / 41.8 |
| SFT stage 2 | 40.66 | 36.09 | 38.38 ± 3.23 | 11.5 / 71.2 / 26.5 / 44.2 |
| RL 1e7 + 1e7 | 39.49 | 36.86 | **38.17 ± 1.86** | 12.1 / 70.2 / 27.5 / 42.9 |

H4 on `d14-333` step 3000, same post-training: 38.1 → 43.1 → 48.59 ± 1.85 (14.3 / 69.5 / 69.8 / 40.8). Both runs are at 78.0% of B.

**Rule: below 46.6, the recipe stays.** The plain 3000-step schedule is 10.4 below H4 and 2.9 below `d14-mix` (3759 steps, 41.09).
With V0's SFT the three pretrained models are close (13.2, 13.4, 13.9); the gap appears after post-training, mostly in arithmetic
(27.5 against 69.8), and RL adds nothing here (38.4 → 38.2, against 43.1 → 48.6 for H4). So the length is not what separates H4
from `d14-mix`: finishing the decay is, or the tuning of H4's post-training on `d14-333`, which this round does not separate. Each
pretrained model ran once.

In the report: Section VI ("Where pretraining stops"), Related Work, Step 1's last sentence, the abstract, Appendix D
("Simplification"). Cost: 61.4% (5311526) + 2 × 18.3% of B.
