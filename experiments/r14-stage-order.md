# Round 14: does the order of the two SFT stages matter?

**Done 2026-12-14.** The order matters (Results).

Submitted 2026-12-13 17:07 with `r14-submit.sh` (SHA f21a9e9ded). Started from a reviewer's question on the report.

**Question.** The report's main finding reads as "Python first, calculator last". What we measured is two stages against one
(39.0 against 31.8 on the same data, with a control of 4x more updates in one stage at 29.2). No run had the stages the
other way round, so the order itself was never tested.

**Jobs.** H4 with its two stages swapped, on the shared pretrained model (`d14-333`, step 3000), RL 10M + 10M, `PROBE=1`.

| Job | Tag | Stage 1 | Stage 2 | Cost |
|---|---|---|---|---|
| 5312259 | `d14-333-s3000-calcfirst-st2-r1` | H4's calculator mix, LR 0.3, batch 128 | H4's Python mix, LR 0.8, batch 512 | ~18% of the budget |
| 5312260 | `d14-333-s3000-r2-calcfirst-st2-r1` | same, `NANOCHAT_SEED=1` (as `h4-mmb-r2`) | same | ~18% |

Both stages keep H4's other settings (unembedding LR 0.008, weight decay 0.053 from the optimizer state).

**Expected.** The last stage sets the answer format; ending on the Python mix should lose the calculator format, near
the one-stage 31.8 and well below H4's 48.59.

**Rule, set before the runs.** Compare with H4 on the same pretrained model (48.59 ± 1.85, 2 runs).
- 2-run mean ≥ 46.6 (within 2 points): the order does not matter. The report says "a separate short stage in the test's
  format", without "first" and "last" as a claim.
- Below 46.6: the order matters. The report may say so, citing these runs.

The title no longer claimed an order while these runs trained (2026-12-13: "Train Where the Data Is, Finish Where the Test Is").
Once the order was shown to matter, it became "Teach the Math, Then Teach to the Test" (2026-12-14), explained in the abstract.

## Results

Read 2026-12-14. Scores ×100, mbpp_easy / python_math / arithmetic / gsm8k_easy (%).

| Checkpoint | Run 1 | Run 2 | Mean | Subsets (mean) |
|---|---|---|---|---|
| Stage 1, calculator mix | 20.27 | 20.92 | 20.59 ± 0.46 | 1.6 / 45.2 / 20.5 / 15.0 |
| Stage 2, Python mix | 36.73 | 39.33 | 38.03 ± 1.84 | 18.7 / 78.2 / 12.0 / 43.2 |
| RL 1e7 + 1e7 | 36.53 | 39.09 | **37.81 ± 1.81** | 17.6 / 75.2 / 13.5 / 44.9 |

H4, same pretrained model: 48.59 ± 1.85 (14.3 / 69.5 / 69.8 / 40.8). Both runs at 78.0% of B.

**Rule: below 46.6, the order matters.** 10.8 below H4. Arithmetic, which needs the calculator calls only GSM8K teaches,
falls from 69.8 to 13.5; the three other subsets gain 3 to 6 points with the Python mix last. Better than the expected ~31.8
(MetaMath's word solutions in the large stage keep gsm8k_easy up). RL adds nothing on this checkpoint (38.0 → 37.8).

In the report: abstract ("the same two stages in the reverse order lose 11 points"), contribution (ii), Step 2 ("The format has
to come last..."), the conclusion, Appendix D ("Step 2, order of the stages"). The red notes are gone; Accounting counts these
runs and round 13 (5.2e19 FLOPs, 266 GPU hours).
