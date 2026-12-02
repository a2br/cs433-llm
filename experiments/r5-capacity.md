# Round 5: where the logic failures come from

Submitted 2026-12-02. Index and current best: `STATUS.md`.

The best model (28.47) fails on choosing operations (gsm8k_easy plan ~58%, python_math wrong operation ~40%) and on
algorithms (mbpp_easy). The size is pinned by B (d14 is compute-optimal), so two questions: does the model see too little
problem-solving data (H1), and is its shape wrong (H2)?

## H1: large SFT instead of the last 14% of pretraining

D showed that the step-4000 base (79.7% of B) is as good after SFT as the final one (24.32 vs 22.16 / 24.01).
Post-training data may only be used in SFT, but SFT can be as large as we like, at the same cost per token.
TinyGSM's first shard has ~700K problems (we used 100K); its problems are GSM8K-style, in the python_math format.

All arms: base `d14-333` step 4000, SFT `gsm8k:6,gsm8k_short:12,mbpp:16` + the TinyGSM/Magicoder below, then RL 3e7 + 3e7.

| Arm | TinyGSM | Magicoder | Expected % of B |
|---|---|---|---|
| `ncsh` (D's SFT) | 100K (`tinygsm_l:1`) | ×1 | ~85 |
| `x350` | 350K (`tinygsm_xl:0.5`) | ×1 | ~88 |
| `x700` | 700K (`tinygsm_xl:1`) | ×1 | ~91 |
| `x700m2` | 700K | ×2 | ~92 |

Read: python_math wrong-operation share (direct), gsm8k_easy plan share (transfer from Python to calculator solutions),
mbpp_easy (Magicoder ×2). A trend 100K → 350K → 700K is the evidence; single arms are within SFT noise (±2).

## H2: model shape at equal FLOPs (d8 scale)

Same data and steps budget as P1-d (2.53e17 FLOPs, `p1_web_math_code_33_33_33.json`), `ncsh` readout SFT, no RL, 3 seeds.

| Shape | Width | Heads × dim | Scaling params | FLOPs/token | Steps × 256 × 1024 |
|---|---|---|---|---|---|
| d8 (reference: P1-d bases + `c1` readout, 14.71 ± 1.38) | 512 | 4 × 128 | 41.9M | 3.02e8 | 3200 |
| d16 (`sh16`) | 384 | 6 × 64 | 40.9M | 3.21e8 | 3010 |
| d12 (`sh12`) | 448 | 7 × 64 | 43.6M | 3.28e8 | 2946 |

Caveat: head dim 64 vs 128 changes with the shape.

## H3: more RL for stopping

D (5171542): step-4000 base, `ncsh` SFT, RL 9e7 + 9e7. **Failed at RL step 2200** (4 h 57): the step-2200 checkpoint
could not be written (transient /scratch error; writes work again). Step 2100 = 5.0e7 + 5.0e7 RL tokens is intact and is
scored instead (job 5177867, `runs/dump.sh`, `results/rl_d14-333-s4000-ncsh_2100.full.jsonl`). `D-r3` runs RL 3e7 + 3e7 on the same SFT, so H3 is read
from one SFT checkpoint, and `D-r3` is also H1's 100K arm.

## Jobs

| Job | Name | Setup |
|---|---|---|
| 5176023 | prep-r5 | builds `tinygsm_xl` |
| 5176036 | D-r3 | RL 3e7 + 3e7 from `sft:d14-333-s4000-ncsh` (H1 100K arm, H3 reference) |
| 5176116 | x350 | H1, TinyGSM 350K |
| 5176065 | x700 | H1, TinyGSM 700K |
| 5177867 | D-2100 | completions + score of `rl:d14-333-s4000-ncsh:2100` |
| 5177020 | x700m2 | H1, TinyGSM 700K + Magicoder ×2 (commit c962eb9: same code, docs only) |
| 5176102 / 5176104 / 5176113 | sh16, sh16-s1, sh16-s2 | H2, d16 × 384 |
| 5176103 / 5176105 / 5176114 | sh12, sh12-s1, sh12-s2 | H2, d12 × 448 |

All at commit dbaa130, after prep-r5. Outputs: `results/d14-333-s4000-<arm>[-rl].json`, `results/sh1{2,6}[-s1|-s2].json` (+ `.full.jsonl`).

## Results
