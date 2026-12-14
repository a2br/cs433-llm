# Best model (branch `best-model`, off main)

**History.** Superseded: the current model and next steps are in `STATUS.md`. Here: the first 14-layer recipes, up to 28.47.

Live status: `STATUS.md`. Status: done 2026-12-01. **Final pipeline (d14 + `cgnm` SFT + RL 3e7): 25.15 at 99.8% of B** (V0: 8.00). Combines P1 (mix), the post-training scout (`post-sft-scout.md`) and `experiments/failure-modes.md`.

## Plan

| # | Run | Question | Setup |
|---|---|---|---|
| 1 | `cgnm` | Does SmolTalk without math fix arithmetic (no calculator → prose)? | `codegsm` SFT mix with `smoltalk_nm` instead of `smoltalk`, then RL 1e7 + 1e7. 3 P1-d bases |
| 2 | `codegsm` + RL (`-r1`) | RL on the best SFT mix (the scout only ran RL on `code`) | RL 1e7 + 1e7 from `sft:<base>-codegsm` |
| 3 | `codegsm` + RL (`-r3`) | More RL tokens | RL 3e7 + 3e7 |
| 4 | `d14-333` | Final size: do the d8 failure modes shrink? | d14, 4666 × 512 × 1024 = 2.45B tokens (14.9 tok/param), 1/3 mix with all 10 codeparrot files, V0 SFT readout |
| 5 | `p2-fn` | Code filter (P2) | d8 proxy, 1/3 mix with `codeparrot_fn`, seeds 42 and 1; compare with P1-d seeds 42/1 (9.62, 10.17) |

Generated data (e.g. templated arithmetic) is forbidden (README §8, rule 3), so arithmetic is addressed by selection (1) and RL (2, 3).

## Data (`configs/data/best.json`)

- `smoltalk_nm`: `my_filters:smoltalk_no_math` drops conversations whose user turn has an arithmetic expression, or a math
  keyword plus ≥ 2 numbers. Drops 7.7k of 46k (17%) of the built `smoltalk`; refilled to 46k from the full set.
- `codeparrot_fn`: `my_filters:code_functions` keeps parseable files of 200–16000 chars with ≥ 1 function, ≥ 1 docstring
  or comment, lines ≤ 200 chars; drops tests and generated files. On 20k built files: 39% of files, 21% of characters.
  The d8 proxy needs ~0.28B code tokens, so expect ~2 epochs.
- `codeparrot_all`: all 10 codeparrot files, for d14 (0.82B code tokens at 1/3; expect ~1.5 epochs).

## Budget of the final pipeline (`scripts.plan_budget --depth 14 --fill`)

| Stage | | FLOPs | % of B |
|---|---|---|---|
| Pretraining | 2.45B tokens | 2.79e18 | 92.9 |
| SFT | 200 steps × 512 × 1024 | 1.20e17 | 4.0 |
| RL | 3e7 + 3e7 tokens | 9.23e16 | 3.1 |

## Jobs (commit 45592b3)

| Job | Name | Runner | After |
|---|---|---|---|
| 5133430 | prep-best | `runs/prep_data.sh` (`RL=1`) | – |
| 5133433 | d14-333 | `runs/pt_proxy.sh` (`SAVE_EVERY=1000`) | 5133430 |
| 5133434 | p2-fn | `runs/pt_proxy.sh` | 5133430 |
| 5133435 | p2-fn-s1 | `runs/pt_proxy.sh` (`NANOCHAT_SEED=1`) | 5133430 |
| 5133437 | cgnm | `runs/sft_proxy.sh` | 5133430 |
| 5133438 | cg-r1 | `runs/sft_proxy.sh` (`SKIP_SFT=1`) | 5133430 |
| 5133439 | cg-r3 | `runs/sft_proxy.sh` (`SKIP_SFT=1`) | 5133430 |
| 5136165 | d14-final | `runs/sft_proxy.sh`: `cgnm` SFT (191 steps at d8, 1.0% of B) + RL 3e7 + 3e7 on `d14-333` (commit 18dba63) | 5133433 |

Every evaluation also writes `results/<tag>.full.jsonl` (`scripts/dump_completions.py`), summarised by `tools/failure_modes.py`.

## Results (d8, mean ± sd over the 3 P1-d bases)

| Run | Score | Per base | Code / math | mbpp | py_math | arith | gsm8k | arith calc use |
|---|---|---|---|---|---|---|---|---|
| `codegsm` SFT (scout) | 11.51 ± 1.13 | 10.84 / 12.82 / 10.88 | 19.0 / 4.0 | 2.9 | 35.2 | 1.8 | 6.1 | 0% |
| `cgnm` SFT | 12.12 ± 1.09 | 11.39 / 11.59 / 13.36 | 18.5 / 5.8 | 3.3 | 33.7 | 5.8 | 5.7 | 13% |
| `code` SFT + RL 1e7 (scout) | 16.10 ± 0.92 | 17.02 / 16.09 / 15.18 | 20.7 / 11.5 | 4.0 | 37.3 | 7.8 | 15.2 | 34% |
| `codegsm` SFT + RL 1e7 | 13.35 ± 0.84 | 12.63 / 14.27 / 13.15 | 19.5 / 7.2 | 2.9 | 36.0 | 2.7 | 11.8 | 8% |
| **`cgnm` SFT + RL 1e7** | **16.87 ± 1.16** | 16.65 / 15.83 / 18.11 | 20.3 / **13.4** | 3.7 | 37.0 | **17.5** | 9.3 | **88%** |
| `codegsm` SFT + RL 3e7 | 17.47 ± 2.38 | 15.82 / 20.20 / 16.39 | | 2.9 | 39.3 | 10.8 | 16.8 | |

Calculator use: share of arithmetic answers with a `<|python_start|>` call (seed 42 base, `tools/failure_modes.py`).

P2 (d8 pretraining, V0 SFT readout):

| Run | Score | Code / math | mbpp / py_math / arith / gsm8k | bpb web / math / code (unfiltered val) | SFT val bpb |
|---|---|---|---|---|---|
| P1-d, seeds 42 / 1 | 9.62 / 10.17 | 11.7 / 7.5, 13.0 / 7.4 | – | 1.140 / 0.845 / 0.611 | 0.4756 / 0.4759 |
| `p2-fn`, seeds 42 / 1 | 8.16 / 4.73 | 11.4 / 4.9, 6.5 / 2.9 | 3.3 / 19.5 / 8.5 / 1.4, 0.0 / 13.0 / 3.0 / 2.7 | 1.151 / 0.857 / 0.565 (one seed) | 0.4785 / 0.4786 |

## Final pipeline at d14 (jobs 5133433, 5136165)

| Stage | Score | mbpp | py_math | arith | gsm8k | arith calc use | C_total (% of B) |
|---|---|---|---|---|---|---|---|
| d14 + V0 SFT (readout) | 13.93 | 4.4 | 39.0 | 3.5 | 8.8 | 2% | 94.6 |
| d14 + `cgnm` SFT | 21.79 | 6.6 | 53.0 | 16.0 | 11.6 | 20% | 96.7 |
| **d14 + `cgnm` SFT + RL 3e7 + 3e7** | **25.15** | 4.4 | 51.0 | 27.5 | 17.7 | 58% | **99.8** |

Ledger: pretraining 2.79e18, SFT 1.14e17, RL 9.18e16. Checkpoints: `chatsft_checkpoints/d14-333-cgnm`, `chatrl_checkpoints/d14-333-cgnm` (in `/scratch/debierre/nanochat`); copies in `/work/cs-433/ghost-summoners/ckpt/` (RL: final step 1358 only).
Single seed. Pretraining 6.8 h on one L40S (105k tok/s), SFT + RL + evals 2.8 h.

- Scale works: d14 vs d8 with the same V0 SFT, 13.93 vs 9.39; with the best post-training, 25.15 vs ~17 at d8.
- python_math 51–53%: wrong answers fall from ~60% (d8) to 45%. mbpp_easy stays at 4–7% (6 vs 4 problems of 91: noise).
- Arithmetic with the calculator is right 46% of the time (53/116), but 42% of answers still skip it.


- **SmolTalk without math + RL is the best pipeline so far: 16.87 ± 1.16.** RL then makes the model call the calculator on
  88% of arithmetic prompts (8% with full SmolTalk), and arithmetic goes 2.7 → 17.5%. Without the filter, RL does not find the calculator.
- **The best SFT mix is not the best start for RL.** `codegsm` beats `code` after SFT (+0.9) but loses after RL (13.35 vs 16.10).
  Choose SFT recipes by their post-RL score.
- **More RL tokens help:** 3e7 vs 1e7 on `codegsm`, +4.1 (17.47 vs 13.35, paired over 3 bases).
- **P2 rejected:** −3.4 points on average, with worse SFT val bpb, despite a better bpb on (unfiltered) code. The filtered
  set is 2× repeated at d8 and less diverse. d14 keeps unfiltered `codeparrot_all`.

## Round 2: arithmetic (submitted 2026-12-01, commit c88c621)

At d14, arithmetic failures are 81 no calculator, 33 right value then extra steps, 30 wrong expression (of 200); gsm8k_easy
failures are 108 of 117 wrong plan. Each variant runs on the 3 P1-d bases and compares with `cgnm` + RL 1e7 + 1e7 (16.87).

| Job | Variant | Change |
|---|---|---|
| 5162835 | prep-r2 | builds `smoltalk_st`, `gsm8k_short` |
| 5162836 | `cgnm` + RL `-m2` | RL on math only, 2e7 math + 0 code (same RL compute) |
| 5162837 | `cgst` + RL | `smoltalk_st`: also drops math in answers, LaTeX, math keywords in questions |
| 5162838 | `cgsh` + RL | `gsm8k_short:24` (solutions with 1–2 calculator calls) instead of `gsm8k:12` |

### Round 2 results (mean ± sd over 3 bases; calc = arithmetic answers with a calculator call)

| Variant | Score | Per base | mbpp | py_math | arith | gsm8k | calc |
|---|---|---|---|---|---|---|---|
| `cgnm` + RL 1e7 + 1e7 (reference) | 16.87 ± 1.16 | 16.65 / 15.83 / 18.11 | 3.7 | 37.0 | 17.5 | 9.3 | 73% |
| `cgnm` + RL math only 2e7 | 15.50 ± 2.35 | 14.35 / 13.95 / 18.20 | 0.4 | 36.2 | 13.7 | 11.8 | 83% |
| `cgst` SFT | 13.10 ± 1.37 | 11.74 / 14.48 / 13.07 | 3.3 | 34.8 | 7.0 | 7.3 | 25% |
| `cgst` + RL | 16.53 ± 2.58 | 17.76 / 13.56 / 18.26 | 4.0 | 35.7 | 16.7 | 9.8 | 71% |
| `cgsh` SFT | 14.16 ± 1.31 | 13.02 / 13.85 / 15.60 | 3.7 | 38.0 | 5.0 | 10.0 | 8% |
| `cgsh` + RL | 17.12 ± 0.56 | 16.84 / 16.75 / 17.76 | 4.8 | 37.0 | 15.8 | 10.9 | 60% |

Arithmetic outcomes after RL (600 answers per variant): correct / no calculator / right value then extra steps / wrong expression:
reference 17 / 28 / 24 / 32%, math-only RL 15 / 17 / 32 / 36%, `cgst` 18 / 31 / 19 / 32%, `cgsh` 17 / 39 / 25 / 19%.

- **No variant beats the reference after RL.** `cgsh` +0.25 (paired +0.19 / +0.92 / −0.35), `cgst` −0.3, math-only RL −1.4.
- **SFT gains are erased by RL:** `cgst` and `cgsh` SFT are +1.0 and +2.0 over `cgnm` SFT, but all land at 16.5–17.1 after RL.
- **The failures move, the accuracy does not:** each change removes one arithmetic failure type and grows another; arithmetic stays at 14–18%.
- **Code RL matters for mbpp:** without it, mbpp_easy falls to 0.4%.
- d8 looks saturated on arithmetic after RL; d14 already reaches 27.5%. Next candidates have to be tested at d14.

## Round 3: no SmolTalk, at d14 (submitted 2026-12-01, commit 7e085d5)

d14 final, arithmetic (200): 84 answers never call the calculator (3 correct); 79 transcribe the question exactly in the
first call (47 correct, the rest add steps after it); 37 call it with other numbers or operations (6 correct).
Transcription works; the failures are not calling and not stopping. The answers without a call open in SmolTalk's prose
style, and the scout's `nochat` SFT (no SmolTalk) was the only SFT mix with arithmetic ≥ 16% before RL.

| Job | Variant (on `d14-333`) | SFT mix | RL |
|---|---|---|---|
| 5164969 | `nc` | gsm8k:12, mbpp:16, tinygsm_l:1, magicoder:1 | 3e7 + 3e7 |
| 5164971 | `ncsh` | gsm8k:6, gsm8k_short:12, mbpp:16, tinygsm_l:1, magicoder:1 | 3e7 + 3e7 |

Compare with `cgnm` (25.15; arithmetic 27.5%, 42% of arithmetic answers without a calculator call).

### Round 3 results (d14, single run each)

| Model | Score | mbpp | py_math | arith | gsm8k | C_total (% of B) |
|---|---|---|---|---|---|---|
| `cgnm` SFT | 21.79 | 6.6 | 53.0 | 16.0 | 11.6 | 96.7 |
| `cgnm` + RL | 25.15 | 4.4 | 51.0 | 27.5 | 17.7 | 99.8 |
| `nc` SFT | 18.35 | 7.7 | 48.5 | 7.0 | 10.2 | 95.5 |
| `nc` + RL | 24.41 | 8.8 | 52.0 | 18.5 | 18.4 | 98.7 |
| `ncsh` SFT | 22.16 | 7.7 | 55.5 | 10.5 | 15.0 | 95.4 |
| **`ncsh` + RL** | **28.10** | **11.0** | 53.0 | **28.0** | **20.4** | 98.5 |

Math diagnosis (`tools/math_diagnosis.py`: each answer goes to the first stage that broke; % of the subset):

| Model | Subset | correct | tool decision | invented numbers | calc syntax | copying | stopping | plan |
|---|---|---|---|---|---|---|---|---|
| `cgnm` SFT | arith | 16 | 78 | 0 | 0 | 0 | 6 | 0 |
| `cgnm` + RL | arith | 28 | 40 | 12 | 0 | 0 | 16 | 3 |
| `nc` SFT | arith | 6 | 1 | 12 | 0 | 2 | 76 | 4 |
| `nc` + RL | arith | 19 | 3 | 8 | 0 | 2 | 64 | 4 |
| `ncsh` SFT | arith | 12 | 3 | 15 | 0 | 0 | 62 | 8 |
| `ncsh` + RL | arith | 26 | 8 | 16 | 0 | 4 | 42 | 4 |
| `cgnm` SFT | gsm8k | 13 | 4 | 13 | 1 | 5 | 6 | 59 |
| `cgnm` + RL | gsm8k | 20 | 3 | 5 | 0 | 5 | 3 | 63 |
| `nc` SFT | gsm8k | 11 | 1 | 9 | 0 | 7 | 11 | 61 |
| `nc` + RL | gsm8k | 18 | 1 | 7 | 0 | 5 | 7 | 62 |
| `ncsh` SFT | gsm8k | 17 | 1 | 10 | 0 | 2 | 10 | 60 |
| `ncsh` + RL | gsm8k | 20 | 1 | 6 | 1 | 9 | 4 | 59 |

- **New best: `ncsh` + RL, 28.10** (+2.95 over `cgnm` + RL, single run), with the best mbpp_easy so far (11.0%).
- **Arithmetic is a stopping problem.** Without SmolTalk the tool decision is solved (≤ 8% no call); the failure moves to
  stopping after the right value (42–76%). Short GSM8K and RL both reduce it (76 → 62 → 42%).
- **gsm8k_easy is a planning problem in every model:** ~60% wrong operations, unchanged by SFT mix or RL.
- Calculator syntax is never the problem (≤ 1%); invented numbers (misread or mental arithmetic) are 5–16%.

## Round 4 (submitted 2026-12-02, commit 36d0224)

Reference: `ncsh` + RL on d14, 28.10 (single run). Score = ¼ per subset, so a point on arithmetic is worth a point on mbpp.

| Job | Run | Question | Setup |
|---|---|---|---|
| 5171536 | prep-r4 | | builds `gsm8k_1c` (`my_filters:gsm8k_one_call`, exactly 1 calculator call) |
| 5171537 | A `d14-333-r2-ncsh` | Noise of the post-training stage | `ncsh` SFT + RL 3e7 + 3e7 again, `NANOCHAT_SEED=1` |
| 5171541 | B `d14-333-ncsh-m4c2` | RL shifted toward math | RL 4e7 math + 2e7 code from `sft:d14-333-ncsh` (same RL compute) |
| 5171542 | D `d14-333-s4000-ncsh` | Pretraining FLOPs vs RL FLOPs | base step 4000 (79.7% of B, LR still at 22% of peak), `ncsh` SFT, RL 9e7 + 9e7 (~9%) |
| 5171543–49 | C `c1`–`c4` (d8, SFT only, 3 bases) | Which GSM8K weighting stops after the answer | c1 `gsm8k:6,gsm8k_short:12` · c2 `gsm8k:4,gsm8k_short:8,gsm8k_1c:16` · c3 `gsm8k_short:8,gsm8k_1c:24` · c4 `gsm8k:6,gsm8k_1c:24`; all + `mbpp:16,tinygsm_l:1,magicoder:1`, no SmolTalk |

### Round 4 C results (d8, SFT only, mean ± sd over 3 bases)

| Run | Score | mbpp | py | arith | gsm8k |
|---|---|---|---|---|---|
| `cgsh` (round 2, with SmolTalk) | 14.16 ± 1.31 | 3.7 | 38.0 | 5.0 | 10.0 |
| c1 `gsm8k:6,gsm8k_short:12` | 14.71 ± 1.38 | 1.8 | 35.0 | 13.8 | 8.2 |
| c2 `+gsm8k_1c:16` | 14.77 ± 0.91 | 1.1 | 32.3 | 17.5 | 8.2 |
| c3 `gsm8k_short:8,gsm8k_1c:24` | 15.57 ± 1.53 | 1.5 | 37.8 | 13.0 | 10.0 |
| c4 `gsm8k:6,gsm8k_1c:24` | 13.92 ± 2.15 | 1.5 | 34.7 | 14.3 | 5.2 |

Arithmetic failure stages (%, mean over 3 bases):

| Run | correct | 1 tool | 2 invented | 3 syntax | 4 copy | 5 stop | 6 plan |
|---|---|---|---|---|---|---|---|
| `cgsh` | 5 | 90 | 1 | 0 | 0 | 3 | 1 |
| c1 | 13 | 25 | 23 | 1 | 1 | 29 | 7 |
| c2 | 17 | 23 | 18 | 1 | 1 | 32 | 8 |
| c3 | 14 | 30 | 24 | 0 | 0 | 26 | 6 |
| c4 | 15 | 25 | 19 | 0 | 1 | 34 | 6 |

- No SmolTalk at d8 confirms d14: the no-call rate drops from 90% to 23–30%, arithmetic before RL goes from 5% to 13–17%.
- **Single-call GSM8K does not fix stopping** (26–34% in every weighting). The four weightings are within noise.
- Stopping examples: the right value is computed, then the model keeps going with a new operation on it.
  This is what the RL reward targets, so the lever is RL (B, D), not the SFT mix. d14 keeps `ncsh`.

### Round 4 d14 results (single runs)

| Run | Score | mbpp | py | arith | gsm8k | arith stop % |
|---|---|---|---|---|---|---|
| `ncsh` SFT (round 3) | 22.16 | 7.7 | 55.5 | 10.5 | 15.0 | 62 |
| A `r2-ncsh` SFT (seed 1) | 24.01 | 7.7 | 54.0 | 16.0 | 18.4 | 65 |
| D `s4000-ncsh` SFT (base step 4000) | 24.32 | 5.5 | 51.0 | 26.5 | 14.3 | 40 |
| `ncsh` + RL 3e7/3e7 (round 3) | 28.10 | 11.0 | 53.0 | 28.0 | 20.4 | 42 |
| A `r2-ncsh` + RL 3e7/3e7 (seed 1) | 28.84 | 6.6 | 56.0 | 31.0 | 21.8 | 60 |
| B `ncsh-m4c2` + RL 4e7/2e7 | 25.41 | 2.2 | 48.5 | 28.5 | 22.4 | 40 |

- SFT seed noise is ~2 points (22.16 vs 24.01). **The full `ncsh` recipe reproduces: 28.10 and 28.84, mean 28.47 ± 0.52.**
- B: shifting RL to math gives +0.5 arith, +2.0 gsm8k but −8.8 mbpp (10 → 2 of 91), −4.5 py. Code RL stays at 3e7.
- D's SFT from the not-yet-annealed base (LR at 22% of peak) already reaches 26.5% arith with 40% stopping, as low as after RL.

### Code diagnosis at d14 (`tools/code_diagnosis.py`, `tools/failure_modes.py`)

mbpp_easy (91), counts:

| Model | pass | passes visible, fails hidden | wrong answer on visible test | crash on visible test | of which TypeError / Syntax / Name |
|---|---|---|---|---|---|
| `ncsh` SFT | 7 | 3 | 50 | 31 | 12 / 5 / 7 |
| `ncsh` + RL | 10 | 7 | 47 | 27 | 15 / 5 / 4 |
| `r2-ncsh` + RL | 6 | 4 | 44 | 37 | 16 / 8 / 3 |

python_math wrong answers: `ncsh` + RL 96 (79 wrong operation, 13 `//` instead of `/`, 4 other non-integer), `r2-ncsh` + RL 88 (77 / 6 / 5).
39 of 200 python_math references are not integers.

- **mbpp fails on the algorithm, not the format**: the right function name and signature, parseable code (syntax ≤ 9%),
  in MBPP style, but the logic does not implement the description (e.g. `multiply_int` returns a factorial). About half fail the
  test shown in the prompt; crashes are mostly type confusion (`tuple ** tuple`, slicing ints). Capability, not formatting.
- **python_math has the gsm8k planning failure**: the TinyGSM format is perfect, the operation is wrong (inverse problems:
  "had 25, now has 99, how many given" → 25 − 99). The `//` habit (TinyGSM `-> int`) costs 3–6.5% of python_math.
