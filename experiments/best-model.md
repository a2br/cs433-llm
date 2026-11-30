# Best model (branch `best-model`, off main)

Status: d8 post-training and P2 done; `cg-r3` and `d14-333` running. Combines P1 (mix), the post-training scout (`claude/explore-post-train-819950`) and `experiments/failure-modes.md`.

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
| `codegsm` SFT + RL 3e7 | 15.8 (seed 42 only) | 15.8 / – / – | 17.4 / 14.2 | 3.3 | 31.5 | 13.5 | 15.0 | |

Calculator use: share of arithmetic answers with a `<|python_start|>` call (seed 42 base, `tools/failure_modes.py`).

P2 (d8 pretraining, V0 SFT readout):

| Run | Score | Code / math | mbpp / py_math / arith / gsm8k | bpb web / math / code (unfiltered val) | SFT val bpb |
|---|---|---|---|---|---|
| P1-d, seeds 42 / 1 | 9.62 / 10.17 | 11.7 / 7.5, 13.0 / 7.4 | – | 1.140 / 0.845 / 0.611 | 0.4756 / 0.4759 |
| `p2-fn`, seeds 42 / 1 | 8.16 / 4.73 | 11.4 / 4.9, 6.5 / 2.9 | 3.3 / 19.5 / 8.5 / 1.4, 0.0 / 13.0 / 3.0 / 2.7 | 1.151 / 0.857 / 0.565 (one seed) | 0.4785 / 0.4786 |

## Findings

- **SmolTalk without math + RL is the best pipeline so far: 16.87 ± 1.16.** RL then makes the model call the calculator on
  88% of arithmetic prompts (8% with full SmolTalk), and arithmetic goes 2.7 → 17.5%. Without the filter, RL does not find the calculator.
- **The best SFT mix is not the best start for RL.** `codegsm` beats `code` after SFT (+0.9) but loses after RL (13.35 vs 16.10).
  Choose SFT recipes by their post-RL score.
- **More RL tokens help:** 3e7 vs 1e7 on the same base, +3.2 (seed 42; other bases running).
- **P2 rejected:** −3.4 points on average, with worse SFT val bpb, despite a better bpb on (unfiltered) code. The filtered
  set is 2× repeated at d8 and less diverse. d14 keeps unfiltered `codeparrot_all`.
