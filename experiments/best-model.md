# Best model (branch `best-model`, off main)

Status: running, submitted 2026-11-30. Combines P1 (mix), the post-training scout (`claude/explore-post-train-819950`) and `experiments/failure-modes.md`.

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

Every evaluation also writes `results/<tag>.full.jsonl` (`scripts/dump_completions.py`), summarised by `tools/failure_modes.py`.

## Results

Pending.
