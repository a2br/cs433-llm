# Project plan

Goal: a strong hidden-test score with a focused, well-ablated study. The rubric gives 30 pts for performance
(relative to the top team), 30 for methodology and 15 for analysis; the top-5 bonus is only +5, so we do not chase it.

Baseline (runs/baseline.sh): d12, FineWeb only, 35% of B, val score **8.87**
(mbpp_easy 0%, python_math 26%, arithmetic 2%, gsm8k_easy 7.5%).

## Focus: one lever, data (pretraining mix + SFT format)

Why data is where the headroom is:

- **No code in pretraining.** FineWeb-only pretraining leaves almost no Python ability, and code is half the score
  (mbpp_easy 0%).
- **The arithmetic gap is a format gap, not a capability gap.** The calculator runs for every subset at inference
  (`nanochat/engine.py:268-280`; it accepts digits and `+-*/.()`, not `**`). SFT only shows calculator calls inside
  long GSM8K solutions, never "What is 90 times 37?" turned into one calculator call.
- **SmolTalk dominates the SFT tokens.** It teaches long chatty answers that match no subset (mean 307 tokens per
  answer, many hit the 512 cap).

## Kept fixed (stated, not studied)

| Lever | Decision |
|---|---|
| Scale | **d14, fill B**: `--num-iterations 4884 --batch-size 512`, ~2.6B tokens, ~15.6 tok/param. |
| Architecture | Baseline (`--window-pattern L`, ctx 1024). Any change means editing `estimate_*` and passing `check_flops` within 5%. |
| RL | One small slice at the end: `--math-tokens 1e7 --code-tokens 1e7` (~1.7% of B), plus one on/off ablation. |

Check with `python -m scripts.plan_budget --depth 14 --fill --rl-math-tokens 1e7 --rl-code-tokens 1e7`.

## Phases

Rough exploration cost: 12–15 A100-hours. Exploration does not count toward B; report it anyway.

### 1. Error analysis of the baseline

- Run `scripts.evaluate --save-outputs` on the baseline SFT checkpoint.
- Label each failure: hit the 512-token cap, no `####`, no calculator call, wrong function name (mbpp),
  `//` / `int()` on non-integer answers (python_math).
- Output: an error-category table, which is the baseline for the report's analysis section.

### 2. SFT recipe (on a fixed base checkpoint, ~3 min per run)

| Ablation | Values |
|---|---|
| A1 SmolTalk weight | 1, 0.1, 0 |
| A2 TinyGSM rows (`max_docs`) | 21K, 100K, 200K. Watch python_math vs mbpp interference (`def solution()` vs the entry_point name). |
| A3 MBPP epochs × filtered Magicoder | {8, 32} × {0, 10K}. Filter: ≤~400 tokens, exactly one python block, top-level `def`, no `class`. |
| A4 MetaMathQA × short-GSM8K | MetaMathQA {0, 0.1, 0.3} × filter on/off. The filter keeps GSM8K answers with ≤2 `<<` calls. Read gsm8k_easy and arithmetic. |
| A5 SFT length and LR | tokens {1×, 2×, 4×}, `--init-lr-frac` {0.4, 0.8} |

### 3. Pretraining mix (d8 proxies, 20 tok/param, ~0.4 A100-h each)

Every run gets the identical SFT from phase 2. Metrics:

- bpb on **fixed** per-source val sets. Base val bpb is not comparable across mixtures (`nanochat/dataloader.py:85-89`).
- SFT val loss on tinygsm, gsm8k and mbpp.
- The val score (noisy).

| Ablation | Runs |
|---|---|
| P1 mixture, web / finemath / codeparrot | 1/0/0, .5/.3/.2, .33/.33/.33, .2/.4/.4, 0/.5/.5 (prior: .35/.35/.30) |
| P2 rule-based filters (best mix) | raw vs filtered codeparrot (files <~4K chars with `def`/`return`, no tests or configs); raw vs near-dedup FineWeb + `language_score` ≥ 0.9 |
| P3 repetition (optional) | 1, 4, 16 epochs of a small filtered subset, capped with `max_docs` |

Also add a **contamination keyword filter** (drop documents mentioning gsm8k, mbpp, humaneval, svamp, asdiv, mawps,
or the GPT-3 arithmetic phrasing). Report the counts in the decontamination analysis.

Data notes:

- `fineweb` must stay at 4 shards (the tokenizer is trained on it). Put more or filtered web text under a new name,
  e.g. `web_f`.
- At a 0.35 share and ~35% packing loss, finemath needs ~8+ files for the d14 run.

### 4. Final run

1. d14 fill, with the winning mix and SFT recipe.
2. Add the RL slice.
3. Select the checkpoint on validation (`--save-every`).
4. `make_submission`, then `evaluate --submission` until it reports "status: OK, within budget".

`runs/experiment.sh` must rebuild everything from scratch, with no manual steps.

## Deliberately skipped (only if everything above finishes early)

- Full iso-FLOP model-size sweep (~20 A100-h).
- Architecture variants, the `S` window pattern (A100 fallback breaks the FLOP estimate), 2048 context.
- Model-based quality classifiers.
- Two-phase anneal (`--init-from`).

## Gotchas

- **Rebuilds:** a data source is skipped when its *spec* is unchanged (`nanochat/datapipe.py:262-266`), so editing
  a filter body does nothing. Rename the source or pass `--force`. Filters must be deterministic, and
  `my_filters.py` must be committed, or fingerprints won't match.
- **Weight decay:** it is set from 12 tok/param regardless of the actual token count (`scripts/base_train.py:303,316,337`).
  If overtraining, try `--weight-decay ≈ 0.10` once.
- **LR schedule:** the code's defaults (warmup 40 steps, warmdown 0.65 to 0.05; `scripts/base_train.py:80-82`)
  differ from README §5.3. The code is what runs.
- **RL signal:** RL gives no gradient on groups where all 16 samples fail (`nanochat/rl.py:170-176`). It helps
  little on mbpp while mbpp is near 0%.
- **Hard rules:** never train on `data/val/`, and no synthetic or templated data (selection by regex is fine,
  rewriting is not). Do not edit the fixed files listed in README §7.
- **Noise:** subset standard error is up to ~3.5 points and family ~1.5. Use several seeds where differences
  are small.
