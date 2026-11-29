# Project plan

Goal: a strong hidden-test score with a focused, well-ablated study. The rubric gives 30 pts for performance
(relative to the top team), 30 for methodology and 15 for analysis; the top-5 bonus is only +5, so we do not chase it.

Baseline (runs/baseline.sh): d12, FineWeb only, 35% of B, val score **8.87**
(mbpp_easy 0%, python_math 26%, arithmetic 2%, gsm8k_easy 7.5%).

## Focus: pretraining data (mixture → annealing → selection)

Report storyline: **what to pretrain on, when, and how to pick it**. Three main studies (P1 mixture, P2 annealing,
P3 selection) with supporting ablations (P4 repetition, P5 scale check, P6 optimizer sanity).

Why pretraining data is where the headroom is:

- **No code in pretraining.** FineWeb-only pretraining leaves almost no Python ability, and code is half the score
  (mbpp_easy 0%).
- **High-quality math/code is scarce relative to 2.6B tokens.** When and how often it is seen (annealing,
  repetition) matters as much as its share.
- **Selection is free in budget terms.** C_data is declared but not counted in B, so model-based quality filtering
  costs exploration time, not budget.

SFT is not studied here: phase 2 only fixes one SFT recipe that every pretraining run is evaluated with. Two SFT
facts to keep in mind when reading scores:

- **The arithmetic gap is a format gap, not a capability gap.** The calculator runs for every subset at inference
  (`nanochat/engine.py:268-280`; it accepts digits and `+-*/.()`, not `**`). SFT only shows calculator calls inside
  long GSM8K solutions, never "What is 90 times 37?" turned into one calculator call.
- **SmolTalk dominates the baseline SFT tokens.** It teaches long chatty answers that match no subset (mean 307
  tokens per answer, many hit the 512 cap).

## Kept fixed (stated, not studied)

| Lever | Decision |
|---|---|
| Scale | **d14, fill B**: `--num-iterations 4884 --batch-size 512`, ~2.6B tokens, ~15.6 tok/param. Defended by the small check in P5, not a full sweep. |
| Architecture | Baseline (`--window-pattern L`, ctx 1024). Any change means editing `estimate_*` and passing `check_flops` within 5%. |
| SFT | One recipe from phase 2, identical for every pretraining run. |
| RL | One small slice at the end: `--math-tokens 1e7 --code-tokens 1e7` (~1.7% of B), plus one on/off ablation. |

Check with `python -m scripts.plan_budget --depth 14 --fill --rl-math-tokens 1e7 --rl-code-tokens 1e7`.

## Phases

Rough exploration cost: 15–20 A100-hours. Exploration does not count toward B; report it anyway.

### 1. Error analysis of the baseline

- Run `scripts.evaluate --save-outputs` on the baseline SFT checkpoint.
- Label each failure: hit the 512-token cap, no `####`, no calculator call, wrong function name (mbpp),
  `//` / `int()` on non-integer answers (python_math).
- Output: an error-category table, which is the baseline for the report's analysis section. Rerun it on the final
  model to show which categories pretraining fixed.

### 2. Fix the SFT probe (on a fixed base checkpoint, ~3 min per run)

A few quick runs to pick one sensible recipe, then freeze it. Starting point: SmolTalk 0–0.1, TinyGSM ~100K rows,
MBPP ×8–32, GSM8K ×4. Options to try if time allows:

| Option | Values |
|---|---|
| A1 SmolTalk weight | 1, 0.1, 0 |
| A2 TinyGSM rows (`max_docs`) | 21K, 100K, 200K. Watch python_math vs mbpp interference (`def solution()` vs the entry_point name). |
| A3 MBPP epochs × filtered Magicoder | {8, 32} × {0, 10K}. Filter: ≤~400 tokens, exactly one python block, top-level `def`, no `class`. |
| A4 MetaMathQA × short-GSM8K | MetaMathQA {0, 0.1, 0.3} × filter on/off. The filter keeps GSM8K answers with ≤2 `<<` calls. |

### 3. Pretraining studies (d8 proxies, 20 tok/param, ~0.4 A100-h each)

#### Metrics (low noise first)

Greedy accuracy has ~1.5 points of family-level noise, which swamps most d8 differences. Rank runs by:

1. **Base-model loss on the gold solutions of `data/val/`** (MBPP reference code, GSM8K solutions, python_math
   programs), in the chat format. This is evaluation, not training, so it is allowed; it is far less noisy than accuracy.
2. bpb on **fixed** per-source val sets. Base val bpb is not comparable across mixtures (`nanochat/dataloader.py:85-89`).
3. SFT val loss on tinygsm, gsm8k and mbpp, after the phase 2 probe.
4. The val score, only to confirm the top candidates, over 2–3 seeds.

#### Studies

| Study | Runs |
|---|---|
| **P1 mixture**, web / finemath / codeparrot | 1/0/0, .5/.3/.2, .33/.33/.33, .2/.4/.4, 0/.5/.5 (prior: .35/.35/.30). Fit score and per-source loss against code share and math share, rather than only picking a winner. **Transfer check:** rerun the best 2 at d12 before committing to d14. |
| **P2 annealing** (best mix) | Same total tokens: constant mixture vs a math/code-heavy mixture during the LR warmdown (last 20%, 40% of steps). Implement as a step-dependent mixture in `nanochat/dataloader.py` (allowed), or two phases with `--init-from`. Keep the LR schedule identical across arms. |
| **P3 selection** (best mix) | Rule-based first: codeparrot files <~4K chars with `def`/`return`, no tests or configs, no autogenerated files; near-dedup FineWeb + `language_score` ≥ 0.9. Then model-based: FineWeb-Edu-style classifier score on web (and finemath if useful), threshold sweep {none, 2, 3}. Declare `data_flops` = 2 × params × tokens scored. |
| P4 repetition | 1, 4, 16 epochs of a small filtered subset (capped with `max_docs`) vs more, lightly filtered fresh data. Links P3 (stricter filter = fewer tokens) to P1. |
| P5 scale check | d12 / d14 / d16 iso-FLOP at ~30% of B, best mix. Only to defend d14; no full sweep. |
| P6 optimizer sanity (d8) | `--weight-decay` {default, 0.10}; `--warmdown-ratio` {0.4, 0.65}; `--final-lr-frac` {0, 0.05}. One run each. |

Priority if time runs short: P1 → P2 → P3 → P4 → P5 → P6.

Also add a **contamination keyword filter** (drop documents mentioning gsm8k, mbpp, humaneval, svamp, asdiv, mawps,
or the GPT-3 arithmetic phrasing). Report the counts in the decontamination analysis.

Data notes:

- `fineweb` must stay at 4 shards (the tokenizer is trained on it). Put more or filtered web text under a new name,
  e.g. `web_f`.
- At a 0.35 share and ~35% packing loss, finemath needs ~8+ files for the d14 run. Strict selection (P3) shrinks
  sources further: check epoch counters in the logs and download more shards before filtering.

### 4. Final run

1. d14 fill, with the winning mix, annealing schedule and selection, and the frozen SFT recipe.
2. Add the RL slice.
3. Select the checkpoint on validation (`--save-every`).
4. `make_submission`, then `evaluate --submission` until it reports "status: OK, within budget".

`runs/experiment.sh` must rebuild everything from scratch, with no manual steps (including classifier scoring for
P3: the model download and scoring must be scripted and deterministic).

## Deliberately skipped (only if everything above finishes early)

- Full iso-FLOP model-size sweep (~20 A100-h); P5 replaces it.
- Architecture variants, the `S` window pattern (A100 fallback breaks the FLOP estimate), 2048 context.
- Document masking across packed documents (changes the attention kernel; risks the 5% `check_flops` tolerance).
- An SFT study beyond the phase 2 probe.

## Gotchas

- **Rebuilds:** a data source is skipped when its *spec* is unchanged (`nanochat/datapipe.py:262-266`), so editing
  a filter body does nothing. Rename the source or pass `--force`. Filters must be deterministic, and
  `my_filters.py` must be committed, or fingerprints won't match.
- **Classifier models:** rule 5 allows open-weight models with a known parameter count; confirm in the PDF that
  downloading the classifier weights is allowed (the README's "no other downloads" is about datasets).
- **Weight decay:** it is set from 12 tok/param regardless of the actual token count (`scripts/base_train.py:303,316,337`).
  P6 tests `--weight-decay ≈ 0.10`.
- **LR schedule:** the code's defaults (warmup 40 steps, warmdown 0.65 to 0.05; `scripts/base_train.py:80-82`)
  differ from README §5.3. The code is what runs. The P2 annealing window must sit inside this warmdown.
- **Mixture weights are measured before packing** (`nanochat/dataloader.py`): short documents (code) lose fewer
  tokens to cropping than long ones, so effective shares drift slightly. Log per-source token counts.
- **RL signal:** RL gives no gradient on groups where all 16 samples fail (`nanochat/rl.py:170-176`). It helps
  little on mbpp while mbpp is near 0%.
- **Hard rules:** never train on `data/val/` (computing loss on it is evaluation), and no synthetic or templated
  data (selection by regex or classifier is fine, rewriting is not). Do not edit the fixed files listed in README §7.
- **Noise:** subset standard error is up to ~3.5 points and family ~1.5. Use several seeds where differences
  are small.
