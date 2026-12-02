# SFT: d4 mixture probe

Status: completed 2026-11-29 (exploratory, seed 42). The new recipe improves the final validation score from 2.33 to 3.58 in one-pass training and from 2.24 to 4.24 at matched 75-step compute. Its advantage is not consistent across intermediate checkpoints. Next: validate on a fixed d8 base before choosing the team SFT recipe.

Question: does changing the SFT data mixture improve the official validation score, and does the improvement persist when SFT compute and the learning-rate schedule are matched?

## Setup

| | Configuration |
|---|---|
| Git commit | `519566d38ff978218ff642a3a34b9fca49a52137` |
| Base | d4 (width 256), context 1024, window `L`, tag `d4_probe_base`, step 900 |
| Tokenizer | Official fixed 32,768-token tokenizer; FineWeb, 2B characters |
| Pretraining | 900 steps × 256 sequences × 1024 = 235,929,600 token positions |
| PT mixture | `configs/mixtures/p1_web_math_code_33_33_33.json`: FineWeb / FineMath / CodeParrot = .334 / .333 / .333 before packing |
| PT data | FineWeb 4 shards, FineMath 1 shard, CodeParrot 1 shard; standard preparation pipeline |
| SFT data | `configs/data/sft_v1.json`: GSM8K, MBPP, TinyGSM (21K), SmolTalk (46K), MetaMathQA, Magicoder |
| SFT | Both recipes start from the same base checkpoint; batch 512, device batch 32, context 1024; base optimizer warm-start |
| LR schedule | Initial LR fraction .8, warmup 0, linear warmdown over the last half of progress, final LR fraction 0 |
| Eval | Official `scripts.evaluate`, greedy, batch 256, one sample, max 512 new tokens, all 638 problems in `data/val` |
| Hardware | One L40S on Kuma; seed 42 |
| PT compute | 1.9296531e16 FLOPs, shared by all four SFT runs |

Mixture values below are dataset repetition multipliers (fractions for values below 1), not normalized token proportions. Prepared data counts: GSM8K 7,100; MBPP 446; TinyGSM 21,000; SmolTalk 46,000; MetaMathQA 233,209; Magicoder 37,784.

| Source | Default | New |
|---|---:|---:|
| GSM8K | 4 | 4 |
| MBPP | 8 | 8 |
| TinyGSM | 1 | .6 |
| SmolTalk | 1 | .02 |
| MetaMathQA | 0 | .5 |
| Magicoder | 0 | 1 |

Protocols:
- **One pass:** dataset-driven stopping and LR progress (`--num-iterations=-1`); 85 steps for default, 121 for new.
- **Fixed compute:** `--num-iterations=75` for both recipes; same step-based LR schedule. Equal nominal FLOPs do not imply equal non-padding or supervised-token counts.
- Checkpoints saved every 25 steps and at the end of training. Each checkpoint was evaluated on the same official validation suite.

| Kuma job | Purpose |
|---|---|
| 5122313 | Data, tokenizer, d4 pretraining, both one-pass SFT runs, final evaluation |
| 5123731 | Intermediate checkpoint evaluation (one pass) |
| 5124083 | Both fixed-compute runs and all six evaluations |

All runs used a separate worktree based on commit
`519566d38ff978218ff642a3a34b9fca49a52137`.
No d8 comparison is claimed here.

## Results

All scores are percentages; final score is the equal-weight mean of the four subset accuracies, not the pooled accuracy over 638 items. The denominators are arithmetic 200, GSM8K 147, Python Math 200, MBPP 91.

### One pass

| Recipe | Step | Arith | GSM8K | PyMath | MBPP | Score | SFT FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 25 | 3.00 | 3.40 | 0.00 | 0.00 | 1.60 | 1.072e+15 |
| default | 50 | 8.00 | 2.04 | 0.00 | 0.00 | 2.51 | 2.144e+15 |
| default | 75 | 5.00 | 1.36 | 1.00 | 1.10 | 2.11 | 3.216e+15 |
| default | 85 | 4.50 | 2.72 | 1.00 | 1.10 | 2.33 | 3.645e+15 |
| new | 25 | 4.50 | 2.04 | 0.00 | 0.00 | 1.64 | 1.072e+15 |
| new | 50 | 3.00 | 2.72 | 0.00 | 0.00 | 1.43 | 2.144e+15 |
| new | 75 | 2.00 | 4.76 | 0.50 | 0.00 | 1.82 | 3.216e+15 |
| new | 100 | 13.50 | 6.12 | 2.50 | 0.00 | 5.53 | 4.288e+15 |
| new | 121 | 3.00 | 6.80 | 4.50 | 0.00 | 3.58 | 5.189e+15 |

### Fixed compute (75 steps)

| Recipe | Step | Arith | GSM8K | PyMath | MBPP | Score | SFT FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 25 | 3.50 | 2.72 | 0.00 | 0.00 | 1.56 | 1.072e+15 |
| default | 50 | 11.00 | 3.40 | 0.00 | 0.00 | 3.60 | 2.144e+15 |
| default | 75 | 6.00 | 1.36 | 0.50 | 1.10 | 2.24 | 3.216e+15 |
| new | 25 | 5.50 | 2.04 | 0.00 | 0.00 | 1.89 | 1.072e+15 |
| new | 50 | 3.50 | 2.72 | 0.00 | 0.00 | 1.56 | 2.144e+15 |
| new | 75 | 9.50 | 4.76 | 0.50 | 2.20 | 4.24 | 3.216e+15 |

![Validation score by SFT step](sft-d4-probe/final_score.png)

![Per-subset accuracy by SFT step](sft-d4-probe/subsets.png)

### Endpoint and checkpoint selection

| Protocol | Default final | New final | Delta (pp) | Default best (step) | New best (step) |
|---|---:|---:|---:|---|---|
| One pass | 2.33 | 3.58 | +1.25 | 2.51 (50) | 5.53 (100) |
| Fixed compute | 2.24 | 4.24 | +2.00 | 3.60 (50) | 4.24 (75) |

At fixed compute, both endpoints cost 3.216e15 SFT FLOPs (2.251e16 including pretraining). The new recipe wins at steps 25 and 75, but loses at step 50. At step 75, arithmetic improves from 12 to 19 correct and GSM8K from 2 to 7; Python Math stays at 1 and MBPP improves from 1 to 2. The best-to-best comparison is less favorable than the final-to-final comparison (4.24 vs 3.60).

### One-pass endpoint cost and inference

| Metric | Default (85) | New (121) |
|---|---:|---:|
| SFT FLOPs | 3.645e15 | 5.189e15 |
| Total lineage training FLOPs | 2.294e16 | 2.449e16 |
| Mean metered inference tokens/problem | 378.16 | 285.68 |
| Mean inference FLOPs/problem | 9.096e9 | 6.839e9 |

The new recipe uses 42.4% more SFT compute and 24.5% fewer metered inference tokens at these endpoints. Metered tokens include the prompt; this is not a direct measurement of completion length or calculator use. The training ledger is per lineage, not the total cost of exploratory runs; counting the shared pretraining once and all four SFT runs gives approximately 3.456e16 training FLOPs (excluding evaluation and tokenizer/data processing).

## Arithmetic regression (new, one pass)

From step 100 to 121, arithmetic drops from 27/200 to 6/200, while GSM8K goes from 9 to 10 correct and Python Math from 5 to 9. Paired correctness on the same arithmetic items:

| Step 100 → step 121 | Count |
|---|---:|
| Correct → correct | 2 |
| Correct → wrong | 25 |
| Wrong → correct | 4 |
| Wrong → wrong | 169 |

Grouping by the problem ID prefix:

| Prefix | N | Correct at 100 | Correct at 121 | Lost | Gained |
|---|---:|---:|---:|---:|---:|
| 1dc | 13 | 2 | 1 | 2 | 1 |
| 2da | 39 | 6 | 2 | 6 | 2 |
| 2dm | 43 | 2 | 1 | 2 | 1 |
| 2ds | 37 | 9 | 1 | 8 | 0 |
| 3da | 35 | 5 | 1 | 4 | 0 |
| 3ds | 33 | 3 | 0 | 3 | 0 |
| Total | 200 | 27 | 6 | 25 | 4 |

All six subtypes decline. The largest absolute accuracy decline is in `2ds` (24.32% → 2.70%). Prefixes are retained as observed, without assuming their semantic definitions. The official solver generally reduces math completions to an extracted final answer, so the saved outputs cannot establish calculator usage, reasoning errors, or truncation as causes.

## Findings and limitations

- The new recipe improves the final score under both protocols on this d4 base, including the matched-compute endpoint. Extra SFT compute alone therefore does not explain the observed endpoint improvement.
- Performance is non-monotonic. The best one-pass new checkpoint is step 100, not the final checkpoint; arithmetic accounts for most of the subsequent decline. Checkpoint selection on validation is useful, but a selected peak is not an independent test estimate.
- Learning-rate scheduling is a material confounder in one-pass comparisons at matched step counts. For the same new recipe, step 75 scores 1.82 with the longer dataset-driven schedule versus 4.24 with the fixed-length schedule. This is consistent with schedule sensitivity in this run.
- GSM8K improves at the new recipe's final checkpoint under both protocols. The one-pass Python Math trend improves, but the fixed-compute endpoint does not outperform default on this subset.
- One base initialization/seed, low absolute accuracies and small numbers of solved items limit robustness. Several SFT mixture weights change together, so individual data-source effects and the mechanism of arithmetic regression remain unidentified. The d4 and d8 pretraining corpus sizes differ; cross-depth differences are not a controlled scaling experiment.

## Decision / next

Treat the new recipe as a candidate, not a frozen final recipe. Run a matched-compute comparison on the team's shared d8 base (same checkpoint, tokenizer, optimizer policy, batch and LR schedule); retain the per-checkpoint official evaluation. If the improvement transfers, prioritize small ablations (e.g. SmolTalk weight or math/code data) and seed replication as time permits. Avoid interpreting d4 validation peaks as final d14 results.

## Reproduction notes

Core commands used (from repository root with the standard environment activated and `NANOCHAT_BASE_DIR` set to an isolated experiment directory). Prepare `configs/data/sft_v1.json` and the pretraining sources above with the official pipeline before training; train the official tokenizer with `python -m scripts.tok_train`.

```bash
export NANOCHAT_SEED=42
export OMP_NUM_THREADS=1
python -m scripts.base_train \
  --depth=4 --max-seq-len=1024 --window-pattern=L \
  --mixture=configs/mixtures/p1_web_math_code_33_33_33.json \
  --num-iterations=900 --batch-size=256 --device-batch-size=32 \
  --sample-every=-1 --model-tag=d4_probe_base --run=dummy

DEFAULT='gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1'
NEW='gsm8k:4,metamathqa:0.5,tinygsm:0.6,mbpp:8,magicoder:1,smoltalk:0.02'
# Set MIX to DEFAULT or NEW, TAG to a unique output tag, and ITERS to -1 or 75.
python -m scripts.chat_sft --source=base --model-tag=d4_probe_base \
  --model-step=900 --output-tag="$TAG" --mixture="$MIX" \
  --num-iterations="$ITERS" --batch-size=512 --device-batch-size=32 \
  --load-optimizer=1 --init-lr-frac=0.8 --warmup-ratio=0 \
  --warmdown-ratio=0.5 --final-lr-frac=0 --save-every=25 \
  --val-every=-1 --run=dummy

# For each saved checkpoint (STEP), use a separate output directory (OUT).
mkdir -p "$OUT"
python -m scripts.evaluate --model "sft:$TAG:$STEP" --max-problems -1 \
  --batch-size 256 --output "$OUT/summary.json" --save-outputs "$OUT/outputs.jsonl"
```

The bundled [scores.csv](sft-d4-probe/scores.csv) reconstructs integer correct counts from the reported rounded accuracies and known denominators; final scores are recomputed from those counts. SFT FLOPs are derived from the logged ledger's per-step cost. The original evaluation JSON/JSONL and checkpoint metadata reside on the cluster and are not bundled here. Regenerate the figures with `python experiments/sft-d4-probe/plot.py` (matplotlib required).
