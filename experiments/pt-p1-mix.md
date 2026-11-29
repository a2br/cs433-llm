# P1-a vs P1-b: does adding math and code to pretraining help?

Owner: pretraining. Status: **done 2026-11-29.** Math + code beats web only clearly (≈9–11 vs 5.35). Between the mixes, the score differences are within seed noise (±1); working mix ~1/3 each, code ≥ 30%. Next: P2 filters.

## Question

V0 is pretrained on FineWeb only. It never sees code, and code is half the score (V0: mbpp_easy 1.1%,
python_math 26.5%, final score 8.00). Does replacing part of the web text with math pages and Python files give a
better model, at the same compute?

## Runs

Two runs. They are identical except for the pretraining mixture.

| Run | Mixture (token shares, before packing) | Mixture file |
|---|---|---|
| **P1-a** (control) | fineweb 1.0 | `configs/mixtures/baseline.json` |
| **P1-b** | fineweb 0.35 / finemath 0.35 / codeparrot 0.30 | `configs/mixtures/p1_web_math_code_35_35_30.json` |

P1-b uses the prior from `PLAN.md`. If it wins, the next step is the full P1 grid of 5 mixes.

## What is fixed

| | Value | Why |
|---|---|---|
| Model | d8 (width 512, 41.9M scaling params), context 1024, window `L` | A proxy, ~1/3 of the cost of d12. We compare mixes, not absolute scores. |
| Pretraining | 3200 steps × 256 × 1024 = 0.84B tokens (20 tokens/param), default LRs and schedule | From `scripts.plan_budget --depth 8 --tokens-per-param 20` |
| Data | `configs/data/pt_mix.json`: fineweb 4 shards (as in baseline), finemath 8, codeparrot 4, standard pipeline (dedup + decontamination) | Built once by a separate job, before both runs |
| SFT | V0's recipe: `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`, 512 sequences per step, one pass | So the only difference is the base model |
| Evaluation | `scripts.evaluate` on `data/val`, official greedy solver | |
| Seed, code | Same commit, same default seed | |

Compute per run: 2.53e17 (pretraining) + 1.3e16 (SFT) ≈ **8.9% of B**. Exploration runs do not count toward B.
Each run takes about 1 h on one L40S.

## Metrics, in the order we trust them

1. **Per-source val bpb**: bpb measured on the held-out val split of each source (fineweb, finemath, codeparrot).
   The same ~1M tokens per source are used in every run, so the numbers are comparable across mixtures.
   Logged at every eval as `Source val bpb`, and in wandb as `val/bpb_<source>`.
   The usual `Validation bpb` is measured on the run's *own* mixture, so it is **not** comparable between P1-a and P1-b.
2. **SFT val bpb**: the SFT script's held-out bpb. The SFT mixture is the same in both runs, so this is comparable.
   It measures how well the base model takes the math and code fine-tuning.
3. **Validation-suite score** (per subset and final). This is the target, but it is noisy: up to ~3.5 points of
   standard error per subset and ~1.5 per family, with a single seed.

## What we expect, and how we decide

- P1-b will obviously get a lower codeparrot and finemath bpb. That is not the question. What matters is:
  - **how much fineweb bpb it loses** (the cost of giving up 65% of the web text), and
  - **whether this shows up after SFT**: a lower SFT val bpb and a higher code family score.
- **P1-b wins** if its SFT val bpb is lower *and* its code family score is higher by more than the noise
  (> ~1.5 points). Then we run the rest of the P1 grid.
- **Unclear** (within noise): rerun both with a second seed before drawing a conclusion.
- **P1-a wins**: the raw code data does not help as is. Next, try the codeparrot filter (P2) before more mixes.

## How to reproduce

```bash
tools/kuma-submit --runner runs/prep_data.sh --time 04:00:00 --name prep-ptmix DATA_CONFIG=configs/data/pt_mix.json
tools/kuma-submit --runner runs/pt_proxy.sh --time 02:00:00 --after <prep job> TAG=p1a-web  WANDB_RUN=p1a-web  MIX=configs/mixtures/baseline.json
tools/kuma-submit --runner runs/pt_proxy.sh --time 02:00:00 --after <prep job> TAG=p1b-wmc  WANDB_RUN=p1b-wmc  MIX=configs/mixtures/p1_web_math_code_35_35_30.json
tools/kuma-fetch --wait <job>      # log + results/<tag>.json into kuma-results/<job>/
```

`runs/pt_proxy.sh` reads `DEPTH`, `ITERS`, `BATCH` and `VAL_SOURCES` too, for later proxies.

## Jobs

| Run | Job | Commit | wandb |
|---|---|---|---|
| data prep | 5111908 | 9fdece9 | – |
| P1-a | 5111909 | 9fdece9 | `p1a-web` |
| P1-b | 5111910 | 9fdece9 | `p1b-wmc` |

## Results

| | P1-a (web) | P1-b (web/math/code) |
|---|---|---|
| fineweb val bpb | **1.094** | 1.139 (+4%) |
| finemath val bpb | 1.507 | **0.844** |
| codeparrot val bpb | 1.721 | **0.623** |
| SFT val bpb | 0.4865 | **0.4754** |
| code/mbpp_easy | 0.0% | 1.1% |
| code/python_math | 10.0% | **21.5%** |
| math/arithmetic | 8.0% | 10.5% |
| math/gsm8k_easy | 3.4% | 4.8% |
| family code / math | 5.0 / 5.7 | **11.3** / 7.6 |
| **final score** | 5.35 | **9.47** |

Reference: V0 (d12, web only, 1.3B tokens) scored 8.00.

Both runs: ~40 min of pretraining at ~348k tok/s (29% MFU, FA3), 50 min per job. In P1-b every source stayed
in its first epoch, so no data was repeated.

### Conclusion

- **The mix wins on every metric that compares the runs fairly.** The code family is up 6.3 points, about 4× the
  noise, mostly from python_math (10% → 21.5%). The math family is up 1.9 points, near the noise level. The SFT
  val bpb is lower (0.475 vs 0.487).
- **It costs little on web text.** Giving up 65% of the web tokens costs only 4% fineweb bpb.
- **A d8 with the mix (9.47) beats V0, a d12 with web only (8.00), at a quarter of the compute.**
- **mbpp_easy stays near 0 in both runs.** Raw code helps the `def solution()` format (python_math), but not yet
  writing a function from a description. That is a job for the SFT recipe (A3) and the codeparrot filter (P2).

### Next

1. The rest of the P1 grid on the same setup: .5/.3/.2, .33/.33/.33, .2/.4/.4, 0/.5/.5.
2. A second seed of the best mix and of P1-b, since the math differences are within noise.
3. For d14: P1-b used 0.25B code tokens from 4 codeparrot shards. d14 with 30% code needs ~0.8B. The catalog has
   only 10 shards, so build all of them and check the code epoch counter: code may have to repeat, or get a smaller
   share.

## Grid (done 2026-11-29)

Same setup as P1-a and P1-b; only the mixture changes. Mixture files: `configs/mixtures/p1_*.json`.

| Run | fineweb / finemath / codeparrot | Job | wandb | Score | Code / math | fineweb / finemath / codeparrot bpb | SFT val bpb | Code epochs |
|---|---|---|---|---|---|---|---|---|
| P1-a | 1 / 0 / 0 | 5111909 | `p1a-web` | 5.35 | 5.0 / 5.7 | 1.094 / 1.507 / 1.721 | 0.4865 | – |
| P1-c | .50 / .30 / .20 | 5118982 | `p1c-532` | 7.67 | 10.2 / 5.2 | 1.122 / 0.867 / 0.669 | **0.4727** | 1 |
| P1-b | .35 / .35 / .30 | 5111910 | `p1b-wmc` | 9.47 | 11.3 / 7.6 | 1.139 / 0.844 / 0.623 | 0.4754 | 1 |
| P1-d | .33 / .33 / .33 | 5118983 | `p1d-333` | 9.62 | 11.7 / 7.5 | 1.140 / 0.845 / 0.611 | 0.4756 | 1 |
| P1-e | .20 / .40 / .40 | 5118984 | `p1e-244` | 7.58 | 10.7 / 4.5 | 1.170 / 0.821 / 0.586 | 0.4812 | 1 |
| P1-f | 0 / .50 / .50 | 5118985 | `p1f-055` | **10.08** | **14.7** / 5.5 | 1.463 / 0.793 / 0.540 | 0.5116 | **2** |

Per subset (mbpp_easy / python_math / arithmetic / gsm8k_easy): P1-c 3.3 / 17.0 / 7.0 / 3.4, P1-d 4.4 / 19.0 / 11.0 / 4.1,
P1-e 4.4 / 17.0 / 3.5 / 5.4, P1-f 4.4 / 25.0 / 5.5 / 5.4.

### What the grid shows

- **Every mix with math and code beats web only by a wide margin:** 7.6–10.1 vs 5.35. This is the robust result.
- **The score cannot rank the mixes against each other.** They span 7.6–10.1, but the order is not monotonic in any
  share (P1-e at 20% web is 2 points below both its neighbours), and the final score's standard error is ~1 point
  with one seed. arithmetic alone swings 3.5–11% between neighbouring mixes, which is noise, not mixture.
- **The fixed metrics behave smoothly, as expected.** More code and math lowers their bpb and raises fineweb bpb.
  The SFT val bpb is best at 50% web (0.473) and nearly flat down to 33% web (0.476), then gets worse (0.481 at 20%,
  0.512 at 0%). The SFT mixture contains SmolTalk chat, so the model still needs general text.
- **P1-f has the best score but is the riskiest choice.** It has the best code score (python_math 25%), but also the
  worst SFT val bpb, +34% fineweb bpb, and it **repeated codeparrot twice**, so its code result is confounded with
  repetition. At d14 the code supply is even tighter (see Next, point 3).
- **mbpp_easy finally moves** (0 → 3–4% with ≥20% code), but it stays near the floor: that is for SFT (A3) and the
  code filter (P2).

### Decision

**Keep ~1/3 each (P1-b / P1-d) as the working mix.** It sits in the flat region of the SFT val bpb, with a score
level with the best, no repetition, and room in the code supply for d14. P1-f (no web) is the only real challenger.
Settle it with seeds before we commit to it.

### Next for the grid

1. Add a seed option (the seed is fixed at 42 in `nanochat/common.py`; it is not a fixed file). Then run 2 more
   seeds of P1-d and P1-f. That is 4 runs, about 1 GPU-hour each.
2. Then P2 (filters) on the winning mix: the codeparrot filter first, since mbpp_easy is the weakest subset.

## Seeds (done 2026-11-29)

`NANOCHAT_SEED` changes the weight initialization. The data order is fixed by the built data, so it stays the same.
Seed 42 is the default (the grid runs above).

| Run | Seed | Job | Score | Code / math | SFT val bpb |
|---|---|---|---|---|---|
| P1-d (.33/.33/.33) | 42 | 5118983 | 9.62 | 11.7 / 7.5 | 0.4756 |
| P1-d | 1 | 5120252 | 10.17 | 13.0 / 7.4 | 0.4759 |
| P1-d | 2 | 5120253 | 8.39 | 11.3 / 5.5 | 0.4776 |
| P1-f (0/.5/.5) | 42 | 5118985 | 10.08 | 14.7 / 5.5 | 0.5116 |
| P1-f | 1 | 5120254 | 12.16 | 12.9 / 11.5 | 0.5103 |
| P1-f | 2 | 5120255 | 9.88 | 12.6 / 7.2 | 0.5085 |

Mean ± standard deviation over the 3 seeds:

| | Score | Code | Math | python_math | mbpp_easy | arithmetic | SFT val bpb |
|---|---|---|---|---|---|---|---|
| P1-d (.33/.33/.33) | 9.39 ± 0.91 | 12.0 | 6.8 | 20.7 (19–21.5) | 3.3 | 8.2 | 0.476 ± 0.001 |
| P1-f (0/.5/.5) | 10.71 ± 1.26 | 13.4 | 8.0 | 23.8 (23–25) | 2.9 | 10.2 | 0.510 ± 0.002 |

### What the seeds show

- **Initialization alone moves the score by about ±1 point** (standard deviation 0.9–1.3). It's on top of the
  test-set noise, and it is why single-run differences of 1–2 points in the grid were not readable.
- **P1-f leads by 1.3 ± 0.9 points, which is not significant** (t ≈ 1.5 with 3 seeds each). Most of its math lead
  comes from one run (arithmetic 17.5% at seed 1).
- **One real, consistent effect: more code raises python_math.** Every P1-f run (23–25%) beats every P1-d run
  (19–21.5%). mbpp_easy does not follow (≈3% in both).
- **The SFT val bpb gap is real and stable:** 0.476 vs 0.510, with a seed spread of only ±0.002. With no web text,
  the base model fits the SFT data, which includes chat, clearly worse.
- **Repeating code twice did not hurt P1-f.** So at d14, a 2× repeat of codeparrot is acceptable.

### Decision

**Keep ~1/3 each for the final run, and give code no less than ~30%.** Removing web text all the way has no
significant score gain, a consistently worse SFT fit, and leaves nothing for SFT or RL to build on if chat-like
behaviour matters. The python_math gain says code share is worth keeping high. If we later need a tie-breaker, a
middle mix (.15/.35/.50) with 2 seeds is the next cheapest test.

## Caveats

- **Single seed.** Only a large difference is conclusive.
- **d8 is a proxy.** The ranking of mixes should transfer to d14, but not the absolute scores.
- **Repeated data.** codeparrot gets 4 shards. Check the per-source epoch counter in the P1-b log. If code repeats
  more than ~4 times, add shards before the grid.
- **Decontamination.** The standard pipeline removes documents that overlap the eval suites. Its counts per source
  are in `$NANOCHAT_BASE_DIR/data/<source>/manifest.json`, for the report.
