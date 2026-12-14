# P1: pretraining data mix

**History.** Superseded: the current model and next steps are in `STATUS.md`. The code filter (P2) was rejected, and round 12 tested the ⅓ mix again at 14 layers (`r12-simplify.md`).

Status: done 2026-11-29. Math + code ≫ web only (≈9–11 vs 5.35). Mixes with math + code are within seed noise of each other. Working mix: ~1/3 each, code ≥ 30%. Next: P2 (codeparrot filter).

Question: does replacing part of FineWeb with math and code improve the score at equal compute? (V0: web only, 8.00.)

## Setup

| | |
|---|---|
| Model | d8 (width 512, 41.9M scaling params), ctx 1024, window `L` |
| Pretraining | 3200 steps × 256 × 1024 = 0.84B tokens (20 tok/param), default LRs |
| Data | `configs/data/pt_mix.json`: fineweb 4 shards, finemath 8, codeparrot 4; dedup + decontamination |
| SFT | V0 recipe `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`, batch 512, one pass |
| Eval | `scripts.evaluate` on `data/val`, official greedy solver |
| Cost | 2.53e17 + 1.3e16 ≈ 8.9% of B per run; ~50 min per job on one L40S (348k tok/s, 29% MFU) |

Metrics:
- Per-source val bpb: `--val-sources`, same ~1M held-out tokens per source in every run.
- SFT val bpb: fixed SFT mixture.
- Score: SE ≈ 1.5 per family.

Mixtures: `configs/mixtures/baseline.json` and `configs/mixtures/p1_*.json`. Runner: `runs/pt_proxy.sh`.

```bash
tools/kuma-submit --runner runs/prep_data.sh --time 04:00:00 --name prep-ptmix DATA_CONFIG=configs/data/pt_mix.json
tools/kuma-submit --runner runs/pt_proxy.sh --time 02:00:00 --after <prep> TAG=p1d-333 WANDB_RUN=p1d-333 MIX=configs/mixtures/p1_web_math_code_33_33_33.json
tools/kuma-submit --runner runs/pt_proxy.sh --time 02:00:00 TAG=p1d-333-s1 MIX=configs/mixtures/p1_web_math_code_33_33_33.json NANOCHAT_SEED=1
```

Data prep: job 5111908 (commit 9fdece9).

## Grid (seed 42)

| Run | web / math / code | Job | Score | Code / math | mbpp / pymath / arith / gsm8k | bpb web / math / code | SFT val bpb | Code epochs |
|---|---|---|---|---|---|---|---|---|
| P1-a | 1 / 0 / 0 | 5111909 | 5.35 | 5.0 / 5.7 | 0.0 / 10.0 / 8.0 / 3.4 | 1.094 / 1.507 / 1.721 | 0.4865 | – |
| P1-c | .50 / .30 / .20 | 5118982 | 7.67 | 10.2 / 5.2 | 3.3 / 17.0 / 7.0 / 3.4 | 1.122 / 0.867 / 0.669 | 0.4727 | 1 |
| P1-b | .35 / .35 / .30 | 5111910 | 9.47 | 11.3 / 7.6 | 1.1 / 21.5 / 10.5 / 4.8 | 1.139 / 0.844 / 0.623 | 0.4754 | 1 |
| P1-d | .33 / .33 / .33 | 5118983 | 9.62 | 11.7 / 7.5 | 4.4 / 19.0 / 11.0 / 4.1 | 1.140 / 0.845 / 0.611 | 0.4756 | 1 |
| P1-e | .20 / .40 / .40 | 5118984 | 7.58 | 10.7 / 4.5 | 4.4 / 17.0 / 3.5 / 5.4 | 1.170 / 0.821 / 0.586 | 0.4812 | 1 |
| P1-f | 0 / .50 / .50 | 5118985 | 10.08 | 14.7 / 5.5 | 4.4 / 25.0 / 5.5 / 5.4 | 1.463 / 0.793 / 0.540 | 0.5116 | 2 |

Commits: P1-a/b 9fdece9, P1-c–f 92b5cf2, seeds c7bb28a. wandb run = tag (`p1a-web`, `p1b-wmc`, `p1c-532`, `p1d-333`, `p1e-244`, `p1f-055`).

## Seeds

`NANOCHAT_SEED` sets the init; data order is fixed.

| Run | Seed | Job | Score | Code / math | SFT val bpb |
|---|---|---|---|---|---|
| P1-d | 42 | 5118983 | 9.62 | 11.7 / 7.5 | 0.4756 |
| P1-d | 1 | 5120252 | 10.17 | 13.0 / 7.4 | 0.4759 |
| P1-d | 2 | 5120253 | 8.39 | 11.3 / 5.5 | 0.4776 |
| P1-f | 42 | 5118985 | 10.08 | 14.7 / 5.5 | 0.5116 |
| P1-f | 1 | 5120254 | 12.16 | 12.9 / 11.5 | 0.5103 |
| P1-f | 2 | 5120255 | 9.88 | 12.6 / 7.2 | 0.5085 |

| | Score | Code | Math | python_math | mbpp_easy | arithmetic | SFT val bpb |
|---|---|---|---|---|---|---|---|
| P1-d | 9.39 ± 0.91 | 12.0 | 6.8 | 20.7 (19–21.5) | 3.3 | 8.2 | 0.476 ± 0.001 |
| P1-f | 10.71 ± 1.26 | 13.4 | 8.0 | 23.8 (23–25) | 2.9 | 10.2 | 0.510 ± 0.002 |

## Findings

- Math + code vs web only: +2 to +5 points, the only robust score effect.
- Seed alone: ±1 point (sd 0.9–1.3). P1-f − P1-d = 1.3 ± 0.9, not significant (t ≈ 1.5, n = 3).
- More code → higher python_math in every seed (23–25 vs 19–21.5). mbpp_easy stays ≈ 3%.
- SFT val bpb: flat 0.473–0.476 for 33–50% web, then worse (0.481 at 20%, 0.510 at 0%).
- 2 epochs of codeparrot (P1-f) did not hurt.
- Web cost of P1-b: +4% fineweb bpb for −65% web tokens.

## Decision

~1/3 each, code ≥ 30%. Tie-breaker if needed: .15/.35/.50 with 2 seeds.

## Notes

- d8 is a proxy: mix ranking should transfer to d14, absolute scores won't.
- d14 at 30% code needs ~0.8B code tokens; the catalog has 10 codeparrot shards, so expect ~2 epochs (acceptable).
- Decontamination counts: `$NANOCHAT_BASE_DIR/data/<source>/manifest.json`.
