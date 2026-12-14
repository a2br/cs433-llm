# Post-training scout on the d8 proxy (SFT, RL)

**History.** Superseded: the current model and next steps are in `STATUS.md`. Three conclusions did not hold at full size: dropping SmolTalk helps once
the SFT is long enough, MetaMath helps without its GSM8K copies, and the SFT is now 16% of B.

Status: **done 2026-11-30.** Best SFT mix: more code data and more GSM8K, **+2.5 ± 1.4** over the V0 recipe (11.5 vs 9.0).
**RL is the biggest lever:** `chat_rl` (1e7 + 1e7 tokens) on the `code` SFT gives **16.1 ± 0.9 (+5.5 ± 1.7)**, mostly on math, for 0.28% of B.

## Setup

- Bases: P1-d (.33/.33/.33) at seeds 42/1/2 (`p1d-333`, `p1d-333-s1`, `p1d-333-s2`), reused, no pretraining.
- Runner: `runs/sft_proxy.sh`. One variant per job, looped over the 3 bases. Each delta is paired against the same base.
- Data: `configs/data/post_sft.json` = `pt_mix.json` + `tinygsm_l` (100k), `metamathqa` (100k, GSM subset), `magicoder` (37.8k). Prep job 5121753 (also `--rl`).
- Fixed: 512 seqs × 1024 per step, one pass over the mixture, init-lr-frac 0.8 unless stated, `scripts.evaluate` on `data/val`.
- Reference = V0 recipe `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`, 6 runs: the SFT inside the P1 jobs (9.62 / 10.17 / 8.39)
  plus `ref` here. **SFT is not bit-reproducible:** the same recipe on the same base moved by 0.7 ± 1.4. Δ is vs the per-base mean of the 6.
- Only GSM8K has calculator tool calls in the catalog. metamathqa has none (`The answer is:`, which the eval extracts).

## Results (mean ± sd over the 3 bases)

| Variant | Job | SFT mixture (LR frac 0.8 unless noted) | Steps | C_SFT % B | Score | Δ vs ref | Code | Math | mbpp | py_math | arith | gsm8k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref (P1 jobs) | 5118983/5120252/53 | gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 | 85 | 0.45 | 9.39 ± 0.92 | | 12.0 | 6.8 | 3.3 | 20.7 | 8.2 | 5.4 |
| ref (rerun) | 5121754 | same | 85 | 0.45 | 8.68 ± 1.13 | −0.4 ± 0.7 | 12.2 | 5.2 | 2.6 | 21.8 | 6.0 | 4.3 |
| **codegsm** | 5123964 | gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1 | 193 | 1.02 | **11.51 ± 1.13** | **+2.5 ± 1.4** | **19.1** | 4.0 | 2.9 | **35.2** | 1.8 | 6.1 |
| code | 5121757 | gsm8k:4,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1 | 174 | 0.92 | 10.57 ± 0.80 | +1.5 ± 1.6 | 18.2 | 3.0 | 2.2 | 34.2 | 1.8 | 4.1 |
| tg100 | 5123965 | gsm8k:4,mbpp:8,tinygsm_l:1,smoltalk:1 | 122 | 0.64 | 8.83 ± 1.79 | −0.2 ± 2.5 | 15.0 | 2.6 | 0.7 | 29.3 | 1.8 | 3.4 |
| x2 | 5121759 | gsm8k:8,mbpp:16,tinygsm:2,smoltalk:2 | 169 | 0.89 | 8.25 ± 0.42 | −0.8 ± 1.0 | 13.6 | 3.0 | 2.9 | 24.2 | 1.8 | 4.1 |
| mm | 5121756 | ref + metamathqa:0.5 | 107 | 0.56 | 7.90 ± 0.86 | −1.1 ± 1.6 | 12.1 | 3.7 | 2.6 | 21.7 | 2.8 | 4.5 |
| lr04 | 5121760 | ref, LR frac 0.4 | 85 | 0.45 | 7.88 ± 0.98 | −1.2 ± 1.7 | 11.1 | 4.7 | 1.5 | 20.7 | 6.7 | 2.7 |
| gsm12 | 5121755 | gsm8k:12,mbpp:8,tinygsm:1,smoltalk:1 | 105 | 0.55 | 6.62 ± 0.68 | −2.4 ± 1.4 | 9.0 | 4.2 | 0.7 | 17.3 | 2.5 | 5.9 |
| nochat | 5121758 | gsm8k:4,mbpp:8,tinygsm:1 | **21** | 0.11 | 5.99 ± 1.85 | −3.0 ± 2.6 | 2.2 | 9.8 | 0.7 | 3.7 | 16.2 | 3.4 |
| lr16 | 5121761 | ref, LR frac 1.6 | 85 | 0.45 | 5.54 ± 0.41 | −3.5 ± 0.5 | 7.8 | 3.3 | 1.8 | 13.7 | 4.8 | 1.8 |

Per-run scores: `kuma-results/<job>/`. Steps are packed 1024-token rows, so short-problem sources add few steps.

## RL (on `code`, `chat_rl --math-tokens 1e7 --code-tokens 1e7`, job 5123966)

~450 RL steps per base, ~35 min each on one L40S. C_RL = 8.4e15 FLOPs (**0.28% of B**); C_total of the lineage 2.89e17 (9.6%).

| | Score | Code | Math | mbpp | py_math | arith | gsm8k |
|---|---|---|---|---|---|---|---|
| `code` SFT | 10.57 ± 0.80 | 18.2 | 3.0 | 2.2 | 34.2 | 1.8 | 4.1 |
| + RL | **16.10 ± 0.92** | 20.7 | **11.5** | 4.0 | 37.3 | 7.8 | **15.2** |
| Δ (paired) | **+5.5 ± 1.7** | +2.5 ± 2.9 | **+8.6 ± 0.8** | +1.8 | +3.2 | +6.0 | +11.1 |

Per base: 17.0 / 16.1 / 15.2. Every RL run beats every SFT-only run.

## Takeaways

- **More, distinct code SFT data is the one lever that works:** python_math 21 → 34–35% in every run (`code`, `codegsm`); +1.5 to +2.5 on the score.
  The 100k TinyGSM slice alone (`tg100`) gives most of the python_math gain but loses mbpp_easy; Magicoder + mbpp:16 keep mbpp.
- **More GSM8K helps only on top of the code mix** (`codegsm` vs `code`: +0.9, gsm8k_easy 4 → 6%). On the V0 mix (`gsm12`) it costs 2.4, all on code.
- **Default LR (0.8) is right:** both 0.4 and 1.6 are worse; 1.6 clearly (−3.5 ± 0.5).
- **Dropping SmolTalk is a trap:** it removes 3/4 of the steps (21 vs 85), code collapses (python_math 4%), arithmetic jumps (16%). Steps, not chat, are the likely cause.
- **Repeating the same data (`x2`) does not help;** new data does (`code` has about the same steps as `x2`, +2.3 more).
- **MetaMathQA does not help** (−1.1): no tool calls, another answer format.
- **Arithmetic is broken in every code-heavy SFT mix (≈2%).** In `codegsm`/`tg100` 23–42% of arithmetic answers run to the 512-token cap, and those that stop are right ~2% of the time.
  No catalog SFT source has bare "What is 98 plus 45?" prompts.
- **RL fixes much of the math collapse:** gsm8k_easy 4 → 15%, arithmetic 2 → 8%, and still adds on code. At 0.28% of B it is the cheapest point per FLOP we have.
  Untested: more RL tokens, math-only RL, RL on `codegsm`.
- **SFT costs 0.5–1% of B**; even `codegsm` is 1.0%. It is not the budget constraint.

## Reproduce

```bash
tools/kuma-submit --runner runs/prep_data.sh --time 03:00:00 --name prep-postsft DATA_CONFIG=configs/data/post_sft.json RL=1
tools/kuma-submit --runner runs/sft_proxy.sh --time 01:30:00 --after <prep> VARIANT=codegsm SFT_MIX=gsm8k:12,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1
tools/kuma-submit --runner runs/sft_proxy.sh --time 08:00:00 VARIANT=code SKIP_SFT=1 RL_MATH_TOKENS=1e7 RL_CODE_TOKENS=1e7
```
