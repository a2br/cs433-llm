# Failure modes on the d8 proxy

**History.** Superseded: the current model and next steps are in `STATUS.md`. Note: the rule-generated calculator examples suggested below are not
allowed (README §8, no synthetic data of our own).

Status: done 2026-11-30. Format and tool use are learned. The failures are choosing the right operation or logic (all subsets) and, for arithmetic, not calling the calculator.

## Setup

- Models, all on the P1-d base (seed 42): `sft:p1d-333` (V0 SFT recipe), `sft:p1d-333-codegsm` (best SFT mix), `rl:p1d-333-code` (SFT `code` + RL). Post-training runs from the scout's branch (`post-sft-scout.md`).
- `scripts/dump_completions.py`: official solver setup (greedy, 512 tokens), full completions + official score. Job 5132954 (`runs/dump.sh`, commit d49186a).
- `tools/failure_modes.py`: summary below. Code programs are re-run locally on the hidden tests; pass rates match the official ones.

## Summary (val suite, n = 200 / 147 / 200 / 91)

| | V0 SFT | codegsm SFT | code SFT + RL |
|---|---|---|---|
| arithmetic acc | 9% | 3% | 9% |
| arithmetic calls calculator | 17% | 0% | 34% |
| arithmetic acc with / without calculator | 16/34 / 2/166 | – / 5/200 | 17/69 / 1/131 |
| arithmetic at 512-token cap | 27% | 41% | 17% |
| gsm8k_easy acc | 3% | 3% | 15% |
| gsm8k_easy calls calculator | 92% | 88% | 99% |
| python_math pass / wrong answer / crash or garbled | 18 / 69 / 13% | 33 / 65 / 2% | 40 / 58 / 2% |
| mbpp_easy pass / wrong answer / runtime error / garbled | 4 / 47 / 33 / 10% | 3 / 34 / 32 / 25% | 5 / 41 / 36 / 18% |

## Failure modes

1. **Wrong operation in word problems** (python_math, gsm8k_easy). Programs and calculator calls are well formed, but the plan is wrong:
   "Leslie gave him 97 more" → `86 - 97`; "how many did Julio provide" → `17 - 83`; "how many pineapples" → returns the slice count.
   gsm8k_easy: `80*3/4 = 60`, then "loser got 60/2". Every sampled failure of both subsets looked like this.
2. **Arithmetic: no calculator → hallucinated reasoning.** Bare prompts ("What is 784 plus 339?") get a SmolTalk-style
   explanation with invented formulas ("sum of an arithmetic series", "divide both sides by 2") and a wrong number.
   With a calculator call, 25–50% are right; without, ~1%. No SFT source has bare arithmetic prompts with tool calls.
3. **mbpp_easy: code unrelated to the description.** Valid code with MBPP-style names (`test_list`, `res`) that does
   something else ("sum of largest and smallest" → sums the even numbers), or crashes (TypeError, wrong arity).
4. **Garbled code** (10–25% of mbpp_easy). Random words mid-function ("unman resources unman") or repetition to the token cap.
5. **Copying errors after the tool**: occasionally the text after `<|output_end|>` differs from the tool output (`8000` → `2,400`); seen once in the samples.

## Implications

- Pretraining: modes 1, 3, 4 are language understanding and model capacity, not format. Favour a larger model / more
  tokens over further mix tuning at d8. Mode 4 suggests the d8 is undertrained for code.
- Post-training (for the SFT/RL owners): mode 2 is the cheapest fix: SFT examples of bare arithmetic with calculator
  calls (rule-generated). RL already raises calculator use 17% → 34%.
