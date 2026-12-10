# Status (branch `best-model`, not merged)

Updated 2026-12-10. Tag → config: `RUNS.md`. Scores ×100 on `data/val`; subsets: mbpp_easy / python_math / arithmetic / gsm8k_easy (%).

## Keeping the docs up to date

| Doc | Holds |
|---|---|
| `STATUS.md` | current best, findings, hypotheses, running jobs, next steps |
| `TREE.md` | every scored model under its parent (only copy of the tree) |
| `RUNS.md` | tag → config; tables generated from the checkpoints |
| `r<N>-*.md` | one per round: design, jobs, results, conclusions (latest: `r9-explore.md`) |

**When submitting jobs**
1. Round doc: job id, name, setup, what it tests, commit.
2. `STATUS.md`: list them as running under "Next steps".

**When jobs finish**
1. Take scores from `results/*.json` (official), never from `*.full.jsonl`. Always give the four subsets, % of B and the number of seeds.
2. Round doc: results table and conclusions. Record failed jobs and why.
3. `TREE.md`: add the model under the checkpoint it started from; update the marks (★ ☆ ✗) and the date.
4. `STATUS.md`: current best, findings, hypotheses, next steps, date.
5. `RUNS.md`: explain any new tag part by hand, then paste the output of `tools/kuma-runs` below `<!-- generated -->`
   (`--write` does it too, but also copies to the team folder).
6. Commit (one short line) and push to `best-model`.

## Current best

Official evaluator scores (`results/*.json`).

- **Best, 2 runs: H4** = G + MetaMath backward questions in stage 1 (round 9): **48.59 ± 1.85** (47.28, 49.89), 14.3 / 69.5 / 69.8 / 40.8,
  **78.0% of B**. Tags `d14-333-s3000-pyfirstmmb-st2-r1`, `d14-333-s3000-r2-pyfirstmmb-st2-r1`. Replaces G under the round 9 rules (bar 48.41);
  its own check fails on both runs and the gap to G is the size of the run-to-run spread.
- G, 2 runs: `d14-333` step 3000 + SFT on Python data and MetaMath without GSM8K questions + short calculator stage + RL **1e7/1e7**:
  **46.41 ± 1.79** (45.14, 47.67), 8.8 / 77.8 / 62.0 / 37.1, **77.1% of B**. Tags `d14-333-s3000-pyfirstmm-st2-r1`, `d14-333-s3000-r2-pyfirstmm-st2-r1`.
- Same without MetaMath (F), 2 seeds: 41.36 ± 0.66 (40.89, 41.82), 11.5 / 71.5 / 46.0 / 36.4, 76.1% of B.
- Best before round 8: step 3000 + `x1400m2` SFT + RL 3e7/3e7: 41.54 (1 seed), 13.2 / 76.5 / 44.5 / 32.0, 78.3% of B (33.97 with RL 1e7/1e7);
  step 4000 + `x700m2` SFT + RL 3e7/3e7: 37.22 ± 2.23 (2 seeds), 11.0 / 69.8 / 41.3 / 26.9, 91.7% of B.

## Research tree

Model lineage with scores: `TREE.md`.

## What we know

| Finding | Evidence |
|---|---|
| Math + code pretraining data ≫ web only | P1: 5.35 → 9.39 (d8) |
| Scale is the largest single gain | d8 → d14, same SFT: 9.39 → 13.93; best post-training ~17 → 28.5 |
| d14 is compute-optimal for B | 164M scaling params, 14.9 tok/param (Chinchilla ≈ 20) |
| SmolTalk stops the model from calling the calculator | no-call on arithmetic 78–90% with it, 1–30% without |
| RL is worth ~5–6 points after the small SFT, ~4–14 after the large one; needs code RL | 22.16 → 28.10, 24.01 → 28.84; x700m2 +7–8, x1400m2 +13.7; cutting code RL: mbpp 2.2% (B), 0.4% (d8) |
| Skill is there in Python, less so in the calculator format | best model, same problems asked as Python: arithmetic 43.5 → 92.5, gsm8k_easy 32.0 → 64.6 (`scripts/probe.py`) |
| Python-only SFT, then a short calculator stage, beats one mixed SFT | F 33.57 → 41.36 with RL 1e7/1e7 (2 seeds), reference 27.84 → 33.97 (1 seed): the lead is there before RL, RL adds about the same (+7.8, +6.1) |
| MetaMath helps the math subsets, if the GSM8K copies are removed | with copies (B): 38.08 after SFT, 28.47 after RL; without, on the F recipe (G): 41.44 → 46.41 (2 seeds; F 33.57 → 41.36). B and G also differ in the rest of the SFT |
| A larger model with less pretraining loses | round 9: d16 × 1024 on 1.2B tokens, G's post-training: 36.39 at 88.9% of B (G 46.41 at 77.1%) |
| Python data in the calculator stage keeps mbpp but costs arithmetic | round 9, 2 runs: 46.36 ± 0.86, mbpp 15.4 (G 8.8), arithmetic 57.5 (G 62.0) |
| More MetaMath, or MetaMath backward questions, do not fix inverse python_math | round 9: `metamath_new:6` 28 of 46 but 42.06 (1 run); `metamath_bwd` 23 and 18 of 46 (G 18, 22), yet 48.59 ± 1.85 (2 runs) from gsm8k_easy or arithmetic, python_math lower |
| Long RL can destroy a good SFT model | G with RL 3e7/3e7: 23.04, math reward 0.72 → 0.02 and no recovery; with 1e7/1e7: 46.41. F: 42.88 with 3e7 against 40.89 (1 seed each) |
| The loader dropped the tail of long documents | ⅓ code was really ~10%; fixed with `--doc-windows 8`, no clear gain at d8 (15.04 vs 14.71 ± 1.38) |
| Noise | post-training repeated (`-r2-`), sd over 2 runs: 0.5 (ncsh), 1.2 (x700), 2.2 (x700m2), 5.0 (d20), 1.8 (G), 1.8 (H4); SFT alone ±2 (H4 after stage 2: 5.8), mbpp ±4 per run. The repeats share data order and RL problems (`NANOCHAT_SEED` only sets the init): this is GPU nondeterminism alone |

## How the best model fails

Written for the `ncsh` model (28.47). Newer error analysis (x700m2, d20): `r7-plan.md`.

| Subset | Failure (share of the subset) | Tool |
|---|---|---|
| mbpp_easy | wrong algorithm: ~50% fail the test shown in the prompt, ~30% crash on it (TypeError); syntax ≤ 9% | `tools/code_diagnosis.py` |
| python_math | wrong operation (~40% of the subset); `//` for `/` (3–6%) | `tools/code_diagnosis.py` |
| arithmetic | stopping after the right value (42–60%); invented numbers (2–16%) | `tools/math_diagnosis.py` |
| gsm8k_easy | wrong plan (~58%), unchanged by SFT mix, RL or d8 → d14 | `tools/math_diagnosis.py` |

## Open hypotheses (round 5: `r5-capacity.md`)

| # | Hypothesis | Test | Status |
|---|---|---|---|
| H1 | The logic failures (wrong operation, wrong algorithm) come from too little problem-solving data: 93% of compute is generic pretraining, ~2.5% SFT | Large SFT (all 700K TinyGSM, Magicoder ×2) on the step-4000 base, same RL | **supported**: 24.9 → 28.5 → 35.6 (2 seeds) → 37.2 (Magicoder ×2, 2 seeds) |
| H2 | A deeper, thinner model reasons better (MobileLLM) | d8 FLOPs: d12×448 +2.27 (3/3 seeds), d16×384 noise. d20×768 at d14 FLOPs | supported at d8; not at scale: d20 35.99 ± 4.98 vs d14 37.22 ± 2.23 (2 seeds each) |
| H3 | Stopping on arithmetic is fixed by more RL, not by SFT data | D 5e7 (step 2100): stopping 42 → 17%, but 26% of arithmetic answers skip the calculator and are gibberish (drift: no arithmetic prompts in RL). D-r3 (3e7), D-curve, D-f9 (9e7) | partly supported |
| H4 | The best RL step is before the end (drift on arithmetic) | D-curve: flat after step 600 within ±3 noise | not supported |

Later additions: inverse-question oversampling ✗ and d20 ✗ (round 7, `r7-plan.md`); SFT batch 128 ✗, loader fix at d8 ✗, RL cut short ✗
(round 8, `r8-breadth.md`).

## Next steps

Running: `h4-long` (5267518), H4's first checkpoint with RL 3e7 instead of 1e7; rule in `r9-explore.md` (keeping 1e7 is the expected
outcome). Otherwise round 9 is done: H4 48.59 ± 1.85 (2 runs) replaces G; dropped H1 42.06, H2 46.36 ± 0.86 (2 runs), H5 d16 36.39.

The items below are not launched or decided.

1. Freeze the recipe after round 9 (~Dec 11): H4 under the round 9 rules; its RL length follows the `h4-long` rule.
2. Rebuild it from scratch with another seed, pretraining included (the two seeds share one pretraining run), through one runner: the base stops at step 3000 of a
   4666-step schedule, and the recipe has two SFT stages. Then `make_submission` (README §9; not started). Report due Dec 17.
3. Open ideas, untested: a pretraining run planned for its real length (steps 3000 and 4000 are mid-warmdown); a tiny low-LR SFT
   after RL to repair the calculator format (`chat_sft` cannot load RL checkpoints today; check the README rules first).
4. About 22% of B is unused. mbpp (14.3%) has the most room.

Dropped: `//` filter for python_math (a band-aid), d20, inverse oversampling, picking RL checkpoints on d14 (within noise).

## Working notes

- Official scores are `results/*.json` (`scripts.evaluate`). `*.full.jsonl` dumps are for diagnosis: `tools/math_diagnosis.py`,
  `tools/code_diagnosis.py` (run from the repo root with `.venv/bin/python`), `tools/dump_summary.py`.
- "Seeds" of a d14 or d20 recipe repeat SFT + RL from one pretraining run, so ± leaves out pretraining variance.
- Results on Kuma: `~/wt/<commit>/results/`. Round 5: `dbaa130120`, `c962eb925c`; round 6: `c962eb925c`; round 7: `3c478c2a46`.
  Logs: `~/cs433-llm/logs/<name>-<jobid>.out`. Submissions: `kuma-results/submissions.tsv` (laptop only, git-ignored).
- /scratch refused checkpoint writes twice on 2026-12-02 (~15:40, ~20:45) and killed 5 jobs; cause unknown, fine since.
  `/scratch/debierre/nanochat` is 493G; nothing has been cleaned up. Files older than 30 days are deleted.
- RL cannot resume; it saves every 100 steps. Pretraining resumes with `RESUME=<step>`.
- New data source: submit `runs/prep_data.sh` first and the other jobs with `--after <prep job>` (parallel builds clash).
- If Kuma cannot reach GitHub, run `sbatch` from an existing `~/wt/<commit>` with the variables in the environment
  (`RUNNER=...`, `WANDB_MODE=offline`) and add the line to `submissions.tsv` by hand. The EPFL VPN is needed and drops often.
- zsh does not split `$VAR`: pass `VAR=VAL` arguments to `kuma-submit` one by one.

## Rules to remember

Catalog data only; pretraining datasets only in pretraining, post-training datasets only in SFT; no generated data;
RL problems fixed. Nothing merged to main; shared runs in `/work/cs-433/ghost-summoners` (`tools/kuma-share`),
only on request; `tools/kuma-runs --write` also copies there. `nanochat/rl.py` and `scripts/chat_rl.py` must not change; validation is for selection, never training.
Kuma only pulls (read-only deploy key): no personal GitHub credentials or agent forwarding there.
