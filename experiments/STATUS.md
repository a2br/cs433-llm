# Status (branch `best-model`, not merged)

Updated 2026-12-08. Tag → config: `RUNS.md`. Scores ×100 on `data/val`; subsets: mbpp_easy / python_math / arithmetic / gsm8k_easy (%).

## Keeping the docs up to date

| Doc | Holds |
|---|---|
| `STATUS.md` | current best, findings, hypotheses, running jobs, next steps |
| `TREE.md` | every scored model under its parent (only copy of the tree) |
| `RUNS.md` | tag → config; tables generated from the checkpoints |
| `r<N>-*.md` | one per round: design, jobs, results, conclusions (latest: `r8-breadth.md`) |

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

- Best confirmed on 2 seeds: `d14-333` step 4000 + `x700m2` SFT + RL 3e7/3e7: **37.22 ± 2.23** (38.79, 35.64), 11.0 / 69.8 / 41.3 / 26.9, 91.7% of B.
- Best single run before round 8: `d14-333` **step 3000** + `x1400m2` SFT (TinyGSM 700K ×2 epochs, Magicoder ×2) + same RL: **41.54** (1 seed),
  13.2 / 76.5 / 44.5 / 32.0, **78.3% of B**. Not replicated.
- Round 8, best single run so far (G): step 3000 + SFT on Python data and MetaMath without GSM8K questions + short calculator stage + RL **1e7/1e7**:
  **45.14** (1 seed), 5.5 / 75.5 / 63.5 / 36.1, **77.1% of B**. Second seed running.
- Same without MetaMath (F): 40.89 with RL 1e7/1e7 (14.3 / 70.5 / 47.5 / 31.3, 76.1% of B), 42.88 with RL 3e7/3e7 (14.3 / 65.5 / 62.5 / 29.3, 78.2%), 1 seed.
  `x1400m2` with RL 1e7/1e7: 33.97.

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
| Python-only SFT, then a short calculator stage, beats one mixed SFT | F 33.92 → 40.89 with RL 1e7/1e7, reference 27.84 → 33.97 (1 seed each): the lead is there before RL, RL adds about the same (+7.0, +6.1) |
| MetaMath helps the math subsets, if the GSM8K copies are removed | with copies (B): 38.08 after SFT, 28.47 after RL; without, on the F recipe (G): 41.72 → 45.14 (1 seed each; B and G also differ in the rest of the SFT) |
| The loader dropped the tail of long documents | ⅓ code was really ~10%; fixed with `--doc-windows 8`, no clear gain at d8 (15.04 vs 14.71 ± 1.38) |
| Noise | full pipeline, sd over 2 seeds: 0.5 (ncsh), 1.2 (x700), 2.2 (x700m2), 5.0 (d20); SFT alone ±2, mbpp ±4 per seed |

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

Running: round 8, breadth (`r8-breadth.md`). None of the items below is launched or decided.

| Job | Name | Tests |
|---|---|---|
| 5236082 | f-pyfirst-r2 | F again, second seed (RL 1e7/1e7) |
| 5236083 | g-mmnew-r2 | G again, second seed (RL 1e7/1e7) |
| 5236114 | g-long | G with the full RL (3e7/3e7), against 45.14 |

1. Replicate `x1400m2` (41.54, 1 seed) with 2 more post-training seeds, ~5 h each. Command (change the seed and `-r2` / `-r3`):

   ```bash
   tools/kuma-submit --runner runs/sft_proxy.sh --time 06:00:00 --name x1400m2-r2 DATA_CONFIG=configs/data/best.json RL_MATH_TOKENS=3e7 RL_CODE_TOKENS=3e7 BASES=d14-333 BASE_STEP=3000 TAG_SUFFIX=-s3000-r2 NANOCHAT_SEED=1 VARIANT=x1400m2 SFT_MIX=gsm8k:6,gsm8k_short:12,mbpp:16,tinygsm_xl:2,magicoder:2
   ```
2. Separate its two changes (step 3000 vs TinyGSM ×2 epochs), and use the ~22% of B it leaves.
3. Open ideas, untested: a pretraining run planned for its real length (steps 3000 and 4000 are mid-warmdown); a tiny low-LR SFT
   after RL to repair the calculator format (`chat_sft` cannot load RL checkpoints today; check the README rules first).
4. Freeze the recipe ~Dec 8–9, rerun the full pipeline with another seed, `make_submission` (README §9; not started), report due Dec 17.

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
