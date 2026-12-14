# Status

Updated 2026-12-14. **Start here**. No job is running. Scores ×100 on `data/val`, official evaluator; subsets
always in the order mbpp_easy / python_math / arithmetic / gsm8k_easy (%). "2 runs" = the same recipe repeated (GPU nondeterminism only).

## Where we are

- **Current model: H4, 48.59 ± 1.85** (47.28, 49.89), 14.3 / 69.5 / 69.8 / 40.8, 78.0% of B.
  Tags `d14-333-s3000-pyfirstmmb-st2-r1` and `d14-333-s3000-r2-pyfirstmmb-st2-r1`.
- **Decided 2026-12-12, evening:** submit H4. Earlier the same day G was preferred for simplicity: G = H4 without MetaMath's backward
  questions, 46.41 ± 1.79 (45.14, 47.67), 8.8 / 77.8 / 62.0 / 37.1, 77.1% of B. Never call 46.41 the best score.
- **What to know about H4:** its lead over G (2.18) is the size of the run-to-run spread; the backward questions missed their own check; its
  second run was an exception to the rules (`r9-explore.md`).
- **Round 12 is read; the recipe does not change** (`r12-simplify.md`, Results). `hlite` 29.57 and `hmin` 3.70: H4's SFT stays.
  `gcopies` 45.31, a tie with G: the report drops "the copies hurt". `d14-mix` with H4's SFT 41.09 ± 0.29: `d14-333` step 3000 stays.
- **Rebuild (job 5286437):** trained and packaged; its package scores 46.20 (15.4 / 69.5 / 55.0 / 44.9), job 5311241 (see "Hand-in", 3).
- **Report due Dec 17, 16:00.** Recipe frozen on 2026-12-13.
- **Round 13 is read; the recipe stays** (`r13-plain-schedule.md`): `d14-3k`, a 3000-step schedule run to its end, with H4's SFT
  scores 38.17 ± 1.86, 12.1 / 70.2 / 27.5 / 42.9. Same length as H4's pretraining, 10.4 lower: the length is not what costs the
  points, finishing the decay is (or the tuning of our post-training on `d14-333`, not separated).
- **Round 14 is read; the order matters** (`r14-stage-order.md`): H4 with its SFT stages swapped scores 37.81 ± 1.81,
  17.6 / 75.2 / 13.5 / 44.9, 10.8 below H4. Arithmetic collapses; the three other subsets gain 3 to 6 points. In the report
  (abstract, step 2, conclusion) as support for the title.

| H4, stage | What | % of B |
|---|---|---|
| Pretraining | 14 layers × 896, ⅓ web / math / code, stopped at step 3000 of a 4666-step schedule | 59.7 |
| SFT stage 1, Python | `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1`, LR 0.8, batch 512 | 16.7 |
| SFT stage 2, calculator | `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05`, LR 0.3, batch 128, unembedding LR 0.008 | 0.5 |
| RL | 1e7 math + 1e7 code tokens | 1.0 |

## Hand-in (Dec 17, 16:00)

1. The recipe does not change (round 12): the rebuild (job 5286437) stays valid.
2. `runs/experiment.sh` rebuilds H4 from scratch and packages it (`configs/data/submission.json`, `configs/data_card.json`). Run end to end at
   tiny scale on a laptop (2 layers, stand-in data, smoke-test tokenizer): all stages, packaging, `check_flops` and `evaluate --submission` pass.
   Not covered: the real data builds, the fixed tokenizer, CUDA, several GPUs.
   Its training commands were compared with those of the original runs (5133433, 5250021): same settings everywhere, except the early stop;
   the source specs are the same too.
   - It skips `--val-sources`, which only logs: no need for `best.json`.
3. Full run on a fresh directory: **submitted 2026-12-12 19:17, job 5286437** (`rebuild`, commit 591954f, 16 h limit,
   `NANOCHAT_BASE_DIR=/scratch/debierre/nanochat_submission`). Its `submission/` is in
   `~/wt/591954f3e3/` on Kuma.
   Compare the data fingerprints with the manifests in `/scratch/debierre/nanochat/data`.
   **Ended 2026-12-13 09:45, exit 1.** Pretraining, both SFT stages and RL ran (422 RL steps, 78.00% of B, within budget) and
   `submission/` was written (policy step 422, 1.1 GB model). The 14 data manifests match the originals except `built_at`
   (same `content_sha256`). Then `scripts.check_flops` failed: on a GPU node `nanochat/flash_attention.py` loads FA3, whose kernel
   has no CPU version, and the check runs on CPU. With `NANOCHAT_ATTN=sdpa` it passes at depth 14 (train 0.00%, prefill −1.87%,
   decode 0.00%; run on the login node). Not done: the evaluation of the package (`results/final.json`), about 2 min on a GPU.
   Fix in `runs/experiment.sh`: `NANOCHAT_ATTN=sdpa python -m scripts.check_flops ...` (commit 51aa8ed); the copy in
   `submission/experiment.sh` was replaced with it. Evaluation of the package: job 5311241 (`rebuild-eval`, 14:34).
   **Package score: 46.20** (mbpp_easy 15.4%, python_math 69.5%, arithmetic 55.0%, gsm8k_easy 44.9%), 78.00% of B, in
   `~/cs433-llm/results/5311241/final.json`. Below H4's two runs (47.28, 49.89), mostly in arithmetic (55.0 against 69.8);
   the three runs of the recipe: 47.79 ± 1.90.
4. **Decided 2026-12-14: hand in H4's second run** (`rl:d14-333-s3000-r2-pyfirstmmb-st2-r1`, policy step 419, job 5263076).
   Packaged and evaluated by job 5323630 in `~/wt/591954f3e3/submission-run2/` on Kuma, with the runner of commit 51aa8ed:
   **49.89** (16.5 / 70.0 / 75.0 / 38.1), 78.00% of B, within budget; `check_flops` OK (train 0.00%, prefill −1.87%, decode
   0.00%); no data warnings. The rebuild's package (`submission/`, 46.20) stays as the runner's own result. The report
   (Appendix A) says the submitted run is the better of two on the validation suite.
5. Report: `report/report.tex` (main text 4 pages; one red `\pending` left, the authors' Use of AI tools in Appendix H), and the link to the final
   commit. Framed around two levers (the handout asks for "one or two levers in depth"): the pretrained model (step 1), then the SFT
   (step 2, a large SFT in two stages; step 3, MetaMath). RL sits in the setting (optional, fixed code; 10M + 10M in every run). The
   methodology doc was restructured this way on 2026-12-13 after a cold review. The caveats (step 1 changes size, text and stopping
   point together; the round 11 rule not followed; H4's second run an exception; the stopping point chosen during step 2; dozens of
   pipelines on one validation set) are in Section VIII and Appendix D.
6. The package (1.1 GB, over GitHub's 100 MB limit) is on Hugging Face, `dbr/cs433-teach-the-math` (public, uploaded 2026-12-14), linked
   in `README.md`. Open: the GitHub repo is private, so graders cannot open the commit link yet.

## The path

Every step starts from the model of the step before, on `d14-333` step 3000 from step 1 on, with RL 1e7 + 1e7. Last two columns: the same
post-training on V0's own pretrained model (round 11), the check that the larger model is worth it.

| Step | Score | Subsets | % of B | Runs | On `v0` | % of B |
|---|---|---|---|---|---|---|
| V0, course baseline | 8.00 | 1.1 / 26.5 / 1.0 / 3.4 | 35.2 | 1 | 8.00 | 35.2 |
| 1. 14 layers, ⅓ web / math / code (V0's SFT, no RL) | 13.92 | 4.4 / 40.5 / 4.0 / 6.8 | 61.4 | 1 | – | – |
| 2. RL 1e7 + 1e7 | 20.64 | 7.7 / 46.0 / 10.5 / 18.4 | 62.5 | 1 | 14.65 ± 2.10 | 36.0 |
| 3. Large SFT, one stage (`x1400m2`) | 31.80 ± 3.08 | 5.5 / 71.0 / 24.5 / 26.2 | 76.3 | 2 | 28.01 ± 0.84 | 45.3 |
| 4. Two stages, Python first (F) | 41.36 ± 0.66 | 11.5 / 71.5 / 46.0 / 36.4 | 76.1 | 2 | 36.46 ± 1.53 | 45.2 |
| 5. MetaMath without GSM8K copies (H4) | **48.59 ± 1.85** | 14.3 / 69.5 / 69.8 / 40.8 | 78.0 | 2 | not run | |
| 5 without the backward questions (G) | 46.41 ± 1.79 | 8.8 / 77.8 / 62.0 / 37.1 | 77.1 | 2 | 40.87 ± 3.58 | 45.8 |

- The larger model leads by 5.92, 5.99, 3.79, 4.90 and 5.54. Subsets on `v0`: `TREE.md`.
- Other pretrained models with G's SFT: `d14-web` (web only, full schedule) 39.70 ± 2.58, 9.9 / 76.2 / 27.8 / 44.9, 92.2% of B; `d16-w8` 36.39 (1 run), 88.9%.
- Step 3 uses Magicoder ×2 and step 4 replaces one pass by SmolTalk-Python. On `v0`, the math reward falls at the end of RL in step 3 (0.36 and
  0.30); the step stands without RL too (26.25 against 8.78).
- Why 22% of B is left: 1000 more pretraining steps cost 20% and add about a point, RL 3e7 lowers the score once MetaMath is in the SFT, and four
  recipes at 89 to 96% scored 36 to 40. `d14-mix` (93.1%), the last try, scored 41.09 ± 0.29.

## What we know

| Finding | Evidence |
|---|---|
| The skill is there in Python, not in the calculator format | best one-stage model, same questions: arithmetic 92.5 in Python, 43.5 with the calculator; gsm8k_easy 64.6 and 32.0 (`scripts/probe.py`) |
| Python first, then ~100 calculator steps, beats one mixed SFT | same sources: 38.95 ± 0.36 against 31.80 ± 3.08 |
| The calculator stage has to come last | H4 with the stages swapped: 37.81 ± 1.81 against 48.59 ± 1.85; arithmetic 13.5 against 69.8 (round 14) |
| Stopping mid-decay beats finishing the schedule, after post-training | H4's SFT on `d14-3k` (3000 steps, to the end) 38.17 ± 1.86, on `d14-mix` (3759) 41.09 ± 0.29, on `d14-333` step 3000 of 4666 48.59 (round 13) |
| More solved problems is the largest SFT lever, mostly after RL | TinyGSM 100K → 700K: +2.3 before RL, +10.7 after (RL 3e7) |
| MetaMath helps; its GSM8K copies make no clear difference | F 41.36 → G 46.41 → H4 48.59. G with the copies left in (`gcopies`): 45.31 ± 0.17, a tie. The earlier 28.47 came with another SFT mix |
| RL 1e7, not 3e7 | G with 3e7: 23.04, math reward 0.72 → 0.02. H4 with 3e7: 44.67 against 47.28, lowest bin 0.014. Earlier SFTs gained 2 to 6 from 3e7. Every 3e7 run of the core study dipped. 1e7 is safer, not safe: the reward also fell in both step 3 runs on `v0` (0.30, 0.36) and in two arms of round 8 |
| RL needs code tokens | math only: mbpp 0.4% (d8) |
| Mixed pretraining data: open | wins with V0's SFT (d8 5.35 → 9.39, d12 8.00 → 11.98) and at 14 layers with G (46.41 against 39.70, not the same length); loses at d12 with F (32.45 against 36.46). `d14-mix` ran with H4's SFT (41.09), `d14-web` with G's (39.70): not a clean comparison |
| The mix is not really ⅓ each | the loader drops the tails of long documents: trained on ~56 / 34 / 10 web / math / code. Fix (`--doc-windows 8`) gave nothing at d8 |
| Extra pretraining is worth little after SFT | steps 1000 / 2000 / 3000: 29.84 / 31.19 / 31.80, for 20% of B each |
| Scale helps on mixed data, not on web only | mixed, F on d12 → d14: 32.45 → 41.36. Web only, G's SFT on d12 → d14: 40.87 → 39.70. d16 on fewer tokens 36.39, d20 at equal FLOPs 35.99: no |
| Chat data stops the model from calling the calculator | no call on 78–90% of arithmetic with SmolTalk, 1–30% without |
| Noise | two runs of one recipe: sd 0.4 to 6.1 points. mbpp ±4 per run |

Leaving one part out of F (41.36): SFT −20.72 (1 run), larger model −8.91, RL −7.79, two stages −7.15, whole pretraining change −4.90,
SmolTalk-Python −2.41 (against a second Magicoder pass). Never left out: Magicoder, stage 2's short GSM8K and TinyGSM (`core-recipe.md`).

**Where G fails** (`r9-explore.md`; H4 has no such breakdown, only 23 and 18 of 46 inverse questions right against 18 and 22 for G): gsm8k_easy, wrong plan on 35%; inverse questions ("had some… at first?"), about 40% right against 87%
for the rest of python_math; negative answers, 0 or 1 of 25 (the sign is dropped); mbpp, lost in stage 2 (15 → 8).

**Tried and dropped:** MetaMath ×6, Python data in stage 2, SFT batch 128, inverse TinyGSM ×5, Magicoder ×3, d16, d20,
code filter, whole documents, math-heavy RL, RL 6e6, picking RL checkpoints, a `//` filter (a band-aid).

## Docs

| Doc | Holds |
|---|---|
| `STATUS.md` | this page: the only one that says what is current |
| `r14-stage-order.md`, `r14-submit.sh` | the order of the two SFT stages (round 14) |
| `r13-plain-schedule.md`, `r13-submit.sh` | a 3000-step schedule run to its end (round 13) |
| `r12-simplify.md`, `r12-submit.sh` | simpler versions of H4, `d14-mix` (round 12) |
| `TREE.md` | scored models under their parent (only copy of the tree; some 8-layer variants are only in their round doc) |
| `RUNS.md` | tag → config, generated from the checkpoints |
| `r11-scale-last.md` | the same steps on V0's pretrained model, and `d14-web` |
| `core-recipe.md` | leave-one-out study |
| `r9-explore.md`, `r8-breadth.md` | steps 4 and 5: F, G, G's errors, H4 |
| `r7-plan.md`, `r5-capacity.md` | step 3, pretraining length, depth |
| `best-model.md`, `failure-modes.md`, `post-sft-scout.md`, `pt-p1-mix.md` | steps 1 and 2 on the 8-layer proxy: data mix, first SFT and RL tests |
| `sft-d4-probe.md` (from `main`) | an early SFT mixture test on a 4-layer model |

The report's steps against "The path": its step 1 is step 1, its step 2 (a large SFT in two stages) steps 3 and 4, its step 3
(MetaMath) step 5; RL (step 2) is in its setting. Rounds 1 to 4 are in `best-model.md`, round 6 in `r5-capacity.md`; there was no
round 10 (the core study, `core-recipe.md`, came between rounds 9 and 11). The older round docs are the evidence behind the report. Their "best recipe" and "next" sections describe their own date, and labels
such as H1 to H5 are reused from one round to the next.

### Keeping the docs up to date

- **Submitting:** round doc first (design, rules, then job ids), then this page.
- **Finished:** scores from `results/*.json`, never from `*.full.jsonl`, always with the four subsets, % of B and the number of runs. Round
  doc, `TREE.md`, this page, then `RUNS.md` (paste the output of `tools/kuma-runs`; `--write` also copies to the team folder).

## Working notes

- Results on Kuma: `~/wt/<commit>/results/`; rounds 11 to 14 and the core study are in `f21a9e9ded`. Logs: `~/cs433-llm/logs/<name>-<jobid>.out`.
- Submissions: `kuma-results/submissions.tsv` (git-ignored). The laptop's copy is the complete one; the home Mac's stops at 2026-12-10.
- `tools/kuma-submit` refuses uncommitted changes and pushes the branch. Rounds 11 to 14 used scripts that submit from the existing
  worktree `~/wt/f21a9e9ded` instead (`r12-submit.sh` to `r14-submit.sh`).
- /scratch deletes files older than 30 days: `v0` from Dec 28, `d14-333` from Dec 30, G's and H4's SFT and RL checkpoints from about Jan 7. The team folder
  has `v0` and only the last step (4666) of `d14-333`: **step 3000, which H4 starts from, is only on /scratch.**
- SFT from a base at the end of its schedule needs `--weight-decay 0.053`, the value `d14-333` has at step 3000.
- RL cannot resume; it saves every 100 steps. Pretraining resumes with `RESUME=<step>`.
- New data source: submit `runs/prep_data.sh` first and the other jobs with `--after <prep job>` (parallel builds clash).
- Diagnosis from `*.full.jsonl`: `tools/math_diagnosis.py`, `tools/code_diagnosis.py`, `tools/dump_summary.py` (repo root, `.venv/bin/python`).

## Rules

- B = 3e18 FLOPs for the submitted lineage. Catalog data only; pretraining datasets only in pretraining, post-training datasets only in SFT; no
  generated data; RL problems fixed. Validation is for selection, never training.
- Not modified: `nanochat/rl.py`, `scripts/chat_rl.py`, and the evaluation, engine, execution and compute code.
- Merges to main only on request. Shared runs in `/work/cs-433/ghost-summoners` (`tools/kuma-share`) only on request.
- Kuma only pulls pushed commits (read-only deploy key): no personal GitHub credentials or agent forwarding there.
