# Teach the Math, Then Teach to the Test

CS-433 Project 2, team `ghost-summoners`: Anatole Debierre, Grégoire Fischer, Yirong Qian. The report is in [`report/report.pdf`](report/report.pdf).

We train a 14-layer language model from scratch with 78% of the 3·10¹⁸ FLOPs budget. Its fine-tuning teaches it to solve problems in Python first, then the test's calculator format in a short last stage. On the validation suite:

| | Score | mbpp_easy | python_math | arithmetic | gsm8k_easy | Budget |
|---|---|---|---|---|---|---|
| Course baseline | 8.0 | 1.1% | 26.5% | 1.0% | 3.4% | 35% |
| Our recipe, mean of 3 runs | 47.8 | 14.7% | 69.5% | 64.8% | 42.2% | 78% |
| Submitted model | 49.9 | 16.5% | 70.0% | 75.0% | 38.1% | 78% |

Runs of the same recipe end a few points apart (46.2 to 49.9), because training on GPUs is not deterministic. We submit the better of the two runs that share one pretrained model, so its score is optimistic (report, Appendix A).

On the validation suite, the two runs of the recipe on the shared pretrained model get 86% of mbpp_easy, 59% of gsm8k_easy, 30% of arithmetic and 30% of python_math wrong, and the wrong answers look as complete as the right ones. Do not use the model to teach or to check homework.

## Rebuild the model

Needs Linux, Python 3.10, one NVIDIA GPU with 45 GB or more (CUDA 12.8 driver) and about 40 GB of disk. On one L40S the whole run, data included, takes about 7 h. With several GPUs on one node, set `NPROC`; each GPU still needs the same memory unless you lower `DBS` (same FLOPs). The script installs [uv](https://docs.astral.sh/uv/) if needed, then the pinned dependencies from `uv.lock` (torch 2.9.1); `requirements.txt` lists the same versions for pip. The Flash Attention 3 kernel is downloaded from the Hugging Face Hub on first use; without it, the code falls back to PyTorch's attention.

From the repository root:

```bash
bash runs/experiment.sh                                          # data, tokenizer, pretraining, SFT, RL, packaging, evaluation
NPROC=4 bash runs/experiment.sh                                  # the same on 4 GPUs
NANOCHAT_BASE_DIR=/scratch/me/nanochat bash runs/experiment.sh   # data and checkpoints elsewhere than ~/.cache/nanochat
```

It writes the package to `submission/` and its score to `results/final.json`. The recipe is at the top of the script and can be overridden from the environment. Our own run of it, from an empty directory, scored 46.2.

## The submitted model

The submitted model is the second run of the recipe on our shared pretrained model (tag `d14-333-s3000-r2-pyfirstmmb-st2-r1` in `experiments/RUNS.md`). It was trained with the experiment runners (`runs/pt_proxy.sh`, then `runs/sft_proxy.sh`) with the same settings as `runs/experiment.sh`, except that its pretraining ran the whole schedule and the SFT started from the checkpoint at update 3,000, where `runs/experiment.sh` stops. It was packaged with `runs/experiment.sh`'s packaging step.

The package is 1.1 GB, over GitHub's file size limit: download it from [huggingface.co/dbr/cs433-teach-the-math](https://huggingface.co/dbr/cs433-teach-the-math) (`hf download dbr/cs433-teach-the-math --local-dir submission`; `policy/model_000419.pt` has sha256 `e3460d92d8ff8a06fb87fba81c0e0fe7b6f393910aac61db78323e35083a22ce`). It holds the weights and tokenizer (`policy/`), `submission.json`, the data card and manifest, and the runner that rebuilds the model (`experiment.sh`). To score it, set up the environment (`uv sync --extra gpu`, then `source .venv/bin/activate`; section 2 of [`COURSE_README.md`](COURSE_README.md)) and run `python -m scripts.evaluate --submission <folder>`.

## Where things are

| Path | What |
|---|---|
| `runs/experiment.sh` | rebuilds and packages the submitted model |
| `configs/data/submission.json`, `configs/data_card.json` | its data sources, and how each one is used |
| `my_filters.py` | our data filters (rules only) |
| `report/` | the report. `uv run --no-project --with matplotlib python report/figures.py` redraws its figures from `scores.csv` and `reward.csv`; `cd report && latexmk -pdf report.tex` builds the PDF |
| `experiments/` | one note per round of experiments, with the rules written before the results. Start with `STATUS.md`; `TREE.md` lists every scored model, `RUNS.md` the settings of every run. The `r*-submit.sh` scripts record how a round was submitted on the cluster and only run there |
| `runs/pt_proxy.sh`, `runs/sft_proxy.sh`, `runs/prep_data.sh` | the runners of the experiments: pretraining, then SFT and RL variants, and the data builds |
| `configs/data/*.json`, `configs/mixtures/` | the data and pretraining mixtures of the experiments |
| `scripts/probe.py`, `scripts/dump_completions.py`, `runs/probe.sh`, `runs/dump.sh`, `tools/*.py` | our error analysis |
| `scripts/average_checkpoints.py` | checkpoint averaging (tried, not kept) |
| `experiments/sft-d4-probe.md`, `analysis/` | an early SFT mixture test on a 4-layer model, with its analysis scripts |
| `KUMA.md`, `runs/kuma.sbatch`, `tools/kuma-*` | running on the EPFL Kuma cluster |
| `COURSE_README.md` | the course's documentation of the starter code, which the code's comments call the README |

What we changed in the course code, all off by default except the pinned kernel:

- `nanochat/flash_attention.py`: the Flash Attention 3 kernel is pinned to one version; `NANOCHAT_ATTN=sdpa` forces PyTorch's attention.
- `scripts/base_train.py`: `--stop-at-step` ends pretraining before the end of its schedule; `--doc-windows` splits long documents (with `nanochat/dataloader.py`); `--val-sources` logs a validation loss per data source.
- `scripts/chat_sft.py`: `--weight-decay`, `--data-seed` (the order of the rows, with `tasks/common.py` and `tasks/registry.py`) and `--prompt-loss-weight`.
- `nanochat/common.py`: `NANOCHAT_SEED` changes the weight initialization.
- New scripts: `scripts/probe.py`, `scripts/dump_completions.py`, `scripts/average_checkpoints.py`.

The files that the course asks not to modify (section 7 of [`COURSE_README.md`](COURSE_README.md)) are unchanged.
