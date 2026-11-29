# Post-training scout on the d8 proxy (SFT, RL)

Owner: pretraining (scouting for SFT/RL). Status: **running.**

## Setup

- Bases: P1-d (.33/.33/.33) at seeds 42/1/2 (`p1d-333`, `p1d-333-s1`, `p1d-333-s2`), reused, no pretraining.
- Runner: `runs/sft_proxy.sh` (one variant per job, looped over the 3 bases; paired comparison vs the same base).
- Data: `configs/data/post_sft.json` = `pt_mix.json` + `tinygsm_l` (100k), `metamathqa` (100k, GSM subset), `magicoder` (37.8k). Prep job 5121753.
- Fixed: batch 512 seqs × 1024, one pass over the mixture, init-lr-frac 0.8 unless stated, eval `scripts.evaluate` on `data/val`.
- Reference: the SFT done inside the P1 jobs (V0 recipe `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`): 9.62 / 10.17 / 8.39.
- Only GSM8K carries calculator tool calls; metamathqa has none (`The answer is:` format, extracted by the eval).

## Variants

| Variant | Job | SFT mixture | LR frac |
|---|---|---|---|
| ref | 5121754 | gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 | 0.8 |
| gsm12 | 5121755 | gsm8k:12,mbpp:8,tinygsm:1,smoltalk:1 | 0.8 |
| mm | 5121756 | ref + metamathqa:0.5 | 0.8 |
| code | 5121757 | gsm8k:4,mbpp:16,tinygsm_l:1,magicoder:1,smoltalk:1 | 0.8 |
| nochat | 5121758 | gsm8k:4,mbpp:8,tinygsm:1 | 0.8 |
| x2 | 5121759 | gsm8k:8,mbpp:16,tinygsm:2,smoltalk:2 | 0.8 |
| lr04 | 5121760 | ref | 0.4 |
| lr16 | 5121761 | ref | 1.6 |

## Results

TBD

## Reproduce

```bash
tools/kuma-submit --runner runs/prep_data.sh --time 03:00:00 --name prep-postsft DATA_CONFIG=configs/data/post_sft.json RL=1
tools/kuma-submit --runner runs/sft_proxy.sh --time 01:30:00 --after <prep> VARIANT=gsm12 SFT_MIX=gsm8k:12,mbpp:8,tinygsm:1,smoltalk:1
```
