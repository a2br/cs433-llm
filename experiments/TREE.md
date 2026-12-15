# Model lineage

Updated 2026-12-14, round 14 (`r14-stage-order.md`). Update with every scored run; this is the only copy of the tree.

Each child starts from its parent's weights (d8, d14, d20 are separate pretraining runs). Scores ×100 on `data/val`, official
evaluator unless marked †(completion dump); subsets: mbpp / python_math / arithmetic / gsm8k (%). `a → b` = after SFT → after RL.
★ current model (H4) · ✗ rejected · core = F, simplest recipe in the 40s · n = runs. Tags and configs: `RUNS.md`.

```
v0 · d12 × 768, web only, 2520 steps (course baseline)
├─ V0 SFT, no RL = V0 baseline · 35% of B                              8.00          1.1 / 26.5 /  1.0 /  3.4
│  └─ same SFT rerun, RL 1e7 · 36.0% of B (n=2)                        8.78 → 14.65 ± 2.10    0.5 / 29.2 / 18.2 / 10.5
├─ x1400m2 SFT (weight decay 0.053), RL 1e7 · 45.3% of B (n=2)         26.25 → 28.01 ± 0.84   1.1 / 67.2 / 26.0 / 17.7
│  └─ RL 3e7 (first run) · 46.7% of B                                  25.49 → 32.67          3.3 / 68.0 / 31.5 / 27.9
├─ pyfirst SFT (weight decay 0.053), calculator stage, RL 1e7 · 45.2% of B (n=2)   20.47 → 31.43 → 36.46 ± 1.53   11.0 / 64.8 / 40.5 / 29.6
└─ pyfirstmm SFT (weight decay 0.053), calculator stage, RL 1e7 · 45.8% of B (n=2)   33.07 → 40.87 ± 3.58 (stage 2 → RL)   6.0 / 69.5 / 48.5 / 39.5

d12-333 · v0 with ⅓ web/math/code instead of web only
├─ V0 SFT · 35% of B                                                   11.98          1.1 / 31.5 /  8.5 /  6.8
├─ x1400m2 SFT (weight decay 0.053), RL 3e7 · 46.7% of B               27.06 → 32.16          7.7 / 69.0 / 22.0 / 29.9
└─ pyfirst SFT (weight decay 0.053), calculator stage, RL 1e7 · 45.2% of B (n=2)   22.32 → 28.32 → 32.45 ± 0.64    9.3 / 73.5 / 19.8 / 27.2

d8 proxies (~8% of B, V0 SFT unless noted)
├─ web only ✗                                                          5.35
├─ web/math/code 50/30/20                                              7.67
├─ web/math/code 35/35/30                                              9.47
├─ ⅓ web/math/code + code filter ✗                                     8.16 / 4.68
├─ ⅓ web/math/code ✓ (n=3)                                             9.39 ± 0.91
│  ├─ codegsm SFT                                                      11.51 → 13.35 (RL 1e7) · 17.47 (RL 3e7)
│  ├─ cgnm SFT (SmolTalk without math)                                 12.12 → 16.87 ± 1.16   3.7 / 37.0 / 17.5 /  9.3
│  │  └─ variants: math-only RL 15.50 ✗ · cgst 16.53 ✗ · cgsh 17.12
│  ├─ no SmolTalk, SFT only (c1 = ncsh)                                c1 14.71 · c2 14.77 · c3 15.57 · c4 13.92
│  └─ same data, whole documents (`--doc-windows 8`), c1 SFT only (n=2) ✗   15.04 ± 2.07   2.7 / 35.0 / 15.2 /  7.1
└─ same data and FLOPs, other shapes, ncsh SFT (n=3)
   ├─ d12 × 448 ✓                                                      16.98 ± 1.43   1.1 / 38.7 / 20.0 /  8.2
   └─ d16 × 384                                                        15.39 ± 1.68   0.7 / 40.0 / 15.2 /  5.7

d14-333 · d14 × 896, ⅓ web/math/code, 4666 steps
├─ step 4666 (end)
│  ├─ V0 SFT                                                           13.93
│  ├─ cgnm SFT                                                         21.79 → 25.15
│  ├─ nc SFT (no SmolTalk) ✗                                           18.35 → 24.41
│  └─ ncsh SFT (+ short GSM8K) · 98.5% of B (n=2)                      22.16, 24.01 → 28.47 ± 0.52   8.8 / 54.5 / 29.5 / 21.1
│     └─ RL 4e7 math / 2e7 code ✗                                      25.41          2.2 / 48.5 / 28.5 / 22.4
├─ step 4000
│  ├─ ncsh SFT (TinyGSM 100K)                                          24.32 → 24.90          3.3 / 56.5 / 25.5 / 14.3
│  │  └─ longer RL, step 2100 (5e7 + 5e7)                              28.19†         9.9 / 52.0 / 32.5 / 18.4
│  ├─ x350 SFT (TinyGSM 350K)                                          26.64 → 28.45          7.7 / 65.0 / 20.0 / 21.1
│  ├─ x700 SFT (TinyGSM 700K) (n=2)                                    26.90, 26.42 → 35.56 ± 1.22   3.8 / 65.0 / 44.5 / 28.9
│  ├─ x700m2 SFT (+ Magicoder ×2) · 91.7% of B (n=2)                   30.92, 28.54 → 37.22 ± 2.23  11.0 / 69.8 / 41.3 / 26.9
│  ├─ x700m3 SFT (+ Magicoder ×3)                                      26.73 → 37.38          8.8 / 74.5 / 39.0 / 27.2
│  └─ x700m2inv SFT (+ inverse TinyGSM ×5) ✗                           27.72 → 29.16          3.3 / 61.5 / 26.0 / 25.9
├─ step 3000
│  ├─ V0 SFT · 61.4% of B                                              13.92          4.4 / 40.5 /  4.0 /  6.8
│  │  ├─ RL 3e7 · 64.7% of B                                           25.07          2.2 / 46.0 / 31.0 / 21.1
│  │  └─ RL 1e7 · 62.5% of B                                           20.64          7.7 / 46.0 / 10.5 / 18.4
│  ├─ ref1400 SFT (V0 SFT with TinyGSM 700K × 2 for TinyGSM and SmolTalk) · 76.2% of B (n=2) ✗   27.69 → 35.16 ± 0.91    0.0 / 67.5 / 28.2 / 44.9
│  ├─ x1400m2 SFT (TinyGSM 700K × 2 epochs, Magicoder ×2) · 78.3% of B (n=2)   27.56 → 37.90 ± 5.15 (best 41.54)   10.4 / 73.8 / 35.8 / 31.6
│  │  ├─ RL 1e7 (round 8 reference) (n=2)                              31.80 ± 3.08   5.5 / 71.0 / 24.5 / 26.2
│  │  └─ RL 6e6 ✗                                                      34.30          9.9 / 75.5 / 20.5 / 31.3
│  ├─ x1400m2b128 SFT (batch 128), RL 1e7 ✗                            29.58 → 29.22          0.0 / 77.0 / 21.5 / 18.4
│  ├─ x1400m2mm SFT (+ MetaMath), then calculator stage, RL 1e7 ✗      32.03 → 38.08 → 28.47  2.2 / 71.0 / 15.5 / 25.2
│  ├─ pyfirst SFT (Python only), then calculator stage, RL 1e7 · 76.1% of B (n=2) · core   23.04 → 33.57 → 41.36 ± 0.66  11.5 / 71.5 / 46.0 / 36.4
│  │  └─ RL 3e7 (first seed) · 78.2% of B                              42.88         14.3 / 65.5 / 62.5 / 29.3
│  ├─ pyfirstm2 SFT (Magicoder ×2 for SmolTalk-Python), calculator stage, RL 1e7 · 76.4% of B (n=2) ✗   21.76 → 32.50 → 38.95 ± 0.36   6.6 / 71.2 / 48.0 / 29.9
│  ├─ pyfirstmm SFT (+ MetaMath without GSM8K), calculator stage, RL 1e7 · 77.1% of B (n=2) · G   32.56 → 41.44 → 46.41 ± 1.79 (best 47.67)   8.8 / 77.8 / 62.0 / 37.1
│  │  ├─ RL 3e7 (first seed) ✗                                         23.04         11.0 / 60.5 / 12.5 /  8.2
│  │  ├─ stage 2 + Magicoder, SmolTalk-Python (st2c), RL 1e7 · 77.2% of B (n=2) ✗   39.54, 41.66 → 46.36 ± 0.86   15.4 / 70.0 / 57.5 / 42.5
│  │  └─ gcopies SFT (metamath_fwd:1, GSM8K copies left in), calculator stage, RL 1e7 · 77.1% of B (n=2) ✗   33.75 → 40.74 → 45.31 ± 0.17   9.9 / 72.0 / 60.3 / 39.1
│  ├─ pyfirstmm6 SFT (MetaMath ×3), calculator stage, RL 1e7 · 79.1% of B ✗   30.92 → 38.36 → 42.06   17.6 / 74.0 / 44.0 / 32.7
│  └─ pyfirstmmb SFT (+ MetaMath backward questions), calculator stage, RL 1e7 · 78.0% of B (n=2) · H4   ★ 38.05 → 43.09 → 48.59 ± 1.85 (best 49.89)   14.3 / 69.5 / 69.8 / 40.8
│     ├─ RL 3e7 (first seed) · 80.1% of B ✗                            44.67         14.3 / 72.5 / 47.0 / 44.9
│     ├─ hlite SFT (no SmolTalk-Python; stage 2 gsm8k:5,mbpp:4), RL 1e7 · 77.1% of B (n=2) ✗   31.96 → 21.05 → 29.57 ± 6.49   3.3 / 29.3 / 53.8 / 32.0
│     ├─ hmin SFT (hlite without Magicoder), RL 1e7 · 76.1% of B (n=2) ✗   31.04 → 19.37 → 3.70 ± 1.92   1.1 / 0.0 / 8.3 / 5.4
│     └─ calcfirst SFT (H4's two stages swapped: calculator mix first, then the Python mix), RL 1e7 · 78.0% of B (n=2) ✗   20.59 → 38.03 → 37.81 ± 1.81   17.6 / 75.2 / 13.5 / 44.9
├─ step 2000
│  └─ x1400m2 SFT, RL 1e7 · 56.4% of B                                 29.01 → 31.19          6.6 / 71.0 / 22.0 / 25.2
└─ step 1000
   └─ x1400m2 SFT, RL 1e7 · 36.5% of B                                 24.41 → 29.84          3.3 / 70.0 / 27.0 / 19.0

d14-web · v0's pretraining at 14 layers: web only, 3759 steps, full schedule
├─ V0 SFT · 76.6% of B                                                 6.67          0.0 / 16.5 /  2.0 /  8.2
└─ pyfirstmm SFT (weight decay 0.053), calculator stage, RL 1e7 · 92.2% of B (n=2) ✗   33.04 → 39.70 ± 2.58 (stage 2 → RL)   9.9 / 76.2 / 27.8 / 44.9

d14-mix · d14-web with the ⅓ web/math/code mix: 3759 steps, full schedule · val bpb 0.888
├─ V0 SFT · 76.6% of B                                                 13.23         6.6 / 31.5 /  6.0 /  8.8
└─ H4's SFT (weight decay 0.053), calculator stage, RL 1e7 · 93.1% of B (n=2) ✗   33.92 → 40.48 → 41.09 ± 0.29   13.7 / 68.8 / 38.0 / 43.9

d14-3k · d14-mix with a 3000-step schedule, run to its end (the compute of d14-333 step 3000) · val bpb 0.901
├─ V0 SFT · 61.4% of B                                                 13.42         3.3 / 35.0 /  4.5 / 10.9
└─ H4's SFT (weight decay 0.053), calculator stage, RL 1e7 · 78.0% of B (n=2) ✗   33.01 → 38.38 → 38.17 ± 1.86   12.1 / 70.2 / 27.5 / 42.9

d16-w8 · d16 × 1024, ⅓ web/math/code, 2288 steps (1.2B tokens), whole documents · val bpb 0.936
└─ pyfirstmm SFT, calculator stage, RL 1e7 · 88.9% of B ✗                31.85 → 34.71 → 36.39   7.7 / 70.5 / 32.0 / 35.4

d20-333 · d20 × 768, same data and FLOPs as d14-333, 4470 steps
├─ step 4470 (end), ncsh SFT                                           26.26          6.6 / 58.5 / 25.0 / 15.0
└─ step 4000, x700m2 SFT · 95.7% of B (n=2) ✗                          31.61, 28.42 → 35.99 ± 4.98   8.2 / 75.0 / 42.0 / 18.7
   └─ RL 6e6 (n=2) ✗                                                   36.58 ± 6.10  11.5 / 71.0 / 44.8 / 19.0
```

RL is 3e7 math + 3e7 code tokens on d14 and d20 unless noted. Three scores = after SFT stage 1 → stage 2 → RL.
