# Model lineage

Updated 2026-12-10, round 9. Update with every scored run; this is the only copy of the tree.

Each child starts from its parent's weights (d8, d14, d20 are separate pretraining runs). Scores ×100 on `data/val`, official
evaluator unless marked †(completion dump); subsets: mbpp / python_math / arithmetic / gsm8k (%). `a → b` = after SFT → after RL.
★ best on 2 seeds · ☆ best single run · ✗ rejected · n = seeds. Tags and configs: `RUNS.md`.

```
V0 baseline · d12, web only, V0 SFT, no RL · 35% of B                  8.00          1.1 / 26.5 /  1.0 /  3.4

d8 proxies (~8% of B, V0 SFT unless noted)
├─ web only ✗                                                          5.35
├─ web/math/code 50/30/20                                              7.67
├─ web/math/code 35/35/30                                              9.47
├─ ⅓ web/math/code + code filter ✗                                     8.16 / 4.73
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
│  ├─ x1400m2 SFT (TinyGSM 700K × 2 epochs, Magicoder ×2) · 78.3% of B     27.84 → 41.54     13.2 / 76.5 / 44.5 / 32.0
│  │  ├─ RL 1e7 (round 8 reference)                                    33.97          5.5 / 72.0 / 30.5 / 27.9
│  │  └─ RL 6e6 ✗                                                      34.30          9.9 / 75.5 / 20.5 / 31.3
│  ├─ x1400m2b128 SFT (batch 128), RL 1e7 ✗                            29.58 → 29.22          0.0 / 77.0 / 21.5 / 18.4
│  ├─ x1400m2mm SFT (+ MetaMath), then calculator stage, RL 1e7 ✗      32.03 → 38.08 → 28.47  2.2 / 71.0 / 15.5 / 25.2
│  ├─ pyfirst SFT (Python only), then calculator stage, RL 1e7 · 76.1% of B (n=2)   23.04 → 33.57 → 41.36 ± 0.66  11.5 / 71.5 / 46.0 / 36.4
│  │  └─ RL 3e7 (first seed) · 78.2% of B                              42.88         14.3 / 65.5 / 62.5 / 29.3
│  ├─ pyfirstmm SFT (+ MetaMath without GSM8K), calculator stage, RL 1e7 · 77.1% of B (n=2)   32.56 → 41.44 → 46.41 ± 1.79 (best 47.67)   8.8 / 77.8 / 62.0 / 37.1
│  │  ├─ RL 3e7 (first seed) ✗                                         23.04         11.0 / 60.5 / 12.5 /  8.2
│  │  └─ stage 2 + Magicoder, SmolTalk-Python (st2c), RL 1e7 · 77.2% of B (n=2) ✗   39.54, 41.66 → 46.36 ± 0.86   15.4 / 70.0 / 57.5 / 42.5
│  ├─ pyfirstmm6 SFT (MetaMath ×3), calculator stage, RL 1e7 · 79.1% of B ✗   30.92 → 38.36 → 42.06   17.6 / 74.0 / 44.0 / 32.7
│  └─ pyfirstmmb SFT (+ MetaMath backward questions), calculator stage, RL 1e7 · 78.0% of B (n=2) ★ ☆   38.05 → 43.09 → 48.59 ± 1.85 (best 49.89)   14.3 / 69.5 / 69.8 / 40.8
├─ step 2000
│  └─ x1400m2 SFT, RL 1e7 · 56.4% of B                                 29.01 → 31.19          6.6 / 71.0 / 22.0 / 25.2
└─ step 1000
   └─ x1400m2 SFT, RL 1e7 · 36.5% of B                                 24.41 → 29.84          3.3 / 70.0 / 27.0 / 19.0

d16-w8 · d16 × 1024, ⅓ web/math/code, 2288 steps (1.2B tokens), whole documents · val bpb 0.936
└─ pyfirstmm SFT, calculator stage, RL 1e7 · 88.9% of B ✗                31.85 → 34.71 → 36.39   7.7 / 70.5 / 32.0 / 35.4

d20-333 · d20 × 768, same data and FLOPs as d14-333, 4470 steps
├─ step 4470 (end), ncsh SFT                                           26.26          6.6 / 58.5 / 25.0 / 15.0
└─ step 4000, x700m2 SFT · 95.7% of B (n=2) ✗                          31.61, 28.42 → 35.99 ± 4.98   8.2 / 75.0 / 42.0 / 18.7
   └─ RL 6e6 (n=2) ✗                                                   36.58 ± 6.10  11.5 / 71.0 / 44.8 / 19.0
```

RL is 3e7 math + 3e7 code tokens on d14 and d20 unless noted. Three scores = after SFT stage 1 → stage 2 → RL.
