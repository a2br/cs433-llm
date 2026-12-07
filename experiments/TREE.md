# Model lineage

Updated 2026-12-07, after round 7. Update with every scored run; this is the only copy of the tree.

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
│  └─ no SmolTalk, SFT only (c1 = ncsh)                                c1 14.71 · c2 14.77 · c3 15.57 · c4 13.92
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
│  ├─ x700m2 SFT (+ Magicoder ×2) · 91.7% of B (n=2) ★                 30.92, 28.54 → 37.22 ± 2.23  11.0 / 69.8 / 41.3 / 26.9
│  ├─ x700m3 SFT (+ Magicoder ×3)                                      26.73 → 37.38          8.8 / 74.5 / 39.0 / 27.2
│  └─ x700m2inv SFT (+ inverse TinyGSM ×5) ✗                           27.72 → 29.16          3.3 / 61.5 / 26.0 / 25.9
└─ step 3000
   └─ x1400m2 SFT (TinyGSM 700K × 2 epochs, Magicoder ×2) · 78.3% of B ☆   27.84 → 41.54     13.2 / 76.5 / 44.5 / 32.0

d20-333 · d20 × 768, same data and FLOPs as d14-333, 4470 steps
├─ step 4470 (end), ncsh SFT                                           26.26          6.6 / 58.5 / 25.0 / 15.0
└─ step 4000, x700m2 SFT · 95.7% of B (n=2) ✗                          31.61, 28.42 → 35.99 ± 4.98   8.2 / 75.0 / 42.0 / 18.7
```

RL is 3e7 math + 3e7 code tokens on d14 and d20 unless noted.
