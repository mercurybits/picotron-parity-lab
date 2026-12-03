| Config | Processes | Max abs. loss diff (20 steps) | Diff at step 20 | Median step time vs baseline | Comm per step (all ranks) |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline, second run | 1 | 0.00e+00 | 0.00e+00 | 1.01x | 0.0 MB, 1 calls |
| DP=2 | 2 | 9.54e-07 | 0.00e+00 | 2.16x | 1064.7 MB, 24 calls |
| DP=4 | 4 | 9.54e-07 | 0.00e+00 | 6.24x | 2129.4 MB, 48 calls |
| TP=2 | 2 | 2.58e-01 | 1.46e-02 | 1.32x | 319.3 MB, 250 calls |
| TP=4 | 4 | 3.14e-01 | 7.08e-02 | 1.72x | 638.6 MB, 500 calls |
| PP=2 (AFAB) | 2 | 7.61e-02 | 1.26e-02 | 0.77x | 7.9 MB, 17 calls |
| PP=2 (1F1B) | 2 | 7.61e-02 | 1.26e-02 | 0.79x | 7.9 MB, 11 calls |
| PP=4 (1F1B) | 4 | 7.45e-02 | 7.13e-02 | 0.76x | 23.6 MB, 37 calls |
| CP=2 | 2 | 3.58e-01 | 2.66e-01 | 1.19x | 125.8 MB, 130 calls |
| DP=2 x TP=2 x PP=2 | 8 | 2.28e-01 | 3.27e-02 | 2.05x | 1399.8 MB, 300 calls |
| TP=2 x PP=2 x CP=2 | 8 | 3.68e-01 | 2.25e-01 | 1.03x | 460.8 MB, 796 calls |
| control: 1 micro-batch of 4 | 1 | 9.54e-07 | 4.77e-07 | 0.75x | 0.0 MB, 1 calls |
| control: bf16 RoPE (upstream behaviour) | 1 | 8.11e-06 | 6.68e-06 | 1.02x | 0.0 MB, 1 calls |
| control: learning rate +1% | 1 | 2.14e-02 | 2.83e-03 | 1.02x | 0.0 MB, 1 calls |

Baseline: 1 process, final loss 6.6195, median step 0.81 s.
