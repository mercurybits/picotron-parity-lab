| Config | Processes | Max abs. loss diff (20 steps) | Diff at step 20 | Median step time vs baseline | Comm per step (all ranks) |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline, second run | 1 | 0.00e+00 | 0.00e+00 | 1.00x | 0.0 MB, 1 calls |
| DP=2 | 2 | 9.54e-07 | 4.77e-07 | 2.13x | 1064.7 MB, 24 calls |
| DP=4 | 4 | 9.54e-07 | 4.77e-07 | 6.21x | 2129.4 MB, 48 calls |
| TP=2 | 2 | 9.54e-07 | 4.77e-07 | 1.29x | 319.3 MB, 250 calls |
| TP=4 | 4 | 9.54e-07 | 4.77e-07 | 1.67x | 638.6 MB, 500 calls |
| PP=2 (AFAB) | 2 | 0.00e+00 | 0.00e+00 | 0.77x | 7.9 MB, 17 calls |
| PP=2 (1F1B) | 2 | 0.00e+00 | 0.00e+00 | 0.78x | 7.9 MB, 11 calls |
| PP=4 (1F1B) | 4 | 0.00e+00 | 0.00e+00 | 0.74x | 23.6 MB, 37 calls |
| CP=2 | 2 | 9.54e-07 | 0.00e+00 | 2.54x | 1190.5 MB, 152 calls |
| DP=2 x TP=2 x PP=2 | 8 | 9.54e-07 | 0.00e+00 | 2.04x | 1399.8 MB, 300 calls |
| TP=2 x PP=2 x CP=2 | 8 | 9.54e-07 | 0.00e+00 | 2.27x | 1525.6 MB, 820 calls |

Baseline: 1 process, final loss 6.5894, median step 0.82 s.
