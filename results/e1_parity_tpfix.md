| Config | Processes | Max abs. loss diff (20 steps) | Diff at step 20 | Median step time vs baseline | Comm per step (all ranks) |
| --- | ---: | ---: | ---: | ---: | --- |
| TP=2 | 2 | 1.68e-01 | 3.79e-02 | 1.27x | 319.3 MB, 250 calls |
| TP=4 | 4 | 1.68e-01 | 3.79e-02 | 1.67x | 638.6 MB, 500 calls |

Baseline: 1 process, final loss 6.6195, median step 0.83 s.
