| Scenario | Processes | Steps compared | Max abs. loss diff vs continuous | Resumed step 11 loss | Continuous step 11 loss | Continuous step 1 loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 process, original code | 1 | 11–20 | 1.73e+00 | 6.081464 | 6.871826 | 10.953716 |
| 1 process, with resume fix | 1 | 11–20 | 0.00e+00 | 6.871826 | 6.871826 | 10.953716 |
| DP2 x TP2 x PP2, original code | 8 | 11–20 | 1.72e+00 | 6.037998 | 6.839605 | 10.923588 |
| DP2 x TP2 x PP2, with resume fix | 8 | 11–20 | 0.00e+00 | 6.842104 | 6.842104 | 10.902504 |
