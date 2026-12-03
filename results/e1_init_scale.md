| Run | out_proj std / single process | down_proj std / single process | q_proj std / single process |
| --- | ---: | ---: | ---: |
| TP=2, upstream | 1.417 | 1.414 | 1.000 |
| TP=4, upstream | 1.999 | 2.000 | 1.000 |
| TP=2, with TP-init fix | 1.000 | 1.000 | 1.000 |
| TP=4, with TP-init fix | 1.000 | 1.000 | 1.000 |

Expected for a layout-independent init: 1.000. sqrt(2) = 1.414, sqrt(4) = 2.000.
