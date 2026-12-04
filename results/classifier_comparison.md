| model | augment | seeds | params | test acc % (mean ± std) | range | macro-F1 (mean ± std) | test errors per seed | CPU s/run |
|---|---|---|---|---|---|---|---|---|
| baseline_cnn | False | 3 | 98,166 | 98.64 ± 0.93 | 97.78-99.63 | 0.9865 ± 0.0092 | [6, 4, 1] | 512 |
| mobilenet_v2 | False | 3 | 2,231,558 | 99.63 ± 0.64 | 98.89-100.00 | 0.9963 ± 0.0064 | [3, 0, 0] | 495 |
| resnet18 | False | 3 | 11,179,590 | 99.75 ± 0.43 | 99.26-100.00 | 0.9975 ± 0.0043 | [0, 2, 0] | 809 |
