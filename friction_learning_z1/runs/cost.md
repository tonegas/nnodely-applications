| model | params | train (min) | compile (s) | step, B=1 (ms) | 1 s rollout, B=1 (ms) | 1 s rollout, B=256 (ms) | ONNX 1 s rollout, B=1 (ms) | peak memory (MB) |
|---|---|---|---|---|---|---|---|---|
| pbm_ls | 24 | 0.142 | 0.834 | 0.0539 | 1.43 | 170 | 187 | 971 |
| pbm_g | 24 | 1.87 | 0.821 | 0.0533 | 1.42 | 174 | 130 | 974 |
| msnn_joint | 144 | 3.97 | 0.799 | 0.0686 | 1.53 | 171 | 145 | 1008 |
| msnn_load | 192 | 10.6 | 1.41 | 0.0956 | 2.63 | 199 | 443 | 1258 |
| msnn_cartesian | 1536 | 3.03 | 0.833 | 0.0809 | 1.96 | 203 | 221 | 1020 |
| greybox_mlp | 2502 | 9.83 | 0.779 | 0.0766 | 1.59 | 185 | 139 | 968 |
| delan | 13148 | 4.02 | 0.306 | 0.0526 | 0.684 | 78.8 | 64.9 | 688 |
| lstm | 20620 | 11.1 | 0.0461 | 0.0157 | 0.0757 | 10.9 | - | 452 |
| node | 19718 | 1.5 | 0.0584 | 0.0223 | 0.35 | 33.5 | 3.71 | 600 |

Not measured:

- lstm: plain Keras model, not a nnodely model; ONNX export not attempted

Scaling (untrained MSNN, batch 1): rollout time (ms) against cells and horizon

| scheduling | centers | cells (all joints) | params | 0.1 s | 1 s | 5 s |
|---|---|---|---|---|---|---|
| load | 2 | 18 | 72 | 0.289 | 2.55 | 12.4 |
| load | 3 | 27 | 108 | 0.29 | 2.55 | 12.2 |
| load | 4 | 36 | 144 | 0.302 | 2.64 | 12.1 |
| load | 5 | 45 | 180 | 0.295 | 2.51 | 12.3 |
| load | 6 | 54 | 216 | 0.299 | 2.5 | 12.2 |
| cartesian | 2 | 384 | 1536 | 0.23 | 1.92 | 9.29 |
| cartesian | 3 | 4374 | 17496 | 0.592 | 5.6 | 26.6 |
