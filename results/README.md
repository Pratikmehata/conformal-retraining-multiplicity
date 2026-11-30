# Summary results (as reported in the paper)

All numbers: LAC score, alpha = 0.1, calibration on a random half of the MedMNIST test split, evaluation on the other half (5 repeats), 3 training splits, 4 models per half. "Cross" = ensembles trained on disjoint halves; "within" = ensembles from the same half differing only by seed.

## Main table (ResNet-18)
| Dataset | images/half | acc | cov | cross K=1 | cross K=4 | K=2 cross | K=2 within |
|---|---|---|---|---|---|---|---|
| DermaMNIST | 3,503 | 0.735 | 0.904 | 0.420 | 0.367 | 0.387 | 0.256 |
| PathMNIST | 44,998 | 0.820 | 0.902 | 0.270 | 0.186 | 0.224 | 0.202 |
| BloodMNIST | 5,979 | 0.946 | 0.902 | 0.093 | 0.085 | 0.088 | 0.049 |
| OrganAMNIST | 17,280 | 0.901 | 0.902 | 0.079 | 0.054 | 0.064 | 0.054 |

## Cross-minus-within gap at K=2 (95% CI, hierarchical bootstrap)
| Run | gap | ratio |
|---|---|---|
| ResNet-18 Derma | 0.131 (0.118-0.143) | 1.51 (1.46-1.59) |
| ResNet-18 Blood | 0.039 (0.034-0.050) | 1.80 (1.67-2.07) |
| ResNet-18 Path | 0.022 (0.011-0.025) | 1.11 (1.06-1.13) |
| ResNet-18 OrganA | 0.010 (0.009-0.012) | 1.19 (1.15-1.23) |
| DenseNet-121 Derma | 0.184 (0.172-0.206) | 1.68 (1.64-1.79) |
| DenseNet-121 Blood | 0.038 (0.035-0.046) | 1.78 (1.69-2.03) |

## Data-size scaling (cross K=4 / within K=2)
Derma 876, 1752, 3503 images per half: 0.449/0.323, 0.402/0.283, 0.367/0.256. Blood 1495, 2990, 5979: 0.102/0.066, 0.083/0.059, 0.085/0.049.

## Entropy deferral (ResNet-18, K=4, 20% deferred)
Residual disagreement: Derma 0.264, Path 0.096, Blood 0.016, OrganA 0.001. Coverage of deferred cases: 0.80, 0.79, 0.54, 0.58.

## Flip types at K=4 (fraction of evaluation cases: empty<->non-empty / size change / same-size swap)
Derma 0 / 0.313 / 0.054; Path 0 / 0.167 / 0.019; Blood 0.082 / 0 / 0.003; OrganA 0.027 / 0.006 / 0.022.

## Temperature scaling (K=4 cross after scaling)
Derma 0.367, Path 0.190, Blood 0.086, OrganA 0.059 (ResNet-18); Derma 0.442, Blood 0.081 (DenseNet-121); fitted T = 1.25-1.93.
