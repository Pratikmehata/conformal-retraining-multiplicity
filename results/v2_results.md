# v2 results (journal extension; experiments run 30 Nov 2026)

All: LAC score unless stated, alpha = 0.1, calibration on a random half of the evaluation set and evaluation on the other half (5 repeats), 3 training splits, 4 models per ensemble. Numbers from the authors' Colab runs.

## E1: 224 px, ImageNet-pretrained ResNet-18 (MedMNIST+)
| | acc | cross K=1 | cross K=4 | K=2 cross / within |
|---|---|---|---|---|
| DermaMNIST 224 | 0.842 | 0.262 | 0.194 | 0.221 / 0.158 |
| BloodMNIST 224 | 0.988 | 0.066 | 0.049 | 0.056 / 0.041 |

Alpha sweep (cross K=4; gap = K=2 cross - within, 95% CI):
| | alpha 0.10 | 0.05 | 0.02 |
|---|---|---|---|
| Derma cross K=4 | 0.194 | 0.280 | 0.361 |
| Derma gap | 0.063 [0.055, 0.077] | 0.081 [0.072, 0.102] | 0.088 [0.061, 0.107] |
| Blood cross K=4 | 0.049 (9.2% empty sets) | 0.032 | 0.015 |
| Blood gap | 0.014 [0.009, 0.019] | 0.012 [0.006, 0.019] | 0.004 [0.001, 0.007] |

## E2: HAM10000, lesion-disjoint vs image-random halves (fixed eval pool of 30% of lesions)
| | acc | cross K=4 | K=2 cross / within |
|---|---|---|---|
| lesion-disjoint | 0.806 | 0.283 | 0.309 / 0.215 |
| image-random | 0.809 | 0.253 | 0.284 / 0.210 |
Lesion - image (cross K=4): 0.028, 95% CI [0.002, 0.055].

## E3: realistic update on HAM10000 (old = 50% of training lesions; update = old + new lesions)
| vs deployed old ensemble | cross K=1 | cross K=4 | excess over seed-only [95% CI] |
|---|---|---|---|
| seed only | 0.272 | 0.161 | - |
| +25% new lesions | 0.284 | 0.191 | 0.037 [0.022, 0.052] |
| +50% | 0.284 | 0.195 | 0.037 [0.021, 0.054] |
| +100% | 0.292 | 0.214 | 0.053 [0.032, 0.073] |

## E4: post-hoc anchoring, (1-w)*updated + w*old, recalibrated
+25% update: w=0.5 churn 0.106 (acc 0.831); +50%: w=0.5 churn 0.116.
+100% update: w=0 churn 0.214, acc 0.843; w=0.5 churn 0.135, acc 0.842; w=0.75 churn 0.076, acc 0.833. Set size and coverage unchanged. The seed-only control falls similarly (0.161 -> 0.088 at w=0.5), so anchoring mainly removes seed churn; the data-induced excess falls only at w=0.75.

## E5: Mondrian calibration of the 20% highest-entropy cases
| | cov uncertain | cov confident | size uncertain | size confident | churn (+25%) |
|---|---|---|---|---|---|
| single threshold | 0.793 | 0.929 | 1.92 | 1.09 | 0.191 |
| Mondrian | 0.906 | 0.902 | 2.58 | 1.01 | 0.204 |
