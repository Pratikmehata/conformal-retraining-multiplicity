Code and summary results for five new experiments extending the EMBC 2027 submission. Split conformal prediction (LAC, alpha = 0.1 unless stated), 3 training splits, 4-model ensembles, calibration on a random half of the evaluation set (5 repeats). Full tables: `results/v2_results.md`.

## What's new
**E1 - Stronger models (224 px MedMNIST+, ImageNet-pretrained ResNet-18):** DermaMNIST accuracy 0.735 -> 0.842; disjoint-data ensembles still disagree on 19.4% of cases, rising to 28.0% at alpha = 0.05 and 36.1% at alpha = 0.02 (data-induced gap above zero at every alpha). BloodMNIST (accuracy 0.988): 1.5% at alpha = 0.02, negligible.

**E2 - Lesion-level splits on HAM10000:** lesion-disjoint halves disagree more than image-random halves (0.283 vs 0.253; difference 0.028, 95% CI [0.002, 0.055]); MedMNIST-style splits likely underestimate the floor.

**E3 - Realistic model update (old data + new lesions):** 19-21% of cases change their set; excess over seed-only retraining +0.037 (+25% new lesions, 95% CI [0.022, 0.052]) to +0.053 (double the data).

**E4 - Post-hoc anchoring:** averaging updated and old ensembles (w = 0.5) cuts update churn by 37-45% with no accuracy loss and valid coverage; it mainly removes seed noise.

**E5 - Mondrian calibration:** coverage of the 20% most uncertain cases rises from 0.79 to 0.91, at the cost of larger sets for those cases (1.92 -> 2.58 labels) and +1.3 points of update churn.

## Files added
`v2/` (scripts for E1-E5), `notebooks/v2_exp*.ipynb` (Colab), `results/v2_results.md`, README v2 section and roadmap.

HAM10000 (Tschandl et al., 2018) is CC BY-NC 4.0; the scripts download it and do not redistribute it. All runs used one Google Colab T4 GPU. The journal manuscript is not part of this release.
