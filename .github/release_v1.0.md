Code and summary results for "Retraining on New Data Changes Conformal Prediction Sets: A Data-Induced Floor That Ensembling Does Not Remove" (P. Mehata, S. Kashyap, M. Devkota; submitted to IEEE EMBC 2027).

## Main result
At valid 90% coverage, two 4-model ResNet-18 ensembles trained on disjoint halves of the training data give different conformal sets to 36.7% (DermaMNIST), 18.6% (PathMNIST), 8.5% (BloodMNIST) and 5.4% (OrganAMNIST) of test cases. Ensembling removes seed noise but not the data-induced part, and deferring the 20% most uncertain cases stabilizes the rest only by moving under-covered cases (coverage 0.54-0.80) to referral.

## Contents
- `src/` - training (disjoint-half retraining), analysis, bootstrap/temperature-scaling checks
- `preliminary/` - single-split exploratory runs
- `notebooks/densenet_robustness.ipynb` - DenseNet-121 robustness run
- `figures/make_figures.py` - redraws Figures 1-2
- `results/README.md` - all summary tables

MedMNIST data are downloaded via the `medmnist` package under their own licenses.
