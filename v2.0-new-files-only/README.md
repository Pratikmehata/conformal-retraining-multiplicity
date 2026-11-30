# Retraining on New Data Changes Conformal Prediction Sets

Code for the paper *"Retraining on New Data Changes Conformal Prediction Sets: A Data-Induced Floor That Ensembling Does Not Remove"* (P. Mehata, S. Kashyap; submitted to IEEE EMBC 2027).

**Question.** Split conformal prediction guarantees marginal coverage, but says nothing about whether a given case keeps the same prediction set when the model is retrained. We train ensembles on **disjoint halves** of the training data and compare their conformal sets at matched 90% coverage, separating the disagreement caused by *which data the model saw* from the disagreement caused by *random seeds*.

**Main result** (LAC score, alpha = 0.1, ResNet-18, 3 splits; see `results/README.md`): two 4-model ensembles trained on disjoint halves give different sets to 36.7% (DermaMNIST), 18.6% (PathMNIST), 8.5% (BloodMNIST) and 5.4% (OrganAMNIST) of test cases. The data-induced part is not removed by ensembling.

## Repository layout

| Path | What it does |
|---|---|
| `src/models.py` | Data loading (MedMNIST `.npz`), ResNet-18 / DenseNet-121 with a small-image stem, augmentation, training, prediction |
| `src/train_halves.py` | Main experiment: per split, two disjoint halves x `per_half` models; saves each model's calibration/test probabilities (resumable) |
| `src/analyze.py` | Cross-half vs within-half set disagreement (LAC and an adaptive score), coverage, set size, entropy-deferral curve; test-split calibration |
| `src/reviewer_checks.py` | Bootstrap CIs for the cross-minus-within gap, flip-type decomposition, temperature-scaling check |
| `preliminary/` | Single-split exploratory runs reported as "preliminary" in the paper (overlapping-subsample pool; 8 models per half) |
| `notebooks/densenet_robustness.ipynb` | Self-contained Colab notebook for the DenseNet-121 run |
| `figures/make_figures.py` | Redraws Figures 1 and 2 from the summary numbers |

## Reproduce

```bash
pip install -r requirements.txt
python -c "from medmnist import DermaMNIST as D; [D(split=s, download=True) for s in ('train','val','test')]"

# main runs (one folder per architecture; resumable)
python src/train_halves.py --data ~/.medmnist/dermamnist.npz  --name derma  --epochs 40 --outdir runs/step3
python src/train_halves.py --data ~/.medmnist/bloodmnist.npz  --name blood  --epochs 40 --outdir runs/step3
python src/train_halves.py --data ~/.medmnist/organamnist.npz --name organa --epochs 25 --outdir runs/step3
python src/train_halves.py --data ~/.medmnist/pathmnist.npz   --name path   --epochs 15 --outdir runs/step3
# data-size scaling
python src/train_halves.py --data ~/.medmnist/dermamnist.npz --name derma --epochs 40 --frac 0.25 --outdir runs/step3
# second architecture
python src/train_halves.py --data ~/.medmnist/dermamnist.npz --name derma --arch densenet121 --epochs 40 --outdir runs/step3_densenet

python src/analyze.py runs/step3
python src/reviewer_checks.py runs
```

All runs were done on a single Google Colab T4 GPU (about 30-170 s per model). Splits and seeds are fixed in the code, so reruns reproduce the same halves; GPU nondeterminism can change numbers slightly.

## Protocol notes

- Calibration uses a random half of the official MedMNIST **test** split and evaluation uses the other half (5 repeats). Calibrating on the official validation split gave coverage of 0.77 (OrganAMNIST) and 0.69 (PathMNIST), so those validation and test splits are not exchangeable.
- LAC was the pre-specified score. The adaptive score (`apsx`: cumulative mass of strictly more likely labels plus the RAPS rank penalty) was chosen **after** a deterministic RAPS variant gave empty sets to confident cases; it is a robustness check only.
- MedMNIST has no patient identifiers, and DermaMNIST contains several images of the same lesion: the halves are disjoint in images, not necessarily in patients.

## License

MIT (see `LICENSE`). MedMNIST data are distributed separately under their own licenses.

## v2 (journal extension) experiments

| Path | What it does |
|---|---|
| `v2/models_v2.py`, `v2/train_halves_v2.py` | E1: 224 px MedMNIST+, ImageNet-pretrained ResNet-18 |
| `v2/e1_alpha_sweep.py` | E1: alpha 0.10/0.05/0.02 with bootstrap CIs |
| `v2/prepare_ham10000.py`, `v2/e2_train.py`, `v2/e2_lesion_vs_image_ci.py` | E2: HAM10000 lesion-disjoint vs image-random halves |
| `v2/e3_train.py`, `v2/e3_analyze.py` | E3: realistic model update (old data + new lesions) |
| `v2/e4_anchoring.py` | E4: post-hoc anchoring of updates |
| `v2/e5_mondrian.py` | E5: Mondrian calibration of high-entropy cases |
| `notebooks/v2_exp*.ipynb` | Self-contained Colab notebooks for E1-E3 |

Summary tables: `results/v2_results.md`. HAM10000 (Tschandl et al., 2018) is CC BY-NC 4.0; the scripts download it and do not redistribute it.
Run the v2 training scripts from the `v2/` folder (they import `models_v2`).

## Roadmap

- **v1.0 (this release):** code and summary results for the EMBC 2027 submission.
- **v1.1:** release the saved per-model probabilities (about 250 files) on Zenodo so every table can be recomputed without a GPU.
- **v2.0-experiments:** code and summary results of the journal-extension experiments E1-E5 (below).
- **v2.0 (journal extension), remaining:**
  1. Patient-level splits on datasets that ship patient or lesion identifiers (e.g. original HAM10000 metadata, PTB-XL ECG).
  2. Higher resolution (MedMNIST+ 64/128/224) and ImageNet-pretrained backbones.
  3. Realistic updates: retraining on old data plus a new batch, instead of disjoint halves.
  4. Remedies and their cost: bootstrap bagging, distillation/anchoring to the previous model, and stability-aware set construction, reported as a stability-vs-set-size trade-off.
  5. Fixing deferred-case under-coverage with group-conditional (Mondrian) calibration of the deferred subgroup.
  6. A model of the floor (score density near the threshold times retrain-to-retrain score variance), tested against the measurements.
  7. More ensemble members and splits; multi-label conformal sets on PTB-XL.
