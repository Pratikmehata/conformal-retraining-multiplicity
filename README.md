<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=200&section=header&text=Conformal%20Prediction%20Stability&fontSize=35&fontColor=ffffff&animation=fadeIn&fontAlignY=35" width="100%"/>

# 🧠 Retraining on New Data Changes Conformal Prediction Sets

### A Data-Induced Floor in Medical Image Classification

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=19&pause=1000&color=00D9FF&center=true&vCenter=true&width=800&lines=Does+AI+give+different+answers+after+retraining%3F;Can+Ensembling+Eliminate+Prediction+Instability%3F;Investigating+Conformal+Prediction+in+Medical+AI;90%25+Coverage+Does+Not+Mean+Stable+Predictions!" />

<br/>

<img src="https://img.shields.io/badge/Status-Under%20review%20at%20IEEE%20JBHI-orange?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Research-Medical%20AI-8A2BE2?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Deep%20Learning-ResNet--18-blue?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch"/>
<img src="https://img.shields.io/badge/Conformal%20Prediction-90%25%20Coverage-00A86B?style=for-the-badge"/>

</div>

---

## 📄 Paper

**Retraining on New Data Changes Conformal Prediction Sets: A Data-Induced Floor in Medical Image Classification**
Pratik Mehata\*, Saksham Kashyap · Guru Gobind Singh Indraprastha University, New Delhi, India (\*corresponding author)

**Status:** submitted to the *IEEE Journal of Biomedical and Health Informatics* (JBHI) on 8 December 2026; under review. The manuscript is not public yet.

**Key findings** (LAC conformal sets, 90% coverage unless stated):

- Two 4-model ResNet-18 ensembles trained on disjoint halves of the data give **different conformal sets to 36.7% (DermaMNIST), 18.6% (PathMNIST), 8.5% (BloodMNIST) and 5.4% (OrganAMNIST)** of test cases.
- Ensembling removes the seed-induced part of this disagreement but **not the data-induced part**, which persists with ImageNet-pretrained 224 × 224 models and grows at stricter coverage (DermaMNIST: 19.4%, 28.0%, 36.1% at 90%, 95%, 98%).
- Image-level splits **underestimate** the effect relative to lesion-level splits (HAM10000).
- In a realistic update adding 25–100% new lesions, **about one case in five changes its set**.
- **Anchoring** (averaging the updated and previous ensembles before recalibration) cuts update churn by **37–45%** without loss of accuracy, coverage or set size.
- Deferring uncertain cases stabilises the rest but leaves the deferred cases under-covered (54–80%); **Mondrian calibration** restores their coverage to 91%, at the cost of larger sets.

---

## 🔬 1. Research Overview

Can two equally valid AI models produce different diagnostic prediction sets for the same medical image simply because they were trained on different data?

This research investigates the stability of **Conformal Prediction (CP)** under model retraining.

Although conformal prediction provides marginal coverage guarantees, it does not guarantee that individual prediction sets remain unchanged when the model is retrained.

We investigate whether ensembling, increasing training data, and uncertainty-based deferral can reduce this instability.

### 🎯 Central Research Question

**Does ensembling eliminate prediction instability, or does a data-induced disagreement floor remain?**

---

## 🧬 2. The Research Pipeline

<div align="center">

### From Medical Images to Prediction Instability

```mermaid
flowchart TD
    A["🏥 Medical Image Dataset"] --> B["Random Data Splitting"]
    
    B --> C["Training Set A"]
    B --> D["Training Set B"]
    
    C --> E["ResNet-18 Ensemble A"]
    D --> F["ResNet-18 Ensemble B"]
    
    E --> G["Conformal Prediction A"]
    F --> H["Conformal Prediction B"]
    
    G --> I["Compare Prediction Sets"]
    H --> I
    
    I --> J["📊 Set Disagreement Analysis"]
    
    J --> K["Data-Induced Instability"]
    J --> L["Seed-Induced Instability"]
    
    K --> M["⚡ Data-Induced Floor"]
    L --> N["Ensembling Reduces Seed Noise"]
    
    style M fill:#8B0000,color:#fff
    style N fill:#006400,color:#fff
```

</div>

### ⚙️ Experimental Design

- Split official training data into two disjoint halves.
- Train four ResNet-18 models on each half.
- Vary random seeds to investigate training randomness.
- Construct ensembles of different sizes.
- Apply conformal prediction at nominal 90% coverage.
- Compare prediction sets on the same evaluation cases.

---

## 📊 3. Key Experimental Findings

<div align="center">

### Conformal Set Disagreement at K = 4

| Dataset | Disagreement |
|:---|---:|
| DermaMNIST | **36.7%** |
| PathMNIST | **18.6%** |
| BloodMNIST | **8.5%** |
| OrganAMNIST | **5.4%** |

</div>

### 🔥 The Main Discovery

Even after averaging four independently trained models, prediction sets still change when the training data changes.

Ensembling reduces seed-induced disagreement but does not eliminate data-induced disagreement.

### 📈 Experimental Insights

| Experiment | Observation |
|:---|:---|
| Model Ensembling | Reduces seed-induced instability |
| Different Training Data | Produces persistent set disagreement |
| Increasing Training Data | Reduces disagreement slowly |
| Uncertainty-Based Deferral | Improves stability among retained cases |
| Deferred Cases | Have substantially lower empirical coverage |

---

## 🧠 4. Why Does Ensembling Not Solve Everything?

<div align="center">

```text
           SAME EVALUATION IMAGE
                    |
          +---------+---------+
          |                   |
       ENSEMBLE A          ENSEMBLE B
          |                   |
     Different Data      Different Data
          |                   |
     Model 1-4           Model 1-4
          |                   |
          v                   v
    {Class A, B}          {Class A}
          |                   |
          +---------+---------+
                    |
              SET DISAGREEMENT
                    |
           DATA-INDUCED FLOOR
```

</div>

Averaging multiple models helps reduce randomness caused by initialization, minibatch order, and augmentation.

However, models trained on different samples can still learn different decision boundaries and produce different conformal prediction sets.

This suggests that model stability should be evaluated alongside conventional coverage guarantees.

---

## 🏥 5. Datasets

This research evaluates four medical imaging benchmarks from MedMNIST v2.

| Dataset | Medical Imaging Task |
|:---|:---|
| DermaMNIST | Dermatological image classification |
| PathMNIST | Histopathological image classification |
| BloodMNIST | Blood cell classification |
| OrganAMNIST | Abdominal organ classification |

**Image resolution:** 28 × 28 pixels

---

## 🛠️ 6. Technologies & Frameworks

<div align="center">

<img src="https://skillicons.dev/icons?i=python,pytorch,git,github,linux"/>

<br/><br/>

![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=flat-square)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

</div>

### Core Methodologies

- ResNet-18
- DenseNet-121
- Conformal Prediction
- Least Ambiguous Classification (LAC)
- Adaptive Prediction Sets
- Ensemble Learning
- Predictive Uncertainty
- Hierarchical Bootstrap

---

## 📂 7. Repository Structure

```text
conformal-retraining-multiplicity/
├── src/
│   ├── models.py            # data loading, ResNet-18 / DenseNet-121, augmentation, training, prediction
│   ├── train_halves.py      # disjoint-half retraining experiment (resumable)
│   ├── analyze.py           # cross- vs within-half set disagreement, coverage, deferral curve
│   └── reviewer_checks.py   # bootstrap CIs, flip types, temperature scaling
├── preliminary/             # single-split exploratory runs
├── notebooks/               # Colab notebooks (DenseNet-121 run, v2 E1-E3)
├── figures/                 # make_figures.py + the 3 manuscript figures (Fig. 1 fig1_floor, Fig. 2 fig3_update, Fig. 3 fig2_defer)
├── v2/                      # E1-E5 scripts (journal extension)
├── results/README.md        # v1 summary tables
├── results/v2_results.md    # v2 tables
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 8. Installation & Reproduction

```bash
git clone https://github.com/Pratikmehata/conformal-retraining-multiplicity.git
cd conformal-retraining-multiplicity
pip install -r requirements.txt
python -c "from medmnist import DermaMNIST as D; [D(split=s, download=True) for s in ('train','val','test')]"

# main runs (resumable; one folder per architecture)
python src/train_halves.py --data ~/.medmnist/dermamnist.npz  --name derma  --epochs 40 --outdir runs/step3
python src/train_halves.py --data ~/.medmnist/bloodmnist.npz  --name blood  --epochs 40 --outdir runs/step3
python src/train_halves.py --data ~/.medmnist/organamnist.npz --name organa --epochs 25 --outdir runs/step3
python src/train_halves.py --data ~/.medmnist/pathmnist.npz   --name path   --epochs 15 --outdir runs/step3
python src/train_halves.py --data ~/.medmnist/dermamnist.npz --name derma --epochs 40 --frac 0.25 --outdir runs/step3        # data-size scaling
python src/train_halves.py --data ~/.medmnist/dermamnist.npz --name derma --arch densenet121 --epochs 40 --outdir runs/step3_densenet

python src/analyze.py runs/step3
python src/reviewer_checks.py runs
```

All runs used a single Google Colab T4 GPU. Splits and seeds are fixed in the code; GPU nondeterminism can change numbers slightly.

### Protocol notes

- Calibration uses a random half of the official MedMNIST **test** split and evaluation the other half (5 repeats); calibrating on the official validation split gave coverage of 0.77 (OrganAMNIST) and 0.69 (PathMNIST).
- LAC was the pre-specified score. The adaptive score (`apsx`) was chosen **after** a deterministic RAPS variant gave empty sets to confident cases; it is a robustness check only.
- MedMNIST has no patient identifiers, and DermaMNIST contains several images of the same lesion: the halves are disjoint in images, not necessarily in patients.

---

## 📉 9. Research Contribution

This research contributes to the evaluation of reliable AI systems by investigating:

1. **Retraining Stability:** Quantifying changes in conformal prediction sets after retraining on different data.
2. **Data vs. Seed Effects:** Separating data-induced disagreement from training randomness.
3. **Ensemble Limitations:** Investigating why ensembling cannot fully eliminate prediction instability.
4. **Training Data Scaling:** Evaluating how increasing training data affects disagreement.
5. **Uncertainty-Based Deferral:** Studying the relationship between prediction stability and deferred-case coverage.

---

## 🧪 v2: Journal-Extension Experiments (E1–E5)

| Experiment | Result (LAC, α = 0.1 unless stated) |
|:---|:---|
| **E1** 224 px, ImageNet-pretrained ResNet-18 | DermaMNIST disagreement falls to 19.4% (36.7% at 28 px) but grows at stricter coverage: 28.0% at α = 0.05, 36.1% at α = 0.02. BloodMNIST: 1.5% at α = 0.02 (negligible). |
| **E2** HAM10000 lesion-level splits | Lesion-disjoint halves disagree more than image-random halves: 0.283 vs 0.253 (difference 0.028, 95% CI [0.002, 0.055]). |
| **E3** Realistic update (old data + new lesions) | 19–21% of cases change their set; excess over seed-only retraining +0.037 (+25% new lesions) to +0.053 (double the data). |
| **E4** Post-hoc anchoring | Averaging new and old ensembles (w = 0.5) cuts update churn by 37–45% with no accuracy loss; mainly removes seed noise. |
| **E5** Mondrian calibration | Coverage of the 20% most uncertain cases rises from 0.79 to 0.91, at the cost of larger sets for those cases. |

Code: `v2/` (scripts), `notebooks/v2_exp*.ipynb` (Colab), tables: `results/v2_results.md`. Run the v2 training scripts from inside `v2/`.
HAM10000 (Tschandl et al., 2018) is CC BY-NC 4.0; the scripts download it and do not redistribute it.

---

## 🗺️ Roadmap

- **v1.0:** code and summary results of the first version of the paper (originally prepared for IEEE EMBC 2027; the combined v1 + v2 paper went to IEEE JBHI instead).
- **v1.1 (planned):** release the saved per-model probabilities (about 250 files) on Zenodo so every table can be recomputed without a GPU.
- **v2.0-experiments:** code and summary results of the journal-extension experiments E1–E5.
- **v2.0 (journal extension), status of each item:**
  1. Patient-level splits: **done for HAM10000** (lesion-level, E2); PTB-XL ECG (patient-level) still to do.
  2. Higher resolution and ImageNet-pretrained backbones: **done at 224 px** for DermaMNIST and BloodMNIST (E1); 64/128 px and the other datasets still to do.
  3. Realistic updates (old data plus a new batch): **done** on HAM10000 (E3).
  4. Remedies and their cost: **post-hoc anchoring done** (E4); bootstrap bagging, training-time distillation and stability-aware set construction still to do, reported as a stability-vs-set-size trade-off.
  5. Group-conditional (Mondrian) calibration of uncertain cases: **done** (E5).
  6. A model of the floor (score density near the threshold times retrain-to-retrain score variance), tested against the measurements: to do.
  7. More ensemble members and splits; multi-label conformal sets on PTB-XL: to do.
- **Combined v1 + v2 manuscript:** submitted to IEEE JBHI on 8 December 2026 (under review).
- **Next:** the open items above (PTB-XL, training-time remedies, a model of the floor) are planned for a follow-up paper, not for the JBHI submission.

---

## 📚 10. Citation

The paper is under review at IEEE JBHI. Until it is accepted, please cite it as a submitted manuscript:

```bibtex
@misc{mehata2026conformal,
  title  = {Retraining on New Data Changes Conformal Prediction Sets:
            A Data-Induced Floor in Medical Image Classification},
  author = {Mehata, Pratik and Kashyap, Saksham},
  note   = {Manuscript submitted to IEEE Journal of Biomedical and Health Informatics},
  year   = {2026},
  url    = {https://github.com/Pratikmehata/conformal-retraining-multiplicity}
}
```

---

## 📜 License

Code: MIT (see `LICENSE`). Data are not redistributed: MedMNIST (CC BY 4.0) and HAM10000 (CC BY-NC 4.0) are downloaded from their original sources under their own licenses.

---

## 👨‍🔬 11. Authors

<div align="center">

**Pratik Mehata** · Guru Gobind Singh Indraprastha University, New Delhi, India

**Saksham Kashyap** · Guru Gobind Singh Indraprastha University, New Delhi, India

</div>

---

## ⭐ Support the Research

If you find this research useful, consider starring ⭐ the repository and sharing it with the research community.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=120&section=footer" width="100%"/>

### 🧠 Making AI Predictions More Reliable, Stable & Trustworthy.

</div>
