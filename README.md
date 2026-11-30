<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=200&section=header&text=Conformal%20Prediction%20Stability&fontSize=35&fontColor=ffffff&animation=fadeIn&fontAlignY=35" width="100%"/>

# 🧠 Retraining Changes Conformal Prediction Sets

### A Data-Induced Floor That Ensembling Does Not Remove

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=19&pause=1000&color=00D9FF&center=true&vCenter=true&width=800&lines=Does+AI+give+different+answers+after+retraining%3F;Can+Ensembling+Eliminate+Prediction+Instability%3F;Investigating+Conformal+Prediction+in+Medical+AI;90%25+Coverage+Does+Not+Mean+Stable+Predictions!" />

<br/>

<img src="https://img.shields.io/badge/Research-Medical%20AI-8A2BE2?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Deep%20Learning-ResNet--18-blue?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch"/>
<img src="https://img.shields.io/badge/Conformal%20Prediction-90%25%20Coverage-00A86B?style=for-the-badge"/>

</div>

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
├── notebooks/               # Colab notebook for the DenseNet-121 run
├── figures/                 # make_figures.py + Figures 1-2
├── results/README.md        # all summary tables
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

## 📚 10. Citation

The paper is under review. Until it is accepted, please cite it as a submitted manuscript:

```bibtex
@misc{mehata2027conformal,
  title  = {Retraining on New Data Changes Conformal Prediction Sets:
            A Data-Induced Floor That Ensembling Does Not Remove},
  author = {Mehata, Pratik and Kashyap, Saksham and Devkota, Madhusudan},
  note   = {Submitted to IEEE EMBC 2027},
  year   = {2027},
  url    = {https://github.com/Pratikmehata/conformal-retraining-multiplicity}
}
```

---

## 📜 License

Code: MIT (see `LICENSE`). MedMNIST data are distributed separately under their own licenses.

---

## 👨‍🔬 11. Authors

<div align="center">

**Pratik Mehata**

Independent Researcher

**Saksham Kashyap**

**Madhusudan Devkota**

</div>

---

## ⭐ Support the Research

If you find this research useful, consider starring ⭐ the repository and sharing it with the research community.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=120&section=footer" width="100%"/>

### 🧠 Making AI Predictions More Reliable, Stable & Trustworthy.

</div>
