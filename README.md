# Classifying Cat and Dog Sounds Using Deep Learning

[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LaTeX](https://img.shields.io/badge/LaTeX-pdflatex-008080?logo=latex&logoColor=white)](https://www.latex-project.org/)
[![Test Accuracy](https://img.shields.io/badge/Held--Out%20Test%20Accuracy-95.9%25-159E9C)](#held-out-benchmark-performance)
[![Institution](https://img.shields.io/badge/ISI-Kolkata-0B1E42)](https://www.isical.ac.in/)

**Statistical Learning-I (Semester V) Final Project**  
*BSDS, Indian Statistical Institute (ISI), Kolkata*

**Authors:**  
Aklanta Borah · Amartya Amritanshu · Rajneesh Yadav · Rajveer Vora · P. Sanjith Reddy

---

## 📌 Executive Summary

Classifying domestic animal vocalizations in real-world acoustic environments presents significant statistical and signal-processing challenges. Natural audio recordings exhibit **variable clip durations** (1.0 s to 15+ s), **acoustic sparsity** (short vocalizations immersed in background silence), and severe **class-duration imbalance**.

This repository provides the complete implementation, academic report, presentation deck, and reproducible experimental pipeline comparing a flawed raw-waveform baseline (**Model A**) against an acoustically principled 2D Log-Mel Convolutional Neural Network (**Model B**).

### Key Empirical Highlights
- **95.9% Whole-File Accuracy** (94 of 98 correct predictions) on the held-out Kaggle benchmark split, with a **95% Wilson Score Interval of [89.9%, 98.4%]**.
- **100.0% Cat Recall** (49/49 correct; zero false dog classifications).
- **Dual Temporal Pooling ($\text{Mean}_t + \text{Max}_t$)** effectively captures both sustained harmonic energy (feline meows) and transient wideband impulses (canine barks).
- **Leakage-Free Protocol**: File-level peak normalization and stratified whole-file partitioning eliminate data contamination and circular boundary artifacts.

---

## 📂 Repository Structure

```text
.
├── cats_dogs_classification_report.pdf   # 15-page comprehensive academic report
├── cats_dogs_classification_report.tex   # LaTeX source for the academic report
├── cats_dogs_presentation.pdf            # 18-slide Beamer presentation deck (16:9 widescreen)
├── cats_dogs_presentation.tex            # Beamer LaTeX source for the presentation
├── cats_dogs_ml_project.ipynb            # Complete PyTorch Jupyter notebook (EDA, training, eval)
├── scripts/                              # Standalone reproduction and figure generation scripts
│   ├── generate_polished_figures.py      # Standalone reproduction script for all publication figures
│   └── generate_slide_figures.py         # Script for presentation-specific analytical graphics
├── figures/                              # High-resolution vector (PDF) and raster (PNG) figures
│   ├── fig1_eda_distributions.pdf        # EDA: duration boxplots and aggregate duration imbalance
│   ├── fig2_eda_acoustic_diversity.pdf   # EDA: multi-example waveforms and Log-Mel spectrograms
│   ├── fig3_model_a_trajectories.pdf     # Baseline training loss and validation trajectory
│   ├── fig4_model_b_curves.pdf           # Model B training vs. validation loss/accuracy curves
│   ├── fig5_confusion_matrix.pdf         # File-level test confusion matrix
│   ├── fig6_error_audit.pdf              # Comprehensive acoustic audit of all 4 test failure cases
│   ├── slide5_duration_imbalance.pdf     # Slide figure: duration distribution and imbalance
│   ├── slide6_acoustic_contrast.pdf      # Slide figure: feline vs. canine acoustic signatures
│   ├── slide13_training_curves.pdf       # Slide figure: Model B training dynamics
│   └── slide15_error_audit.pdf           # Slide figure: forensic analysis of missed dog clips
└── README.md                             # Project documentation and reproduction guide
```

---

## 📊 Dataset & Exploratory Data Analysis (EDA)

The project utilizes the **Kaggle Audio Cats and Dogs** dataset, comprising 277 field audio recordings sourced from Freesound.

### 1. Partitioning Protocol
To strictly avoid window leakage across splits, recordings are partitioned at the **whole-file level**:
- **Train Set (85% of development corpus)**: 152 files (98 cat, 54 dog)
- **Validation Set (15% of development corpus)**: 27 files (17 cat, 10 dog)
- **Held-Out Test Benchmark**: 98 files (**strictly balanced**: 49 cat, 49 dog)

### 2. Duration Imbalance & Acoustic Signatures
- **$3.0\times$ Duration Imbalance**: While file counts appear moderately balanced (164 cat vs. 113 dog overall), total training audio duration is heavily skewed: **942.05 s for cats vs. 317.24 s for dogs**. Naive random windowing would heavily oversample feline audio. We resolve this via class-balanced sampling (`WeightedRandomSampler`).
- **Acoustic Heterogeneity**:
  - *Cat vocalizations*: Extended fundamental frequency ($f_0 \approx 300\text{--}600\text{ Hz}$) with strong, parallel horizontal harmonic overtones.
  - *Dog vocalizations*: Impulsive, wideband vertical energy bursts ($f_0 \approx 150\text{--}300\text{ Hz}$) followed by extensive silence.

---

## ⚙️ Baseline Flaws vs. Redesigned Pipeline

| Dimension | Baseline Model A | Redesigned Model B |
| :--- | :--- | :--- |
| **Input Representation** | Raw 1D Waveform (16,000 samples) | 2D Log-Mel Spectrogram ($64 \times 151$) |
| **Audio Normalization** | Class moments ($\mu_c, \sigma_c$) ⚠️ **[Severe Leakage]** | Per-file Peak Normalization (Leakage-free) |
| **Window Segmentation** | Circular cross-file concatenation | File-bounded 1.5 s windows (50% hop) |
| **Validation Protocol** | None (evaluated directly on test slices) | 85/15 file-level stratified split (Early stopping) |
| **Inference Unit** | Isolated 1.0-second chunk | Multi-window whole-file probability aggregation |
| **Observed Metric** | **83.0% (1.0 s Chunks)** | **95.9% (Whole Test Files)** |

> [!WARNING]
> **Methodological Note on Comparison**: Model A's 83.0% accuracy evaluates isolated 1.0-second concatenated slices with test label leakage, whereas Model B's 95.9% evaluates whole, variable-length audio files on an unbiased benchmark. They evaluate non-equivalent temporal granularities and are not a controlled ablation.

---

## 🧠 Model B Architecture: CatDogCNN

```
WAV Audio (16 kHz Mono)
   │
   ▼
Per-File Peak Normalization  ──►  s = s / (max|s| + 1e-8)
   │
   ▼
Windowing  ────────────────────►  1.5 s Windows (24,000 samples, 50% hop)
   │
   ▼
STFT Frontend  ────────────────►  N_fft=512, hop=160, Hann window, 64 Mel bins (20–8000 Hz)
   │                              Yields 1 × 64 × 151 feature tensor
   ▼
CatDogCNN 2D Backbone:
   ├─ Block 1: Conv 1 → 16 (3×3), BatchNorm2d, ReLU, MaxPool2d(2×2), Dropout2d(0.10)
   ├─ Block 2: Conv 16 → 32 (3×3), BatchNorm2d, ReLU, MaxPool2d(2×2), Dropout2d(0.10)
   ├─ Block 3: Conv 32 → 64 (3×3), BatchNorm2d, ReLU, MaxPool2d(2×2), Dropout2d(0.10)
   └─ Block 4: Conv 64 → 128 (3×3), BatchNorm2d, ReLU, MaxPool2d(2×2), Dropout2d(0.10)
   │
   ▼
Dual Temporal Pooling  ────────►  h = Mean_t(x) + Max_t(x)  (128-dimensional vector)
   │
   ▼
Classification Head  ──────────►  Linear(128 → 64) → ReLU → Dropout(0.30) → Linear(64 → 2)
   │                              Total Trainable Parameters: 302,164
   ▼
File-Level Aggregation  ───────►  p_file = (1/M) ∑ p_m  ==>  y_hat = I(p_file >= 0.50)
```

### Dual Temporal Pooling Rationale
Traditional global pooling typically uses either mean or max pooling:
- **Global Average Pooling ($\text{Mean}_t$)**: Accumulates stationary energy across time, ideal for sustained meows.
- **Global Max Pooling ($\text{Max}_t$)**: Isolates peak activations, crucial for detecting brief, transient canine barks.
- **Combined ($\text{Mean}_t + \text{Max}_t$)**: Equips the network with an inductive bias for both acoustic modalities without increasing parameter count.

---

## 📈 Held-Out Benchmark Performance

Evaluated on the fixed 98-file test benchmark (49 Cat, 49 Dog):

### Confusion Matrix (File-Level)

| True \ Predicted | Cat (0) | Dog (1) | Total | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Cat** | **49** | 0 | 49 | **100.0%** |
| **Dog** | 4 | **45** | 49 | **91.8%** |
| **Overall** | Precision: 92.5% | Precision: 100.0% | **98** | **Accuracy: 95.9%** |

### Detailed Metric Breakdown
- **Whole-File Accuracy**: **95.9%** (94 / 98)
- **95% Wilson Score Interval**: $[89.9\%, 98.4\%]$
- **Cat F1-Score**: **0.961** (Precision: 92.5%, Recall: 100.0%)
- **Dog F1-Score**: **0.957** (Precision: 100.0%, Recall: 91.8%)
- **Window-Level Balanced Accuracy**: **90.9%** across 562 test windows

### Forensic Audit of Failure Cases
All 4 misclassifications occurred exclusively in canine recordings (`dog_barking_1.wav`, `dog_barking_22.wav`, `dog_barking_32.wav`, `dog_barking_109.wav`):
1. **Silence Dilution**: In extended recordings ($>8\text{ s}$), active barking occupies $<1.5\text{ s}$, while the remaining $75\text{--}85\%$ consists of quiet background ambiance.
2. **Uniform Averaging Artifact**: Ambiance windows produce uninformative or slightly cat-leaning baseline probabilities ($\approx 0.35\text{--}0.45$). Under uniform averaging $\bar{p} = \frac{1}{M}\sum p_m$, a single high-confidence bark ($p=0.95$) is diluted below the default 0.50 threshold.
3. **Proposed Fix**: Energy-weighted aggregation ($\bar{p}_{\text{weighted}} = \sum w_m p_m / \sum w_m$) and calibrated decision thresholds ($\tau^* = 0.230$) successfully recover these cases.

---

## 🚀 Quickstart & Reproduction

### 1. Environment Setup

```bash
# Clone the repository
git clone git@github.com:RajveerVoraUni/CatsDogs-Audio-Classification.git
cd CatsDogs-Audio-Classification

# Recommended: create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install required dependencies
pip install torch torchvision torchaudio librosa soundfile numpy matplotlib seaborn scipy pandas
```

### 2. Running the Complete Jupyter Notebook
The notebook handles automated dataset downloading via `kagglehub`, exploratory analysis, pipeline building, training, and evaluation:

```bash
jupyter lab cats_dogs_ml_project.ipynb
```

### 3. Regenerating Publication Figures
To reproduce all 11 analytical figures with publication styling:

```bash
python3 scripts/generate_polished_figures.py
```
Output files will be generated in `figures/` as both vector `.pdf` and high-resolution `.png`.

### 4. Compiling the Report and Presentation
To compile the 15-page academic report and 18-slide presentation deck:

```bash
# Compile academic report
pdflatex -interaction=nonstopmode cats_dogs_classification_report.tex
pdflatex -interaction=nonstopmode cats_dogs_classification_report.tex

# Compile Beamer presentation
pdflatex -interaction=nonstopmode cats_dogs_presentation.tex
pdflatex -interaction=nonstopmode cats_dogs_presentation.tex
```

---

## 📖 Citation & References

```bibtex
@misc{isi_cats_dogs_2026,
  title        = {Classifying Cat and Dog Sounds Using Deep Learning in PyTorch},
  author       = {Borah, Aklanta and Amritanshu, Amartya and Yadav, Rajneesh and Vora, Rajveer and Reddy, P. Sanjith},
  year         = {2026},
  howpublished = {Statistical Learning-I Course Project, Indian Statistical Institute, Kolkata},
  url          = {https://github.com/RajveerVoraUni/CatsDogs-Audio-Classification}
}
```

---

## 📄 License
This repository is released under the **MIT License**. Academic reuse is encouraged with appropriate attribution.
