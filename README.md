# Deep Learning-Based Retinal OCT-C8 Disease Classification

This repository contains the implementation and systematic evaluation of Deep Learning architectures (MLP, CNN, and Capsule Networks) for classifying 8 different retinal diseases using Optical Coherence Tomography (OCT) images. 

The project strictly follows a **Controlled Experiment Design**, ensuring that any performance variance is directly attributed to an isolated parameter change.

## 🛠️ Data Preprocessing & Augmentation Pipeline
To improve model robustness and address noise in raw OCT images, a comprehensive preprocessing and data augmentation pipeline was implemented:

| Operation | Implementation Details | Purpose |
| :--- | :--- | :--- |
| **Denoising** | `GaussianBlur` (k=3, σ=0.1-1.0) | Applied across all splits to reduce inherent OCT sensor noise. |
| **Resizing & Cropping** | `Resize(244)` + `RandomCrop(224)` | Introduces scale and translation invariance. |
| **Flipping** | `HorizontalFlip` + `VerticalFlip(p=0.2)` | Simulates diverse retinal orientations. |
| **Color Alteration** | `ColorJitter(0.15, 0.15)` | Augments intensity variations across different OCT devices. |
| **Normalization** | `ImageNet Normalize` | Standardizes pixel distributions. |

---

## 🔬 Controlled Experiment Design

To evaluate the impact of different hyperparameters and architectural choices, experiments were structured into isolated series.

### 1. MLP Series A: Optimizer Optimization
*All other parameters (Architecture: 1024→512→128→8, Activation: ReLU, Scheduler: StepLR) are kept constant.*

| Experiment | Optimizer | Learning Rate / Momentum |
| :--- | :--- | :--- |
| **A1** | **Adam** | lr=1e-3 |
| **A2** | **SGD** | lr=1e-2, m=0.9 |
| **A3** | **RMSprop** | lr=1e-3 |

### 2. MLP Series B: Activation Function Optimization
*Using the best optimizer from Series A (Adam), only the activation function is modified.*

| Experiment | Activation | Optimizer | Scheduler |
| :--- | :--- | :--- | :--- |
| **B1** | **ReLU** | Adam (lr=1e-3) | StepLR(10, 0.1) |
| **B2** | **Tanh** | Adam (lr=1e-3) | StepLR(10, 0.1) |
| **B3** | **LeakyReLU (α=0.1)** | Adam (lr=1e-3) | StepLR(10, 0.1) |

### 3. CNN Ablation Study: Impact of Regularization
*The base architecture (3x3 kernels, 3 layers) remains constant to measure the individual and combined contributions of normalization and dropout layers.*

| Experiment | BatchNorm | Dropout | Purpose |
| :--- | :--- | :--- | :--- |
| **C1** | None | None | Baseline Reference |
| **C2** | Yes | None | Isolate the individual contribution of BatchNorm |
| **C3** | Yes | Yes (p=0.3) | Measure combined impact of BN + Dropout |

---

## 🚀 Capsule Network (CapsNet) Optimizations
The CapsNet implementation was significantly refined to ensure stable convergence and efficient dynamic routing:

* **Filter Optimization:** Reduced Conv1 filters from 256 to 64, decreasing the output capsules from ~40,000 to ~10,000. This structural change optimizes the dynamic routing algorithm's computational efficiency.
* **Stable Convergence:** Migrated to the `AdamW` optimizer (lr=1e-3) and fixed double-sampling weight initialization bugs, resolving early-epoch stagnation issues.

---

## 📊 Data Quality & Leakage Prevention
* **Class Distribution Check:** Extracted detailed cross-validation split percentages (Train: 76.7%, Val: 11.7%, Test: 11.7%) to ensure balanced representation.
* **Leakage Warning:** Detailed docstrings and notebook markdown cells are provided to document the mitigation of data leakage risks, specifically concerning augmented instances crossing into validation/test sets.