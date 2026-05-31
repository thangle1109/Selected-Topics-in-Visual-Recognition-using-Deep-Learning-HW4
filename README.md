# Homework 4: Image Restoration

**StudentID**: 414540003  
**Name**: Le Quang Thang

---

## 📝 Introduction

This project implements **PromptIR** [PromptIR](https://arxiv.org/abs/2306.13090), an all-in-one blind image restoration framework, for restoring images degraded by **rain** and **snow**. Instead of training separate models for different degradation types, a single unified network is trained to handle both deraining and desnowing through prompt-based guidance.

To further improve restoration quality, I extend the original PromptIR framework with an **edge-aware loss**, which encourages the model to preserve important structural details such as object boundaries, textures, and fine image edges. This is especially useful for weather-related degradations, where rain streaks and snow particles can obscure local structures and reduce visual clarity.

In addition, I explore several training and inference strategies to improve performance, including stronger data augmentation, different patch sizes, loss-function modifications, tiled inference settings, and extended training. The final model achieves strong restoration performance on the public test set and reaches **Top 5** on the leaderboard.

Key contributions:
- Implemented a unified PromptIR-based model for joint deraining and desnowing.
- Added an edge-aware loss to enhance structural preservation and perceptual quality.
- Conducted ablation studies on augmentation, patch size, loss design, and inference strategies.
- Achieved a public test PSNR of **32.75 dB** and ranked **Top 5** on the leaderboard.

---

## ⚙️ How to Install

```bash
# Recommended: create conda environment
conda env create -f environment.yml
```

After creating the environment, activate it with:

```bash
conda activate hw4
```

> Note: If your environment name is different from `hw4`, please replace it with the correct name defined in `environment.yml`.

---

## 📁 Project Structure

```bash
HW4/
├── data/                   # Dataset files and preprocessing scripts
├── train.py                # Main training script PrompIR
├── train_aux_classifier.py # Main training script with aux classifier
├── train_charbonnier_loss.py # Main training script with charbonnier loss
├── train_wavelet_loss.py   # Main training script with wavelet loss
├── train_final.py          # Main training script with combined
├── demo.py                 # Inference script
├── demo_TTA.py                 # Inference script with TTA
├── run.sh                  # Training bash script
├── test.sh                 # Inference and submission-generation bash script
├── utils/                  # Supporting modules: loss, scheduler, dataset utilities, etc.
├── net/                    # PromptIR model implementation
├── train_ckpt/             # Saved checkpoints
├── output/                 # Saved restoration results
├── perform.png             # Leaderboard / performance screenshot
└── README.md               # Project documentation
```

---

## 🚀 Training

To train the model, simply run the provided bash script:

```bash
bash run.sh
```

The script launches the full training pipeline with the predefined configuration, including multi-GPU training, data augmentation, optimizer settings, and checkpoint saving.

---

## 🔍 Inference

To run inference on the test images, save the restored outputs, and generate the required submission file, run:

```bash
bash test.sh
```

The script performs restoration using the trained checkpoint and prepares the final `.npz` file for submission.

---

## 📈 Performance Snapshot

- Public Test PSNR: **32.75 dB**
- Leaderboard Ranking: **Top 5**

<p align="center">
  <img src="perform.png" alt="Image Restoration performance" width="600"/>
</p>

---

## 🧪 Experimental Summary

The final model is based on PromptIR and improves restoration quality through multiple training and inference refinements. The main improvements include:

- **Unified deraining and desnowing** using a single PromptIR model.
- **Edge-aware loss** for better structural preservation.
- **Strong data augmentation** to improve generalization.
- **Larger patch size** to provide richer spatial context.
- **Improved inference strategy**, including tiled inference and blending.
- **Extended training** to further improve convergence and public test performance.

These modifications allow the model to better remove rain streaks and snow occlusions while preserving textures, boundaries, and image details.

---

## 📚 References

[1] Vaishnav Potlapalli, Syed Waqas Zamir, Salman Khan, and Fahad Shahbaz Khan.  
**PromptIR: Prompting for All-in-One Blind Image Restoration.**  
arXiv preprint arXiv:2306.13090, 2023.  
[https://arxiv.org/abs/2306.13090](https://arxiv.org/abs/2306.13090)
