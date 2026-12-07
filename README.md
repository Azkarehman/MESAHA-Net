<div align="center">

# MESAHA-Net

### Multi-Encoder Self-Adaptive Hard Attention Network with Maximum Intensity Projections for Lung Nodule Segmentation

[![Journal](https://img.shields.io/badge/Computers%20in%20Biology%20and%20Medicine-2025-0A66C2?style=for-the-badge)](#-citation)
[![arXiv](https://img.shields.io/badge/arXiv-2304.01576-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2304.01576)

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Task](https://img.shields.io/badge/Task-Lung%20nodule%20segmentation-2E8B57?style=flat-square)
![Data](https://img.shields.io/badge/Data-LIDC--IDRI%20%7C%20LNDb-6A5ACD?style=flat-square)

Muhammad Usman, **Azka Rehman**, Abd Ur Rehman, Abdullah Shahid, Tariq Mahmood Khan, Imran Razzak, Minyoung Chung, Yeong-Gil Shin

</div>

---

## 🫁 Overview

Accurate lung nodule segmentation in CT is essential for early lung cancer diagnosis, but nodules vary widely in size, shape and texture, and many sit next to vessels or the pleura.

**MESAHA-Net** tackles this with three ideas:

| | |
|---|---|
| 🔀 **Multi-encoder input** | Three parallel encoders read the **CT slice**, a **forward MIP** and a **backward MIP**, so the network sees 3D context from a 2D slice. |
| 🎯 **Self-adaptive hard attention** | An ROI from a CAD / detection system guides attention to the nodule, avoiding the errors that come from cropping and rescaling. |
| ⚡ **Lightweight** | Designed for clinical use: small model and fast per-slice inference. |

---

## 🏗️ Architecture

<p align="center">
  <img src="fig/MESHA_Net.png" alt="MESAHA-Net architecture" width="760"/>
</p>

Features from the three encoders are fused through skip connections. Attention gates in the decoder, guided by the CAD/ROI input, highlight the nodule region and suppress background before the final sigmoid mask.

<p align="center">
  <img src="fig/img.png" alt="Qualitative results" width="760"/>
</p>

---

## 📊 Results

Results as reported in the paper:

| Dataset | DSC (%) | Sensitivity (%) | PPV (%) |
|---|---|---|---|
| **LIDC-IDRI** | **88.27 ± 7.42** | 92.88 ± 9.54 | 86.95 ± 11.29 |
| **LNDb** | 82.17 | 85.96 | 86.57 |

| Efficiency | |
|---|---|
| Parameters | ~0.44M |
| Inference time | ~48 ms per slice |

MESAHA-Net outperforms Res-UNet, DEHA-Net, CMSF and other baselines while staying fast and light.

---

## 📁 Repository Structure

```
MESAHA-Net/
├── model.py          # MESAHA-Net (multi-input attention U-Net)
├── DataGen.py        # Keras Sequence data generator
├── train.py          # Training script
├── evaluate.py       # Evaluation (DSC, sensitivity, PPV)
├── utils.py          # Metrics
├── requirements.txt
└── fig/              # Figures
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Azkarehman/MESAHA-Net.git
cd MESAHA-Net
pip install -r requirements.txt
```

---

## 🗂️ Data Preparation

The generator expects one `.npy` file per training sample, of shape **256 × 256 × 5**:

| Channel | Content |
|---|---|
| 0 | CT slice |
| 1 | Forward MIP |
| 2 | Backward MIP |
| 3 | CAD / ROI map |
| 4 | Ground-truth nodule mask |

Put them in separate folders, for example:

```
data/
├── train/  *.npy
├── valid/  *.npy
└── test/   *.npy
```

LIDC-IDRI is available from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/) and LNDb from the [LNDb challenge](https://lndb.grand-challenge.org/).

---

## 🚀 Usage

**Train**

```bash
python train.py --train_dir data/train --valid_dir data/valid \
                --epochs 300 --batch_size 15 --weights mesaha_net.weights.h5
```

**Evaluate**

```bash
python evaluate.py --test_dir data/test --weights mesaha_net.weights.h5
```

The evaluation script reports **Dice (DSC)**, **sensitivity** and **PPV**.

---

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{usman2025mesaha,
  title   = {Multi-encoder self-adaptive hard attention network with maximum intensity projections for lung nodule segmentation},
  author  = {Usman, Muhammad and Rehman, Azka and Rehman, Abd Ur and Shahid, Abdullah and Khan, Tariq Mahmood and Razzak, Imran and Chung, Minyoung and Shin, Yeong-Gil},
  journal = {Computers in Biology and Medicine},
  volume  = {197},
  pages   = {111059},
  year    = {2025}
}
```

---

## 🔗 Related Work

- **DEHA-Net** — Dual-encoder hard attention network with an adaptive ROI mechanism for lung nodule segmentation (*Sensors*, 2023)
- **MEDS-Net** — Multi-encoder self-distilled network with bidirectional MIP fusion for lung nodule detection (*Engineering Applications of AI*, 2024)

---

<div align="center">
<sub>⭐ If this repository helps your research, please consider giving it a star!</sub>
</div>
