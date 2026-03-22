# ML-ConvNet: A Compact and Interpretable Multi-Source Framework for Heterogeneous Medical Image Classification

[![Python](https://img.shields.io/badge/Python-3.12.3-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Official repository for the paper:

> **A Compact and Interpretable Multi-Source Framework for Heterogeneous Medical Image Classification**
> Williams Ayivi, Xiaoling Zhang, Wisdom Xornam Ativi, Francis Sam
> University of Electronic Science and Technology of China | Vienna University of Economics and Business
> *Scientific Reports* (under review)

---

## Overview

ML-ConvNet is an ultra-lightweight convolutional architecture (~4.2K parameters) designed for
heterogeneous medical image classification across independent multi-source imaging cohorts.
The framework operates without requiring paired or co-registered multi-modal data, making it
suitable for realistic fragmented clinical data ecosystems.

### Key components

| Component | Description | Parameters |
|-----------|-------------|------------|
| MBRConv | Multi-Branch Re-parameterized Convolution | ~912 per block |
| IWO | Incremental Weight Optimization strategy | 0 (training only) |
| FST | Feature Self-Transformation module | ~72 |
| HDPA | Hierarchical Dual-Path Attention | ~60 |
| LVW | Local Variance Weighted loss | 0 (training only) |

**Total inference parameters:** 4,230 (for K=4 classes)
**FLOPs:** 924M at 512x512 input resolution
**Inference latency:** 2.3 ms (CPU) | 0.21 ms (GPU) | 6.1 ms (Snapdragon 888)

---

## Datasets

Three publicly available benchmark datasets are used. Each is evaluated independently.

| Modality | Dataset | Classes | Samples | Imbalance |
|----------|---------|---------|---------|-----------|
| Brain MRI | [Nickparvar Brain Tumor MRI](https://doi.org/10.34740/kaggle/dsv/14832123) | 4 (Glioma, Meningioma, Pituitary, Normal) | 7,023 | Balanced |
| Lung CT | [IQ-OTH/NCCD](https://doi.org/10.34740/kaggle/ds/672399) | 3 (Malignant, Benign, Normal) | 1,097 | High (benign minority) |
| Chest X-ray | [Guangzhou Pediatric Pneumonia](https://data.mendeley.com/datasets/rscbjbr9sj/2) | 2 (Pneumonia, Normal) | 5,856 | Moderate |

Download each dataset and place under `data/` as follows:

data/
├── mri/
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Testing/
├── ct/
│   ├── Malignant cases/
│   ├── Benign cases/
│   └── Normal cases/
└── xray/
├── train/
│   ├── PNEUMONIA/
│   └── NORMAL/
└── test/


---

## Installation
```bash
git clone https://github.com/W-ayivi/ML-ConvNet.git
cd ML-ConvNet
pip install -r requirements.txt
```

---

## Repository Structure

ML-ConvNet/
├── models/
│   ├── mbrconv.py          # Multi-Branch Re-parameterized Convolution + IWO
│   ├── fst.py              # Feature Self-Transformation module
│   ├── hdpa.py             # Hierarchical Dual-Path Attention
│   └── mlconvnet.py        # Full network definition (skeleton)
├── losses/
│   └── lvw_loss.py         # Local Variance Weighted loss
├── utils/
│   ├── reparameterize.py   # Structural re-parameterization utility
│   └── preprocessing.py    # Modality-specific preprocessing pipelines
├── evaluation/
│   ├── metrics.py          # Classification metrics
│   └── intervals.py        # CI, PI, TI computation
├── data/
│   └── dataset.py          # Dataset loaders
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── requirements.txt
└── README.md


---

## Preprocessing

All inputs are standardized to 512x512x3. Single-channel acquisitions (MRI, CT)
are replicated across three channels. No modality identity label is passed as a
conditioning signal at any stage.

| Modality | Pipeline |
|----------|----------|
| MRI | N4ITK bias correction, skull stripping, in-mask z-score, 3-channel replication |
| CT | HU windowing [-1000, 400], scale to [0,1], lesion-centric sampling |
| X-ray | CLAHE, median filtering, global z-score (fallback min-max), pad to square |

On-the-fly augmentation during training: elastic warping, random rotation, Gaussian noise.
Minibatches are constructed via round-robin sampling across cohorts to maintain
approximate modality balance. Missing modality inputs are replaced by zero tensors.

---

## Training
```bash
python train.py --modality mri   --data_dir data/mri   --epochs 100 --batch_size 32 --lr 1e-4
python train.py --modality ct    --data_dir data/ct    --epochs 100 --batch_size 32 --lr 1e-4
python train.py --modality xray  --data_dir data/xray  --epochs 100 --batch_size 32 --lr 1e-4
```

### Training configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Batch size | 32 |
| Epochs | 100 |
| Weight initialization | Xavier uniform |
| Validation | 10-fold stratified cross-validation (patient-level) |
| Framework | PyTorch v2.x, Python 3.12.3 |
| GPU | NVIDIA RTX 4060 (8GB VRAM) |

Structural re-parameterization is applied after training completion within each fold.
Numerical equivalence between training-phase and inference-phase outputs is verified
with maximum absolute deviation below 1e-6.

---

## Evaluation
```bash
python evaluate.py --modality mri --checkpoint checkpoints/mri_fold1.pth --data_dir data/mri
```

Metrics reported per fold: Accuracy, Precision, Recall, F1-score, MCC, Cohen's kappa, AUC.
Aggregate statistics: mean +/- SD, 95% CI, 95% PI, 95/95 TI across 10 folds.

---

## Results

### MRI Brain Tumor

| Metric | Mean +/- SD | 95% CI |
|--------|-------------|--------|
| Accuracy | 0.982 +/- 0.002 | [0.981, 0.983] |
| Macro F1 | 0.980 +/- 0.002 | [0.979, 0.981] |
| MCC | 0.973 +/- 0.002 | [0.972, 0.974] |
| AUC | 0.996 +/- 0.001 | [0.995, 0.997] |

### CT Lung Nodule

| Metric | Mean +/- SD | 95% CI |
|--------|-------------|--------|
| Accuracy | 0.949 +/- 0.003 | [0.947, 0.951] |
| Macro F1 | 0.933 +/- 0.003 | [0.931, 0.935] |
| MCC | 0.918 +/- 0.003 | [0.916, 0.920] |
| AUC | 0.972 +/- 0.002 | [0.971, 0.973] |

### Chest X-ray

| Metric | Mean +/- SD | 95% CI |
|--------|-------------|--------|
| Accuracy | 0.958 +/- 0.002 | [0.957, 0.959] |
| Macro F1 | 0.950 +/- 0.002 | [0.949, 0.951] |
| MCC | 0.940 +/- 0.003 | [0.938, 0.942] |
| AUC | 0.978 +/- 0.002 | [0.977, 0.979] |

---

## Citation
```bibtex
@article{ayivi2025mlconvnet,
  title={A Compact and Interpretable Multi-Source Framework for Heterogeneous Medical Image Classification},
  author={Ayivi, Williams and Zhang, Xiaoling and Ativi, Wisdom Xornam and Sam, Francis},
  journal={Scientific Reports},
  year={2025},
  note={Under review}
}
```

---

## Acknowledgements

The core architectural design of ML-ConvNet is inspired by the MobileIE framework
(Yan et al., ICCV 2025). We thank the authors for making their work publicly available.

---

## License

MIT License. See LICENSE for details.

---

## Contact

Williams Ayivi — w.ayivi@std.uestc.edu.cn
Xiaoling Zhang — xlzhang@uestc.edu.cn




