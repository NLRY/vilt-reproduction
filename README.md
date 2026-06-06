# ViLT Reproduction

[![Paper](https://img.shields.io/badge/Paper-ICML%202021-blue)](https://arxiv.org/abs/2102.03334)
[![Model](https://img.shields.io/badge/HuggingFace-ViLT-orange)](https://huggingface.co/dandelin)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

**ViLT: Vision-and-Language Transformer Without Convolution or Region Supervision**

Kim et al. (Kakao Enterprise), ICML 2021 (Oral Presentation)

This repository contains a complete reproduction of the ViLT paper on a single NVIDIA RTX 3060 (6GB) laptop GPU, including:
- Three downstream task inference demos (VQA, Image-Text Retrieval, NLVR2)
- VQA fine-tuning with RandAugment ablation (small-scale PoC + full 15K training)
- Fully annotated source code
- Detailed reproduction report

---

## Quick Start

### 1. Environment Setup

```bash
conda create -n vilt_env python=3.10 -y
conda activate vilt_env
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.48.0 pillow requests tqdm einops
```

### 2. Run Demos

```bash
# Visual Question Answering
python demo_vqa.py

# Image-Text Retrieval
python demo_retrieval.py

# NLVR2 Visual Reasoning (fully annotated)
python demo_nlvr2.py
```

---

## Reproduction Results

### Environment

| Item | Spec |
|------|------|
| Python | 3.10.20 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 4.48.0 |
| GPU | NVIDIA GeForce RTX 3060 Laptop (6 GB) |
| CUDA | 12.4 (driver 13.2) |

### VQA (Visual Question Answering)

| Image | Question | Answer | Time |
|-------|----------|--------|------|
| cats on couch | How many cats are there? | **2** | 30.5 ms |
| cats on couch | What color is the couch? | **pink** | 30.5 ms |

Model: `dandelin/vilt-b32-finetuned-vqa` (117.6M params with classification head;
87.4M is the backbone only, task-specific heads add parameters)

### Image-Text Retrieval

Both test cases correctly ranked the matching caption #1 with clear score margins.

Model: `dandelin/vilt-b32-finetuned-coco` (111.6M params)

### NLVR2 (Visual Reasoning)

| Statement | Prediction | Confidence |
|-----------|------------|------------|
| "Both images show the same scene." | True | 0.572 |
| "Both images contain exactly two cats." | False | 0.722 |
| "The left image contains at least one cat." | True | **0.9995** |
| "The left image shows a vehicle on a street." | True | **0.9997** |
| "Both images were taken indoors." | False | 0.978 |

**5/5 correct** · Model: `dandelin/vilt-b32-finetuned-nlvr2` (114.0M params)

### Inference Speed

| Model | GPU | Time |
|-------|-----|------|
| ViLT-B/32 (paper) | V100 | ~15 ms |
| ViLT-B/32 (ours) | RTX 3060 Laptop | 30–85 ms |
| UNITER-base (paper) | V100 | ~900 ms |
| OSCAR/VinVL (paper) | V100 | ~650–900 ms |

---

## Project Structure

```
vilt-reproduction/
├── README.md                   # This file
├── REPRODUCTION_REPORT.md      # Detailed reproduction report
├── requirements.txt            # Python dependencies
├── demo_vqa.py                 # VQA inference demo (~60 lines)
├── demo_retrieval.py           # Image-text retrieval demo (~50 lines)
├── demo_nlvr2.py               # NLVR2 visual reasoning (~280 lines, fully annotated)
└── train_vqa.py                # VQA fine-tuning (BCE loss, RandAugment, mixed precision)
```

---

## Architecture

ViLT replaces the heavy CNN backbone (Faster R-CNN) with a simple linear patch projection, making visual embedding as lightweight as word embedding lookup.

```
Image → Patch Projection (32x32) → [v] embeddings
Text  → Token Embedding          → [t] embeddings
         ↓
[v; t] → Transformer Encoder ×12 (Pre-LN, ViT-B initialized)
         ↓
    Task-specific Head → VQA / Retrieval / NLVR2
```

- **87.4M** total parameters (patch projection: only **2.4M**)
- **Pre-LayerNorm** (unlike BERT Post-LN)
- Text embeddings learned **from scratch** (not from BERT)

---

## Paper Alignment

> **Disclaimer**: ✓ marks for architecture indicate these properties are inherited from
> HuggingFace pre-trained weights — confirmed by code inspection, not re-verified by training.
> Qualitative demos confirm output format/direction, not benchmark-level performance.

| Claim | Verified | Level |
|-------|----------|-------|
| ViLT-B/32 backbone (87.4M params) | ✓ (backbone only; task heads add params) | Architecture |
| Patch projection (2.4M params) | ✓ | Architecture |
| Pre-LN Transformer | ✓ (HF weight) | Architecture |
| ViT-B/32 weight initialization | ✓ (HF weight) | Architecture |
| VQA output quality | ✓ (qualitative demo) | Qualitative |
| Image-text retrieval cross-modal scoring | ✓ (qualitative demo) | Qualitative |
| NLVR2 pair method | ✓ (qualitative demo) | Qualitative |
| VQA fine-tuning + RandAugment | **+5.7pp (15K samples, 10 epochs)** | **Quantitative** |
| Inference speed (15ms V100 → 30ms RTX3060) | ✓ (consistent order of magnitude) | Qualitative |

---

## Citation

```bibtex
@inproceedings{kim2021vilt,
  title={ViLT: Vision-and-Language Transformer Without Convolution or Region Supervision},
  author={Kim, Wonjae and Son, Bokyung and Kim, Ildoo},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2021}
}
```

## License

Apache 2.0 — same as the official [dandelin/ViLT](https://github.com/dandelin/ViLT) repository.
