# Indoor Scene Style Classification

A deep learning project that classifies indoor spaces into 17 interior design styles using computer vision. Four different architectures were implemented and compared, with a Vision Transformer (ViT) achieving the best performance.

---

## Project Overview

Given an image of an indoor room, the model predicts the interior design style from 17 categories:

`asian` · `boho` · `coastal` · `contemporary` · `craftsman` · `eclectic` · `farmhouse` · `french-country` · `industrial` · `mediterranean` · `minimalist` · `modern` · `scandinavian` · `shabby-chic-style` · `southwestern` · `tropical` · `victorian`

This was a Kaggle competition task: [nn-26-scene-style-classification](https://www.kaggle.com/competitions/nn-26-scene-style-classification).

---

## Model Architectures

Four models were built and trained **from scratch** (or fine-tuned from pretrained weights):

| Model | Framework | Key Design Choices | Notes |
|---|---|---|---|
| `cnn.py` | PyTorch | Custom 8-layer CNN (`ManualNet`), SiLU activations, MixUp + CutMix | Baseline model |
| `customb0.py` | PyTorch | EfficientNet-B0 + CBAM attention (channel + spatial), built from scratch | Two-phase training |
| `mobilenet.py` | TensorFlow/Keras | MobileNet-style with depthwise separable convs + SE blocks + residual connections | Lightweight |
| `vision_transformer.py` | PyTorch | ViT-Base/16, pretrained weights from `timm`, full fine-tuning | **Best accuracy** |

---

## Repository Structure

```
├── cnn.py                  # Custom CNN (ManualNet)
├── customb0.py             # Custom EfficientNet-B0 + CBAM
├── mobilenet.py            # Custom MobileNet-like (TensorFlow)
├── vision_transformer.py   # Vision Transformer (ViT-Base/16)
├── script.py               # Inference script for ViT (local use)
└── README.md
```

> **Note:** The `.ipynb` notebook versions of each model are also included and are the primary training files. The `.py` files are exported equivalents.

---

## Technical Details

### Data & Preprocessing

- **Train/Val split:** Stratified (85% / 15%) to preserve class balance
- **Image size:** 224×224 (ViT, MobileNet) · 240×240 (CustomB0) · 300×300 (CNN)
- **Normalization:** ImageNet mean/std (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`)

### Augmentation Strategy

- Random resized crop, horizontal/vertical flips, rotation
- Color jitter (brightness, contrast, saturation, hue)
- Random perspective distortion
- AutoAugment (ImageNet policy)
- Random erasing / Cutout
- MixUp (α=0.4) and CutMix (α=1.0) — applied per-batch during training
- Gaussian noise injection (CNN model)
- CLAHE contrast enhancement (CNN model, requires OpenCV)

### Handling Class Imbalance

- `WeightedRandomSampler` (ViT) — oversamples minority classes during training
- `compute_class_weight` with `CrossEntropyLoss(weight=...)` (CustomB0)
- Per-class dataset balancing with `tf.data.Dataset.sample_from_datasets` (MobileNet)

### Training Setup

| Component | CNN | CustomB0 | MobileNet | ViT |
|---|---|---|---|---|
| Optimizer | AdamW | AdamW | Adam | AdamW |
| Scheduler | CosineAnnealing | OneCycleLR | CosineDecay | Cosine w/ warmup |
| Label Smoothing | 0.1 | 0.1 | 0.1 | ✗ |
| Mixed Precision | ✗ | ✓ | ✓ (float16) | ✓ |
| Early Stopping | ✓ | ✓ | ✓ | ✓ |
| Epochs | 50 | 50 + 10 FT | 50 | 50 |

### Vision Transformer — Best Model

- Base architecture: `vit_base_patch16_224` (768-dim, 12 heads, 12 layers)
- Weights initialized from `timm` pretrained model
- Two-phase fine-tuning: head-only (2 epochs) → full model (remaining epochs)
- Cosine LR schedule with 3% linear warmup
- Weighted random sampling to handle class imbalance

---

## Running Inference (ViT)

Use `script.py` for local inference on a folder of test images:

```bash
python script.py
```

Configure the paths at the top of the file:

```python
WEIGHTS_PATH = "path/to/best_vit_finetuned_full.pth"
TEST_FOLDER  = "path/to/test/images"
OUTPUT_CSV   = "predictions.csv"
```

The script outputs a `predictions.csv` with columns `ImageName` and `ClassLabel`.

---

## Requirements

### PyTorch models (CNN, CustomB0, ViT)

```
torch
torchvision
timm
scikit-learn
numpy
pandas
Pillow
opencv-python
einops        # ViT only
```

### TensorFlow model (MobileNet)

```
tensorflow>=2.x
numpy
pandas
scikit-learn
Pillow
```

---

## Results

| Model | Val Accuracy | Kaggle Score |
|---|---|---|
| Vision Transformer (ViT-Base/16) | 48.10% | ~36.5% |
| Custom EfficientNet-B0 + CBAM | 34.32% | ~24% |
| Custom CNN (ManualNet) | 33.47% | ~23% |
| MobileNet-style (TF) | 29.17% | ~22% |

The Vision Transformer achieved the best results across both validation accuracy and Kaggle leaderboard score, outperforming the next best model by ~14 percentage points. Its advantage comes from pretrained ImageNet representations and global self-attention, which captures long-range spatial relationships in room images that local convolutional filters cannot.

---

## Notes

- All models were developed and trained on Google Colab (GPU runtime).
- Notebooks include data download via Kaggle API — you will need a `kaggle.json` credentials file.
- Checkpoints are saved during training and support auto-resume if a run is interrupted.
