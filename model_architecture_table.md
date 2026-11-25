# Model Architecture and Training Configuration

| Parameter | Value | Source |
|-----------|-------|--------|
| **Architecture** | EfficientNetB0 | `ml/config.yaml:21` / `ml/train.py:35` |
| **Pretrained weights** | ImageNet | `ml/train.py:50,61` |
| **Input image size** | 224 × 224 pixels (RGB) | `ml/config.yaml:9` / `ml/train.py:55` |
| **Classification head** | GlobalAveragePooling2D → Dropout(0.5) → Dense(10, softmax) | `ml/train.py:67-69` |
| **Number of output classes** | 10 | `ml/config.yaml:34-44` / `ml/train.py:56` |
| **Class order** | durian, gerutu, jelutong, keranji, keruing, machang, medang, perupok, sesendok, sinpoh | `ml/config.yaml:34-44` |
| **Initial training (Stage 1)** | Frozen backbone (all backbone layers frozen, BatchNorm kept frozen) | `ml/train.py:64,170-177` |
| **Fine-tuning (Stage 2)** | Top 40 backbone layers unfrozen (BatchNorm layers kept frozen) | `ml/config.yaml:23` / `ml/train.py:73-78,179-193` |
| **Optimiser** | Adam (both stages) | `ml/train.py:82-83` |
| **Learning rate (Stage 1)** | 1 × 10⁻³ (0.001) | `ml/config.yaml:14` |
| **Learning rate (Stage 2)** | 5 × 10⁻⁶ (0.000005) | `ml/config.yaml:15` |
| **Batch size** | 32 | `ml/config.yaml:10` |
| **Epochs (Stage 1)** | 30 (with early stopping patience=5) | `ml/config.yaml:18` / `ml/train.py:173,92-93` |
| **Epochs (Stage 2)** | 20 (with early stopping patience=5) | `ml/config.yaml:19` / `ml/train.py:180,188` |
| **Early stopping** | Yes — monitor `val_loss`, patience=5, restore_best_weights=True | `ml/train.py:92-94` |
| **Loss function** | Sparse Categorical Crossentropy | `ml/train.py:84` |
| **Class balancing** | Inverse-frequency class weights (`sklearn.utils.class_weight.compute_class_weight('balanced')`) | `ml/train.py:174,187` / `ml/config.yaml:7` |
| **Data augmentation** | Horizontal flip, small rotation (±15°), translation (±10%), brightness/contrast jitter (±15%), zoom (±15%) | `ml/config.yaml:5-6` / `ml/train.py:209` |
| **Split strategy** | By physical `sample_code` (no leakage — all images from same sample in exactly one split) | `ml/config.yaml:8` / `ml/train.py:152` |
| **Seed** | 42 (Python, NumPy, TensorFlow) | `ml/config.yaml:11` / `ml/train.py:25-29` |
| **Callbacks** | EarlyStopping, ReduceLROnPlateau (factor=0.25, patience=2, min_lr=1e-8), ModelCheckpoint, TensorBoard | `ml/train.py:89-102` |
| **Weight decay** | None (default Adam) | — |
| **Mixed precision** | Not used | — |
| **Hardware** | TensorFlow-CPU 2.21 (or GPU if available) | `requirements-backend.txt` |

---

## Two-Stage Training Summary

| Stage | Backbone | Layers Trainable | Learning Rate | Epochs (max) | Early Stopping |
|-------|----------|------------------|---------------|--------------|----------------|
| **Stage 1** | Frozen | Classification head only | 1e-3 | 30 | Yes (patience=5) |
| **Stage 2** | Top 40 layers unfrozen (BatchNorm frozen) | Head + top 40 backbone | 5e-6 | 20 | Yes (patience=5) |

**Total effective epochs**: Variable (early stopping typically stops earlier). The experiment log records `epochs_run` as total epochs across both stages.

---

## Class Weights Calculation

The class weights are computed automatically from training distribution:

```python
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.arange(10), y=train_labels)
```

**Approximate weights** (based on 3.29:1 imbalance):
- jelutong (66 samples): ~1.67×
- sesendok (67 samples): ~1.64×
- durian (217 samples): ~0.51×
- gerutu (174 samples): ~0.63×

Minority classes receive ~3.3× higher gradient weight than majority classes.

---

## Model Size

| Component | Parameters |
|-----------|------------|
| EfficientNetB0 backbone | ~4.0M (frozen in Stage 1) |
| Classification head | ~0.5M |
| **Total** | **~4.5M** |
| **Trainable (Stage 1)** | **~0.5M** |
| **Trainable (Stage 2)** | **~4.5M** (top 40 backbone layers + head) |

---

## Thesis-Ready LaTeX Table

```latex
\begin{table}[htbp]
\centering
\caption{Model architecture and training hyperparameters for KenalKayu wood species recognition.}
\label{tab:model-config}
\begin{tabular}{lc}
\toprule
\textbf{Parameter} & \textbf{Value} \\
\midrule
Architecture & EfficientNetB0 (ImageNet pre-trained) \\
Input resolution & 224 $\times$ 224 $\times$ 3 \\
Classification head & GAP $\to$ Dropout(0.5) $\to$ Dense(10, softmax) \\
Output classes & 10 tropical hardwood species \\
\midrule
\multicolumn{2}{c}{\textbf{Stage 1: Frozen Backbone}} \\
\midrule
Optimiser & Adam \\
Learning rate & 1 $\times$ 10$^{-3}$ \\
Batch size & 32 \\
Max epochs & 30 \\
Class weights & Balanced (inverse frequency) \\
Early stopping & val\_loss, patience=5 \\
\midrule
\multicolumn{2}{c}{\textbf{Stage 2: Fine-Tuning}} \\
\midrule
Unfrozen layers & Top 40 (BatchNorm frozen) \\
Learning rate & 5 $\times$ 10$^{-6}$ \\
Max epochs & 20 \\
Early stopping & val\_loss, patience=5 \\
\midrule
Loss function & Sparse Categorical Crossentropy \\
Augmentation & Flip, rotation, translation, brightness, zoom \\
Split strategy & Sample-level stratification (no leakage) \\
\bottomrule
\end{tabular}
\end{table}
```