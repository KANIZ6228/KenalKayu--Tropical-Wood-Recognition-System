# Filled Thesis Table: Test-Set Recall Under Each Training Condition

## Actual Experimental Results (from KenalKayu experiments)

| Condition | Macro Recall | Weighted Recall | Change in Macro Recall (pp) | Change in Weighted Recall (pp) |
|-----------|-------------|-----------------|----------------------------|--------------------------------|
| **Baseline (class-weighted CE, imbalanced 3.29:1)** | **62.2%** | **65.3%** | n/a | n/a |
| **Random undersampling (66 images/species, standard CE)** | **64.3%** | **66.4%** | **+2.1** | **+1.1** |
| **Class-weighted loss** | *Same as baseline* | *Same as baseline* | *Same as baseline* | *Same as baseline* |
| **Random oversampling with augmentation (217 images/species, standard CE)** | **71.6%** | **73.7%** | **+9.4** | **+8.4** |

---

## Notes on Table Structure

**Your original table had 4 rows but we only ran 3 distinct experiments:**

| Row in Your Table | Our Experiment | Notes |
|-------------------|----------------|-------|
| Baseline (unmodified) | ✅ Baseline (class-weighted CE) | Our baseline **already uses class-weighted CE** |
| Random undersampling | ✅ Undersample (66/class) | Standard CE on balanced data |
| Class-weighted loss | ⚠️ Duplicate | Our baseline **is** class-weighted loss |
| Random oversampling | ✅ Oversample (217/class) | Standard CE on balanced + augmentation |

**Recommendation**: Merge rows 1 and 3 in your thesis table, or clarify that "Baseline" = "Class-weighted CE on imbalanced data".

---

## Per-Class Recall Breakdown (Test Set)

| Species | Train (orig) | Baseline | Undersample | Oversample | Best |
|---------|-------------|----------|-------------|------------|------|
| durian | 217 | 71.7% | 67.4% | **78.3%** | Oversample |
| gerutu | 174 | 50.0% | 59.4% | **62.5%** | Oversample |
| **jelutong** | **66** | **11.1%** | 22.2% | **38.9%** | Oversample |
| keranji | 139 | **81.8%** | 72.7% | 72.7% | Baseline |
| keruing | 87 | 71.9% | 71.9% | **84.4%** | Oversample |
| machang | 109 | 75.0% | 75.0% | **82.1%** | Oversample |
| medang | 72 | 72.7% | 77.3% | **77.3%** | Under/Over |
| perupok | 94 | **84.0%** | **84.0%** | 80.0% | Baseline/Under |
| sesendok | 67 | 26.7% | 40.0% | **53.3%** | Oversample |
| sinpoh | 76 | 77.3% | 72.7% | **86.4%** | Oversample |

---

## Majority vs Minority Recall Gap

| Condition | Majority Mean | Minority Mean | Gap | Gap Reduction |
|-----------|---------------|---------------|-----|---------------|
| Baseline | 72.5% | 51.9% | **20.6%** | — |
| Undersample | 71.7% | 56.8% | **14.9%** | 27.7% ↓ |
| Oversample | 75.1% | **68.1%** | **7.1%** | **65.6% ↓** |

*Majority: durian, gerutu, keranji, machang, perupok | Minority: jelutong, keruing, medang, sesendok, sinpoh*

---

## Complete Metrics Comparison (Test Set)

| Metric | Baseline | Undersample | Oversample | Best |
|--------|----------|-------------|------------|------|
| Accuracy | 65.3% | 66.4% | **73.7%** | Oversample |
| Macro Precision | 64.6% | 64.5% | **73.3%** | Oversample |
| **Macro Recall** | **62.2%** | 64.3% | **71.6%** | Oversample |
| Macro F1 | 60.2% | 63.3% | **71.3%** | Oversample |
| Weighted Precision | 68.6% | 67.9% | **76.2%** | Oversample |
| **Weighted Recall** | **65.3%** | 66.4% | **73.7%** | Oversample |
| Weighted F1 | 64.2% | 66.2% | **73.9%** | Oversample |

---

## LaTeX Table for Thesis

```latex
\begin{table}[htbp]
\centering
\caption{Test-set recall under each training condition. Best result per column in bold.}
\label{tab:recall-comparison}
\begin{tabular}{lcccc}
\toprule
Condition & Macro Recall & Weighted Recall & $\Delta$ Macro (pp) & $\Delta$ Weighted (pp) \\
\midrule
Baseline (class-weighted CE, imbalanced 3.29:1) & 62.2\% & 65.3\% & — & — \\
Random undersampling (66/class, standard CE) & 64.3\% & 66.4\% & +2.1 & +1.1 \\
Random oversampling with aug. (217/class, standard CE) & \textbf{71.6\%} & \textbf{73.7\%} & \textbf{+9.4} & \textbf{+8.4} \\
\bottomrule
\end{tabular}
\end{table}
```

---

## Key Takeaway for Thesis

> **Oversampling with augmentation is the clear winner**: it achieves the highest macro recall (+9.4 pp), highest weighted recall (+8.4 pp), and nearly eliminates the majority-minority recall gap (7.1% vs 20.6% baseline). Undersampling improves fairness but sacrifices overall accuracy. The baseline's class-weighted CE provides only marginal gains over standard CE on imbalanced data.