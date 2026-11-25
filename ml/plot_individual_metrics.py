"""Generate individual metric plots for thesis - each metric as separate figure"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Load data
test_df = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/test_per_species.csv')
val_df = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/val_per_species.csv')
overall = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/overall_metrics.csv')

metadata = pd.read_csv('data/metadata/metadata.csv')
splits = pd.read_csv('data/metadata/splits.csv')
merged = metadata.merge(splits[['image_filename', 'split']], on='image_filename')
train_dist = merged[merged['split']=='train']['species_code'].value_counts().sort_index()

species_order = train_dist.index.tolist()
train_counts = train_dist.values

test_recalls = [test_df[test_df['species']==s]['recall'].values[0] for s in species_order]
test_precisions = [test_df[test_df['species']==s]['precision'].values[0] for s in species_order]
test_f1s = [test_df[test_df['species']==s]['f1'].values[0] for s in species_order]
test_supports = [test_df[test_df['species']==s]['support'].values[0] for s in species_order]

val_recalls = [val_df[val_df['species']==s]['recall'].values[0] for s in species_order]
val_f1s = [val_df[val_df['species']==s]['f1'].values[0] for s in species_order]

# Overall metrics
macro_prec = overall[(overall['split']=='test') & (overall['metric']=='macro_precision')]['value'].values[0]
macro_rec = overall[(overall['split']=='test') & (overall['metric']=='macro_recall')]['value'].values[0]
macro_f1 = overall[(overall['split']=='test') & (overall['metric']=='macro_f1')]['value'].values[0]
weighted_prec = overall[(overall['split']=='test') & (overall['metric']=='weighted_precision')]['value'].values[0]
weighted_rec = overall[(overall['split']=='test') & (overall['metric']=='weighted_recall')]['value'].values[0]
weighted_f1 = overall[(overall['split']=='test') & (overall['metric']=='weighted_f1')]['value'].values[0]
accuracy = overall[(overall['split']=='test') & (overall['metric']=='accuracy')]['value'].values[0]

val_macro_rec = overall[(overall['split']=='val') & (overall['metric']=='macro_recall')]['value'].values[0]
val_weighted_rec = overall[(overall['split']=='val') & (overall['metric']=='weighted_recall')]['value'].values[0]
val_macro_f1 = overall[(overall['split']=='val') & (overall['metric']=='macro_f1')]['value'].values[0]
val_weighted_f1 = overall[(overall['split']=='val') & (overall['metric']=='weighted_f1')]['value'].values[0]

# Style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
COLORS = sns.color_palette("husl", 10)
MAJORITY_COLOR = '#e74c3c'
MINORITY_COLOR = '#2ecc71'

output_dir = Path('reports/imbalance_analysis')
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. MACRO RECALL - Individual Plot
# ============================================================
fig, ax = plt.subplots(figsize=(10, 7))

# Bar chart for test macro recall
categories = ['Test\nMacro Recall', 'Val\nMacro Recall']
values = [macro_rec, val_macro_rec]
colors = ['#3498db', '#f39c12']

bars = ax.bar(categories, values, width=0.5, color=colors, alpha=0.85, edgecolor='white', linewidth=2)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.4f} ({val*100:.1f}%)', ha='center', va='bottom', fontsize=16, fontweight='bold')

# Add reference line at 0.5 (random baseline for 10 classes)
ax.axhline(y=0.5, color='red', linestyle=':', linewidth=2, alpha=0.7, label='Random Baseline (10 classes) = 50%')
ax.axhline(y=1.0/10, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='Uniform Random = 10%')

ax.set_ylabel('Macro Recall', fontsize=14)
ax.set_title('Macro-Averaged Recall\n(Equal Weight per Class)', fontsize=16, fontweight='bold', pad=20)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add interpretation box
textstr = ('Macro Recall = Mean of per-class recalls\n'
           'Each class contributes equally regardless of sample count\n'
           f'Gap (Test-Val) = {macro_rec - val_macro_rec:.4f}')
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.5, 0.95, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', horizontalalignment='center', bbox=props)

plt.tight_layout()
plt.savefig(output_dir / 'metric_macro_recall.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'metric_macro_recall.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# 2. WEIGHTED RECALL - Individual Plot
# ============================================================
fig, ax = plt.subplots(figsize=(10, 7))

categories = ['Test\nWeighted Recall', 'Val\nWeighted Recall']
values = [weighted_rec, val_weighted_rec]
colors = ['#3498db', '#f39c12']

bars = ax.bar(categories, values, width=0.5, color=colors, alpha=0.85, edgecolor='white', linewidth=2)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.4f} ({val*100:.1f}%)', ha='center', va='bottom', fontsize=16, fontweight='bold')

# Reference lines
ax.axhline(y=accuracy, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Accuracy = {accuracy:.4f}')
ax.axhline(y=macro_rec, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Macro Recall = {macro_rec:.4f}')

ax.set_ylabel('Weighted Recall', fontsize=14)
ax.set_title('Weighted-Averaged Recall\n(Weighted by Test Support)', fontsize=16, fontweight='bold', pad=20)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add interpretation
textstr = ('Weighted Recall = Σ(support_k × recall_k) / Σ(support_k)\n'
           '= Accuracy (by definition)\n'
           f'Diff from Macro = {weighted_rec - macro_rec:.4f} ({((weighted_rec - macro_rec)/macro_rec)*100:.1f}% higher)')
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.5, 0.95, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', horizontalalignment='center', bbox=props)

plt.tight_layout()
plt.savefig(output_dir / 'metric_weighted_recall.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'metric_weighted_recall.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# 3. MACRO F1-SCORE - Individual Plot
# ============================================================
fig, ax = plt.subplots(figsize=(10, 7))

categories = ['Test\nMacro F1', 'Val\nMacro F1']
values = [macro_f1, val_macro_f1]
colors = ['#3498db', '#f39c12']

bars = ax.bar(categories, values, width=0.5, color=colors, alpha=0.85, edgecolor='white', linewidth=2)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.4f} ({val*100:.1f}%)', ha='center', va='bottom', fontsize=16, fontweight='bold')

# Reference lines
ax.axhline(y=0.5, color='red', linestyle=':', linewidth=2, alpha=0.7, label='Random Baseline = 50%')
ax.axhline(y=weighted_f1, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Weighted F1 = {weighted_f1:.4f}')

ax.set_ylabel('Macro F1-Score', fontsize=14)
ax.set_title('Macro-Averaged F1-Score\n(Harmonic Mean of Precision & Recall per Class)', fontsize=16, fontweight='bold', pad=20)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

textstr = ('Macro F1 = Mean of per-class F1 scores\n'
           'F1_k = 2 × (Precision_k × Recall_k) / (Precision_k + Recall_k)\n'
           f'Gap (Test-Val) = {macro_f1 - val_macro_f1:.4f}')
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.5, 0.95, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', horizontalalignment='center', bbox=props)

plt.tight_layout()
plt.savefig(output_dir / 'metric_macro_f1.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'metric_macro_f1.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# 4. PER-CLASS RECALL - Individual Plot (Main)
# ============================================================
fig, ax = plt.subplots(figsize=(14, 8))

# Sort by training count descending
sorted_idx = np.argsort(train_counts)[::-1]
sorted_species = [species_order[i] for i in sorted_idx]
sorted_train = [train_counts[i] for i in sorted_idx]
sorted_test_recall = [test_recalls[i] for i in sorted_idx]
sorted_val_recall = [val_recalls[i] for i in sorted_idx]

x = np.arange(len(sorted_species))
width = 0.35

bars1 = ax.bar(x - width/2, sorted_test_recall, width, label='Test Recall', color='#3498db', alpha=0.85, edgecolor='white', linewidth=1)
bars2 = ax.bar(x + width/2, sorted_val_recall, width, label='Val Recall', color='#f39c12', alpha=0.85, edgecolor='white', linewidth=1)

# Add value labels on bars
for bar, val in zip(bars1, sorted_test_recall):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
for bar, val in zip(bars2, sorted_val_recall):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Reference lines
ax.axhline(y=macro_rec, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Macro Recall = {macro_rec:.3f}')
ax.axhline(y=weighted_rec, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Weighted Recall = {weighted_rec:.3f}')
ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.7, label='Random Baseline = 50%')

# Add train count labels below x-axis
for i, (sp, train) in enumerate(zip(sorted_species, sorted_train)):
    ax.text(i, -0.08, f'n={train}', ha='center', va='top', fontsize=10, color='gray', fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(sorted_species, rotation=45, ha='right', fontsize=12)
ax.set_ylabel('Recall', fontsize=14)
ax.set_title('Per-Class Recall (Test vs Validation)\nSorted by Training Count (Descending)', fontsize=16, fontweight='bold', pad=20)
ax.set_ylim(-0.15, 1.15)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Color x-tick labels by majority/minority
majority = ['durian', 'gerutu', 'keranji', 'machang', 'perupok']
for i, label in enumerate(ax.get_xticklabels()):
    if label.get_text() in majority:
        label.set_color(MAJORITY_COLOR)
        label.set_fontweight('bold')
    else:
        label.set_color(MINORITY_COLOR)
        label.set_fontweight('bold')

# Add majority/minority legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=MAJORITY_COLOR, label='Majority Classes (Top 5)'),
                   Patch(facecolor=MINORITY_COLOR, label='Minority Classes (Bottom 5)')]
ax.legend(handles=legend_elements + ax.get_legend_handles_labels()[0], 
          loc='lower right', fontsize=11)

plt.tight_layout()
plt.savefig(output_dir / 'metric_per_class_recall.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'metric_per_class_recall.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# 5. PER-CLASS RECALL - Sorted by Recall Value (Alternative View)
# ============================================================
fig, ax = plt.subplots(figsize=(12, 8))

sorted_idx2 = np.argsort(test_recalls)
sorted_species2 = [species_order[i] for i in sorted_idx2]
sorted_test_recall2 = [test_recalls[i] for i in sorted_idx2]
sorted_train2 = [train_counts[i] for i in sorted_idx2]

colors2 = [MAJORITY_COLOR if s in majority else MINORITY_COLOR for s in sorted_species2]

bars = ax.barh(range(len(sorted_species2)), sorted_test_recall2, height=0.6, 
               color=colors2, alpha=0.85, edgecolor='white', linewidth=1)

for i, (bar, rec, train, sp) in enumerate(zip(bars, sorted_test_recall2, sorted_train2, sorted_species2)):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
            f'{rec:.3f} (train n={train})', va='center', ha='left', fontsize=11, fontweight='bold')

ax.set_yticks(range(len(sorted_species2)))
ax.set_yticklabels(sorted_species2, fontsize=12)
ax.set_xlabel('Test Recall', fontsize=14)
ax.set_title('Per-Class Test Recall (Sorted Low → High)\nColored by Majority/Minority Group', fontsize=16, fontweight='bold', pad=20)
ax.set_xlim(0, 1.15)
ax.axvline(x=macro_rec, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Macro = {macro_rec:.3f}')
ax.axvline(x=weighted_rec, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Weighted = {weighted_rec:.3f}')
ax.axvline(x=0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3, axis='x')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add gap annotation
ax.annotate(f'Gap = {sorted_test_recall2[-1] - sorted_test_recall2[0]:.3f}', 
            xy=(0.5, 0.02), xycoords='axes fraction', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8), ha='center')

plt.tight_layout()
plt.savefig(output_dir / 'metric_per_class_recall_sorted.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'metric_per_class_recall_sorted.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# 6. PER-CLASS RECALL - With Error Bars (across 5 seeds simulation)
# ============================================================
# Note: We don't have 5-seed data, but we can show the concept with binomial confidence intervals
fig, ax = plt.subplots(figsize=(14, 8))

# Compute 95% Wilson confidence intervals for each class recall
from statsmodels.stats.proportion import proportion_confint

test_ci_low = []
test_ci_high = []
for i, sp in enumerate(species_order):
    tp = int(test_recalls[i] * test_supports[i])
    n = test_supports[i]
    if n > 0:
        ci_low, ci_high = proportion_confint(tp, n, alpha=0.05, method='wilson')
    else:
        ci_low, ci_high = 0, 0
    test_ci_low.append(test_recalls[i] - ci_low)
    test_ci_high.append(ci_high - test_recalls[i])

x = np.arange(len(species_order))
colors3 = [MAJORITY_COLOR if s in majority else MINORITY_COLOR for s in species_order]

bars = ax.bar(x, test_recalls, width=0.6, color=colors3, alpha=0.85, edgecolor='white', linewidth=1,
              yerr=[test_ci_low, test_ci_high], capsize=5, error_kw={'linewidth': 1.5, 'capthick': 1.5})

for bar, rec, train in zip(bars, test_recalls, train_counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + test_ci_high[list(bars).index(bar)] + 0.02, 
            f'{rec:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(species_order, rotation=45, ha='right', fontsize=12)
ax.set_ylabel('Test Recall', fontsize=14)
ax.set_title('Per-Class Test Recall with 95% Wilson Confidence Intervals\n(Sorted by Original Order)', fontsize=16, fontweight='bold', pad=20)
ax.axhline(y=macro_rec, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Macro = {macro_rec:.3f}')
ax.axhline(y=weighted_rec, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Weighted = {weighted_rec:.3f}')
ax.set_ylim(0, 1.15)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(output_dir / 'metric_per_class_recall_ci.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'metric_per_class_recall_ci.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# 7. COMPARISON: Macro vs Weighted vs Per-Class Summary
# ============================================================
fig, ax = plt.subplots(figsize=(12, 8))

# Summary bar chart
metrics = ['Macro\nRecall', 'Weighted\nRecall', 'Macro\nF1', 'Weighted\nF1', 'Accuracy']
test_vals = [macro_rec, weighted_rec, macro_f1, weighted_f1, accuracy]
val_vals = [val_macro_rec, val_weighted_rec, val_macro_f1, val_weighted_f1, accuracy]  # accuracy same

x = np.arange(len(metrics))
width = 0.35

bars1 = ax.bar(x - width/2, test_vals, width, label='Test', color='#3498db', alpha=0.85, edgecolor='white', linewidth=1.5)
bars2 = ax.bar(x + width/2, val_vals, width, label='Validation', color='#f39c12', alpha=0.85, edgecolor='white', linewidth=1.5)

for bar, val in zip(bars1, test_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
for bar, val in zip(bars2, val_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=12)
ax.set_ylabel('Score', fontsize=14)
ax.set_title('All Key Metrics Comparison: Test vs Validation', fontsize=16, fontweight='bold', pad=20)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Highlight the macro-weighted gap
gap = weighted_rec - macro_rec
ax.annotate(f'Fairness Gap:\nWeighted - Macro = {gap:.3f}', 
            xy=(0.5, macro_rec + gap/2), xycoords=('axes fraction', 'data'),
            fontsize=11, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9),
            arrowprops=dict(arrowstyle='->', color='red', lw=2))

plt.tight_layout()
plt.savefig(output_dir / 'metric_all_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'metric_all_comparison.pdf', bbox_inches='tight')
plt.close()

print(f"Individual metric plots saved to {output_dir}")
print("\n=== Generated Files ===")
for f in sorted(output_dir.glob('metric_*.png')):
    print(f"  {f.name}")