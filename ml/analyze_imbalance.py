"""Analyze class imbalance effects on model performance - Visualizations & Math"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from ml.data import DataPipeline, load_config
import tensorflow as tf

# Load data
test_df = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/test_per_species.csv')
val_df = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/val_per_species.csv')

metadata = pd.read_csv('data/metadata/metadata.csv')
splits = pd.read_csv('data/metadata/splits.csv')
merged = metadata.merge(splits[['image_filename', 'split']], on='image_filename')
train_dist = merged[merged['split']=='train']['species_code'].value_counts().sort_index()
val_dist = merged[merged['split']=='val']['species_code'].value_counts().sort_index()
test_dist = merged[merged['split']=='test']['species_code'].value_counts().sort_index()

species_order = train_dist.index.tolist()
train_counts = train_dist.values
val_counts = [val_dist.get(s, 0) for s in species_order]
test_counts = [test_dist.get(s, 0) for s in species_order]

test_recalls = [test_df[test_df['species']==s]['recall'].values[0] for s in species_order]
test_precisions = [test_df[test_df['species']==s]['precision'].values[0] for s in species_order]
test_f1s = [test_df[test_df['species']==s]['f1'].values[0] for s in species_order]
test_supports = [test_df[test_df['species']==s]['support'].values[0] for s in species_order]

val_recalls = [val_df[val_df['species']==s]['recall'].values[0] for s in species_order]
val_f1s = [val_df[val_df['species']==s]['f1'].values[0] for s in species_order]

# Overall metrics
overall = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/overall_metrics.csv')

# Compute confusion matrices
config_path = Path('experiments/20261106T040844Z_improved_v1/config.yaml')
config = load_config(config_path)
pipeline = DataPipeline('data/metadata/splits.csv', config_path)
model = tf.keras.models.load_model('experiments/20261106T040844Z_improved_v1/model.keras', compile=False)

test_rows = pipeline._rows_for_split('test')
test_dataset = pipeline.build_dataset('test', shuffle=False, augment=False)
probs = np.asarray(model.predict(test_dataset, verbose=0))
preds = probs.argmax(axis=1)
true_labels = test_rows['_label'].to_numpy(dtype=int)

cm_counts = confusion_matrix(true_labels, preds, labels=range(len(pipeline.class_names)))
cm_norm = confusion_matrix(true_labels, preds, labels=range(len(pipeline.class_names)), normalize='true')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
COLORS = sns.color_palette("husl", 10)
MAJORITY_COLOR = '#e74c3c'
MINORITY_COLOR = '#2ecc71'

output_dir = Path('reports/imbalance_analysis')
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# FIGURE 1: Class Distribution Across Splits
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
width = 0.6

for ax, counts, title, color in zip(axes, [train_counts, val_counts, test_counts], 
                                     ['Training Set', 'Validation Set', 'Test Set'],
                                     ['#3498db', '#f39c12', '#e74c3c']):
    bars = ax.bar(range(len(species_order)), counts, width, color=color, alpha=0.8, edgecolor='white')
    ax.set_xticks(range(len(species_order)))
    ax.set_xticklabels(species_order, rotation=45, ha='right', fontsize=9)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Images' if ax == axes[0] else '')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    for bar, count in zip(bars, counts):
        if count > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                   str(count), ha='center', va='bottom', fontsize=8)

plt.suptitle('Class Distribution Across Data Splits (Imbalanced Dataset)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig1_class_distribution_splits.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 2: Training Count vs Performance (Scatter + Regression)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, y_vals, y_label, corr_val in zip(axes, 
                                          [test_recalls, test_f1s],
                                          ['Test Recall', 'Test F1-Score'],
                                          [np.corrcoef(train_counts, test_recalls)[0,1],
                                           np.corrcoef(train_counts, test_f1s)[0,1]]):
    
    for i, (x, y, species) in enumerate(zip(train_counts, y_vals, species_order)):
        ax.scatter(x, y, s=100, color=COLORS[i], alpha=0.8, edgecolors='white', linewidth=1, zorder=3)
        ax.annotate(species, (x, y), textcoords="offset points", xytext=(0, 8), 
                   ha='center', fontsize=8, fontweight='bold')
    
    z = np.polyfit(train_counts, y_vals, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(train_counts)-5, max(train_counts)+5, 100)
    ax.plot(x_line, p(x_line), '--', color='gray', alpha=0.7, linewidth=2, 
            label=f'Linear fit (r={corr_val:.3f})')
    
    ax.set_xlabel('Training Sample Count', fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(f'{y_label} vs Training Count\n(Correlation r = {corr_val:.3f})', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle('Relationship Between Training Sample Count and Test Performance', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig2_training_count_vs_performance.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 3: Per-Class Performance Heatmap
# ============================================================
perf_matrix = np.array([
    test_precisions,
    test_recalls,
    test_f1s,
    val_recalls,
    val_f1s
])

fig, ax = plt.subplots(figsize=(10, 4))
im = ax.imshow(perf_matrix, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)

for i in range(perf_matrix.shape[0]):
    for j in range(perf_matrix.shape[1]):
        text = ax.text(j, i, f'{perf_matrix[i, j]:.3f}',
                      ha="center", va="center", color="black" if perf_matrix[i, j] > 0.5 else "white",
                      fontsize=9, fontweight='bold')

ax.set_xticks(range(len(species_order)))
ax.set_xticklabels(species_order, rotation=45, ha='right', fontsize=10)
ax.set_yticks(range(5))
ax.set_yticklabels(['Test Precision', 'Test Recall', 'Test F1', 'Val Recall', 'Val F1'], fontsize=10)
ax.set_title('Per-Class Performance Metrics Heatmap', fontsize=12, fontweight='bold', pad=15)

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Score', fontsize=10)

plt.tight_layout()
plt.savefig(output_dir / 'fig3_performance_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 4: Confusion Matrix (Normalized)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for ax, matrix, title, fmt in zip(axes, [cm_counts, cm_norm], 
                                   ['Test Confusion Matrix (Counts)', 'Test Confusion Matrix (Normalized)'],
                                   ['d', '.2f']):
    im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=matrix.max() if fmt=='d' else 1.0)
    ax.set_xticks(range(len(pipeline.class_names)))
    ax.set_xticklabels(pipeline.class_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(pipeline.class_names)))
    ax.set_yticklabels(pipeline.class_names, fontsize=9)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True', fontsize=11)
    ax.set_title(title, fontsize=11, fontweight='bold')
    
    thresh = matrix.max() / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if fmt == 'd':
                text = str(int(val))
            else:
                text = f'{val:.2f}' if val > 0 else ''
            if val > 0:
                ax.text(j, i, text, ha='center', va='center',
                       color='white' if val > thresh else 'black', fontsize=9, fontweight='bold')
    
    plt.colorbar(im, ax=ax, shrink=0.8)

plt.suptitle('Confusion Matrices - Test Set', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig4_confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 5: Bias Metrics Summary
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sorted_idx = np.argsort(train_counts)[::-1]
sorted_species = [species_order[i] for i in sorted_idx]
sorted_train = [train_counts[i] for i in sorted_idx]
sorted_test_recall = [test_recalls[i] for i in sorted_idx]
sorted_val_recall = [val_recalls[i] for i in sorted_idx]

x = np.arange(len(sorted_species))
width = 0.35
axes[0,0].bar(x - width/2, sorted_test_recall, width, label='Test Recall', color='#3498db', alpha=0.8)
axes[0,0].bar(x + width/2, sorted_val_recall, width, label='Val Recall', color='#f39c12', alpha=0.8)
axes[0,0].set_xticks(x)
axes[0,0].set_xticklabels(sorted_species, rotation=45, ha='right', fontsize=9)
axes[0,0].set_ylabel('Recall', fontsize=11)
axes[0,0].set_title('Recall by Class (Sorted by Training Count ↓)', fontsize=11, fontweight='bold')
axes[0,0].legend()
axes[0,0].axhline(y=np.mean(test_recalls), color='red', linestyle='--', alpha=0.5, label=f'Mean Test Recall ({np.mean(test_recalls):.3f})')
axes[0,0].grid(True, alpha=0.3, axis='y')

sorted_test_f1 = [test_f1s[i] for i in sorted_idx]
sorted_val_f1 = [val_f1s[i] for i in sorted_idx]

axes[0,1].bar(x - width/2, sorted_test_f1, width, label='Test F1', color='#3498db', alpha=0.8)
axes[0,1].bar(x + width/2, sorted_val_f1, width, label='Val F1', color='#f39c12', alpha=0.8)
axes[0,1].set_xticks(x)
axes[0,1].set_xticklabels(sorted_species, rotation=45, ha='right', fontsize=9)
axes[0,1].set_ylabel('F1-Score', fontsize=11)
axes[0,1].set_title('F1-Score by Class (Sorted by Training Count ↓)', fontsize=11, fontweight='bold')
axes[0,1].legend()
axes[0,1].axhline(y=np.mean(test_f1s), color='red', linestyle='--', alpha=0.5, label=f'Mean Test F1 ({np.mean(test_f1s):.3f})')
axes[0,1].grid(True, alpha=0.3, axis='y')

axes[1,0].scatter(train_counts, test_recalls, s=120, c=COLORS, alpha=0.8, edgecolors='white', linewidth=1)
for i, species in enumerate(species_order):
    axes[1,0].annotate(species, (train_counts[i], test_recalls[i]), 
                      textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8, fontweight='bold')
axes[1,0].set_xlabel('Training Count', fontsize=11)
axes[1,0].set_ylabel('Test Recall', fontsize=11)
axes[1,0].set_title('Test Recall vs Training Count', fontsize=11, fontweight='bold')
axes[1,0].grid(True, alpha=0.3)

majority_classes = ['durian', 'gerutu', 'keranji', 'machang', 'perupok']
minority_classes = ['jelutong', 'keruing', 'medang', 'sesendok', 'sinpoh']

maj_recalls = [test_recalls[species_order.index(s)] for s in majority_classes]
min_recalls = [test_recalls[species_order.index(s)] for s in minority_classes]

bp = axes[1,1].boxplot([maj_recalls, min_recalls], tick_labels=['Majority Classes\n(Top 5)', 'Minority Classes\n(Bottom 5)'], 
                        patch_artist=True, widths=0.5)
bp['boxes'][0].set_facecolor(MAJORITY_COLOR)
bp['boxes'][0].set_alpha(0.7)
bp['boxes'][1].set_facecolor(MINORITY_COLOR)
bp['boxes'][1].set_alpha(0.7)
for median in bp['medians']:
    median.set_color('black')
    median.set_linewidth(2)

axes[1,1].set_ylabel('Test Recall', fontsize=11)
axes[1,1].set_title(f'Recall Distribution: Majority vs Minority Classes\n'
                    f'Gap = {np.mean(maj_recalls) - np.mean(min_recalls):.3f}', 
                    fontsize=11, fontweight='bold')
axes[1,1].grid(True, alpha=0.3, axis='y')
axes[1,1].axhline(y=np.mean(test_recalls), color='red', linestyle='--', alpha=0.5, label=f'Overall Mean ({np.mean(test_recalls):.3f})')
axes[1,1].legend()

plt.suptitle('Class Imbalance Impact Analysis - Current Model Performance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig5_bias_metrics_summary.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 6: Mathematical Bias Quantification
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 6a: Lorenz Curve
train_cumsum = np.cumsum(sorted_train) / np.sum(sorted_train)
recall_cumsum = np.cumsum(sorted_test_recall) / np.sum(sorted_test_recall)

axes[0,0].plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect Equality')
axes[0,0].plot(train_cumsum, recall_cumsum, 'o-', color='#2c3e50', linewidth=2, markersize=6, label='Actual')
axes[0,0].fill_between(train_cumsum, recall_cumsum, train_cumsum, alpha=0.2, color='#2c3e50')
axes[0,0].set_xlabel('Cumulative Fraction of Training Data', fontsize=11)
axes[0,0].set_ylabel('Cumulative Fraction of Recall', fontsize=11)
axes[0,0].set_title('Lorenz Curve: Recall Inequality', fontsize=11, fontweight='bold')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

gini = 1 - 2 * np.trapezoid(recall_cumsum, train_cumsum)
axes[0,0].text(0.05, 0.9, f'Gini Coefficient = {gini:.3f}', transform=axes[0,0].transAxes, 
              fontsize=12, fontweight='bold', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# 6b: Bias Metrics Table
bias_metrics = {
    'Imbalance Ratio (max/min)': np.max(train_counts) / np.min(train_counts),
    'Imbalance Ratio (mean/min)': np.mean(train_counts) / np.min(train_counts),
    'Recall Std Dev': np.std(test_recalls),
    'Recall Range (max-min)': np.max(test_recalls) - np.min(test_recalls),
    'Recall CV (std/mean)': np.std(test_recalls) / np.mean(test_recalls),
    'Correlation (count vs recall)': np.corrcoef(train_counts, test_recalls)[0,1],
    'Correlation (count vs F1)': np.corrcoef(train_counts, test_f1s)[0,1],
    'Gini Coefficient (Recall)': gini,
    'Majority Mean Recall': np.mean(maj_recalls),
    'Minority Mean Recall': np.mean(min_recalls),
    'Recall Gap (Maj - Min)': np.mean(maj_recalls) - np.mean(min_recalls),
    'Macro Recall': np.mean(test_recalls),
    'Weighted Recall': np.average(test_recalls, weights=test_supports),
}

table_data = [[k, f'{v:.4f}'] for k, v in bias_metrics.items()]
axes[0,1].axis('tight')
axes[0,1].axis('off')
tbl = axes[0,1].table(cellText=table_data, colLabels=['Bias Metric', 'Value'],
                       cellLoc='left', loc='center', colWidths=[0.6, 0.4])
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 2)
for (row, col), cell in tbl.get_celld().items():
    if row == 0:
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(weight='bold', color='white')
    elif row % 2 == 0:
        cell.set_facecolor('#f8f9fa')

axes[0,1].set_title('Quantified Bias Metrics', fontsize=12, fontweight='bold', pad=20)

# 6c: Minority class confusion
minority_idx = [species_order.index(s) for s in minority_classes]
colors_map = {s: COLORS[i] for i, s in enumerate(species_order)}

for i, true_cls in enumerate(minority_classes):
    mi = species_order.index(true_cls)
    row = cm_norm[mi]
    top3 = np.argsort(row)[-3:][::-1]
    x_pos = np.arange(3)
    probs = [row[idx] for idx in top3]
    pred_labels = [species_order[idx][:8] for idx in top3]
    axes[1,0].bar(x_pos + i * 0.6, probs, width=0.5, 
                  label=true_cls, color=colors_map[true_cls], alpha=0.8)
    for j, (prob, pred) in enumerate(zip(probs, pred_labels)):
        axes[1,0].text(j + i * 0.6, prob + 0.01, pred, 
                      ha='center', va='bottom', fontsize=7, fontweight='bold')

axes[1,0].set_xticks([])
axes[1,0].set_ylabel('Normalized Confusion Probability', fontsize=10)
axes[1,0].set_title('Top Misclassifications for Minority Classes', fontsize=11, fontweight='bold')
axes[1,0].legend(fontsize=8, ncol=3)
axes[1,0].set_ylim(0, 1.1)
axes[1,0].grid(True, alpha=0.3, axis='y')

# 6d: Projected balanced performance
log_counts = np.log(train_counts)
z = np.polyfit(log_counts, test_recalls, 1)
pred_recalls = z[0] * log_counts + z[1]
mean_count = np.mean(train_counts)
balanced_pred = z[0] * np.log(mean_count) + z[1]

x_pos = np.arange(len(species_order))
axes[1,1].bar(x_pos - 0.2, test_recalls, 0.4, label='Actual Recall', color='#e74c3c', alpha=0.8)
axes[1,1].bar(x_pos + 0.2, pred_recalls, 0.4, label='Predicted (log-fit)', color='#3498db', alpha=0.8)
axes[1,1].axhline(y=balanced_pred, color='#2ecc71', linestyle='--', linewidth=2, 
                  label=f'Projected Balanced = {balanced_pred:.3f}')
axes[1,1].set_xticks(x_pos)
axes[1,1].set_xticklabels(species_order, rotation=45, ha='right', fontsize=9)
axes[1,1].set_ylabel('Test Recall', fontsize=11)
axes[1,1].set_title('Actual vs Model-Predicted Recall\n(Log-linear fit from count data)', fontsize=11, fontweight='bold')
axes[1,1].legend(fontsize=9)
axes[1,1].grid(True, alpha=0.3, axis='y')

plt.suptitle('Mathematical Quantification of Class Imbalance Bias', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig6_mathematical_bias_quantification.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# Save numerical results as JSON for paper
# ============================================================
results = {
    'dataset_statistics': {
        'total_images': int(np.sum(train_counts)),
        'num_classes': len(species_order),
        'train_counts': {s: int(c) for s, c in zip(species_order, train_counts)},
        'val_counts': {s: int(c) for s, c in zip(species_order, val_counts)},
        'test_counts': {s: int(c) for s, c in zip(species_order, test_counts)},
        'imbalance_ratio_max_min': float(np.max(train_counts) / np.min(train_counts)),
        'imbalance_ratio_mean_min': float(np.mean(train_counts) / np.min(train_counts)),
        'train_count_cv': float(np.std(train_counts) / np.mean(train_counts)),
    },
    'test_performance': {
        'per_class': {
            s: {
                'precision': float(test_df[test_df['species']==s]['precision'].values[0]),
                'recall': float(test_df[test_df['species']==s]['recall'].values[0]),
                'f1': float(test_df[test_df['species']==s]['f1'].values[0]),
                'support': int(test_df[test_df['species']==s]['support'].values[0]),
                'train_count': int(train_dist.get(s, 0))
            } for s in species_order
        },
        'macro_precision': float(overall[(overall['split']=='test') & (overall['metric']=='macro_precision')]['value'].values[0]),
        'macro_recall': float(overall[(overall['split']=='test') & (overall['metric']=='macro_recall')]['value'].values[0]),
        'macro_f1': float(overall[(overall['split']=='test') & (overall['metric']=='macro_f1')]['value'].values[0]),
        'weighted_precision': float(overall[(overall['split']=='test') & (overall['metric']=='weighted_precision')]['value'].values[0]),
        'weighted_recall': float(overall[(overall['split']=='test') & (overall['metric']=='weighted_recall')]['value'].values[0]),
        'weighted_f1': float(overall[(overall['split']=='test') & (overall['metric']=='weighted_f1')]['value'].values[0]),
        'accuracy': float(overall[(overall['split']=='test') & (overall['metric']=='accuracy')]['value'].values[0]),
    },
    'bias_metrics': bias_metrics,
    'gini_coefficient': float(gini),
    'correlation_count_recall': float(np.corrcoef(train_counts, test_recalls)[0,1]),
    'correlation_count_f1': float(np.corrcoef(train_counts, test_f1s)[0,1]),
}

with open(output_dir / 'imbalance_analysis_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"Analysis complete. Figures saved to {output_dir}")
print("\n=== KEY FINDINGS ===")
print(f"Imbalance Ratio (max/min): {bias_metrics['Imbalance Ratio (max/min)']:.2f}")
print(f"Test Macro Recall: {bias_metrics['Macro Recall']:.4f}")
print(f"Test Weighted Recall: {bias_metrics['Weighted Recall']:.4f}")
print(f"Recall Std Dev: {bias_metrics['Recall Std Dev']:.4f}")
print(f"Recall Range: {bias_metrics['Recall Range (max-min)']:.4f}")
print(f"Correlation (count vs recall): {bias_metrics['Correlation (count vs recall)']:.4f}")
print(f"Gini Coefficient: {bias_metrics['Gini Coefficient (Recall)']:.4f}")
print(f"Majority Mean Recall: {bias_metrics['Majority Mean Recall']:.4f}")
print(f"Minority Mean Recall: {bias_metrics['Minority Mean Recall']:.4f}")
print(f"Recall Gap: {bias_metrics['Recall Gap (Maj - Min)']:.4f}")