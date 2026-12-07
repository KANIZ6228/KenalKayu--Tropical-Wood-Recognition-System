"""Three-strategy comparison visualizations - saves to reports/strategy_comparison/"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Load all three experiment results
baseline_test = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/test_per_species.csv')
undersample_test = pd.read_csv('reports/evaluation/20261125T080239Z_undersample/test_per_species.csv')
oversample_test = pd.read_csv('reports/evaluation/20261126T005902Z_oversample/test_per_species.csv')

baseline_val = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/val_per_species.csv')
undersample_val = pd.read_csv('reports/evaluation/20261125T080239Z_undersample/val_per_species.csv')
oversample_val = pd.read_csv('reports/evaluation/20261126T005902Z_oversample/val_per_species.csv')

b_overall = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/overall_metrics.csv')
u_overall = pd.read_csv('reports/evaluation/20261125T080239Z_undersample/overall_metrics.csv')
o_overall = pd.read_csv('reports/evaluation/20261126T005902Z_oversample/overall_metrics.csv')

metadata = pd.read_csv('data/metadata/metadata.csv')
splits = pd.read_csv('data/metadata/splits.csv')
merged = metadata.merge(splits[['image_filename', 'split']], on='image_filename')
train_dist = merged[merged['split']=='train']['species_code'].value_counts().sort_index()

species_order = train_dist.index.tolist()
train_counts = train_dist.values

majority = ['durian', 'gerutu', 'keranji', 'machang', 'perupok']
minority = ['jelutong', 'keruing', 'medang', 'sesendok', 'sinpoh']

# Color scheme for strategies
STRAT_COLORS = {
    'Baseline': '#e74c3c',
    'Undersample': '#f39c12',
    'Oversample': '#2ecc71'
}

# Style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
COLORS = sns.color_palette("husl", 10)

output_dir = Path('reports/strategy_comparison')
output_dir.mkdir(parents=True, exist_ok=True)

def get_metric(df, split, metric):
    return df[(df['split']==split) & (df['metric']==metric)]['value'].values[0]

# ============================================================
# FIGURE 1: Overall Metrics Comparison (Grouped Bar Chart)
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

metrics_groups = [
    (['accuracy', 'macro_recall', 'weighted_recall'], 'Accuracy & Recall', axes[0,0]),
    (['macro_precision', 'weighted_precision'], 'Precision', axes[0,1]),
    (['macro_f1', 'weighted_f1'], 'F1-Score', axes[1,0]),
    (['macro_recall', 'weighted_recall', 'macro_f1', 'weighted_f1'], 'All Key Metrics', axes[1,1]),
]

strategies = ['Baseline', 'Undersample', 'Oversample']
strat_dfs = {
    'Baseline': b_overall,
    'Undersample': u_overall,
    'Oversample': o_overall
}

for (metrics, title, ax), group_idx in zip(metrics_groups, range(4)):
    x = np.arange(len(metrics))
    width = 0.22
    
    for i, (strat, color) in enumerate(zip(strategies, STRAT_COLORS.values())):
        df = strat_dfs[strat]
        vals = [get_metric(df, 'test', m) for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=strat, color=color, alpha=0.85, edgecolor='white', linewidth=1)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics], fontsize=11)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(f'{title} (Test Set)', fontsize=13, fontweight='bold', pad=15)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle('Overall Metrics: Baseline vs Undersample vs Oversample', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig1_overall_metrics_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig1_overall_metrics_comparison.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 2: Per-Class Recall Comparison (Grouped Bars)
# ============================================================
fig, axes = plt.subplots(2, 1, figsize=(16, 14))

# Sort by training count descending
sorted_idx = np.argsort(train_counts)[::-1]
sorted_species = [species_order[i] for i in sorted_idx]
sorted_train = [train_counts[i] for i in sorted_idx]

x = np.arange(len(sorted_species))
width = 0.22

# Test Recall
ax = axes[0]
for i, (strat, color, df) in enumerate(zip(strategies, STRAT_COLORS.values(), [baseline_test, undersample_test, oversample_test])):
    recalls = [df[df['species']==s]['recall'].values[0] for s in sorted_species]
    bars = ax.bar(x + (i - 1) * width, recalls, width, label=strat, color=color, alpha=0.85, edgecolor='white', linewidth=1)
    for bar, val in zip(bars, recalls):
        if val > 0.05:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

# Add train count labels
for i, (sp, train) in enumerate(zip(sorted_species, sorted_train)):
    ax.text(i, -0.07, f'n={train}', ha='center', va='top', fontsize=9, color='gray', fontweight='bold')

# Majority/minority color coding
for i, label in enumerate(ax.get_xticklabels()):
    if label.get_text() in majority:
        label.set_color('#e74c3c')
        label.set_fontweight('bold')
    else:
        label.set_color('#2ecc71')
        label.set_fontweight('bold')

ax.set_xticks(x)
ax.set_xticklabels(sorted_species, rotation=45, ha='right', fontsize=11)
ax.set_ylabel('Recall', fontsize=13)
ax.set_title('Per-Class Test Recall (Sorted by Training Count ↓)', fontsize=14, fontweight='bold', pad=20)
ax.set_ylim(-0.12, 1.1)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Val Recall
ax = axes[1]
for i, (strat, color, df) in enumerate(zip(strategies, STRAT_COLORS.values(), [baseline_val, undersample_val, oversample_val])):
    recalls = [df[df['species']==s]['recall'].values[0] for s in sorted_species]
    bars = ax.bar(x + (i - 1) * width, recalls, width, label=strat, color=color, alpha=0.85, edgecolor='white', linewidth=1)
    for bar, val in zip(bars, recalls):
        if val > 0.05:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

for i, label in enumerate(ax.get_xticklabels()):
    if label.get_text() in majority:
        label.set_color('#e74c3c')
        label.set_fontweight('bold')
    else:
        label.set_color('#2ecc71')
        label.set_fontweight('bold')

ax.set_xticks(x)
ax.set_xticklabels(sorted_species, rotation=45, ha='right', fontsize=11)
ax.set_ylabel('Recall', fontsize=13)
ax.set_title('Per-Class Validation Recall (Sorted by Training Count ↓)', fontsize=14, fontweight='bold', pad=20)
ax.set_ylim(-0.12, 1.1)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.suptitle('Per-Class Recall Comparison: Three Strategies', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig2_per_class_recall_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig2_per_class_recall_comparison.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 3: Recall Improvement Heatmap (Δ from Baseline)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Test recall deltas
delta_under = []
delta_over = []
for sp in species_order:
    b = baseline_test[baseline_test['species']==sp]['recall'].values[0]
    u = undersample_test[undersample_test['species']==sp]['recall'].values[0]
    o = oversample_test[oversample_test['species']==sp]['recall'].values[0]
    delta_under.append(u - b)
    delta_over.append(o - b)

delta_matrix = np.array([delta_under, delta_over])

im = axes[0].imshow(delta_matrix, aspect='auto', cmap='RdBu_r', vmin=-0.2, vmax=0.3)
for i in range(2):
    for j in range(10):
        val = delta_matrix[i, j]
        axes[0].text(j, i, f'{val:+.3f}', ha='center', va='center', 
                    color='white' if abs(val) > 0.1 else 'black', fontsize=10, fontweight='bold')

axes[0].set_xticks(range(10))
axes[0].set_xticklabels(species_order, rotation=45, ha='right', fontsize=11)
axes[0].set_yticks([0, 1])
axes[0].set_yticklabels(['Undersample - Baseline', 'Oversample - Baseline'], fontsize=11)
axes[0].set_title('Test Recall Improvement (Δ from Baseline)', fontsize=13, fontweight='bold', pad=15)
plt.colorbar(im, ax=axes[0], shrink=0.8, label='Recall Difference')

# Val recall deltas
delta_under_val = []
delta_over_val = []
for sp in species_order:
    b = baseline_val[baseline_val['species']==sp]['recall'].values[0]
    u = undersample_val[undersample_val['species']==sp]['recall'].values[0]
    o = oversample_val[oversample_val['species']==sp]['recall'].values[0]
    delta_under_val.append(u - b)
    delta_over_val.append(o - b)

delta_matrix_val = np.array([delta_under_val, delta_over_val])

im = axes[1].imshow(delta_matrix_val, aspect='auto', cmap='RdBu_r', vmin=-0.2, vmax=0.3)
for i in range(2):
    for j in range(10):
        val = delta_matrix_val[i, j]
        axes[1].text(j, i, f'{val:+.3f}', ha='center', va='center', 
                    color='white' if abs(val) > 0.1 else 'black', fontsize=10, fontweight='bold')

axes[1].set_xticks(range(10))
axes[1].set_xticklabels(species_order, rotation=45, ha='right', fontsize=11)
axes[1].set_yticks([0, 1])
axes[1].set_yticklabels(['Undersample - Baseline', 'Oversample - Baseline'], fontsize=11)
axes[1].set_title('Validation Recall Improvement (Δ from Baseline)', fontsize=13, fontweight='bold', pad=15)
plt.colorbar(im, ax=axes[1], shrink=0.8, label='Recall Difference')

plt.suptitle('Recall Change from Baseline: Positive = Improvement, Negative = Degradation', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig3_recall_improvement_heatmap.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig3_recall_improvement_heatmap.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 4: Majority vs Minority Gap Analysis
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, split_name, b_df, u_df, o_df in zip(axes, ['Test', 'Validation', 'Gap Reduction'], 
                                              [baseline_test, baseline_val, None],
                                              [undersample_test, undersample_val, None],
                                              [oversample_test, oversample_val, None]):
    
    if split_name == 'Gap Reduction':
        # Bar chart showing gap reduction
        gaps = {
            'Baseline': 0.2058,
            'Undersample': 0.1488,
            'Oversample': 0.0708
        }
        bars = ax.bar(gaps.keys(), gaps.values(), color=[STRAT_COLORS[k] for k in gaps], alpha=0.85, edgecolor='white', linewidth=2, width=0.5)
        for bar, val in zip(bars, gaps.values()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                    f'{val:.4f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
        ax.set_ylabel('Recall Gap (Majority - Minority)', fontsize=12)
        ax.set_title('Majority-Minority Recall Gap', fontsize=13, fontweight='bold')
        ax.axhline(y=0, color='black', linewidth=1)
        ax.set_ylim(0, 0.25)
        ax.grid(True, alpha=0.3, axis='y')
        # Add reduction percentages
        ax.annotate('27.7% ↓', xy=(1, 0.1488), xytext=(1.3, 0.1488), fontsize=11, fontweight='bold', color='#f39c12')
        ax.annotate('65.6% ↓', xy=(2, 0.0708), xytext=(2.3, 0.0708), fontsize=11, fontweight='bold', color='#2ecc71')
    else:
        # Grouped bars for majority/minority
        b_maj = np.mean([b_df[b_df['species']==s]['recall'].values[0] for s in majority])
        b_min = np.mean([b_df[b_df['species']==s]['recall'].values[0] for s in minority])
        u_maj = np.mean([u_df[u_df['species']==s]['recall'].values[0] for s in majority])
        u_min = np.mean([u_df[u_df['species']==s]['recall'].values[0] for s in minority])
        o_maj = np.mean([o_df[o_df['species']==s]['recall'].values[0] for s in majority])
        o_min = np.mean([o_df[o_df['species']==s]['recall'].values[0] for s in minority])

        x = np.arange(2)
        width = 0.22
        labels = ['Majority (5)', 'Minority (5)']
        
        for i, (strat, color, (maj, min)) in enumerate(zip(strategies, STRAT_COLORS.values(), 
                                                            [(b_maj, b_min), (u_maj, u_min), (o_maj, o_min)])):
            bars = ax.bar(x + (i - 1) * width, [maj, min], width, label=strat, color=color, alpha=0.85, edgecolor='white', linewidth=1)
            for bar, val in zip(bars, [maj, min]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel('Mean Recall', fontsize=12)
        ax.set_title(f'{split_name} Set: Majority vs Minority Recall', fontsize=13, fontweight='bold')
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('Majority vs Minority Class Recall Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig4_majority_minority_analysis.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig4_majority_minority_analysis.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 5: Confusion Matrices Comparison (Oversample vs Baseline)
# ============================================================
# We need to compute confusion matrices for all three
from ml.data import DataPipeline, load_config
import tensorflow as tf
from sklearn.metrics import confusion_matrix

config_path = Path('experiments/20261106T040844Z_improved_v1/config.yaml')
config = load_config(config_path)
pipeline = DataPipeline('data/metadata/splits.csv', config_path)

# Baseline model
model_b = tf.keras.models.load_model('experiments/20261106T040844Z_improved_v1/model.keras', compile=False)
test_rows = pipeline._rows_for_split('test')
test_dataset = pipeline.build_dataset('test', shuffle=False, augment=False)
probs_b = np.asarray(model_b.predict(test_dataset, verbose=0))
preds_b = probs_b.argmax(axis=1)
true_labels = test_rows['_label'].to_numpy(dtype=int)
cm_b = confusion_matrix(true_labels, preds_b, labels=range(len(pipeline.class_names)), normalize='true')

# Undersample model
model_u = tf.keras.models.load_model('experiments/20261125T080239Z_undersample/model.keras', compile=False)
probs_u = np.asarray(model_u.predict(test_dataset, verbose=0))
preds_u = probs_u.argmax(axis=1)
cm_u = confusion_matrix(true_labels, preds_u, labels=range(len(pipeline.class_names)), normalize='true')

# Oversample model
model_o = tf.keras.models.load_model('experiments/20261126T005902Z_oversample/model.keras', compile=False)
probs_o = np.asarray(model_o.predict(test_dataset, verbose=0))
preds_o = probs_o.argmax(axis=1)
cm_o = confusion_matrix(true_labels, preds_o, labels=range(len(pipeline.class_names)), normalize='true')

fig, axes = plt.subplots(1, 3, figsize=(24, 7))

for ax, matrix, title in zip(axes, [cm_b, cm_u, cm_o], 
                              ['Baseline (Class-Weighted)', 'Undersample (66/class)', 'Oversample (217/class)']):
    im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1.0)
    ax.set_xticks(range(len(pipeline.class_names)))
    ax.set_xticklabels(pipeline.class_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(pipeline.class_names)))
    ax.set_yticklabels(pipeline.class_names, fontsize=9)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True', fontsize=11)
    ax.set_title(f'{title}\nNormalized Confusion Matrix', fontsize=12, fontweight='bold')
    
    thresh = 0.5
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if val > 0:
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       color='white' if val > thresh else 'black', fontsize=8, fontweight='bold')
    
    plt.colorbar(im, ax=ax, shrink=0.8)

plt.suptitle('Test Set Normalized Confusion Matrices: Three Strategies', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig5_confusion_matrices_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig5_confusion_matrices_comparison.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 6: Jelutong & Sesendok Confusion Detail (Key Minority Classes)
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

minority_focus = ['jelutong', 'sesendok']
minority_idx = [species_order.index(s) for s in minority_focus]
all_strategies = [('Baseline', cm_b, STRAT_COLORS['Baseline']), 
                  ('Undersample', cm_u, STRAT_COLORS['Undersample']), 
                  ('Oversample', cm_o, STRAT_COLORS['Oversample'])]

for row_idx, true_cls in enumerate(minority_focus):
    true_idx = species_order.index(true_cls)
    for col_idx, (strat_name, matrix, color) in enumerate(all_strategies):
        ax = axes[row_idx, col_idx]
        row_data = matrix[true_idx]
        # Top 5 predictions
        top5_idx = np.argsort(row_data)[-5:][::-1]
        top5_vals = [row_data[i] for i in top5_idx]
        top5_labels = [species_order[i][:8] for i in top5_idx]
        
        bars = ax.bar(range(5), top5_vals, color=color, alpha=0.85, edgecolor='white', linewidth=1)
        ax.set_xticks(range(5))
        ax.set_xticklabels(top5_labels, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('Normalized Probability', fontsize=10)
        ax.set_title(f'{strat_name}: True={true_cls}', fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, top5_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        # Highlight correct prediction
        correct_pos = np.where(np.array(top5_idx) == true_idx)[0]
        if len(correct_pos) > 0:
            bars[correct_pos[0]].set_edgecolor('green')
            bars[correct_pos[0]].set_linewidth(3)

plt.suptitle('Top-5 Predictions for Key Minority Classes (Jelutong & Sesendok)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'fig6_minority_confusion_detail.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig6_minority_confusion_detail.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 7: Training Data Volume vs Performance
# ============================================================
fig, ax = plt.subplots(figsize=(12, 7))

# Training sample counts per strategy
strat_train_counts = {
    'Baseline': 1101,      # original imbalanced
    'Undersample': 660,    # 66 × 10
    'Oversample': 2170     # 217 × 10
}

macro_recalls = {
    'Baseline': get_metric(b_overall, 'test', 'macro_recall'),
    'Undersample': get_metric(u_overall, 'test', 'macro_recall'),
    'Oversample': get_metric(o_overall, 'test', 'macro_recall')
}

weighted_recalls = {
    'Baseline': get_metric(b_overall, 'test', 'weighted_recall'),
    'Undersample': get_metric(u_overall, 'test', 'weighted_recall'),
    'Oversample': get_metric(o_overall, 'test', 'weighted_recall')
}

accuracies = {
    'Baseline': get_metric(b_overall, 'test', 'accuracy'),
    'Undersample': get_metric(u_overall, 'test', 'accuracy'),
    'Oversample': get_metric(o_overall, 'test', 'accuracy')
}

# Scatter with lines
x_vals = [strat_train_counts[s] for s in strategies]
for metric_name, metric_dict, marker, label in [
    ('Macro Recall', macro_recalls, 'o', 'Macro Recall'),
    ('Weighted Recall', weighted_recalls, 's', 'Weighted Recall'),
    ('Accuracy', accuracies, '^', 'Accuracy')
]:
    y_vals = [metric_dict[s] for s in strategies]
    ax.plot(x_vals, y_vals, marker=marker, markersize=12, linewidth=3, 
            label=label, color=STRAT_COLORS[strategies[1]], alpha=0.8)
    for x, y, s in zip(x_vals, y_vals, strategies):
        ax.annotate(f'{s}\n{y:.3f}', (x, y), textcoords="offset points", xytext=(0, 15), 
                   ha='center', fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor=STRAT_COLORS[s], alpha=0.7, edgecolor='white'))

ax.set_xlabel('Training Samples (Total)', fontsize=13)
ax.set_ylabel('Test Score', fontsize=13)
ax.set_title('Training Data Volume vs Performance\n(Balanced strategies use different total samples)', fontsize=14, fontweight='bold', pad=20)
ax.set_xscale('log')
ax.set_ylim(0.55, 0.8)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add vertical lines for each strategy
for s in strategies:
    ax.axvline(x=strat_train_counts[s], color=STRAT_COLORS[s], linestyle=':', alpha=0.5)

plt.tight_layout()
plt.savefig(output_dir / 'fig7_training_volume_vs_performance.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig7_training_volume_vs_performance.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 8: Summary Comparison Table Visualization
# ============================================================
fig, ax = plt.subplots(figsize=(16, 6))
ax.axis('tight')
ax.axis('off')

# Prepare comprehensive comparison table
metrics_list = ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 
                'Weighted Precision', 'Weighted Recall', 'Weighted F1',
                'Maj Recall', 'Min Recall', 'Gap']

table_data = []
for strat, df in strat_dfs.items():
    row = [strat]
    for m in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 
              'weighted_precision', 'weighted_recall', 'weighted_f1']:
        row.append(f'{get_metric(df, "test", m):.4f}')
    # Majority/minority
    if strat == 'Baseline':
        test_df = baseline_test
    elif strat == 'Undersample':
        test_df = undersample_test
    else:
        test_df = oversample_test
    maj_r = np.mean([test_df[test_df['species']==s]['recall'].values[0] for s in majority])
    min_r = np.mean([test_df[test_df['species']==s]['recall'].values[0] for s in minority])
    row.append(f'{maj_r:.4f}')
    row.append(f'{min_r:.4f}')
    row.append(f'{maj_r - min_r:.4f}')
    table_data.append(row)

col_labels = ['Strategy'] + metrics_list

tbl = ax.table(cellText=table_data, colLabels=col_labels, loc='center', 
               cellLoc='center', colWidths=[0.12] + [0.088]*10)
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1, 2.5)

# Style header
for i in range(len(col_labels)):
    cell = tbl[(0, i)]
    cell.set_facecolor('#2c3e50')
    cell.set_text_props(weight='bold', color='white')

# Color strategy rows
strat_row_colors = [STRAT_COLORS['Baseline'], STRAT_COLORS['Undersample'], STRAT_COLORS['Oversample']]
for row_idx in range(1, 4):
    for col_idx in range(len(col_labels)):
        cell = tbl[(row_idx, col_idx)]
        cell.set_facecolor(strat_row_colors[row_idx-1])
        cell.set_alpha(0.3)
        cell.set_text_props(weight='bold', color=strat_row_colors[row_idx-1])

# Highlight best in each column (columns 1-10, skip strategy name)
for col_idx in range(1, len(col_labels)):
    vals = [float(table_data[r][col_idx]) for r in range(3)]
    best_idx = np.argmax(vals)
    cell = tbl[(best_idx + 1, col_idx)]
    cell.set_facecolor('#d4f6d4')
    cell.set_text_props(weight='bold', fontsize=12)

plt.title('Three-Strategy Comparison Summary (Test Set) - Green = Best per Metric', fontsize=14, fontweight='bold', pad=20)
plt.savefig(output_dir / 'fig8_summary_table.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig8_summary_table.pdf', bbox_inches='tight')
plt.close()

print(f"Strategy comparison figures saved to {output_dir}")
print("\nGenerated files:")
for f in sorted(output_dir.glob('fig*.png')):
    print(f"  {f.name}")