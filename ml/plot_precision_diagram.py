"""Plot precision diagram for all species - saves to reports/imbalance_analysis/"""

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

metadata = pd.read_csv('data/metadata/metadata.csv')
splits = pd.read_csv('data/metadata/splits.csv')
merged = metadata.merge(splits[['image_filename', 'split']], on='image_filename')
train_dist = merged[merged['split']=='train']['species_code'].value_counts().sort_index()

species_order = train_dist.index.tolist()
train_counts = train_dist.values

test_precisions = [test_df[test_df['species']==s]['precision'].values[0] for s in species_order]
test_recalls = [test_df[test_df['species']==s]['recall'].values[0] for s in species_order]
test_f1s = [test_df[test_df['species']==s]['f1'].values[0] for s in species_order]
test_supports = [test_df[test_df['species']==s]['support'].values[0] for s in species_order]

val_precisions = [val_df[val_df['species']==s]['precision'].values[0] for s in species_order]
val_recalls = [val_df[val_df['species']==s]['recall'].values[0] for s in species_order]

# Overall metrics
overall = pd.read_csv('reports/evaluation/20261106T040844Z_improved_v1/overall_metrics.csv')
macro_prec = overall[(overall['split']=='test') & (overall['metric']=='macro_precision')]['value'].values[0]
weighted_prec = overall[(overall['split']=='test') & (overall['metric']=='weighted_precision')]['value'].values[0]

# Style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
COLORS = sns.color_palette("husl", 10)

output_dir = Path('reports/imbalance_analysis')
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# FIGURE: Precision per Species - Main Diagram
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# --- 1a: Horizontal Bar Chart (Test Precision) ---
ax = axes[0, 0]
# Sort by precision for clarity
sorted_idx = np.argsort(test_precisions)
sorted_species = [species_order[i] for i in sorted_idx]
sorted_prec = [test_precisions[i] for i in sorted_idx]
sorted_train = [train_counts[i] for i in sorted_idx]

bars = ax.barh(range(len(sorted_species)), sorted_prec, height=0.6, 
               color=[COLORS[species_order.index(s)] for s in sorted_species], 
               alpha=0.85, edgecolor='white', linewidth=1)

# Add value labels
for i, (bar, prec, train, sp) in enumerate(zip(bars, sorted_prec, sorted_train, sorted_species)):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
            f'{prec:.3f} (n={train})', va='center', ha='left', fontsize=10, fontweight='bold')

ax.set_yticks(range(len(sorted_species)))
ax.set_yticklabels(sorted_species, fontsize=11)
ax.set_xlabel('Test Precision', fontsize=12)
ax.set_title('Test Precision per Species (Sorted Low → High)\nwith Training Sample Counts', fontsize=13, fontweight='bold', pad=15)
ax.set_xlim(0, 1.15)
ax.axvline(x=macro_prec, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Macro Precision = {macro_prec:.3f}')
ax.axvline(x=weighted_prec, color='blue', linestyle='--', linewidth=2, alpha=0.7, label=f'Weighted Precision = {weighted_prec:.3f}')
ax.legend(fontsize=11, loc='lower right')
ax.grid(True, alpha=0.3, axis='x')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# --- 1b: Precision by Training Count Order ---
ax = axes[0, 1]
# Sort by training count descending
sorted_idx2 = np.argsort(train_counts)[::-1]
sorted_species2 = [species_order[i] for i in sorted_idx2]
sorted_prec2 = [test_precisions[i] for i in sorted_idx2]
sorted_train2 = [train_counts[i] for i in sorted_idx2]

x_pos = np.arange(len(sorted_species2))
bars = ax.bar(x_pos, sorted_prec2, width=0.6, 
              color=[COLORS[species_order.index(s)] for s in sorted_species2], 
              alpha=0.85, edgecolor='white', linewidth=1)

# Add value labels on bars
for bar, prec, train in zip(bars, sorted_prec2, sorted_train2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{prec:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    # Add train count below
    ax.text(bar.get_x() + bar.get_width()/2, -0.05, 
            f'n={train}', ha='center', va='top', fontsize=9, color='gray')

ax.set_xticks(x_pos)
ax.set_xticklabels(sorted_species2, rotation=45, ha='right', fontsize=11)
ax.set_ylabel('Test Precision', fontsize=12)
ax.set_title('Test Precision per Species (Sorted by Training Count ↓)', fontsize=13, fontweight='bold', pad=15)
ax.axhline(y=macro_prec, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Macro = {macro_prec:.3f}')
ax.axhline(y=weighted_prec, color='blue', linestyle='--', linewidth=2, alpha=0.7, label=f'Weighted = {weighted_prec:.3f}')
ax.legend(fontsize=11)
ax.set_ylim(0, 1.1)
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# --- 1c: Precision vs Recall Scatter ---
ax = axes[1, 0]
for i, (sp, prec, rec, train) in enumerate(zip(species_order, test_precisions, test_recalls, train_counts)):
    ax.scatter(rec, prec, s=150 + train, color=COLORS[i], alpha=0.8, 
               edgecolors='white', linewidth=1.5, zorder=3, label=sp)
    ax.annotate(sp, (rec, prec), textcoords="offset points", xytext=(0, 10), 
               ha='center', fontsize=9, fontweight='bold')

ax.set_xlabel('Test Recall', fontsize=12)
ax.set_ylabel('Test Precision', fontsize=12)
ax.set_title('Precision vs Recall per Species\n(Bubble size = Training Count)', fontsize=13, fontweight='bold', pad=15)
ax.axhline(y=macro_prec, color='red', linestyle='--', alpha=0.5)
ax.axvline(x=overall[(overall['split']=='test') & (overall['metric']=='macro_recall')]['value'].values[0], 
           color='red', linestyle='--', alpha=0.5)
ax.axhline(y=weighted_prec, color='blue', linestyle='--', alpha=0.5)
ax.axvline(x=overall[(overall['split']=='test') & (overall['metric']=='weighted_recall')]['value'].values[0], 
           color='blue', linestyle='--', alpha=0.5)
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# Add quadrant labels
ax.text(0.25, 0.85, 'Low Recall\nHigh Precision', ha='center', va='center', fontsize=10, 
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
ax.text(0.75, 0.85, 'High Recall\nHigh Precision', ha='center', va='center', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
ax.text(0.25, 0.25, 'Low Recall\nLow Precision', ha='center', va='center', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
ax.text(0.75, 0.25, 'High Recall\nLow Precision', ha='center', va='center', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

# --- 1d: Test vs Validation Precision ---
ax = axes[1, 1]
x = np.arange(len(species_order))
width = 0.35
bars1 = ax.bar(x - width/2, test_precisions, width, label='Test Precision', color='#3498db', alpha=0.85, edgecolor='white')
bars2 = ax.bar(x + width/2, val_precisions, width, label='Val Precision', color='#f39c12', alpha=0.85, edgecolor='white')

for bar, val in zip(bars1, test_precisions):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.2f}', 
            ha='center', va='bottom', fontsize=8, fontweight='bold')
for bar, val in zip(bars2, val_precisions):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.2f}', 
            ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(species_order, rotation=45, ha='right', fontsize=10)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Test vs Validation Precision per Species', fontsize=13, fontweight='bold', pad=15)
ax.legend(fontsize=11)
ax.set_ylim(0, 1.1)
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.suptitle('Precision Analysis - KenalKayu Test Set (EfficientNetB0, Class-Weighted)', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig(output_dir / 'precision_diagram.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'precision_diagram.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 2: Detailed Precision Table Visualization
# ============================================================
fig, ax = plt.subplots(figsize=(14, 6))
ax.axis('tight')
ax.axis('off')

# Prepare table data
table_data = []
for i, sp in enumerate(species_order):
    table_data.append([
        sp,
        f'{train_counts[i]}',
        f'{test_supports[i]}',
        f'{test_precisions[i]:.4f}',
        f'{test_recalls[i]:.4f}',
        f'{test_f1s[i]:.4f}',
        f'{val_precisions[i]:.4f}',
        f'{val_recalls[i]:.4f}'
    ])

# Add summary rows
table_data.append(['', '', '', '', '', '', '', ''])
table_data.append(['MACRO AVERAGE', '', '', f'{macro_prec:.4f}', 
                   f'{overall[(overall["split"]=="test") & (overall["metric"]=="macro_recall")]["value"].values[0]:.4f}',
                   f'{overall[(overall["split"]=="test") & (overall["metric"]=="macro_f1")]["value"].values[0]:.4f}',
                   f'{overall[(overall["split"]=="val") & (overall["metric"]=="macro_precision")]["value"].values[0]:.4f}',
                   f'{overall[(overall["split"]=="val") & (overall["metric"]=="macro_recall")]["value"].values[0]:.4f}'])
table_data.append(['WEIGHTED AVERAGE', '', '', f'{weighted_prec:.4f}',
                   f'{overall[(overall["split"]=="test") & (overall["metric"]=="weighted_recall")]["value"].values[0]:.4f}',
                   f'{overall[(overall["split"]=="test") & (overall["metric"]=="weighted_f1")]["value"].values[0]:.4f}',
                   f'{overall[(overall["split"]=="val") & (overall["metric"]=="weighted_precision")]["value"].values[0]:.4f}',
                   f'{overall[(overall["split"]=="val") & (overall["metric"]=="weighted_recall")]["value"].values[0]:.4f}'])

col_labels = ['Species', 'Train\nCount', 'Test\nSupport', 'Test\nPrecision', 'Test\nRecall', 'Test\nF1', 'Val\nPrecision', 'Val\nRecall']

tbl = ax.table(cellText=table_data, colLabels=col_labels, loc='center', 
               cellLoc='center', colWidths=[0.14, 0.09, 0.09, 0.11, 0.11, 0.11, 0.11, 0.11])
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1, 2.2)

# Style header
for i in range(len(col_labels)):
    cell = tbl[(0, i)]
    cell.set_facecolor('#2c3e50')
    cell.set_text_props(weight='bold', color='white', fontsize=11)

# Style summary rows
for row_idx in [len(species_order)+1, len(species_order)+2]:
    for col_idx in range(len(col_labels)):
        cell = tbl[(row_idx, col_idx)]
        cell.set_facecolor('#e8f4fd')
        cell.set_text_props(weight='bold', fontsize=11)

# Alternate row colors
for row_idx in range(1, len(species_order)+1):
    if row_idx % 2 == 0:
        for col_idx in range(len(col_labels)):
            cell = tbl[(row_idx, col_idx)]
            cell.set_facecolor('#f8f9fa')

# Color code precision cells (test precision column = 3)
for row_idx in range(1, len(species_order)+1):
    cell = tbl[(row_idx, 3)]
    prec_val = test_precisions[row_idx-1]
    if prec_val >= 0.8:
        cell.set_facecolor('#d4f6d4')  # green
    elif prec_val >= 0.6:
        cell.set_facecolor('#fff3cd')  # yellow
    else:
        cell.set_facecolor('#f8d7da')  # red

plt.title('Precision & Recall Summary Table - All Species', fontsize=14, fontweight='bold', pad=20)
plt.savefig(output_dir / 'precision_table.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'precision_table.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 3: Precision Distribution Summary
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# 3a: Histogram
ax = axes[0]
n, bins, patches = ax.hist(test_precisions, bins=8, range=(0, 1), 
                            color='#3498db', alpha=0.75, edgecolor='white', linewidth=1.5)
ax.axvline(macro_prec, color='red', linestyle='--', linewidth=2, label=f'Macro = {macro_prec:.3f}')
ax.axvline(weighted_prec, color='blue', linestyle='--', linewidth=2, label=f'Weighted = {weighted_prec:.3f}')
ax.axvline(np.mean(test_precisions), color='green', linestyle='--', linewidth=2, label=f'Mean = {np.mean(test_precisions):.3f}')
ax.set_xlabel('Test Precision', fontsize=11)
ax.set_ylabel('Number of Species', fontsize=11)
ax.set_title('Distribution of Per-Species Precision', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 3b: Box plot with points
ax = axes[1]
bp = ax.boxplot([test_precisions], patch_artist=True, widths=0.4, 
                tick_labels=['All Species'])
bp['boxes'][0].set_facecolor('#3498db')
bp['boxes'][0].set_alpha(0.7)
for median in bp['medians']:
    median.set_color('black')
    median.set_linewidth(2)
# Overlay individual points
for i, (prec, sp) in enumerate(zip(test_precisions, species_order)):
    ax.scatter(1, prec, s=100, color=COLORS[i], alpha=0.8, edgecolors='white', linewidth=1, zorder=3)
    ax.annotate(sp, (1.05, prec), fontsize=9, fontweight='bold', va='center')
ax.set_ylabel('Test Precision', fontsize=11)
ax.set_title('Precision Distribution with Species Labels', fontsize=12, fontweight='bold')
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 3c: Cumulative precision curve
ax = axes[2]
sorted_prec = np.sort(test_precisions)[::-1]
cumsum = np.cumsum(sorted_prec) / np.sum(sorted_prec)
ax.plot(range(1, 11), cumsum, 'o-', color='#2c3e50', linewidth=2, markersize=8)
ax.plot([1, 10], [0.1, 1.0], 'k--', alpha=0.5, label='Perfect Equality')
ax.fill_between(range(1, 11), cumsum, np.linspace(0.1, 1.0, 10), alpha=0.2, color='#2c3e50')
ax.set_xticks(range(1, 11))
ax.set_xticklabels([species_order[np.argsort(test_precisions)[::-1][i]] for i in range(10)], 
                   rotation=45, ha='right', fontsize=9)
ax.set_xlabel('Species (Ranked by Precision)', fontsize=11)
ax.set_ylabel('Cumulative Precision Fraction', fontsize=11)
ax.set_title('Lorenz Curve: Precision Inequality', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Gini for precision
gini_prec = 1 - 2 * np.trapezoid(cumsum, np.linspace(0.1, 1.0, 10))
ax.text(0.05, 0.9, f'Gini = {gini_prec:.3f}', transform=ax.transAxes, 
        fontsize=12, fontweight='bold', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.suptitle('Precision Distribution Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'precision_distribution.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'precision_distribution.pdf', bbox_inches='tight')
plt.close()

print(f"Precision diagrams saved to {output_dir}")
print("\n=== Precision Summary ===")
for sp, prec, rec, f1, train in zip(species_order, test_precisions, test_recalls, test_f1s, train_counts):
    print(f'{sp:12s} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | Train: {train}')
print(f"\nMacro Precision: {macro_prec:.4f}")
print(f"Weighted Precision: {weighted_prec:.4f}")
print(f"Precision Gini: {gini_prec:.4f}")