#!/usr/bin/env python3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
infile = ROOT / 'tables' / 'ifn_partition_all3elem_frac_negative_total_minimal.tsv'
outfile = ROOT / 'figures' / 'ifn_partition_all3elem_frac_negative_total_boxplot_top2pct_minmax_relabel.png'

df = pd.read_csv(infile, sep='\t')
q98 = df['bag2_condensate_score_probability'].quantile(0.98)
all_vals = df['frac_negative'].dropna().to_numpy()
top_vals = df.loc[df['bag2_condensate_score_probability'] >= q98, 'frac_negative'].dropna().to_numpy()

fig, ax = plt.subplots(figsize=(8.6, 5.8))
box = ax.boxplot(
    [all_vals, top_vals],
    tick_labels=['all motifs\n(25-35 aa)', 'top 2% motifs\nby BAG2 condensate score'],
    patch_artist=True,
    widths=0.55,
    showfliers=False,
    whis=(0, 100),
    medianprops=dict(color='black', linewidth=2),
    boxprops=dict(linewidth=1.5),
    whiskerprops=dict(linewidth=1.5),
    capprops=dict(linewidth=1.5),
)
for patch, color in zip(box['boxes'], ['gray', 'tab:blue']):
    patch.set_facecolor(color)
    patch.set_alpha(0.9)

ax.set_ylabel('fraction negative residues', fontsize=16)
ax.tick_params(axis='both', labelsize=16)
ax.grid(False)
ax.set_ylim(0, max(float(all_vals.max()), float(top_vals.max())) * 1.02)
fig.tight_layout()
fig.savefig(outfile, dpi=300, bbox_inches='tight')
print(f'q98 cutoff: {q98:.6f}')
print(f'all n={len(all_vals)} median={np.median(all_vals):.6f}')
print(f'top2pct n={len(top_vals)} median={np.median(top_vals):.6f}')
print(f'wrote {outfile}')
