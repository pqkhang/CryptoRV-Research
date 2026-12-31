"""Rebuild Table 2, Table 3, Table 4 and Fig. 1 of the paper from results/. No GPU or raw data needed.

Run harx_vs_cold_gru.py and original_families.py first. Output: paper_output/
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper_output'
OUT.mkdir(exist_ok=True)
S = pd.read_excel(ROOT / 'results' / 'phase2_summary.xlsx', sheet_name=None)
X = pd.read_csv(ROOT / 'results' / 'harx_vs_cold_gru.csv')
O = pd.read_csv(ROOT / 'results' / 'original_families.csv')
NAME = {'HAR-X12': 'HAR-X', 'HAR-D-TWK-R48': 'HAR-D+', 'GRU-E-noSEAS': 'noSEAS'}
nm = lambda m: NAME.get(m, m)
fmt = lambda v: f'{v:.1f}'.replace('-0.0', '0.0')

# ---- Table 2: ranges and Holm-adjusted counts, MSE ----
A = S['all_contrasts']
A = A[A.loss == 'MSE']
PAIRS = [('GRU-E-noSEAS', 'GRU-E'), ('GRU-B0', 'GRU-E'), ('HAR-D', 'HAR-DS'), ('HAR-D', 'HAR-D-TWK-R48'), ('HAR-D-TWK-R48', 'HAR-DS'),
         ('HAR-DS', 'GRU-E'), ('HAR-DS', 'XGB-E'), ('HAR-DS', 'GRU-E-cold'), ('HAR-DS', 'HAR-X12'), ('HAR-X12', 'GRU-E'),
         ('HAR-X12', 'GRU-E-cold'), ('XGB-E', 'XGB-EAV'), ('XGB-DS', 'XGB-DS-AV'), ('GRU-E', 'GRU-EAV'), ('GRU-EV', 'GRU-EVL'),
         ('ER-X', 'ER-T'), ('ER-S', 'ER-T'), ('NA-S', 'NA-T'), ('GRU-E-C', 'GRU-E-S'), ('HAR-DS', 'ENS-Mean'), ('HAR-DS', 'ENS-Mean-NTS'),
         ('GRU-E', 'ENS-Mean'), ('HAR-X12', 'ENS-Mean (ds)'), ('ENS-Mean', 'ENS-Stack')]
rows = []
for a, b in PAIRS:
    # original contrasts: families of notebooks 01-02; contrasts added in review: families of notebook 03
    src = next(t for t in (O, A, X[X.loss == 'MSE']) if ((t.A == a) & (t.B == b)).any())
    r = {'A': nm(a), 'B': nm(b)}
    for h in (1, 4):
        g = src[(src.A == a) & (src.B == b) & (src.h == h)].drop_duplicates('run')
        s = g.p_holm < .05
        r[f'range h={h}'] = f'{fmt(g.gain_pct.min())} to {fmt(g.gain_pct.max())}'
        r[f'sig +/- h={h}'] = f'{(s & (g.gain_pct > 0)).sum()}/{(s & (g.gain_pct < 0)).sum()}'
        r['runs'] = len(g)
    rows.append(r)
T2 = pd.DataFrame(rows)
# GRU-E -> ENS-Mean at h = 4: 5/0 here, 6/0 in notebook 02 and in the paper (see original_families.py)

# ---- Table 3: MSE relative to HAR-D ----
L = S['losses']
M3 = ['HAR-DS', 'HAR-X12', 'XGB-E', 'XGB-EAV', 'GRU-B0', 'GRU-E', 'ER-X', 'ER-T', 'ENS-Mean', 'ENS-Hedge', 'ENS-Stack', 'ENS-Mean-NT', 'ENS-Mean-NTS']
q = L[(L.loss == 'MSE') & L.h.isin([1, 4]) & ~L.run.str.endswith('_C')]
T3 = q[q.model.isin(M3)].pivot(index='model', columns=['run', 'h'], values='ratio_HAR-D').loc[M3]
c = A[(A.A == 'HAR-DS') & (A.B == 'GRU-E-cold')].drop_duplicates(['run', 'h']).set_index(['run', 'h']).gain_pct
T3.loc['GRU-E-cold'] = [T3.loc['HAR-DS', k] * (1 - c[k] / 100) for k in T3.columns]
T3.loc['HAR-D (level)'] = q[q.model == 'HAR-D'].set_index(['run', 'h']).level.reindex(T3.columns)
T3 = T3.rename(index=nm).round(3)

# ---- Table 4: loss reduction relative to HAR-DS ----
rows = []
for m in ['HAR-X12', 'XGB-E', 'XGB-DS', 'GRU-E', 'GRU-E-cold', 'ENS-Mean', 'ENS-Mean-NT', 'ENS-Mean-NTS']:
    r = {'model': nm(m)}
    for ls, hold in (('MSE', False), ('MAE', False), ('QLIKE', False), ('MSE', True)):
        for h in (1, 4):
            if m == 'GRU-E-cold':
                f = S['all_contrasts']
                v = f[(f.A == 'HAR-DS') & (f.B == m) & (f.loss == ls) & (f.h == h)].gain_pct[:0 if hold else None]
            else:
                v = L[(L.model == m) & (L.loss == ls) & (L.h == h) & (L.run.str.endswith('_C') == hold)]['gain_vs_HAR-DS_pct']
            r[f'{"hold-out " if hold else ""}{ls} h={h}'] = f'{fmt(v.min())} to {fmt(v.max())}' if len(v) else '-'
    rows.append(r)
T4 = pd.DataFrame(rows)

with pd.ExcelWriter(OUT / 'tables.xlsx') as xw:
    T2.to_excel(xw, sheet_name='Table 2', index=False)
    T3.to_excel(xw, sheet_name='Table 3')
    T4.to_excel(xw, sheet_name='Table 4', index=False)
for n, t in (('Table 2', T2), ('Table 3', T3), ('Table 4', T4)):
    print(f'\n{n}\n{t.to_string()}')

# ---- Fig. 1 ----
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})
COL = {'BTC': '#0072B2', 'ETH': '#D55E00', 'SOL': '#009E73'}
ROWS = [('RQ1', 'GRU-E-noSEAS', 'GRU-E'), ('RQ1', 'HAR-D', 'HAR-DS'), ('RQ1', 'HAR-DS', 'HAR-X12'), ('RQ1', 'HAR-DS', 'GRU-E'),
        ('RQ2', 'XGB-E', 'XGB-EAV'), ('RQ2', 'GRU-E', 'GRU-EAV'), ('RQ3', 'ER-X', 'ER-T'), ('RQ3', 'NA-S', 'NA-T'),
        ('RQ4', 'HAR-DS', 'ENS-Mean'), ('RQ4', 'GRU-E', 'ENS-Mean')]
fig, axs = plt.subplots(1, 2, figsize=(4.8, 3.75), sharey=True)
for ax, h in zip(axs, (1, 4)):
    for i, (_, a, b) in enumerate(ROWS):
        t = A[(A.A == a) & (A.B == b) & (A.h == h)].drop_duplicates('run')
        for k, r in enumerate(t.itertuples()):
            first, col, y = r.run.endswith('A'), COL[r.run[:3]], i + (k - 2.5) * .135
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=1.1, ls='-' if first else (0, (3, 1.3)))
            ax.plot(r.gain_pct, y, 'o' if first else 's', color=col, mfc=col if first else 'w', ms=3.2, mew=.9)
    for i in range(1, len(ROWS)):
        ax.axhline(i - .5, color='.85' if ROWS[i][0] == ROWS[i - 1][0] else '.35', lw=.6)
    ticks = [-10, -3, 0, 3, 10, 30]
    ax.axvline(0, color='k', lw=.7)
    ax.set_xscale('symlog', linthresh=2, linscale=.9)
    ax.set_xlim(-16, 34)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(v).replace('-', '−') for v in ticks], fontsize=8)
    ax.minorticks_off()
    ax.set_title(f'h = {h} ({30 * h} min)', fontsize=8.5)
    ax.set_xlabel('MSE gain G (%)', fontsize=8.5)
    ax.set_ylim(len(ROWS) - .5, -.5)
axs[0].set_yticks(range(len(ROWS)))
axs[0].set_yticklabels([f'{q_}  {nm(a)}\n→ {nm(b)}' for q_, a, b in ROWS], fontsize=8)
hd = [plt.Line2D([], [], color=COL[a], marker=m, mfc=COL[a] if m == 'o' else 'w', ms=4, ls='-' if m == 'o' else '--', lw=1.1, label=f'{a}-{p}')
      for a in COL for m, p in (('o', 'A'), ('s', 'B'))]
fig.tight_layout(w_pad=.6)
fig.legend(handles=hd, ncol=6, fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(.5, .015), columnspacing=.9, handletextpad=.35, handlelength=1.7)
fig.savefig(OUT / 'Fig1.png', dpi=450, bbox_inches='tight', pad_inches=.03)
print('\nSaved:', OUT)
