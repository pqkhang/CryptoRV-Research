"""HAR-X vs GRU-E-cold and GRU-E-cold vs ENS-Mean, computed from the saved forecasts.

These two contrasts were added to the cold-start family after the first cold-start results.
Output: results/harx_vs_cold_gru.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from stats_utils import boot_ci, dm_hln, gain, holm

ROOT = Path(__file__).resolve().parents[1]
RUNS = ['BTCUSDT_A', 'BTCUSDT_B', 'ETHUSDT_A', 'ETHUSDT_B', 'SOLUSDT_A', 'SOLUSDT_B']
FAMILY = [('GRU-E-cold', 'GRU-E'), ('GRU-B0-cold', 'GRU-E-cold'), ('GRU-noSEAS-cold', 'GRU-E-cold'),
          ('HAR-DS', 'GRU-E-cold'), ('HAR-X12', 'GRU-E-cold'), ('GRU-E-cold', 'ENS-Mean')]
BLOCKS = [24, 48, 144, 240, 672]

rows = []
for run in RUNS:
    d = pd.read_csv(ROOT / 'forecasts' / f'forecasts_{run}.csv.gz')
    for loss in ('MSE', 'MAE'):
        for h in (1, 2, 3, 4):
            part = []
            for a, b in FAMILY:
                ea, eb = ((d[f'y_h{h}'] - d[f'{m}_h{h}']).to_numpy() for m in (a, b))
                la, lb = (ea ** 2, eb ** 2) if loss == 'MSE' else (np.abs(ea), np.abs(eb))
                r = dict(run=run, loss=loss, h=h, A=a, B=b, gain_pct=gain(la, lb))
                r['DM'], r['p'] = dm_hln(la, lb, h)
                r['p_nw48'], r['p_nw96'] = dm_hln(la, lb, h, 48)[1], dm_hln(la, lb, h, 96)[1]
                for bl in BLOCKS:
                    r[f'ci_lo_{bl}'], r[f'ci_hi_{bl}'] = boot_ci(la, lb, bl)
                part.append(r)
            for c in ('p', 'p_nw48', 'p_nw96'):
                for r, v in zip(part, holm([r[c] for r in part])):
                    r[c + '_holm'] = v
            rows += part
T = pd.DataFrame(rows)
T.to_csv(ROOT / 'results' / 'harx_vs_cold_gru.csv', index=False, float_format='%.6g')

ref = pd.read_excel(ROOT / 'results' / 'phase2_summary.xlsx', sheet_name='all_contrasts')
m = T.merge(ref, on=['run', 'loss', 'h', 'A', 'B'], suffixes=('', '_ref'))
print(f'Check against phase2_summary.xlsx ({len(m)} rows): largest difference in gain = {(m.gain_pct - m.gain_pct_ref).abs().max():.1e}, '
      f'p = {(m.p - m.p_ref).abs().max():.1e}, interval = {(m.ci_lo_48 - m.ci_lo).abs().max():.1e}')
for (a, b, h), g in T[(T.loss == 'MSE') & T.h.isin([1, 4])].groupby(['A', 'B', 'h'], sort=False):
    s = g.p_holm < .05
    print(f'{a:>16} -> {b:<11} h={h}: {g.gain_pct.min():6.1f} to {g.gain_pct.max():5.1f}%  sig +/- {(s & (g.gain_pct > 0)).sum()}/{(s & (g.gain_pct < 0)).sum()}'
          f'  intervals above zero: {(g.ci_lo_48 > 0).sum()}')
