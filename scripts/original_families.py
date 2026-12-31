"""Holm-adjusted tests with the contrast families of notebooks 01 and 02, computed from the saved forecasts (MSE).

Table 2 of the paper uses these families for the contrasts of the original study.
Output: results/original_families.csv

The pool ENS-AdaState belongs to the combination family, but its forecasts were not saved. The column p_holm assumes
p = 1 for that contrast and p_holm_if_missing_p_is_0 assumes p = 0. The two columns bracket the value of notebook 02;
within Table 2 they give a different count only for GRU-E -> ENS-Mean at h = 4 (5/0 or 6/0; notebook 02 gives 6/0).
"""
from pathlib import Path
import pandas as pd
from stats_utils import dm_hln, gain, holm, boot_ci

ROOT = Path(__file__).resolve().parents[1]
RUNS = ['BTCUSDT_A', 'BTCUSDT_B', 'ETHUSDT_A', 'ETHUSDT_B', 'SOLUSDT_A', 'SOLUSDT_B']
FAMILIES = {
    'Preprocessing: cumulative': [('GRU-B0', 'GRU-B1'), ('GRU-B1', 'GRU-B2'), ('GRU-B2', 'GRU-B3'), ('GRU-B3', 'GRU-E'), ('GRU-B0', 'GRU-E'), ('XGB-B0', 'XGB-E')],
    'Causal decomposition': [('GRU-E', 'GRU-EA'), ('GRU-E', 'GRU-EV'), ('GRU-E', 'GRU-EAV'), ('XGB-E', 'XGB-EAV')],
    'Leakage (diagnostic)': [('GRU-EV', 'GRU-EVL')],
    'News': [('B0R-X', 'B0R-T'), ('GRU-E', 'ER-X'), ('ER-X', 'ER-N'), ('ER-N', 'ER-T'), ('ER-X', 'ER-T'), ('ER-S', 'ER-T'), ('ER-X', 'ER-TD'), ('ER-X', 'ER-TA')],
    'Forecast combination': [('HAR-D', 'ENS-Mean'), ('XGB-E', 'ENS-Mean'), ('GRU-E', 'ENS-Mean'), ('ENS-Mean-NT', 'ENS-Mean'),
                             ('ENS-Mean-Min', 'ENS-Mean'), ('ENS-Mean', 'ENS-Stack'), ('ENS-Mean', 'ENS-AdaState')],
    'Seasonal HAR benchmark': [('HAR-D', 'HAR-DS'), ('HAR-DS', 'HARQ-DS'), ('HAR-DS', 'HARRS-DS'), ('HAR-DS', 'GRU-E'), ('HAR-DS', 'XGB-E'),
                               ('HAR-DS', 'HAR-RX'), ('HAR-DS', 'ENS-Mean'), ('HAR-DS', 'ENS-Mean-NTS'), ('ENS-Mean-NT', 'ENS-Mean-NTS')],
    'Seasonality (all assets)': [('GRU-B0', 'GRU-B2'), ('GRU-E-noSEAS', 'GRU-E'), ('GRU-B0', 'GRU-E')],
    'Sentiment indices': [('GRU-E', 'GRU-E-C'), ('GRU-E-C', 'GRU-E-S'), ('GRU-E-SP', 'GRU-E-S'), ('HAR-DS', 'HAR-DS-C'), ('HAR-DS-C', 'HAR-DS-S'),
                          ('HAR-DS-SP', 'HAR-DS-S'), ('XGB-E', 'XGB-E-S')],
    'Asset-tagged headlines': [('NA-S', 'NA-T'), ('ER-X', 'NA-T'), ('GRU-E', 'NA-T')],
}

rows = []
for run in RUNS:
    d = pd.read_csv(ROOT / 'forecasts' / f'forecasts_{run}.csv.gz')
    for h in (1, 2, 3, 4):
        loss = lambda m: ((d[f'y_h{h}'] - d[f'{m}_h{h}']) ** 2).to_numpy()
        for fam, pairs in FAMILIES.items():
            part, p_lo, p_hi = [], [], []
            for a, b in pairs:
                if b == 'ENS-AdaState':
                    p_lo.append(0.0); p_hi.append(1.0)
                    part.append(None)
                elif f'{a}_h{h}' in d and f'{b}_h{h}' in d:
                    la, lb = loss(a), loss(b)
                    st, p = dm_hln(la, lb, h)
                    lo, hi = boot_ci(la, lb)
                    part.append(dict(run=run, family=fam, A=a, B=b, h=h, gain_pct=gain(la, lb), ci_lo=lo, ci_hi=hi, DM=st, p=p))
                    p_lo.append(p); p_hi.append(p)
            for r, x, y in zip(part, holm(p_lo), holm(p_hi)):
                if r:
                    rows.append({**r, 'p_holm': y, 'p_holm_if_missing_p_is_0': x})
T = pd.DataFrame(rows)
T.to_csv(ROOT / 'results' / 'original_families.csv', index=False, float_format='%.10g')
for (fam, a, b, h), g in T[T.h.isin([1, 4])].groupby(['family', 'A', 'B', 'h'], sort=False):
    c = ['{}/{}'.format(((g[k] < .05) & (g.gain_pct > 0)).sum(), ((g[k] < .05) & (g.gain_pct < 0)).sum()) for k in ('p_holm', 'p_holm_if_missing_p_is_0')]
    print(f'{fam:<26}{a:>13} -> {b:<13} h={h} {g.gain_pct.min():6.1f} to {g.gain_pct.max():5.1f}  runs {len(g)}  sig +/- {c[0]}' + ('' if c[0] == c[1] else f'  or {c[1]}'))
s = T[T.family == 'Sentiment indices']
print('Sentiment cells:', len(s), '| significantly positive', ((s.p_holm < .05) & (s.gain_pct > 0)).sum(), '| significantly negative', ((s.p_holm < .05) & (s.gain_pct < 0)).sum())
