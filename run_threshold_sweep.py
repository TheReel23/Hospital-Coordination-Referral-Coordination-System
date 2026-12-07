"""E3f: is the S4h-hard result an artifact of the 0.5 threshold? Sweep tau (route only to hospitals with P(free) >= tau).
N=6, load 0.7, 30 seeds. Compare with S3 (same hard rule, no forecast) and S4h (soft rule). Output ./results/E3f_threshold_sweep.csv"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from dataclasses import replace
from referral_sim_core import *
from strategies_extra import PriorSim
from predictors_io import load_predictors
pred = load_predictors(); cfg = replace(Config(), N=6); seeds = range(1, 31)
s0 = np.array([PriorSim(Config(), s, "S0").run()['rerefer'] for s in seeds])
rows = []
for tau in (0.5, 0.8, 0.9, 0.95, 0.98):
    r = np.array([PriorSim(cfg, s, "S4h-hard", pred=pred, tau=tau).run()['rerefer'] for s in seeds])
    rows.append(dict(rule=f'S4h-hard tau={tau}', V=(s0 - r).mean(), ci=1.96 * (s0 - r).std(ddof=1) / 30 ** .5))
for lab, S in (('S3 (hard, reports+in-flight)', 'S3'), ('S4h (soft probability score)', 'S4h')):
    r = np.array([PriorSim(cfg, s, S, pred=pred).run()['rerefer'] for s in seeds])
    rows.append(dict(rule=lab, V=(s0 - r).mean(), ci=1.96 * (s0 - r).std(ddof=1) / 30 ** .5))
df = pd.DataFrame(rows); df.to_csv('./results/E3f_threshold_sweep.csv', index=False); print(df.round(3).to_string(index=False))
