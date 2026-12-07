"""E3e control: forecasting under S3's own hard-threshold rule (S4h-hard) vs S3, so the forecast effect is not mixed with the
soft-scoring rule. N in (1,6,24,72,168), p_miss=0, load 0.7, 30 seeds. Resumable per N. Output ./results/E3e/N*.csv"""
import sys, os, csv
sys.path.insert(0, '.')
from dataclasses import replace
from referral_sim_core import *
from strategies_extra import PriorSim
from predictors_io import load_predictors
os.makedirs('./results/E3e', exist_ok=True); pred = load_predictors()
for N in [int(a) for a in sys.argv[1:]] or [1, 6, 24, 72, 168]:
    path = f'./results/E3e/N{N}.csv'
    if os.path.exists(path): continue
    rows = [dict(S="S4h-hard", N=N, seed=sd, **PriorSim(replace(Config(), N=N), sd, "S4h-hard", pred=pred).run()) for sd in range(1, 31)]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, sorted(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', path)
