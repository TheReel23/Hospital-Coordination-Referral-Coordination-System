"""E3c: what do capacity reports (and forecasting) add beyond information-free baselines?
All at reporting interval N=6 h, p_miss=0 unless stated; 30 paired seeds; offered load 0.5 / 0.7 / 0.9.
 S0 nearest | S6 static Erlang prior (soft) | S7 dead reckoning from own referral log | S5-noinfo randomised top-3
 nearest, reports never arrive (information-free load spreader) | S2 stale reports | S3 stale + in-flight |
 S5 randomised top-3 with reports | S4h LightGBM forecast.
S4h uses a forecaster trained at the same load (train_forecaster.py 0.5 / 0.9; seeds disjoint from evaluation).
Usage: python run_experiment_E3c.py  (about 5 min, one core)"""
import sys, os, csv
sys.path.insert(0, '.')
from dataclasses import replace
from referral_sim_core import *
from strategies_extra import PriorSim, DeadReckonSim
from predictors_io import load_predictors

os.makedirs('./results/E3c', exist_ok=True)
SEEDS = range(1, 31)
SPECS = [("S0", "S0", {}), ("S6", "S6", {}), ("S7", "S7", {}),
         ("S5-noinfo", "S5", dict(N=6, p_miss=1.0)), ("S2", "S2", dict(N=6)), ("S3", "S3", dict(N=6)),
         ("S5", "S5", dict(N=6)), ("S4h", "S4h", dict(N=6))]
for load in (0.5, 0.7, 0.9):
    path = f'./results/E3c/load{load}.csv'
    if os.path.exists(path):
        continue
    rows = []
    pred = load_predictors(load=load)          # forecaster trained at this demand level
    for label, S, kw in SPECS:
        for sd in SEEDS:
            cfg = replace(Config(), offered_load=load, **kw)
            sim = DeadReckonSim(cfg, sd) if S == "S7" else PriorSim(cfg, sd, S, pred=pred)
            rows.append(dict(label=label, load=load, seed=sd, **sim.run()))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, sorted(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', path)
