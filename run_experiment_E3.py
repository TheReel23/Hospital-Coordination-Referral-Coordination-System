"""E3: does forecasting recover the benefit lost to stale capacity reports? (H2)

Strategies per (N, p): S2 stale reports | S3 stale + in-flight adjustment (no forecast) |
S4a analytic decay forecast | S4g logistic forecast | S4h LightGBM forecast.
References: S0 nearest, S3 with N=0 (live oracle, upper bound).
Resumable: one CSV per reporting interval in ./results/E3/. Usage: python run_experiment_E3.py [N ...]
"""
import sys, os, csv
sys.path.insert(0, '.')
from dataclasses import replace
from referral_sim_core import *
from referral_sim_simpy import SimPySim
from predictors_io import load_predictors

OUT = './results/E3'; os.makedirs(OUT, exist_ok=True)
SEEDS = range(1, 31)
N_GRID, P_GRID = (1, 3, 6, 12, 24, 72, 168), (0.0, 0.3)
STRATS = ("S2", "S3", "S4a", "S4g", "S4h")


def run_block(N, pred):
    path = f"{OUT}/N{N}.csv"
    if os.path.exists(path):
        print("skip", path); return
    rows = []
    for p in P_GRID:
        for S in STRATS:
            for sd in SEEDS:
                r = SimPySim(replace(Config(), N=N, p_miss=p), sd, S, pred=pred).run()
                rows.append(dict(S=S, N=N, p=p, seed=sd, **r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, sorted(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", path, len(rows))


def run_refs(pred):
    path = f"{OUT}/refs.csv"
    if os.path.exists(path):
        return
    rows = []
    for sd in SEEDS:
        rows.append(dict(S="S0", N=0, p=0.0, seed=sd, **SimPySim(Config(), sd, "S0").run()))
        rows.append(dict(S="S3live", N=0, p=0.0, seed=sd, **SimPySim(replace(Config(), N=0), sd, "S3", pred=pred).run()))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, sorted(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    pred = load_predictors()
    run_refs(pred)
    todo = [int(a) for a in sys.argv[1:]] or list(N_GRID)
    for N in todo:
        run_block(N, pred)
