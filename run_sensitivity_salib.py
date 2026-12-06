"""E4: which assumptions matter? Morris screening, then Sobol indices on the same inputs (SALib).
Output Y = rerefer(S0) - rerefer(S), averaged over SEEDS_PER_POINT common-random-number seeds, for
S2 (stale capacity-aware) and S3 (stale + in-flight adjustment).
Usage: python run_sensitivity_salib.py morris | sobol     (resumable CSV in ./results/E4/)
Beds are not a Config field, so bed scale is covered through offered_load (demand scales with beds)."""
import sys, os
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from dataclasses import replace
from SALib.sample import morris as m_s, saltelli
from SALib.analyze import morris as m_a, sobol as s_a
from referral_sim_core import *
from referral_sim_simpy import SimPySim

OUT = './results/E4'; os.makedirs(OUT, exist_ok=True)
SEEDS_PER_POINT = (1, 2, 3)
PROBLEM = dict(num_vars=7,
               names=['offered_load', 'los_scale', 'k_inflate', 'compliance', 'N', 'p_miss', 'cv_los'],
               bounds=[[0.5, 0.9], [0.7, 1.5], [1.0, 1.8], [0.5, 1.0], [1.0, 72.0], [0.0, 0.5], [0.5, 1.5]])
CFG0 = replace(Config(), horizon_days=40.0, warmup_days=8.0)


def evaluate(X):
    ys = []
    for x in X:
        kw = dict(zip(PROBLEM['names'], x.tolist()))
        cfg = replace(CFG0, **kw)
        v2, v3 = [], []
        for sd in SEEDS_PER_POINT:
            base = SimPySim(cfg, sd, "S0").run()["rerefer"]
            v2.append(base - SimPySim(cfg, sd, "S2").run()["rerefer"])
            v3.append(base - SimPySim(cfg, sd, "S3").run()["rerefer"])
        ys.append((np.mean(v2), np.mean(v3)))
    return np.array(ys)


def run(method):
    if method == 'morris':
        X = m_s.sample(PROBLEM, 10, num_levels=4, seed=1)
    else:
        X = saltelli.sample(PROBLEM, 16, calc_second_order=False)
    path = f'{OUT}/{method}_Y.npy'
    if os.path.exists(path):
        Y = np.load(path)
    else:
        Y = evaluate(X); np.save(path, Y)
    rows = []
    for j, name in enumerate(('S2', 'S3')):
        if method == 'morris':
            r = m_a.analyze(PROBLEM, X, Y[:, j], num_levels=4)
            rows += [dict(S=name, param=p, mu_star=a, mu_star_conf=c, sigma=s)
                     for p, a, c, s in zip(r['names'], r['mu_star'], r['mu_star_conf'], r['sigma'])]
        else:
            r = s_a.analyze(PROBLEM, Y[:, j], calc_second_order=False)
            rows += [dict(S=name, param=p, S1=a, S1_conf=c, ST=t, ST_conf=tc)
                     for p, a, c, t, tc in zip(PROBLEM['names'], r['S1'], r['S1_conf'], r['ST'], r['ST_conf'])]
    df = pd.DataFrame(rows); df.to_csv(f'./results/E4_{method}.csv', index=False)
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else 'morris')
