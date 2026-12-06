"""Recommender used by the API. Ranking formula is the simulator's S3 rule (stale report minus in-flight
patients, hard penalty when the estimate is below 1+reserve); test_prototype.py asserts it picks the same
hospital as Sim.choose, so what is evaluated is what is served."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from referral_sim_core import (Config, TYPES, TIDX, CAP, ORIGINS, DESTS, NO, ND, BASE_TT, PROVIDERS)

CFG = Config()
NEEDS = {"general": 0, "icu": 1, "obstetric": 2}


def travel_hours(origin_idx, dest_idx, cfg=CFG):
    return BASE_TT[origin_idx][NO + dest_idx] * cfg.k_inflate + cfg.comm_delay_min / 60.0


def rank(need, origin_idx, reported_free, in_flight, rejected=(), cfg=CFG, node=None):
    """reported_free/in_flight: dict {dest_idx: int} for the requested bed type. Returns best-first list."""
    ti = NEEDS[need]
    node = origin_idx if node is None else node          # node: origin index, or NO+dest after a rejection
    out = []
    for d in PROVIDERS[TYPES[ti]]:
        if d in rejected:
            continue
        tt = BASE_TT[node][NO + d] * cfg.k_inflate + cfg.comm_delay_min / 60.0
        est = reported_free.get(d, CAP[d][ti]) - in_flight.get(d, 0)
        score = tt + (cfg.pen if est < 1 + cfg.reserve else 0.0)
        out.append(dict(dest=d, name=DESTS[d][0], travel_h=round(tt, 2), est_free=est, score=round(score, 3)))
    return sorted(out, key=lambda r: (r["score"], r["dest"]))
