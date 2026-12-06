import sys, os, tempfile, random
os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/t.db"
HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
from fastapi.testclient import TestClient
from referral_sim_core import *
import recommender, api


def test_recommender_matches_simulator_choice():
    """Same decision as Sim.choose (S3) on random states -> evaluated rule == served rule."""
    rnd = random.Random(0)
    cfg = Config(N=6, compliance=0.8)
    for _ in range(300):
        ti, o = rnd.randrange(3), rnd.randrange(NO)
        sim = Sim(cfg, 1, "S3")
        sim.ptype, sim.comply, sim.rej = [ti], [0.0], [0]
        sim.rep_free = [[rnd.randint(0, CAP[d][t]) for t in range(3)] for d in range(ND)]
        sim.intr = [[rnd.randint(0, 3) for t in range(3)] for d in range(ND)]
        sim.inflt = [[rnd.randint(0, 3) for t in range(3)] for d in range(ND)]
        sim.rep_time = [0.0] * ND
        d_sim, _ = sim.choose(0, o, 10.0)
        rep = {d: sim.rep_free[d][ti] for d in range(ND)}
        fl = {d: sim.intr[d][ti] + sim.inflt[d][ti] for d in range(ND)}
        best = recommender.rank(list(recommender.NEEDS)[ti], o, rep, fl)[0]["dest"]
        assert best == d_sim


def test_api_flow():
    with TestClient(api.app) as c:
        fac = c.get("/facilities").json(); assert len(fac) == 8
        ok = c.post("/capacity-updates", json=dict(facility_id=0, free=dict(general=100, icu=2, obstetric=5)))
        assert ok.status_code == 201
        bad = c.post("/capacity-updates", json=dict(facility_id=0, free=dict(general=9999, icu=0, obstetric=0)))
        assert bad.status_code == 422                                     # more free than staffed
        assert c.post("/recommend", json=dict(need="bogus", origin="Gorkha")).status_code == 422
        r = c.post("/recommend", json=dict(need="icu", origin="Gorkha")).json()
        assert r and all(x["name"] for x in r) and r == sorted(r, key=lambda x: x["score"])
        ref = c.post("/referrals", json=dict(need="icu", origin="Gorkha", facility_id=r[0]["dest"]))
        assert ref.status_code == 201 and ref.json()["resourceType"] == "ServiceRequest"
        assert c.get("/fhir/Location/0").json()["resourceType"] == "Location"
        r2 = c.post("/recommend", json=dict(need="icu", origin="Gorkha", rejected=[r[0]["dest"]])).json()
        assert r[0]["dest"] not in [x["dest"] for x in r2]
