"""Referral API (FastAPI + Pydantic). Run: uvicorn prototype.api:app   (or python start.py)"""
import sys, os, datetime as dt
sys.path.insert(0, os.path.dirname(__file__))
from typing import Optional, Dict, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator
import store, seed, recommender
from recommender import NEEDS
from referral_sim_core import ORIGINS

app = FastAPI(title="Gandaki referral recommender (prototype, synthetic data)")


@app.on_event("startup")
def _startup():
    seed.seed()


class FreeBeds(BaseModel):
    general: int = Field(ge=0); icu: int = Field(ge=0); obstetric: int = Field(ge=0)


class CapacityIn(BaseModel):
    facility_id: int
    reported_at: Optional[dt.datetime] = None
    free: FreeBeds


class RecommendIn(BaseModel):
    need: str
    origin: str
    rejected: List[int] = []
    from_facility: Optional[int] = None       # set after a rejection: re-referral starts from there

    @model_validator(mode="after")
    def _check(self):
        if self.need not in NEEDS:
            raise ValueError(f"need must be one of {list(NEEDS)}")
        if self.origin not in [o[0] for o in ORIGINS]:
            raise ValueError("unknown origin")
        return self


class ReferralIn(BaseModel):
    need: str
    origin: str
    facility_id: int


def _state(s, need):
    """Latest reported free beds and in-flight referrals per facility, for one bed type."""
    reported, inflight = {}, {}
    for f in s.query(store.Facility).all():
        u = s.query(store.CapacityUpdate).filter_by(facility_id=f.id).order_by(store.CapacityUpdate.ts.desc()).first()
        if u:
            reported[f.id] = u.free[need]
        since = u.ts if u else dt.datetime.min
        inflight[f.id] = s.query(store.Referral).filter(store.Referral.facility_id == f.id, store.Referral.need == need,
                                                        store.Referral.status == "active", store.Referral.created >= since).count()
    return reported, inflight


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/facilities")
def facilities():
    with store.Session() as s:
        return [dict(id=f.id, name=f.name, lat=f.lat, lon=f.lon, beds=f.beds, source=f.source) for f in s.query(store.Facility)]


@app.post("/capacity-updates", status_code=201)
def post_capacity(u: CapacityIn):
    with store.Session() as s:
        f = s.get(store.Facility, u.facility_id)
        if not f:
            raise HTTPException(404, "unknown facility")
        for k, v in u.free.model_dump().items():       # reject invalid updates (more free beds than staffed beds)
            if v > f.beds[k]:
                raise HTTPException(422, f"{k}: {v} free beds exceeds staffed capacity {f.beds[k]}")
        row = store.CapacityUpdate(facility_id=f.id, reported_at=u.reported_at, free=u.free.model_dump())
        s.add(row); s.commit()
        return {"id": row.id, "received": row.ts.isoformat()}


@app.post("/recommend")
def recommend(q: RecommendIn):
    oi = [o[0] for o in ORIGINS].index(q.origin)
    node = recommender.NO + q.from_facility if q.from_facility is not None else None
    with store.Session() as s:
        reported, inflight = _state(s, q.need)
    return recommender.rank(q.need, oi, reported, inflight, rejected=set(q.rejected), node=node)


@app.post("/referrals", status_code=201)
def create_referral(r: ReferralIn):
    with store.Session() as s:
        row = store.Referral(need=r.need, origin=r.origin, facility_id=r.facility_id)
        s.add(row); s.commit()
        return fhir_service_request(row)


@app.post("/referrals/{rid}/outcome")
def outcome(rid: int, accepted: bool):
    with store.Session() as s:
        row = s.get(store.Referral, rid)
        if not row:
            raise HTTPException(404)
        row.status = "accepted" if accepted else "rejected"; s.commit()
        return {"id": rid, "status": row.status}


def fhir_service_request(r):
    return {"resourceType": "ServiceRequest", "id": str(r.id), "status": "active" if r.status == "active" else "completed",
            "intent": "order", "code": {"text": f"{r.need} bed referral"},
            "requester": {"display": r.origin}, "performer": [{"reference": f"Location/{r.facility_id}"}]}


@app.get("/fhir/Location/{fid}")
def fhir_location(fid: int):
    """FHIR R4 Location-shaped view of a facility (not validated against a SANER profile)."""
    with store.Session() as s:
        f = s.get(store.Facility, fid)
        if not f:
            raise HTTPException(404)
        u = s.query(store.CapacityUpdate).filter_by(facility_id=fid).order_by(store.CapacityUpdate.ts.desc()).first()
        loc = {"resourceType": "Location", "id": str(f.id), "name": f.name, "mode": "instance",
               "physicalType": {"coding": [{"code": "bu"}]}, "position": {"longitude": f.lon, "latitude": f.lat},
               "extension": [{"url": "staffedBeds", "valueString": str(f.beds)}]}
        if u:
            loc["extension"].append({"url": "freeBeds", "valueString": str(u.free)})
        return loc
