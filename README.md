# Gandaki referral simulator: code package

All network values (beds, coordinates, LOS for ICU/obstetric) are ASSUMED; see the data register for sources.

## Setup (VS Code terminal)
    python -m venv .venv && source .venv/bin/activate      # Windows: \activate
    pip install -r requirements.txt
    python -m pytest -q                                     # 21 tests

## Files
| File | Role |
|---|---|
| referral_sim_core.py | Unchanged. Streams, decision rules (S0-S5), metrics |
| referral_sim_simpy.py | SimPy event loop (same results as core engine, tested) |
| train_forecaster.py, predictors_io.py | LightGBM (S4h) and logistic (S4g) forecasters, held-out eval |
| run_experiments_E1_E2_E4.py | Original runs (heap engine) |
| run_experiment_E3.py, analyse_E3.py | Forecast vs stale; resumable per N: `python run_experiment_E3.py 6 12` |
| run_ablation_E3b.py | Control: value attributable to the reports themselves |
| strategies_extra.py | S6 static Erlang prior, S7 dead reckoning (no reports); `run_experiment_E3c.py`, `analyse_E3c.py`, `analyse_E3d.py` |
| run_sensitivity_salib.py | SALib Morris / Sobol: `... morris`, `... sobol` |
| herding.py, run_herding_test.py | Herding index; S5 vs S2 |
| prototype/ | FastAPI + SQLAlchemy/PostGIS + Streamlit; recommender shares S3 rule |
| start.py | Single command: `python start.py` (API :8000/docs, dashboard :8501) |
| docker-compose.yml | PostGIS version: `docker compose up --build` (not tested here) |

## Order
1. `python train_forecaster.py` (about 2 min) 2. `python run_experiment_E3.py` (about 12 min) then `python analyse_E3.py`
3. `python run_ablation_E3b.py` 4. `python run_sensitivity_salib.py morris` 5. `python run_herding_test.py`
Single-core timings; training seeds 101-130 are disjoint from evaluation seeds 1-30.

## Windows (PowerShell)
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m pytest -q

E3c (information-free baselines): `python run_experiment_E3c.py` (about 4 min), then `python analyse_E3c.py` and `python analyse_E3d.py`.
