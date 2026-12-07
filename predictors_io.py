"""Load trained forecasters. LightGBM is called through the raw Booster (about 8x faster
than the sklearn wrapper for the single-row calls the simulator makes)."""
import pickle
import numpy as np
import lightgbm as lgb


class FastBooster:
    def __init__(self, booster):
        self.b = booster

    def predict_proba(self, X):
        q = float(self.b.predict(np.asarray(X, dtype=np.float64), num_threads=1)[0])
        return [[1.0 - q, q]]


def load_predictors(model_dir="./models", load=0.7):
    """Load the forecaster trained at the given offered load (0.7 = default model, no suffix)."""
    suf = "" if load == 0.7 else f"_load{load}"
    with open(f"{model_dir}/predictors{suf}.pkl", "rb") as f:
        p = pickle.load(f)
    p.hgb = FastBooster(lgb.Booster(model_file=f"{model_dir}/lightgbm_occupancy{suf}.txt"))
    p._memo = {}
    return p
