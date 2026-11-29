from __future__ import annotations
import numpy as np
import pandas as pd
from .schema import PRESSURE_COLUMNS, PRESSURE_SITES


def add_insole_features(df: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    out = df.copy()
    left = [f"Left_{x}" for x in PRESSURE_SITES]
    right = [f"Right_{x}" for x in PRESSURE_SITES]
    out["Left_total_pressure"] = out[left].sum(axis=1)
    out["Right_total_pressure"] = out[right].sum(axis=1)
    total = out["Left_total_pressure"] + out["Right_total_pressure"] + eps
    out["Left_load_ratio"] = out["Left_total_pressure"] / total
    out["Right_load_ratio"] = out["Right_total_pressure"] / total
    out["Left_forefoot_ratio"] = out[["Left_Hallux","Left_Toes","Left_Met1","Left_Met3","Left_Met5"]].sum(axis=1) / (out["Left_total_pressure"] + eps)
    out["Right_forefoot_ratio"] = out[["Right_Hallux","Right_Toes","Right_Met1","Right_Met3","Right_Met5"]].sum(axis=1) / (out["Right_total_pressure"] + eps)
    out["Left_medial_ratio"] = out[["Left_Hallux","Left_Met1","Left_Arch","Left_Heel_L"]].sum(axis=1) / (out["Left_total_pressure"] + eps)
    out["Right_medial_ratio"] = out[["Right_Hallux","Right_Met1","Right_Arch","Right_Heel_L"]].sum(axis=1) / (out["Right_total_pressure"] + eps)
    out["Left_pressure_derivative"] = np.gradient(out["Left_total_pressure"].to_numpy(dtype=np.float32))
    out["Right_pressure_derivative"] = np.gradient(out["Right_total_pressure"].to_numpy(dtype=np.float32))
    return out

DERIVED_INSOLE_COLUMNS = [
    "Left_total_pressure","Right_total_pressure","Left_load_ratio","Right_load_ratio",
    "Left_forefoot_ratio","Right_forefoot_ratio","Left_medial_ratio","Right_medial_ratio",
    "Left_pressure_derivative","Right_pressure_derivative",
]
