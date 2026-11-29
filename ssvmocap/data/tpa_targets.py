from __future__ import annotations

from typing import Any
import re
import numpy as np
import torch
from torch.utils.data import Dataset


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _resolve_event_column(columns, side: str) -> str | None:
    """
    Prefer pressure-insole heel-strike labels:
      insoles_LeftFoot_is_step / insoles_RightFoot_is_step
    Fall back to rising edges of Foot_on_ground.
    Matching is normalization-based to tolerate underscores/case.
    """
    side = side.lower()
    normalized = {_norm_col(c): c for c in columns}

    exact_candidates = [
        f"insoles{side}footisstep",
        f"{side}footisstep",
    ]
    for key in exact_candidates:
        if key in normalized:
            return normalized[key]

    # tolerant substring match
    for key, original in normalized.items():
        if side in key and "footisstep" in key:
            return original

    return None


def _resolve_on_ground_column(columns, side: str) -> str | None:
    side = side.lower()
    normalized = {_norm_col(c): c for c in columns}
    for key, original in normalized.items():
        if side in key and "footonground" in key:
            return original
    return None


def _heel_strike_indices(df, side: str) -> np.ndarray:
    """
    Return heel-strike frame indices for one foot.

    First choice: dataset-provided pressure-insole Foot_is_step labels.
    Fallback: rising edge of pressure-derived Foot_on_ground.
    """
    event_col = _resolve_event_column(df.columns, side)
    if event_col is not None:
        values = df[event_col].to_numpy()
        # robust conversion for bool / 0-1 / strings
        if values.dtype == bool:
            mask = values
        else:
            mask = np.array(
                [
                    bool(v)
                    if isinstance(v, (bool, np.bool_))
                    else str(v).strip().lower() in {"1", "true", "t", "yes"}
                    or (isinstance(v, (int, float, np.integer, np.floating)) and float(v) > 0.5)
                    for v in values
                ],
                dtype=bool,
            )
        return np.flatnonzero(mask)

    ground_col = _resolve_on_ground_column(df.columns, side)
    if ground_col is None:
        return np.empty(0, dtype=np.int64)

    raw = df[ground_col].to_numpy()
    ground = np.array(
        [
            bool(v)
            if isinstance(v, (bool, np.bool_))
            else str(v).strip().lower() in {"1", "true", "t", "yes"}
            or (isinstance(v, (int, float, np.integer, np.floating)) and float(v) > 0.5)
            for v in raw
        ],
        dtype=bool,
    )
    rising = np.flatnonzero((~ground[:-1]) & ground[1:]) + 1
    return rising.astype(np.int64)


def _phase_arrays_from_hs(df, hs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build circular phase target from consecutive heel strikes.
    phase=0 at HS, phase approaches 1 before next HS.
    """
    n = len(df)
    phase = np.full(n, np.nan, dtype=np.float32)
    valid = np.zeros(n, dtype=np.float32)

    if hs.size < 2:
        return phase, valid

    hs = np.unique(hs.astype(np.int64))
    hs = hs[(hs >= 0) & (hs < n)]

    for a, b in zip(hs[:-1], hs[1:]):
        if b <= a + 1:
            continue
        idx = np.arange(a, b, dtype=np.int64)
        phase[idx] = (idx - a) / float(b - a)
        valid[idx] = 1.0

    return phase, valid


def _safe_velocity_deg_s(df, index: int, angle_columns) -> np.ndarray:
    """
    Central finite-difference angular velocity within one synchronized record.
    Uses actual timestamps in milliseconds. Never differences across DataLoader rows.
    """
    n = len(df)
    if n < 2:
        return np.zeros((6, 3), dtype=np.float32)

    if 0 < index < n - 1:
        i0, i1 = index - 1, index + 1
    elif index == 0:
        i0, i1 = 0, 1
    else:
        i0, i1 = n - 2, n - 1

    t0 = float(df.iloc[i0]["time"])
    t1 = float(df.iloc[i1]["time"])
    dt_s = (t1 - t0) / 1000.0
    if not np.isfinite(dt_s) or dt_s <= 1e-6:
        return np.zeros((6, 3), dtype=np.float32)

    a0 = (
        df.iloc[i0][angle_columns]
        .to_numpy(dtype=np.float32, copy=True)
        .reshape(6, 3)
    )
    a1 = (
        df.iloc[i1][angle_columns]
        .to_numpy(dtype=np.float32, copy=True)
        .reshape(6, 3)
    )
    return ((a1 - a0) / dt_s).astype(np.float32)


class TPAAugmentedDataset(Dataset):
    """
    Non-invasive wrapper around the project's existing NEWMMGDWindowDataset.

    It does NOT change sensor inputs. It only adds training targets:
      - current_angle_velocity_deg_s [6,3]
      - future_angle_velocity_deg_s  [H,6,3]
      - gait_phase_sincos            [2,2] (left/right, sin/cos)
      - gait_phase_valid             [2]

    Gait phase is derived from pressure-insole heel-strike labels, so no
    additional deployment sensor is introduced.
    """

    def __init__(self, base_dataset: Dataset, joint_angle_columns):
        self.base = base_dataset
        self.joint_angle_columns = list(joint_angle_columns)

        # Precompute phase for every synchronized record.
        self._phase_cache: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
        for df in self.base.records:
            per_side = {}
            for side in ("left", "right"):
                hs = _heel_strike_indices(df, side)
                phase, valid = _phase_arrays_from_hs(df, hs)
                per_side[side] = (phase, valid)
            self._phase_cache.append(per_side)

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name: str) -> Any:
        # Delegate dataset attributes such as records, samples, sensor_cols,
        # left_sensor_cols, right_sensor_cols, valid_walk_modes, etc.
        if name in {"base", "joint_angle_columns", "_phase_cache"}:
            raise AttributeError(name)
        return getattr(self.base, name)

    def __getitem__(self, index: int) -> dict:
        item = dict(self.base[index])
        record_index, anchor_index = self.base.samples[index]
        df = self.base.records[record_index]

        current_velocity = _safe_velocity_deg_s(
            df, anchor_index, self.joint_angle_columns
        )

        horizon_indices = [
            anchor_index + int(frame)
            for frame in self.base.horizon_frames
        ]
        future_velocity = np.stack(
            [
                _safe_velocity_deg_s(
                    df, idx, self.joint_angle_columns
                )
                for idx in horizon_indices
            ],
            axis=0,
        )

        phase_targets = []
        phase_valid = []
        for side in ("left", "right"):
            phase, valid = self._phase_cache[record_index][side]
            p = phase[anchor_index]
            v = valid[anchor_index]
            if v > 0.5 and np.isfinite(p):
                angle = 2.0 * np.pi * float(p)
                phase_targets.append([np.sin(angle), np.cos(angle)])
                phase_valid.append(1.0)
            else:
                phase_targets.append([0.0, 1.0])
                phase_valid.append(0.0)

        item["current_angle_velocity_deg_s"] = torch.from_numpy(
            current_velocity
        )
        item["future_angle_velocity_deg_s"] = torch.from_numpy(
            future_velocity
        )
        item["gait_phase_sincos"] = torch.tensor(
            phase_targets, dtype=torch.float32
        )
        item["gait_phase_valid"] = torch.tensor(
            phase_valid, dtype=torch.float32
        )
        return item
