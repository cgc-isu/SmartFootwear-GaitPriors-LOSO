from __future__ import annotations
from pathlib import Path
import pandas as pd
from .schema import KEY_COLUMNS


def _read_csv(path: Path, prefix: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]
    if prefix:
        rename = {c: f"{prefix}{c}" for c in df.columns if c not in KEY_COLUMNS}
        df = df.rename(columns=rename)
    return df


def align_modalities(subject_dir: str | Path, tolerance_ms: int = 9) -> pd.DataFrame:
    """Timestamp-align NEWMMGD CSV files on a 60-Hz master timeline.

    labels.csv is preferred; label.csv is accepted. `merge_asof` tolerates 16/17-ms rounding.
    """
    d = Path(subject_dir)
    labels_path = d / "labels.csv"
    if not labels_path.exists(): labels_path = d / "label.csv"
    required = [d / "xsens.csv", d / "insoles.csv", d / "eyetracker.csv", labels_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing: raise FileNotFoundError(f"Missing files: {missing}")

    labels = _read_csv(labels_path).sort_values("time")
    xsens = _read_csv(d / "xsens.csv").sort_values("time")
    insoles = _read_csv(d / "insoles.csv").sort_values("time")
    eye = _read_csv(d / "eyetracker.csv").sort_values("time")

    base = labels.copy()
    for other in (insoles, eye, xsens):
        payload = [c for c in other.columns if c not in ("participant_id", "task")]
        base = pd.merge_asof(base.sort_values("time"), other[payload].sort_values("time"),
                             on="time", direction="nearest", tolerance=tolerance_ms)
    base["video_path"] = str(d / "video.mp4")
    base["subject_dir"] = str(d)
    return base
