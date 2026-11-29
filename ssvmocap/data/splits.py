from __future__ import annotations
import csv
from pathlib import Path
from sklearn.model_selection import KFold

DEFAULT_SUBJECTS = [1,2,3,4,5,7,8,10,12,13,14,15,16,17,18,19,22,23,24,25]

def make_five_fold_manifest(output: str | Path, subjects=DEFAULT_SUBJECTS, seed: int = 42) -> None:
    subjects = list(subjects)
    outer = KFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for fold, (trainval_idx, test_idx) in enumerate(outer.split(subjects), start=1):
        trainval = [subjects[i] for i in trainval_idx]; test = [subjects[i] for i in test_idx]
        inner = KFold(n_splits=4, shuffle=True, random_state=seed + fold)
        tr_idx, va_idx = next(inner.split(trainval))
        train = [trainval[i] for i in tr_idx]; val = [trainval[i] for i in va_idx]
        for s in subjects:
            role = "test" if s in test else "val" if s in val else "train"
            rows.append({"fold": fold, "subject_id": s, "role": role})
    with open(output, "w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=["fold","subject_id","role"]); w.writeheader(); w.writerows(rows)
