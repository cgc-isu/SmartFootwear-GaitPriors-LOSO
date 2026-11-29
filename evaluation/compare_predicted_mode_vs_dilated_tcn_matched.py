
#!/usr/bin/env python3
"""
Matched Predicted-mode population template vs Dilated TCN paired analysis
=========================================================================

Purpose
-------
Create a valid matched comparison between:

    1) Predicted-mode population template
    2) Dilated TCN

using the SAME held-out subjects and the SAME gait cycles.

The script:
    1. Computes Dilated TCN MAE separately for every matched gait cycle.
    2. Matches those cycles to predicted-mode-template per-cycle results.
    3. Uses only the exact cycle intersection.
    4. Recomputes BOTH method summaries on that matched cycle set.
    5. Collapses cycles to one MAE per held-out subject x joint.
    6. Performs paired subject-level inference for Hip/Knee/Ankle.
    7. Applies Holm correction across the three joints.

Primary paired difference
-------------------------
    difference = Dilated TCN MAE - Predicted-mode template MAE

Positive:
    Predicted-mode template has lower MAE.

Negative:
    Dilated TCN has lower MAE.

Statistical procedure
---------------------
For each joint:
    - Shapiro-Wilk test on paired subject differences.
    - If Shapiro p >= 0.05:
          two-sided paired t-test.
      otherwise:
          two-sided Wilcoxon signed-rank test.
    - 95% paired bootstrap CI for the mean difference.
    - Cohen's dz.
    - Holm-adjusted p-values across Hip/Knee/Ankle.

IMPORTANT
---------
The inferential unit is the held-out subject, NOT the gait cycle.

Do not replace --cycle-waveforms with a whole-record/frame-wise summary CSV.
The point of this script is to make the support identical between the two
methods.

Recommended command
-------------------
python scripts/compare_predicted_mode_vs_dilated_tcn_matched.py \
  --predicted-cycle-csv \
    runs/LOSO_final/template_analysis/predicted_mode_template_per_cycle.csv \
  --cycle-waveforms \
    runs/LOSO_final/analysis_urban_population/cycle_waveforms_long.csv \
  --output-dir \
    runs/LOSO_final/analysis_predicted_mode_vs_dilated_tcn_matched \
  --strict

If your template-analysis output folder is different, only change the
--predicted-cycle-csv path.

Outputs
-------
00_input_diagnostics.txt
01_dilatedTCN_per_cycle.csv
02_predicted_per_cycle_standardized.csv
03_matched_cycles_long.csv
04_unmatched_predicted_cycles.csv
05_unmatched_dilatedTCN_cycles.csv
06_subject_joint_matched_mae.csv
07_paired_test_summary.csv
08_manuscript_report.txt
09_table1_comparison_rows.csv

The last file is convenient for updating manuscript Table 1.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_SUBJECTS = [
    1, 2, 3, 4, 5, 7, 8, 10, 12, 13,
    14, 15, 16, 17, 18, 19, 22, 23, 24, 25,
]

JOINT_ORDER = ["Hip", "Knee", "Ankle"]


# ---------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--predicted-cycle-csv",
        type=Path,
        required=True,
        help=(
            "predicted_mode_template_per_cycle.csv produced by the "
            "three-template evaluator."
        ),
    )

    p.add_argument(
        "--cycle-waveforms",
        type=Path,
        required=True,
        help=(
            "cycle_waveforms_long.csv produced by "
            "export_cycle_waveforms_long.py."
        ),
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "runs/LOSO_final/"
            "analysis_predicted_mode_vs_dilated_tcn_matched"
        ),
    )

    p.add_argument(
        "--subjects",
        default=",".join(map(str, DEFAULT_SUBJECTS)),
        help="Comma-separated held-out subject IDs.",
    )

    p.add_argument(
        "--bootstrap",
        type=int,
        default=10000,
    )

    p.add_argument(
        "--ci",
        type=float,
        default=95.0,
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    p.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Fail if expected subjects/joints are absent, if duplicate "
            "cycle keys occur, or if cycle matching coverage is incomplete. "
            "Recommended for final manuscript analysis."
        ),
    )

    p.add_argument(
        "--min-match-coverage",
        type=float,
        default=0.99,
        help=(
            "Minimum template-to-DilatedTCN cycle matching coverage required in "
            "non-strict mode. Default 0.99."
        ),
    )

    return p.parse_args()


def parse_subjects(text):
    vals = [int(x.strip()) for x in text.split(",") if x.strip()]
    if len(vals) != len(set(vals)):
        raise ValueError("Duplicate subject IDs in --subjects.")
    return vals


def norm_name(x):
    s = str(x).strip().lower()
    s = re.sub(r"[\s_\-–—]+", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def canonical_joint(x):
    s = norm_name(x)

    if "hip" in s:
        return "Hip"
    if "knee" in s:
        return "Knee"
    if "ankle" in s:
        return "Ankle"

    return str(x)


def require_columns(df, cols, file_label):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"{file_label} is missing required columns: {missing}\n"
            f"Available columns:\n{list(df.columns)}"
        )


def numeric_int_key(series, name):
    x = pd.to_numeric(series, errors="raise")
    if not np.allclose(x.to_numpy(float), np.round(x.to_numpy(float))):
        raise ValueError(
            f"Column {name!r} contains non-integer cycle identifiers."
        )
    return np.round(x).astype(int)


def safe_sd(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.std(x, ddof=1)) if len(x) > 1 else np.nan


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)

    mask = np.isfinite(p)
    vals = p[mask]

    if len(vals) == 0:
        return out

    order = np.argsort(vals)
    ranked = vals[order]
    m = len(ranked)

    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0

    for i, val in enumerate(ranked):
        adjusted = (m - i) * val
        running_max = max(running_max, adjusted)
        adjusted_sorted[i] = min(running_max, 1.0)

    tmp = np.empty(m, dtype=float)
    tmp[order] = adjusted_sorted

    out[mask] = tmp
    return out


def paired_bootstrap_mean_ci(
    diff,
    confidence=95.0,
    n_boot=10000,
    seed=42,
):
    """
    Subject-level paired bootstrap:
    resample paired subject differences.
    """
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]

    if len(diff) == 0:
        return np.nan, np.nan

    if len(diff) == 1:
        return float(diff[0]), float(diff[0])

    rng = np.random.default_rng(seed)

    idx = rng.integers(
        0,
        len(diff),
        size=(n_boot, len(diff)),
    )

    means = diff[idx].mean(axis=1)

    alpha = (100.0 - confidence) / 2.0
    lo, hi = np.percentile(
        means,
        [alpha, 100.0 - alpha],
    )

    return float(lo), float(hi)


def cohen_dz(diff):
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]

    if len(diff) < 2:
        return np.nan

    sd = np.std(diff, ddof=1)

    if sd == 0:
        if np.mean(diff) == 0:
            return 0.0
        return np.sign(np.mean(diff)) * np.inf

    return float(np.mean(diff) / sd)


# ---------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------

def standardize_predicted_cycle_csv(path, subjects):
    """
    Standardize predicted_mode_template_per_cycle.csv.

    Expected primary cycle key:
        subject, record, segment, step, joint, axis

    The template evaluator already calculates mae_deg for each such cycle.
    """
    df = pd.read_csv(path)

    require_columns(
        df,
        [
            "subject",
            "record",
            "segment",
            "step",
            "joint",
            "axis",
            "joint_family",
            "mae_deg",
        ],
        "Predicted-mode per-cycle CSV",
    )

    q = df.copy()

    q["subject"] = numeric_int_key(q["subject"], "subject")
    q["record"] = numeric_int_key(q["record"], "record")
    q["segment"] = numeric_int_key(q["segment"], "segment")
    q["step"] = numeric_int_key(q["step"], "step")

    q["joint_family"] = q["joint_family"].map(canonical_joint)
    q["axis"] = q["axis"].astype(str).str.strip().str.upper()
    q["joint"] = q["joint"].astype(str).str.strip()

    q["mae_deg"] = pd.to_numeric(
        q["mae_deg"],
        errors="coerce",
    )

    q = q[
        q["subject"].isin(subjects)
        & q["joint_family"].isin(JOINT_ORDER)
        & np.isfinite(q["mae_deg"])
    ].copy()

    key = [
        "subject",
        "record",
        "segment",
        "step",
        "joint",
        "axis",
    ]

    duplicates = q.duplicated(key, keep=False)

    if duplicates.any():
        dup = (
            q.loc[duplicates, key + ["joint_family", "mae_deg"]]
            .sort_values(key)
            .head(30)
        )
        raise RuntimeError(
            "Predicted-mode CSV contains duplicate cycle/joint keys. "
            "This would make matched pairing ambiguous.\n"
            f"Examples:\n{dup.to_string(index=False)}"
        )

    keep = key + [
        "joint_family",
        "mae_deg",
    ]

    for c in [
        "mode_name",
        "pred_mode_name",
        "pred_mode_class",
        "pred_mode_confidence",
        "mode_correct",
        "template_fallback_used",
        "course",
        "orientation_name",
    ]:
        if c in q.columns:
            keep.append(c)

    q = q[keep].copy()
    q = q.rename(
        columns={"mae_deg": "predicted_mode_mae_deg"}
    )

    return q


def compute_dilatedTCN_per_cycle(path, subjects):
    """
    Compute DilatedTCN per-cycle MAE directly from cycle_waveforms_long.csv.

    This guarantees that DilatedTCN error is calculated only on the same normalized
    gait-cycle representation used by the final cycle-level analyses.
    """
    df = pd.read_csv(path)

    require_columns(
        df,
        [
            "subject",
            "record",
            "segment",
            "step",
            "joint",
            "axis",
            "joint_family",
            "gt",
            "d2",
        ],
        "cycle_waveforms_long.csv",
    )

    q = df.copy()

    q["subject"] = numeric_int_key(q["subject"], "subject")
    q["record"] = numeric_int_key(q["record"], "record")
    q["segment"] = numeric_int_key(q["segment"], "segment")
    q["step"] = numeric_int_key(q["step"], "step")

    q["joint_family"] = q["joint_family"].map(canonical_joint)
    q["axis"] = q["axis"].astype(str).str.strip().str.upper()
    q["joint"] = q["joint"].astype(str).str.strip()

    q["gt"] = pd.to_numeric(q["gt"], errors="coerce")
    q["d2"] = pd.to_numeric(q["d2"], errors="coerce")

    q = q[
        q["subject"].isin(subjects)
        & q["joint_family"].isin(JOINT_ORDER)
    ].copy()

    q["abs_d2_error"] = np.abs(
        q["d2"].to_numpy(float)
        - q["gt"].to_numpy(float)
    )

    key = [
        "subject",
        "record",
        "segment",
        "step",
        "joint",
        "axis",
        "joint_family",
    ]

    agg_map = {
        "d2_mae_deg": ("abs_d2_error", "mean"),
        "n_waveform_points": ("abs_d2_error", "count"),
    }

    # Preserve mode name if one unique mode belongs to each cycle.
    if "mode_name" in q.columns:
        key_with_mode = key + ["mode_name"]
    else:
        key_with_mode = key

    d2_cycle = (
        q.groupby(
            key_with_mode,
            as_index=False,
            dropna=False,
        )
        .agg(**agg_map)
    )

    # Ensure no duplicate primary cycle keys after grouping.
    primary_key = [
        "subject",
        "record",
        "segment",
        "step",
        "joint",
        "axis",
    ]

    duplicates = d2_cycle.duplicated(
        primary_key,
        keep=False,
    )

    if duplicates.any():
        dup = d2_cycle.loc[
            duplicates,
            primary_key + ["joint_family"],
        ].head(30)

        raise RuntimeError(
            "D2 waveform file yielded duplicate primary cycle keys, likely "
            "because the same cycle is associated with multiple mode labels.\n"
            f"Examples:\n{dup.to_string(index=False)}"
        )

    return d2_cycle


# ---------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------

def build_matched_cycles(pred, d2, strict, min_coverage):
    key = [
        "subject",
        "record",
        "segment",
        "step",
        "joint",
        "axis",
    ]

    pred_keys = pred[key].drop_duplicates()
    d2_keys = d2[key].drop_duplicates()

    # Diagnostics before intersection.
    pred_only = pred.merge(
        d2_keys,
        on=key,
        how="left",
        indicator=True,
    )
    pred_only = pred_only[
        pred_only["_merge"] == "left_only"
    ].drop(columns="_merge")

    d2_only = d2.merge(
        pred_keys,
        on=key,
        how="left",
        indicator=True,
    )
    d2_only = d2_only[
        d2_only["_merge"] == "left_only"
    ].drop(columns="_merge")

    matched = pred.merge(
        d2,
        on=key,
        how="inner",
        suffixes=("_pred", "_d2"),
        validate="one_to_one",
    )

    # Resolve joint family consistency.
    jf_pred = "joint_family_pred"
    jf_d2 = "joint_family_d2"

    if jf_pred in matched.columns and jf_d2 in matched.columns:
        mismatch = matched[jf_pred] != matched[jf_d2]

        if mismatch.any():
            bad = matched.loc[
                mismatch,
                key + [jf_pred, jf_d2],
            ].head(30)

            raise RuntimeError(
                "Joint-family mismatch after cycle matching.\n"
                f"Examples:\n{bad.to_string(index=False)}"
            )

        matched["joint_family"] = matched[jf_pred]
    elif jf_pred in matched.columns:
        matched["joint_family"] = matched[jf_pred]
    elif jf_d2 in matched.columns:
        matched["joint_family"] = matched[jf_d2]
    else:
        matched["joint_family"] = matched["joint"].map(
            canonical_joint
        )

    n_pred = len(pred)
    n_d2 = len(d2)
    n_match = len(matched)

    pred_coverage = n_match / n_pred if n_pred else np.nan
    d2_coverage = n_match / n_d2 if n_d2 else np.nan

    if strict:
        if len(pred_only) > 0 or len(d2_only) > 0:
            raise RuntimeError(
                "Strict matching failed: the predicted-mode and D2 cycle sets "
                "are not identical.\n"
                f"Predicted rows: {n_pred}\n"
                f"D2 rows:        {n_d2}\n"
                f"Matched rows:   {n_match}\n"
                f"Predicted-only: {len(pred_only)}\n"
                f"D2-only:        {len(d2_only)}\n"
                "Inspect 04_unmatched_predicted_cycles.csv and "
                "05_unmatched_d2_cycles.csv by rerunning without --strict."
            )
    else:
        if (
            np.isfinite(pred_coverage)
            and pred_coverage < min_coverage
        ):
            raise RuntimeError(
                "Predicted-mode matching coverage is too low: "
                f"{pred_coverage:.2%} < {min_coverage:.2%}."
            )

    return matched, pred_only, d2_only, {
        "n_predicted_cycle_joint_rows": n_pred,
        "n_d2_cycle_joint_rows": n_d2,
        "n_matched_cycle_joint_rows": n_match,
        "n_predicted_only_rows": len(pred_only),
        "n_d2_only_rows": len(d2_only),
        "predicted_match_coverage": pred_coverage,
        "d2_match_coverage": d2_coverage,
    }


# ---------------------------------------------------------------------
# Subject-level aggregation
# ---------------------------------------------------------------------

def summarize_matched_subject_joint(matched):
    """
    Equal-cycle mean within subject x joint for BOTH methods.

    This mirrors the existing template evaluator's summarize_subject_joint()
    behavior: cycle metrics are averaged within each held-out subject/joint.
    """
    needed = [
        "subject",
        "joint_family",
        "predicted_mode_mae_deg",
        "d2_mae_deg",
    ]
    require_columns(matched, needed, "Matched cycle table")

    out = (
        matched.groupby(
            ["subject", "joint_family"],
            as_index=False,
            dropna=False,
        )
        .agg(
            n_matched_cycles=(
                "predicted_mode_mae_deg",
                "count",
            ),
            predicted_mode_mae_deg=(
                "predicted_mode_mae_deg",
                "mean",
            ),
            dilated_tcn_mae_deg=(
                "d2_mae_deg",
                "mean",
            ),
        )
    )

    out["difference_tcn_minus_predicted_deg"] = (
        out["dilated_tcn_mae_deg"]
        - out["predicted_mode_mae_deg"]
    )

    return out


# ---------------------------------------------------------------------
# Paired inference
# ---------------------------------------------------------------------

def paired_inference(subject_joint, n_boot, ci, seed):
    rows = []

    for ji, joint in enumerate(JOINT_ORDER):
        q = (
            subject_joint[
                subject_joint["joint_family"] == joint
            ]
            .dropna(
                subset=[
                    "predicted_mode_mae_deg",
                    "dilated_tcn_mae_deg",
                ]
            )
            .sort_values("subject")
        )

        pred = q["predicted_mode_mae_deg"].to_numpy(float)
        d2 = q["dilated_tcn_mae_deg"].to_numpy(float)

        diff = d2 - pred

        n = len(diff)

        if n < 2:
            continue

        shapiro_p = (
            float(stats.shapiro(diff).pvalue)
            if n >= 3
            else np.nan
        )

        if (
            np.isfinite(shapiro_p)
            and shapiro_p >= 0.05
        ):
            tst = stats.ttest_rel(
                d2,
                pred,
                alternative="two-sided",
            )
            test_name = "paired_t"
            statistic = float(tst.statistic)
            p_raw = float(tst.pvalue)

        else:
            if np.allclose(diff, 0):
                test_name = "wilcoxon_all_zero"
                statistic = 0.0
                p_raw = 1.0
            else:
                tst = stats.wilcoxon(
                    d2,
                    pred,
                    alternative="two-sided",
                    zero_method="wilcox",
                )
                test_name = "wilcoxon"
                statistic = float(tst.statistic)
                p_raw = float(tst.pvalue)

        ci_low, ci_high = paired_bootstrap_mean_ci(
            diff,
            confidence=ci,
            n_boot=n_boot,
            seed=seed + ji,
        )

        mean_pred = float(np.mean(pred))
        mean_d2 = float(np.mean(d2))
        mean_diff = float(np.mean(diff))

        rows.append({
            "joint_family": joint,
            "n_subjects_paired": n,
            "predicted_mode_mae_mean_deg": mean_pred,
            "predicted_mode_mae_sd_deg": safe_sd(pred),
            "dilated_tcn_matched_mae_mean_deg": mean_d2,
            "dilated_tcn_matched_mae_sd_deg": safe_sd(d2),
            "mean_difference_tcn_minus_predicted_deg": mean_diff,
            "relative_reduction_vs_tcn_percent": (
                100.0 * mean_diff / mean_d2
                if mean_d2 != 0
                else np.nan
            ),
            "bootstrap_ci_low_deg": ci_low,
            "bootstrap_ci_high_deg": ci_high,
            "cohen_dz": cohen_dz(diff),
            "shapiro_p_paired_difference": shapiro_p,
            "test": test_name,
            "statistic": statistic,
            "p_raw": p_raw,
        })

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    out["p_holm_across_joints"] = holm_adjust(
        out["p_raw"].to_numpy(float)
    )

    out["significant_holm_0.05"] = (
        out["p_holm_across_joints"] < 0.05
    )

    return out


# ---------------------------------------------------------------------
# Diagnostics / report
# ---------------------------------------------------------------------

def check_expected_subjects(
    subject_joint,
    expected_subjects,
    strict,
):
    messages = []

    observed = sorted(
        subject_joint["subject"].dropna().astype(int).unique()
    )

    missing = sorted(set(expected_subjects) - set(observed))
    extra = sorted(set(observed) - set(expected_subjects))

    messages.append(
        f"Expected held-out subjects ({len(expected_subjects)}): "
        f"{expected_subjects}"
    )
    messages.append(
        f"Observed matched subjects ({len(observed)}): {observed}"
    )
    messages.append(f"Missing subjects: {missing}")
    messages.append(f"Unexpected subjects: {extra}")

    for joint in JOINT_ORDER:
        q = subject_joint[
            subject_joint["joint_family"] == joint
        ]
        js = sorted(q["subject"].astype(int).unique())

        messages.append(
            f"{joint}: n_subjects={len(js)}, subjects={js}"
        )

        if strict and set(js) != set(expected_subjects):
            raise RuntimeError(
                f"Strict subject check failed for {joint}: "
                f"expected {expected_subjects}, observed {js}"
            )

    return messages


def format_p(p):
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    return f"={p:.4f}"


def make_manuscript_report(summary):
    lines = []

    lines.append(
        "Predicted-mode population template versus Dilated TCN "
        "on matched gait cycles"
    )
    lines.append(
        "Difference convention: Dilated TCN MAE − Predicted-mode MAE; "
        "positive values favor the Predicted-mode template."
    )
    lines.append("")

    for _, r in summary.iterrows():
        lines.append(
            f"{r['joint_family']}: "
            f"Predicted-mode {r['predicted_mode_mae_mean_deg']:.2f} ± "
            f"{r['predicted_mode_mae_sd_deg']:.2f}°, "
            f"matched Dilated TCN "
            f"{r['dilated_tcn_matched_mae_mean_deg']:.2f} ± "
            f"{r['dilated_tcn_matched_mae_sd_deg']:.2f}°; "
            f"mean paired difference "
            f"{r['mean_difference_tcn_minus_predicted_deg']:+.2f}° "
            f"(95% bootstrap CI "
            f"{r['bootstrap_ci_low_deg']:+.2f} to "
            f"{r['bootstrap_ci_high_deg']:+.2f}°), "
            f"{r['test']}, "
            f"raw p {format_p(r['p_raw'])}, "
            f"Holm-adjusted p {format_p(r['p_holm_across_joints'])}, "
            f"Cohen dz={r['cohen_dz']:+.2f}."
        )

    lines.append("")
    lines.append(
        "Recommended wording rule: use 'significantly lower MAE' only for "
        "joints with Holm-adjusted p < 0.05. Otherwise report the lower mean "
        "as a numerical/descriptive difference."
    )

    return "\n".join(lines)


def make_table1_rows(summary):
    """
    Compact rows suitable for manuscript Table 1 or its footnote.
    """
    rows = []

    for _, r in summary.iterrows():
        rows.append({
            "Joint": r["joint_family"],
            "Predicted-mode matched MAE (deg)": (
                f"{r['predicted_mode_mae_mean_deg']:.2f} ± "
                f"{r['predicted_mode_mae_sd_deg']:.2f}"
            ),
            "Dilated TCN matched MAE (deg)": (
                f"{r['dilated_tcn_matched_mae_mean_deg']:.2f} ± "
                f"{r['dilated_tcn_matched_mae_sd_deg']:.2f}"
            ),
            "TCN - Predicted (deg)": (
                f"{r['mean_difference_tcn_minus_predicted_deg']:+.2f}"
            ),
            "95% bootstrap CI (deg)": (
                f"[{r['bootstrap_ci_low_deg']:+.2f}, "
                f"{r['bootstrap_ci_high_deg']:+.2f}]"
            ),
            "Holm-adjusted p": (
                "<0.001"
                if r["p_holm_across_joints"] < 0.001
                else f"{r['p_holm_across_joints']:.4f}"
            ),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    args = parse_args()

    subjects = parse_subjects(args.subjects)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 88)
    print("MATCHED PREDICTED-MODE TEMPLATE vs DILATED TCN")
    print("=" * 88)
    print("Predicted-mode input:", args.predicted_cycle_csv)
    print("D2 waveform input   :", args.cycle_waveforms)
    print("Output directory    :", args.output_dir)
    print()

    pred = standardize_predicted_cycle_csv(
        args.predicted_cycle_csv,
        subjects,
    )

    d2 = compute_d2_per_cycle(
        args.cycle_waveforms,
        subjects,
    )

    pred.to_csv(
        args.output_dir
        / "02_predicted_per_cycle_standardized.csv",
        index=False,
    )

    d2.to_csv(
        args.output_dir
        / "01_d2_per_cycle.csv",
        index=False,
    )

    # First run matching non-destructively so unmatched diagnostics can always
    # be written. Strictness is checked after output files are saved.
    matched, pred_only, d2_only, match_info = (
        build_matched_cycles(
            pred,
            d2,
            strict=False,
            min_coverage=0.0,
        )
    )

    matched.to_csv(
        args.output_dir
        / "03_matched_cycles_long.csv",
        index=False,
    )

    pred_only.to_csv(
        args.output_dir
        / "04_unmatched_predicted_cycles.csv",
        index=False,
    )

    d2_only.to_csv(
        args.output_dir
        / "05_unmatched_d2_cycles.csv",
        index=False,
    )

    # Enforce requested matching rule after diagnostics are saved.
    if args.strict:
        if (
            match_info["n_predicted_only_rows"] > 0
            or match_info["n_d2_only_rows"] > 0
        ):
            raise RuntimeError(
                "Strict matching failed. Diagnostic CSVs have been written.\n"
                f"Predicted-only rows: "
                f"{match_info['n_predicted_only_rows']}\n"
                f"D2-only rows: "
                f"{match_info['n_d2_only_rows']}"
            )
    else:
        if (
            match_info["predicted_match_coverage"]
            < args.min_match_coverage
        ):
            raise RuntimeError(
                "Predicted-mode matching coverage below threshold: "
                f"{match_info['predicted_match_coverage']:.2%} "
                f"< {args.min_match_coverage:.2%}. "
                "Diagnostic CSVs have been written."
            )

    subject_joint = summarize_matched_subject_joint(
        matched
    )

    subject_joint.to_csv(
        args.output_dir
        / "06_subject_joint_matched_mae.csv",
        index=False,
    )

    subject_messages = check_expected_subjects(
        subject_joint,
        subjects,
        strict=args.strict,
    )

    summary = paired_inference(
        subject_joint,
        n_boot=args.bootstrap,
        ci=args.ci,
        seed=args.seed,
    )

    summary.to_csv(
        args.output_dir
        / "07_paired_test_summary.csv",
        index=False,
    )

    report = make_manuscript_report(summary)

    (
        args.output_dir
        / "08_manuscript_report.txt"
    ).write_text(
        report,
        encoding="utf-8",
    )

    table1 = make_table1_rows(summary)

    table1.to_csv(
        args.output_dir
        / "09_table1_comparison_rows.csv",
        index=False,
    )

    # Diagnostics
    diagnostic_lines = [
        "INPUT / MATCHING DIAGNOSTICS",
        "=" * 50,
        f"Predicted-mode per-cycle CSV: {args.predicted_cycle_csv}",
        f"D2 cycle waveform CSV: {args.cycle_waveforms}",
        "",
        f"Predicted cycle-joint rows: "
        f"{match_info['n_predicted_cycle_joint_rows']}",
        f"D2 cycle-joint rows: "
        f"{match_info['n_d2_cycle_joint_rows']}",
        f"Matched cycle-joint rows: "
        f"{match_info['n_matched_cycle_joint_rows']}",
        f"Predicted-only rows: "
        f"{match_info['n_predicted_only_rows']}",
        f"D2-only rows: "
        f"{match_info['n_d2_only_rows']}",
        f"Predicted matching coverage: "
        f"{match_info['predicted_match_coverage']:.4%}",
        f"D2 matching coverage: "
        f"{match_info['d2_match_coverage']:.4%}",
        "",
        *subject_messages,
        "",
        "Matched cycles per subject x joint:",
        subject_joint[
            [
                "subject",
                "joint_family",
                "n_matched_cycles",
            ]
        ].to_string(index=False),
    ]

    (
        args.output_dir
        / "00_input_diagnostics.txt"
    ).write_text(
        "\n".join(diagnostic_lines),
        encoding="utf-8",
    )

    # Terminal summary
    print("Matching diagnostics")
    print("-" * 88)
    for k, v in match_info.items():
        if "coverage" in k:
            print(f"{k:35s}: {v:.2%}")
        else:
            print(f"{k:35s}: {v}")

    print()
    print("Subject-level paired results")
    print("-" * 88)

    display_cols = [
        "joint_family",
        "n_subjects_paired",
        "predicted_mode_mae_mean_deg",
        "dilated_tcn_matched_mae_mean_deg",
        "mean_difference_tcn_minus_predicted_deg",
        "bootstrap_ci_low_deg",
        "bootstrap_ci_high_deg",
        "cohen_dz",
        "test",
        "p_raw",
        "p_holm_across_joints",
    ]

    print(
        summary[display_cols].to_string(index=False)
    )

    print()
    print(report)

    print()
    print("Files written:")
    for name in [
        "00_input_diagnostics.txt",
        "01_d2_per_cycle.csv",
        "02_predicted_per_cycle_standardized.csv",
        "03_matched_cycles_long.csv",
        "04_unmatched_predicted_cycles.csv",
        "05_unmatched_d2_cycles.csv",
        "06_subject_joint_matched_mae.csv",
        "07_paired_test_summary.csv",
        "08_manuscript_report.txt",
        "09_table1_comparison_rows.csv",
    ]:
        print("  ", args.output_dir / name)


if __name__ == "__main__":
    main()
