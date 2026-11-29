#!/usr/bin/env python3
"""
Analyze final 20-fold LOSO results for:
  - Template baseline
  - D2 (dilated TCN)
  - Q8 (QuartzNet)

Expected LOSO structure (default):
  runs/LOSO_final/Q8/test_XX/gait_cycle_eval/encoder_quartznet/video_false/subject_XX/
  runs/LOSO_final/D2/test_XX/gait_cycle_eval/encoder_dilated_tcn/video_false/subject_XX/

Statistical protocol:
  - unit of analysis = held-out subject (n=20), NOT gait cycles
  - paired comparisons:
      Template vs D2
      Template vs Q8
      D2 vs Q8
  - Shapiro-Wilk test on paired differences
  - paired t-test if differences are approximately normal (p >= 0.05)
  - otherwise Wilcoxon signed-rank test
  - Holm correction across the three method comparisons within each
    joint x metric family
  - 95% bootstrap CI for the paired mean difference
  - Cohen's dz is reported for paired differences
  - "improvement_B_over_A" is positive when method B is better:
      lower-better metrics: A - B
      higher-better metrics: B - A
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 7, 8, 10, 12, 13,
                    14, 15, 16, 17, 18, 19, 22, 23, 24, 25]

JOINT_ORDER = ["Hip", "Knee", "Ankle"]

# Metrics intended for the main manuscript comparison.
# Hip peak timing is deliberately excluded from main inferential comparisons
# because the dominant-extremum definition can match different hip extrema.
MAIN_METRICS = [
    "mae_deg",
    "rmse_deg",
    "nmae_rom_pct",
    "nrmse_rom_pct",
    "pearson_r",
    "peak_angle_error_deg",
    "rom_error_deg",
]

OPTIONAL_METRICS = [
    "peak_timing_error_pct",
    "peak_timing_signed_error_pct",
    "peak_angle_signed_error_deg",
    "rom_signed_error_deg",
    "phase_mae_00_20_deg",
    "phase_mae_20_40_deg",
    "phase_mae_40_60_deg",
    "phase_mae_60_80_deg",
    "phase_mae_80_100_deg",
]

HIGHER_IS_BETTER = {"pearson_r"}

PAIRWISE = [
    ("Template", "D2"),
    ("Template", "Q8"),
    ("D2", "Q8"),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--loso-root",
        default="runs/LOSO_final",
        help="Root containing Q8/test_XX and D2/test_XX.",
    )
    p.add_argument(
        "--template-csv",
        default="template_baseline_by_subject_joint.csv",
        help="Mode-conditioned template baseline subject-level CSV.",
    )
    p.add_argument(
        "--output-dir",
        default="runs/LOSO_final/analysis",
    )
    p.add_argument(
        "--subjects",
        default=",".join(map(str, DEFAULT_SUBJECTS)),
        help="Comma-separated held-out subject IDs.",
    )
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def parse_subjects(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def find_one(root: Path, patterns):
    matches = []
    for pattern in patterns:
        matches.extend(root.glob(pattern))
    # de-duplicate
    unique = []
    seen = set()
    for p in matches:
        rp = str(p.resolve())
        if rp not in seen and p.is_file():
            unique.append(p)
            seen.add(rp)
    if not unique:
        return None
    # Prefer shallower/shorter path, then lexical for reproducibility.
    unique.sort(key=lambda x: (len(x.parts), str(x)))
    return unique[0]


def canonical_joint_family(value):
    s = str(value).strip().lower()
    if "hip" in s:
        return "Hip"
    if "knee" in s:
        return "Knee"
    if "ankle" in s:
        return "Ankle"
    return str(value)


def first_existing_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def canonicalize_metric_columns(df):
    """
    Convert either:
      metric
    or
      metric_mean
    into canonical metric names.
    """
    out = df.copy()

    aliases = {
        "subject": ["subject", "subject_id", "test_subject"],
        "joint_family": ["joint_family", "family"],
        "joint": ["joint", "joint_name"],
        "mode_name": ["mode_name", "walk_mode_name"],
        "mode_id": ["mode_id", "walk_mode_id"],
        "horizon_ms": ["horizon_ms", "future_horizon_ms"],
        "n_steps": ["n_steps", "n_cycles", "steps"],
    }

    for target, candidates in aliases.items():
        if target not in out.columns:
            src = first_existing_col(out, candidates)
            if src is not None:
                out[target] = out[src]

    all_metrics = MAIN_METRICS + OPTIONAL_METRICS + ["gt_rom_deg", "mean_gt_rom_deg"]

    for metric in all_metrics:
        if metric in out.columns:
            continue
        candidates = [
            f"{metric}_mean",
            metric.replace("_deg", "") + "_mean",
        ]
        src = first_existing_col(out, candidates)
        if src is not None:
            out[metric] = out[src]

    # Older exoskeleton summary can contain median_gt_rom_deg.
    if "mean_gt_rom_deg" not in out.columns:
        src = first_existing_col(
            out, ["median_gt_rom_deg", "gt_rom_deg", "gt_rom_deg_mean"]
        )
        if src is not None:
            out["mean_gt_rom_deg"] = out[src]

    if "joint_family" not in out.columns and "joint" in out.columns:
        out["joint_family"] = out["joint"].map(canonical_joint_family)
    elif "joint_family" in out.columns:
        out["joint_family"] = out["joint_family"].map(canonical_joint_family)

    return out


def collapse_lr_to_family(df):
    """
    Ensure exactly one row per subject x family (+ condition fields).
    If the file contains Left/Right joint rows, average them within subject.
    """
    df = canonicalize_metric_columns(df)

    required = ["subject", "joint_family"]
    for c in required:
        if c not in df.columns:
            raise KeyError(f"Required column missing: {c}")

    condition_cols = [
        c for c in ["horizon_ms", "mode_id", "mode_name"]
        if c in df.columns
    ]
    group_cols = ["subject"] + condition_cols + ["joint_family"]

    numeric_cols = [
        c for c in (
            MAIN_METRICS
            + OPTIONAL_METRICS
            + ["mean_gt_rom_deg", "n_steps"]
        )
        if c in df.columns
    ]

    # n_steps should not be summed across L/R here, because family-level
    # inferential unit is the subject. Mean is sufficient metadata.
    agg = {c: "mean" for c in numeric_cols}

    result = (
        df[group_cols + numeric_cols]
        .groupby(group_cols, as_index=False, dropna=False)
        .agg(agg)
    )
    return result


def read_model_current(loso_root: Path, model_name, subjects):
    frames = []
    missing = []

    for subject in subjects:
        fold = loso_root / model_name / f"test_{subject:02d}"
        if not fold.exists():
            missing.append((subject, "fold directory missing"))
            continue

        # Slim evaluator preferred.
        p = find_one(
            fold,
            [
                "**/sagittal_metrics_overall.csv",
                "**/sagittal_waveform_metrics_overall.csv",
                "**/exoskeleton_control_sagittal_joint_angle_overall.csv",
            ],
        )
        if p is None:
            missing.append((subject, "current sagittal summary missing"))
            continue

        df = pd.read_csv(p)
        df = canonicalize_metric_columns(df)
        if "subject" not in df.columns:
            df["subject"] = subject
        df["subject"] = subject
        df = collapse_lr_to_family(df)
        df["method"] = model_name
        df["source_file"] = str(p)
        frames.append(df)

    if missing:
        print(f"[{model_name}] Missing current files:")
        for x in missing:
            print("  ", x)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def read_model_mode(loso_root: Path, model_name, subjects):
    frames = []
    for subject in subjects:
        fold = loso_root / model_name / f"test_{subject:02d}"
        p = find_one(
            fold,
            [
                "**/sagittal_metrics_by_mode.csv",
                "**/sagittal_waveform_metrics_by_condition.csv",
            ],
        )
        if p is None:
            continue

        df = pd.read_csv(p)
        df = canonicalize_metric_columns(df)
        if "mode_name" not in df.columns:
            continue

        df["subject"] = subject
        df = collapse_lr_to_family(df)
        df["method"] = model_name
        df["source_file"] = str(p)
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def read_model_future(loso_root: Path, model_name, subjects):
    frames = []
    missing = []

    for subject in subjects:
        fold = loso_root / model_name / f"test_{subject:02d}"
        p = find_one(
            fold,
            ["**/future_horizon_sagittal_summary.csv"],
        )
        if p is None:
            missing.append(subject)
            continue

        df = pd.read_csv(p)
        df = canonicalize_metric_columns(df)
        if "horizon_ms" not in df.columns:
            raise KeyError(
                f"{p} does not contain horizon_ms/future_horizon_ms"
            )

        df["subject"] = subject
        df = collapse_lr_to_family(df)
        df["method"] = model_name
        df["source_file"] = str(p)
        frames.append(df)

    if missing:
        print(f"[{model_name}] Missing future summaries for subjects: {missing}")

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def read_template(path: Path):
    df = pd.read_csv(path)
    df = canonicalize_metric_columns(df)
    df = collapse_lr_to_family(df)
    df["method"] = "Template"
    df["source_file"] = str(path)
    return df


def validate_subject_coverage(df, methods, subjects, label):
    expected = set(subjects)
    print(f"\n[{label}] subject coverage")
    for method in methods:
        sub = set(
            pd.to_numeric(
                df.loc[df["method"] == method, "subject"],
                errors="coerce",
            ).dropna().astype(int)
        )
        missing = sorted(expected - sub)
        extra = sorted(sub - expected)
        print(
            f"  {method}: n={len(sub)} "
            f"missing={missing if missing else 'none'} "
            f"extra={extra if extra else 'none'}"
        )


def summary_mean_sd(df, group_cols):
    metrics = [
        m for m in MAIN_METRICS + OPTIONAL_METRICS + ["mean_gt_rom_deg"]
        if m in df.columns
    ]
    rows = []

    for keys, g in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_subjects"] = int(g["subject"].nunique())

        for m in metrics:
            x = pd.to_numeric(g[m], errors="coerce").dropna().to_numpy(float)
            if len(x) == 0:
                continue
            row[f"{m}_mean"] = float(np.mean(x))
            row[f"{m}_sd"] = (
                float(np.std(x, ddof=1)) if len(x) > 1 else np.nan
            )
            row[f"{m}_median"] = float(np.median(x))
        rows.append(row)

    return pd.DataFrame(rows)


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)

    finite_idx = np.where(np.isfinite(p))[0]
    if len(finite_idx) == 0:
        return out

    finite_p = p[finite_idx]
    order = np.argsort(finite_p)
    m = len(finite_p)

    adjusted_sorted = np.empty(m, dtype=float)
    running = 0.0
    for rank, pos in enumerate(order):
        val = (m - rank) * finite_p[pos]
        running = max(running, val)
        adjusted_sorted[rank] = min(running, 1.0)

    # adjusted_sorted is in sorted-p order; map back.
    for rank, pos in enumerate(order):
        out[finite_idx[pos]] = adjusted_sorted[rank]

    return out


def bootstrap_mean_ci(values, n_boot, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), float(values[0])

    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = values[indices].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def paired_stats(
    df,
    method_a,
    method_b,
    metric,
    joint_family,
    *,
    n_boot,
    rng,
    extra_filters=None,
):
    q = df[df["joint_family"] == joint_family].copy()

    if extra_filters:
        for col, value in extra_filters.items():
            q = q[q[col] == value]

    qa = q[q["method"] == method_a][["subject", metric]].rename(
        columns={metric: "a"}
    )
    qb = q[q["method"] == method_b][["subject", metric]].rename(
        columns={metric: "b"}
    )
    paired = qa.merge(qb, on="subject", how="inner").dropna()

    n = len(paired)
    if n < 2:
        return None

    a = paired["a"].to_numpy(float)
    b = paired["b"].to_numpy(float)

    # raw paired difference B-A, useful for interpretation.
    diff_b_minus_a = b - a

    # Positive means B is BETTER than A.
    if metric in HIGHER_IS_BETTER:
        improvement = b - a
    else:
        improvement = a - b

    normality_p = np.nan
    if 3 <= n <= 5000 and np.std(diff_b_minus_a, ddof=1) > 0:
        try:
            normality_p = float(stats.shapiro(diff_b_minus_a).pvalue)
        except Exception:
            normality_p = np.nan

    if np.isfinite(normality_p) and normality_p >= 0.05:
        test_name = "paired_t"
        stat, p_raw = stats.ttest_rel(b, a, nan_policy="omit")
    else:
        test_name = "wilcoxon"
        if np.allclose(diff_b_minus_a, 0):
            stat, p_raw = 0.0, 1.0
        else:
            try:
                stat, p_raw = stats.wilcoxon(
                    b, a, zero_method="wilcox", alternative="two-sided"
                )
            except ValueError:
                stat, p_raw = np.nan, 1.0

    sd_diff = float(np.std(diff_b_minus_a, ddof=1))
    mean_diff = float(np.mean(diff_b_minus_a))
    cohen_dz = (
        mean_diff / sd_diff
        if sd_diff > 0
        else np.nan
    )

    ci_lo, ci_hi = bootstrap_mean_ci(
        improvement, n_boot=n_boot, rng=rng
    )

    return {
        "joint_family": joint_family,
        "metric": metric,
        "method_A": method_a,
        "method_B": method_b,
        "n_subjects": n,
        "A_mean": float(np.mean(a)),
        "A_sd": float(np.std(a, ddof=1)),
        "B_mean": float(np.mean(b)),
        "B_sd": float(np.std(b, ddof=1)),
        "raw_difference_B_minus_A": mean_diff,
        "improvement_B_over_A": float(np.mean(improvement)),
        "improvement_95CI_low": ci_lo,
        "improvement_95CI_high": ci_hi,
        "percent_improvement_B_over_A": (
            float(100.0 * np.mean(improvement) / np.mean(a))
            if metric not in HIGHER_IS_BETTER and abs(np.mean(a)) > 1e-12
            else np.nan
        ),
        "shapiro_p_difference": normality_p,
        "test": test_name,
        "statistic": float(stat) if np.isfinite(stat) else np.nan,
        "p_raw": float(p_raw),
        "cohen_dz_B_minus_A": cohen_dz,
    }


def run_current_pairwise(df, n_boot, seed):
    rows = []
    rng = np.random.default_rng(seed)

    available_metrics = [m for m in MAIN_METRICS if m in df.columns]

    # Knee/Ankle peak timing may be included; Hip intentionally omitted.
    if "peak_timing_error_pct" in df.columns:
        available_metrics.append("peak_timing_error_pct")

    for joint in JOINT_ORDER:
        for metric in available_metrics:
            if metric == "peak_timing_error_pct" and joint == "Hip":
                continue
            for a, b in PAIRWISE:
                result = paired_stats(
                    df, a, b, metric, joint,
                    n_boot=n_boot, rng=rng
                )
                if result is not None:
                    rows.append(result)

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Holm across the 3 method comparisons within each joint x metric.
    result["p_holm"] = np.nan
    for _, idx in result.groupby(
        ["joint_family", "metric"], sort=False
    ).groups.items():
        idx = list(idx)
        result.loc[idx, "p_holm"] = holm_adjust(
            result.loc[idx, "p_raw"].to_numpy(float)
        )

    result["significant_holm_0.05"] = result["p_holm"] < 0.05
    return result


def run_two_method_pairwise(
    df,
    method_a,
    method_b,
    group_fields,
    n_boot,
    seed,
):
    rows = []
    rng = np.random.default_rng(seed)
    metrics = [m for m in MAIN_METRICS if m in df.columns]

    # Peak timing for Knee/Ankle only.
    if "peak_timing_error_pct" in df.columns:
        metrics.append("peak_timing_error_pct")

    unique_groups = (
        df[group_fields].drop_duplicates().to_dict("records")
    )

    for filters in unique_groups:
        joint = filters.get("joint_family")
        for metric in metrics:
            if metric == "peak_timing_error_pct" and joint == "Hip":
                continue

            q = df.copy()
            for col, value in filters.items():
                q = q[q[col] == value]

            res = paired_stats(
                q,
                method_a,
                method_b,
                metric,
                joint,
                n_boot=n_boot,
                rng=rng,
            )
            if res is None:
                continue

            for col, value in filters.items():
                res[col] = value
            rows.append(res)

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Holm within each condition x joint across metrics is NOT ideal because
    # metrics are conceptually distinct. We instead preserve raw p here.
    # The main current table performs the formal 3-method Holm correction.
    return result


def format_mean_sd(mean, sd, digits=2):
    if pd.isna(mean):
        return "—"
    if pd.isna(sd):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def build_main_table(summary_df):
    """
    Human-readable current table:
      Joint x Method with MAE/RMSE/NMAE/Pearson/Peak-angle/ROM.
    """
    metrics = [
        ("mae_deg", "MAE (°)", 2),
        ("rmse_deg", "RMSE (°)", 2),
        ("nmae_rom_pct", "NMAE-ROM (%)", 2),
        ("nrmse_rom_pct", "NRMSE-ROM (%)", 2),
        ("pearson_r", "Pearson r", 3),
        ("peak_angle_error_deg", "Peak-angle error (°)", 2),
        ("peak_timing_error_pct", "Peak-timing error (%)", 2),
        ("rom_error_deg", "ROM error (°)", 2),
    ]

    rows = []
    for joint in JOINT_ORDER:
        for method in ["Template", "D2", "Q8"]:
            g = summary_df[
                (summary_df["joint_family"] == joint)
                & (summary_df["method"] == method)
            ]
            if g.empty:
                continue
            g = g.iloc[0]
            row = {
                "Joint": joint,
                "Method": method,
                "N subjects": int(g["n_subjects"]),
            }
            for metric, label, digits in metrics:
                if metric == "peak_timing_error_pct" and joint == "Hip":
                    row[label] = "—"
                    continue
                mean_col = f"{metric}_mean"
                sd_col = f"{metric}_sd"
                if mean_col in g.index:
                    row[label] = format_mean_sd(
                        g[mean_col],
                        g.get(sd_col, np.nan),
                        digits,
                    )
                else:
                    row[label] = "—"
            rows.append(row)
    return pd.DataFrame(rows)


def subject_level_improvements(current_df):
    """
    Wide subject table to identify where Q8 beats Template/D2.
    Positive delta means Q8 is better.
    """
    rows = []
    for joint in JOINT_ORDER:
        for metric in [m for m in MAIN_METRICS if m in current_df.columns]:
            pivot = (
                current_df[current_df["joint_family"] == joint]
                .pivot_table(
                    index="subject",
                    columns="method",
                    values=metric,
                    aggfunc="mean",
                )
                .reset_index()
            )
            if not {"Q8", "D2", "Template"}.issubset(pivot.columns):
                continue

            for _, r in pivot.iterrows():
                if metric in HIGHER_IS_BETTER:
                    q8_vs_template = r["Q8"] - r["Template"]
                    q8_vs_d2 = r["Q8"] - r["D2"]
                else:
                    q8_vs_template = r["Template"] - r["Q8"]
                    q8_vs_d2 = r["D2"] - r["Q8"]

                rows.append({
                    "subject": int(r["subject"]),
                    "joint_family": joint,
                    "metric": metric,
                    "Template": r["Template"],
                    "D2": r["D2"],
                    "Q8": r["Q8"],
                    "Q8_improvement_over_Template": q8_vs_template,
                    "Q8_improvement_over_D2": q8_vs_d2,
                    "Q8_beats_Template": bool(q8_vs_template > 0),
                    "Q8_beats_D2": bool(q8_vs_d2 > 0),
                })
    return pd.DataFrame(rows)


def generate_report(
    current_summary,
    current_stats,
    mode_summary,
    future_summary,
    out_dir,
):
    lines = []
    lines.append("FINAL LOSO ANALYSIS REPORT")
    lines.append("=" * 72)
    lines.append("")
    lines.append(
        "Primary inferential unit: held-out subject. "
        "Gait cycles are not treated as independent samples."
    )
    lines.append("")

    lines.append("CURRENT SAGITTAL RECONSTRUCTION")
    lines.append("-" * 72)
    for joint in JOINT_ORDER:
        lines.append(f"\n{joint}")
        for method in ["Template", "D2", "Q8"]:
            g = current_summary[
                (current_summary["joint_family"] == joint)
                & (current_summary["method"] == method)
            ]
            if g.empty:
                continue
            r = g.iloc[0]
            pieces = []
            for metric, label, digits in [
                ("mae_deg", "MAE", 2),
                ("rmse_deg", "RMSE", 2),
                ("nmae_rom_pct", "NMAE-ROM", 2),
                ("pearson_r", "r", 3),
            ]:
                mc = f"{metric}_mean"
                sc = f"{metric}_sd"
                if mc in r.index:
                    pieces.append(
                        f"{label}="
                        + format_mean_sd(r[mc], r.get(sc, np.nan), digits)
                    )
            lines.append(f"  {method}: " + "; ".join(pieces))

    lines.append("")
    lines.append("KEY PAIRED COMPARISONS")
    lines.append("-" * 72)

    if not current_stats.empty:
        for joint in JOINT_ORDER:
            lines.append(f"\n{joint}")
            for metric in ["mae_deg", "pearson_r", "peak_angle_error_deg", "rom_error_deg"]:
                q = current_stats[
                    (current_stats["joint_family"] == joint)
                    & (current_stats["metric"] == metric)
                ]
                if q.empty:
                    continue
                for _, r in q.iterrows():
                    lines.append(
                        f"  {metric}: {r['method_A']} -> {r['method_B']}: "
                        f"improvement={r['improvement_B_over_A']:.4f}, "
                        f"95% CI [{r['improvement_95CI_low']:.4f}, "
                        f"{r['improvement_95CI_high']:.4f}], "
                        f"{r['test']}, p={r['p_raw']:.4g}, "
                        f"Holm p={r['p_holm']:.4g}"
                    )

    if not mode_summary.empty:
        lines.append("")
        lines.append("MODE ROBUSTNESS")
        lines.append("-" * 72)
        for method in ["D2", "Q8"]:
            q = mode_summary[
                (mode_summary["method"] == method)
                & (mode_summary["joint_family"].isin(JOINT_ORDER))
            ]
            if q.empty or "pearson_r_mean" not in q.columns:
                continue
            mode_r = (
                q.groupby("mode_name")["pearson_r_mean"]
                .mean()
                .sort_values(ascending=False)
            )
            lines.append(f"\n{method} mean Pearson r across joints:")
            for mode, value in mode_r.items():
                lines.append(f"  {mode}: {value:.3f}")

    if not future_summary.empty:
        lines.append("")
        lines.append("FUTURE-HORIZON TRADE-OFF")
        lines.append("-" * 72)
        for method in ["D2", "Q8"]:
            q = future_summary[future_summary["method"] == method]
            if q.empty:
                continue
            lines.append(f"\n{method}")
            for horizon in sorted(q["horizon_ms"].dropna().unique()):
                h = q[q["horizon_ms"] == horizon]
                mae_cols = [c for c in ["mae_deg_mean"] if c in h.columns]
                r_cols = [c for c in ["pearson_r_mean"] if c in h.columns]
                parts = []
                if mae_cols:
                    parts.append(
                        f"mean joint MAE={h['mae_deg_mean'].mean():.2f}°"
                    )
                if r_cols:
                    parts.append(
                        f"mean joint r={h['pearson_r_mean'].mean():.3f}"
                    )
                lines.append(
                    f"  +{int(horizon)} ms: " + "; ".join(parts)
                )

    report = "\n".join(lines)
    (out_dir / "analysis_report.txt").write_text(
        report, encoding="utf-8"
    )
    return report


def main():
    args = parse_args()

    loso_root = Path(args.loso_root)
    template_path = Path(args.template_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subjects = parse_subjects(args.subjects)

    # --------------------------------------------------------------
    # Current reconstruction
    # --------------------------------------------------------------
    template = read_template(template_path)
    q8 = read_model_current(loso_root, "Q8", subjects)
    d2 = read_model_current(loso_root, "D2", subjects)

    current = pd.concat(
        [template, d2, q8],
        ignore_index=True,
        sort=False,
    )
    current["subject"] = current["subject"].astype(int)

    current.to_csv(
        out_dir / "01_current_subject_joint.csv",
        index=False,
    )

    validate_subject_coverage(
        current,
        ["Template", "D2", "Q8"],
        subjects,
        "CURRENT",
    )

    current_summary = summary_mean_sd(
        current,
        ["method", "joint_family"],
    )
    current_summary.to_csv(
        out_dir / "02_current_summary_mean_sd.csv",
        index=False,
    )

    current_stats = run_current_pairwise(
        current,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    current_stats.to_csv(
        out_dir / "03_current_paired_statistics.csv",
        index=False,
    )

    main_table = build_main_table(current_summary)
    main_table.to_csv(
        out_dir / "04_current_main_table.csv",
        index=False,
    )

    subj_improve = subject_level_improvements(current)
    subj_improve.to_csv(
        out_dir / "05_current_subject_level_improvements.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Mode robustness: D2 vs Q8
    # --------------------------------------------------------------
    mode_q8 = read_model_mode(loso_root, "Q8", subjects)
    mode_d2 = read_model_mode(loso_root, "D2", subjects)

    mode_df = pd.concat(
        [mode_d2, mode_q8],
        ignore_index=True,
        sort=False,
    )
    if not mode_df.empty:
        mode_df.to_csv(
            out_dir / "06_mode_subject_joint.csv",
            index=False,
        )

        mode_summary = summary_mean_sd(
            mode_df,
            ["method", "mode_name", "joint_family"],
        )
        mode_summary.to_csv(
            out_dir / "07_mode_summary_mean_sd.csv",
            index=False,
        )

        mode_stats = run_two_method_pairwise(
            mode_df,
            "D2",
            "Q8",
            ["mode_name", "joint_family"],
            n_boot=args.bootstrap,
            seed=args.seed + 1,
        )
        mode_stats.to_csv(
            out_dir / "08_mode_q8_vs_d2_paired_statistics.csv",
            index=False,
        )
    else:
        mode_summary = pd.DataFrame()

    # --------------------------------------------------------------
    # Future horizon: D2 vs Q8
    # --------------------------------------------------------------
    future_q8 = read_model_future(loso_root, "Q8", subjects)
    future_d2 = read_model_future(loso_root, "D2", subjects)

    future_df = pd.concat(
        [future_d2, future_q8],
        ignore_index=True,
        sort=False,
    )
    if not future_df.empty:
        future_df.to_csv(
            out_dir / "09_future_subject_joint.csv",
            index=False,
        )

        validate_subject_coverage(
            future_df,
            ["D2", "Q8"],
            subjects,
            "FUTURE",
        )

        future_summary = summary_mean_sd(
            future_df,
            ["method", "horizon_ms", "joint_family"],
        )
        future_summary.to_csv(
            out_dir / "10_future_summary_mean_sd.csv",
            index=False,
        )

        future_stats = run_two_method_pairwise(
            future_df,
            "D2",
            "Q8",
            ["horizon_ms", "joint_family"],
            n_boot=args.bootstrap,
            seed=args.seed + 2,
        )
        future_stats.to_csv(
            out_dir / "11_future_q8_vs_d2_paired_statistics.csv",
            index=False,
        )
    else:
        future_summary = pd.DataFrame()

    report = generate_report(
        current_summary,
        current_stats,
        mode_summary,
        future_summary,
        out_dir,
    )

    print()
    print("=" * 72)
    print("Analysis completed.")
    print("Output directory:", out_dir)
    print("=" * 72)
    print()
    print(main_table.to_string(index=False))
    print()
    print(report)


if __name__ == "__main__":
    main()
