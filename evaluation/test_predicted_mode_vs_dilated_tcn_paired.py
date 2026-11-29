
#!/usr/bin/env python3
"""
Paired subject-level comparison:
Predicted-mode population template vs Dilated TCN.

Required long-format input columns:
    subject, joint_family, method, mae_deg

Default method labels:
    "Predicted-mode population template"
    "Dilated TCN"

The paired difference is defined as:
    Dilated TCN MAE - Predicted-mode template MAE

Positive values therefore favor the Predicted-mode template.

Example:
python test_predicted_mode_vs_dilated_tcn_paired.py \
  --input three_template_comparison_by_subject_joint.csv \
  --output-dir analysis_predicted_vs_tcn
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

JOINT_ORDER = ["Hip", "Knee", "Ankle"]

def canonical_joint(x):
    s = str(x).strip().lower()
    if "hip" in s: return "Hip"
    if "knee" in s: return "Knee"
    if "ankle" in s: return "Ankle"
    return str(x)

def holm_adjust(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    vals = p[mask]
    if len(vals) == 0:
        return out
    order = np.argsort(vals)
    ranked = vals[order]
    m = len(ranked)
    adj_sorted = np.empty(m)
    running = 0.0
    for i, v in enumerate(ranked):
        running = max(running, (m - i) * v)
        adj_sorted[i] = min(running, 1.0)
    tmp = np.empty(m)
    tmp[order] = adj_sorted
    out[mask] = tmp
    return out

def bootstrap_mean_ci(diff, ci=95.0, n_boot=10000, seed=42):
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return np.nan, np.nan
    if len(diff) == 1:
        return float(diff[0]), float(diff[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    a = (100.0 - ci) / 2.0
    lo, hi = np.percentile(boot, [a, 100.0-a])
    return float(lo), float(hi)

def cohen_dz(diff):
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 2:
        return np.nan
    sd = np.std(diff, ddof=1)
    if sd == 0:
        return 0.0 if np.mean(diff) == 0 else np.sign(np.mean(diff)) * np.inf
    return float(np.mean(diff) / sd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("analysis_predicted_vs_tcn"))
    ap.add_argument("--predicted-label", default="Predicted-mode population template")
    ap.add_argument("--tcn-label", default="Dilated TCN")
    ap.add_argument("--subject-col", default="subject")
    ap.add_argument("--joint-col", default="joint_family")
    ap.add_argument("--method-col", default="method")
    ap.add_argument("--mae-col", default="mae_deg")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--ci", type=float, default=95.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    req = {args.subject_col, args.joint_col, args.method_col, args.mae_col}
    miss = req - set(df.columns)
    if miss:
        raise KeyError(f"Missing required columns: {sorted(miss)}")

    df = df.copy()
    df[args.joint_col] = df[args.joint_col].map(canonical_joint)
    df = df[
        df[args.joint_col].isin(JOINT_ORDER)
        & df[args.method_col].isin([args.predicted_label, args.tcn_label])
    ].copy()

    # One value per held-out subject x joint x method.
    df = (
        df.groupby([args.subject_col, args.joint_col, args.method_col], as_index=False)[args.mae_col]
        .mean()
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_dir / "01_subject_joint_method_mae.csv", index=False)

    summary_rows, pair_rows = [], []

    for ji, joint in enumerate(JOINT_ORDER):
        q = df[df[args.joint_col] == joint]
        piv = q.pivot(index=args.subject_col, columns=args.method_col, values=args.mae_col)

        if args.predicted_label not in piv.columns or args.tcn_label not in piv.columns:
            raise RuntimeError(f"{joint}: one or both method labels are missing.")

        piv = piv[[args.predicted_label, args.tcn_label]].dropna()
        pred = piv[args.predicted_label].to_numpy(float)
        tcn = piv[args.tcn_label].to_numpy(float)
        diff = tcn - pred  # positive = template better

        shapiro_p = float(stats.shapiro(diff).pvalue) if len(diff) >= 3 else np.nan

        if np.isfinite(shapiro_p) and shapiro_p >= 0.05:
            res = stats.ttest_rel(tcn, pred, alternative="two-sided")
            test_name = "paired_t"
            stat = float(res.statistic)
            p_raw = float(res.pvalue)
        else:
            if np.allclose(diff, 0):
                test_name, stat, p_raw = "wilcoxon_all_zero", 0.0, 1.0
            else:
                res = stats.wilcoxon(tcn, pred, alternative="two-sided", zero_method="wilcox")
                test_name = "wilcoxon"
                stat = float(res.statistic)
                p_raw = float(res.pvalue)

        ci_lo, ci_hi = bootstrap_mean_ci(
            diff, ci=args.ci, n_boot=args.bootstrap, seed=args.seed + ji
        )

        mean_pred = float(np.mean(pred))
        sd_pred = float(np.std(pred, ddof=1))
        mean_tcn = float(np.mean(tcn))
        sd_tcn = float(np.std(tcn, ddof=1))
        mean_diff = float(np.mean(diff))

        summary_rows.append({
            "joint_family": joint,
            "n_subjects_paired": len(diff),
            "predicted_mode_mae_mean_deg": mean_pred,
            "predicted_mode_mae_sd_deg": sd_pred,
            "dilated_tcn_mae_mean_deg": mean_tcn,
            "dilated_tcn_mae_sd_deg": sd_tcn,
            "mean_difference_tcn_minus_predicted_deg": mean_diff,
            "relative_mae_reduction_vs_tcn_percent": 100.0 * mean_diff / mean_tcn,
            "bootstrap_ci_low_deg": ci_lo,
            "bootstrap_ci_high_deg": ci_hi,
            "cohen_dz": cohen_dz(diff),
            "shapiro_p_paired_difference": shapiro_p,
            "test": test_name,
            "statistic": stat,
            "p_raw": p_raw,
        })

        for subj, row in piv.iterrows():
            pair_rows.append({
                "subject": subj,
                "joint_family": joint,
                "predicted_mode_mae_deg": float(row[args.predicted_label]),
                "dilated_tcn_mae_deg": float(row[args.tcn_label]),
                "difference_tcn_minus_predicted_deg": float(
                    row[args.tcn_label] - row[args.predicted_label]
                ),
            })

    summary = pd.DataFrame(summary_rows)
    summary["p_holm_across_joints"] = holm_adjust(summary["p_raw"].to_numpy(float))
    summary["significant_holm_0.05"] = summary["p_holm_across_joints"] < 0.05

    pairs = pd.DataFrame(pair_rows)

    summary.to_csv(
        args.output_dir / "02_predicted_mode_vs_dilated_tcn_paired_summary.csv",
        index=False
    )
    pairs.to_csv(
        args.output_dir / "03_predicted_mode_vs_dilated_tcn_subject_pairs.csv",
        index=False
    )

    lines = [
        "Predicted-mode population template vs Dilated TCN",
        "Difference = Dilated TCN MAE - Predicted-mode MAE; positive favors Predicted-mode.",
        ""
    ]
    for _, r in summary.iterrows():
        ph = r["p_holm_across_joints"]
        ptxt = "Holm-adjusted p < 0.001" if ph < 0.001 else f"Holm-adjusted p = {ph:.4f}"
        lines.append(
            f"{r['joint_family']}: Predicted-mode "
            f"{r['predicted_mode_mae_mean_deg']:.2f} ± {r['predicted_mode_mae_sd_deg']:.2f}°, "
            f"Dilated TCN {r['dilated_tcn_mae_mean_deg']:.2f} ± {r['dilated_tcn_mae_sd_deg']:.2f}°; "
            f"difference {r['mean_difference_tcn_minus_predicted_deg']:+.2f}° "
            f"(95% bootstrap CI {r['bootstrap_ci_low_deg']:+.2f} to {r['bootstrap_ci_high_deg']:+.2f}°), "
            f"{r['test']}, {ptxt}, Cohen dz = {r['cohen_dz']:+.2f}."
        )

    (args.output_dir / "04_manuscript_report.txt").write_text("\n".join(lines), encoding="utf-8")

    print(summary.to_string(index=False))
    print("\nOutputs written to:", args.output_dir)

if __name__ == "__main__":
    main()
