
#!/usr/bin/env python3
"""
Paired TOST equivalence analysis:
Predicted-mode population template vs Dilated TCN
==================================================

Input
-----
06_subject_joint_matched_mae.csv

Required columns:
    subject
    joint_family
    predicted_mode_mae_deg
    dilated_tcn_mae_deg

Optional existing column:
    difference_tcn_minus_predicted_deg

Difference convention
---------------------
    d = Dilated TCN MAE - Predicted-mode template MAE

Therefore:
    d > 0  -> Predicted-mode template has lower MAE
    d < 0  -> Dilated TCN has lower MAE

TOST question
-------------
For an equivalence margin ±Delta:

    H01: mean(d) <= -Delta
    H02: mean(d) >= +Delta

Equivalence is concluded only when BOTH one-sided tests reject at alpha.

For alpha = 0.05, this is equivalent to the 90% two-sided confidence
interval for the paired mean difference lying entirely inside (-Delta, +Delta).

Multiplicity
------------
For each equivalence margin separately, the composite TOST p-value
    p_TOST = max(p_lower, p_upper)
is Holm-adjusted across Hip, Knee, and Ankle.

The margin-sensitivity analysis is exploratory and nested; by default this
script does NOT additionally correct across the different margin values.
Do not select a margin post hoc solely because it becomes significant.

Default margins:
    ±0.5°, ±1.0°, ±1.5°, ±2.0°

Recommended manuscript positioning
----------------------------------
Treat ±1.0° as an exploratory technical equivalence margin unless an
independent clinical/measurement justification for that threshold is available.
The other margins should be reported as sensitivity analyses.

Example
-------
python scripts/tost_predicted_mode_vs_dilated_tcn.py \
  --input runs/LOSO_final/analysis_predicted_mode_vs_dilated_tcn_matched/06_subject_joint_matched_mae.csv \
  --output-dir runs/LOSO_final/analysis_predicted_mode_vs_dilated_tcn_tost

Outputs
-------
00_input_diagnostics.txt
01_subject_joint_tost_input.csv
02_tost_margin_sensitivity.csv
03_tost_primary_margin.csv
04_manuscript_ready_table.csv
05_manuscript_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


JOINT_ORDER = ["Hip", "Knee", "Ankle"]


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="06_subject_joint_matched_mae.csv",
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "runs/LOSO_final/"
            "analysis_predicted_mode_vs_dilated_tcn_tost"
        ),
    )

    p.add_argument(
        "--margins",
        default="0.5,1.0,1.5,2.0",
        help="Comma-separated symmetric equivalence margins in degrees.",
    )

    p.add_argument(
        "--primary-margin",
        type=float,
        default=1.0,
        help="Margin highlighted in the manuscript-ready table. Default 1.0°.",
    )

    p.add_argument(
        "--alpha",
        type=float,
        default=0.05,
    )

    p.add_argument(
        "--bootstrap",
        type=int,
        default=10000,
        help="Subject-level paired bootstrap resamples.",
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
            "Require exactly 20 paired subjects for each of Hip/Knee/Ankle "
            "and require the supplied difference column, when present, to "
            "match recomputation."
        ),
    )

    return p.parse_args()


def canonical_joint(x):
    s = str(x).strip().lower()
    if "hip" in s:
        return "Hip"
    if "knee" in s:
        return "Knee"
    if "ankle" in s:
        return "Ankle"
    return str(x).strip()


def parse_margins(text):
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError("No equivalence margins supplied.")
    if any(v <= 0 for v in vals):
        raise ValueError("All equivalence margins must be > 0.")
    vals = sorted(set(vals))
    return vals


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)

    finite = np.isfinite(p)
    vals = p[finite]
    if len(vals) == 0:
        return out

    order = np.argsort(vals)
    ranked = vals[order]
    m = len(ranked)

    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0

    for i, val in enumerate(ranked):
        adj = (m - i) * val
        running_max = max(running_max, adj)
        adjusted_sorted[i] = min(running_max, 1.0)

    tmp = np.empty(m, dtype=float)
    tmp[order] = adjusted_sorted
    out[finite] = tmp

    return out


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


def bootstrap_mean_ci(diff, confidence, n_boot, seed):
    """
    Percentile paired bootstrap CI for the mean paired difference.
    Resampling unit = held-out subject.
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

    alpha_pct = (100.0 - confidence) / 2.0

    lo, hi = np.percentile(
        means,
        [alpha_pct, 100.0 - alpha_pct],
    )

    return float(lo), float(hi)


def paired_tost(diff, margin, alpha):
    """
    Classic paired t-based TOST for symmetric bounds [-margin, +margin].

    d = TCN MAE - Predicted-mode MAE

    Lower-bound test:
        H0: mu <= -margin
        H1: mu >  -margin

    Upper-bound test:
        H0: mu >= +margin
        H1: mu <  +margin
    """
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]

    n = len(diff)

    if n < 2:
        return {
            "n": n,
            "mean_diff": np.nan,
            "sd_diff": np.nan,
            "se_diff": np.nan,
            "df": np.nan,
            "lower_bound": -margin,
            "upper_bound": margin,
            "t_lower": np.nan,
            "p_lower": np.nan,
            "t_upper": np.nan,
            "p_upper": np.nan,
            "p_tost": np.nan,
            "ci90_low": np.nan,
            "ci90_high": np.nan,
            "equivalent_unadjusted": False,
        }

    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / np.sqrt(n)
    dfree = n - 1

    if se_d == 0:
        inside = (-margin < mean_d < margin)
        return {
            "n": n,
            "mean_diff": mean_d,
            "sd_diff": sd_d,
            "se_diff": se_d,
            "df": dfree,
            "lower_bound": -margin,
            "upper_bound": margin,
            "t_lower": np.inf if mean_d > -margin else -np.inf,
            "p_lower": 0.0 if mean_d > -margin else 1.0,
            "t_upper": -np.inf if mean_d < margin else np.inf,
            "p_upper": 0.0 if mean_d < margin else 1.0,
            "p_tost": 0.0 if inside else 1.0,
            "ci90_low": mean_d,
            "ci90_high": mean_d,
            "equivalent_unadjusted": bool(inside),
        }

    # Lower one-sided test: mu > -margin
    t_lower = (mean_d + margin) / se_d
    p_lower = float(stats.t.sf(t_lower, dfree))

    # Upper one-sided test: mu < +margin
    t_upper = (mean_d - margin) / se_d
    p_upper = float(stats.t.cdf(t_upper, dfree))

    p_tost = max(p_lower, p_upper)

    # alpha=0.05 TOST corresponds to a 90% CI.
    ci_conf = 1.0 - 2.0 * alpha
    critical = float(
        stats.t.ppf(
            1.0 - alpha,
            dfree,
        )
    )
    ci_low = mean_d - critical * se_d
    ci_high = mean_d + critical * se_d

    equivalent = (
        p_lower < alpha
        and p_upper < alpha
    )

    # Defensive numerical equivalence check.
    inside_ci = (
        ci_low > -margin
        and ci_high < margin
    )

    if equivalent != inside_ci:
        raise RuntimeError(
            "TOST and CI inclusion checks disagree; inspect numerical precision."
        )

    return {
        "n": n,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "df": dfree,
        "lower_bound": -margin,
        "upper_bound": margin,
        "t_lower": float(t_lower),
        "p_lower": p_lower,
        "t_upper": float(t_upper),
        "p_upper": p_upper,
        "p_tost": p_tost,
        "ci90_low": float(ci_low),
        "ci90_high": float(ci_high),
        "equivalent_unadjusted": bool(equivalent),
        "ci_confidence_percent": 100.0 * ci_conf,
    }


def load_input(path, strict):
    df = pd.read_csv(path)

    required = [
        "subject",
        "joint_family",
        "predicted_mode_mae_deg",
        "dilated_tcn_mae_deg",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"Input missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    q = df.copy()

    q["subject"] = pd.to_numeric(
        q["subject"],
        errors="raise",
    ).astype(int)

    q["joint_family"] = q["joint_family"].map(
        canonical_joint
    )

    for c in [
        "predicted_mode_mae_deg",
        "dilated_tcn_mae_deg",
    ]:
        q[c] = pd.to_numeric(
            q[c],
            errors="coerce",
        )

    q = q[
        q["joint_family"].isin(JOINT_ORDER)
    ].copy()

    # Each held-out subject must occur once per joint.
    dup = q.duplicated(
        ["subject", "joint_family"],
        keep=False,
    )

    if dup.any():
        bad = q.loc[
            dup,
            [
                "subject",
                "joint_family",
                "predicted_mode_mae_deg",
                "dilated_tcn_mae_deg",
            ],
        ].sort_values(
            ["joint_family", "subject"]
        )

        raise RuntimeError(
            "Duplicate subject x joint rows found. TOST requires exactly one "
            "paired summary per held-out subject and joint.\n"
            f"{bad.head(30).to_string(index=False)}"
        )

    q["difference_tcn_minus_predicted_deg_recomputed"] = (
        q["dilated_tcn_mae_deg"]
        - q["predicted_mode_mae_deg"]
    )

    if "difference_tcn_minus_predicted_deg" in q.columns:
        old = pd.to_numeric(
            q["difference_tcn_minus_predicted_deg"],
            errors="coerce",
        )

        discrepancy = np.abs(
            old.to_numpy(float)
            - q[
                "difference_tcn_minus_predicted_deg_recomputed"
            ].to_numpy(float)
        )

        max_discrepancy = float(
            np.nanmax(discrepancy)
        )

        if strict and max_discrepancy > 1e-8:
            raise RuntimeError(
                "Existing difference column does not match recomputed "
                f"TCN - Predicted difference; max discrepancy={max_discrepancy}."
            )
    else:
        max_discrepancy = np.nan

    q["difference_tcn_minus_predicted_deg"] = (
        q["difference_tcn_minus_predicted_deg_recomputed"]
    )

    return q, max_discrepancy


def run_all_margins(
    df,
    margins,
    alpha,
    n_boot,
    seed,
):
    rows = []

    for mi, margin in enumerate(margins):
        margin_rows = []

        for ji, joint in enumerate(JOINT_ORDER):
            q = (
                df[
                    df["joint_family"] == joint
                ]
                .dropna(
                    subset=[
                        "predicted_mode_mae_deg",
                        "dilated_tcn_mae_deg",
                    ]
                )
                .sort_values("subject")
            )

            pred = q[
                "predicted_mode_mae_deg"
            ].to_numpy(float)

            tcn = q[
                "dilated_tcn_mae_deg"
            ].to_numpy(float)

            diff = (
                q[
                    "difference_tcn_minus_predicted_deg"
                ].to_numpy(float)
            )

            res = paired_tost(
                diff,
                margin=margin,
                alpha=alpha,
            )

            # 90% paired bootstrap CI is supplied as a robustness descriptor.
            # Classic TOST inference remains t-based.
            boot90_low, boot90_high = bootstrap_mean_ci(
                diff,
                confidence=100.0 * (1.0 - 2.0 * alpha),
                n_boot=n_boot,
                seed=seed + mi * 100 + ji,
            )

            # Also retain conventional 95% paired bootstrap CI.
            boot95_low, boot95_high = bootstrap_mean_ci(
                diff,
                confidence=95.0,
                n_boot=n_boot,
                seed=seed + 10000 + mi * 100 + ji,
            )

            row = {
                "margin_deg": margin,
                "joint_family": joint,
                "n_subjects": len(q),
                "predicted_mode_mae_mean_deg": float(
                    np.mean(pred)
                ),
                "predicted_mode_mae_sd_deg": float(
                    np.std(pred, ddof=1)
                ),
                "dilated_tcn_mae_mean_deg": float(
                    np.mean(tcn)
                ),
                "dilated_tcn_mae_sd_deg": float(
                    np.std(tcn, ddof=1)
                ),
                "mean_difference_tcn_minus_predicted_deg":
                    res["mean_diff"],
                "sd_paired_difference_deg":
                    res["sd_diff"],
                "cohen_dz": cohen_dz(diff),
                "equivalence_lower_bound_deg":
                    -margin,
                "equivalence_upper_bound_deg":
                    margin,
                "t_lower": res["t_lower"],
                "p_lower": res["p_lower"],
                "t_upper": res["t_upper"],
                "p_upper": res["p_upper"],
                "p_tost_raw": res["p_tost"],
                "t_based_90ci_low_deg":
                    res["ci90_low"],
                "t_based_90ci_high_deg":
                    res["ci90_high"],
                "bootstrap_90ci_low_deg":
                    boot90_low,
                "bootstrap_90ci_high_deg":
                    boot90_high,
                "bootstrap_95ci_low_deg":
                    boot95_low,
                "bootstrap_95ci_high_deg":
                    boot95_high,
                "equivalent_unadjusted":
                    res["equivalent_unadjusted"],
            }

            margin_rows.append(row)

        temp = pd.DataFrame(margin_rows)

        # Multiplicity correction across the three joints within this margin.
        temp["p_tost_holm_across_joints"] = holm_adjust(
            temp["p_tost_raw"].to_numpy(float)
        )

        temp["equivalent_holm_0.05"] = (
            temp["p_tost_holm_across_joints"]
            < alpha
        )

        rows.append(temp)

    return pd.concat(rows, ignore_index=True)


def manuscript_table(primary):
    rows = []

    for joint in JOINT_ORDER:
        r = primary[
            primary["joint_family"] == joint
        ].iloc[0]

        rows.append({
            "Joint": joint,
            "Predicted-mode MAE (deg)": (
                f"{r['predicted_mode_mae_mean_deg']:.2f} ± "
                f"{r['predicted_mode_mae_sd_deg']:.2f}"
            ),
            "Dilated TCN MAE (deg)": (
                f"{r['dilated_tcn_mae_mean_deg']:.2f} ± "
                f"{r['dilated_tcn_mae_sd_deg']:.2f}"
            ),
            "TCN - Predicted (deg)": (
                f"{r['mean_difference_tcn_minus_predicted_deg']:+.2f}"
            ),
            "Equivalence bounds (deg)": (
                f"[{-r['margin_deg']:.1f}, +{r['margin_deg']:.1f}]"
            ),
            "90% CI (deg)": (
                f"[{r['t_based_90ci_low_deg']:+.2f}, "
                f"{r['t_based_90ci_high_deg']:+.2f}]"
            ),
            "TOST raw p": (
                "<0.001"
                if r["p_tost_raw"] < 0.001
                else f"{r['p_tost_raw']:.4f}"
            ),
            "TOST Holm p": (
                "<0.001"
                if r["p_tost_holm_across_joints"] < 0.001
                else f"{r['p_tost_holm_across_joints']:.4f}"
            ),
            "Cohen dz": f"{r['cohen_dz']:+.2f}",
            "Equivalent after Holm": (
                "Yes"
                if r["equivalent_holm_0.05"]
                else "No"
            ),
        })

    return pd.DataFrame(rows)


def fmt_p(p):
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    return f"={p:.4f}"


def create_report(
    primary,
    sensitivity,
    primary_margin,
    alpha,
):
    lines = []

    lines.append(
        "Exploratory paired TOST: Predicted-mode population template "
        "vs Dilated TCN"
    )
    lines.append(
        "Difference = Dilated TCN MAE - Predicted-mode MAE; "
        "positive values favor the Predicted-mode template."
    )
    lines.append(
        f"Primary exploratory technical equivalence margin: "
        f"±{primary_margin:.1f}°."
    )
    lines.append(
        f"Equivalence requires both one-sided tests at alpha={alpha:.3f}; "
        f"Holm correction is applied across Hip/Knee/Ankle."
    )
    lines.append("")

    for joint in JOINT_ORDER:
        r = primary[
            primary["joint_family"] == joint
        ].iloc[0]

        verdict = (
            "supported"
            if r["equivalent_holm_0.05"]
            else "not supported"
        )

        lines.append(
            f"{joint}: mean paired difference "
            f"{r['mean_difference_tcn_minus_predicted_deg']:+.2f}°, "
            f"90% t-based CI "
            f"[{r['t_based_90ci_low_deg']:+.2f}, "
            f"{r['t_based_90ci_high_deg']:+.2f}]°, "
            f"TOST raw p {fmt_p(r['p_tost_raw'])}, "
            f"Holm-adjusted p "
            f"{fmt_p(r['p_tost_holm_across_joints'])}; "
            f"equivalence within ±{primary_margin:.1f}° was {verdict}."
        )

    lines.append("")
    lines.append("Margin sensitivity:")
    lines.append(
        "The following reports whether equivalence remained supported after "
        "Holm correction across joints within each margin."
    )

    for margin in sorted(
        sensitivity["margin_deg"].unique()
    ):
        q = sensitivity[
            sensitivity["margin_deg"] == margin
        ]

        statuses = []
        for joint in JOINT_ORDER:
            r = q[q["joint_family"] == joint].iloc[0]
            statuses.append(
                f"{joint}={'Yes' if r['equivalent_holm_0.05'] else 'No'}"
            )

        lines.append(
            f"±{margin:.1f}°: " + ", ".join(statuses)
        )

    lines.append("")
    lines.append(
        "Interpretation rule: failure to establish equivalence does not "
        "demonstrate meaningful nonequivalence. Conversely, equivalence "
        "should be interpreted only relative to the prespecified numerical "
        "margin and should not be called 'clinical equivalence' unless that "
        "margin has an independent clinical justification."
    )

    return "\n".join(lines)


def main():
    args = parse_args()

    if not (0 < args.alpha < 0.5):
        raise ValueError("--alpha must be between 0 and 0.5.")

    margins = parse_margins(args.margins)

    if args.primary_margin not in margins:
        margins = sorted(
            set(margins + [args.primary_margin])
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df, max_diff_discrepancy = load_input(
        args.input,
        strict=args.strict,
    )

    df.to_csv(
        args.output_dir
        / "01_subject_joint_tost_input.csv",
        index=False,
    )

    # Strict subject-count check.
    diagnostics = []
    diagnostics.append(f"Input: {args.input}")
    diagnostics.append(
        f"Primary equivalence margin: ±{args.primary_margin:.3f}°"
    )
    diagnostics.append(
        f"Sensitivity margins: {margins}"
    )
    diagnostics.append(
        f"Alpha: {args.alpha}"
    )
    diagnostics.append(
        f"Existing-vs-recomputed difference max discrepancy: "
        f"{max_diff_discrepancy}"
    )
    diagnostics.append("")

    for joint in JOINT_ORDER:
        q = df[
            df["joint_family"] == joint
        ]
        subjects = sorted(
            q["subject"].dropna().astype(int).unique()
        )

        diagnostics.append(
            f"{joint}: n={len(subjects)}, subjects={subjects}"
        )

        if args.strict and len(subjects) != 20:
            raise RuntimeError(
                f"{joint}: strict mode expected 20 paired subjects, "
                f"found {len(subjects)}."
            )

    sensitivity = run_all_margins(
        df,
        margins=margins,
        alpha=args.alpha,
        n_boot=args.bootstrap,
        seed=args.seed,
    )

    sensitivity.to_csv(
        args.output_dir
        / "02_tost_margin_sensitivity.csv",
        index=False,
    )

    primary = sensitivity[
        np.isclose(
            sensitivity["margin_deg"],
            args.primary_margin,
        )
    ].copy()

    primary.to_csv(
        args.output_dir
        / "03_tost_primary_margin.csv",
        index=False,
    )

    table = manuscript_table(primary)

    table.to_csv(
        args.output_dir
        / "04_manuscript_ready_table.csv",
        index=False,
    )

    report = create_report(
        primary,
        sensitivity,
        primary_margin=args.primary_margin,
        alpha=args.alpha,
    )

    (
        args.output_dir
        / "05_manuscript_report.txt"
    ).write_text(
        report,
        encoding="utf-8",
    )

    (
        args.output_dir
        / "00_input_diagnostics.txt"
    ).write_text(
        "\n".join(diagnostics),
        encoding="utf-8",
    )

    print("=" * 90)
    print("PAIRED TOST EQUIVALENCE ANALYSIS")
    print("=" * 90)
    print(
        f"Primary exploratory equivalence margin: "
        f"±{args.primary_margin:.1f}°"
    )
    print()

    show_cols = [
        "joint_family",
        "n_subjects",
        "mean_difference_tcn_minus_predicted_deg",
        "t_based_90ci_low_deg",
        "t_based_90ci_high_deg",
        "p_lower",
        "p_upper",
        "p_tost_raw",
        "p_tost_holm_across_joints",
        "cohen_dz",
        "equivalent_holm_0.05",
    ]

    print(
        primary[show_cols].to_string(index=False)
    )

    print()
    print(report)

    print()
    print("Outputs:")
    for name in [
        "00_input_diagnostics.txt",
        "01_subject_joint_tost_input.csv",
        "02_tost_margin_sensitivity.csv",
        "03_tost_primary_margin.csv",
        "04_manuscript_ready_table.csv",
        "05_manuscript_report.txt",
    ]:
        print("  ", args.output_dir / name)


if __name__ == "__main__":
    main()
