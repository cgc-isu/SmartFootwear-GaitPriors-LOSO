
#!/usr/bin/env python3
"""
Paired non-inferiority analysis:
Predicted-mode population template vs Dilated TCN

Input:
    06_subject_joint_matched_mae.csv

Required columns:
    subject
    joint_family
    predicted_mode_mae_deg
    dilated_tcn_mae_deg

Difference:
    d = Dilated TCN MAE - Predicted-mode MAE

Positive d favors the Predicted-mode template.

For NI margin Delta:
    H0: mean(d) <= -Delta
    H1: mean(d) >  -Delta

NI is supported if the one-sided 95% lower CI for mean(d) is greater
than -Delta and the one-sided p-value is < alpha.

Default margins:
    0.5, 1.0, 1.5, 2.0 degrees

For each margin, p-values are Holm-adjusted across Hip/Knee/Ankle.

Outputs:
    00_input_diagnostics.txt
    01_subject_joint_noninferiority_input.csv
    02_noninferiority_margin_sensitivity.csv
    03_noninferiority_primary_margin.csv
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
    p.add_argument("--input", type=Path, required=True)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "runs/LOSO_final/"
            "analysis_predicted_mode_vs_dilated_tcn_noninferiority"
        ),
    )
    p.add_argument("--margins", default="0.5,1.0,1.5,2.0")
    p.add_argument("--primary-margin", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strict", action="store_true")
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
    vals = sorted(set(float(x.strip()) for x in text.split(",") if x.strip()))
    if not vals or any(v <= 0 for v in vals):
        raise ValueError("All margins must be positive.")
    return vals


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
    for i, val in enumerate(ranked):
        running = max(running, (m - i) * val)
        adj_sorted[i] = min(running, 1.0)
    tmp = np.empty(m)
    tmp[order] = adj_sorted
    out[mask] = tmp
    return out


def cohen_dz(diff):
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 2:
        return np.nan
    sd = np.std(diff, ddof=1)
    if sd == 0:
        return 0.0 if np.mean(diff) == 0 else np.sign(np.mean(diff)) * np.inf
    return float(np.mean(diff) / sd)


def bootstrap_lower_bound(diff, confidence=0.95, n_boot=10000, seed=42):
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return np.nan
    if len(diff) == 1:
        return float(diff[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    return float(np.percentile(boot_means, 100 * (1 - confidence)))


def bootstrap_ci(diff, confidence=0.95, n_boot=10000, seed=42):
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return np.nan, np.nan
    if len(diff) == 1:
        return float(diff[0]), float(diff[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    a = (100 * (1 - confidence)) / 2
    lo, hi = np.percentile(boot_means, [a, 100 - a])
    return float(lo), float(hi)


def paired_ni(diff, margin, alpha):
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    if n < 2:
        return None

    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se = sd_d / np.sqrt(n)
    dfree = n - 1

    if se == 0:
        lower = mean_d
        p_raw = 0.0 if mean_d > -margin else 1.0
        t_stat = np.inf if mean_d > -margin else -np.inf
    else:
        t_stat = (mean_d + margin) / se
        p_raw = float(stats.t.sf(t_stat, dfree))
        critical = float(stats.t.ppf(1 - alpha, dfree))
        lower = mean_d - critical * se

    noninferior = bool((p_raw < alpha) and (lower > -margin))

    return {
        "n": n,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se,
        "df": dfree,
        "margin": margin,
        "ni_boundary": -margin,
        "t_stat": float(t_stat),
        "p_raw": p_raw,
        "one_sided_lower_ci": float(lower),
        "noninferior_unadjusted": noninferior,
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
            f"Missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    q = df.copy()
    q["subject"] = pd.to_numeric(q["subject"], errors="raise").astype(int)
    q["joint_family"] = q["joint_family"].map(canonical_joint)
    q["predicted_mode_mae_deg"] = pd.to_numeric(
        q["predicted_mode_mae_deg"], errors="coerce"
    )
    q["dilated_tcn_mae_deg"] = pd.to_numeric(
        q["dilated_tcn_mae_deg"], errors="coerce"
    )
    q = q[q["joint_family"].isin(JOINT_ORDER)].copy()

    dup = q.duplicated(["subject", "joint_family"], keep=False)
    if dup.any():
        raise RuntimeError(
            "Duplicate subject x joint rows found; NI requires one paired "
            "summary per held-out subject and joint."
        )

    recomputed = q["dilated_tcn_mae_deg"] - q["predicted_mode_mae_deg"]
    max_discrepancy = np.nan

    if "difference_tcn_minus_predicted_deg" in q.columns:
        supplied = pd.to_numeric(
            q["difference_tcn_minus_predicted_deg"], errors="coerce"
        )
        discrepancy = np.abs(supplied.to_numpy(float) - recomputed.to_numpy(float))
        max_discrepancy = float(np.nanmax(discrepancy))
        if strict and max_discrepancy > 1e-8:
            raise RuntimeError(
                "Existing difference column disagrees with recomputed "
                f"TCN - Predicted difference; max discrepancy={max_discrepancy}."
            )

    q["difference_tcn_minus_predicted_deg"] = recomputed
    return q, max_discrepancy


def run_sensitivity(df, margins, alpha, n_boot, seed):
    blocks = []

    for mi, margin in enumerate(margins):
        rows = []

        for ji, joint in enumerate(JOINT_ORDER):
            q = (
                df[df["joint_family"] == joint]
                .dropna(
                    subset=[
                        "predicted_mode_mae_deg",
                        "dilated_tcn_mae_deg",
                    ]
                )
                .sort_values("subject")
            )

            pred = q["predicted_mode_mae_deg"].to_numpy(float)
            tcn = q["dilated_tcn_mae_deg"].to_numpy(float)
            diff = q["difference_tcn_minus_predicted_deg"].to_numpy(float)

            res = paired_ni(diff, margin, alpha)
            if res is None:
                continue

            boot_lower = bootstrap_lower_bound(
                diff,
                confidence=1 - alpha,
                n_boot=n_boot,
                seed=seed + mi * 100 + ji,
            )
            boot_lo, boot_hi = bootstrap_ci(
                diff,
                confidence=0.95,
                n_boot=n_boot,
                seed=seed + 10000 + mi * 100 + ji,
            )

            rows.append(
                {
                    "margin_deg": margin,
                    "joint_family": joint,
                    "n_subjects": len(q),
                    "predicted_mode_mae_mean_deg": float(np.mean(pred)),
                    "predicted_mode_mae_sd_deg": float(np.std(pred, ddof=1)),
                    "dilated_tcn_mae_mean_deg": float(np.mean(tcn)),
                    "dilated_tcn_mae_sd_deg": float(np.std(tcn, ddof=1)),
                    "mean_difference_tcn_minus_predicted_deg": res["mean_diff"],
                    "sd_paired_difference_deg": res["sd_diff"],
                    "cohen_dz": cohen_dz(diff),
                    "noninferiority_boundary_deg": res["ni_boundary"],
                    "t_stat_noninferiority": res["t_stat"],
                    "p_noninferiority_raw": res["p_raw"],
                    "one_sided_95ci_lower_deg": res["one_sided_lower_ci"],
                    "bootstrap_one_sided_95ci_lower_deg": boot_lower,
                    "bootstrap_two_sided_95ci_low_deg": boot_lo,
                    "bootstrap_two_sided_95ci_high_deg": boot_hi,
                    "noninferior_unadjusted": res["noninferior_unadjusted"],
                }
            )

        block = pd.DataFrame(rows)
        block["p_noninferiority_holm_across_joints"] = holm_adjust(
            block["p_noninferiority_raw"].to_numpy(float)
        )
        block["noninferior_holm_0.05"] = (
            block["p_noninferiority_holm_across_joints"] < alpha
        )
        blocks.append(block)

    return pd.concat(blocks, ignore_index=True)


def fmt_p(p):
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


def manuscript_table(primary):
    rows = []
    for joint in JOINT_ORDER:
        r = primary[primary["joint_family"] == joint].iloc[0]
        rows.append(
            {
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
                "NI margin (deg)": f"{r['margin_deg']:.1f}",
                "NI boundary (deg)": f"{r['noninferiority_boundary_deg']:+.1f}",
                "One-sided 95% lower CI (deg)": (
                    f"{r['one_sided_95ci_lower_deg']:+.2f}"
                ),
                "Raw NI p": fmt_p(r["p_noninferiority_raw"]),
                "Holm NI p": fmt_p(
                    r["p_noninferiority_holm_across_joints"]
                ),
                "Cohen dz": f"{r['cohen_dz']:+.2f}",
                "Non-inferior after Holm": (
                    "Yes" if r["noninferior_holm_0.05"] else "No"
                ),
            }
        )
    return pd.DataFrame(rows)


def make_report(primary, sensitivity, primary_margin, alpha):
    lines = [
        "Exploratory paired non-inferiority analysis: "
        "Predicted-mode population template vs Dilated TCN",
        (
            "Difference = Dilated TCN MAE - Predicted-mode MAE; "
            "positive values favor the Predicted-mode template."
        ),
        f"Primary exploratory technical NI margin: {primary_margin:.1f}°.",
        (
            f"H0: mean difference <= {-primary_margin:.1f}°; "
            f"H1: mean difference > {-primary_margin:.1f}°."
        ),
        (
            f"One-sided alpha={alpha:.3f}; Holm correction applied "
            "across Hip/Knee/Ankle."
        ),
        "",
    ]

    for joint in JOINT_ORDER:
        r = primary[primary["joint_family"] == joint].iloc[0]
        verdict = "supported" if r["noninferior_holm_0.05"] else "not supported"
        lines.append(
            f"{joint}: mean paired difference "
            f"{r['mean_difference_tcn_minus_predicted_deg']:+.2f}°, "
            f"one-sided 95% lower CI "
            f"{r['one_sided_95ci_lower_deg']:+.2f}°, "
            f"NI boundary {r['noninferiority_boundary_deg']:+.2f}°, "
            f"raw p {fmt_p(r['p_noninferiority_raw'])}, "
            f"Holm-adjusted p "
            f"{fmt_p(r['p_noninferiority_holm_across_joints'])}; "
            f"non-inferiority within the {primary_margin:.1f}° "
            f"technical margin was {verdict}."
        )

    lines += ["", "Margin sensitivity:"]

    for margin in sorted(sensitivity["margin_deg"].unique()):
        q = sensitivity[sensitivity["margin_deg"] == margin]
        status = []
        for joint in JOINT_ORDER:
            r = q[q["joint_family"] == joint].iloc[0]
            status.append(
                f"{joint}={'Yes' if r['noninferior_holm_0.05'] else 'No'}"
            )
        lines.append(f"{margin:.1f}° margin: " + ", ".join(status))

    lines += [
        "",
        (
            "Interpretation: establishing non-inferiority means that the "
            "predicted-mode template can be excluded from being more than "
            "the specified margin worse than the Dilated TCN. It does not "
            "establish superiority, equivalence, equality, or clinical "
            "interchangeability."
        ),
    ]

    return "\n".join(lines)


def main():
    args = parse_args()

    if not (0 < args.alpha < 0.5):
        raise ValueError("--alpha must be between 0 and 0.5.")

    margins = parse_margins(args.margins)
    if args.primary_margin not in margins:
        margins = sorted(set(margins + [args.primary_margin]))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, max_discrepancy = load_input(args.input, args.strict)

    df.to_csv(
        args.output_dir / "01_subject_joint_noninferiority_input.csv",
        index=False,
    )

    diagnostics = [
        "PAIRED NON-INFERIORITY INPUT DIAGNOSTICS",
        "=" * 55,
        f"Input: {args.input}",
        f"Primary NI margin: {args.primary_margin:.3f}°",
        f"Margins: {margins}",
        f"Alpha: {args.alpha}",
        f"Bootstrap resamples: {args.bootstrap}",
        (
            "Existing-vs-recomputed difference max discrepancy: "
            f"{max_discrepancy}"
        ),
        "",
    ]

    for joint in JOINT_ORDER:
        q = df[df["joint_family"] == joint]
        subjects = sorted(q["subject"].dropna().astype(int).unique())
        diagnostics.append(f"{joint}: n={len(subjects)}, subjects={subjects}")
        if args.strict and len(subjects) != 20:
            raise RuntimeError(
                f"{joint}: strict mode expected 20 paired subjects, "
                f"found {len(subjects)}."
            )

    sensitivity = run_sensitivity(
        df,
        margins=margins,
        alpha=args.alpha,
        n_boot=args.bootstrap,
        seed=args.seed,
    )

    sensitivity.to_csv(
        args.output_dir / "02_noninferiority_margin_sensitivity.csv",
        index=False,
    )

    primary = sensitivity[
        np.isclose(sensitivity["margin_deg"], args.primary_margin)
    ].copy()

    primary.to_csv(
        args.output_dir / "03_noninferiority_primary_margin.csv",
        index=False,
    )

    table = manuscript_table(primary)
    table.to_csv(
        args.output_dir / "04_manuscript_ready_table.csv",
        index=False,
    )

    report = make_report(
        primary,
        sensitivity,
        args.primary_margin,
        args.alpha,
    )
    (args.output_dir / "05_manuscript_report.txt").write_text(
        report, encoding="utf-8"
    )

    (args.output_dir / "00_input_diagnostics.txt").write_text(
        "\n".join(diagnostics), encoding="utf-8"
    )

    print("=" * 96)
    print("PAIRED NON-INFERIORITY ANALYSIS")
    print("=" * 96)
    print(
        f"Primary exploratory technical NI margin: "
        f"{args.primary_margin:.1f}°"
    )
    print(
        "Difference = Dilated TCN MAE - Predicted-mode MAE; "
        "positive favors Predicted-mode."
    )
    print()

    show_cols = [
        "joint_family",
        "n_subjects",
        "mean_difference_tcn_minus_predicted_deg",
        "noninferiority_boundary_deg",
        "one_sided_95ci_lower_deg",
        "p_noninferiority_raw",
        "p_noninferiority_holm_across_joints",
        "cohen_dz",
        "noninferior_holm_0.05",
    ]
    print(primary[show_cols].to_string(index=False))
    print()
    print(report)
    print()
    print("Outputs:")
    for name in [
        "00_input_diagnostics.txt",
        "01_subject_joint_noninferiority_input.csv",
        "02_noninferiority_margin_sensitivity.csv",
        "03_noninferiority_primary_margin.csv",
        "04_manuscript_ready_table.csv",
        "05_manuscript_report.txt",
    ]:
        print("  ", args.output_dir / name)


if __name__ == "__main__":
    main()
