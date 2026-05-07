"""
coupling_analysis.py
====================
Pearson r coupling analysis for PIMS, PIBS, PIES metrics.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# Helper functions
# ============================================================

def format_p_value(p):
    """
    Format p-values for paper-quality output.
    Avoid showing p = 0.0.
    """
    if pd.isna(p):
        return "NA"
    if p < 1e-6:
        return "<1e-6"
    return f"{p:.2e}"


def pearson_with_ci(x, y, alpha=0.05):
    """
    Compute Pearson r, p-value, and 95% CI via Fisher z-transform.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]
    y = y[mask]
    n = len(x)

    if n < 4:
        return {
            "r": float("nan"),
            "p": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n": n,
        }

    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return {
            "r": float("nan"),
            "p": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n": n,
        }

    r, p = stats.pearsonr(x, y)

    r_for_ci = np.clip(r, -0.999999, 0.999999)
    z = np.arctanh(r_for_ci)
    se = 1.0 / np.sqrt(n - 3)
    z_crit = stats.norm.ppf(1 - alpha / 2)

    ci_low = float(np.tanh(z - z_crit * se))
    ci_high = float(np.tanh(z + z_crit * se))

    return {
        "r": float(r),
        "p": float(p),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n": int(n),
    }


def interpret_r(r):
    """
    Correlation strength label.
    """
    if pd.isna(r):
        return "N/A"

    a = abs(float(r))

    if a >= 0.70:
        return "strong"
    if a >= 0.30:
        return "moderate"
    if a >= 0.10:
        return "weak"
    return "negligible"


def p_to_sig(p):
    """
    Convert p-value to significance stars.
    """
    if pd.isna(p):
        return "NA"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def infer_prompt_family(model_name):
    """
    Infer prompt family from model_variant name.

    oracle:
        default pretrained / full stability / ablation runs

    noisy:
        model names containing 'noisy'

    all_prompts:
        model names containing 'all'
    """
    name = str(model_name).lower()

    if "noisy" in name:
        return "noisy"
    if "all" in name:
        return "all_prompts"
    return "oracle"


# ============================================================
# Main analysis
# ============================================================

def run_coupling_analysis(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = []

    for csv_path in args.csv_files:
        p = Path(csv_path)

        if not p.exists():
            print(f"WARNING: file not found -> {p}")
            continue

        df_one = pd.read_csv(p)
        print(f"Loaded {len(df_one)} rows from {p.name}")
        dfs.append(df_one)

    if not dfs:
        raise FileNotFoundError("No valid CSV files found.")

    df = pd.concat(dfs, ignore_index=True)

    print(f"\nTotal rows: {len(df)}")

    if "dataset" in df.columns:
        print(f"Datasets  : {df['dataset'].dropna().unique().tolist()}")

    if "model_variant" in df.columns:
        print(f"Models    : {df['model_variant'].dropna().unique().tolist()}")

    if "prompt_i" in df.columns and "prompt_j" in df.columns:
        prompt_pairs = (
            df[["prompt_i", "prompt_j"]]
            .astype(str)
            .apply(tuple, axis=1)
            .unique()
            .tolist()
        )
        print(f"Prompts   : {prompt_pairs}")

    required = [
        "pims_ij",
        "pibs_ij",
        "pies_ij",
        "model_variant",
        "prompt_i",
        "prompt_j",
    ]

    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"Missing column: {col}. "
                f"Make sure you are using case_metrics CSVs, not summary CSVs."
            )

    if "dataset" not in df.columns:
        df["dataset"] = "unknown"

    numeric_cols = ["pims_ij", "pibs_ij", "pies_ij"]

    optional_numeric_cols = [
        "dice_i",
        "dice_j",
        "nsd_i",
        "nsd_j",
    ]

    for col in numeric_cols + optional_numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["prompt_family"] = df["model_variant"].apply(infer_prompt_family)
    print(f"Prompt families: {df['prompt_family'].dropna().unique().tolist()}")

    df["prompt_pair"] = (
        df["prompt_i"].astype(str) + "_vs_" + df["prompt_j"].astype(str)
    )

    pairs = [
        ("pims_ij", "pibs_ij", "PIMS-PIBS"),
        ("pims_ij", "pies_ij", "PIMS-PIES"),
        ("pibs_ij", "pies_ij", "PIBS-PIES"),
    ]

    # ============================================================
    # 1. Overall coupling
    # ============================================================

    overall_rows = []

    print("\nOverall PIMS/PIBS/PIES coupling:")

    for col_a, col_b, label in pairs:
        res = pearson_with_ci(df[col_a], df[col_b])

        overall_rows.append({
            "pair": label,
            "dataset": args.dataset,
            "model": "all",
            "r": round(res["r"], 4) if not pd.isna(res["r"]) else np.nan,
            "p": res["p"],
            "p_formatted": format_p_value(res["p"]),
            "ci_low": round(res["ci_low"], 4) if not pd.isna(res["ci_low"]) else np.nan,
            "ci_high": round(res["ci_high"], 4) if not pd.isna(res["ci_high"]) else np.nan,
            "n": res["n"],
            "strength": interpret_r(res["r"]),
            "significant": bool(res["p"] < 0.05) if not pd.isna(res["p"]) else False,
            "note": "metric-metric coupling",
        })

        print(
            f"  {label}: r={res['r']:.4f}  "
            f"p={format_p_value(res['p'])}  "
            f"CI=[{res['ci_low']:.4f}, {res['ci_high']:.4f}]  "
            f"n={res['n']} -> {interpret_r(res['r'])}"
        )

    # ============================================================
    # 2. Coupling per model variant
    # ============================================================

    model_rows = []

    for model, grp in df.groupby("model_variant", dropna=False):
        dataset_label = (
            "mixed"
            if grp["dataset"].nunique(dropna=True) > 1
            else str(grp["dataset"].iloc[0])
        )

        family_label = infer_prompt_family(model)

        for col_a, col_b, label in pairs:
            res = pearson_with_ci(grp[col_a], grp[col_b])

            model_rows.append({
                "pair": label,
                "model": model,
                "dataset": dataset_label,
                "prompt_family": family_label,
                "r": round(res["r"], 4) if not pd.isna(res["r"]) else np.nan,
                "p": res["p"],
                "p_formatted": format_p_value(res["p"]),
                "ci_low": round(res["ci_low"], 4) if not pd.isna(res["ci_low"]) else np.nan,
                "ci_high": round(res["ci_high"], 4) if not pd.isna(res["ci_high"]) else np.nan,
                "n": res["n"],
                "strength": interpret_r(res["r"]),
                "significant": bool(res["p"] < 0.05) if not pd.isna(res["p"]) else False,
            })

    # ============================================================
    # 3. Coupling per prompt pair
    # ============================================================

    prompt_rows = []

    for pp, grp in df.groupby("prompt_pair", dropna=False):
        for col_a, col_b, label in pairs:
            res = pearson_with_ci(grp[col_a], grp[col_b])

            prompt_rows.append({
                "pair": label,
                "prompt_pair": pp,
                "r": round(res["r"], 4) if not pd.isna(res["r"]) else np.nan,
                "p": res["p"],
                "p_formatted": format_p_value(res["p"]),
                "ci_low": round(res["ci_low"], 4) if not pd.isna(res["ci_low"]) else np.nan,
                "ci_high": round(res["ci_high"], 4) if not pd.isna(res["ci_high"]) else np.nan,
                "n": res["n"],
                "strength": interpret_r(res["r"]),
                "significant": bool(res["p"] < 0.05) if not pd.isna(res["p"]) else False,
            })

    # ============================================================
    # 3b. Coupling per prompt family
    # ============================================================

    family_rows = []

    for family, grp in df.groupby("prompt_family", dropna=False):
        for col_a, col_b, label in pairs:
            res = pearson_with_ci(grp[col_a], grp[col_b])

            family_rows.append({
                "pair": label,
                "prompt_family": family,
                "r": round(res["r"], 4) if not pd.isna(res["r"]) else np.nan,
                "p": res["p"],
                "p_formatted": format_p_value(res["p"]),
                "ci_low": round(res["ci_low"], 4) if not pd.isna(res["ci_low"]) else np.nan,
                "ci_high": round(res["ci_high"], 4) if not pd.isna(res["ci_high"]) else np.nan,
                "n": res["n"],
                "strength": interpret_r(res["r"]),
                "significant": bool(res["p"] < 0.05) if not pd.isna(res["p"]) else False,
            })

    # ============================================================
    # 4. Stability metrics vs Dice / NSD
    # ============================================================

    quality_rows = []

    if "dice_i" in df.columns and "dice_j" in df.columns:
        df["mean_dice_row"] = df[["dice_i", "dice_j"]].mean(axis=1)

        print("\nStability metrics vs Dice:")

        for stability_col in ["pims_ij", "pibs_ij", "pies_ij"]:
            label = f"{stability_col.replace('_ij', '').upper()}-Dice"
            res = pearson_with_ci(df[stability_col], df["mean_dice_row"])

            quality_rows.append({
                "pair": label,
                "dataset": args.dataset,
                "model": "all",
                "r": round(res["r"], 4) if not pd.isna(res["r"]) else np.nan,
                "p": res["p"],
                "p_formatted": format_p_value(res["p"]),
                "ci_low": round(res["ci_low"], 4) if not pd.isna(res["ci_low"]) else np.nan,
                "ci_high": round(res["ci_high"], 4) if not pd.isna(res["ci_high"]) else np.nan,
                "n": res["n"],
                "strength": interpret_r(res["r"]),
                "significant": bool(res["p"] < 0.05) if not pd.isna(res["p"]) else False,
                "note": "negative r expected: high instability -> low Dice",
            })

            print(
                f"  {label}: r={res['r']:.4f}  "
                f"p={format_p_value(res['p'])}  "
                f"n={res['n']} -> {interpret_r(res['r'])}"
            )

    if "nsd_i" in df.columns and "nsd_j" in df.columns:
        df["mean_nsd_row"] = df[["nsd_i", "nsd_j"]].mean(axis=1)

        print("\nStability metrics vs NSD:")

        for stability_col in ["pims_ij", "pibs_ij", "pies_ij"]:
            label = f"{stability_col.replace('_ij', '').upper()}-NSD"
            res = pearson_with_ci(df[stability_col], df["mean_nsd_row"])

            quality_rows.append({
                "pair": label,
                "dataset": args.dataset,
                "model": "all",
                "r": round(res["r"], 4) if not pd.isna(res["r"]) else np.nan,
                "p": res["p"],
                "p_formatted": format_p_value(res["p"]),
                "ci_low": round(res["ci_low"], 4) if not pd.isna(res["ci_low"]) else np.nan,
                "ci_high": round(res["ci_high"], 4) if not pd.isna(res["ci_high"]) else np.nan,
                "n": res["n"],
                "strength": interpret_r(res["r"]),
                "significant": bool(res["p"] < 0.05) if not pd.isna(res["p"]) else False,
                "note": "negative r expected: high instability -> low NSD",
            })

            print(
                f"  {label}: r={res['r']:.4f}  "
                f"p={format_p_value(res['p'])}  "
                f"n={res['n']} -> {interpret_r(res['r'])}"
            )

    # ============================================================
    # Save CSVs
    # ============================================================

    overall_df = pd.DataFrame(overall_rows + quality_rows)
    model_df = pd.DataFrame(model_rows)
    prompt_df = pd.DataFrame(prompt_rows)
    family_df = pd.DataFrame(family_rows)

    overall_df.to_csv(out_dir / "coupling_pearson_r.csv", index=False)
    model_df.to_csv(out_dir / "coupling_by_model.csv", index=False)
    prompt_df.to_csv(out_dir / "coupling_by_promptpair.csv", index=False)
    family_df.to_csv(out_dir / "coupling_by_promptfamily.csv", index=False)

    # ============================================================
    # Scatter plot
    # ============================================================

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        scatter_pairs = [
            ("pims_ij", "pibs_ij", "PIMS vs PIBS"),
            ("pims_ij", "pies_ij", "PIMS vs PIES"),
            ("pibs_ij", "pies_ij", "PIBS vs PIES"),
        ]

        families = df["prompt_family"].dropna().unique()

        if len(families) == 0:
            families = ["unknown"]
            df["prompt_family"] = "unknown"

        colors = plt.cm.Set1(np.linspace(0, 0.8, len(families)))
        color_map = dict(zip(families, colors))

        for ax, (col_a, col_b, title) in zip(axes, scatter_pairs):
            for family in families:
                grp = df[df["prompt_family"] == family]

                ax.scatter(
                    grp[col_a],
                    grp[col_b],
                    alpha=0.35,
                    s=15,
                    color=color_map[family],
                    label=str(family),
                )

            mask = ~(df[col_a].isna() | df[col_b].isna())
            x_clean = df.loc[mask, col_a].values
            y_clean = df.loc[mask, col_b].values

            if len(x_clean) > 3 and np.std(x_clean) > 0 and np.std(y_clean) > 0:
                m, b = np.polyfit(x_clean, y_clean, 1)
                x_line = np.linspace(x_clean.min(), x_clean.max(), 100)
                ax.plot(
                    x_line,
                    m * x_line + b,
                    "k--",
                    linewidth=1.5,
                    alpha=0.7,
                )

            res = pearson_with_ci(df[col_a], df[col_b])

            ax.set_title(
                f"{title}\nr={res['r']:.3f}, p={format_p_value(res['p'])}, n={res['n']}",
                fontsize=11,
            )
            ax.set_xlabel(col_a.replace("_ij", "").upper(), fontsize=10)
            ax.set_ylabel(col_b.replace("_ij", "").upper(), fontsize=10)
            ax.legend(fontsize=7, markerscale=2)
            ax.grid(True, alpha=0.3)

        plt.suptitle(
            f"PIMS-PIBS-PIES Coupling Analysis\n"
            f"Dataset: {args.dataset} | N pairs = {len(df)}",
            fontsize=12,
        )

        plt.tight_layout()

        scatter_path = out_dir / "coupling_scatter.png"
        plt.savefig(str(scatter_path), dpi=150, bbox_inches="tight")
        plt.close()

        print(f"\nSaved scatter: {scatter_path}")

    except Exception as e:
        print(f"Scatter plot failed: {e}")

    # ============================================================
    # Correlation heatmap
    # ============================================================

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cols_for_heatmap = ["pims_ij", "pibs_ij", "pies_ij"]

        if "mean_dice_row" in df.columns:
            cols_for_heatmap.append("mean_dice_row")

        if "mean_nsd_row" in df.columns:
            cols_for_heatmap.append("mean_nsd_row")

        corr_matrix = df[cols_for_heatmap].corr(method="pearson")

        labels = [
            c.replace("_ij", "")
             .replace("mean_", "")
             .replace("_row", "")
             .upper()
            for c in cols_for_heatmap
        ]

        fig, ax = plt.subplots(figsize=(6, 5))

        im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax, label="Pearson r")

        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_yticklabels(labels, fontsize=11)

        for i in range(len(labels)):
            for j in range(len(labels)):
                val = corr_matrix.values[i, j]

                if pd.isna(val):
                    text = "NA"
                    text_color = "black"
                else:
                    text = f"{val:.3f}"
                    text_color = "white" if abs(val) > 0.6 else "black"

                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=text_color,
                )

        ax.set_title(
            f"PIMS-PIBS-PIES Pearson Correlation Matrix\n"
            f"Dataset: {args.dataset} | N = {len(df)}",
            fontsize=11,
        )

        plt.tight_layout()

        heatmap_path = out_dir / "coupling_heatmap.png"
        plt.savefig(str(heatmap_path), dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Saved heatmap: {heatmap_path}")

    except Exception as e:
        print(f"Heatmap failed: {e}")

    # ============================================================
    # Text summary
    # ============================================================

    summary_lines = [
        "=" * 65,
        "PIMS-PIBS-PIES COUPLING ANALYSIS SUMMARY",
        f"Dataset: {args.dataset} | Total pair observations: {len(df)}",
        "=" * 65,
        "",
        "1. OVERALL PAIRWISE PEARSON r (all models, all prompts)",
        "-" * 65,
    ]

    for row in overall_rows:
        sig = p_to_sig(row["p"])

        summary_lines.append(
            f"  {row['pair']:15s}: r={row['r']:+.4f}  "
            f"p={format_p_value(row['p'])}{sig}  "
            f"95%CI=[{row['ci_low']:.4f},{row['ci_high']:.4f}]  "
            f"n={row['n']}  -> {row['strength']}"
        )

    summary_lines += [
        "",
        "2. STABILITY METRICS vs DICE / NSD",
        "-" * 65,
    ]

    if quality_rows:
        for row in quality_rows:
            sig = p_to_sig(row["p"])

            summary_lines.append(
                f"  {row['pair']:15s}: r={row['r']:+.4f}  "
                f"p={format_p_value(row['p'])}{sig}  "
                f"95%CI=[{row['ci_low']:.4f},{row['ci_high']:.4f}]  "
                f"n={row['n']}  -> {row['strength']}"
            )
    else:
        summary_lines.append(
            "  Dice/NSD columns were not available, so metric-quality "
            "correlations were not computed."
        )

    summary_lines += [
        "",
        "3. COUPLING PER MODEL VARIANT",
        "-" * 65,
    ]

    for _, row in model_df.iterrows():
        sig = p_to_sig(row["p"])

        summary_lines.append(
            f"  [{str(row['model']):40s}] {row['pair']:15s}: "
            f"r={row['r']:+.4f}  p={format_p_value(row['p'])}{sig}  n={row['n']}  "
            f"family={row['prompt_family']}"
        )

    summary_lines += [
        "",
        "4. COUPLING PER PROMPT FAMILY",
        "-" * 65,
    ]

    for _, row in family_df.iterrows():
        sig = p_to_sig(row["p"])

        summary_lines.append(
            f"  [{str(row['prompt_family']):15s}] {row['pair']:15s}: "
            f"r={row['r']:+.4f}  p={format_p_value(row['p'])}{sig}  "
            f"n={row['n']}  -> {row['strength']}"
        )

    summary_lines += [
        "",
        "5. INTERPRETATION FOR PAPER",
        "-" * 65,
        "  High positive r between PIMS/PIBS/PIES supports the claim that",
        "  they are correlated projections of a single instability",
        "  functional I(x,f), justifying the unified regularizer.",
        "",
        "  Weak or negligible correlation between instability metrics and",
        "  Dice/NSD suggests that prompt stability captures behavior that is",
        "  not fully explained by conventional accuracy metrics.",
        "",
        "  Per-prompt-family analysis helps separate oracle, noisy, and",
        "  all-prompt settings, avoiding misleading mixed correlations.",
        "=" * 65,
    ]

    summary_text = "\n".join(summary_lines)

    print("\n" + summary_text)

    summary_path = out_dir / "coupling_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\nSaved:")
    print(f"  {out_dir}/coupling_pearson_r.csv")
    print(f"  {out_dir}/coupling_by_model.csv")
    print(f"  {out_dir}/coupling_by_promptpair.csv")
    print(f"  {out_dir}/coupling_by_promptfamily.csv")
    print(f"  {out_dir}/coupling_scatter.png")
    print(f"  {out_dir}/coupling_heatmap.png")
    print(f"  {out_dir}/coupling_summary.txt")

    return overall_df, model_df, prompt_df, family_df


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="PIMS-PIBS-PIES Pearson coupling analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument(
        "--csv_files",
        nargs="+",
        required=True,
        help="One or more case_metrics CSV files.",
    )

    p.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for all coupling analysis files.",
    )

    p.add_argument(
        "--dataset",
        type=str,
        default="pancreatic_tumor",
        help="Dataset label for plot titles and summaries.",
    )

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_coupling_analysis(args)