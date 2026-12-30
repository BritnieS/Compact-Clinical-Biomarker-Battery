"""Group-level robustness analysis of the ACC response to selfpain - selfnopain."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nilearn import datasets
from scipy import stats

from first_level_glm import (
    CONTRAST,
    ONSET_SHIFT,
    ROI_NAME,
    ROOT,
    SELF_RUN,
    fit_contrast,
    load_or_fit_maps,
    roi_mean,
)

SKIP = {"058"}  # missing run-01 confounds and selfpainrest timing file
OUT_CSV = Path("acc_tstats.csv")
OUT_PNG = Path("acc_robustness_histogram.png")


def robustness(values):
    """Compute group mean, SD, % positive, split-half means, and one-sample t-test vs 0."""
    half = len(values) // 2
    test = stats.ttest_1samp(values, 0)
    return {
        "n": len(values),
        "mean": values.mean(),
        "sd": values.std(ddof=1),
        "n_pos": int((values > 0).sum()),
        "pct_pos": 100.0 * (values > 0).mean(),
        "half": half,
        "first": values.iloc[:half].mean(),
        "last": values.iloc[half:].mean(),
        "t": test.statistic,
        "p": test.pvalue,
        "df": int(test.df),
    }


def subject_maps(sub, shift):
    # Use cached maps for the main -3.75 s shift; refit on the fly for sensitivity shifts
    if shift == ONSET_SHIFT:
        return load_or_fit_maps(sub)
    return fit_contrast(sub, shift=shift)


def plot_histogram(df, shift, out_png):
    """Plot the distribution of subject-level mean ACC t-values with 0 and group-mean lines."""
    t_vals = df["acc_t"]
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    # 0.5-wide bins spanning the min and max subject values
    low = np.floor(t_vals.min() * 2) / 2
    high = np.ceil(t_vals.max() * 2) / 2 + 0.5
    bins = np.arange(low, high, 0.5)

    ax.hist(t_vals, bins=bins, color="#2a78d6", edgecolor="#fcfcfb", linewidth=2)
    ax.axvline(0, color="#52514e", linewidth=1, linestyle=":")
    ax.axvline(t_vals.mean(), color="#0b0b0b", linewidth=1.5)
    ax.annotate(
        f"mean {t_vals.mean():.2f}",
        xy=(t_vals.mean(), ax.get_ylim()[1] * 0.95),
        xytext=(4, 0),
        textcoords="offset points",
        color="#0b0b0b",
        fontsize=9,
    )
    ax.set_title(
        f"ACC mean t, {CONTRAST} (n = {len(t_vals)}, run-{SELF_RUN}, shift {shift:+.2f} s)",
        loc="left",
        fontsize=11,
        color="#0b0b0b",
    )
    ax.set_xlabel("Mean t-stat in anterior cingulate (Harvard-Oxford)", color="#52514e")
    ax.set_ylabel("Subjects", color="#52514e")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c9c8c2")
    ax.spines["bottom"].set_color("#c9c8c2")
    ax.tick_params(colors="#52514e")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shift",
        type=float,
        default=ONSET_SHIFT,
        help="seconds added to event onsets (default: %(default)s)",
    )
    shift = parser.parse_args().shift

    # Save sensitivity runs with a suffix (e.g. acc_tstats_shift-5.csv) so main outputs stay intact
    suffix = "" if shift == ONSET_SHIFT else f"_shift{shift:+g}"
    out_csv = OUT_CSV.with_stem(OUT_CSV.stem + suffix)
    out_png = OUT_PNG.with_stem(OUT_PNG.stem + suffix)

    atlas = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    subjects = sorted(p.name[4:] for p in ROOT.glob("sub-*") if p.is_dir())

    # Extract mean ACC t-stat and raw effect size for each valid subject
    rows = []
    for sub in subjects:
        if sub in SKIP:
            print(f"sub-{sub}: skipped (missing files)")
            continue
        maps = subject_maps(sub, shift)
        acc_t, _ = roi_mean(maps["stat"], atlas, ROI_NAME)
        acc_eff, _ = roi_mean(maps["effect_size"], atlas, ROI_NAME)
        print(f"sub-{sub}: ACC mean t = {acc_t:+.3f}, effect size = {acc_eff:+.3f}", flush=True)
        rows.append({
            "subject": f"sub-{sub}",
            "acc_t": acc_t,
            "acc_effect_size": acc_eff,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    # Group robustness metrics on t-stats and sensitivity check on raw beta effect sizes
    r = robustness(df["acc_t"])
    effect = stats.ttest_1samp(df["acc_effect_size"], 0)
    first_ids = f"{df['subject'].iloc[0]}-{df['subject'].iloc[r['half'] - 1]}"
    last_ids = f"{df['subject'].iloc[r['half']]}-{df['subject'].iloc[-1]}"

    summary = pd.DataFrame({
        "Metric": [
            "Subjects",
            "Mean ACC t",
            "SD",
            "% subjects t > 0",
            f"Split-half mean: first {r['half']} ({first_ids})",
            f"Split-half mean: last {r['n'] - r['half']} ({last_ids})",
            f"One-sample t({r['df']}), mean t vs 0",
            "p (two-sided)",
            f"One-sample t({int(effect.df)}), effect size vs 0",
            "p (two-sided), effect size",
        ],
        "Value": [
            r["n"],
            r["mean"],
            r["sd"],
            r["pct_pos"],
            r["first"],
            r["last"],
            r["t"],
            r["p"],
            effect.statistic,
            effect.pvalue,
        ],
    })

    print(f"\nACC robustness: {CONTRAST}, Self run-{SELF_RUN}, shift {shift:+.2f} s")
    print(summary.to_string(index=False, float_format="%.4f"))

    plot_histogram(df, shift, out_png)
    print(f"\nSaved CSV: {out_csv.resolve()}")
    print(f"Saved plot: {out_png.resolve()}")


if __name__ == "__main__":
    main()
