"""Generate group activation map, exemplar subject plots, peak table, and summary CSV."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize
from nilearn import datasets, image, plotting
from nilearn.glm import threshold_stats_img
from nilearn.glm.second_level import SecondLevelModel
from scipy import stats

from first_level_glm import CONTRAST, ROI_NAME, common_mask, load_or_fit_maps, map_paths, roi_mean
from group_analysis import OUT_CSV, robustness

FIG_DIR = Path("figures")
RUN_CHECK_CSV = FIG_DIR / "self_run_check.csv"
GROUP_MAP = map_paths("group")["z_score"]
SUBJECT_T = 3.0
FDR_Q = 0.05
MIN_CLUSTER_VOXELS = 10
DPI = 300

INK = "#0b0b0b"
MUTED = "#52514e"
ACC_OUTLINE = "#00d26a"
ROLE_LABELS = {
    "strong": "Strong responder",
    "median": "Typical responder (near mean)",
    "inverted": "Inverted/non-responder",
}


def pick_exemplars(df):
    """Select the highest, closest-to-mean, and lowest subjects by mean ACC t."""
    t_series = df.set_index("subject")["acc_t"]
    return {
        "strong": t_series.idxmax(),
        "median": (t_series - t_series.mean()).abs().idxmin(),
        "inverted": t_series.idxmin(),
    }


def load_maps(sub):
    return load_or_fit_maps(sub.replace("sub-", ""))


def threshold_cmap(threshold, vmax):
    """Build a diverging RdBu_r colormap that masks sub-threshold values in light gray."""
    values = np.linspace(-vmax, vmax, 512)
    strength = (np.abs(values) - threshold) / (vmax - threshold)
    positions = 0.5 + np.sign(values) * 0.5 * (0.45 + 0.55 * np.clip(strength, 0, 1))
    colors = plt.get_cmap("RdBu_r")(positions)
    colors[np.abs(values) < threshold] = (0.85, 0.85, 0.85, 1.0)
    return ListedColormap(colors)


def threshold_colorbar(fig, cax, cmap, threshold, vmax, label):
    """Draw a shared colorbar matching the thresholded colormap."""
    mappable = plt.cm.ScalarMappable(norm=Normalize(-vmax, vmax), cmap=cmap)
    bar = fig.colorbar(mappable, cax=cax)
    bar.set_label(label, color=MUTED, fontsize=11)
    bar.set_ticks(sorted({-round(vmax), -threshold, threshold, round(vmax)}))
    bar.ax.tick_params(labelsize=10, colors=MUTED)
    bar.outline.set_visible(False)


def acc_mask(atlas, reference):
    """Resample the Harvard-Oxford ACC ROI onto the functional grid as a boolean mask."""
    resampled = image.resample_to_img(
        atlas.maps,
        reference,
        interpolation="nearest",
        force_resample=True,
        copy_header=True,
    )
    acc_idx = list(atlas.labels).index(ROI_NAME)
    return np.asarray(resampled.dataobj) == acc_idx


def acc_peak(t_map, acc):
    """Find the peak |t| voxel inside the ACC mask and return (signed_t, (x, y, z))."""
    data = t_map.get_fdata()
    masked_abs = np.where(acc, np.abs(data), -np.inf)
    ijk = np.unravel_index(np.argmax(masked_abs), data.shape)
    mni = nib.affines.apply_affine(t_map.affine, ijk)
    return float(data[ijk]), (float(mni[0]), float(mni[1]), float(mni[2]))


def subject_peaks(df, acc, exemplars):
    """Compute per-subject ACC peak t, MNI coordinates, % positive voxels, and |t| > 3 counts."""
    roles = {sub: role for role, sub in exemplars.items()}
    rows = []

    for _, row in df.iterrows():
        sub = row["subject"]
        t_map = load_maps(sub)["stat"]
        t_acc = t_map.get_fdata()[acc]
        peak_t, peak = acc_peak(t_map, acc)
        role_label = ROLE_LABELS.get(roles.get(sub), "")

        rows.append({
            "subject": sub,
            "exemplar": role_label,
            "mean_acc_t": row["acc_t"],
            "peak_t": peak_t,
            "peak_x": peak[0],
            "peak_y": peak[1],
            "peak_z": peak[2],
            "pct_positive_voxels": 100.0 * (t_acc > 0).mean(),
            "voxels_t_above_3": int((t_acc > SUBJECT_T).sum()),
            "voxels_t_below_minus3": int((t_acc < -SUBJECT_T).sum()),
        })

    peaks = pd.DataFrame(rows).sort_values("mean_acc_t", ascending=False).round(2)
    peaks.to_csv(FIG_DIR / "acc_subject_peaks.csv", index=False)
    return peaks


def draw_subject(fig, glass_ax, slice_ax, t_map, acc_img, peak_t, peak, title, title_size, cmap, vmax):
    """Plot a subject's glass brain above ortho slices centered on their ACC peak."""
    plotting.plot_glass_brain(
        t_map,
        threshold=SUBJECT_T,
        vmax=vmax,
        plot_abs=False,
        cmap=cmap,
        symmetric_cbar=True,
        colorbar=False,
        axes=glass_ax,
        figure=fig,
    )
    glass_ax.set_title(title, loc="left", color=INK, fontsize=title_size)

    display = plotting.plot_stat_map(
        t_map,
        threshold=SUBJECT_T,
        vmax=vmax,
        cut_coords=peak,
        display_mode="ortho",
        cmap=cmap,
        symmetric_cbar=True,
        colorbar=False,
        draw_cross=False,
        axes=slice_ax,
        figure=fig,
    )
    display.add_contours(acc_img, levels=[0.5], colors=[ACC_OUTLINE], linewidths=1.5)
    slice_ax.set_title(
        f"ACC peak t = {peak_t:+.2f} at MNI ({peak[0]:.0f}, {peak[1]:.0f}, {peak[2]:.0f})",
        loc="left",
        color=INK,
        fontsize=title_size - 1,
    )


def plot_exemplars(df, exemplars, acc):
    t_lookup = df.set_index("subject")["acc_t"]
    maps = {sub: load_maps(sub)["stat"] for sub in exemplars.values()}
    first_map = next(iter(maps.values()))
    acc_img = image.new_img_like(first_map, acc.astype("uint8"))

    vmax = float(np.ceil(max(np.abs(m.get_fdata()).max() for m in maps.values())))
    cmap = threshold_cmap(SUBJECT_T, vmax)

    # Individual exemplar plots
    for role, sub in exemplars.items():
        fig = plt.figure(figsize=(9, 6.6), facecolor="white")
        grid = fig.add_gridspec(2, 2, width_ratios=[1, 0.02], hspace=0.25, wspace=0.04)
        peak_t, peak = acc_peak(maps[sub], acc)
        title = f"{ROLE_LABELS[role]}: {sub} (mean ACC t = {t_lookup[sub]:+.2f})"

        draw_subject(
            fig,
            fig.add_subplot(grid[0, 0]),
            fig.add_subplot(grid[1, 0]),
            maps[sub],
            acc_img,
            peak_t,
            peak,
            title,
            11,
            cmap,
            vmax,
        )
        threshold_colorbar(fig, fig.add_subplot(grid[:, 1]), cmap, SUBJECT_T, vmax, "t")
        fig.suptitle(
            f"{CONTRAST}, |t| > {SUBJECT_T:.0f}, uncorrected; green outline = ACC ROI",
            x=0.125,
            ha="left",
            color=MUTED,
            fontsize=10,
            y=0.97,
        )
        fig.savefig(FIG_DIR / f"exemplar_{sub}_{role}.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)

    # Side-by-side comparison plot
    fig = plt.figure(figsize=(21, 8), facecolor="white")
    grid = fig.add_gridspec(
        2, 4, width_ratios=[1, 1, 1, 0.015], left=0.01, right=0.96, hspace=0.22, wspace=0.05
    )
    for col, (role, sub) in enumerate(exemplars.items()):
        peak_t, peak = acc_peak(maps[sub], acc)
        title = f"{ROLE_LABELS[role]}: {sub} (mean ACC t = {t_lookup[sub]:+.2f})"
        draw_subject(
            fig,
            fig.add_subplot(grid[0, col]),
            fig.add_subplot(grid[1, col]),
            maps[sub],
            acc_img,
            peak_t,
            peak,
            title,
            14,
            cmap,
            vmax,
        )
    threshold_colorbar(fig, fig.add_subplot(grid[:, 3]), cmap, SUBJECT_T, vmax, "t")
    fig.suptitle(
        f"Same task, different individuals: {CONTRAST}, |t| > {SUBJECT_T:.0f}, uncorrected. "
        "Slices cut through each subject's ACC peak; green outline = ACC ROI",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=15,
        y=0.97,
    )
    fig.savefig(FIG_DIR / "exemplar_subjects_comparison.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fit_group(subjects):
    """Run a one-sample second-level GLM on subject effect-size maps with FDR correction."""
    effects = [load_maps(s)["effect_size"] for s in subjects]
    design = pd.DataFrame({"intercept": np.ones(len(effects))})

    model = SecondLevelModel(mask_img=common_mask(effects[0]), smoothing_fwhm=None)
    model.fit(effects, design_matrix=design)
    z_map = model.compute_contrast("intercept", output_type="z_score")
    nib.save(z_map, GROUP_MAP)

    thresholded, z_thr = threshold_stats_img(
        z_map,
        alpha=FDR_Q,
        height_control="fdr",
        cluster_threshold=MIN_CLUSTER_VOXELS,
        two_sided=True,
    )
    return z_map, thresholded, float(z_thr)


def plot_group(thresholded, z_thr, acc, peak, n):
    """Save the whole-brain FDR-thresholded group glass brain and ACC-centered slice plot."""
    acc_img = image.new_img_like(thresholded, acc.astype("uint8"))
    vmax = float(np.ceil(np.abs(thresholded.get_fdata()).max()))
    cmap = threshold_cmap(z_thr, vmax)

    fig = plt.figure(figsize=(10, 7.4), facecolor="white")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 0.02], hspace=0.3, wspace=0.04)
    glass_ax = fig.add_subplot(grid[0, 0])
    slice_ax = fig.add_subplot(grid[1, 0])

    plotting.plot_glass_brain(
        thresholded,
        threshold=z_thr,
        vmax=vmax,
        plot_abs=False,
        cmap=cmap,
        symmetric_cbar=True,
        colorbar=False,
        axes=glass_ax,
        figure=fig,
    )
    glass_ax.set_title(
        f"Whole brain: {CONTRAST}, n = {n}, FDR q < {FDR_Q} (|z| > {z_thr:.2f}), "
        f"clusters of {MIN_CLUSTER_VOXELS}+ voxels",
        loc="left",
        color=INK,
        fontsize=11,
    )

    display = plotting.plot_stat_map(
        thresholded,
        threshold=z_thr,
        vmax=vmax,
        cut_coords=peak,
        display_mode="ortho",
        cmap=cmap,
        symmetric_cbar=True,
        colorbar=False,
        draw_cross=False,
        axes=slice_ax,
        figure=fig,
    )
    display.add_contours(acc_img, levels=[0.5], colors=[ACC_OUTLINE], linewidths=1.5)
    slice_ax.set_title(
        f"ACC peak at MNI ({peak[0]:.0f}, {peak[1]:.0f}, {peak[2]:.0f}); "
        "green outline = Harvard-Oxford anterior cingulate ROI",
        loc="left",
        color=INK,
        fontsize=11,
    )
    threshold_colorbar(fig, fig.add_subplot(grid[:, 1]), cmap, z_thr, vmax, "z")
    fig.savefig(FIG_DIR / "group_acc_activation.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def n_for_power(d, power=0.80, alpha=0.05):
    """Smallest sample size for a two-sided one-sample t-test to reach target power."""
    for n in range(3, 1000):
        crit = stats.t.ppf(1 - alpha / 2, n - 1)
        if 1 - stats.nct.cdf(crit, n - 1, d * np.sqrt(n)) >= power:
            return n
    raise ValueError(f"Could not reach power {power} for d = {d} with n < 1000")


def save_summary(df, group, atlas):
    """Compute final group/individual metrics, save decision_summary.csv, and print key stats."""
    r = robustness(df["acc_t"])
    d = r["mean"] / r["sd"]
    ci = stats.t.interval(0.95, r["df"], r["mean"], stats.sem(df["acc_t"]))
    effect_test = stats.ttest_1samp(df["acc_effect_size"], 0)

    # Check whether individual ACC t-values track contralateral left S1 reactivity
    s1_vals = []
    for sub in df["subject"]:
        s1_t, _ = roi_mean(load_maps(sub)["stat"], atlas, "Postcentral Gyrus", hemi="left")
        s1_vals.append(s1_t)
    s1 = np.array(s1_vals)
    s1_r = float(np.corrcoef(df["acc_t"], s1)[0, 1])

    # Count subjects exceeding the descriptive |t| > 1.96 benchmark and estimate 80% power N
    n_above = int((df["acc_t"] > stats.norm.ppf(0.975)).sum())
    needed = n_for_power(d)

    rows = [
        ("Subjects (N)", f"{r['n']}"),
        ("Group mean ACC t", f"{r['mean']:.2f}"),
        ("SD across subjects", f"{r['sd']:.2f}"),
        ("Subjects with t > 0", f"{r['n_pos']}/{r['n']} ({r['pct_pos']:.0f}%)"),
        (f"Split-half mean, first {r['half']}", f"{r['first']:.2f}"),
        (f"Split-half mean, last {r['n'] - r['half']}", f"{r['last']:.2f}"),
        (f"One-sample t({r['df']}), mean t vs 0", f"{r['t']:.2f}"),
        ("p (two-sided)", f"{r['p']:.4f}"),
        (f"One-sample t({int(effect_test.df)}), raw effect size vs 0", f"{effect_test.statistic:.2f}"),
        ("p (two-sided), raw effect size", f"{effect_test.pvalue:.3f}"),
    ]
    table = pd.DataFrame(rows, columns=["Measure", "Value"])
    table.to_csv(FIG_DIR / "decision_summary.csv", index=False)

    print("\nGroup and individual summary")
    print(table.to_string(index=False))
    print(f"\n95% CI: [{ci[0]:.2f}, {ci[1]:.2f}], Cohen's d = {d:.2f}, ~{needed} subjects for 80% power")
    print(f"FDR-surviving ACC voxels: {group['acc_vox']}/{group['acc_total']} "
          f"(peak z = {group['peak_z']:.2f} at MNI {tuple(round(c) for c in group['peak'])})")
    print(f"Subjects with mean ACC t > 1.96: {n_above}/{r['n']}")
    print(f"ACC vs left S1 correlation: r = {s1_r:.2f} (mean left S1 t = {s1.mean():.2f})")

    if RUN_CHECK_CSV.exists():
        runs = pd.read_csv(RUN_CHECK_CSV)
        run_test = stats.ttest_rel(runs["s1_run01"], runs["s1_run02"])
        print(f"Left S1 run-01 vs run-02 (n={len(runs)}): t({int(run_test.df)}) = {run_test.statistic:.2f}, p = {run_test.pvalue:.4f}")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(OUT_CSV)
    atlas = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")

    z_map, thresholded, z_thr = fit_group(df["subject"])
    acc = acc_mask(atlas, z_map)

    exemplars = pick_exemplars(df)
    print(f"Exemplars: {exemplars}")
    plot_exemplars(df, exemplars, acc)

    peaks = subject_peaks(df, acc, exemplars)
    print(peaks.to_string(index=False), "\n")

    z = z_map.get_fdata()
    peak_ijk = np.unravel_index(np.argmax(np.where(acc, z, -np.inf)), z.shape)
    peak = tuple(float(c) for c in nib.affines.apply_affine(z_map.affine, peak_ijk))
    plot_group(thresholded, z_thr, acc, peak, len(df))

    surviving = thresholded.get_fdata()
    group = {
        "z_thr": z_thr,
        "acc_vox": int((surviving[acc] > 0).sum()),
        "acc_neg": int((surviving[acc] < 0).sum()),
        "acc_total": int(acc.sum()),
        "peak": peak,
        "peak_z": float(z[peak_ijk]),
    }
    save_summary(df, group, atlas)
    print(f"\nOutputs saved in {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()
