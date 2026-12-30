"""Compare ACC results across onset shifts (0, -3.75, -5 s) and brain masks."""
from pathlib import Path
import numpy as np
import pandas as pd
from nilearn import datasets, image
from nilearn.glm.first_level import FirstLevelModel
from scipy import stats

from first_level_glm import CONTRAST, ROI_NAME, T_R, load_run_files, model_events, roi_mean
from group_analysis import OUT_CSV, robustness

FIG_DIR = Path("figures")
SHIFT_FILES = {
    0.0: "acc_tstats_shift+0.csv",
    -3.75: OUT_CSV,
    -5.0: "acc_tstats_shift-5.csv",
}
AUTO_MASK_FAILED = ("001", "005", "197")


def metrics(df):
    """Collect group ACC metrics (t-stats and raw effect sizes) for one CSV table."""
    r = robustness(df["acc_t"])
    effect = stats.ttest_1samp(df["acc_effect_size"], 0)
    return {
        "n": r["n"],
        "mean_acc_t": r["mean"],
        "sd": r["sd"],
        "n_positive": r["n_pos"],
        "pct_positive": r["pct_pos"],
        "split_first": r["first"],
        "split_last": r["last"],
        "t": r["t"],
        "p": r["p"],
        "effect_t": effect.statistic,
        "effect_p": effect.pvalue,
    }


def shift_table():
    """Aggregate group ACC metrics across the 0 s, -3.75 s, and -5 s onset-shift CSVs."""
    rows = []
    for shift, path in SHIFT_FILES.items():
        df = pd.read_csv(path)
        row = {"shift_s": shift}
        row.update(metrics(df))
        rows.append(row)
    return pd.DataFrame(rows)


def auto_mask_values(atlas):
    """Refit the three subjects where Nilearn's default EPI mask dropped midline ACC voxels."""
    acc_idx = list(atlas.labels).index(ROI_NAME)
    rows = []
    for sub in AUTO_MASK_FAILED:
        img, confounds = load_run_files(sub, "01")
        # Omit mask_img so Nilearn uses its default automatic EPI mask
        model = FirstLevelModel(
            t_r=T_R,
            hrf_model="glover",
            smoothing_fwhm=6.0,
            signal_scaling=False,
        )
        model.fit(img, events=model_events(sub), confounds=confounds)
        maps = model.compute_contrast(CONTRAST, output_type="all")

        # Count how many of the 758 ACC voxels survived inside the automatic mask
        resampled_atlas = image.resample_to_img(
            atlas.maps,
            maps["stat"],
            interpolation="nearest",
            force_resample=True,
            copy_header=True,
        )
        acc_voxels = np.asarray(resampled_atlas.dataobj) == acc_idx
        mask_data = np.asarray(model.masker_.mask_img_.dataobj)
        kept = int(mask_data[acc_voxels].sum())

        acc_t, _ = roi_mean(maps["stat"], atlas, ROI_NAME)
        acc_eff, _ = roi_mean(maps["effect_size"], atlas, ROI_NAME)
        rows.append({
            "subject": f"sub-{sub}",
            "acc_voxels_kept": kept,
            "acc_t": acc_t,
            "acc_effect_size": acc_eff,
        })
    return pd.DataFrame(rows)


def mask_table(atlas):
    """Compare group ACC stats under the common MNI mask vs. automatic EPI masks."""
    common = pd.read_csv(OUT_CSV).set_index("subject")
    failed = auto_mask_values(atlas).set_index("subject")

    # Only the three failed subjects changed between masks; substitute their automatic-mask rows
    automatic = common.copy()
    automatic.loc[failed.index, ["acc_t", "acc_effect_size"]] = failed[["acc_t", "acc_effect_size"]]

    subject_rows = failed.rename(columns={"acc_t": "acc_t_automatic"})
    subject_rows["acc_t_common"] = common.loc[failed.index, "acc_t"]
    print(subject_rows.to_string(float_format="%.3f"))

    common_row = {"mask": "common"}
    common_row.update(metrics(common))
    auto_row = {"mask": "automatic"}
    auto_row.update(metrics(automatic))
    return pd.DataFrame([common_row, auto_row])


def main():
    FIG_DIR.mkdir(exist_ok=True)
    shifts = shift_table()
    shifts.to_csv(FIG_DIR / "shift_sensitivity.csv", index=False)
    print(shifts.T.to_string(float_format="%.4f"))

    atlas = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    masks = mask_table(atlas)
    masks.to_csv(FIG_DIR / "mask_comparison.csv", index=False)
    print(masks.set_index("mask").T.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
