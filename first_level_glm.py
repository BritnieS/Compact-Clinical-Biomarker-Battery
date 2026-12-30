"""First-level GLM for selfpain - selfnopain using Nilearn."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, image, plotting
from nilearn.glm.first_level import FirstLevelModel

from inspect_timing import condition_from_name, read_timing_txt

SUB = "001"
TASK = "empathy"
ROOT = Path("Dataset")
N_VOLS = 290
T_R = 2.5
SELF_RUN = "01"       # verified via left S1 pain response (fix_first_level.py)
ONSET_SHIFT = -3.75   # calibrated via Heschl's gyrus cue response (fix_first_level.py)
REST = ("selfpainrest", "selfnopainrest")  # kept unmodelled as implicit baseline
CONTRAST = "selfpain - selfnopain"
ROI_NAME = "Cingulate Gyrus, anterior division"
MAPS_DIR = ROOT / "GLM_Results" / "selfpain_vs_selfnopain"
OUT_PNG = Path(f"sub-{SUB}_pain_contrast.png")


def load_events(sub=SUB):
    """Load all Self-run timing files for one subject into a single events DataFrame."""
    regressors = ROOT / f"sub-{sub}" / "regressors"
    frames = []
    for path in sorted(regressors.glob(f"*task-{TASK}_timing-self*.txt")):
        df, _ = read_timing_txt(path)
        df["trial_type"] = condition_from_name(path)
        frames.append(df[["onset", "duration", "trial_type"]])
    events = pd.concat(frames).sort_values("onset").reset_index(drop=True)
    return events


def model_events(sub, shift=ONSET_SHIFT):
    # Leave rest periods unmodelled as implicit baseline, apply onset shift, and drop events < 0 s
    events = load_events(sub)
    events = events[~events["trial_type"].isin(REST)].copy()
    events["onset"] = events["onset"] + shift
    events = events[events["onset"] >= 0]
    return events


def load_run_files(sub, run):
    """Load trimmed BOLD image and confound regressors, verifying both have 290 timepoints."""
    sub_dir = ROOT / f"sub-{sub}"
    bold_name = f"sub-{sub}_task-{TASK}_acq-MNI152NLin2009cAsym_rec-preproc_run-{run}_bold_trimmed.nii.gz"
    bold = sub_dir / "func" / bold_name
    conf = sub_dir / "regressors" / f"sub-{sub}_task-{TASK}_run-{run}_confounds.txt"

    img = nib.load(bold)
    confounds = pd.read_csv(conf, sep=r"\s+", header=None)
    if img.shape[3] != N_VOLS or len(confounds) != N_VOLS:
        raise ValueError(f"Length mismatch: {img.shape[3]} BOLD vols vs {len(confounds)} confound rows (expected {N_VOLS})")

    confounds.columns = [f"conf_{i}" for i in range(confounds.shape[1])]
    return img, confounds


def common_mask(reference_img):
    # Shared MNI152 brain mask avoids EPI mask dropouts seen in sub-001, sub-005, and sub-197
    mask = datasets.load_mni152_brain_mask(resolution=2, threshold=0.2)
    return image.resample_to_img(
        mask,
        reference_img,
        interpolation="nearest",
        force_resample=True,
        copy_header=True,
    )


def fit_model(img, confounds, events):
    # Fit first-level GLM with Glover HRF, 6 mm smoothing, AR(1) noise, and common MNI mask
    model = FirstLevelModel(
        t_r=T_R,
        hrf_model="glover",
        smoothing_fwhm=6.0,
        signal_scaling=False,
        mask_img=common_mask(img),
    )
    model.fit(img, events=events, confounds=confounds)
    return model


def fit_contrast(sub, run=SELF_RUN, shift=ONSET_SHIFT):
    """Fit one run and return t ('stat'), z, and raw effect-size maps for the pain contrast."""
    img, confounds = load_run_files(sub, run)
    events = model_events(sub, shift)
    model = fit_model(img, confounds, events)
    return model.compute_contrast(CONTRAST, output_type="all")


def map_paths(label):
    return {
        "stat": MAPS_DIR / f"{label}_t.nii.gz",
        "z_score": MAPS_DIR / f"{label}_z.nii.gz",
        "effect_size": MAPS_DIR / f"{label}_effect.nii.gz",
    }


def load_or_fit_maps(sub):
    """Load cached contrast maps if present; otherwise fit the GLM and save them."""
    paths = map_paths(f"sub-{sub}")
    if not all(p.exists() for p in paths.values()):
        MAPS_DIR.mkdir(parents=True, exist_ok=True)
        maps = fit_contrast(sub)
        for kind, path in paths.items():
            nib.save(maps[kind], path)
    return {kind: nib.load(path) for kind, path in paths.items()}


def roi_mean(stat_img, atlas, label, hemi=None):
    """Compute mean voxel value inside a Harvard-Oxford atlas ROI (optionally one hemisphere)."""
    idx = list(atlas.labels).index(label)
    atlas_img = image.resample_to_img(
        atlas.maps,
        stat_img,
        interpolation="nearest",
        force_resample=True,
        copy_header=True,
    )
    mask = np.asarray(atlas_img.dataobj) == idx

    if hemi is not None:
        # Split hemisphere using MNI x-coordinates (x < 0 is left, x > 0 is right)
        i_coords = np.arange(mask.shape[0])
        ijk = np.column_stack([i_coords, np.zeros(len(i_coords)), np.zeros(len(i_coords))])
        x_mni = nib.affines.apply_affine(stat_img.affine, ijk)[:, 0]
        if hemi == "left":
            side = x_mni < 0
        else:
            side = x_mni > 0
        mask = mask & side[:, None, None]

    values = stat_img.get_fdata()[mask]
    return float(values.mean()), int(mask.sum())


def main():
    events = model_events(SUB)
    print(f"Events: {len(events)} rows, conditions: {sorted(events['trial_type'].unique())}")

    maps = load_or_fit_maps(SUB)
    t_map = maps["stat"]
    effect_map = maps["effect_size"]

    atlas = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    t_mean, n_vox = roi_mean(t_map, atlas, ROI_NAME)
    effect_mean, _ = roi_mean(effect_map, atlas, ROI_NAME)

    plotting.plot_glass_brain(
        t_map,
        threshold=3.0,
        colorbar=True,
        plot_abs=False,
        title=f"sub-{SUB} {CONTRAST} (t, |t|>3)",
        output_file=str(OUT_PNG),
    )

    print(f"\nACC ROI ({ROI_NAME}, {n_vox} voxels), sub-{SUB}, run-{SELF_RUN}, shift {ONSET_SHIFT:+.2f} s:")
    print(f"  mean t-stat      = {t_mean:.3f}")
    print(f"  mean effect size = {effect_mean:.3f}")
    print(f"Saved plot to {OUT_PNG.resolve()}")


if __name__ == "__main__":
    main()
