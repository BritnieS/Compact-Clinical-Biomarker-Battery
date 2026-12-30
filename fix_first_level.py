"""Calibrate the event onset shift (Heschl's gyrus) and verify the Self run (left S1)."""
from pathlib import Path
import pandas as pd
from nilearn import datasets
from scipy import stats

from first_level_glm import (
    CONTRAST as PAIN_CONTRAST,
    ROI_NAME,
    fit_model,
    load_run_files,
    model_events,
    roi_mean,
)

SUB = "001"
CHECK_SUBS = ("001", "002", "003", "004", "005")
RUNS = ("01", "02")
SHIFTS = (0.0, 2.5, -2.5)
TIMING_SHIFTS = (2.5, 0.0, -2.5, -3.75, -5.0, -6.25, -7.5)
S1_NAME = "Postcentral Gyrus"
A1_NAME = "Heschl's Gyrus (includes H1 and H2)"
CUE_CONTRAST = "selfneutralcue + selfpainpaincue"
PARTICIPANTS = Path("Dataset") / "participants.tsv"
ACC_CSV = Path("acc_tstats.csv")
FIG_DIR = Path("figures")
OUT_RUN_CHECK = FIG_DIR / "self_run_check.csv"


def check_participants():
    """Check whether participants.tsv exists and has a run-order column."""
    if not PARTICIPANTS.exists():
        print(f"{PARTICIPANTS} not found (no run-order metadata in dataset).")
        return
    df = pd.read_csv(PARTICIPANTS, sep="\t")
    print(df.head().to_string(index=False))
    hits = [c for c in df.columns if any(k in c.lower() for k in ("order", "group", "run"))]
    print(f"Possible run-order columns: {hits or 'none'}")


def roi_t(model, contrast, atlas, label, hemi=None):
    """Extract the mean t-statistic for a contrast within an atlas ROI."""
    stat_img = model.compute_contrast(contrast, output_type="stat")
    mean_t, _ = roi_mean(stat_img, atlas, label, hemi)
    return mean_t


def all_subject_run_check(atlas, shift):
    """Compare left S1 and ACC mean t between run-01 and run-02 for all subjects with both runs.

    sub-007 is missing its run-02 confound file and is skipped automatically.
    """
    rows = []
    subjects = pd.read_csv(ACC_CSV)["subject"].tolist()

    for sub in subjects:
        sub_id = sub.replace("sub-", "")
        row = {"subject": sub}
        try:
            for run in RUNS:
                img, confounds = load_run_files(sub_id, run)
                events = model_events(sub_id, shift)
                model = fit_model(img, confounds, events)
                row[f"s1_run{run}"] = roi_t(model, PAIN_CONTRAST, atlas, S1_NAME, hemi="left")
                row[f"acc_run{run}"] = roi_t(model, PAIN_CONTRAST, atlas, ROI_NAME)
        except FileNotFoundError as err:
            print(f"{sub}: skipped run check ({err.filename} missing)")
            continue
        rows.append(row)

    runs = pd.DataFrame(rows)
    runs["s1_higher_in"] = runs.apply(
        lambda r: "run-02" if r["s1_run02"] > r["s1_run01"] else "run-01",
        axis=1,
    )
    return runs


def main():
    FIG_DIR.mkdir(exist_ok=True)
    check_participants()
    atlas = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")

    # 1. Calibrate timing: every trial starts with a 3 s auditory cue, so cues vs baseline
    # should peak in primary auditory cortex (Heschl's gyrus) at the right onset shift
    cue = pd.DataFrame(index=[f"sub-{s}" for s in CHECK_SUBS], columns=TIMING_SHIFTS, dtype=float)
    for sub in CHECK_SUBS:
        img, confounds = load_run_files(sub, "01")
        for shift in TIMING_SHIFTS:
            events = model_events(sub, shift)
            model = fit_model(img, confounds, events)
            cue.loc[f"sub-{sub}", shift] = roi_t(model, CUE_CONTRAST, atlas, A1_NAME)

    best_shift = cue.mean().idxmax()
    print("\nTiming check: Heschl's gyrus mean t, cues vs baseline (run-01)")
    print(cue.rename(columns=lambda s: f"{s:+.2f} s").to_string(float_format="%.2f"))
    print(f"Cohort mean by shift: {cue.mean().round(2).to_dict()}")
    print(f"Best onset shift: {best_shift:+.2f} s")

    # 2. Compare run-01 vs run-02 in sub-001 left S1 (contralateral to right-thumb pain)
    shifts = list(SHIFTS)
    if best_shift not in shifts:
        shifts.append(best_shift)

    table = pd.DataFrame(
        index=[f"{s:+.2f} s" for s in shifts],
        columns=[f"run-{r}" for r in RUNS],
        dtype=float,
    )
    for run in RUNS:
        img, confounds = load_run_files(SUB, run)
        for shift in shifts:
            events = model_events(SUB, shift)
            model = fit_model(img, confounds, events)
            table.loc[f"{shift:+.2f} s", f"run-{run}"] = roi_t(
                model, PAIN_CONTRAST, atlas, S1_NAME, hemi="left"
            )
    print(f"\nsub-{SUB} Left S1 mean t ({PAIN_CONTRAST})")
    print(table.to_string(float_format="%.3f"))

    # 3. Check left S1 across run-01 vs run-02 in the first 5 subjects at the best shift
    s1 = pd.DataFrame(
        index=[f"sub-{s}" for s in CHECK_SUBS],
        columns=[f"run-{r}" for r in RUNS],
        dtype=float,
    )
    for sub in CHECK_SUBS:
        for run in RUNS:
            img, confounds = load_run_files(sub, run)
            events = model_events(sub, best_shift)
            model = fit_model(img, confounds, events)
            s1.loc[f"sub-{sub}", f"run-{run}"] = roi_t(
                model, PAIN_CONTRAST, atlas, S1_NAME, hemi="left"
            )
    print(f"\nSelf-run check: Left S1 mean t at {best_shift:+.2f} s")
    print(s1.to_string(float_format="%.2f"))
    print(f"Mean: {s1.mean().round(2).to_dict()}, positive: {(s1 > 0).sum().to_dict()} / {len(s1)}")
    print(f"Selected: Self = {s1.mean().idxmax()}, onset shift = {best_shift:+.2f} s")

    # 4. Run paired left-S1 and ACC checks across all 18 subjects that have both runs
    runs = all_subject_run_check(atlas, best_shift)
    runs.to_csv(OUT_RUN_CHECK, index=False)

    s1_test = stats.ttest_rel(runs["s1_run01"], runs["s1_run02"])
    acc_test = stats.ttest_rel(runs["acc_run01"], runs["acc_run02"])
    run2_test = stats.ttest_1samp(runs["acc_run02"], 0)

    print(f"\nSelf-run check across all subjects with both runs (n = {len(runs)})")
    print(runs.to_string(index=False, float_format="%.2f"))
    print(f"Left S1, run-01 vs run-02: t({int(s1_test.df)}) = {s1_test.statistic:.2f}, p = {s1_test.pvalue:.4f}")
    print(f"ACC, run-01 vs run-02:     t({int(acc_test.df)}) = {acc_test.statistic:.2f}, p = {acc_test.pvalue:.4f}")
    print(f"ACC, run-02 vs 0:          t({int(run2_test.df)}) = {run2_test.statistic:.2f}, p = {run2_test.pvalue:.4f}")
    print(f"Saved to {OUT_RUN_CHECK}")


if __name__ == "__main__":
    main()
