"""Check the BIDS dataset in ./Dataset and summarize subjects, tasks, and BOLD files."""
from pathlib import Path
import pandas as pd
from bids import BIDSLayout

ROOT = Path("Dataset")
FMRIPREP_DIR = ROOT / "derivatives" / "fmriprep"

pd.set_option("display.width", 120)
pd.set_option("display.max_rows", 200)


def find_preproc_bold(layout, subject):
    # OpenNeuro ds006243 uses rec-preproc instead of desc-preproc, so check both
    files = layout.get(
        subject=subject,
        desc="preproc",
        suffix="bold",
        extension=".nii.gz",
        return_type="filename",
    )
    if not files:
        files = layout.get(
            subject=subject,
            reconstruction="preproc",
            suffix="bold",
            extension=".nii.gz",
            return_type="filename",
        )
    return files


def main():
    # Disable strict BIDS validation because ds006243 is a derivatives-only dataset
    layout = BIDSLayout(str(ROOT), validate=False)
    subjects = layout.get_subjects()
    tasks = layout.get_tasks()
    bold_files = layout.get(suffix="bold", extension=".nii.gz")

    # High-level dataset summary table
    summary = pd.DataFrame({
        "Metric": ["Subjects", "Tasks", "Total runs (BOLD files)"],
        "Value": [len(subjects), len(tasks), len(bold_files)],
    })
    print("\nBIDS Dataset Summary")
    print(f"Root: {ROOT.resolve()}")
    print(f"Tasks: {', '.join(tasks) if tasks else 'none'}\n")
    print(summary.to_string(index=False))

    # Check derivatives/fmriprep if present, otherwise inspect the dataset root directly
    if FMRIPREP_DIR.is_dir():
        deriv_layout = BIDSLayout(str(FMRIPREP_DIR), validate=False)
        checked_in = FMRIPREP_DIR
    else:
        # Dataset itself contains fMRIPrep derivatives directly under Dataset/sub-*/func
        deriv_layout = layout
        checked_in = ROOT

    # Verify preprocessed BOLD files for each subject
    rows = []
    for sub in subjects:
        raw_runs = layout.get(
            subject=sub,
            suffix="bold",
            extension=".nii.gz",
            return_type="id",
            target="run",
        )
        preproc = find_preproc_bold(deriv_layout, sub)
        rows.append({
            "subject": f"sub-{sub}",
            "runs": len(raw_runs),
            "preproc_files": len(preproc),
            "status": "OK" if preproc else "MISSING",
        })

    check = pd.DataFrame(rows)
    print(f"\nPreprocessed BOLD check ({checked_in})")
    print(check.to_string(index=False))

    missing = check.loc[check["status"] == "MISSING", "subject"].tolist()
    print(f"\n{len(subjects) - len(missing)}/{len(subjects)} subjects have preprocessed BOLD files.")
    if missing:
        print("Missing:", ", ".join(missing))


if __name__ == "__main__":
    main()
