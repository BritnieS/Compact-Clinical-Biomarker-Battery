"""Trim raw 296-volume BOLD runs to 290 volumes (drop 3 from start and 3 from end).

The confound files in OpenNeuro ds006243 are already 290 rows long, while the
distributed BOLD images still contain all 296 volumes.
"""
from pathlib import Path
from nilearn import image

DATA_DIR = Path("Dataset")


def main():
    subjects = sorted(p for p in DATA_DIR.glob("sub-*") if p.is_dir())
    print(f"Found {len(subjects)} subject folders in {DATA_DIR}")

    for sub_dir in subjects:
        func_dir = sub_dir / "func"
        if not func_dir.is_dir():
            continue

        for bold_path in sorted(func_dir.glob("*_bold.nii.gz")):
            # Skip files that are already trimmed outputs
            if bold_path.name.endswith("_trimmed.nii.gz"):
                continue

            out_path = bold_path.with_name(bold_path.name.replace(".nii.gz", "_trimmed.nii.gz"))
            if out_path.exists():
                continue

            img = image.load_img(str(bold_path))
            n_vols = img.shape[3]
            if n_vols == 296:
                # Drop 3 volumes at the start and 3 at the end to match the 290-row confounds
                trimmed = image.index_img(img, slice(3, -3))
                trimmed.to_filename(str(out_path))
                print(f"{sub_dir.name}: saved {out_path.name} ({trimmed.shape[3]} vols)")
            else:
                print(f"{sub_dir.name}: skipped {bold_path.name} ({n_vols} vols, expected 296)")


if __name__ == "__main__":
    main()
