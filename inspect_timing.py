"""Read and summarize empathy task timing files for one subject."""
import re
import sys
from pathlib import Path
import pandas as pd

ROOT = Path("Dataset")
TASK = "empathy"

pd.set_option("display.width", 120)


def read_timing_txt(path):
    """Parse an AFNI onset:duration or 3-column timing text file."""
    text = path.read_text().strip()
    if ":" in text:
        # Some subjects store onset:duration pairs on one line, others one per line
        pairs = re.findall(r"([\d.]+):([\d.]+)", text)
        df = pd.DataFrame(pairs, columns=["onset", "duration"]).astype(float)
        return df, "AFNI onset:duration"

    # Fallback for whitespace-separated 3-column FSL timing files
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, :3]
    df.columns = ["onset", "duration", "weight"][: df.shape[1]]
    return df, "FSL 3-column"


def condition_from_name(path):
    # Extract the condition label following 'timing-' in the filename
    match = re.search(r"timing-([A-Za-z0-9]+)", path.name)
    if match:
        return match.group(1)
    return path.stem


def main():
    # Default to sub-001 unless a subject ID is passed as a CLI argument
    sub = sys.argv[1] if len(sys.argv) > 1 else "001"
    sub_dir = ROOT / f"sub-{sub}"
    if not sub_dir.is_dir():
        sys.exit(f"{sub_dir} not found")

    events_files = sorted(sub_dir.rglob(f"*task-{TASK}*_events.tsv"))
    timing_files = sorted(sub_dir.rglob(f"*task-{TASK}*timing*.txt"))
    print(f"\nTiming files for sub-{sub}, task-{TASK}")
    print(f"events.tsv: {len(events_files)}, timing .txt: {len(timing_files)}")

    rows = []

    # Parse standard BIDS events.tsv files if any exist
    for path in events_files:
        df = pd.read_csv(path, sep="\t")
        print(f"\n{path.name}")
        print(df.head().to_string(index=False))
        for cond, grp in df.groupby("trial_type"):
            rows.append({
                "condition": cond,
                "file": path.name,
                "n_events": len(grp),
                "mean_duration_s": grp["duration"].mean(),
            })

    # Parse AFNI/FSL .txt timing files (used by ds006243)
    for path in timing_files:
        df, fmt = read_timing_txt(path)
        print(f"\n{path.name} ({fmt})")
        print(df.head().to_string(index=False))
        rows.append({
            "condition": condition_from_name(path),
            "file": path.name,
            "n_events": len(df),
            "mean_duration_s": df["duration"].mean(),
        })

    if not rows:
        sys.exit("No timing files found.")

    summary = pd.DataFrame(rows)
    print("\nCondition summary")
    print(summary[["condition", "n_events", "mean_duration_s"]].to_string(index=False, float_format="%.2f"))

    total_events = summary["n_events"].sum()
    avg_dur = (summary["mean_duration_s"] * summary["n_events"]).sum() / total_events
    print(f"\nConditions: {', '.join(summary['condition'])}")
    print(f"Average event duration: {avg_dur:.2f} s")


if __name__ == "__main__":
    main()
