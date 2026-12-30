# Robustness and Reliability of the fMRI Empathic Pain Task as a Compact Clinical Biomarker Battery

**Author:** Britnie Sinthuja Anthonisamy (FAU)  
**Dataset:** OpenNeuro [`ds006243` v1.1.2](https://doi.org/10.18112/openneuro.ds006243.v1.1.2) — *Empathic Pain Task* (Dressel et al., 2025/2026)

## Overview

This repository contains the Python analysis scripts, tabular results, and figures evaluating whether a single 12-minute run of the **Empathic Pain Task** (`selfpain - selfnopain`) reliably engages the **anterior cingulate cortex (ACC)** across subjects and at the individual level.

### Key Result
* **Group level (robust):** Across N = 19 subjects (`sub-058` excluded for missing files), mean Harvard–Oxford ACC t = 0.74 (SD = 0.90, 95% CI [0.30, 1.17], Cohen's d = 0.82, t(18) = 3.58, p = 0.0022); 15/19 subjects (79%) were positive and 113/758 ACC voxels survived whole-brain FDR correction (q < 0.05).
* **Individual level (weak):** Between-subject SD (0.90) exceeded the mean (0.74), 0/19 subjects exceeded mean ACC t > 1.96 at the calibrated onset shift (-3.75 s), 4/19 showed negative means, and 5 subjects changed sign across onset shifts (0 s, -3.75 s, -5 s).
* **Scan-time decision:** **Yes** for group-level mechanistic studies; **No** for individual-level clinical biomarkers or single-patient targeting (see `figures/decision_summary.csv`).

---

## Repository Structure

| File / Folder | Description |
|---|---|
| `trim_bold.py` | Trims distributed 296-volume BOLD runs to 290 volumes (drops first 3 and last 3) to match confound files |
| `bids_summary.py` | Summarizes the BIDS dataset and verifies preprocessed BOLD files |
| `inspect_timing.py` | Parses AFNI `onset:duration` timing files and summarizes Self conditions |
| `first_level_glm.py` | Shared Nilearn `FirstLevelModel` (TR = 2.5 s, Glover HRF, 6 mm FWHM, 8 confounds, common MNI152 mask, shift = -3.75 s) + `sub-001` contrast plot |
| `fix_first_level.py` | Empirical onset-shift calibration in Heschl's gyrus and Self-run verification (`run-01`) in contralateral left S1 |
| `group_analysis.py` | 19-subject ACC ROI analysis, split-half check, and histogram (`--shift` supports sensitivity runs) |
| `robustness_checks.py` | Onset-shift sensitivity (0 s, -3.75 s, -5 s) and automatic vs. common MNI mask comparison tables |
| `final_outputs.py` | Second-level whole-brain FDR group map, exemplar subject comparison plots, peak table, and summary CSV |
| `figures/`, `acc_tstats*.csv`, `*.png` | Saved CSV tables and figures reported in the seminar paper |

---

## Setup & Reproduction

Large neuroimaging files (`Dataset/`) are excluded from this repository.

1. **Create a Python environment and install dependencies:**
   ```bash
   python -m venv venv
   # Windows PowerShell:
   venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Download the dataset:**
   Download OpenNeuro **`ds006243` v1.1.2** (20 subjects used here: `sub-001`–`sub-008`, `014`, `018`, `031`, `034`, `039`, `043`, `050`, `052`, `053`, `057`, `058`, `197`) into `Dataset/`.

3. **Run the analysis pipeline from the project root:**
   ```bash
   python trim_bold.py
   python bids_summary.py
   python inspect_timing.py
   python first_level_glm.py
   python fix_first_level.py
   python group_analysis.py
   python group_analysis.py --shift 0
   python group_analysis.py --shift -5
   python robustness_checks.py
   python final_outputs.py
   ```
