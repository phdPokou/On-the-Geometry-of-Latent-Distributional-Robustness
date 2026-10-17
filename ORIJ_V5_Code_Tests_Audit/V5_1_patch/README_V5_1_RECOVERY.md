# ORIJ V5.1: Windows checkpoint failure and safe resume

## What happened

The V5 traceback ends inside `pandas.to_csv(...)` while writing `csv/raw_radius_checkpoint.csv`.
The path shown in the trace contains no obviously invalid characters, so the precise Windows-side cause is not established by the trace alone. This is an I/O error, not evidence of failure of the KL or portfolio solver.

V5 produced **nine independent checkpoint CSV writes per (seed, DGP)**. If an exception occurred between writes, snapshots across files could differ. V5's old `--resume` check considered only the benchmark and radius counts, and could therefore restore an incomplete group.

## Changes in V5.1

* One atomic completed-block JSON file per `(seed, dgp)` in `checkpoints/` replaces the nine writes per group. A new file is published via a same-directory temporary file, `fsync`, and `os.replace`.
* File creation/replacement is retried for transient Windows file-sharing interruptions. Persistent errors are reported rather than ignored.
* On `--resume`, V5.1 first loads valid completed block journals. It also conservatively imports all *complete* groups from legacy V5 checkpoint CSVs, including allocation, certificates, validation, and (where relevant) diagnostic/SAA data.
* Partial groups are excluded from *every* output and recomputed. Blocks are never marked complete based on benchmark and radius rows alone.
* Final CSVs, including data for all plots and tables, are written atomically. The old raw checkpoint CSVs are regenerated only after all blocks finish.
* Protocol compatibility intentionally retains the original `VERSION` string. A separate `checkpoint_revision` records this fix.

## Apply safely on Windows PowerShell

From `C:\Users\fredy\Downloads\ORIJ_V5_Code_Tests_Audit`:

```powershell
# Preserve the previous CSV and protocol before resuming.
Copy-Item .\ORIJ_V5_FULL\csv .\ORIJ_V5_FULL_csv_before_recovery -Recurse
Copy-Item .\ORIJ_V5_FULL\config .\ORIJ_V5_FULL_config_before_recovery -Recurse

# Place this V5.1 file in the working directory, overwriting only the old script.
# Check that it passes its tests.
python -X utf8 .\orij_section5_v5_auditable.py --self-test
python -m pytest -q .\test_orij_v5.py .\test_orij_v51_checkpoint.py

# Use exactly the same protocol as the original full run.
python -X utf8 -u .\orij_section5_v5_auditable.py `
  --profile full `
  --checkpoint `
  --resume `
  --strict `
  --output .\ORIJ_V5_FULL
```

V5.1 prints `RESUME: N complete blocks recovered (... imported from legacy CSVs), K blocks to calculate.` For the user's run, there are 150 total `(seed, DGP)` blocks; how many are recoverable cannot be known without examining the user's on-disk checkpoints. The interruption was during the `variance_contamination` block of the 16th seed. At most 77 earlier blocks could have been checkpointed, depending on whether the CSVs remained readable and mutually complete.

If V5.1 reports `RESUME: 0 complete blocks`, STOP before treating results as recovered. Inspect backup CSVs; one crucial snapshot may have been truncated. V5.1 will otherwise recompute the required groups using deterministic seed construction.

## Rebuild figures without rerunning the experiments

```powershell
python -X utf8 -u .\orij_section5_v5_auditable.py --rebuild --output .\ORIJ_V5_FULL
```

## Research limitations retained

The default estimator is a labeled lognormal radial proxy, not the full VEP training pipeline. The KL results are exact for the frozen finite-support latent reference; this does not prove equivalence to a continuous VEP law. Prior V4b results are not silently reused or recertified. No empirical results are fabricated by this patch.
