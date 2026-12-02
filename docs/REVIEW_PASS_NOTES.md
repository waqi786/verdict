# Review Pass Notes (VERDICT version, July 2026)

These notes describe the earlier VERDICT manuscript. See `docs/SUBMISSION_CHECKLIST.md`
for the current VERDICT manuscript.

Date: 2026-07-24

## Scope

This pass reviewed the VERDICT repository, manuscript archive, statistical
extension files, result tables, and supplementary-ready code package for
consistency. Experimental results were kept tied to measured outputs and rerun
scripts.

## Checks Completed

1. **Manuscript archive**
   - Current manuscript files are stored under `paper/`.
   - Stale manuscript artifacts and journal-version file names were removed.
   - The manuscript title uses only the method name, VERDICT.

2. **Statistical extension code**
   - Extension implementation is stored in `src/statistical_extensions.py`.
   - Extension scripts are stored under `experiments/` with neutral file names.
   - Extension result files use neutral result names under `results/`.

3. **Result traceability**
   - Core result files and extension result files are listed in `docs/RESULTS_PROVENANCE.md`.
   - SAPT mismatch and Power Monte Carlo checks remain documented directly.
   - No result was changed without a corresponding script or saved output file.

4. **Repository cleanliness**
   - Local cache folders and compiled Python artifacts were removed.
   - Stale manuscript files, stale highlights names, and temporary build outputs were removed.
   - No API keys, credentials, or local submission-system exports were found.

5. **Tests**
   - Command: `python -m pytest`
   - Result: `17 passed`

## Honest Limitations

- LLM baseline model names remain in the manuscript and result tables because they are part of the reported experiment.
- The repository includes public dataset snapshots and provenance metadata; dataset users should still respect the original source licenses and terms.
- The paper remains a research submission package; acceptance cannot be guaranteed.
