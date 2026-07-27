# Repository and EAAI Submission Checklist

Date: 2026-07-27

## Main Repository Files

- `paper/SmallDQ_Final_Manuscript.pdf` - formatted manuscript PDF.
- `paper/SmallDQ_Manuscript.tex` - LaTeX manuscript source.
- `paper/Highlights.txt` - five short manuscript highlights.
- `figures/graphical_abstract_smalldq.png` - graphical abstract image.
- `figures/` - manuscript figures and graphical abstract.
- `src/` - core implementation and statistical extension code.
- `experiments/` - experiment runners and baseline scripts.
- `results/` - CSV and JSON result files referenced by the manuscript.
- `docs/RESULTS_PROVENANCE.md` - script-to-result mapping.
- `dataset_audit.json` and `dataset_provenance.json` - dataset verification metadata.

## Format and Metadata Checks

- Elsevier `elsarticle` class is used in the LaTeX source.
- The LaTeX source is targeted to Engineering Applications of Artificial Intelligence.
- The manuscript uses single-column preprint formatting.
- Author and affiliation are present:
  - Waqar Ali
  - Department of Data Science, Faculty of Computing and Information Technology, University of the Punjab, Lahore, Pakistan
  - `bsdsf23a027@pucit.edu.pk`
- Phone number is not included.
- The title page and abstract are separated in the formatted PDF.
- The manuscript title is `SmallDQ: Statistically Grounded Data Quality Rule Generation for Small Tabular Datasets`.

## Content Checks

- SAPT result is reported as exact mismatch `0/228`.
- Theorem 1's permutation-feasibility condition is foregrounded in the abstract.
- SES boundedness, monotonicity, and consistency are foregrounded as novelty.
- Power Monte Carlo audit reports non-perfect real cases first:
  - 40 MC cases
  - 10 non-perfect cases
  - max error `0.0054`
  - mean error `0.0005`
- SES lower AUC versus raw confidence remains stated plainly.
- SAPT smaller real-data saving remains stated plainly.
- Grouped FDR improvement remains described as modest.
- Cross-column discovery remains described as exploratory.
- Novelty language is cautious and avoids absolute overclaiming.
- No prior-submission wording is included in reviewer-facing repository files.

## Code and Data Checks

- Test command: `python -m pytest`.
- Latest test result: `17 passed`.
- No API keys or credentials are stored in the repository.
- Dataset audit and provenance files are included.
- Result CSV/JSON files are included.
- Public datasets included in `experiments/datasets/` remain subject to their original source licenses and terms.

## Notes

- The PDF is the authoritative formatted manuscript copy.
- The repository supports reproducibility through code, datasets, provenance files, figures, and saved result tables.
- Acceptance by any journal cannot be guaranteed; this checklist only records repository readiness and consistency.
