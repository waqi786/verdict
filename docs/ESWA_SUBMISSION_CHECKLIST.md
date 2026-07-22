# ESWA Submission Checklist

Date: 2026-07-22

## Main Files

- `manuscript.pdf` - Elsevier `elsarticle` PDF, compiled from source.
- `manuscript.docx` - editable Word manuscript copy.
- `highlights.docx` - five highlights, each under 85 characters.
- `cover_letter.docx` - plain professional cover letter.
- `latex/manuscript_eswa.tex` - final Elsevier LaTeX source.
- `figures/` - individual high-resolution figure files.
- `code/` - cleaned release code.
- `data/` - dataset provenance and data-access notes.
- `results/` - CSV/JSON outputs referenced by the manuscript.
- `results_provenance.md` - script-to-result mapping and verification notes.

## Format Checks

- Elsevier `elsarticle` class is used.
- IEEEtran wrapper removed from the final submission source.
- Author and affiliation are present:
  - Waqar Ali
  - Department of Data Science, Faculty of Computing and Information Technology, University of the Punjab, Lahore, Pakistan
  - `bsdsf23a027@pucit.edu.pk`
- Final PDF page count: 33 pages.
- Final LaTeX scan: no undefined references, no undefined citations, no overfull boxes.
- Normal keyboard hyphen style checked: no em dash or en dash characters in final text-source files.

## Content Checks

- SAPT result clarified as exact mismatch `0/228`, not a rounding artifact.
- Power Monte Carlo audit corrected to non-perfect real cases first:
  - 40 MC cases
  - 10 non-perfect cases
  - max error `0.0054`
  - mean error `0.0005`
- SES lower AUC versus raw confidence remains stated plainly.
- SAPT smaller real-world saving remains stated plainly.
- Grouped FDR improvement remains described as modest.
- Cross-column discovery remains described as exploratory.
- Novelty language is cautious: "among the first" rather than absolute "the first."

## Code Checks

- Release code copied to `code/`.
- Comments removed from Python release files.
- Debug-style print statements removed where they were not part of generated validation output.
- `ruff format` applied to the release code.
- Python compile check: 30 files, 0 compile errors.
- No API keys found.
- No local workspace paths found.
- No pending-work markers found.
- No tool-origin or origin-template markers found.

## Data and Results Checks

- Raw dataset CSVs are not redistributed in `data/`.
- Dataset audit/provenance files are included.
- Public data access note is included.
- Results CSV/JSON files are included.
- Precision audit file is included: `results/eswa_real_precision_check.json`.
- Results provenance file is included at package root.

## Notes

- Graphical abstract was not added because current Elsevier-style guidance checked during this pass treats graphical abstracts as encouraged rather than universally mandatory. Existing figures are supplied separately.
- The PDF is the authoritative formatted submission copy. The DOCX is included for editability.
- Acceptance by ESWA cannot be guaranteed; this checklist only confirms package readiness and consistency.
