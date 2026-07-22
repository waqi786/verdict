# Final ESWA Pre-Submission Review Pass

Date: 2026-07-22

## Scope

This pass reviewed the SmallDQ-ESWA package for Expert Systems with Applications submission readiness. No experimental result was fabricated or changed for presentation. The only numeric correction carried forward from the previous audit was the Power Monte Carlo verification, where the earlier all-zero error was traced to selecting only perfect-satisfaction real rules. The corrected audit now prioritizes non-perfect real rules and reports max error 0.0054 and mean error 0.0005.

## Issues Found and Fixes Applied

1. **Journal format mismatch**
   - Issue: The prior final package used an IEEEtran wrapper, which is not appropriate for an Elsevier journal submission.
   - Fix: Created a new Elsevier `elsarticle` manuscript in `submission_package/latex/manuscript_eswa.tex` and compiled `submission_package/manuscript.pdf`.

2. **Bibliography wrapper incompatibility**
   - Issue: IEEEtran bibliography helper commands caused an Elsevier LaTeX compile error.
   - Fix: Normalized the bibliography to standard `thebibliography` form. The final source contains 52 references.

3. **Text overflow**
   - Issue: Initial Elsevier compile produced overfull boxes.
   - Fix: Added conservative LaTeX spacing tolerance and recompiled. Final compile scan reports no overfull boxes.

4. **Dash style**
   - Issue: User requested normal keyboard hyphen only.
   - Fix: Scanned final text files. The final package contains no em dash or en dash characters in text-source files.

5. **Traceability of suspicious ESWA-extension numbers**
   - Issue: SAPT mismatch 0.0000 and Power MC error 0.0000 looked suspicious.
   - Fix: Added `eswa_real_precision_check.json`. SAPT is exactly 0/228 mismatches with 27 accepted decisions under both fixed reference and SAPT. Power was corrected to 40 real-derived MC cases with 10 non-perfect cases, max error 0.0054, mean error 0.0005.

6. **Negative-result transparency**
   - Issue: SES lower AUC versus raw confidence, SAPT's smaller real saving, and Grouped FDR's modest gain needed to remain plainly stated.
   - Fix: Final manuscript retains direct wording in the integrated ESWA extensions and Discussion sections. No inflated claim was added.

7. **Overclaiming risk**
   - Issue: Absolute novelty wording can be risky.
   - Fix: The final manuscript uses cautious wording such as "among the first statistically grounded frameworks" and keeps dependency discovery described as exploratory.

8. **Code package presentation**
   - Issue: Release code contained comments, debug-style CLI prints, and inconsistent formatting.
   - Fix: Created a cleaned release copy under `submission_package/code`, stripped comments, removed debug-style print lines, formatted with `ruff format`, and verified all 30 Python files compile.

9. **Machine-specific artifacts**
   - Issue: LaTeX logs contain local MiKTeX paths and should not be submitted.
   - Fix: Removed auxiliary LaTeX files from the package. Scan found no API keys, local workspace paths, tool-origin markers, pending-work markers, or origin-template strings in submitted text/code files.

10. **Data redistribution risk**
    - Issue: Raw public datasets may have different redistribution expectations.
    - Fix: The final `submission_package/data` folder includes provenance and access notes rather than raw CSV redistribution.

11. **Highlights and cover letter**
    - Issue: Elsevier submissions commonly request separate highlights and allow a cover letter.
    - Fix: Added `highlights.docx` with five bullets under 85 characters each and `cover_letter.docx`.

12. **Graphical abstract**
    - Issue: Elsevier guidance encourages graphical abstracts, but the checked guidance does not show it as mandatory for all journals.
    - Fix: No separate graphical abstract was added. Existing high-resolution figures are supplied separately.

## Remaining Honest Limitations

- The Word file is an editable manuscript copy derived from the existing cleaned DOCX, while the authoritative formatted manuscript is the Elsevier LaTeX/PDF version.
- The final code package does not include raw dataset CSV files; reproducibility depends on obtaining the public datasets listed in the provenance files.
- LLM baseline model names remain in the manuscript and results because they are part of the reported experiment, not hidden metadata.
- The paper remains a strong submission package, but acceptance cannot be guaranteed.

## Final Verification Summary

- Elsevier `elsarticle` PDF compiled successfully.
- Final PDF page count: 33 pages.
- LaTeX final scan: no undefined references, no undefined citations, no overfull boxes.
- Python release code: 30 files, 0 compile errors.
- Final text-source dash scan: 0 em dashes, 0 en dashes.
- Highlights: 5 bullets, all under 85 characters.
