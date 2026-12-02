# Submission Checklist (VERDICT)

Date: 2026-12-01

## Manuscript

- `paper/pvldb/VERDICT_PVLDB.tex`, `paper/references.bib`, `paper/pvldb/VERDICT_PVLDB.pdf`, `paper/VERDICT_Extended_Version.pdf`
- `paper/Highlights.txt` (five highlights, each under 85 characters)
- Elsevier `elsarticle` class, single-column preprint, prepared for Information Systems.
- Abstract: 249 words. No long dashes anywhere in the text or bibliography.
- Declarations included: CRediT, competing interests, funding, data and code
  availability, generative-AI use.

## Figures (`figures/`)

- `fig1_architecture` (PDF, 900 dpi PNG, editable PPTX with caption in speaker notes)
- `fig2_in_sample_illusion`, `fig3_holdout_main`, `fig4_holdout_by_dataset`,
  `fig5_labelled_benchmark`, `fig6_supporting_analyses`, `fig7_error_detection` (PDF + 900 dpi PNG)
- Regenerate: `python paper_figures/make_figures.py figures/` and
  `python paper_figures/architecture.py figures/`

## Numbers and where they come from

| Claim | File | Script |
|---|---|---|
| Hold-out benchmark, 14 datasets, 4 methods (Tables 2-4, Figs 2-4, 7) | `results/holdout_v2_runs.csv` | `experiments/population_holdout_benchmark_v2.py`, `experiments/analyze_holdout_v2.py` |
| Deequ baseline (port of Rules.DEFAULT) | - | `experiments/baselines/deequ_style_baseline.py` |
| Labelled benchmark, both modes (Table 4, Fig 5) | `results/labelled_benchmark_certified.csv` | `experiments/labelled_benchmark_certified.py` |
| GE, TANE-style, CORDS-style baselines | `results/great_expectations_baseline.csv`, `results/rule_type_breakdown.csv` | `experiments/experiment_runner.py` |
| Statistical components (Table 5) | `results/real_data_extension_summary.json`, `results/extension_validation_*` | `experiments/real_data_extension_integration.py` |
| LLM baseline (Table 6) | `results/llm_baseline.csv` | `experiments/experiment_runner.py` |
| FD failure probe (Section 4) | regenerated to `/tmp/fd_probe2.csv` | `experiments/fd_failure_probe.py` |

## Before submitting

- Make sure no other manuscript with overlapping content (for example the
  earlier VERDICT manuscript) is under review elsewhere.
- Make the repository public on acceptance, as stated in the availability
  statement.
