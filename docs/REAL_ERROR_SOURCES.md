# Real-error sources checked for the real-error benchmark

Status: the benchmark stays at the six Raha tables (hospital, flights, beers,
rayyan, movies_1, tax). Their errors are partly synthetic by design, as the paper
says. No additional source with valid labels was usable from the sandbox.

| Source | Reachable | Result |
|---|---|---|
| Clean-Me-If-You-Can (D2IP-TUB), addresses | Repo yes, data on Zenodo no | Zenodo returned 403 from the sandbox, so the address tables could not be downloaded. The repository itself does not ship them. |
| Clean-Me-If-You-Can, books (Web Data Commons vs Open Library) | Yes (repository zip) | Dirty and clean tables align by `id` (649,664 rows). But 99.98% of aligned rows differ, mostly through transliteration, language and author-order differences between catalogues. These are source disagreements, not data-entry errors, so a row- or cell-level detection benchmark would be dominated by the base rate. Not used. |
| Clean-Me-If-You-Can, movies | Yes (repository zip) | Dirty table only. The clean table is IMDb data that the repository says must be built locally. Not used. |
| REIN benchmark (mohamedyd/rein-benchmark) | Repo README yes | The dataset file paths guessed from the README returned 404. The dataset folder layout was not confirmed, so no data was used. |
| Raha (six tables) | Yes | Already used. |

Next step for a larger real-error benchmark: obtain the Zenodo address tables
from a network that can reach Zenodo, or confirm the REIN dataset paths, and then
run `experiments/real_error_benchmark.py` on them with the same protocol.
