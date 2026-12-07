# DataRoots: product architecture and design

Status: design only. Nothing in this document is implemented yet unless a
section says so explicitly. The implementation plan at the end lists what will
be built, in what order, and how each step is tested.

## 1. Goal

A general-purpose web application where a researcher, student or data scientist
can upload or import datasets into a workspace, have every dataset validated,
profiled and fingerprinted automatically, see how the datasets relate through a
hierarchy, a network and a 2D landscape, compare any two of them with an
explanation, and export the analysis.

Two rules govern the whole design:

1. **No hardcoded datasets.** The core application contains no dataset names,
   paths or domain assumptions. Every tree, network and relationship is computed
   from the datasets in the user's collection at request time (or from a stored
   analysis run). A test will fail if a dataset name appears in core code.
2. **Every number traces to a run.** Each similarity, cluster, tree and
   stability value is stored with the configuration and seed that produced it.
   The UI shows that provenance next to the value.

## 2. User workflow

1. **Create a workspace**, then one or more **collections** inside it (a
   collection is a set of datasets analysed together; a dataset may belong to
   several collections).
2. **Add datasets** by one of three routes:
   - upload a file (CSV, TSV, Parquet, JSON Lines, Excel; time-series as CSV with
     a timestamp column; text as a folder or CSV with a text column; images as a
     ZIP of files plus an optional label file);
   - import from a supported public source (a connector per source, for example
     OpenML, UCI and PMLB, with the source URL and checksum stored);
   - link a URL the user is allowed to fetch (size and type limits apply).
3. **Validation and profiling run automatically** as background jobs. The user
   sees each dataset move through the states in section 5.
4. **Fingerprints** are computed for every dataset that passed validation.
5. **Analysis run**: the user starts a relationship analysis on the collection.
   It uses a named, versioned configuration (section 7). The run produces
   pairwise similarities, a hierarchy, a network and a 2D layout.
6. **Explore**: switch between the tree, the network and the landscape. Expand
   and collapse branches, search, select nodes, open the inspector.
7. **Compare** two or more datasets side by side with an explanation of the
   similarity (which fingerprint components agree, which differ, and how stable
   the link is across resamples).
8. **Export** the run as a bundle: configuration, dataset checksums, similarity
   matrix, hierarchy (JSON and Newick), network (GraphML and CSV), landscape
   coordinates (CSV), and SVG or PNG of each view.

## 3. Pages

| Page | Purpose | Main components |
|---|---|---|
| Workspaces | list, create, rename, delete workspaces | table, create dialog |
| Collection overview | datasets, states, last analysis, quick actions | dataset table with state chips, run button |
| Add datasets | upload, import, link | drag-and-drop zone, source picker, progress list |
| Dataset detail | schema, profile, validation report, fingerprint | column table, type badges, distribution sparklines, warnings |
| Analysis runs | list runs, config used, status, duration | run table, config diff |
| Explorer | tree, network and landscape views of one run | view switcher, search, filters, inspector panel |
| Compare | two or more datasets | aligned fingerprint bars, similarity explanation, stability badge |
| Export | choose items and format | checklist, download links |
| Settings | configuration profiles, research methods | config editor with validation |

## 4. Explorer design (the core screen)

- **Hierarchy view.** A tree with root (collection), parent families, child
  subfamilies and leaf datasets. Built from the hierarchy construction method of
  the chosen run. Expand and collapse per branch, keyboard navigation, zoom and
  pan. Rendered with D3.js.
- **Network view.** Datasets as nodes, similarity above the run's threshold as
  edges, communities coloured by the community method of the run. Rendered with
  Cytoscape.js. Edge weight shows the similarity and its uncertainty.
- **Landscape view.** 2D embedding of the fingerprint space (for example UMAP or
  t-SNE as a configurable choice, with a fixed seed). Points are datasets; the
  same colouring applies. Rendered with D3.js.
- **Inspector.** Selecting any node opens its profile, fingerprint components,
  its nearest neighbours with similarity and uncertainty, and the reason the
  hierarchy placed it where it did (the merge height and the strongest shared
  component).
- **Search.** Matches dataset names, column names, detected semantic types and
  modality; results highlight in all three views.
- **Consistency across views.** The three views read the same run, so selecting
  a node in one highlights it in the others.

Every view shows the run identifier and configuration hash. A view with
stability below the configured threshold shows a warning badge.

## 5. Dataset lifecycle

`uploaded -> validating -> profiling -> fingerprinting -> ready`, with the
terminal failure states `rejected` (validation failed, with the reason) and
`failed` (a processing step crashed, with the traceback stored). Each step is
idempotent and keyed by the dataset version hash, so re-running a step on the
same bytes does nothing.

## 6. Architecture

### 6.1 Components

- **Web client**: React and TypeScript, Vite build. D3.js for tree and landscape,
  Cytoscape.js for the network. State managed per page; server state cached with
  a query library.
- **API server**: FastAPI (Python). Thin: validates requests, reads and writes
  the database, enqueues jobs, returns results. It contains no analysis logic.
- **Worker**: Python process(es) that consume the job queue and run the analysis
  modules. The same code base as the API, separate entry point.
- **Database**: PostgreSQL for metadata, profiles, fingerprints, runs, edges and
  nodes. Large arrays (similarity matrices above a few thousand datasets) are
  stored as Parquet files referenced from the database.
- **Object storage**: local filesystem by default, S3-compatible when deployed.
  Holds uploaded files, normalised copies and export bundles.
- **Queue**: PostgreSQL-backed job table with leases (no extra broker in the
  first version); the interface allows Redis or a broker later.

### 6.2 Backend modules

Each module is a Python package with a small public interface and no dependency
on FastAPI or on the database layer. Each has its own tests.

| Module | Responsibility | Input | Output |
|---|---|---|---|
| `ingestion` | read files and connectors, detect format, enforce limits, normalise to the canonical tabular or modality format, compute checksums | bytes or source reference | `DatasetVersion` with checksum, format and modality |
| `validation` | structural checks (encoding, empty files, duplicate headers, row limits), modality-specific checks | `DatasetVersion` | pass or reject with reasons |
| `profiling` | per-modality profile: schema, types, missingness, distributions, cardinality, semantic type guesses | normalised data | `Profile` JSON |
| `fingerprinting` | modality-specific fingerprint vectors and their component names | profile and data | `Fingerprint` with named components |
| `similarity` | pairwise similarity functions, registered by name, each returning a value and an uncertainty | two fingerprints (or two modality objects) | `SimilarityResult` |
| `clustering` | clustering and community detection, registered by name | similarity matrix | flat partitions and merge history |
| `hierarchy` | hierarchy construction (agglomerative, divisive, or a stability-selected cut), registered by name | similarity matrix or merge history | tree with nodes, edges, heights |
| `stability` | resampling-based stability of edges, partitions and the tree (bootstrap over rows and over columns) | data and a pipeline configuration | stability scores per edge and per run |
| `layout` | 2D embedding of fingerprints with a fixed seed | fingerprint matrix | coordinates |
| `search` | index of names, columns, semantic types and modality | profiles | ranked matches |
| `compare` | side-by-side component comparison and similarity explanation | two or more fingerprints | structured explanation |
| `export` | build the export bundle from a run | run id | zip bundle |
| `runs` | orchestrate a run from a configuration: calls the modules in order, records the config hash, seeds, versions and timings | configuration | run record |

The modules communicate through typed data objects (dataclasses or Pydantic
models), not through the database, so each can be tested with plain files.

### 6.3 Modality pipelines

Different data types are never forced into one representation. Each modality has
its own ingestion, profiling, fingerprint and similarity functions, and a
collection may mix modalities. Similarity across modalities is not computed
directly; datasets of different modalities are placed in the hierarchy only at
the family level, using the metadata they share, and this limitation is shown in
the UI.

| Modality | Profile | Fingerprint components (examples) | Similarity functions (registered) |
|---|---|---|---|
| Tabular | schema, per-column type, missingness, distribution summaries, cardinality | column-type mix, distribution quantiles, correlation structure, missingness pattern, dependency summary | component-wise agreement, Gower-style mixed distance, rank correlation between fingerprints |
| Time series | sampling interval, length, gaps, stationarity tests, seasonality strength | spectral profile, autocorrelation at lags, trend and volatility summary | DTW on normalised series, feature-space distance |
| Text | language guess, length distribution, vocabulary size, token statistics | TF-IDF or sentence-embedding centroid (embedding model chosen in configuration) | cosine on centroids, Jensen-Shannon on token distributions |
| Image | count, resolution histogram, channel statistics, format mix | pretrained embedding centroid (model chosen in configuration) and simple colour and texture statistics | cosine on centroids, feature-space distance |

Embedding models for text and images are configuration choices, recorded in the
run configuration, and loaded from a local cache. The core never downloads a
model silently.

### 6.4 Research configuration

Every analysis run is defined by a configuration document (YAML or JSON), which
is validated against a schema and stored with the run:

```yaml
run:
  seed: 20260101
  modality_scope: per_modality        # or mixed_family_level
fingerprint:
  tabular: {version: v1, max_rows: 50000}
  time_series: {version: v1}
similarity:
  name: gower_mixed                   # any registered similarity
  params: {}
clustering:
  name: agglomerative_average         # or hdbscan, louvain (network communities)
hierarchy:
  name: agglomerative_cut_by_stability  # or fixed_height, divisive
  params: {min_stability: 0.8}
stability:
  method: row_bootstrap               # or column_subsample, both
  resamples: 100
layout:
  name: umap                          # or tsne, pca
  seed: 1
```

The registry maps each name to a function with a declared signature and version.
Adding a new similarity or clustering method is a new file that registers itself;
no core change is needed. The configuration hash is stored with every run, so a
run can be reproduced exactly from its record.

## 7. Database schema (PostgreSQL)

Core tables (names and key columns; types omitted for brevity):

- `users(id, email, created_at)`
- `workspaces(id, owner_id, name, created_at)`
- `collections(id, workspace_id, name, created_at)`
- `datasets(id, workspace_id, name, modality, created_at)`
- `dataset_versions(id, dataset_id, checksum_sha256 UNIQUE per dataset, format, row_count, column_count, storage_uri, source_kind, source_ref, state, error, created_at)`
- `collection_members(collection_id, dataset_version_id)`
- `profiles(dataset_version_id PK, profile_json, profile_version, created_at)`
- `fingerprints(dataset_version_id, fingerprint_version, components_json, vector_uri, PRIMARY KEY (dataset_version_id, fingerprint_version))`
- `jobs(id, kind, payload_json, state, attempts, lease_until, error, created_at, finished_at)`
- `analysis_runs(id, collection_id, config_json, config_hash, code_version, seed, state, started_at, finished_at, timings_json, stability_summary_json)`
- `run_datasets(run_id, dataset_version_id)`
- `similarities(run_id, a_id, b_id, value, uncertainty_low, uncertainty_high, method, PRIMARY KEY (run_id, a_id, b_id))` (large runs store the matrix as Parquet and keep only the top edges here)
- `hierarchy_nodes(run_id, node_id, parent_id, kind CHECK IN ('root','parent','child','leaf'), label, height, dataset_version_id NULL, PRIMARY KEY (run_id, node_id))`
- `communities(run_id, dataset_version_id, community_id, method)`
- `layouts(run_id, dataset_version_id, x, y, method)`
- `stability_scores(run_id, subject_kind, subject_key, score, resamples)`
- `exports(id, run_id, format, storage_uri, created_at)`

Indexes: on `(collection_id)` for runs, `(run_id, a_id)` and `(run_id, b_id)` for
similarities, `(run_id, parent_id)` for the tree. Row-level security by
workspace, enforced in the API layer and tested.

## 8. API (FastAPI, JSON)

All routes are under `/api/v1` and require authentication except health.

| Method and path | Purpose |
|---|---|
| `GET /health` | liveness |
| `POST /workspaces`, `GET /workspaces`, `PATCH /workspaces/{id}`, `DELETE /workspaces/{id}` | workspace CRUD |
| `POST /workspaces/{id}/collections`, `GET /collections/{id}` | collections |
| `POST /datasets/uploads` (multipart, chunked, size-limited) | start an upload, returns upload id |
| `POST /datasets/imports` (`{source, ref}`) | import from a connector |
| `GET /datasets/{version_id}` | state, profile summary, errors |
| `GET /datasets/{version_id}/profile` | full profile JSON |
| `GET /datasets/{version_id}/fingerprint` | components and vector |
| `POST /collections/{id}/members` | add dataset versions to a collection |
| `POST /collections/{id}/runs` (`{config}`) | start an analysis run; returns run id |
| `GET /runs/{id}` | state, config, timings, stability summary |
| `GET /runs/{id}/tree` | hierarchy nodes and edges (paged for large trees) |
| `GET /runs/{id}/network?threshold=` | edges above threshold, with communities |
| `GET /runs/{id}/layout` | 2D coordinates |
| `GET /runs/{id}/similarity?a=&b=` | one pair with uncertainty and components |
| `POST /runs/{id}/compare` (`{dataset_version_ids}`) | structured comparison |
| `GET /runs/{id}/search?q=` | search results |
| `POST /runs/{id}/exports` | build an export bundle, returns job |
| `GET /exports/{id}` | download |
| `GET /connectors` | list supported public sources and their parameters |
| `GET /configs/schema`, `POST /configs/validate` | configuration schema and validation |

Long operations (validation, profiling, runs, exports) return a job id and are
polled or streamed over Server-Sent Events at `GET /jobs/{id}/events`.

## 9. Visualization contract

The API returns graph data in one neutral format (nodes with ids, kinds, labels,
attributes; edges with ids, endpoints, weights, uncertainty), so D3 and Cytoscape
read the same objects. Layout is computed by the server for the landscape and
for the tree's coordinates when the tree is large; the client only handles
interaction. Trees above a configurable node count are paged by subtree.

## 10. Security and limits

- Upload size, row count and column count limits are configuration values with
  defaults, enforced before parsing.
- Files are parsed in a sandboxed worker with a memory cap and a timeout.
- Imported URLs must match an allowlist of connector hosts. No arbitrary fetch.
- Uploaded data is never executed; formulas in spreadsheets are read as text.
- Personal data: the profile can flag likely personal identifiers (email,
  phone, names) and the UI shows the flag. Exports exclude raw rows unless the
  user chooses to include them.
- Secrets (database URL, object storage keys) come from environment variables.

## 11. Testing strategy

- Unit tests per module with small fixtures generated in code (no external data).
- Property tests for the similarity functions (symmetry, range, identity).
- Golden tests: a run on a fixed fixture produces the same configuration hash,
  the same tree and the same stability summary across machines.
- A "no hardcoded datasets" test: scans core packages for known dataset names.
- API tests with a test database; contract tests for the graph format.
- Browser tests (Playwright) for the explorer: expand, collapse, select, search,
  switch views, export. The same checks run headless in CI.

## 12. Implementation plan (incremental, each step tested)

1. **Repository and tooling.** Package layout, lint, type checks, CI, test
   database, configuration schema. Tests: CI green on an empty app.
2. **Ingestion and validation** for tabular CSV and Parquet, with limits and
   checksums. Tests on generated fixtures and malicious inputs.
3. **Profiling** for tabular data. Tests on fixtures with known types and
   missingness.
4. **Fingerprinting** for tabular data, with named components. Tests for stable
   output across runs and for the component names.
5. **Similarity registry** with the first tabular similarity functions and
   property tests.
6. **Hierarchy and clustering** with two construction methods and their golden
   tests.
7. **Stability** (row bootstrap first). Tests that a fixed fixture gives a fixed
   stability score.
8. **Run orchestration** with the configuration hash and the job queue.
9. **API** for the endpoints in section 8 needed by steps 2 to 8.
10. **Web client, explorer tree view** driven by real run data, with its
    Playwright tests.
11. **Network and landscape views**, with the shared selection model.
12. **Compare, search and inspector.**
13. **Export bundles.**
14. **Other modalities** (time series, then text, then images), one at a time,
    each with its own pipeline tests.
15. **Public connectors** (OpenML, UCI, PMLB first), each with checksum and
    provenance tests.

Each step ends with a working, tested state. The research-side experiments
(hold-out benchmark, stability study) use the same modules, so the paper's
numbers and the product's numbers come from one code path.

## 13. What is out of scope for the first version

- Accounts with sharing between users (single-user workspaces first).
- Real-time collaboration.
- Cross-modality similarity scores (the limitation is shown, not solved).
- Hosted GPU embedding (embeddings run locally from a cache).

## 14. Decisions (defaults chosen; owner may change them)

These were open. The defaults below are chosen so that step 1 of the plan
can start. Each one is cheap to change before step 5 (the first API).

1. Authentication: none for the first release (single local user, bound to
   localhost). Accounts and OAuth are added in a later step, because a
   multi-user system needs its own security review. Default changed, not final.
2. Hosting: a self-hosted Docker Compose stack (PostgreSQL, API, worker,
   web). No public deployment until the security section (10) is implemented.
3. First public sources: PMLB (already used in the benchmark, fetched from
   GitHub), then OpenML and UCI in later steps. Each source is an adapter
   with a recorded SHA256 of the downloaded file.
4. Upload limits: 200 MB per file, 2,000,000 rows, 500 columns, for the
   tabular modality. Limits are configuration values, not constants.

Status: decisions recorded; implementation not started. Step 1 of section 12
is the next action.
