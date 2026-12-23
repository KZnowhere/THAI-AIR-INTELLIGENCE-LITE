# Unified PM2.5 training

The 24-cell Colab and the monthly job call the same Python stages. The notebook embeds a pinned copy of the Python files in this repository. A commit to GitHub does not silently change an existing Drive notebook. Check the source SHA-256, configuration SHA-256, split SHA-256 and semantic data fingerprint before comparing runs. UUIDs and archive byte checksums normally differ.

| Work | Shared code | Evidence |
| --- | --- | --- |
| UT01 | `unified_data.py` | Bangkok-local cutoff, DB-only daily records, hourly reconciliation, trusted source and lineage, 20 provinces, chronological split with two 7-day gaps |
| UT02 | `unified_config.py`, `unified_source.py` | Form defaults, seed, versions, feature order, configuration and source hashes |
| UT03 | `unified_lightgbm.py`, `unified_regression.py` | Frozen residual LightGBM including TH-32/41 and TH-34 policies, XGBoost, persistence, 20 pairs of regressors |
| UT04 | `unified_classification.py` | Pooled RF-B and scaled Logistic Regression, purged folds, seasonal diagnostics and 14 horizon gates |
| UT05 | `unified_selection.py`, `unified_report.py`, `unified_evaluation.py`, `unified_verify.py` | 1,764 metric rows, 21 choices, 42 portable parity checks, 29 figures when graphs and heatmaps are on, manifest and paired files |
| UT06 | `unified_promotion.py`, `unified_release.py` | Matched post-fit comparisons and 40 proposed registry actions, reviewed registration, atomic activation and readback |
| UT07 | `unified_pipeline.py`, `unified_monthly.py` | Same pipeline from the scheduled job, two evidence ZIPs and a monthly JSON decision |
| UT08 | `tests_py/test_unified_pipeline.py` | Reproducible bundle, stage order, canonical data, temporal boundaries, selection, promotion and approval tests |

## Run offline checks and build the notebook

Use a fresh Python 3.13 environment from the repository root. The installation and tests below do not need database credentials.

```bash
python -m pip install -r training/requirements.txt
python -m pytest -q tests_py
python -m training.build_unified_notebook train_models_pm25.ipynb --revision "$(git rev-parse HEAD)"
```

Build from a clean checkout. The builder writes a new path and refuses to overwrite a file. Edit the Python stages, then rebuild the notebook. The template only supplies the UI, runtime setup, and calls into those stages. Cell 01 can require a session restart after installing the pinned packages. Use Python 3.13 and NumPy 2.2.6 for both Colab and the monthly job. The builder reads `training/.python-version` and `training/requirements.txt`. Run `python -m training.environment` before training. Inference retains its separate lightweight dependencies. Only `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` are required in Colab Secrets. Do not put credentials in a cell or JSON settings.

## Training and decisions

Use Cells 02 and 02A with PREVIEW and LOCKED, then choose settings in Cell 12. The notebook keeps the separate historical charts and report download. The CLI reads a JSON object of Cell 12 overrides via `--settings`. Changing the training settings requires a fresh preview. Every run gets an independent UUID. Both runners read `training_daily_summary_v3` and verify the live continuation against hourly observations and the stored daily summary. They never repair production observations during training.

Validation and historical test each contain 365 **origin** days. The latest origins may have fewer mature targets for longer horizons. Validation ranks the regressors per province by equal-horizon MAE and the pooled classifiers by equal-horizon fixed-five Macro F1. Ties keep the original algorithm. Persistence remains visible. The frozen RF grid is diagnostic. The historical test has been inspected previously and can veto a release. It cannot rerank candidates or establish prospective accuracy.

The paired comparison replays active portable artifacts on the same canonical feature vectors. The comparison starts strictly after the latest target used by either final refit. It takes up to 365 complete origins, requiring at least 30 for each comparison. This is a minimum evidence policy, not a statistical significance test. The pooled comparison requires complete data for all provinces. A legacy classifier contributes D+1 only. Other horizons use the active regression threshold where verifiable. A missing or unverifiable incumbent artifact, missing fit boundary, insufficient support, tie or regression in performance retains the incumbent. A genuinely empty task has no incumbent comparison and still requires the release gates. Classifier release is all 20 provinces together. Regression decisions are provincial. Replay measures model outputs before downstream weather corrections. Verify actual issued forecasts separately.

## Monthly operation

The scheduled workflow runs at 03:30 Bangkok time on day 2. It always previews. The old v6 launcher remains available for legacy work and is no longer the scheduled entry point. The default CLI command below reads the real database. It creates private snapshots and fitted artifacts locally. Use a new output directory on each invocation.

```bash
python -m training.unified_monthly --dry-run --artifact-dir training/artifacts
```

Only the report ZIP, preview ZIP and `monthly_promotion.json` under `evidence/` are uploaded. Never upload the private folder or use a downloaded pickle for deployment. A scheduled preview cannot authorize a later run. Use Colab for interactive review and see [the release steps](unified-runtime.md).

### Optional supervised run on GitHub

Keep `PM25_REVIEW_ENABLED` unset unless the private `model-artifacts/approvals/` prefix is restricted to authorized release operators. Storage permissions are the trust boundary. The reviewer field identifies the operator for the audit and is not an authentication mechanism. The training job never creates its own approvals.

With the repository variable explicitly set to `true`, a manual dispatch from main with `dry_run=false` may wait for approval. The job prints its new run ID, plan digest, comparisons and actions. The operator can decline by leaving the receipt absent. Each step times out after 30 minutes. For an approved plan, the operator supplies `approvals/<run_id>/register.json` in the private bucket.

```json
{"mode":"REGISTER","approval":"APPROVED","reviewer":"<operator>","run_id":"<uuid>","plan_sha256":"<reviewed digest>"}
```

Only after inactive registration and real runtime E2E and staging rollback checks, the operator can supply `approvals/<run_id>/activate.json` with references to both results.

```json
{"mode":"ACTIVATE","approval":"APPROVED","reviewer":"<operator>","run_id":"<same uuid>","plan_sha256":"<same reviewed digest>","runtime_e2e":{"status":"VERIFIED","evidence":"<receipt reference>"},"staging_rollback":{"status":"VERIFIED","evidence":"<receipt reference>"}}
```

The acknowledgements are operator attestations. The code checks the receipt fields and binding. It does not execute those external tests. Registration alone leaves active models unchanged. Before activation the runner verifies registry rows, portable checksums, active state and the atomic plan. A readback failure after a returned activation ID requests rollback. If a write times out with an unknown outcome, inspect the registry and activation ledger before retrying. The dependent forecast job requires an activation receipt and a successful readback.

## Reproduce the offline parity check

Run `python -m scripts.check_unified_parity` from the project root in the training environment. It starts two Python workers and requires more time and memory than the unit tests. One uses the freshly built notebook bundle in isolation, the other the monthly runner. The fixture supplies identical synthetic splits, reduced tree counts and a mocked runtime capability response. It compares model output arrays, the metric table without UUIDs, decisions and the proposed release actions exactly. It makes no network requests. The database reconciliation is tested separately. A passing check does not grant production approval.

### Verify dry-run evidence offline

Keep the monthly decision JSON, evaluation ZIP and Cell 24 preview ZIP together.
From the exact source checkout used for the run, execute
`python -m scripts.verify_monthly_preview training/artifacts/evidence`.
The scheduled preview path also performs this check before reporting success.
It reads no credentials and does not issue approval receipts. It verifies the
evaluation manifest, selection digest and plan bindings, all 40 unique actions,
paired evidence for proposed replacements, and locked release controls.
A valid HOLD is a successful check. An evaluation ZIP alone cannot establish
the plan or the active run. For an independent read-only registry and forecast
snapshot run `supabase/tests/ss07-observe.sql` with an authorized database reader.
The rollback exercise in `supabase/tests/ss07-rollback.sql` is restricted to a
fresh local PostgreSQL cluster and rolls back its entire fixture.
