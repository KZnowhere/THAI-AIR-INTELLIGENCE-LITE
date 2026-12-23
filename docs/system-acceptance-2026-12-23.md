# Esanairligence system acceptance · 23 December 2026

**Production retained.** This record describes the observed service and a reviewed change set in [PR #92](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/pull/92). It grants no registration, activation, staging or rollback approval. Times are Asia/Bangkok.

## SS01–SS04 · Versions and boundaries

| Component | Observed or tested version | Decision |
| --- | --- | --- |
| Supabase | 87 migrations through `20261101100352_add_daily_summary_reconciliation_audit_20261101` | Matched all version/name pairs. Captured remote statement checksums from the repository era separately from local SQL checksums. No remote SQL replay. |
| Forecast covariates | Table absent. The active schema has 42 ordered inputs. | Defer storage. The reviewed October SQL is in [proposals](../supabase/proposals/). The deployment queue is empty. |
| Edge | `daily-sync` v5, JWT verification enabled | Kept v5 at the owner's request. Proposed code is review-only, even if this PR is merged. |
| Serving | [`3c140299d3`](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/commit/3c140299d317297ebc567b2a640e3839b25afded) via [capabilities](https://northeastthailand-airquality.vercel.app/api/ml/capabilities) | The deployed runtime advertises D+1–7. The active classifier artifact supports D+1. |
| Colab | `unified-2026.12.23-v4`, 24 cells, built from [`1f21d93928`](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/commit/1f21d9392885c040e7f80a4bd361a28297c186bb) | Original backed up and verified. PREVIEW and LOCKED. Verified file content and generated cells offline. No new interactive Colab run was claimed. |
| Monthly training | Python 3.13 / NumPy 2.2.6 in the PR | Default branch at inspection still uses 3.12 / 1.26.4. Serving retains a separate lock. The trainer reads `training_daily_summary_v3`. |
| Tested changes | [`6a4c8ead0f`](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/commit/6a4c8ead0f2cff2691d9beee75429435d116d57b) · [CI](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/actions/runs/51331044954) | 70 Node tests, 149 pytest cases, 39 unittest cases, 2 Edge tests, build, type checking and disposable database rollback passed. |

The three additions to the remote inventory cover serving query optimization, removal of unused legacy training tables, and the daily-summary reconciliation audit. They remain history only. Never replay historical cleanup to reconcile a snapshot.

**Future Edge review.** The proposed implementation requires server authorization, retains cursor and freshness checks and only runs the daily pipeline for explicit POST requests with boolean `run_pipeline: true`. Validate every caller on staging before deploying. The optional collector ignores client flags and defaults off. Before enabling it, review a new forward migration, validate forecast-origin availability and retention, measure missing CAMS horizons, and test a staging backfill without mixing observations and forecasts. No new model inputs or cron jobs were enabled.

## SS05–SS06 · Monthly rehearsal and decision

Both jobs ran the pinned `training.unified_monthly --dry-run` entry point in temporary validation branches using the normal concurrency group. The first used [`3c140299d3`](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/commit/3c140299d317297ebc567b2a640e3839b25afded) and the second [`1f21d93928`](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/commit/1f21d9392885c040e7f80a4bd361a28297c186bb). The scheduler and the manual approval branch were not invoked. The one-time workflow files were removed after completion. The jobs retained aggregate log evidence only. They did not upload candidate binaries or private training data.

| Python / NumPy | Candidate run ID | Proposed regressors | Proposed classifiers | Held | Deactivate to fallback |
| --- | --- | ---: | ---: | ---: | ---: |
| [3.12 / NumPy 1.26.4](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/actions/runs/51327616690) | `04e68218-1918-4dfc-b78c-2e2f72c162aa` | 7 | 0 | 33 | 0 |
| [3.13 / NumPy 2.2.6](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/actions/runs/51328835037) | `e5436bc7-b125-4323-8808-32f782113490` | 7 | 0 | 33 | 0 |

Both previews verified QA and deployed runtime compatibility. All 20 provincial regression comparisons and the pooled classification comparison had seven horizons. The algorithm requires at least 30 complete post-fit origin dates. The classifier failed the paired comparison. Counts describe proposed actions, not activated models. The database check after both runs found zero registry rows and zero activation records for either preview or the Colab evaluation. The full preview plans were ephemeral, so these aggregate counts do not establish which individual provinces would switch.

The existing Colab evaluation `9616554c…` used [`21bd0849e6`](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/commit/21bd0849e6af4e59643160fdfd83efd65c50b570). The evaluation ZIP passed the Cell 22 manifest check. Its shared source, configuration, split and data fingerprints match both jobs. The three IDs are distinct. Matching aggregate counts do not prove per-province numerical identity. UUID-dependent reports and plan hashes should not be compared for equality. The evaluation alone cannot supply its original Cell 24 preview.

**Interpretation.** Equal-horizon validation selected XGBoost for 16 provinces and LightGBM for 4. RF-B scored 0.530 Macro F1 versus 0.460 for Logistic Regression. Each RF-B seasonal score was below 0.400 and D+7 validation Macro F1 was 0.484 against 0.500. Historical replay used Open-Meteo/CAMS references and was previously inspected. It cannot establish independent prospective accuracy. Retain the live classifier. No threshold was relaxed.

## SS07 · Issued forecast and rollback

- At 2026-12-23 19:35:36 the active run was `79d0e603…`. Its 40 unique slots were 15 XGBoost, 5 LightGBM and 20 pooled RF-B assignments. The 40 registry rows linked to 21 unique portable objects. Registry and artifact metadata agreed on the path, byte size and digest, and the corresponding Storage entries existed. This inventory check does not rehash every remote byte.
- The 01:30 forecast `b2c2e576…` was issued by [`6d7fbcf481`](https://github.com/KZnowhere/THAI-AIR-INTELLIGENCE-LITE/commit/6d7fbcf4812fb729baa954de199318c31433109d), before the later deployment. All 140 province/horizon pairs matched active regressors. There were 20 D+1 classifier outputs and 120 experimental D+2–7 threshold-derived classes, zero inconsistent rows and 0 open alerts.
- [Khon Kaen API](https://northeastthailand-airquality.vercel.app/api/forecast?province=TH-40) returned 168 hourly points and seven daily means of 13.63, 12.02, 11.89, 12.70, 14.21, 14.21 and 14.06 µg/m³ for 24–30 December. The [seven-day view](https://northeastthailand-airquality.vercel.app/forecast) showed the same seven dates and rounded P10–P90 intervals as Supabase. UI scope was one province. No live forecast write or replay was requested.
- Compared the four activation routine bodies against production after removing SQL comments and normalizing whitespace. The [rollback exercise](../supabase/tests/ss07-rollback.sql) used those repository functions on PostgreSQL 16 with synthetic candidates. It restored 40 exact registry IDs and timestamps, rejected a 39-action plan, incomplete class evidence and a repeated rollback. The database was disposable. No hosted staging branch was available, so neither this rehearsal nor the live read-only smoke test sets the approval flags for a candidate.

## SS08 · Reproducibility record

The project owner's PDF carries complete internal run IDs. Public notes abbreviate the private Colab, active model and forecast IDs.

| Component | SHA-256 |
| --- | --- |
| Colab notebook | `8ef4c96da1996ac7e40cf731759338f34093e57032c02ff763f69fcb17477c59` |
| Training requirements | `32ba430ee66e648655c8d079f0aacb2a72d5cbd0ce31555e1ebea5f2dee4df2f` |
| Shared Python source, 23 files | `f8660c855e8ef5389574e688ddf2008f843a7ce2100da6c056ef3ea16f7b1d7f` |
| Serving runtime | `13a4922fd6c0cdcf367f0ad2f6a4c83a8faaa96f7ca95e22a81d7cf7e4a9ec80` |
| Configuration | `fbb175c7975aeb9ffae5fe6de3f88bfb105543ff87a6dff4fa5e46667f5e7fd0` |
| Data fingerprint | `51e0cbdb49f1b46b9f2a993e8d3e7c4d0646d8812a8e499da5872b86ffc00683` |
| Split | `7b1817212e14194fe95e2927efa2542883a2f0b01e99bf79ace14ac1b962c96c` |
| Migration inventory | `336cb0f9909b34c0cd4878b7d4a6ad02839b932f8dfd35b9df457b01106ca5a1` |
| Deployed v5 index.ts | `c566cef9137fbf604cdd544192af9f4b11465655926beacb02cfc02057e03108` |
| Proposed index.ts | `c0f6707fe69b3d72335a6f0bf0ba4564465ccaf22f5abb24d3632b9b03d4a3da` |
| Colab evaluation ZIP | `da63e5dc7e21f1f343c86e134de8c9865dcb0865ca1283c05c8256ee7c6a7ead` |
| Python 3.12 report ZIP | `b237209a9be2354248ebb752c3843729d4b0b3ba8bb72b58dd3d6917ac1d387c` |
| Python 3.12 plan | `812cc8b7ba0ead48bfca4d9418a5c3444379283d38595b9efccbde4f980fe57f` |
| Python 3.13 report ZIP | `aa5112a6b5fdd443655d22017470ed4eae3024f1c908dba2bf19be5d2cae953d` |
| Python 3.13 plan | `ff5382de99ee21e757c3f4e685d555e54f500bbdf0e11c09d6dadbeae8307bf4` |

To reproduce the checks, use the tested revision and its training environment. Install the training requirements, then run the following from the repository root.

```bash
python -m training.environment
python -m pytest -q tests_py
python -m unittest discover -s tests -p 'test_*.py'
python -m scripts.check_unified_parity
node --test tests/migration-baseline.test.mjs
deno test --config supabase/functions/daily-sync/deno.json supabase/functions/tests
```

The synthetic parity exercise compared predictions, 1,764 metric rows, 42 inventory entries, 21 selection decisions and 40 actions. For a future scheduled run keep the three evidence files together. The [offline verifier](../scripts/verify_monthly_preview.py) added after the two rehearsals was exercised with synthetic evidence. Use [the read-only database query](../supabase/tests/ss07-observe.sql) for the current service snapshot. Use a fresh empty local PostgreSQL cluster for the rollback test.

**Release boundary.** Review and merge the repository changes separately. The scheduled monthly trigger remains 03:30 Bangkok on day 2. Keep Edge v5 and the current active run. Any future promotion requires a new reviewed run with its own complete preview, candidate-specific E2E and staging rollback evidence, and explicit operator approval.
