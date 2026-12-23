# Unified evaluation and serving

The [Unified v4 notebook](unified-training.md) exports 20 pairs of residual regressors and two pooled classifiers. The forecast service only reads active registry rows. The report and the winner list have no authority to activate a model.

| Task | Candidate | Serving scope |
| --- | --- | --- |
| Regression | Existing residual LightGBM or `xgboost-pm25-residual-v1` | One choice per province, direct D+1 through D+7 |
| Classification | `rf-b-grid-no-smote-v1` or `logistic-regression-aqi-pooled-v1` | One regional winner for D+1 through D+7 |

## Seven-day classification

Train one regional model per algorithm with the horizon as a numeric feature. The frozen RF-B profile stays fixed. Its grid is diagnostic. The Logistic scaler and C search use purged training folds. Both candidates use the same origin keys. The historical period may have fewer target observations at the end for longer horizons.

A new classifier must carry the explicit pooled-d1-d7-v1 contract and matching trained horizons in the registry and artifact. The registry must also confirm validation for all seven horizons. Legacy classifiers remain D+1 only even if a historical registry entry lists more days. Regression thresholds supply missing or unsupported classifications. Regional cells display the classification source per day. The numeric AQI still comes from the forecast concentration.

Inspect evidence/classification_gates.csv for both models and all days. Each day must pass seasonal mean Macro F1 ≥ .40, validation Macro F1 ≥ .50, fixed-five balanced accuracy ≥ .45, validation recall ≥ .35 for each of classes 4 and 5, and at least five observations of each critical class in each holdout. A failed day holds the whole pooled winner. Check the existing persistence policy separately. Compare the validation-selected regressor converted to classes with both direct classifiers and persistence in evidence/pooled_classification.csv. This conversion precedes downstream weather corrections.

Deploy the reviewed runtime before using the new registration flow. The capability endpoint must return the right evaluator digest, build and contract. A training preview may run earlier. Repeat Cells 20–24 in PREVIEW after a deployment change. Keep the previous active model until a separate approved registration, staging E2E, rollback exercise and activation. A release from a D+1 notebook cannot upgrade old artifacts to seven days.

## Runtime contract

The new families use `esanairligence-unified-v2` in compressed JSON. XGBoost uses numeric gbtree splits, zero initial bias, a squared-error objective, float32 comparisons and accumulation, then the fitted correction to persistence. Logistic Regression uses the training scaler, coefficient matrix, intercepts and ordered class IDs with normalized probabilities. Missing classes receive zero probability. The server uses NumPy and never loads joblib.

The same evaluator source is embedded in Colab and its SHA-256 is advertised by `/api/ml/capabilities`. Refresh the embedded source and its digest together when changing the evaluator. A new family remains on hold if the checked build cannot be verified. Old v1 challenger previews have no deployment binding. Train a fresh v4 preview to produce run-bound artifacts. Keep existing tree and legacy models readable for rollback.

A failed regressor uses the existing recent-observation mean fallback. Classifier failures and unsupported horizons use the regression-derived class. Fallback rows omit identifiers for the model that did not serve. Existing weather adjustments and clipping still apply after model evaluation. The monthly job can evaluate new active families as champions. The monthly schedule uses the shared training stages in preview mode.

## Review a run

1. Start the notebook with PREVIEW and LOCKED. Retain the exact training UUID and inspect SUMMARY_TH.html, the selection manifest and evidence files. Both residual candidates use validation for calibration. Rank by equal-weight validation MAE across the seven horizons in each province and the equally weighted mean of seven fixed-five regional validation Macro F1 scores. Keep the original on ties. The historical period has been inspected previously. Treat it as descriptive with the existing release checks, never rerank on it.
2. Check the deployed capability fingerprint and build, canonical source parity, candidate-specific metrics, native parity and the 40 actions in the separate preview ZIP. The current baseline waiver remains explicit in the evidence. CUSTOM is preview-only. A held winner retains the prior model or fallback. If the deployment changes, repeat selection and preview in the same training session.
3. For an authorized release use the exact reviewed ID and the existing manual workflow in Cells 02, 02A and 24. REGISTER only creates inactive entries. Verify registry identity, artifact counts and storage checksums. Before ACTIVATE, exercise real staging E2E and rollback, then provide the two existing attestations. Check the activation receipt and active-row readback. Preserve the activation ID for the existing rollback RPC.
4. Verify the actual issued forecasts separately against later references. Do not equate a replay, local parity test or a mock activation with a production measurement.

## Reproduce an older evaluation

Install the offline training dependencies and Matplotlib. Run from the repository root.

```sh
python -m training.unified_evaluation input-v1.zip evaluation-v2.zip
python -m pytest -q tests_py/test_unified_runtime.py tests_py/test_unified_evaluation.py
```

The replay checks ZIP integrity, paired row keys, validation decisions and run identity. It preserves original runtime flags and adds the selected-prediction replay, class confusion counts, threshold detection and high-PM errors. Missing deployment receipts, fold evidence and prediction probabilities cannot be reconstructed from the v1 summary. Model files and authentic run data stay outside Git.
