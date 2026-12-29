# Academic report V4 — output-only review

## Audit and architecture

The existing Unified V3 archive contains 29 figures (14 regional metric charts, seven provincial heatmaps, eight diagnostics), recorded prediction pairs, metrics, probabilities, configuration, model decisions and runtime/production evidence. It is hashed by the existing release preview/activation path. Replacing it or its verifier would invalidate approved evidence, so **do not replace, rename or edit it**. V4 is a separate, derived academic archive with its own manifest. The V3 archive and root-level legacy consumers remain supported unmodified.

The V4 Python module only imports pandas, NumPy, matplotlib, openpyxl and the standard library. It never imports or runs the training pipeline, fits a model, calls Supabase, or makes a production decision. It verifies every original V3 SHA, all recorded metric keys, date/horizon consistency, matched class/PM2.5 targets, per-row native probabilities and validation decision scores. Fixed-five macros use zero for absent denominators as in the original contract. Derived diagnostics do not rerank models. Regression predictors remain province-specific; classification remains pooled. The original training source digest is unchanged.

## Rebuild offline

Use an existing **V3 D+1–7** report ZIP. The original is always immutable. Use the same Python version as the pipeline and the presentation-only dependency file in a separate environment when rebuilding outside Colab.

```bash
python -m pip install -r training/requirements-report.txt
python -m training.academic_report_v4 SOURCE_V3.zip Esanairligence_Unified_Academic_V4_RUNID.zip
# A smaller profile:
python -m training.academic_report_v4 SOURCE_V3.zip provincial.zip --profile PROVINCIAL
# A single province, selected horizons and dataset:
python -m training.academic_report_v4 SOURCE_V3.zip custom.zip --profile CUSTOM \
  --include regional provincial time_series confusion excel html \
  --provinces TH-40 --horizons 1 3 7 --partitions validation --formats png svg
```

Options include profile, DPI (300–600), PNG/SVG, selected province IDs, horizons, partitions, time-series target-date window, timezone and 1–8 workers. The full data and original evidence always remain available: report chart scope does not affect any training configuration. BASIC and PROVINCIAL omit optional diagnostics; ACADEMIC_FULL is the default. Essential technical evidence cannot be disabled. V4 requires actual seven-horizon V3 data; older/missing-horizon archives are rejected instead of inventing data.

## Notebook and monthly job

The repository's notebook builder includes the new report module in the SHA-verified source bundle without adding it to the training source fingerprint. Cell 22 uses the original verifier and can rebuild by exact old Run ID without model training. Restart the session before loading a changed source bundle. Cell 22 settings are separate from Unified Training and release approvals. A distinct V4 file is cached under `academic_v4/`; the source hash and generator hash are verified before reuse. ORIGINAL_V3 remains available. The template still contains exactly 24 cells.

The monthly workflow adds an independent job consuming the original uploaded evidence artifact; no Supabase/service-role secrets are configured on the new job. It uses the same generator and exports a separate artifact. Existing retrain/activation logic, existing artifact, schedule and forecast job dependencies are unchanged. The new report job must be tested by normal review/CI; never manually trigger retraining/activation merely to verify output.

## File organization and traceability

* 01_Summary: offline HTML, 12-tab XLSX, experiment summary.
* 02_Regional_Evaluation: 14 metric charts, eight regional diagnostics, existing unique regional evidence CSVs.
* 03_Provincial_Evaluation: 20 provinces × two datasets × seven metrics = 280 individual charts.
* 04_Diagnostic_Analysis: 80 time-series files (separate horizon panels), 280 confusion matrix files (three methods per figure, counts and row percentages), 40 regression residual panels, two pooled confidence/reliability plots when probabilities exist; per-class, critical-class, baseline, seasonal and regression tables.
* 05_Prediction_Data: original compressed paired forecasts and true saved probabilities (byte-identical).
* 06_Training_Evidence: configuration, parameters, tuning, metrics, selection, walk-forward, original manifest and detailed file mapping.
* 07_Production_Evidence: original runtime parity, gate and evaluation-only review evidence.

Legacy images and the old HTML are superseded in V4, not removed from V3. The two selected-pair CSVs are derived duplicates: join the recorded province winner to the original regression pairs, copy the selected model column and compute prediction minus reference. V3 retains the byte-exact historical archive; V4 preserves source hashes and records the mapping. Some legacy summary tables are retained because they also contain regression-threshold and fixed-selection diagnostics not covered by the original candidate-only pairs; this is intentional. No source prediction or eligibility value is altered. The old rebuild script is retained as historical evidence and must be run against V3, not V4. Rebuild V4 using the new module.

## Limits and interpretation

* Training/evaluation timestamps are Not recorded when missing; report generation uses real Asia/Bangkok time. Chart labels use English province names (portable glyphs), HTML uses Thai/English.
* Historical test is retrospective, not independent prospective ground-station testing. Reference source comes from recorded configuration (Open-Meteo/CAMS in the December 23 archive).
* Origin-month seasonal groups use the existing classifier's Jan–Apr haze, May–Oct wet, Nov–Dec cool definition. Existing seasonal CV is carried forward, never refit. It is not assumed to be a daily observed burning indicator.
* The confidence diagnostic describes recorded probabilities and observed correctness; no recalibration. Counts are preserved, absent rows are not imputed.
* The workbook and HTML use the existing scores, not a new ranking. Registered/active model status is Not verified unless recorded by separate production receipts. V4 does not claim activation or independently certify production eligibility.
* Full report is intentionally substantially larger than V3 because 300 DPI plus hundreds of individual charts are requested. No automatic ZIP splitting. Use BASIC/PROVINCIAL/CUSTOM or SVG only according to needs.
* Offline report and unit checks do not establish live Colab/GitHub Actions execution; review the PR and test only the evaluation/report path before merging.
