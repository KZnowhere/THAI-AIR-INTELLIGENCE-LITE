"""Shared PM2.5 report stages. Each instance owns a single training session."""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from training import unified_evaluation as _U_REPORT_MOD


class ReportStages:
    def _u_charts(self):
        specs = [
            (
                "regression",
                self.U_REG,
                [("mae", "MAE (µg/m³)"), ("rmse", "RMSE (µg/m³)"), ("r2", "R²")],
            ),
            (
                "classification",
                self.U_CLS,
                [
                    ("accuracy", "Accuracy"),
                    ("macro_precision", "Macro precision"),
                    ("macro_recall", "Macro recall"),
                    ("macro_f1", "Macro F1"),
                ],
            ),
        ]
        colors = ["#155A76", "#C45C27", "#78858E"]
        files = {}

        def save(fig, name):
            buffer = io.BytesIO()
            fig.savefig(
                buffer, format="png", dpi=150, facecolor="white", bbox_inches="tight"
            )
            files["figures/" + name + ".png"] = buffer.getvalue()
            plt.close(fig)

        labels = {
            "validation": "Validation",
            "historical_test": "Historical test · descriptive only",
        }
        for task, names, metrics in specs:
            reg = task == "regression"
            df = self.U_METRICS[self.U_METRICS.task.eq(task)]
            for key, label in metrics:
                direction = (
                    "lower is better" if key in ("mae", "rmse") else "higher is better"
                )
                if self.U_CONFIG["graphs"]:
                    for part in self.U_PARTS:
                        f = df[(df["partition"] == part) & (df.province_id == "ALL")]
                        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
                        ax.set_axisbelow(True)
                        ax.grid(axis="y", alpha=0.2)
                        for j, (model, color) in enumerate(zip(names, colors)):
                            a = f[f.model == model].sort_values("horizon")
                            ax.plot(
                                a.horizon,
                                a[key],
                                marker=["o", "s", "^"][j],
                                lw=2,
                                ls="--" if j == 2 else "-",
                                color=color,
                                label=model,
                            )
                        ax.set_xticks(range(1, 8), [f"D+{h}" for h in range(1, 8)])
                        ax.legend(loc="best", frameon=False)
                        if not reg:
                            ax.set_ylim(0, 1.05)
                        ax.spines[["top", "right"]].set_visible(False)
                        ax.set_ylabel(label)
                        ax.set_title(
                            f"{labels[part]}   |   {label}   ·   {direction}",
                            loc="left",
                            pad=24,
                            weight="bold",
                        )
                        ax.text(
                            0,
                            1.02,
                            "20 provinces   ·   "
                            + "D+1 through D+7"
                            + "   ·   Run "
                            + self.FRESH_RF_RUN_ID[:8],
                            transform=ax.transAxes,
                            fontsize=9,
                            color="#536775",
                        )
                        save(fig, f"{part}_{task}_{key}")
                if self.U_CONFIG["heatmaps"]:
                    fig, axs = plt.subplots(
                        2, 3, figsize=(16, 14), layout="constrained"
                    )
                    subset = df[df.province_id != "ALL"]
                    z = subset[key].dropna()
                    lo, hi = (float(z.min()), float(z.max())) if len(z) else (0.0, 1.0)
                    if hi <= lo:
                        hi = lo + 1e-06
                    norm = Normalize(lo, hi)
                    fig.suptitle(
                        f"{label} by province   ·   {direction}   |   Run {self.FRESH_RF_RUN_ID[:8]}",
                        weight="bold",
                    )
                    for row, part in enumerate(self.U_PARTS):
                        for col, model in enumerate(names):
                            ax = axs[row, col]
                            data = subset[
                                (subset["partition"] == part) & (subset.model == model)
                            ]
                            matrix = data.pivot(
                                index=self.U_P, columns="horizon", values=key
                            ).reindex(self.U_PROVINCES)
                            img = ax.imshow(
                                matrix,
                                cmap="viridis_r"
                                if key in ("mae", "rmse")
                                else "viridis",
                                norm=norm,
                                aspect="auto",
                            )
                            ax.set_xticks(
                                range(len(matrix.columns)),
                                ["D+" + str(h) for h in matrix.columns],
                            )
                            ax.set_yticks(range(len(matrix)), matrix.index, fontsize=8)
                            ax.set_title(
                                (
                                    "Validation"
                                    if row == 0
                                    else "Historical · descriptive"
                                )
                                + "\n"
                                + model,
                                fontsize=10,
                            )
                            for (i, j), v in np.ndenumerate(matrix.to_numpy()):
                                r, g, b, _ = img.cmap(norm(v))
                                ink = (
                                    "black"
                                    if 0.299 * r + 0.587 * g + 0.114 * b > 0.54
                                    else "white"
                                )
                                ax.text(
                                    j,
                                    i,
                                    f"{v:.2f}" if np.isfinite(v) else "–",
                                    color=ink if np.isfinite(v) else "black",
                                    fontsize=8,
                                    ha="center",
                                    va="center",
                                )
                    fig.colorbar(img, ax=axs, shrink=0.6, aspect=35)
                    save(fig, "province_" + task + "_" + key)
        return files

    def _u_package(self):
        figures = self._u_charts()
        if len(figures) != 14 * int(self.U_CONFIG["graphs"]) + 7 * int(
            self.U_CONFIG["heatmaps"]
        ):
            raise ValueError("Incomplete charts")
        names = [
            "configuration.json",
            "classification_parameters.json",
            "regression_parameters.json",
            "tuning.csv",
            "selection.csv",
            "selection_manifest.json",
        ]
        for part in self.U_PARTS:
            names.extend(
                [
                    part + "_metrics.csv",
                    part + "_regression_pairs.csv.gz",
                    part + "_classification_pairs.csv.gz",
                ]
            )
        data = {name: (self.U_REPORT / name).read_bytes() for name in names}
        extra = _U_REPORT_MOD.build_evidence(data, graphs=self.U_CONFIG["graphs"])
        if sum((n.endswith(".png") for n in extra)) != 8 * int(self.U_CONFIG["graphs"]):
            raise ValueError("Missing diagnostic figures")
        data.update(extra)
        data.update(figures)
        data["evidence/runtime_parity.csv"] = (
            pd.DataFrame([dict(candidate=k, **v) for k, v in self.U_INVENTORY.items()])
            .to_csv(index=False)
            .encode()
        )
        data["evidence/classification_gates.csv"] = (
            self._u_horizon_gates().to_csv(index=False).encode()
        )
        for audit in ("classification_walk_forward", "classification_support"):
            data["evidence/" + audit + ".csv"] = (
                self.U_REPORT / (audit + ".csv")
            ).read_bytes()
        data["evidence/seasonal_support.csv"] = self._rfb_support.to_csv(
            index=False
        ).encode()
        data["evidence/seasonal_cv.csv"] = (
            pd.concat([self._rfb_primary, self.U_LR_SEASONS], ignore_index=True)
            .to_csv(index=False)
            .encode()
        )
        data["evidence/production_review.json"] = self._u_json(
            dict(
                run_id=self.FRESH_RF_RUN_ID,
                production_mutated=False,
                phase="EVALUATION_ONLY",
                selection_sha256=self._U_SESSION["selection"],
                evaluation_code_sha256=self._U_REPORT_SHA,
                runtime=self.U_DEPLOYED,
                custom_preview_only=self.U_CUSTOM,
                source_qa=bool(self.v592_qa.get("passed")),
                production_source_parity=bool(
                    self.v592_qa.get("production_source_parity_verified")
                ),
                require_persistence_superiority=self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY,
                gates=[
                    "selected_validation_winner",
                    "supported_runtime",
                    "same_run_and_hashes",
                    "non_custom",
                    "quality_and_source_QA",
                    "native_parity",
                    "operator_approval",
                    "inactive_registration",
                    "storage_readback",
                    "runtime_E2E",
                    "staging_rollback",
                    "atomic_preflight_and_apply",
                    "active_readback",
                ],
                classification_gates=dict(
                    mean_seasonal_macro_f1_min=0.4,
                    validation_macro_f1_min=0.5,
                    validation_balanced_accuracy_min=0.45,
                    min_support_each_class_4_5=5,
                    min_validation_recall_each_class_4_5=0.35,
                ),
                classifier_evidence={
                    m.family: dict(
                        eligible_before_release_gates=m.global_eligible,
                        reasons=m.global_reasons,
                    )
                    for m in (self.classification, self.U_LOGISTIC)
                }
                if not self.U_CUSTOM
                else None,
                final_decision="See the Cell 24 Production Release preview for this Run ID. Evaluation does not authorize registration or activation.",
            )
        ).encode()
        data["evidence/rebuild.py"] = Path(_U_REPORT_MOD.__file__).read_bytes()
        data["evidence/selection_method.txt"] = (
            "Both residual models use validation calibration. Final refits use train + validation. The historical period never reranks candidates. Regression keeps D+1 release checks. Both classifiers require all 7 horizons to pass separately. Zero support contributes zero to fixed-five scores. Threshold detection uses >= class, per_class exact equality. Seasonal evidence uses the configured RF and Logistic profiles. Regression threshold is a reference only. Each CSV contains numeric ratios before rounding. Runtime parity is before downstream weather corrections. This ZIP contains no issued forecasts.".encode()
        )
        for part in self.U_PARTS:
            p = self._rfsg_parts[part][
                [self.U_P, "date", "target_date", self.U_H, self.U_CC]
            ].copy()
            for model, matrix in self.U_CLS_PROB[part].items():
                for j in self.U_LABELS:
                    p[f"{model}_prob_{j}"] = matrix[:, j - 1]
            data["evidence/" + part + "_probabilities.csv.gz"] = gzip.compress(
                p.to_csv(index=False).encode(), mtime=0
            )
        data["README.txt"] = (
            f"Esanairligence | {self.FRESH_RF_RUN_ID}\nValidation ranks two algorithms against a common persistence reference. Both residual models use validation calibration.\nRegression: equal-weight D+1 through D+7 MAE per province. Classification: equal-weight pooled fixed-five macro F1 over D+1 through D+7.\nA supported runtime is only one release requirement. Ranking does not change the website. CUSTOM runs cannot release.\nHistorical test: previously inspected, descriptive only. Open-Meteo/CAMS are model-derived reference values.\nEvery paired CSV includes the same targets for the two candidates and persistence. Missing R² means constant targets.\nFor class scores, absent classes contribute zero to the fixed-five macro average. Check class support before interpreting recall.\nOpen SUMMARY_TH.html. Inspect evidence/classification_gates.csv for both classifiers and all seven days. See evidence/decision_trace.csv, fixed_selection_replay.csv and production_review.json. No model weights or credentials are included.\n".encode()
        )
        expected = {n: self._u_sha(blob) for n, blob in data.items()}
        data["manifest.json"] = self._u_json(
            dict(
                run_id=self.FRESH_RF_RUN_ID,
                sha256=expected,
                charts=sum((n.endswith(".png") for n in data)),
                schema="unified-evaluation-v3",
            )
        ).encode()
        dest = self.U_ROOT / ("Esanairligence_Unified_" + self.FRESH_RF_RUN_ID + ".zip")
        tmp = dest.with_suffix(".tmp")
        with zipfile.ZipFile(
            tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
        ) as z:
            for name, blob in data.items():
                z.writestr(name, blob)
        with zipfile.ZipFile(tmp) as z:
            if (
                z.testzip()
                or set(z.namelist()) != set(data)
                or any((self._u_sha(z.read(k)) != v for k, v in expected.items()))
            ):
                raise ValueError("Incomplete export")
        tmp.replace(dest)
        print(
            "Report ready",
            dest,
            "| charts:",
            sum((n.endswith(".png") for n in data)),
            "| model weights excluded",
        )
        if self.interactive and self.U_CONFIG["graphs"]:
            from IPython.display import Image

            for key in [
                "validation_regression_mae",
                "validation_classification_macro_f1",
            ]:
                self.display(Image(data=figures["figures/" + key + ".png"], width=720))
        return dest

    def report(
        self,
    ):
        self._u_verify_selection()
        self._U_REPORT_SHA = self._u_sha(Path(_U_REPORT_MOD.__file__).read_bytes())
        self.U_ZIP = self._u_package()
        self._U_SESSION.update(
            phase="reported", zip_sha=self._u_sha(self.U_ZIP.read_bytes())
        )
