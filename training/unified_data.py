"""Shared PM2.5 data stages. Each instance owns a single training session."""

from __future__ import annotations

import hashlib
import io
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from training.dual_model_config import (
    POOLED_FEATURE_COLUMNS,
    SOURCE_FEATURE_COLUMNS,
)
from training.pm25_classes import CLASS_IDS, classes_for_pm25
from training.train_pooled_models import (
    build_pooled_examples,
    fetch_province_metadata,
    pooled_chronological_split,
)


class DataStages:
    def _exact_lag(self, frame, days):
        result = np.full(len(frame), np.nan, dtype=float)
        for _, positions in frame.groupby("province_id", sort=False).groups.items():
            positions = list(positions)
            province = frame.loc[positions]
            lookup = province.set_index("date")["pm25_mean"]
            result[positions] = (
                (province["date"] - pd.Timedelta(days=days))
                .map(lookup)
                .to_numpy(dtype=float)
            )
        return result

    def _rebuild_leakage_safe_daily_features(self, frame, province_metadata):
        rebuilt = (
            frame.sort_values(["province_id", "date"])
            .drop_duplicates(["province_id", "date"], keep="last")
            .reset_index(drop=True)
        )
        for days in range(1, 8):
            rebuilt[f"_pm25_lag_{days}d"] = self._exact_lag(rebuilt, days)
        rebuilt["pm25_lag_1d"] = rebuilt["_pm25_lag_1d"]
        rebuilt["pm25_lag_3d"] = rebuilt["_pm25_lag_3d"]
        rebuilt["pm25_lag_6d"] = rebuilt["_pm25_lag_6d"]
        rebuilt["pm25_lag_7d"] = rebuilt["_pm25_lag_7d"]
        rebuilt["pm25_roll3"] = rebuilt[
            ["pm25_mean", "_pm25_lag_1d", "_pm25_lag_2d"]
        ].mean(axis=1, skipna=False)
        rebuilt["pm25_roll7"] = rebuilt[
            ["pm25_mean", *[f"_pm25_lag_{days}d" for days in range(1, 7)]]
        ].mean(axis=1, skipna=False)
        coordinates = province_metadata.set_index("province_id")[["lat", "lon"]]
        neighbor_ids = {}
        for province_id in coordinates.index:
            delta = coordinates - coordinates.loc[province_id]
            distance = np.square(delta["lat"]) + np.square(delta["lon"])
            neighbor_ids[province_id] = tuple(
                distance.drop(province_id).nsmallest(3).index
            )
        pivot = rebuilt.pivot(index="date", columns="province_id", values="pm25_mean")
        regional_mean = pivot.mean(axis=1)
        neighbor_lookup = {}
        for province_id, neighbors in neighbor_ids.items():
            neighbor_lookup[province_id] = pivot.reindex(columns=list(neighbors)).mean(
                axis=1
            )
        rebuilt["regional_pm25_avg"] = rebuilt["date"].map(regional_mean)
        rebuilt["neighbor_pm25_avg"] = [
            neighbor_lookup[province_id].get(date, np.nan)
            for province_id, date in zip(
                rebuilt["province_id"], rebuilt["date"], strict=True
            )
        ]
        rebuilt["month"] = rebuilt["date"].dt.month.astype(int)
        rebuilt["day_of_week"] = rebuilt["date"].dt.dayofweek.astype(int)
        rebuilt["is_burning_season"] = rebuilt["month"].isin((1, 2, 3, 4)).astype(float)
        rebuilt["is_dry_season"] = (
            rebuilt["month"].isin((11, 12, 1, 2, 3, 4)).astype(float)
        )
        day_of_year = rebuilt["date"].dt.dayofyear.to_numpy(dtype=float)
        rebuilt["day_of_year_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
        rebuilt["day_of_year_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
        return rebuilt.drop(columns=[f"_pm25_lag_{days}d" for days in range(1, 8)])

    def _bounded_database_windows(self, start_date, end_date, days=365):
        cursor = pd.Timestamp(start_date).normalize()
        final = pd.Timestamp(end_date).normalize()
        while cursor <= final:
            window_end = min(cursor + pd.Timedelta(days=days - 1), final)
            yield (cursor, window_end)
            cursor = window_end + pd.Timedelta(days=1)

    def _fetch_observed_rows_bounded(self, sb, province_ids):
        columns = [
            "province_id",
            "date",
            "trusted_hours",
            "trusted_sources",
            "data_origin",
            "lineage_version",
            "air_request_id",
            "weather_request_id",
            "fetched_at",
            *SOURCE_FEATURE_COLUMNS,
        ]
        fetch_start = pd.Timestamp(self.ARCHIVE_START_DATE).normalize()
        fetch_end = self.OBSERVATION_CUTOFF_DATE
        if fetch_end < fetch_start:
            raise RuntimeError("Finalization cutoff precedes historical archive start")
        rows = []
        request_count = 0
        for province_id in province_ids:
            province_rows = 0
            for window_start, window_end in self._bounded_database_windows(
                fetch_start, fetch_end
            ):
                start_iso = window_start.date().isoformat()
                end_iso = window_end.date().isoformat()
                page = None
                for attempt in range(1, self.DB_FETCH_MAX_ATTEMPTS + 1):
                    try:
                        page = (
                            sb.table(self.OBSERVED_VIEW)
                            .select(",".join(columns))
                            .eq("province_id", province_id)
                            .gte("date", start_iso)
                            .lte("date", end_iso)
                            .execute()
                            .data
                            or []
                        )
                        break
                    except Exception as exc:
                        retryable = (
                            "57014" in str(exc)
                            or "statement timeout" in str(exc).lower()
                        )
                        if not retryable or attempt >= self.DB_FETCH_MAX_ATTEMPTS:
                            raise
                        delay = self.DB_FETCH_RETRY_BASE_SECONDS * 2 ** (attempt - 1)
                        print(
                            f"[DB] {province_id} {start_iso}..{end_iso} timed out; retry {attempt}/{self.DB_FETCH_MAX_ATTEMPTS} in {delay:.0f}s",
                            flush=True,
                        )
                        time.sleep(delay)
                rows.extend(page)
                province_rows += len(page)
                request_count += 1
            print(
                f"[DB] loaded {province_id}: {province_rows} rows through {fetch_end.date().isoformat()}",
                flush=True,
            )
        if not rows:
            raise RuntimeError(f"{self.OBSERVED_VIEW} returned no usable rows")
        frame = pd.DataFrame(rows)
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        if (
            frame["date"].isna() | (frame["date"] > self.OBSERVATION_CUTOFF_DATE)
        ).any():
            raise RuntimeError(
                "DB fetch returned dates beyond immutable finalization cutoff"
            )
        for column in (*SOURCE_FEATURE_COLUMNS, "trusted_hours"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.sort_values(["province_id", "date"]).reset_index(drop=True)
        frame["pm25_lag_6d"] = frame.groupby("province_id", sort=False)[
            "pm25_mean"
        ].shift(6)
        day_of_year = frame["date"].dt.dayofyear.to_numpy(dtype=float)
        frame["day_of_year_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
        frame["day_of_year_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
        frame.attrs["database_fetch_strategy"] = "province_date_windows"
        frame.attrs["database_fetch_window_days"] = self.DB_FETCH_WINDOW_DAYS
        frame.attrs["database_fetch_requests"] = request_count
        frame.attrs["data_finalization_lag_days"] = (
            self.OBSERVATION_FINALIZATION_LAG_DAYS
        )
        frame.attrs["observation_cutoff_date"] = (
            self.OBSERVATION_CUTOFF_DATE.date().isoformat()
        )
        return frame

    def _v580_clean_db_rows(self, raw):
        required = {
            "province_id",
            "date",
            "trusted_hours",
            "trusted_sources",
            "data_origin",
            "pm25_mean",
            "temp_mean",
            "humidity_mean",
            "wind_speed_mean",
            "precip_total",
        }
        missing = required.difference(raw.columns)
        if missing:
            raise RuntimeError(
                f"v5.8 DB-only missing required columns: {sorted(missing)}"
            )
        frame = raw.copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
        today = self._OBSERVATION_RUN_LOCAL_TODAY
        allowed_sources = set(self.ALLOWED_SOURCES)

        def _valid_sources(sources):
            return (
                isinstance(sources, (list, tuple))
                and bool(sources)
                and set((str(v).lower() for v in sources)).issubset(allowed_sources)
                and ("synthetic" not in [str(v).lower() for v in sources])
            )

        invalid = frame.loc[
            ~frame["data_origin"].isin(self.V580_ALLOWED_ORIGINS)
            | ~frame["trusted_sources"].map(_valid_sources)
            | ~np.isfinite(pd.to_numeric(frame["trusted_hours"], errors="coerce"))
            | (
                pd.to_numeric(frame["trusted_hours"], errors="coerce")
                < self.V580_MIN_TRUSTED_HOURS
            )
            | (frame["date"].isna() | (frame["date"] > self.OBSERVATION_CUTOFF_DATE))
            | (frame["date"] >= today)
            | ~np.isfinite(pd.to_numeric(frame["pm25_mean"], errors="coerce"))
            | (pd.to_numeric(frame["pm25_mean"], errors="coerce") < 0)
        ]
        if not invalid.empty:
            raise RuntimeError(
                f"v5.8 DB source/coverage audit rejected {len(invalid)} records: "
                + str(
                    invalid[["province_id", "date", "data_origin"]]
                    .head(5)
                    .to_dict("records")
                )
            )
        if frame.duplicated(["province_id", "date"]).any():
            raise RuntimeError("v5.8 DB view returned duplicate province-day records")
        if set(frame["province_id"].unique()) != set(self.context_provinces):
            raise RuntimeError("v5.8 incomplete province coverage in training view")
        archive = frame[frame["date"] <= pd.Timestamp(self.V580_ARCHIVE_END_DATE)]
        continuation = frame[frame["date"] > pd.Timestamp(self.V580_ARCHIVE_END_DATE)]
        if archive.empty or continuation.empty:
            raise RuntimeError("v5.8 historical archive or continuation segment absent")
        if frame["lineage_version"].isna().any() or frame["fetched_at"].isna().any():
            raise RuntimeError(
                "v5.8 missing source lineage version or ingestion timestamp"
            )
        if (
            archive["air_request_id"].isna().any()
            or archive["weather_request_id"].isna().any()
        ):
            raise RuntimeError(
                "v5.8 historical archive lacks original Open-Meteo/CAMS request lineage"
            )
        for pid in self.context_provinces:
            part = frame.loc[frame["province_id"] == pid]
            span = (part["date"].max() - part["date"].min()).days
            if span < self.V580_MIN_DATA_YEARS * 365:
                raise RuntimeError(f"v5.8 insufficient three-year span for {pid}")
            freshness = (today - part["date"].max()).days
            if freshness > self.V580_MAX_DATA_STALENESS_DAYS:
                raise RuntimeError(f"v5.8 {pid} observations stale by {freshness} days")
            for boundary in ("2025-07-18", "2025-07-19"):
                if not (part["date"] == pd.Timestamp(boundary)).any():
                    raise RuntimeError(
                        f"v5.8 {pid}: archive/continuation boundary {boundary} missing"
                    )
        numeric_weather = [
            "temp_mean",
            "humidity_mean",
            "wind_speed_mean",
            "precip_total",
        ]
        for name in numeric_weather:
            if not np.isfinite(pd.to_numeric(frame[name], errors="coerce")).all():
                raise RuntimeError(f"v5.8 nonfinite meteorological field: {name}")
        return frame.sort_values(["province_id", "date"]).reset_index(drop=True)

    def _cr_fetch_with_retries(self, builder, label, attempts=3):
        for attempt in range(attempts):
            try:
                return builder().execute().data or []
            except Exception as exc:
                if attempt == attempts - 1:
                    raise RuntimeError(
                        f"Canonical source read failed at {label}: {exc}"
                    ) from exc
                time.sleep(min(2**attempt * 2, 8))
        raise AssertionError("unreachable")

    def _cr_read_hourly(self, sb, start_date, end_date, province_ids, window_days=10):
        """Read an entire timestamped source window with fail-closed pagination."""
        rows = []
        start_day = pd.Timestamp(start_date).date()
        end_day = pd.Timestamp(end_date).date()
        cursor = start_day
        while cursor <= end_day:
            stop = min(end_day, cursor + timedelta(days=window_days - 1))
            begin_iso = datetime.combine(
                cursor, datetime.min.time(), tzinfo=self._CR_BANGKOK
            ).isoformat()
            end_iso = datetime.combine(
                stop + timedelta(days=1),
                datetime.min.time(),
                tzinfo=self._CR_BANGKOK,
            ).isoformat()
            max_rows = len(province_ids) * window_days * 48
            window_rows = []
            for page in range(max_rows // 900 + 2):
                page_rows = self._cr_fetch_with_retries(
                    lambda: (
                        sb.table("air_quality_hourly")
                        .select("id,province_id,observed_at,pm25,source,created_at")
                        .eq("source", self._CR_SOURCE)
                        .in_("province_id", list(province_ids))
                        .gte("observed_at", begin_iso)
                        .lt("observed_at", end_iso)
                        .order("observed_at")
                        .order("province_id")
                        .order("id")
                        .range(page * 900, page * 900 + 899)
                    ),
                    f"hourly {cursor}..{stop} page={page}",
                )
                window_rows.extend(page_rows)
                if len(page_rows) < 900:
                    break
            else:
                raise RuntimeError(
                    f"Canonical hourly pagination exceeded max for {cursor}..{stop}"
                )
            if len(window_rows) > max_rows:
                raise RuntimeError(
                    f"Unreasonable hourly row count {len(window_rows)} in {cursor}..{stop}"
                )
            rows.extend(window_rows)
            print(
                f"[Canonical] hourly {cursor}..{stop}: {len(window_rows)} rows",
                flush=True,
            )
            cursor = stop + timedelta(days=1)
        return pd.DataFrame(
            rows,
            columns=[
                "id",
                "province_id",
                "observed_at",
                "pm25",
                "source",
                "created_at",
            ],
        )

    def _cr_read_daily_summary(self, sb, start_date, end_date, province_ids):
        rows = []
        for province_id in province_ids:
            for page in range(50):
                page_rows = self._cr_fetch_with_retries(
                    lambda: (
                        sb.table("daily_summary")
                        .select("province_id,date,pm25_mean,hours_available,updated_at")
                        .eq("province_id", province_id)
                        .gte("date", str(start_date))
                        .lte("date", str(end_date))
                        .order("date")
                        .range(page * 900, page * 900 + 899)
                    ),
                    f"daily_summary {province_id} page={page}",
                )
                rows.extend(page_rows)
                if len(page_rows) < 900:
                    break
            else:
                raise RuntimeError(
                    f"Canonical daily_summary pagination exceeded for {province_id}"
                )
        return pd.DataFrame(
            rows,
            columns=[
                "province_id",
                "date",
                "pm25_mean",
                "hours_available",
                "updated_at",
            ],
        )

    def _cr_reconcile_frames(
        self,
        raw_db,
        hourly_raw,
        daily_summary_raw,
        *,
        tolerance=0.01,
        maximum_correction_delta=5.0,
        expected_source="open-meteo",
        expected_hours=24,
        live_origin="supabase-trusted-hourly-v2",
    ):
        """Deterministic source/timestamp/aggregation validation, WITHOUT DB writes.

        Raw V3 dataset is retained. Corrections apply to a separate copy only when
        every rule passes; unresolved rows stop training. The archival segment remains
        unchanged and is identified as lineage-verified, not hour-by-hour verified.
        """
        if raw_db.empty:
            raise ValueError("Canonical input contains no daily observations")
        full = raw_db.copy(deep=True)
        full["date"] = pd.to_datetime(full["date"], errors="raise").dt.normalize()
        if full.duplicated(["province_id", "date"]).any():
            raise ValueError(
                "Canonical V3 daily input contains duplicate province-days"
            )
        live = full[full["data_origin"].eq(live_origin)].copy()
        if live.empty:
            raise ValueError("Canonical input lacks live continuation")
        live["local_date"] = live["date"].dt.date
        source_daily = daily_summary_raw.copy(deep=True)
        source_daily["local_date"] = pd.to_datetime(
            source_daily["date"], errors="raise"
        ).dt.date
        source_daily = source_daily.rename(
            columns={
                "pm25_mean": "stored_daily_mean",
                "hours_available": "stored_daily_hours",
                "updated_at": "stored_daily_updated_at",
            }
        )
        if source_daily.duplicated(["province_id", "local_date"]).any():
            raise ValueError("daily_summary source has duplicate province-days")
        if not set(source_daily["province_id"]).issubset(set(full["province_id"])):
            raise ValueError("daily_summary contains an unexpected province")
        hourly = hourly_raw.copy(deep=True)
        if hourly.empty:
            raise ValueError("Trusted hourly input is empty")
        hourly["observed_at"] = pd.to_datetime(
            hourly["observed_at"], utc=True, errors="raise"
        )
        hourly["created_at"] = pd.to_datetime(
            hourly["created_at"], utc=True, errors="coerce"
        )
        hourly["pm25"] = pd.to_numeric(hourly["pm25"], errors="coerce")
        hourly["local_timestamp"] = hourly["observed_at"].dt.tz_convert("Asia/Bangkok")
        hourly["local_hour"] = hourly["local_timestamp"].dt.floor("h")
        hourly["local_date"] = hourly["local_timestamp"].dt.date
        hourly["valid_value"] = np.isfinite(hourly["pm25"]) & hourly["pm25"].ge(0)
        hourly["source_ok"] = (
            hourly["source"].astype(str).str.lower().eq(expected_source)
        )
        hourly["timestamp_ok"] = (
            hourly["observed_at"].notna() & hourly["created_at"].notna()
        )
        hourly_summary = hourly.groupby(
            ["province_id", "local_date"], as_index=False
        ).agg(
            hourly_mean=("pm25", "mean"),
            hourly_rows=("pm25", "size"),
            distinct_hours=("local_hour", "nunique"),
            valid_values=("valid_value", "sum"),
            valid_sources=("source_ok", "sum"),
            valid_timestamps=("timestamp_ok", "sum"),
            first_hour=("local_hour", "min"),
            last_hour=("local_hour", "max"),
            first_ingested_at=("created_at", "min"),
            last_ingested_at=("created_at", "max"),
        )
        live = live.rename(columns={"pm25_mean": "view_daily_mean"})
        cols = [
            "province_id",
            "local_date",
            "stored_daily_mean",
            "stored_daily_hours",
            "stored_daily_updated_at",
        ]
        decisions = live.merge(
            source_daily[cols],
            on=["province_id", "local_date"],
            how="left",
            validate="one_to_one",
        )
        decisions = decisions.merge(
            hourly_summary,
            on=["province_id", "local_date"],
            how="left",
            validate="one_to_one",
        )
        decisions["view_daily_mean"] = pd.to_numeric(
            decisions["view_daily_mean"], errors="coerce"
        )
        decisions["stored_daily_mean"] = pd.to_numeric(
            decisions["stored_daily_mean"], errors="coerce"
        )
        decisions["stored_daily_hours"] = pd.to_numeric(
            decisions["stored_daily_hours"], errors="coerce"
        )
        decisions["hourly_mean"] = pd.to_numeric(
            decisions["hourly_mean"], errors="coerce"
        )
        decisions["abs_delta"] = (
            decisions["view_daily_mean"] - decisions["hourly_mean"]
        ).abs()
        decisions["stored_daily_updated_at"] = pd.to_datetime(
            decisions["stored_daily_updated_at"], utc=True, errors="coerce"
        )
        decisions["daily_updated_after_latest_hour_ingest"] = (
            decisions["stored_daily_updated_at"] >= decisions["last_ingested_at"]
        )
        decisions["daily_update_relation"] = np.where(
            decisions["daily_updated_after_latest_hour_ingest"].fillna(False),
            "DAILY_AT_OR_AFTER_HOURLY_INGEST",
            "DAILY_OLDER_THAN_LATEST_HOURLY_INGEST",
        )
        decisions["source_view_delta"] = (
            decisions["view_daily_mean"] - decisions["stored_daily_mean"]
        ).abs()
        decisions["trusted_source_ok"] = decisions["trusted_sources"].map(
            lambda x: (
                isinstance(x, (list, tuple))
                and sorted((str(y).lower() for y in x)) == [expected_source]
            )
        )
        n = decisions["hourly_rows"].fillna(0)
        full_coverage = (
            n.eq(expected_hours)
            & decisions["distinct_hours"].fillna(0).eq(expected_hours)
            & decisions["valid_values"].fillna(0).eq(expected_hours)
            & decisions["valid_sources"].fillna(0).eq(expected_hours)
            & decisions["valid_timestamps"].fillna(0).eq(expected_hours)
            & pd.to_numeric(decisions["trusted_hours"], errors="coerce").eq(
                expected_hours
            )
            & decisions["stored_daily_hours"].between(18, expected_hours)
            & decisions["stored_daily_updated_at"].notna()
            & pd.to_numeric(decisions["view_daily_mean"], errors="coerce").ge(0)
            & np.isfinite(decisions["view_daily_mean"])
            & decisions["trusted_source_ok"]
            & decisions["source_view_delta"].le(tolerance)
            & decisions["abs_delta"].le(maximum_correction_delta)
            & decisions["first_hour"].dt.hour.eq(0)
            & decisions["last_hour"].dt.hour.eq(23)
        )
        decisions["stored_hour_count_stale"] = decisions["stored_daily_hours"].ne(
            expected_hours
        )
        decisions["status"] = np.select(
            [
                ~full_coverage,
                decisions["abs_delta"].gt(tolerance)
                | decisions["stored_hour_count_stale"],
            ],
            ["QUARANTINED_REQUIRES_SOURCE_REVIEW", "VERIFIED_HOURLY_RECOMPUTED"],
            default="MATCHED_VERIFIED",
        )
        decisions["canonical_pm25_mean"] = np.where(
            full_coverage,
            np.where(
                decisions["abs_delta"].gt(tolerance)
                | decisions["stored_hour_count_stale"],
                decisions["hourly_mean"],
                decisions["view_daily_mean"],
            ),
            np.nan,
        )
        decisions["original_pm25_mean"] = decisions["view_daily_mean"]
        decisions["reason"] = np.select(
            [
                ~decisions["trusted_source_ok"],
                decisions["hourly_rows"].fillna(0).ne(expected_hours),
                decisions["distinct_hours"].fillna(0).ne(expected_hours),
                decisions["valid_values"].fillna(0).ne(expected_hours),
                decisions["source_view_delta"].gt(tolerance),
                decisions["stored_daily_hours"].fillna(0).lt(18),
                decisions["abs_delta"].gt(maximum_correction_delta),
                decisions["stored_hour_count_stale"],
                decisions["abs_delta"].gt(tolerance),
            ],
            [
                "UNTRUSTED_SOURCE",
                "INCOMPLETE_OR_DUPLICATE_HOURLY_ROWS",
                "INCOMPLETE_UNIQUE_LOCAL_HOURS",
                "INVALID_HOURLY_PM25",
                "DAILY_SUMMARY_VIEW_CONFLICT",
                "INVALID_DAILY_SUMMARY_HOUR_METADATA",
                "UNREASONABLE_DELTA_REQUIRES_REVIEW",
                "VERIFIED_24H_SOURCE_DAILY_SUMMARY_HOURS_STALE",
                "FULL_24H_SOURCE_VERIFIED_DAILY_AGGREGATION_REBUILT",
            ],
            default="FULL_24H_SOURCE_VERIFIED_OR_ROUNDING",
        )
        decisions["source_policy"] = expected_source
        decisions["aggregation_policy"] = (
            "arithmetic_mean_of_exact_24_unique_bangkok_hourly_pm25"
        )
        decisions["source_view"] = "training_daily_summary_v3"
        decisions["source_table"] = "daily_summary"
        decisions["hourly_table"] = "air_quality_hourly"
        key_live = set(zip(live["province_id"], live["local_date"]))
        key_hour = set(zip(hourly_summary["province_id"], hourly_summary["local_date"]))
        unexpected_hourly = key_hour - key_live
        if unexpected_hourly:
            raise ValueError(
                f"Hourly records without a matching live V3 day: {list(sorted(unexpected_hourly))[:5]}"
            )
        cleaned = full.copy(deep=True)
        indexer = decisions[["province_id", "local_date", "canonical_pm25_mean"]].copy()
        indexer["date"] = pd.to_datetime(indexer["local_date"])
        lookup = indexer.set_index(["province_id", "date"])["canonical_pm25_mean"]
        keys = pd.MultiIndex.from_frame(cleaned[["province_id", "date"]])
        mask = cleaned["data_origin"].eq(live_origin).to_numpy()
        cleaned.loc[mask, "pm25_mean"] = lookup.reindex(keys[mask]).to_numpy(
            dtype=float
        )
        archive_mask = ~mask
        if not np.allclose(
            pd.to_numeric(cleaned.loc[archive_mask, "pm25_mean"], errors="raise"),
            pd.to_numeric(full.loc[archive_mask, "pm25_mean"], errors="raise"),
            equal_nan=True,
        ):
            raise ValueError(
                "Failed check: np.allclose(pd.to_numeric(cleaned.loc[archive_mask, 'pm25_mean'], errors='raise'), pd.to_numeric(full.loc[archive_mask, 'pm25_mean'], erro"
            )
        if decisions["status"].eq("QUARANTINED_REQUIRES_SOURCE_REVIEW").any():
            return (cleaned, decisions, False)
        if cleaned.loc[mask, "pm25_mean"].isna().any():
            raise RuntimeError(
                "Verified canonical data unexpectedly contains a missing PM2.5 target"
            )
        return (cleaned, decisions, True)

    def _cr_sha256(self, path):
        h = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for part in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(part)
        return h.hexdigest()

    def _cr_verify_snapshot(self, folder):
        folder = Path(folder)
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("schema") != self._CR_SCHEMA
            or manifest.get("snapshot_id") != folder.name
        ):
            raise RuntimeError("Canonical snapshot manifest identity mismatch")
        for name, info in manifest["files"].items():
            if "/" in name or ".." in name:
                raise RuntimeError("Unexpected canonical snapshot path")
            path = folder / name
            if (
                not path.is_file()
                or path.stat().st_size != info["bytes"]
                or self._cr_sha256(path) != info["sha256"]
            ):
                raise RuntimeError(f"Canonical snapshot SHA mismatch: {name}")
        return manifest

    def _cr_write_snapshot(
        self,
        *,
        raw_daily,
        raw_hourly,
        raw_daily_summary,
        cleaned_daily,
        decisions,
        root,
        meta,
    ):
        """Write immutable raw+canonical evidence, hashed manifest last."""
        folder = Path(root) / ("canonical-" + str(uuid.uuid4()))
        folder.mkdir(parents=True, exist_ok=False)
        entries = {
            "raw_training_daily_v3.csv.gz": raw_daily,
            "raw_hourly_open_meteo.csv.gz": raw_hourly,
            "raw_daily_summary.csv.gz": raw_daily_summary,
            "canonical_training_daily_v3.csv.gz": cleaned_daily,
            "reconciliation_decisions.csv.gz": decisions,
        }
        manifest = {
            "schema": self._CR_SCHEMA,
            "created_at": datetime.now(self._CR_UTC).isoformat(),
            "snapshot_id": folder.name,
            "policy": meta,
            "raw_database_mutated": False,
            "supabase_database_writes": 0,
            "files": {},
        }
        for name, frame in entries.items():
            path = folder / name
            frame.to_csv(path, index=False, compression="gzip")
            manifest["files"][name] = {
                "sha256": self._cr_sha256(path),
                "bytes": path.stat().st_size,
                "rows": int(len(frame)),
            }
        tmp = folder / "manifest.json.tmp"
        tmp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        tmp.rename(folder / "manifest.json")
        return (folder, manifest)

    def load_data(
        self,
    ):
        self.DB_FETCH_WINDOW_DAYS = 365
        self.DB_FETCH_MAX_ATTEMPTS = 3
        self.DB_FETCH_RETRY_BASE_SECONDS = 2.0
        if (
            isinstance(self.OBSERVATION_FINALIZATION_LAG_DAYS, bool)
            or not isinstance(self.OBSERVATION_FINALIZATION_LAG_DAYS, int)
            or (not 2 <= self.OBSERVATION_FINALIZATION_LAG_DAYS <= 7)
        ):
            raise ValueError(
                "OBSERVATION_FINALIZATION_LAG_DAYS must be an integer from 2 to 7"
            )
        self._OBSERVATION_RUN_LOCAL_TODAY = self.as_of
        self.OBSERVATION_CUTOFF_DATE = self._OBSERVATION_RUN_LOCAL_TODAY - pd.Timedelta(
            days=self.OBSERVATION_FINALIZATION_LAG_DAYS
        )
        print(
            {
                "data_finalization_lag_days": self.OBSERVATION_FINALIZATION_LAG_DAYS,
                "bangkok_local_today": str(self._OBSERVATION_RUN_LOCAL_TODAY.date()),
                "last_included_observation_date": str(
                    self.OBSERVATION_CUTOFF_DATE.date()
                ),
                "excludes_incomplete_and_recent_unfinalized_days": True,
                "hourly_daily_parity_gate_still_required": True,
            }
        )
        self.OBSERVED_VIEW = self.V580_TRAINING_VIEW
        metadata_all = fetch_province_metadata(self.sb, self.context_provinces)
        raw_database = self._fetch_observed_rows_bounded(
            self.sb, self.context_provinces
        )
        database_observed = self._v580_clean_db_rows(raw_database)
        self._CR_UTC = timezone.utc
        self._CR_BANGKOK = ZoneInfo("Asia/Bangkok")
        self._CR_SOURCE = "open-meteo"
        self._CR_ORIGIN = "supabase-trusted-hourly-v2"
        self._CR_SCHEMA = "esanairligence-canonical-reconciliation-v1"
        if not self.CANONICAL_RECONCILIATION_ENABLED:
            raise RuntimeError(
                "Canonical reconciliation is mandatory before model training"
            )
        if self.CANONICAL_RECONCILIATION_SOURCE != self._CR_SOURCE:
            raise RuntimeError(
                "Canonical source must match reviewed open-meteo provenance"
            )
        if self.CANONICAL_RECONCILIATION_AUTO_SYNC_PRODUCTION:
            raise RuntimeError(
                "Production data mutation is prohibited from this Notebook"
            )
        canonical_original_database = database_observed.copy(deep=True)
        _cr_live = canonical_original_database.loc[
            canonical_original_database["data_origin"].eq(self._CR_ORIGIN)
        ].copy()
        _cr_live_start = _cr_live["date"].min().date()
        _cr_live_end = _cr_live["date"].max().date()
        _cr_expected_provinces = tuple(sorted(self.context_provinces))
        _cr_hourly_raw = self._cr_read_hourly(
            self.sb,
            _cr_live_start,
            _cr_live_end,
            _cr_expected_provinces,
            window_days=self.CANONICAL_RECONCILIATION_HOURLY_WINDOW_DAYS,
        )
        _cr_daily_raw = self._cr_read_daily_summary(
            self.sb, _cr_live_start, _cr_live_end, _cr_expected_provinces
        )
        (
            canonical_cleaned_database,
            canonical_reconciliation_decisions,
            _cr_training_ok,
        ) = self._cr_reconcile_frames(
            canonical_original_database,
            _cr_hourly_raw,
            _cr_daily_raw,
            tolerance=self.CANONICAL_RECONCILIATION_ROUNDING_TOLERANCE,
            maximum_correction_delta=self.CANONICAL_RECONCILIATION_MAX_VERIFIED_DELTA,
            expected_source=self.CANONICAL_RECONCILIATION_SOURCE,
            expected_hours=self.CANONICAL_RECONCILIATION_REQUIRED_HOURS,
        )
        _cr_evidence_root = self.root / "private" / "canonical_reconciliation"
        _cr_evidence_root.mkdir(parents=True, exist_ok=True)
        canonical_evidence_folder, canonical_manifest = self._cr_write_snapshot(
            raw_daily=canonical_original_database,
            raw_hourly=_cr_hourly_raw,
            raw_daily_summary=_cr_daily_raw,
            cleaned_daily=canonical_cleaned_database,
            decisions=canonical_reconciliation_decisions,
            root=_cr_evidence_root,
            meta={
                "reviewed_source": self.CANONICAL_RECONCILIATION_SOURCE,
                "tz": "Asia/Bangkok",
                "aggregation": "arithmetic_mean_of_24_unique_local_hours",
                "required_hours": self.CANONICAL_RECONCILIATION_REQUIRED_HOURS,
                "rounding_tolerance": self.CANONICAL_RECONCILIATION_ROUNDING_TOLERANCE,
                "max_automatic_verified_delta": self.CANONICAL_RECONCILIATION_MAX_VERIFIED_DELTA,
                "source_view": "training_daily_summary_v3",
                "source_daily_table": "daily_summary",
                "source_hourly_table": "air_quality_hourly",
                "live_start": str(_cr_live_start),
                "live_end": str(_cr_live_end),
                "observation_finalization_lag_days": self.OBSERVATION_FINALIZATION_LAG_DAYS,
                "last_eligible_local_date": self.OBSERVATION_CUTOFF_DATE.date().isoformat(),
                "no_direct_db_mutations": True,
                "historic_archive": "preserved_original_lineage_no_hourly_reconstruction",
            },
        )
        _cr_recomputed = int(
            canonical_reconciliation_decisions["status"]
            .eq("VERIFIED_HOURLY_RECOMPUTED")
            .sum()
        )
        _cr_unresolved = int(
            canonical_reconciliation_decisions["status"]
            .eq("QUARANTINED_REQUIRES_SOURCE_REVIEW")
            .sum()
        )
        self._cr_verify_snapshot(canonical_evidence_folder)
        _cr_fp_cols = [
            "province_id",
            "date",
            "data_origin",
            "lineage_version",
            "trusted_hours",
            "pm25_mean",
            "temp_mean",
            "humidity_mean",
            "wind_speed_mean",
            "precip_total",
        ]
        _cr_fp_frame = canonical_cleaned_database.loc[:, _cr_fp_cols].sort_values(
            ["province_id", "date"]
        )
        _cr_fp_bytes = _cr_fp_frame.to_csv(
            index=False, na_rep="NULL", date_format="%Y-%m-%d", float_format="%.12g"
        ).encode("utf-8")
        _cr_semantic_fingerprint = hashlib.sha256(_cr_fp_bytes).hexdigest()
        self.canonical_reconciliation_summary = {
            "schema": self._CR_SCHEMA,
            "snapshot_id": canonical_manifest["snapshot_id"],
            "snapshot_dir": str(canonical_evidence_folder),
            "manifest_sha256": self._cr_sha256(
                canonical_evidence_folder / "manifest.json"
            ),
            "semantic_dataset_fingerprint": _cr_semantic_fingerprint,
            "original_daily_sha256": canonical_manifest["files"][
                "raw_training_daily_v3.csv.gz"
            ]["sha256"],
            "canonical_daily_sha256": canonical_manifest["files"][
                "canonical_training_daily_v3.csv.gz"
            ]["sha256"],
            "live_province_days": int(len(canonical_reconciliation_decisions)),
            "observation_finalization_lag_days": self.OBSERVATION_FINALIZATION_LAG_DAYS,
            "last_eligible_local_date": self.OBSERVATION_CUTOFF_DATE.date().isoformat(),
            "archive_rows_unchanged": int(
                canonical_original_database["data_origin"].ne(self._CR_ORIGIN).sum()
            ),
            "full_24h_verified": int(
                len(canonical_reconciliation_decisions) - _cr_unresolved
            ),
            "verified_training_recomputations": _cr_recomputed,
            "unresolved": _cr_unresolved,
            "training_ready": bool(_cr_training_ok and _cr_unresolved == 0),
            "production_daily_summary_synced": bool(
                _cr_recomputed == 0 and _cr_unresolved == 0
            ),
            "raw_source_preserved": True,
            "database_writes": 0,
        }
        print({"canonical_reconciliation": self.canonical_reconciliation_summary})
        _cr_pretraining_production_parity = bool(
            self.canonical_reconciliation_summary["training_ready"]
            and self.canonical_reconciliation_summary["production_daily_summary_synced"]
            and (
                self.canonical_reconciliation_summary[
                    "verified_training_recomputations"
                ]
                == 0
            )
            and (self.canonical_reconciliation_summary["unresolved"] == 0)
        )
        if not _cr_pretraining_production_parity:
            _cr_failed = canonical_reconciliation_decisions.loc[
                canonical_reconciliation_decisions["status"].ne("MATCHED_VERIFIED"),
                [
                    "province_id",
                    "local_date",
                    "reason",
                    "stored_daily_mean",
                    "hourly_mean",
                    "hourly_rows",
                    "distinct_hours",
                    "status",
                ],
            ].copy()
            _cr_failed.to_csv(
                canonical_evidence_folder / "PRETRAINING_PARITY_BLOCKERS.csv",
                index=False,
            )
            raise RuntimeError(
                f"PRETRAINING_DATA_QA_BLOCKED: Production daily_summary does not match 24-hour canonical PM2.5. Fix source data, rebuild affected dependent features, and rerun from data ingestion BEFORE any LightGBM/RF-B fit. Corrections={self.canonical_reconciliation_summary['verified_training_recomputations']}, unresolved={self.canonical_reconciliation_summary['unresolved']}. Audit={canonical_evidence_folder}/PRETRAINING_PARITY_BLOCKERS.csv"
            )
        if not self.canonical_reconciliation_summary["training_ready"]:
            self.display(
                canonical_reconciliation_decisions.loc[
                    canonical_reconciliation_decisions["status"].eq(
                        "QUARANTINED_REQUIRES_SOURCE_REVIEW"
                    ),
                    [
                        "province_id",
                        "local_date",
                        "reason",
                        "view_daily_mean",
                        "stored_daily_mean",
                        "hourly_mean",
                        "hourly_rows",
                        "distinct_hours",
                    ],
                ].head(30)
            )
            raise RuntimeError(
                "Canonical data still contain ambiguous province-days. Original+candidate evidence retained; no model training allowed."
            )
        database_observed = canonical_cleaned_database
        combined = self._rebuild_leakage_safe_daily_features(
            database_observed, metadata_all
        )
        self.observed = combined[
            combined["province_id"].isin(self.selected_provinces)
        ].copy()
        self.metadata = metadata_all[
            metadata_all["province_id"].isin(self.selected_provinces)
        ].copy()
        self.v580_source_audit = {
            "view": self.V580_TRAINING_VIEW,
            "mode": "db_only",
            "data_finalization_lag_days": self.OBSERVATION_FINALIZATION_LAG_DAYS,
            "last_eligible_local_date": self.OBSERVATION_CUTOFF_DATE.date().isoformat(),
            "old_archive_external_api_calls": 0,
            "rows": int(len(database_observed)),
            "last_observation_date": str(database_observed["date"].max().date()),
            "earliest_observation_date": str(database_observed["date"].min().date()),
            "origin_counts": {
                str(k): int(v)
                for k, v in database_observed["data_origin"].value_counts().items()
            },
            "trusted_source_policy": sorted(self.ALLOWED_SOURCES),
            "provenance_note": "CAMS is model-derived PM2.5, not verified ground-station observations",
        }
        keys = self.observed[["province_id", "date", "pm25_mean", "data_origin"]].copy()
        keys["date"] = keys["date"].dt.strftime("%Y-%m-%d")
        summary = keys.sort_values(["province_id", "date"])
        self.v580_source_audit.update(
            fingerprint_sha256=hashlib.sha256(
                summary.to_csv(index=False).encode("utf-8")
            ).hexdigest(),
            province_count=int(keys.province_id.nunique()),
            complete_days=int(keys.date.nunique()),
            unique_province_days=len(keys),
        )
        if (
            keys.province_id.nunique() != self.PRODUCTION_REQUIRED_PROVINCES
            or self.observed.groupby("province_id").date.min().max()
            > pd.Timestamp("2022-09-01")
        ):
            raise ValueError("Incomplete provincial history")
        print({"v580_db_audit": self.v580_source_audit})
        origin_counts = (
            self.observed.groupby(["province_id", "data_origin"])
            .size()
            .unstack(fill_value=0)
        )
        quality = (
            self.observed.groupby("province_id", as_index=False)
            .agg(
                usable_days=("date", "nunique"),
                first_date=("date", "min"),
                last_date=("date", "max"),
                minimum_trusted_hours=("trusted_hours", "min"),
                mean_pm25=("pm25_mean", "mean"),
            )
            .sort_values("province_id")
        )
        quality["annual_cycles"] = quality["usable_days"] / 365.25
        quality["has_multi_season_history"] = quality["annual_cycles"].ge(
            self.MINIMUM_ANNUAL_CYCLES
        )
        quality = quality.merge(
            origin_counts.reset_index(), on="province_id", how="left"
        )
        self.display(quality)
        if not set(quality["province_id"]) == set(self.selected_provinces):
            raise ValueError(
                "Failed check: set(quality['province_id']) == set(self.selected_provinces)"
            )
        if not quality["minimum_trusted_hours"].ge(18).all():
            raise ValueError(
                "Failed check: quality['minimum_trusted_hours'].ge(18).all()"
            )
        if not quality["has_multi_season_history"].all():
            failed = quality.loc[
                ~quality["has_multi_season_history"], "province_id"
            ].tolist()
            raise RuntimeError(f"Multi-season history gate failed: {failed}")
        _cr_last_day = canonical_reconciliation_decisions["local_date"].max()
        _cr_recent_start = _cr_last_day - timedelta(days=3)
        _qa_join = (
            canonical_reconciliation_decisions.loc[
                canonical_reconciliation_decisions["local_date"].between(
                    _cr_recent_start, _cr_last_day
                )
            ]
            .copy()
            .sort_values(["local_date", "province_id"])
        )
        _qa_join["date"] = _qa_join["local_date"]
        _qa_join["raw_mean"] = _qa_join["hourly_mean"]
        _qa_join["pm25_mean"] = _qa_join["original_pm25_mean"]
        _qa_join["quality_state"] = _qa_join["status"]
        _qa_join["production_source_delta"] = _qa_join["abs_delta"]
        _qa_raw_mismatch = int(_qa_join["production_source_delta"].gt(0.25).sum())
        _qa_resolved = int(_qa_join["status"].eq("VERIFIED_HOURLY_RECOMPUTED").sum())
        _qa_unresolved = int(
            _qa_join["status"].eq("QUARANTINED_REQUIRES_SOURCE_REVIEW").sum()
        )
        _qa_expected = self.PRODUCTION_REQUIRED_PROVINCES * 4
        self._qa_root = canonical_evidence_folder / "qa"
        self._qa_root.mkdir(parents=True, exist_ok=True)
        _qa_join.to_csv(self._qa_root / "canonical_target_4day_audit.csv", index=False)
        _qa_join[_qa_join["status"].ne("MATCHED_VERIFIED")].to_csv(
            self._qa_root / "canonical_target_discrepancies.csv", index=False
        )
        _cr_training_pass = bool(
            self.canonical_reconciliation_summary["training_ready"]
            and len(_qa_join) == _qa_expected
            and (_qa_unresolved == 0)
        )
        _cr_production_parity = bool(
            self.canonical_reconciliation_summary["production_daily_summary_synced"]
            and _qa_raw_mismatch == 0
        )
        self.v592_qa = {
            "window": [_cr_recent_start.isoformat(), _cr_last_day.isoformat()],
            "expected_province_days": _qa_expected,
            "province_days": int(len(_qa_join)),
            "mismatches": _qa_raw_mismatch,
            "canonical_verified_recomputations_recent": _qa_resolved,
            "canonical_verified_recomputations_full": self.canonical_reconciliation_summary[
                "verified_training_recomputations"
            ],
            "unresolved": _qa_unresolved,
            "original_vs_hourly_max_delta": float(_qa_join["abs_delta"].max())
            if len(_qa_join)
            else None,
            "status_by_cause": {
                str(k): int(v) for k, v in _qa_join["status"].value_counts().items()
            },
            "same_source": self.CANONICAL_RECONCILIATION_SOURCE,
            "daily_view": "training_daily_summary_v3 (daily_summary live branch)",
            "training_data_passed": _cr_training_pass,
            "canonical_dataset_sha256": self.canonical_reconciliation_summary[
                "canonical_daily_sha256"
            ],
            "semantic_dataset_fingerprint": self.canonical_reconciliation_summary[
                "semantic_dataset_fingerprint"
            ],
            "canonical_snapshot_id": self.canonical_reconciliation_summary[
                "snapshot_id"
            ],
            "canonical_manifest_sha256": self.canonical_reconciliation_summary[
                "manifest_sha256"
            ],
            "production_source_parity_verified": _cr_production_parity,
            "daily_source_reconciled": _cr_production_parity,
            "data_correction_applied": bool(
                self.canonical_reconciliation_summary[
                    "verified_training_recomputations"
                ]
                > 0
            ),
            "correction_scope": "isolated_training_copy_only",
            "raw_source_preserved": True,
            "production_database_changed": False,
            "read_only": True,
            "diagnostics_file": str(
                self._qa_root / "canonical_target_discrepancies.csv"
            ),
            "canonical_snapshot_dir": self.canonical_reconciliation_summary[
                "snapshot_dir"
            ],
        }
        self.v592_qa["passed"] = bool(_cr_training_pass and _cr_production_parity)
        (self._qa_root / "qa_summary.json").write_text(
            json.dumps(self.v592_qa, indent=2, default=str), encoding="utf-8"
        )
        print(
            {
                "canonical_training_ready": _cr_training_pass,
                "raw_source_mismatches": _qa_raw_mismatch,
                "source_repaired_in_training_copy": _qa_resolved,
                "production_source_parity_verified": _cr_production_parity,
                "production_release_QA_passed": self.v592_qa["passed"],
                "production_db_mutated": False,
            }
        )
        if _qa_resolved or _qa_unresolved:
            self.display(
                _qa_join.loc[
                    _qa_join["status"].ne("MATCHED_VERIFIED"),
                    [
                        "province_id",
                        "date",
                        "original_pm25_mean",
                        "hourly_mean",
                        "canonical_pm25_mean",
                        "abs_delta",
                        "status",
                        "reason",
                        "stored_daily_updated_at",
                        "last_ingested_at",
                    ],
                ].head(30)
            )

    def _build_historical_pm25_artifacts(
        self, canonical_observations, province_ids, canonical_qa, source_audit
    ):
        """Plot verified observations only, never fitted/predicted values.

        Region: unweighted mean of 20 per-province daily PM2.5 means, on dates
        with exactly 20 distinct provinces and 24 trusted hours per province.
        """
        provinces = tuple(sorted(set(map(str, province_ids))))
        if len(provinces) != 20:
            raise RuntimeError(f"Expected 20 provinces, got {len(provinces)}")
        need = {"province_id", "date", "pm25_mean", "trusted_hours", "data_origin"}
        missing = need.difference(canonical_observations.columns)
        if missing:
            raise RuntimeError(
                "Historical data missing canonical fields: " + repr(sorted(missing))
            )
        df = canonical_observations.loc[:, sorted(need)].copy()
        df["province_id"] = df["province_id"].astype(str)
        df["date"] = pd.to_datetime(df["date"], errors="raise").dt.normalize()
        df["pm25_mean"] = pd.to_numeric(df["pm25_mean"], errors="coerce")
        df["trusted_hours"] = pd.to_numeric(df["trusted_hours"], errors="coerce")
        if df.duplicated(["province_id", "date"]).any():
            raise RuntimeError("Duplicate province/date in historical canonical input")
        if set(df["province_id"].unique()) != set(provinces):
            raise RuntimeError("Province selection and canonical input do not match")
        today_th = pd.Timestamp.now(tz="Asia/Bangkok").tz_localize(None).normalize()
        if (df["date"] >= today_th).any():
            raise RuntimeError(
                "Historical canonical input includes an unfinished local date"
            )
        valid = (
            df["trusted_hours"].ge(24)
            & np.isfinite(df["pm25_mean"])
            & df["pm25_mean"].ge(0)
        )
        valid_df = df.loc[valid].copy()
        summary = valid_df.groupby("date", sort=True).agg(
            daily_pm25_mean=("pm25_mean", "mean"),
            province_count=("province_id", "nunique"),
            archive_provinces=(
                "data_origin",
                lambda s: int(s.ne("supabase-trusted-hourly-v2").sum()),
            ),
            live_provinces=(
                "data_origin",
                lambda s: int(s.eq("supabase-trusted-hourly-v2").sum()),
            ),
        )
        complete = summary.loc[summary["province_count"].eq(len(provinces))].copy()
        if complete.empty:
            raise RuntimeError(
                "No complete 20-province day has full 24-hour source coverage"
            )
        first, latest = (complete.index.min(), complete.index.max())
        calendar = pd.date_range(first, latest, freq="D")
        region = complete.reindex(calendar)
        region.index.name = "date"
        region["complete_day"] = region["province_count"].eq(len(provinces))
        region["rolling_7d_pm25"] = (
            region["daily_pm25_mean"].rolling(7, min_periods=7).mean()
        )
        region["cumulative_pm25_mean"] = (
            region["daily_pm25_mean"].expanding(min_periods=1).mean()
        )
        region.loc[~region["complete_day"], "cumulative_pm25_mean"] = np.nan
        complete_count = int(region["complete_day"].sum())
        missing_count = len(calendar) - complete_count
        pass
        full_records = valid_df.merge(
            complete[["province_count"]], left_on="date", right_index=True, how="inner"
        )
        if len(full_records) != complete_count * len(provinces):
            raise RuntimeError(
                "Historical regional mean uses incomplete or duplicate province-days"
            )
        monthly = complete["daily_pm25_mean"].resample("MS").agg(["mean", "count"])
        monthly.columns = ["regional_pm25_mean", "days_with_complete_province_coverage"]
        monthly["calendar_days_in_month"] = monthly.index.days_in_month
        monthly["coverage_pct"] = (
            monthly["days_with_complete_province_coverage"]
            / monthly["calendar_days_in_month"]
            * 100
        ).round(2)
        monthly.index.name = "month"
        annual = complete["daily_pm25_mean"].resample("YS").agg(["mean", "count"])
        annual.columns = ["regional_pm25_mean", "days_with_complete_province_coverage"]
        annual.index.name = "year_start"
        by_province = full_records.groupby("province_id", sort=True).agg(
            first_date=("date", "min"),
            last_date=("date", "max"),
            observed_days=("date", "size"),
            mean_pm25=("pm25_mean", "mean"),
            minimum_daily_pm25=("pm25_mean", "min"),
            maximum_daily_pm25=("pm25_mean", "max"),
        )
        by_province.index.name = "province_id"

        def png(fig):
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
            plt.close(fig)
            return buffer.getvalue()

        artifacts = {}
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(
            region.index,
            region["daily_pm25_mean"],
            alpha=0.28,
            linewidth=0.8,
            label="Daily PM2.5 (20 provinces)",
        )
        ax.plot(
            region.index,
            region["rolling_7d_pm25"],
            linewidth=1.8,
            label="7-day rolling average",
        )
        ax.plot(
            region.index,
            region["cumulative_pm25_mean"],
            linewidth=1.8,
            label="Cumulative average since first day",
        )
        ax.set(
            title=f"Isan PM2.5 — {first:%Y-%m-%d} to {latest:%Y-%m-%d}",
            xlabel="Date (Asia/Bangkok)",
            ylabel="PM2.5 (ug/m3)",
        )
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.22)
        ax.legend(loc="upper right")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=9))
        ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(ax.xaxis.get_major_locator())
        )
        fig.tight_layout()
        artifacts[self._HIST_DIR + "Historical_Regional_Daily_MA7_Cumulative.png"] = (
            png(fig)
        )
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(
            monthly.index,
            monthly["regional_pm25_mean"],
            marker="o",
            markersize=2,
            linewidth=1.6,
        )
        ax.set(
            title="Isan PM2.5 — monthly average of complete regional days",
            xlabel="Month (Asia/Bangkok)",
            ylabel="PM2.5 (ug/m3)",
        )
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.22)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))
        ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(ax.xaxis.get_major_locator())
        )
        fig.tight_layout()
        artifacts[self._HIST_DIR + "Historical_Regional_Monthly.png"] = png(fig)
        year_days = annual.index.to_series().map(
            lambda d: (pd.Timestamp(d.year + 1, 1, 1) - d).days
        )
        annual["calendar_days_in_year"] = year_days.to_numpy()
        annual["coverage_pct"] = (
            100
            * annual["days_with_complete_province_coverage"]
            / annual["calendar_days_in_year"]
        ).round(2)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        year_labels = [
            str(d.year)
            + (
                "*"
                if int(row["days_with_complete_province_coverage"])
                < int(row["calendar_days_in_year"])
                else ""
            )
            for d, row in annual.iterrows()
        ]
        ax.plot(
            annual.index,
            annual["regional_pm25_mean"],
            marker="o",
            markersize=7,
            linewidth=2.3,
            label="Observed regional annual mean",
        )
        ax.set_xticks(annual.index)
        ax.set_xticklabels(year_labels)
        ax.set(
            title="Isan PM2.5 — annual averages (asterisk: incomplete year)",
            xlabel="Calendar year (Asia/Bangkok)",
            ylabel="PM2.5 (ug/m3)",
        )
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
        fig.tight_layout()
        artifacts[self._HIST_DIR + "Historical_Regional_Yearly_Line.png"] = png(fig)
        fig, ax = plt.subplots(figsize=(11, 4.8))
        by_province["mean_pm25"].plot(kind="bar", ax=ax)
        ax.set(
            title="Historical PM2.5 mean by province — complete regional dates only",
            xlabel="Province ID",
            ylabel="PM2.5 (ug/m3)",
        )
        ax.grid(axis="y", alpha=0.22)
        fig.tight_layout()
        artifacts[self._HIST_DIR + "Historical_Province_Mean_Comparison.png"] = png(fig)
        export = region.reset_index().rename(
            columns={"daily_pm25_mean": "regional_daily_pm25_mean"}
        )
        export["date"] = export["date"].dt.strftime("%Y-%m-%d")
        export["province_count"] = export["province_count"].fillna(0).astype(int)
        export["archive_provinces"] = export["archive_provinces"].fillna(0).astype(int)
        export["live_provinces"] = export["live_provinces"].fillna(0).astype(int)
        for numeric in (
            "regional_daily_pm25_mean",
            "rolling_7d_pm25",
            "cumulative_pm25_mean",
        ):
            export[numeric] = export[numeric].round(3)
        artifacts[self._HIST_DIR + "Historical_Regional_Daily.csv"] = export.to_csv(
            index=False, encoding="utf-8-sig"
        ).encode("utf-8")
        month_export = monthly.reset_index()
        month_export["month"] = month_export["month"].dt.strftime("%Y-%m")
        month_export["regional_pm25_mean"] = month_export["regional_pm25_mean"].round(3)
        artifacts[self._HIST_DIR + "Historical_Regional_Monthly.csv"] = (
            month_export.to_csv(index=False, encoding="utf-8-sig").encode("utf-8")
        )
        year_export = annual.reset_index()
        year_export["year"] = year_export["year_start"].dt.year
        year_export = year_export.drop(columns="year_start")
        year_export["regional_pm25_mean"] = year_export["regional_pm25_mean"].round(3)
        artifacts[self._HIST_DIR + "Historical_Regional_Yearly.csv"] = (
            year_export.to_csv(index=False, encoding="utf-8-sig").encode("utf-8")
        )
        province_export = by_province.reset_index()
        for key in ("first_date", "last_date"):
            province_export[key] = province_export[key].dt.strftime("%Y-%m-%d")
        for key in ("mean_pm25", "minimum_daily_pm25", "maximum_daily_pm25"):
            province_export[key] = province_export[key].round(3)
        artifacts[self._HIST_DIR + "Historical_Province_Summary.csv"] = (
            province_export.to_csv(index=False, encoding="utf-8-sig").encode("utf-8")
        )
        mean_overall = float(complete["daily_pm25_mean"].mean())
        meta = {
            "schema": "esanairligence-historical-pm25-v1",
            "analysis": "source-observed historical PM2.5; NOT forecast accuracy or model prediction",
            "source_view": str(source_audit["view"]),
            "source_lineage_note": "Open-Meteo/CAMS archive is model-derived; trusted continuation derives from Open-Meteo hourly; not independent ground-monitoring stations",
            "timezone": "Asia/Bangkok",
            "first_date": str(first.date()),
            "last_complete_date": str(latest.date()),
            "observation_finalization_lag_days": int(
                source_audit["data_finalization_lag_days"]
            ),
            "last_eligible_local_date": str(source_audit["last_eligible_local_date"]),
            "province_count": len(provinces),
            "province_ids": list(provinces),
            "complete_calendar_dates": complete_count,
            "missing_or_incomplete_calendar_dates": missing_count,
            "valid_province_days": len(full_records),
            "excluded_invalid_province_days": int((~valid).sum()),
            "region_aggregation": "unweighted arithmetic mean of 20 province-level daily PM2.5 means on full-coverage calendar days",
            "rolling_method": "7 consecutive calendar days; min_periods=7; no forward fill/interpolation",
            "cumulative_method": "expanding arithmetic mean of complete regional daily means",
            "historical_pm25_mean_ug_m3": round(mean_overall, 6),
            "canonical_snapshot_id": str(canonical_qa["snapshot_id"]),
            "canonical_dataset_sha256": str(canonical_qa["canonical_daily_sha256"]),
            "canonical_semantic_fingerprint": str(
                canonical_qa["semantic_dataset_fingerprint"]
            ),
            "observed_source_fingerprint_sha256": str(
                source_audit["fingerprint_sha256"]
            ),
            "production_database_changed": False,
        }
        artifacts[self._HIST_DIR + "Historical_Analysis_Metadata.json"] = json.dumps(
            meta, ensure_ascii=False, indent=2
        ).encode("utf-8")
        readme = f"# Historical PM2.5 — Observed Reference (not model prediction)\n\nPlots cover the earliest through latest **complete local calendar date**, using the same QA-validated canonical observed dataset used by this Notebook. A regional daily value averages 20 province-day PM2.5 means equally; no province-population weighting or missing-value imputation is applied.\n\nPeriod: {meta['first_date']} to {meta['last_complete_date']}. Finalization delay: {meta['observation_finalization_lag_days']} Bangkok-local days; last eligible date {meta['last_eligible_local_date']}. Hourly-vs-daily parity QA is still mandatory; cutoff does not override errors. Complete days: {complete_count}; region mean: {mean_overall:.2f} µg/m³.\n\nThe 7-day rolling mean needs seven consecutive completed dates. The cumulative line averages regional complete-day values since the first day. Monthly/yearly summaries average complete regional days in each period. Line plots are available for complete daily, monthly and yearly histories. Years marked * have less than a full year of coverage.\n\n**Evidence caveat:** Historical archive reference is Open-Meteo/CAMS model-derived, not independent regulatory ground-truth monitoring. This analysis must not be mixed with LightGBM/RF forecasting validation or prospective accuracy metrics.\n\nMetadata JSON records source/canonical fingerprints for traceability.\n"
        artifacts[self._HIST_DIR + "README.md"] = readme.encode("utf-8")
        return (artifacts, meta)

    def historical_charts(
        self,
    ):
        self._HIST_DIR = "01_Data_Quality/Historical_PM25/"
        if (
            not isinstance(vars(self).get("v592_qa"), dict)
            or self.v592_qa.get("passed") is not True
        ):
            raise RuntimeError(
                "Historical PM2.5 requires canonical production/training QA PASS"
            )
        if "observed" not in vars(
            self
        ) or "canonical_reconciliation_summary" not in vars(self):
            raise RuntimeError(
                "Run the canonical data ingestion / QA cell before this chart"
            )
        HISTORICAL_PM25_ARTIFACTS, HISTORICAL_PM25_METADATA = (
            self._build_historical_pm25_artifacts(
                self.observed,
                self.selected_provinces,
                self.canonical_reconciliation_summary,
                self.v580_source_audit,
            )
        )
        HISTORICAL_PM25_OUTPUT_DIR = (
            self.root.parent
            / "historical_pm25"
            / HISTORICAL_PM25_METADATA["canonical_snapshot_id"]
        )
        HISTORICAL_PM25_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for _historic_name, _historic_bytes in HISTORICAL_PM25_ARTIFACTS.items():
            _historic_out = HISTORICAL_PM25_OUTPUT_DIR / _historic_name.split("/")[-1]
            _historic_out.write_bytes(_historic_bytes)
        print(
            {
                "historical_pm25": "READY",
                "from": HISTORICAL_PM25_METADATA["first_date"],
                "through": HISTORICAL_PM25_METADATA["last_complete_date"],
                "regional_mean_ug_m3": HISTORICAL_PM25_METADATA[
                    "historical_pm25_mean_ug_m3"
                ],
                "province_days": HISTORICAL_PM25_METADATA["valid_province_days"],
                "complete_dates": HISTORICAL_PM25_METADATA["complete_calendar_dates"],
                "excluded_incomplete_calendar_dates": HISTORICAL_PM25_METADATA[
                    "missing_or_incomplete_calendar_dates"
                ],
                "files": len(HISTORICAL_PM25_ARTIFACTS),
                "output_dir": str(HISTORICAL_PM25_OUTPUT_DIR),
                "database_writes": 0,
                "training_model_unchanged": True,
            }
        )
        try:
            from IPython.display import Image as _hist_Image
            from IPython.display import display as _hist_display

            _hist_display(
                _hist_Image(
                    data=HISTORICAL_PM25_ARTIFACTS[
                        self._HIST_DIR + "Historical_Regional_Daily_MA7_Cumulative.png"
                    ]
                )
            )
            _hist_display(
                _hist_Image(
                    data=HISTORICAL_PM25_ARTIFACTS[
                        self._HIST_DIR + "Historical_Regional_Yearly_Line.png"
                    ]
                )
            )
        except ImportError:
            pass

    def _split_fingerprint(self, split):
        digest = hashlib.sha256()
        columns = [
            "province_id",
            "date",
            "target_date",
            "forecast_horizon_days",
            "target_pm25",
            "target_air_quality_class",
            *POOLED_FEATURE_COLUMNS,
        ]
        for split_name, frame in (
            ("train", split.train),
            ("validation", split.validation),
            ("test", split.test),
        ):
            digest.update(split_name.encode("utf-8"))
            digest.update(
                pd.util.hash_pandas_object(
                    frame.loc[:, columns], index=False, categorize=True
                )
                .to_numpy()
                .tobytes()
            )
        return digest.hexdigest()

    def _check_cls_keys(self, frame, partition):
        hcol = "forecast_horizon_days"
        keys = ["province_id", "date", hcol]
        required = set(self.V576_CLASSIFICATION_TRAINING_HORIZONS)
        if (
            required != set(range(1, 8))
            or hcol not in POOLED_FEATURE_COLUMNS
            or frame.duplicated(keys).any()
            or frame[keys].isna().any().any()
            or (set(frame[hcol]) != required)
            or (set(frame.province_id) != set(self.selected_provinces))
        ):
            raise ValueError(
                f"{partition} has invalid province, origin or classification horizon keys"
            )
        for h, g in frame.groupby(hcol):
            if not g.groupby("date").size().eq(len(self.selected_provinces)).all():
                raise ValueError(f"{partition} D+{h} has missing provinces")
            if not (
                pd.to_datetime(g.target_date)
                == pd.to_datetime(g.date) + pd.Timedelta(days=int(h))
            ).all():
                raise ValueError(f"{partition} D+{h} target date mismatch")
        if not np.array_equal(
            frame.target_air_quality_class.to_numpy(),
            classes_for_pm25(frame.target_pm25),
        ):
            raise ValueError(f"{partition} target class does not match future PM2.5")

    def prepare_split(
        self,
    ):
        if self.WORKFLOW_MODE != "PREVIEW":
            raise PermissionError(
                "Use Cells 02, 02A and 24 for release. No fresh split in release mode."
            )
        examples = build_pooled_examples(self.observed, self.metadata)
        example_counts = (
            examples.groupby(["province_id", "forecast_horizon_days"])
            .size()
            .unstack(fill_value=0)
        )
        class_distribution = (
            examples.groupby(["province_id", "target_air_quality_class"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=CLASS_IDS, fill_value=0)
        )
        print("Pooled examples:", len(examples))
        self.display(example_counts)
        self.display(class_distribution)
        if not examples.loc[:, POOLED_FEATURE_COLUMNS].notna().all(axis=None):
            raise ValueError(
                "Failed check: examples.loc[:, POOLED_FEATURE_COLUMNS].notna().all(axis=None)"
            )
        if not examples["target_pm25"].notna().all():
            raise ValueError("Failed check: examples['target_pm25'].notna().all()")
        self.split = pooled_chronological_split(examples, self.config)
        split_frames = {
            "train": self.split.train,
            "validation": self.split.validation,
            "test": self.split.test,
        }
        for _part, _rows in split_frames.items():
            self._check_cls_keys(_rows, _part)
        self.display(
            pd.DataFrame(
                {
                    p: f.groupby("forecast_horizon_days").size()
                    for p, f in split_frames.items()
                }
            )
        )
        split_rows = []
        date_sets = {}
        for split_name, frame in split_frames.items():
            date_sets[split_name] = set(frame["date"].unique())
            split_rows.append(
                {
                    "split": split_name,
                    "rows": len(frame),
                    "origin_dates": frame["date"].nunique(),
                    "first_origin": frame["date"].min(),
                    "last_origin": frame["date"].max(),
                    "last_target": frame["target_date"].max(),
                    "provinces": frame["province_id"].nunique(),
                }
            )
        self.display(pd.DataFrame(split_rows))
        split_origin_dates = {
            name: int(frame["date"].nunique()) for name, frame in split_frames.items()
        }
        print(
            "Embargo dates removed:",
            len(self.split.dropped_embargo_dates),
            self.split.dropped_embargo_dates,
        )
        if not date_sets["train"].isdisjoint(date_sets["validation"]):
            raise ValueError(
                "Failed check: date_sets['train'].isdisjoint(date_sets['validation'])"
            )
        if not date_sets["train"].isdisjoint(date_sets["test"]):
            raise ValueError(
                "Failed check: date_sets['train'].isdisjoint(date_sets['test'])"
            )
        if not date_sets["validation"].isdisjoint(date_sets["test"]):
            raise ValueError(
                "Failed check: date_sets['validation'].isdisjoint(date_sets['test'])"
            )
        if (
            not self.split.train["target_date"].max()
            < self.split.validation["date"].min()
        ):
            raise ValueError(
                "Failed check: self.split.train['target_date'].max() < self.split.validation['date'].min()"
            )
        if (
            not self.split.validation["target_date"].max()
            < self.split.test["date"].min()
        ):
            raise ValueError(
                "Failed check: self.split.validation['target_date'].max() < self.split.test['date'].min()"
            )
        if split_origin_dates["validation"] != self.FULL_YEAR_HOLDOUT_DAYS:
            raise RuntimeError(
                f"Validation must contain exactly 365 origin dates: {split_origin_dates}"
            )
        if split_origin_dates["test"] != self.FULL_YEAR_HOLDOUT_DAYS:
            raise RuntimeError(
                f"Test must contain exactly 365 origin dates: {split_origin_dates}"
            )
        if len(self.split.dropped_embargo_dates) != 2 * self.POOLED_EMBARGO_DAYS:
            raise RuntimeError(
                f"Expected 14 embargo dates, found {len(self.split.dropped_embargo_dates)}"
            )
        self.training_split_fingerprint = self._split_fingerprint(self.split)
        print("Split fingerprint", self.training_split_fingerprint)
