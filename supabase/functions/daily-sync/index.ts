import { createClient, type SupabaseClient } from "@supabase/supabase-js";

import { forecastCovariateRows } from "./covariates.ts";

const FETCH_TIMEOUT_MS = 20_000;
const MAX_SOURCE_LAG_MS = 60 * 60 * 1_000;
const FAILURE_FINGERPRINT = "scheduled-job-failure";
const US_AQI_BREAKPOINTS = [
  [0, 12, 0, 50],
  [12.1, 35.4, 51, 100],
  [35.5, 55.4, 101, 150],
  [55.5, 150.4, 151, 200],
  [150.5, 250.4, 201, 300],
  [250.5, 500.4, 301, 500],
];

function pm25ToAqi(pm: number): number {
  for (const [cl, ch, il, ih] of US_AQI_BREAKPOINTS) {
    if (pm >= cl && pm <= ch) {
      return Math.round(((ih - il) / (ch - cl)) * (pm - cl) + il);
    }
  }
  return pm > 500.4 ? 500 : 0;
}

function aqiCategory(aqi: number): string {
  if (aqi <= 50) return "Good";
  if (aqi <= 100) return "Moderate";
  if (aqi <= 150) return "Unhealthy for Sensitive Groups";
  if (aqi <= 200) return "Unhealthy";
  if (aqi <= 300) return "Very Unhealthy";
  return "Hazardous";
}

function haversine(la1: number, lo1: number, la2: number, lo2: number): number {
  const radiusKm = 6371;
  const toRad = (degrees: number) => (degrees * Math.PI) / 180;
  const dLat = toRad(la2 - la1);
  const dLon = toRad(lo2 - lo1);
  const a = Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(la1)) *
      Math.cos(toRad(la2)) *
      Math.sin(dLon / 2) ** 2;
  return 2 * radiusKm * Math.asin(Math.sqrt(a));
}

async function fetchWithRetry(
  url: string,
  attempts = 3,
): Promise<Response> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
    try {
      const response = await fetch(url, { signal: controller.signal });
      if (!response.ok) throw new Error(`Upstream HTTP ${response.status}`);
      return response;
    } catch (error) {
      lastError = error;
      if (attempt < attempts) {
        await new Promise((resolve) =>
          setTimeout(resolve, Math.min(500 * 2 ** (attempt - 1), 2_000))
        );
      }
    } finally {
      clearTimeout(timeout);
    }
  }
  throw lastError;
}

async function setSyncState(
  sb: SupabaseClient,
  job: string,
  status: string,
  records: number,
  durationMs: number,
  error: string | null,
  cursorAt: string | null,
): Promise<void> {
  const patch: Record<string, unknown> = {
    status,
    last_run_at: new Date().toISOString(),
    records_processed: records,
    duration_ms: durationMs,
    error_msg: error,
    cursor_at: cursorAt,
    updated_at: new Date().toISOString(),
  };
  if (status === "success") patch.last_success_at = new Date().toISOString();
  const { error: writeError } = await sb.from("sync_state").update(patch).eq(
    "job_name",
    job,
  );
  if (writeError) throw new Error("Unable to update sync state for " + job);
}

async function updatePipelineAlert(
  sb: SupabaseClient,
  errors: string[],
  details: Record<string, unknown>,
): Promise<void> {
  if (errors.length) {
    await sb.rpc("fn_record_pipeline_alert", {
      p_job_name: "daily-sync",
      p_fingerprint: FAILURE_FINGERPRINT,
      p_message: errors.slice(0, 5).join(" | "),
      p_severity: "warning",
      p_details: details,
    });
  } else {
    await sb.rpc("fn_resolve_pipeline_alert", {
      p_job_name: "daily-sync",
      p_fingerprint: FAILURE_FINGERPRINT,
    });
  }
}

function openMeteoUtcIso(value: string): string {
  const hasTimeZone = /(?:Z|[+-]\d{2}:\d{2})$/.test(value);
  return new Date(hasTimeZone ? value : `${value}Z`).toISOString();
}

function maxIso(left: string | null, right: string | null): string | null {
  if (!left) return right;
  if (!right) return left;
  return new Date(left).getTime() >= new Date(right).getTime() ? left : right;
}

function sourceStatus(
  errors: string[],
  prefix: string,
  cursorAt: string | null,
  currentHourMs: number,
): { status: string; error: string | null } {
  const sourceErrors = errors.filter((error) => error.startsWith(prefix));
  if (sourceErrors.length) {
    return { status: "partial", error: sourceErrors.slice(0, 3).join(" | ") };
  }
  if (
    !cursorAt ||
    currentHourMs - new Date(cursorAt).getTime() > MAX_SOURCE_LAG_MS
  ) {
    return {
      status: "stale",
      error: `${
        prefix.replace(/\s+$/, "")
      } cursor is more than one hour behind`,
    };
  }
  return { status: "success", error: null };
}

export async function handle(request: Request): Promise<Response> {
  const startedAt = new Date().toISOString();
  const startedMs = Date.now();
  const currentHourMs = Math.floor(Date.now() / 3_600_000) * 3_600_000;
  const currentHourIso = new Date(currentHourMs).toISOString();
  const supabaseUrl = Deno.env.get("SUPABASE_URL");
  const serviceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY");
  if (!supabaseUrl || !serviceKey) {
    return Response.json(
      { ok: false, error: "Supabase service role is not configured" },
      { status: 500 },
    );
  }
  // JWT validation alone also accepts user tokens. Only the scheduled server may write.
  if (request.headers.get("authorization") !== "Bearer " + serviceKey) {
    return Response.json({ ok: false, error: "Forbidden" }, { status: 403 });
  }
  const supabase = createClient(supabaseUrl, serviceKey, {
    auth: { persistSession: false },
  });

  try {
    const { data: provinces, error: provinceError } = await supabase
      .from("isan_provinces")
      .select("province_id, lat, lon");
    if (provinceError) throw provinceError;
    if (!provinces?.length) throw new Error("no provinces");

    const [
      { data: airCursorRow, error: airError },
      { data: weatherCursorRow, error: weatherError },
    ] = await Promise.all([
      supabase
        .from("air_quality_hourly")
        .select("observed_at")
        .eq("source", "open-meteo")
        .lte("observed_at", currentHourIso)
        .order("observed_at", { ascending: false })
        .limit(1)
        .maybeSingle(),
      supabase
        .from("weather_hourly")
        .select("observed_at")
        .eq("source", "open-meteo")
        .lte("observed_at", currentHourIso)
        .order("observed_at", { ascending: false })
        .limit(1)
        .maybeSingle(),
    ]);
    if (airError || weatherError) {
      throw new Error("Unable to read source cursors");
    }
    const airCursorBefore = airCursorRow?.observed_at ?? null;
    const weatherCursorBefore = weatherCursorRow?.observed_at ?? null;
    const airCursorBeforeMs = airCursorBefore
      ? new Date(airCursorBefore).getTime()
      : Number.NEGATIVE_INFINITY;
    const weatherCursorBeforeMs = weatherCursorBefore
      ? new Date(weatherCursorBefore).getTime()
      : Number.NEGATIVE_INFINITY;

    // Opt in only after storage migration and vintage validation, never from request input.
    const syncCovariates = Deno.env.get("SYNC_FORECAST_COVARIATES") === "true";
    let forecastCovariateCount = 0;
    let airRows = 0;
    let weatherRows = 0;
    let airCursorAfter = airCursorBefore;
    let weatherCursorAfter = weatherCursorBefore;
    const errors: string[] = [];
    const airStartedMs = Date.now();

    for (const province of provinces) {
      try {
        const airUrl = "https://air-quality-api.open-meteo.com/v1/air-quality" +
          `?latitude=${province.lat}&longitude=${province.lon}` +
          "&hourly=pm2_5,pm10&past_days=2&forecast_days=1&timezone=UTC";
        const airResponse = await fetchWithRetry(airUrl);
        const airJson = await airResponse.json();
        const airTimes = airJson?.hourly?.time ?? [];
        const pm25 = airJson?.hourly?.pm2_5 ?? [];
        const pm10 = airJson?.hourly?.pm10 ?? [];
        const airBatch = airTimes
          .map((observedAt: string, index: number) => {
            const value = pm25[index];
            if (!Number.isFinite(value) || value < 0) return null;
            const observedAtIso = openMeteoUtcIso(observedAt);
            if (new Date(observedAtIso).getTime() > currentHourMs) return null;
            const aqi = pm25ToAqi(value);
            return {
              province_id: province.province_id,
              observed_at: observedAtIso,
              pm25: value,
              pm10: pm10[index] ?? null,
              aqi,
              aqi_category: aqiCategory(aqi),
              station_id: null,
              source: "open-meteo",
            };
          })
          .filter(Boolean);
        if (!airBatch.length) {
          errors.push(`air ${province.province_id}: no valid observations`);
        }
        if (airBatch.length) {
          const { error } = await supabase
            .from("air_quality_hourly")
            .upsert(airBatch, {
              onConflict: "province_id,observed_at,source",
            });
          if (error) {
            errors.push(`air ${province.province_id}: ${error.message}`);
          } else {
            airRows += airBatch.filter(
              (row: { observed_at: string } | null) =>
                new Date(row!.observed_at).getTime() > airCursorBeforeMs,
            ).length;
            for (const row of airBatch) {
              airCursorAfter = maxIso(airCursorAfter, row!.observed_at);
            }
          }
        }
      } catch (error) {
        errors.push(`air ${province.province_id}: ${String(error)}`);
      }
      try {
        const weatherUrl = "https://api.open-meteo.com/v1/forecast" +
          `?latitude=${province.lat}&longitude=${province.lon}` +
          "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m," +
          "wind_direction_10m,surface_pressure,precipitation,cloud_cover," +
          "visibility&past_days=2&forecast_days=1&timezone=UTC";
        const weatherResponse = await fetchWithRetry(weatherUrl);
        const weatherJson = await weatherResponse.json();
        const hourly = weatherJson?.hourly ?? {};
        const weatherBatch = (hourly.time ?? [])
          .map((observedAt: string, index: number) => {
            const temperature = hourly.temperature_2m?.[index];
            if (!Number.isFinite(temperature)) return null;
            const observedAtIso = openMeteoUtcIso(observedAt);
            if (new Date(observedAtIso).getTime() > currentHourMs) return null;
            return {
              province_id: province.province_id,
              observed_at: observedAtIso,
              temperature,
              humidity: hourly.relative_humidity_2m?.[index] ?? null,
              wind_speed: hourly.wind_speed_10m?.[index] ?? null,
              wind_direction: hourly.wind_direction_10m?.[index] ?? null,
              pressure: hourly.surface_pressure?.[index] ?? null,
              precipitation: hourly.precipitation?.[index] ?? null,
              cloud_cover: hourly.cloud_cover?.[index] ?? null,
              visibility: hourly.visibility?.[index] ?? null,
              source: "open-meteo",
            };
          })
          .filter(Boolean);
        if (!weatherBatch.length) {
          errors.push(`wx ${province.province_id}: no valid observations`);
        }
        if (weatherBatch.length) {
          const { error } = await supabase
            .from("weather_hourly")
            .upsert(weatherBatch, {
              onConflict: "province_id,observed_at,source",
            });
          if (error) {
            errors.push(`wx ${province.province_id}: ${error.message}`);
          } else {
            weatherRows += weatherBatch.filter(
              (row: { observed_at: string } | null) =>
                new Date(row!.observed_at).getTime() > weatherCursorBeforeMs,
            ).length;
            for (const row of weatherBatch) {
              weatherCursorAfter = maxIso(weatherCursorAfter, row!.observed_at);
            }
          }
        }
      } catch (error) {
        errors.push(`wx ${province.province_id}: ${String(error)}`);
      }
      if (syncCovariates) {
        try {
          const weatherForecastUrl = "https://api.open-meteo.com/v1/forecast" +
            `?latitude=${province.lat}&longitude=${province.lon}` +
            "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m," +
            "wind_direction_10m,precipitation,boundary_layer_height" +
            "&wind_speed_unit=ms&forecast_days=8&timezone=Asia%2FBangkok";
          const airForecastUrl =
            "https://air-quality-api.open-meteo.com/v1/air-quality" +
            `?latitude=${province.lat}&longitude=${province.lon}` +
            "&hourly=pm2_5,aerosol_optical_depth,dust" +
            "&domains=cams_global&forecast_days=7&timezone=Asia%2FBangkok";
          const [weatherForecastResponse, airForecastResponse] = await Promise
            .all([
              fetchWithRetry(weatherForecastUrl),
              fetchWithRetry(airForecastUrl),
            ]);
          const [weatherForecastJson, airForecastJson] = await Promise.all([
            weatherForecastResponse.json(),
            airForecastResponse.json(),
          ]);
          const covariates = forecastCovariateRows(
            province.province_id,
            startedAt,
            weatherForecastJson,
            airForecastJson,
          );
          if (!covariates.length) throw new Error("no usable forecast hours");
          const { error } = await supabase
            .from("forecast_covariates_daily")
            .upsert(covariates, {
              onConflict: "province_id,origin_date,target_date,source",
            });
          if (error) {
            errors.push(`covariates ${province.province_id}: ${error.message}`);
          } else {
            forecastCovariateCount += covariates.length;
          }
        } catch (error) {
          errors.push(`covariates ${province.province_id}: ${String(error)}`);
        }
      }
    }

    const airFinishedMs = Date.now();
    const airState = sourceStatus(
      errors,
      "air ",
      airCursorAfter,
      currentHourMs,
    );
    const weatherState = sourceStatus(
      errors,
      "wx ",
      weatherCursorAfter,
      currentHourMs,
    );
    await setSyncState(
      supabase,
      "pm25_sync",
      airState.status,
      airRows,
      airFinishedMs - airStartedMs,
      airState.error,
      airCursorAfter,
    );
    await setSyncState(
      supabase,
      "weather_sync",
      weatherState.status,
      weatherRows,
      airFinishedMs - airStartedMs,
      weatherState.error,
      weatherCursorAfter,
    );
    if (airState.status === "stale" && airState.error) {
      errors.push(`air ${airState.error}`);
    }
    if (weatherState.status === "stale" && weatherState.error) {
      errors.push(`wx ${weatherState.error}`);
    }

    const hotspotStartedMs = Date.now();
    let hotspotRows = 0;
    const firmsKey = Deno.env.get("FIRMS_MAP_KEY");
    if (firmsKey) {
      try {
        const area = "100.5,13.8,106.2,18.6";
        const firmsUrl =
          `https://firms.modaps.eosdis.nasa.gov/api/area/csv/${firmsKey}` +
          `/VIIRS_SNPP_NRT/${area}/2`;
        const firmsResponse = await fetchWithRetry(firmsUrl);
        const csv = await firmsResponse.text();
        const lines = csv.trim().split("\n");
        const header = lines[0].split(",");
        const latitudeIndex = header.indexOf("latitude");
        const longitudeIndex = header.indexOf("longitude");
        const frpIndex = header.indexOf("frp");
        const confidenceIndex = header.indexOf("confidence");
        const dateIndex = header.indexOf("acq_date");
        const aggregates = new Map<
          string,
          {
            count: number;
            totalFrp: number;
            maxFrp: number;
            highConfidence: number;
            provinceId: string;
            date: string;
          }
        >();

        for (let index = 1; index < lines.length; index += 1) {
          const columns = lines[index].split(",");
          const latitude = Number.parseFloat(columns[latitudeIndex]);
          const longitude = Number.parseFloat(columns[longitudeIndex]);
          if (Number.isNaN(latitude) || Number.isNaN(longitude)) continue;
          const frp = frpIndex >= 0
            ? Number.parseFloat(columns[frpIndex]) || 0
            : 0;
          const confidence = confidenceIndex >= 0
            ? columns[confidenceIndex]
            : "";
          const observedDate = dateIndex >= 0
            ? columns[dateIndex]
            : new Date().toISOString().slice(0, 10);
          let nearestProvince = "";
          let nearestDistance = Number.POSITIVE_INFINITY;
          for (const candidate of provinces) {
            const distance = haversine(
              latitude,
              longitude,
              Number(candidate.lat),
              Number(candidate.lon),
            );
            if (distance < nearestDistance) {
              nearestDistance = distance;
              nearestProvince = candidate.province_id;
            }
          }
          if (nearestDistance > 150) continue;
          const key = `${nearestProvince}|${observedDate}`;
          const current = aggregates.get(key) ?? {
            count: 0,
            totalFrp: 0,
            maxFrp: 0,
            highConfidence: 0,
            provinceId: nearestProvince,
            date: observedDate,
          };
          current.count += 1;
          current.totalFrp += frp;
          current.maxFrp = Math.max(current.maxFrp, frp);
          if (
            confidence === "h" ||
            confidence === "high" ||
            Number.parseInt(confidence, 10) >= 80
          ) {
            current.highConfidence += 1;
          }
          aggregates.set(key, current);
        }

        const hotspotBatch = [...aggregates.values()].map((value) => ({
          province_id: value.provinceId,
          date: value.date,
          hotspot_count: value.count,
          total_frp: Math.round(value.totalFrp * 100) / 100,
          max_frp: Math.round(value.maxFrp * 100) / 100,
          high_confidence_count: value.highConfidence,
          source: "firms-viirs",
        }));
        if (hotspotBatch.length) {
          const { error } = await supabase
            .from("hotspot_daily")
            .upsert(hotspotBatch, {
              onConflict: "province_id,date,source",
            });
          if (error) errors.push(`hotspot: ${error.message}`);
          else hotspotRows = hotspotBatch.length;
        }
        await setSyncState(
          supabase,
          "hotspot_sync",
          errors.some(
              (error) =>
                error.startsWith("firms") || error.startsWith("hotspot"),
            )
            ? "partial"
            : "success",
          hotspotRows,
          Date.now() - hotspotStartedMs,
          null,
          null,
        );
      } catch {
        await setSyncState(
          supabase,
          "hotspot_sync",
          "error",
          0,
          Date.now() - hotspotStartedMs,
          "FIRMS source unavailable",
          null,
        );
        errors.push("hotspot: FIRMS source unavailable");
      }
    } else {
      await setSyncState(
        supabase,
        "hotspot_sync",
        "skipped",
        0,
        0,
        "FIRMS_MAP_KEY not set",
        null,
      );
    }

    let runPipeline = false;
    if (request.method === "POST") {
      const body = await request.json().catch(() => ({}));
      runPipeline = body?.run_pipeline === true;
    }
    let pipeline: Record<string, unknown> = {
      status: "skipped",
      reason: "ingestion_only",
    };
    if (runPipeline) {
      const { data, error: pipelineError } = await supabase.rpc(
        "fn_daily_pipeline",
      );
      if (pipelineError) errors.push(`pipeline: ${pipelineError.message}`);
      else pipeline = data ?? { status: "unknown" };
    }

    const alertDetails = {
      air_rows: airRows,
      weather_rows: weatherRows,
      hotspot_rows: hotspotRows,
      forecast_covariate_rows: forecastCovariateCount,
      air_cursor_before: airCursorBefore,
      air_cursor_after: airCursorAfter,
      weather_cursor_before: weatherCursorBefore,
      weather_cursor_after: weatherCursorAfter,
      pipeline_requested: runPipeline,
      pipeline,
    };
    await updatePipelineAlert(supabase, errors, alertDetails);
    await supabase.from("cron_log").insert({
      job_name: "daily-sync",
      started_at: startedAt,
      finished_at: new Date().toISOString(),
      status: errors.length ? "partial" : "success",
      duration_ms: Date.now() - startedMs,
      records_in: airRows + weatherRows + hotspotRows,
      records_out: Number(pipeline?.daily_rows_built ?? 0) +
        Number(pipeline?.fallback_forecast_rows ?? 0),
      error_msg: errors.length ? errors.slice(0, 5).join(" | ") : null,
      meta: alertDetails,
    });

    return Response.json({
      ok: true,
      air_rows: airRows,
      weather_rows: weatherRows,
      hotspot_rows: hotspotRows,
      forecast_covariate_rows: forecastCovariateCount,
      air_cursor: airCursorAfter,
      weather_cursor: weatherCursorAfter,
      pipeline,
      errors: errors.slice(0, 10),
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    await updatePipelineAlert(
      supabase,
      [message],
      { phase: "unhandled", started_at: startedAt },
    );
    return Response.json({ ok: false, error: message }, { status: 500 });
  }
}
Deno.serve(handle);
