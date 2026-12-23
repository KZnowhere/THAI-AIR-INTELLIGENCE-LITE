const BANGKOK_DATE = new Intl.DateTimeFormat("en-CA", {
  timeZone: "Asia/Bangkok",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

function bangkokDate(value: Date): string {
  const parts = Object.fromEntries(
    BANGKOK_DATE.formatToParts(value)
      .filter((part) => part.type !== "literal")
      .map((part) => [part.type, part.value]),
  );
  return `${parts.year}-${parts.month}-${parts.day}`;
}

function addDays(value: string, days: number): string {
  const date = new Date(`${value}T00:00:00+07:00`);
  date.setUTCDate(date.getUTCDate() + days);
  return bangkokDate(date);
}

function finiteValues(values: unknown[]): number[] {
  return values
    .filter((value): value is number =>
      typeof value === "number" && Number.isFinite(value)
    );
}

function mean(values: unknown[]): number | null {
  const numbers = finiteValues(values);
  return numbers.length
    ? numbers.reduce((total, value) => total + value, 0) / numbers.length
    : null;
}

function sum(values: unknown[]): number | null {
  const numbers = finiteValues(values);
  return numbers.length
    ? numbers.reduce((total, value) => total + value, 0)
    : null;
}

export function forecastCovariateRows(
  provinceId: string,
  forecastOrigin: string,
  weatherJson: { hourly?: Record<string, unknown[]> },
  airJson: { hourly?: Record<string, unknown[]> },
): Record<string, unknown>[] {
  const originDate = bangkokDate(new Date(forecastOrigin));
  const weather = weatherJson?.hourly ?? {};
  const air = airJson?.hourly ?? {};
  const weatherByDate = new Map<string, number[]>();
  const airByDate = new Map<string, number[]>();
  const weatherSeen = new Set<string>();
  (weather.time ?? []).forEach((rawTime: unknown, index: number) => {
    const time = String(rawTime);
    if (
      !/^\d{4}-\d{2}-\d{2}T(?:[01]\d|2[0-3]):00$/.test(time) ||
      weatherSeen.has(time)
    ) return;
    weatherSeen.add(time);
    const date = time.slice(0, 10);
    const indexes = weatherByDate.get(date) ?? [];
    indexes.push(index);
    weatherByDate.set(date, indexes);
  });
  const airSeen = new Set<string>();
  (air.time ?? []).forEach((rawTime: unknown, index: number) => {
    const time = String(rawTime);
    if (
      !/^\d{4}-\d{2}-\d{2}T(?:[01]\d|2[0-3]):00$/.test(time) ||
      airSeen.has(time)
    ) return;
    airSeen.add(time);
    const date = time.slice(0, 10);
    const indexes = airByDate.get(date) ?? [];
    indexes.push(index);
    airByDate.set(date, indexes);
  });

  const rows: Record<string, unknown>[] = [];
  for (let horizon = 1; horizon <= 7; horizon += 1) {
    const targetDate = addDays(originDate, horizon);
    const weatherIndexes = weatherByDate.get(targetDate) ?? [];
    const airIndexes = airByDate.get(targetDate) ?? [];
    const weatherValues = (name: string) =>
      weatherIndexes.map((index) => weather[name]?.[index]);
    const airValues = (name: string) =>
      airIndexes.map((index) => air[name]?.[index]);
    const windSpeeds = weatherValues("wind_speed_10m");
    const windDirections = weatherValues("wind_direction_10m");
    const windU: number[] = [];
    const windV: number[] = [];
    for (let index = 0; index < weatherIndexes.length; index += 1) {
      const speed = windSpeeds[index];
      const direction = windDirections[index];
      if (typeof speed !== "number" || typeof direction !== "number") continue;
      if (!Number.isFinite(speed) || !Number.isFinite(direction)) continue;
      const radians = (direction * Math.PI) / 180;
      windU.push(-speed * Math.sin(radians));
      windV.push(-speed * Math.cos(radians));
    }
    const weatherHours = finiteValues(weatherValues("temperature_2m")).length;
    const airHours = finiteValues(airValues("pm2_5")).length;
    if (!weatherHours && !airHours) continue;
    const row = {
      province_id: provinceId,
      forecast_origin: forecastOrigin,
      origin_date: originDate,
      target_date: targetDate,
      forecast_horizon_days: horizon,
      forecast_temp_mean: mean(weatherValues("temperature_2m")),
      forecast_humidity_mean: mean(weatherValues("relative_humidity_2m")),
      forecast_wind_speed_mean: mean(windSpeeds),
      forecast_wind_u_mean: mean(windU),
      forecast_wind_v_mean: mean(windV),
      forecast_precip_total: sum(weatherValues("precipitation")),
      forecast_pblh_mean: mean(weatherValues("boundary_layer_height")),
      cams_pm25_mean: mean(airValues("pm2_5")),
      cams_aod_mean: mean(airValues("aerosol_optical_depth")),
      cams_dust_mean: mean(airValues("dust")),
      weather_hours: weatherHours,
      air_quality_hours: airHours,
      source: "open-meteo-best-match+cams-global",
      missingness: {
        weather: weatherHours < 18,
        pblh: finiteValues(weatherValues("boundary_layer_height")).length < 18,
        cams: airHours < 18,
        aod: finiteValues(airValues("aerosol_optical_depth")).length < 18,
      },
      provenance: {
        weather_endpoint: "api.open-meteo.com/v1/forecast",
        air_quality_endpoint: "air-quality-api.open-meteo.com/v1/air-quality",
        weather_model: "best_match",
        air_quality_model: "cams_global",
        timezone: "Asia/Bangkok",
        aggregation: "daily_from_hourly_forecast_v1",
      },
      updated_at: new Date().toISOString(),
    };
    rows.push(row);
  }
  return rows;
}
