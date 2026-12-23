import { forecastCovariateRows } from "../daily-sync/covariates.ts";

function check(value: unknown, why: string): asserts value {
  if (!value) throw new Error(why);
}

Deno.test("forecast days use Bangkok midnight, unique finite observations and honest CAMS gaps", () => {
  const rows = forecastCovariateRows("TH-30", "2026-12-24T17:01:00Z", {
    hourly: {
      time: [
        "2026-12-25T10:00",
        "2026-12-26T00:00",
        "2026-12-26T00:00",
        "2026-12-26T01:00",
        "2027-01-01T00:00",
        "2027-01-02T00:00",
      ],
      temperature_2m: [10, 20, 200, null, 18, 22],
      wind_speed_10m: [null, null, 1, 3],
      wind_direction_10m: [null, 180, 90, null],
      precipitation: [0, null, 20, null],
    },
  }, { hourly: { time: ["2026-12-26T00:00"], pm2_5: [0] } });
  check(
    rows.length === 2 && rows[0].forecast_horizon_days === 1 &&
      rows[1].forecast_horizon_days === 7,
    "wrong horizons",
  );
  check(
    rows[0].forecast_temp_mean === 20 && rows[0].weather_hours === 1,
    "invalid hour",
  );
  check(
    rows[0].forecast_wind_u_mean === null &&
      rows[0].forecast_precip_total === null,
    "imputed zero",
  );
  check(
    rows[0].cams_pm25_mean === 0 && rows[1].cams_pm25_mean === null &&
      rows[1].air_quality_hours === 0,
    "CAMS coverage",
  );
});

Deno.test("service-only ingestion, cursors, stale alerts, optional storage and explicit pipeline", async () => {
  const originalServe = Deno.serve;
  const originalFetch = globalThis.fetch;
  const originalGet = Deno.env.get;
  const env: Record<string, string> = {
    SUPABASE_URL: "https://example.invalid",
    SUPABASE_SERVICE_ROLE_KEY: "mock-service",
  };
  const calls: string[] = [];
  const hour = Math.floor(Date.now() / 3600000) * 3600000;
  const iso = (n: number) => new Date(hour + n * 3600000).toISOString();
  let offset = 0;
  try {
    Deno.serve = (() => ({})) as unknown as typeof Deno.serve;
    Deno.env.get = (name: string) => env[name];
    globalThis.fetch = (resource, init) => {
      const url = new URL(
        resource instanceof Request ? resource.url : String(resource),
      );
      const reply = (body: unknown) => Promise.resolve(Response.json(body));
      const table = url.pathname.split("/").pop()!;
      calls.push(table);
      if (url.hostname.endsWith("open-meteo.com")) {
        if (url.searchParams.get("timezone") === "Asia/Bangkok") {
          const next = iso(31).slice(0, 10);
          return reply({
            hourly: {
              time: [next + "T00:00"],
              pm2_5: [11],
              temperature_2m: [20],
            },
          });
        }
        return reply({
          hourly: {
            time: [iso(offset - 1), iso(offset), iso(1)],
            pm2_5: [14, 15, 16],
            temperature_2m: [22, 23, 24],
          },
        });
      }
      if (table === "isan_provinces") {
        return reply([{ province_id: "TH-30", lat: 15, lon: 102 }]);
      }
      if (["air_quality_hourly", "weather_hourly"].includes(table)) {
        if (!init?.body) return reply([{ observed_at: iso(offset - 1) }]);
        const rows = JSON.parse(String(init.body));
        check(
          rows.length === 2 &&
            rows.every((r: { observed_at: string }) =>
              Date.parse(r.observed_at) <= hour
            ),
          "future observation",
        );
      }
      return reply({});
    };
    const { handle } = await import("../daily-sync/index.ts");
    async function invoke(
      body: Record<string, unknown>,
      token = "mock-service",
    ) {
      calls.length = 0;
      return await handle(
        new Request("https://example.invalid", {
          method: "POST",
          headers: { authorization: "Bearer " + token },
          body: JSON.stringify(body),
        }),
      );
    }
    check(
      (await invoke({ run_pipeline: true }, "user")).status === 403 &&
        !calls.length,
      "caller permissions",
    );
    const normal =
      await (await invoke({ run_pipeline: "true", sync_covariates: true }))
        .json();
    check(
      normal.ok && normal.errors.length === 0 && normal.air_rows === 1 &&
        normal.weather_rows === 1,
      "ingestion counters",
    );
    check(
      normal.air_cursor === iso(0) && normal.weather_cursor === iso(0),
      "cursor advancement",
    );
    check(
      !calls.includes("forecast_covariates_daily") &&
        !calls.includes("fn_daily_pipeline") &&
        calls.includes("fn_resolve_pipeline_alert"),
      "default side effects",
    );
    offset = -2;
    const stale = await (await invoke({})).json();
    check(
      stale.errors.length === 2 && calls.includes("fn_record_pipeline_alert"),
      "stale input",
    );
    offset = 0;
    env.SYNC_FORECAST_COVARIATES = "true";
    const explicit = await (await invoke({ run_pipeline: true })).json();
    check(
      explicit.forecast_covariate_rows === 1 &&
        calls.includes("forecast_covariates_daily") && calls.filter((t) =>
            t === "fn_daily_pipeline"
          ).length === 1,
      "explicit opt-ins",
    );
  } finally {
    Deno.serve = originalServe;
    Deno.env.get = originalGet;
    globalThis.fetch = originalFetch;
  }
});
