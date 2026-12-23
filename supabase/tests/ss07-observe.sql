-- One read-only statement. Compare this snapshot with the public forecast for TH-40.
-- A failed latest run is deliberately visible. Do not select the last success instead.
with active as (
  select * from public.model_registry where is_active
), latest as (
  select run_id, forecast_at, code_version, status
  from public.forecast_runs order by forecast_at desc, started_at desc limit 1
), issued as (
  select d.*, r.id as reg_id, c.id as cls_id
  from public.forecast_daily d
  join latest l on l.run_id=d.forecast_run_id
  left join active r on r.task_type='regression' and r.province_id=d.province_id
    and r.run_id=d.regression_run_id and r.model_name=d.regression_model_name
  left join active c on c.task_type='classification' and c.province_id=d.province_id
    and c.run_id=d.classifier_run_id and c.model_name=d.classifier_model_name
), registry as (
  select count(*) as slots, count(distinct (province_id,task_type)) as unique_slots,
    array_agg(distinct run_id) as active_runs,
    count(distinct runtime_artifact_uri) as unique_portable_objects,
    count(*) filter (where not exists (
      select 1 from public.model_artifacts m
      join storage.objects s on s.bucket_id='model-artifacts'
        and s.name=replace(m.storage_uri,'storage://model-artifacts/','')
      where m.model_registry_id=a.id and m.artifact_kind='serving_portable'
        and m.storage_uri=a.runtime_artifact_uri and m.sha256=a.runtime_artifact_sha256
        and m.byte_size=a.runtime_artifact_byte_size
    )) as missing_artifact_bindings
  from active a
), coverage as (
  select count(*) as issued_rows, count(distinct province_id) as provinces,
    count(distinct (province_id,forecast_horizon_days)) as unique_slots,
    count(reg_id) as matched_regressors,
    count(*) filter (where classification_source='active_classifier' and cls_id is not null) as matched_classifiers,
    count(*) filter (where classification_source='regression_threshold') as derived,
    count(*) filter (where is_experimental) as experimental,
    count(*) filter (where (
      forecast_horizon_days between 1 and 7
      and target_date=(forecast_at at time zone 'Asia/Bangkok')::date+forecast_horizon_days::integer
      and pm25_mean_forecast >= 0 and pm25_mean_forecast < 'Infinity'::float8
      and displayed_class between 1 and 5
      and pm25_p10_forecast <= pm25_p50_forecast and pm25_p50_forecast <= pm25_p90_forecast
      and ((classification_source='active_classifier' and cls_id is not null
            and displayed_class=classifier_predicted_class)
        or (classification_source='regression_threshold' and displayed_class=regression_derived_class))
    ) is not true) as inconsistent_rows,
    jsonb_agg(jsonb_build_array(target_date,pm25_mean_forecast,displayed_class,
      classification_source,round(pm25_p10_forecast::numeric),round(pm25_p90_forecast::numeric))
      order by forecast_horizon_days) filter (where province_id='TH-40') as th40
  from issued
)
select now() at time zone 'Asia/Bangkok' as checked_at,
  (select to_jsonb(l) from latest l) as forecast,
  (select to_jsonb(r) from registry r) as registry,
  (select to_jsonb(c) from coverage c) as coverage,
  (select count(*) from public.pipeline_alerts where resolved_at is null) as open_alerts;
