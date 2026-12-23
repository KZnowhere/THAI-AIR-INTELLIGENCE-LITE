-- Empty, disposable PostgreSQL only. Run with psql -X -v ON_ERROR_STOP=1 -f.
-- No connection details or database credentials are taken from the project.
begin;
do $$
begin
  if exists (select from pg_class where relnamespace = 'public'::regnamespace)
     or exists (select from pg_roles where rolname in ('anon','authenticated','service_role'))
  then raise exception 'SS07 requires a fresh, empty PostgreSQL cluster';
  end if;
end $$;
create role anon;
create role authenticated;
create role service_role;
create table public.isan_provinces (province_id text primary key);
create table public.model_registry (
  id bigint generated always as identity primary key, province_id text, task_type text,
  model_name text, run_id uuid, is_active boolean not null, trained_at timestamptz default now(),
  activated_at timestamptz, eligibility_status boolean default true, eligibility_reason text,
  feature_schema jsonb default '{"columns":["pm25_mean"]}', model_params jsonb default '{}',
  runtime_artifact_uri text, runtime_artifact_sha256 text, runtime_artifact_byte_size bigint,
  runtime_artifact_format text, evidence_status text default 'validated', metrics jsonb
);
create unique index ss07_single_active on public.model_registry(province_id,task_type) where is_active;
create table public.model_artifacts (
  model_registry_id bigint, artifact_kind text, storage_uri text, sha256 text
);
\ir ../migrations/20260808055329_portable_pooled_activation_contract.sql
\ir ../migrations/20260923014500_v575_production_activation_contract.sql

do $test$
declare
  previous uuid := gen_random_uuid();
  candidate uuid := gen_random_uuid();
  plan jsonb;
  before_ids jsonb;
  applied jsonb;
  restored jsonb;
  receipt uuid;
begin
  insert into public.isan_provinces select 'TH-' || i from generate_series(30,49) i;
  insert into public.model_registry(province_id,task_type,run_id,model_name,is_active,activated_at)
  select province_id,t,previous,'previous',true,now()-interval '1 day'
  from public.isan_provinces cross join unnest(array['regression','classification']) t;
  select jsonb_agg(jsonb_build_array(id,activated_at) order by id) into before_ids
  from public.model_registry where is_active;
  insert into public.model_registry(province_id,task_type,run_id,model_name,is_active,
    runtime_artifact_uri,runtime_artifact_sha256,runtime_artifact_byte_size,runtime_artifact_format,metrics)
  select province_id, task_type, candidate, 'test-' || task_type, false,
    'storage://model-artifacts/test/' || id, repeat('a',64),100,'json+gzip',
    '{"metric_class_contract":[1,2,3,4,5],"per_class":{"4":{"support":5},"5":{"support":5}}}'::jsonb
    from public.model_registry where is_active;
  insert into public.model_artifacts
    select id,'serving_portable',runtime_artifact_uri,runtime_artifact_sha256
    from public.model_registry where run_id=candidate;
  select jsonb_agg(jsonb_build_object('province_id',province_id,'task_type',task_type,
      'action','activate_candidate','model_name',model_name) order by id)
    into plan from public.model_registry where run_id=candidate;
  begin
    perform public.fn_apply_daily_model_activation(candidate,plan - 0);
    raise exception 'accepted an incomplete plan';
  exception when others then
    if sqlerrm not like 'activation plan must contain exactly %' then raise; end if;
  end;
  begin
    update public.model_registry set metrics = '{}' where run_id=candidate and task_type='classification';
    perform public.fn_apply_daily_model_activation(candidate,plan);
    raise exception 'accepted invalid evidence';
  exception when others then
    if sqlerrm not like 'classification candidate lacks validated five-class evidence%' then raise; end if;
  end;
  if exists(select from public.model_activation_audit) or
     (select count(*) from public.model_registry where run_id=previous and is_active) <> 40
    then raise exception 'failed preflight changed live state'; end if;
  perform public.fn_preflight_daily_model_activation(candidate,plan);
  applied := public.fn_apply_daily_model_activation(candidate,plan);
  receipt := (applied->>'activation_id')::uuid;
  if receipt is null or (select count(*) from public.model_registry where run_id=candidate and is_active) <> 40
    then raise exception 'apply mismatch'; end if;
  restored := public.fn_rollback_daily_model_activation(receipt);
  if restored->>'status' is distinct from 'rolled_back'
    or not exists(select from public.model_activation_audit where activation_id=receipt
        and status='rolled_back' and before_state=rollback_state)
    or (select jsonb_agg(jsonb_build_array(id,activated_at) order by id)
        from public.model_registry where is_active) is distinct from before_ids
    then raise exception 'original registry IDs or timestamps not restored'; end if;
  begin
    perform public.fn_rollback_daily_model_activation(receipt);
    raise exception 'accepted a duplicate rollback';
  exception when others then
    if sqlerrm not like 'activation % cannot be rolled back from status rolled_back' then raise; end if;
  end;
  raise notice 'SS07 PASS 40 exact restores, incomplete plan, missing evidence and duplicate rollback rejected';
end $test$;
rollback;
