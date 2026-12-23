-- DailyBriefing: append-only compliance & QA audit log (multi-profile).

create table if not exists audit_log (
    id          bigserial   primary key,
    created_at  timestamptz not null default now(),
    profile_id  text        not null,
    run_date    date,
    level       text,
    story_hash  text,
    event       text        not null,   -- e.g. qa_report, risk_assessment, privacy_decision
    status      text        not null,   -- e.g. pass, fail, quarantined, info
    details     jsonb       not null default '{}'::jsonb
);

create index if not exists audit_profile_created_idx on audit_log (profile_id, created_at desc);
create index if not exists audit_profile_story_idx on audit_log (profile_id, story_hash);
create index if not exists audit_event_idx on audit_log (profile_id, event, status);

alter table audit_log enable row level security;

-- Retention is per profile (compliance.audit_retention_days); the runner calls
-- the equivalent of:
--   delete from audit_log
--    where profile_id = :profile_id
--      and created_at < now() - make_interval(days => :retention_days);
