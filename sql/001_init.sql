-- DailyBriefing: pipeline run state.
-- One row per (run_date, profile_id, level, story_hash). Re-running the same
-- day is idempotent: the runner upserts and skips completed stages.

create table if not exists runs (
    run_date        date        not null,
    profile_id      text        not null,
    level           text        not null,
    story_hash      text        not null,
    status          text        not null default 'pending',
    stage           text,
    privacy_status  text,
    video_id        text,
    details         jsonb       not null default '{}'::jsonb,
    created_at      timestamptz not null default now(),
    updated_at      timestamptz not null default now(),
    primary key (run_date, profile_id, level, story_hash)
);

create index if not exists runs_profile_story_idx on runs (profile_id, story_hash);
create index if not exists runs_profile_status_idx on runs (profile_id, status, run_date desc);

-- Supabase exposes the public schema over its REST API. Enabling RLS with no
-- policies blocks anon/authenticated API access; the pipeline connects as the
-- postgres role via the pooler and is unaffected.
alter table runs enable row level security;
