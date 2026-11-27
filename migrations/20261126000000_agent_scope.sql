BEGIN;

-- 1. Add agent_id (backfilled to 'owner', then drop default) across all scoped tables.

ALTER TABLE memories
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE memories
  ALTER COLUMN agent_id DROP DEFAULT;

ALTER TABLE sessions
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE sessions
  ALTER COLUMN agent_id DROP DEFAULT;

ALTER TABLE turns
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE turns
  ALTER COLUMN agent_id DROP DEFAULT;

ALTER TABLE goals
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE goals
  ALTER COLUMN agent_id DROP DEFAULT;

ALTER TABLE user_profile
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE user_profile
  ALTER COLUMN agent_id DROP DEFAULT;

ALTER TABLE artifacts
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE artifacts
  ALTER COLUMN agent_id DROP DEFAULT;

ALTER TABLE profile_candidates
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE profile_candidates
  ALTER COLUMN agent_id DROP DEFAULT;

ALTER TABLE restructuring_domains
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE restructuring_domains
  ALTER COLUMN agent_id DROP DEFAULT;

ALTER TABLE consolidation_job_runs
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE consolidation_job_runs
  ALTER COLUMN agent_id DROP DEFAULT;

ALTER TABLE retrieval_log
  ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE retrieval_log
  ALTER COLUMN agent_id DROP DEFAULT;

-- 2. Replace unscoped uniqueness / primary-key constraints with agent-scoped constraints.

ALTER TABLE user_profile
  DROP CONSTRAINT IF EXISTS user_profile_version_key;
ALTER TABLE user_profile
  ADD CONSTRAINT user_profile_agent_id_version_key UNIQUE (agent_id, version);

ALTER TABLE restructuring_domains
  DROP CONSTRAINT IF EXISTS restructuring_domains_pkey;
ALTER TABLE restructuring_domains
  ADD CONSTRAINT restructuring_domains_pkey PRIMARY KEY (agent_id, domain);

-- Postgres truncates auto-generated constraint names exceeding 63 bytes; drop by exact definition
-- as well as common generated names so existing databases migrate cleanly.
ALTER TABLE consolidation_job_runs
  DROP CONSTRAINT IF EXISTS consolidation_job_runs_job_name_input_range_start_input_ran_key;
DO $$
DECLARE
  con_name text;
BEGIN
  SELECT c.conname INTO con_name
  FROM pg_constraint c
  JOIN pg_class t ON t.oid = c.conrelid
  JOIN pg_namespace n ON n.oid = t.relnamespace
  WHERE n.nspname = current_schema()
    AND t.relname = 'consolidation_job_runs'
    AND c.contype = 'u'
    AND pg_get_constraintdef(c.oid) = 'UNIQUE (job_name, input_range_start, input_range_end)';
  IF con_name IS NOT NULL THEN
    EXECUTE format('ALTER TABLE consolidation_job_runs DROP CONSTRAINT %I', con_name);
  END IF;
END $$;
ALTER TABLE consolidation_job_runs
  ADD CONSTRAINT consolidation_job_runs_agent_job_range_key
  UNIQUE (agent_id, job_name, input_range_start, input_range_end);

-- 3. Drop ON DELETE CASCADE on memory_index_outbox.memory_id so delete ops survive memory row deletion,
--    and backfill agent_id into unprocessed/existing outbox payloads.

ALTER TABLE memory_index_outbox
  DROP CONSTRAINT IF EXISTS memory_index_outbox_memory_id_fkey;

UPDATE memory_index_outbox
   SET payload = jsonb_set(
     CASE WHEN jsonb_typeof(payload) = 'object' THEN payload ELSE '{}'::jsonb END,
     '{agent_id}',
     '"owner"',
     true
   )
 WHERE NOT (payload ? 'agent_id');

-- 4. Composite indexes for agent-scoped lookups.

CREATE INDEX IF NOT EXISTS idx_memories_agent_updated
  ON memories (agent_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_agent_domain
  ON memories (agent_id, domain);
CREATE INDEX IF NOT EXISTS idx_memories_agent_type
  ON memories (agent_id, memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_agent_valid
  ON memories (agent_id, valid_from, valid_until);

CREATE INDEX IF NOT EXISTS idx_sessions_agent_created
  ON sessions (agent_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_turns_agent_session
  ON turns (agent_id, session_id, turn_number DESC);
CREATE INDEX IF NOT EXISTS idx_turns_agent_created
  ON turns (agent_id, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_goals_agent_status_updated
  ON goals (agent_id, status, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_artifacts_agent_domain
  ON artifacts (agent_id, domain, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_profile_candidates_agent_status
  ON profile_candidates (agent_id, status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_retrieval_log_agent_query
  ON retrieval_log (agent_id, retrieval_query_id);

COMMIT;
