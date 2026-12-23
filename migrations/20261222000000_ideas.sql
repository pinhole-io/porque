BEGIN;

CREATE TABLE IF NOT EXISTS idea_runs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  agent_id TEXT NOT NULL,
  topic TEXT NOT NULL,
  stage TEXT NOT NULL DEFAULT 'pending',
  rounds_completed INT NOT NULL DEFAULT 0,
  model_calls INT NOT NULL DEFAULT 0,
  drafts_generated INT NOT NULL DEFAULT 0,
  filtered_out INT NOT NULL DEFAULT 0,
  prior_work_rejected INT NOT NULL DEFAULT 0,
  tests_run INT NOT NULL DEFAULT 0,
  obvious_list JSONB NOT NULL DEFAULT '[]',
  search_queries JSONB NOT NULL DEFAULT '[]',
  incomplete_prior_work BOOLEAN NOT NULL DEFAULT FALSE,
  error_message TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  completed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_idea_runs_agent_created
  ON idea_runs (agent_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_idea_runs_stage
  ON idea_runs (stage);

CREATE TABLE IF NOT EXISTS ideas (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  run_id UUID NOT NULL REFERENCES idea_runs(id) ON DELETE CASCADE,
  agent_id TEXT NOT NULL,
  claim TEXT NOT NULL,
  mechanism TEXT NOT NULL,
  is_wild BOOLEAN NOT NULL DEFAULT FALSE,
  is_code BOOLEAN NOT NULL DEFAULT FALSE,
  novelty_rationale TEXT NOT NULL DEFAULT '',
  sources JSONB NOT NULL DEFAULT '[]',
  closest_match JSONB,
  status TEXT NOT NULL,
  rejection_reason TEXT,
  test_status TEXT NOT NULL DEFAULT 'not_run',
  evidence TEXT NOT NULL DEFAULT '',
  embedding DOUBLE PRECISION[] NOT NULL DEFAULT '{}',
  user_outcome TEXT,
  outcome_note TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ideas_run_status
  ON ideas (run_id, status);

CREATE INDEX IF NOT EXISTS idx_ideas_agent_status
  ON ideas (agent_id, status, created_at DESC);

COMMIT;
