BEGIN;

ALTER TABLE idea_runs
  ADD COLUMN IF NOT EXISTS parent_idea_id UUID REFERENCES ideas(id) ON DELETE SET NULL;

ALTER TABLE ideas
  ADD COLUMN IF NOT EXISTS parent_idea_id UUID REFERENCES ideas(id) ON DELETE SET NULL;

CREATE TABLE IF NOT EXISTS idea_expansions (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  idea_id UUID NOT NULL REFERENCES ideas(id) ON DELETE CASCADE,
  agent_id TEXT NOT NULL,
  report TEXT NOT NULL,
  sources JSONB NOT NULL DEFAULT '[]',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_idea_expansions_idea_created
  ON idea_expansions (idea_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_idea_runs_parent_idea
  ON idea_runs (parent_idea_id);

CREATE INDEX IF NOT EXISTS idx_ideas_parent_idea
  ON ideas (parent_idea_id);

COMMIT;
