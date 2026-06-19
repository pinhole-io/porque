BEGIN;

CREATE TABLE IF NOT EXISTS sessions (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  metadata JSONB NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS turns (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  turn_number INT NOT NULL,
  input TEXT NOT NULL,
  modality TEXT NOT NULL DEFAULT 'text',
  mode TEXT NOT NULL,
  mode_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.5,
  system_prompt_hash TEXT NOT NULL,
  retrieval_query_id UUID NOT NULL,
  response TEXT,
  restructuring_state JSONB NOT NULL DEFAULT '{}',
  profile_version INT,
  context_snapshot JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (session_id, turn_number)
);

CREATE INDEX IF NOT EXISTS idx_turns_session ON turns (session_id, turn_number DESC);
CREATE INDEX IF NOT EXISTS idx_turns_retrieval_query ON turns (retrieval_query_id);

CREATE TABLE IF NOT EXISTS feedback_signals (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  turn_id UUID NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
  source TEXT NOT NULL,
  target TEXT NOT NULL,
  signal TEXT NOT NULL,
  confidence DOUBLE PRECISION NOT NULL DEFAULT 0.5,
  domain TEXT,
  payload JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_feedback_turn ON feedback_signals (turn_id);

COMMIT;
