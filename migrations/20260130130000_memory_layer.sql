BEGIN;

CREATE TABLE IF NOT EXISTS memories (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  content TEXT NOT NULL,
  summary TEXT,
  memory_type TEXT NOT NULL CHECK (memory_type IN ('fact', 'interaction', 'pattern')),
  valid_from TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  valid_until TIMESTAMPTZ,
  confidence DOUBLE PRECISION NOT NULL DEFAULT 0.8,
  importance DOUBLE PRECISION NOT NULL DEFAULT 0.5,
  applies_when JSONB,
  projects TEXT[] NOT NULL DEFAULT '{}',
  domain TEXT,
  supersedes_id UUID REFERENCES memories(id),
  retrieval_count INT NOT NULL DEFAULT 0,
  last_reinforced TIMESTAMPTZ,
  state TEXT NOT NULL DEFAULT 'stable' CHECK (state IN ('stable', 'contested', 'restructuring')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memories_type ON memories (memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_domain ON memories (domain);
CREATE INDEX IF NOT EXISTS idx_memories_projects ON memories USING gin (projects);
CREATE INDEX IF NOT EXISTS idx_memories_valid ON memories (valid_from, valid_until);
CREATE INDEX IF NOT EXISTS idx_memories_state ON memories (state);

CREATE TABLE IF NOT EXISTS memory_edges (
   from_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
   to_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
   edge_type TEXT NOT NULL CHECK (edge_type IN ('relates_to', 'contradicts', 'supports', 'supersedes')),
   weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
   created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
   PRIMARY KEY (from_id, to_id, edge_type)
);

CREATE TABLE IF NOT EXISTS contradictions (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  memory_a_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  memory_b_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  domain TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('active', 'resolved', 'coherence_tension')),
  resolution TEXT,
  detected_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  resolved_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS user_profile (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  version INT NOT NULL,
  profile_data JSONB NOT NULL,
  derived_from UUID[] NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  supersedes_id UUID REFERENCES user_profile(id),
  UNIQUE (version)
);

CREATE TABLE IF NOT EXISTS goals (
   id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
   statement TEXT NOT NULL,
   goal_type TEXT NOT NULL,
   status TEXT NOT NULL,
   confidence DOUBLE PRECISION NOT NULL DEFAULT 0.7,
   derived_from UUID[] NOT NULL DEFAULT '{}',
   created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
   updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS retrieval_log (
  id BIGSERIAL PRIMARY KEY,
  retrieval_query_id UUID NOT NULL,
  session_id UUID,
  memory_id UUID REFERENCES memories(id) ON DELETE SET NULL,
  action TEXT NOT NULL,
  scores_json JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_retrieval_log_query ON retrieval_log (retrieval_query_id);

CREATE TABLE IF NOT EXISTS memory_index_outbox (
   id BIGSERIAL PRIMARY KEY,
   memory_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
   op TEXT NOT NULL CHECK (op IN ('upsert','delete')),
   payload JSONB NOT NULL DEFAULT '{}',
   created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
   processed_at TIMESTAMPTZ,
   UNIQUE (memory_id)
);

COMMIT;
