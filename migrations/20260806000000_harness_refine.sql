BEGIN;

CREATE TABLE IF NOT EXISTS harness_refine_proposals (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending', 'applied', 'rejected', 'superseded')),
  delta JSONB NOT NULL,
  trajectory_summary TEXT NOT NULL DEFAULT '',
  window_turn_ids UUID[] NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  applied_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS harness_refine_proposals_session_pending_idx
  ON harness_refine_proposals (session_id, created_at DESC)
  WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS harness_refine_snapshots (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  proposal_id UUID REFERENCES harness_refine_proposals(id) ON DELETE SET NULL,
  memory_ids UUID[] NOT NULL DEFAULT '{}',
  artifact_ids UUID[] NOT NULL DEFAULT '{}',
  profile_version_before INT,
  profile_version_after INT,
  bundle JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS harness_refine_snapshots_session_idx
  ON harness_refine_snapshots (session_id, created_at DESC);

COMMIT;
