BEGIN;

CREATE TABLE IF NOT EXISTS consolidation_job_runs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  job_name TEXT NOT NULL,
  input_range_start TIMESTAMPTZ NOT NULL,
  input_range_end TIMESTAMPTZ NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
  result JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  completed_at TIMESTAMPTZ,
  UNIQUE (job_name, input_range_start, input_range_end)
);

CREATE TABLE IF NOT EXISTS profile_candidates (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  proposed_version INT NOT NULL,
  profile_data JSONB NOT NULL,
  derived_from UUID[] NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'applied', 'rejected')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  applied_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS restructuring_domains (
  domain TEXT PRIMARY KEY,
  state TEXT NOT NULL CHECK (state IN ('stable', 'contested', 'restructuring')),
  correction_rate DOUBLE PRECISION NOT NULL DEFAULT 0,
  contradiction_density DOUBLE PRECISION NOT NULL DEFAULT 0,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMIT;
