BEGIN;

CREATE TABLE IF NOT EXISTS artifacts (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  artifact_type TEXT NOT NULL,
  title TEXT NOT NULL,
  content_ref TEXT NOT NULL DEFAULT 'inline',
  version INT NOT NULL DEFAULT 1,
  supersedes_id UUID REFERENCES artifacts(id),
  projects TEXT[] NOT NULL DEFAULT '{}',
  domain TEXT,
  metadata JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_artifacts_domain ON artifacts (domain);
CREATE INDEX IF NOT EXISTS idx_artifacts_projects ON artifacts USING gin (projects);

CREATE TABLE IF NOT EXISTS artifact_contents (
  artifact_id UUID PRIMARY KEY REFERENCES artifacts(id) ON DELETE CASCADE,
  content TEXT NOT NULL
);

COMMIT;
