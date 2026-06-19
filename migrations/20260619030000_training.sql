BEGIN;

CREATE TABLE IF NOT EXISTS training_outbox (
  id BIGSERIAL PRIMARY KEY,
  turn_id UUID REFERENCES turns(id) ON DELETE SET NULL,
  payload JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  processed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_training_outbox_pending ON training_outbox (processed_at) WHERE processed_at IS NULL;

CREATE TABLE IF NOT EXISTS signal_weights (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  name TEXT NOT NULL UNIQUE,
  rules JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_events (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  turn_id UUID REFERENCES turns(id) ON DELETE SET NULL,
  action_type TEXT NOT NULL,
  description TEXT NOT NULL,
  domain TEXT,
  autonomy_level INT NOT NULL DEFAULT 0,
  user_confirmed BOOLEAN NOT NULL DEFAULT FALSE,
  outcome TEXT,
  reversibility TEXT,
  payload JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMIT;
