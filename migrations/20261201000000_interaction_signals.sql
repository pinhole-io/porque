BEGIN;

ALTER TABLE feedback_signals
  ADD COLUMN IF NOT EXISTS session_id UUID,
  ADD COLUMN IF NOT EXISTS category TEXT,
  ADD COLUMN IF NOT EXISTS detected_by TEXT NOT NULL DEFAULT 'explicit',
  ADD COLUMN IF NOT EXISTS severity DOUBLE PRECISION NOT NULL DEFAULT 0.5;

UPDATE feedback_signals AS fs
SET session_id = t.session_id
FROM turns AS t
WHERE fs.turn_id = t.id
  AND fs.session_id IS NULL;

ALTER TABLE feedback_signals
  ALTER COLUMN turn_id DROP NOT NULL;

ALTER TABLE feedback_signals
  ALTER COLUMN session_id SET NOT NULL;

ALTER TABLE feedback_signals
  ADD CONSTRAINT feedback_signals_session_fk
  FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE;

CREATE INDEX IF NOT EXISTS idx_feedback_session
  ON feedback_signals (session_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_feedback_domain_signal
  ON feedback_signals (domain, signal, created_at DESC);

COMMIT;
