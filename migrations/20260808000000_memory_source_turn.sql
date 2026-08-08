BEGIN;

ALTER TABLE memories
  ADD COLUMN IF NOT EXISTS source_turn_id UUID REFERENCES turns(id) ON DELETE SET NULL;

CREATE INDEX IF NOT EXISTS idx_memories_source_turn ON memories (source_turn_id);

COMMIT;
