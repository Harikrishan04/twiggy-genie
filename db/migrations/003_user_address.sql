-- Safe for databases created before T03, and safe to apply more than once.
ALTER TABLE users ADD COLUMN IF NOT EXISTS address TEXT NOT NULL DEFAULT '';
