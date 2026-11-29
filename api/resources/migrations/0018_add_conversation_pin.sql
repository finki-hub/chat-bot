ALTER TABLE chat_conversation
    ADD COLUMN IF NOT EXISTS pinned_at TIMESTAMPTZ;
