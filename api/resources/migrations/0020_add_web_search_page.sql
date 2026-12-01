-- Web pages that answers had to find on the web: topics the knowledge base is missing.
-- Counted per page only, with nothing about the question or who asked it.
CREATE TABLE IF NOT EXISTS web_search_page (
    url TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    -- Answers whose web search returned the page, and those that cited it.
    found_count INTEGER NOT NULL CHECK (found_count >= 0),
    cited_count INTEGER NOT NULL CHECK (cited_count >= 0),
    first_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
