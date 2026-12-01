-- Exa web searches per UTC day, so a daily budget caps what web search costs.
CREATE TABLE IF NOT EXISTS web_search_usage (
    usage_date DATE PRIMARY KEY,
    search_count INTEGER NOT NULL CHECK (search_count >= 0)
);
