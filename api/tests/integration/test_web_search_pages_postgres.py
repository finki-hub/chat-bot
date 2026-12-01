import os

import anyio
import pytest

from app.data.connection import Database
from app.data.web_search_pages import WebSearchPage, record_web_search_pages

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="set TEST_DATABASE_URL to run real-PostgreSQL web search page tests",
)

URL = "https://finki.ukim.mk/test-web-search-page"


def test_pages_count_each_answer_that_found_and_cited_them() -> None:
    async def run() -> None:
        assert DATABASE_URL is not None
        database = Database(DATABASE_URL, min_size=1, max_size=2)
        await database.init()
        await database.run_migrations()
        try:
            await database.execute("DELETE FROM web_search_page WHERE url = $1", URL)
            await record_web_search_pages(
                database,
                [WebSearchPage(url=URL, title="Стар наслов", cited=True)],
            )
            # The same URL twice in one call counts once.
            await record_web_search_pages(
                database,
                [
                    WebSearchPage(url=URL, title="Лаборатории", cited=False),
                    WebSearchPage(url=URL, title="Лаборатории", cited=False),
                ],
            )

            row = await database.fetchrow(
                """
                SELECT title, found_count, cited_count, last_seen >= first_seen AS ordered
                FROM web_search_page WHERE url = $1
                """,
                URL,
            )
            assert row is not None
            assert dict(row) == {
                "title": "Лаборатории",
                "found_count": 2,
                "cited_count": 1,
                "ordered": True,
            }
        finally:
            await database.execute("DELETE FROM web_search_page WHERE url = $1", URL)
            await database.disconnect()

    anyio.run(run)
