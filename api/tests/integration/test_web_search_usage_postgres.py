import os
from datetime import date

import anyio
import pytest

from app.data.connection import Database
from app.data.web_search_usage import reserve_web_search

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="set TEST_DATABASE_URL to run real-PostgreSQL web search budget tests",
)


def test_daily_web_search_budget_stops_at_the_limit_and_resets_next_day() -> None:
    async def run() -> None:
        assert DATABASE_URL is not None
        database = Database(DATABASE_URL, min_size=1, max_size=4)
        await database.init()
        await database.run_migrations()
        today, tomorrow = date(2026, 12, 1), date(2026, 12, 2)
        try:
            await database.execute(
                "DELETE FROM web_search_usage WHERE usage_date IN ($1, $2)",
                today,
                tomorrow,
            )
            results: list[bool] = []

            async def reserve() -> None:
                results.append(
                    await reserve_web_search(
                        database,
                        usage_date=today,
                        daily_limit=3,
                    ),
                )

            async with anyio.create_task_group() as group:
                for _ in range(5):
                    group.start_soon(reserve)

            assert sorted(results) == [False, False, True, True, True]
            assert (
                await database.fetchval(
                    "SELECT search_count FROM web_search_usage WHERE usage_date = $1",
                    today,
                )
                == 3
            )
            assert await reserve_web_search(
                database,
                usage_date=tomorrow,
                daily_limit=3,
            )
        finally:
            await database.execute(
                "DELETE FROM web_search_usage WHERE usage_date IN ($1, $2)",
                today,
                tomorrow,
            )
            await database.disconnect()

    anyio.run(run)
