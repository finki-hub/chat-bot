from datetime import date

from app.data.connection import Database


async def reserve_web_search(
    db: Database,
    *,
    usage_date: date,
    daily_limit: int,
) -> bool:
    """Count one web search for the day; False, without counting it, once the day's
    budget is used up."""
    row = await db.fetchrow(
        """
        INSERT INTO web_search_usage AS usage (usage_date, search_count)
        VALUES ($1, 1)
        ON CONFLICT (usage_date) DO UPDATE
        SET search_count = usage.search_count + 1
        WHERE usage.search_count < $2
        RETURNING search_count
        """,
        usage_date,
        daily_limit,
    )
    return row is not None
