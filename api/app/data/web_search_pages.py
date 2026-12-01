import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.data.connection import Database
from app.llms.retrieval_result import RetrievalSourcePayload

_CITATION = re.compile(r"\[(\d{1,3})\]")


@dataclass(frozen=True, slots=True)
class WebSearchPage:
    url: str
    title: str
    cited: bool


def web_search_pages(
    sources: Sequence[RetrievalSourcePayload],
    answer: str,
) -> list[WebSearchPage]:
    """The answer's web sources, each marked cited when its `[N]` is in the answer."""
    cited_refs = {int(ref) for ref in _CITATION.findall(answer)}
    pages: dict[str, WebSearchPage] = {}
    for source in sources:
        if source["kind"] != "web" or source["id"] in pages:
            continue
        ref = source.get("ref")
        pages[source["id"]] = WebSearchPage(
            url=source["id"],
            title=source["title"],
            cited=ref is not None and ref in cited_refs,
        )
    return list(pages.values())


async def record_web_search_pages(
    db: Database,
    pages: Sequence[WebSearchPage],
) -> None:
    # One upsert cannot touch the same row twice, so repeated URLs are merged first.
    merged: dict[str, WebSearchPage] = {}
    for page in pages:
        seen = merged.get(page.url)
        merged[page.url] = (
            page
            if seen is None
            else WebSearchPage(page.url, page.title, seen.cited or page.cited)
        )
    if not merged:
        return
    await db.execute(
        """
        INSERT INTO web_search_page AS page (url, title, found_count, cited_count)
        SELECT url, title, 1, cited::int
        FROM unnest($1::text[], $2::text[], $3::bool[]) AS found(url, title, cited)
        ON CONFLICT (url) DO UPDATE
        SET title = EXCLUDED.title,
            found_count = page.found_count + 1,
            cited_count = page.cited_count + EXCLUDED.cited_count,
            last_seen = NOW()
        """,
        [page.url for page in merged.values()],
        [page.title for page in merged.values()],
        [page.cited for page in merged.values()],
    )
