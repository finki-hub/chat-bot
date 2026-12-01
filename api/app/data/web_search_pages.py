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
    if not pages:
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
        [page.url for page in pages],
        [page.title for page in pages],
        [page.cited for page in pages],
    )
