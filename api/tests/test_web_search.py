import json

import httpx
import pytest

from app.llms.retrieval_result import CitationRefs, RetrievalSource
from app.llms.web_search import WEB_SEARCH_TOOL_NAME, WebSearch
from app.utils.settings import Settings

DOMAINS = ("finki.ukim.mk", "*.finki.ukim.mk", "ukim.edu.mk")


def _exa(results: list[dict[str, object]], seen: list[httpx.Request] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(200, json={"results": results})

    return httpx.MockTransport(handler)


def _page(url: str, text: str = "Содржина", **extra: object) -> dict[str, object]:
    return {"url": url, "title": "Страница", "highlights": [text], **extra}


@pytest.mark.anyio
async def test_sends_the_query_key_and_domains_to_exa() -> None:
    seen: list[httpx.Request] = []
    search = WebSearch("test-key", DOMAINS, transport=_exa([], seen))

    await search.search("лаборатории")

    [request] = seen
    body = json.loads(request.content)
    assert request.url == "https://api.exa.ai/search"
    assert request.headers["x-api-key"] == "test-key"
    assert body["query"] == "лаборатории"
    assert body["includeDomains"] == list(DOMAINS)
    assert "userIdentifier" not in body


@pytest.mark.anyio
async def test_returns_numbered_blocks_and_web_sources() -> None:
    citations = CitationRefs()
    citations.assign(RetrievalSource(id="1", kind="faq", title="FAQ"))
    search = WebSearch(
        "key",
        DOMAINS,
        citations,
        transport=_exa(
            [
                _page(
                    "https://www.finki.ukim.mk/mk/labs",
                    "Лабораторијата е во зградата Б.",
                    publishedDate="2026-10-03T00:00:00.000Z",
                ),
            ],
        ),
    )

    content, artifact = await search.search("лаборатории")

    assert "Ознака за цитат: [2]" in content
    assert "URL: https://www.finki.ukim.mk/mk/labs" in content
    assert "Датум на објава: 2026-10-03" in content
    assert artifact["summary"] == "Пронајдени страници: 1"
    assert artifact["sources"] == [
        {
            "id": "https://www.finki.ukim.mk/mk/labs",
            "kind": "web",
            "title": "Страница",
            "document_date": "2026-10-03",
            "links": [
                {"label": "Страница", "url": "https://www.finki.ukim.mk/mk/labs"},
            ],
            "ref": 2,
            "snippet": "Лабораторијата е во зградата Б.",
        },
    ]
    # A search-like artifact without `hit` keeps web pages out of retrieval-gap data.
    assert "hit" not in artifact
    assert "query" not in artifact


@pytest.mark.anyio
async def test_drops_pages_outside_the_allowlist_and_empty_pages() -> None:
    search = WebSearch(
        "key",
        DOMAINS,
        transport=_exa(
            [
                _page("https://evil.example.com/finki.ukim.mk"),
                _page("https://notfinki.ukim.mk.example.com/"),
                _page("ftp://finki.ukim.mk/file"),
                _page("https://finki.ukim.mk/empty", "  "),
                _page("https://ukim.edu.mk/vesti"),
                _page("https://ukim.edu.mk/vesti"),
            ],
        ),
    )

    content, artifact = await search.search("вести")

    assert artifact["sources"] == [
        {
            "id": "https://ukim.edu.mk/vesti",
            "kind": "web",
            "title": "Страница",
            "links": [{"label": "Страница", "url": "https://ukim.edu.mk/vesti"}],
            "snippet": "Содржина",
        },
    ]
    assert "Ознака за цитат" not in content


@pytest.mark.anyio
async def test_no_results_tells_the_model() -> None:
    search = WebSearch("key", DOMAINS, transport=_exa([]))

    content, artifact = await search.search("ништо")

    assert content == "Нема пронајдени страници за ова барање."
    assert artifact["sources"] == []
    assert artifact["summary"] == "Нема пронајдени страници"


@pytest.mark.parametrize(
    "response",
    [httpx.Response(401, json={"error": "bad key"}), httpx.Response(200, text="{")],
)
@pytest.mark.anyio
async def test_a_failed_search_becomes_a_failed_result(
    response: httpx.Response,
) -> None:
    search = WebSearch(
        "key",
        DOMAINS,
        transport=httpx.MockTransport(lambda _request: response),
    )

    content, artifact = await search.search("барање")

    assert artifact == {"failed": True}
    assert "не успеа" in content


@pytest.mark.anyio
async def test_the_tool_returns_content_and_sources() -> None:
    [tool] = WebSearch(
        "key",
        DOMAINS,
        transport=_exa([_page("https://finki.ukim.mk/a")]),
    ).tools()

    message = await tool.ainvoke(
        {
            "args": {"query": "a"},
            "id": "call-1",
            "name": WEB_SEARCH_TOOL_NAME,
            "type": "tool_call",
        },
    )

    assert tool.name == WEB_SEARCH_TOOL_NAME
    assert "https://finki.ukim.mk/a" in message.content
    assert message.artifact["sources"][0]["kind"] == "web"


def test_a_blank_exa_key_turns_web_search_off(monkeypatch) -> None:
    monkeypatch.setenv("EXA_API_KEY", " ")

    assert Settings().EXA_API_KEY is None


@pytest.mark.anyio
async def test_keeps_finki_subdomains_but_not_other_faculties_or_the_old_site() -> None:
    search = WebSearch(
        "key",
        DOMAINS,
        excluded=tuple(Settings.model_fields["WEB_SEARCH_EXCLUDED_DOMAINS"].default),
        transport=_exa(
            [
                _page("https://mf.ukim.edu.mk/upis"),
                _page("https://oldsite.finki.ukim.mk/mk/studies/lab-grid"),
                _page("https://x.oldsite.finki.ukim.mk/"),
                _page("https://old.finki.ukim.mk/mk/studies/lab-advanced-web"),
                _page("http://skopje2web.finki.ukim.mk/mk/studies/lab-advanced-web"),
                _page("https://osc-lab.finki.ukim.mk/"),
                _page("https://www.ukim.edu.mk/kontakt"),
            ],
        ),
    )

    _, artifact = await search.search("лаборатории")

    assert [source["id"] for source in artifact["sources"]] == [  # type: ignore[attr-defined]
        "https://osc-lab.finki.ukim.mk/",
        "https://www.ukim.edu.mk/kontakt",
    ]


@pytest.mark.anyio
async def test_searches_while_the_daily_budget_lasts() -> None:
    seen: list[httpx.Request] = []

    async def reserve() -> bool:
        return True

    search = WebSearch(
        "key",
        DOMAINS,
        reserve=reserve,
        transport=_exa([_page("https://finki.ukim.mk/labs")], seen),
    )

    _, artifact = await search.search("лаборатории")

    assert len(seen) == 1
    assert artifact["summary"] == "Пронајдени страници: 1"


@pytest.mark.anyio
async def test_declines_without_calling_exa_once_the_daily_budget_is_used() -> None:
    seen: list[httpx.Request] = []

    async def reserve() -> bool:
        return False

    search = WebSearch("key", DOMAINS, reserve=reserve, transport=_exa([], seen))

    content, artifact = await search.search("лаборатории")

    assert seen == []
    assert "Дневниот лимит" in content
    assert artifact == {
        "sources": [],
        "summary": "Дневниот лимит за веб-пребарување е достигнат",
    }


@pytest.mark.anyio
async def test_does_not_search_when_the_budget_cannot_be_checked() -> None:
    seen: list[httpx.Request] = []

    async def reserve() -> bool:
        raise OSError("database unavailable")

    search = WebSearch("key", DOMAINS, reserve=reserve, transport=_exa([], seen))

    _, artifact = await search.search("лаборатории")

    assert seen == []
    assert artifact == {"failed": True}
