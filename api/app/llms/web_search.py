import logging
from collections.abc import Awaitable, Callable
from typing import Final
from urllib.parse import urlsplit

import httpx
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, ValidationError

from app.llms.retrieval_result import (
    CitationRefs,
    RetrievalSource,
    RetrievalSourceLink,
    RetrievalSourcePayload,
)

logger = logging.getLogger(__name__)

WEB_SEARCH_TOOL_NAME: Final = "search_web"
MAX_WEB_SEARCHES_PER_ANSWER: Final = 2

_EXA_SEARCH_URL: Final = "https://api.exa.ai/search"
_TIMEOUT_SECONDS: Final = 15.0
# Exa matches subdomains of every listed site, and the filter below drops some.
_REQUESTED_RESULTS: Final = 8
_MAX_PAGES: Final = 5
_MAX_HIGHLIGHT_CHARACTERS: Final = 1500

_DESCRIPTION: Final = (
    "Пребарај ги веб-страниците на ФИНКИ и УКИМ. Враќа делови од најрелевантните "
    "страници со наслов, линк и датум. Испрати кратко барање со клучните поими, "
    "без лични податоци."
)
_NO_RESULTS: Final = "Нема пронајдени страници за ова барање."
_SEARCH_FAILED: Final = "Веб-пребарувањето не успеа. Одговори со она што го имаш."
_LIMIT_REACHED: Final = (
    "Дневниот лимит за веб-пребарување е достигнат. Одговори со она што го имаш."
)
_LIMIT_SUMMARY: Final = "Дневниот лимит за веб-пребарување е достигнат"
_CITATION_LABEL: Final = "Ознака за цитат"


class SearchWebSchema(BaseModel):
    query: str = Field(
        description="Кратко барање со клучните поими, без лични податоци.",
        min_length=1,
        max_length=300,
    )


class _ExaResult(BaseModel):
    url: str
    title: str | None = None
    published_date: str | None = Field(default=None, alias="publishedDate")
    highlights: list[str] = Field(default_factory=list)


class _ExaResponse(BaseModel):
    results: list[_ExaResult] = Field(default_factory=list)


def _host_matches(host: str, domain: str) -> bool:
    """`*.example.com` matches any subdomain; a plain entry only the site and `www.`."""
    if domain.startswith("*."):
        return host.endswith(domain[1:])
    return host in (domain, f"www.{domain}")


def _under(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def _allowed_host(
    url: str,
    domains: tuple[str, ...],
    excluded: tuple[str, ...],
) -> bool:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    host = parts.hostname.lower()
    return any(_host_matches(host, domain) for domain in domains) and not any(
        _under(host, domain.removeprefix("*.")) for domain in excluded
    )


def _page_source(result: _ExaResult) -> RetrievalSource | None:
    snippet = "\n".join(text.strip() for text in result.highlights if text.strip())
    if not snippet:
        return None
    title = (result.title or "").strip() or urlsplit(result.url).hostname or result.url
    published = result.published_date[:10] if result.published_date else None
    return RetrievalSource(
        id=result.url,
        kind="web",
        title=title,
        document_date=published,
        links=(RetrievalSourceLink(label=title, url=result.url),),
        snippet=snippet,
    )


def _page_block(source: RetrievalSource, ref: int | None) -> str:
    lines = [
        *([f"{_CITATION_LABEL}: [{ref}]"] if ref is not None else []),
        "Тип на извор: Веб-страница",
        f"Наслов: {source.title}",
        f"URL: {source.id}",
        *([f"Датум на објава: {source.document_date}"] if source.document_date else []),
        f"Содржина: {source.snippet}",
    ]
    return "\n".join(lines)


def _summary(count: int) -> str:
    return f"Пронајдени страници: {count}" if count else "Нема пронајдени страници"


class WebSearch:
    """Exa search limited to the configured FINKI and UKIM sites, for one answer.

    Exa's own domain filter also lets in subdomains, such as other UKIM faculties,
    so every result is checked against the allowlist and the exclusions here.
    """

    def __init__(
        self,
        api_key: str,
        domains: tuple[str, ...],
        citations: CitationRefs | None = None,
        *,
        excluded: tuple[str, ...] = (),
        reserve: Callable[[], Awaitable[bool]] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._domains = tuple(domain.lower() for domain in domains)
        self._excluded = tuple(domain.lower() for domain in excluded)
        self._citations = citations
        # Counts a search against the daily budget; False once it is used up.
        self._reserve = reserve
        self._transport = transport

    async def _search(self, query: str) -> list[RetrievalSource]:
        body = {
            "query": query,
            "type": "auto",
            "numResults": _REQUESTED_RESULTS,
            "includeDomains": list(self._domains),
            "contents": {"highlights": {"maxCharacters": _MAX_HIGHLIGHT_CHARACTERS}},
        }
        async with httpx.AsyncClient(
            timeout=_TIMEOUT_SECONDS,
            transport=self._transport,
        ) as client:
            response = await client.post(
                _EXA_SEARCH_URL,
                json=body,
                headers={"x-api-key": self._api_key},
            )
            response.raise_for_status()
        found = _ExaResponse.model_validate_json(response.content).results
        sources: list[RetrievalSource] = []
        seen: set[str] = set()
        for result in found:
            if result.url in seen or not _allowed_host(
                result.url,
                self._domains,
                self._excluded,
            ):
                continue
            source = _page_source(result)
            if source is not None:
                seen.add(result.url)
                sources.append(source)
        return sources[:_MAX_PAGES]

    async def search(self, query: str) -> tuple[str, dict[str, object]]:
        try:
            if self._reserve is not None and not await self._reserve():
                logger.warning("Web search declined: daily limit reached")
                return _LIMIT_REACHED, {"sources": [], "summary": _LIMIT_SUMMARY}
        # ruff: ignore[BLE001] -- an unknown budget must not let a paid search through
        except Exception as exc:
            logger.warning(
                "Web search budget check failed error_type=%s",
                type(exc).__name__,
            )
            return _SEARCH_FAILED, {"failed": True}
        try:
            sources = await self._search(query)
        except (httpx.HTTPError, ValidationError) as exc:
            logger.warning("Web search failed error_type=%s", type(exc).__name__)
            return _SEARCH_FAILED, {"failed": True}

        blocks: list[str] = []
        payloads: list[RetrievalSourcePayload] = []
        for source in sources:
            ref = self._citations.assign(source) if self._citations else None
            blocks.append(_page_block(source, ref))
            payload = source.as_payload()
            if ref is not None:
                payload["ref"] = ref
            payloads.append(payload)
        content = "\n\n".join(blocks)
        logger.info(
            "agent.web_search query_len=%d results=%d context_chars=%d",
            len(query),
            len(sources),
            len(content),
        )
        return content or _NO_RESULTS, {
            "sources": payloads,
            "summary": _summary(len(sources)),
            "context_chars": len(content),
        }

    def tools(self) -> list[BaseTool]:
        async def search_web(query: str) -> tuple[str, dict[str, object]]:
            return await self.search(query)

        return [
            StructuredTool.from_function(
                coroutine=search_web,
                name=WEB_SEARCH_TOOL_NAME,
                description=_DESCRIPTION,
                args_schema=SearchWebSchema,
                response_format="content_and_artifact",
            ),
        ]
