import logging
from collections.abc import Iterable
from html import unescape
from typing import Final
from urllib.parse import quote

from langchain_core.tools import BaseTool, StructuredTool

from app.constants.defaults import DEFAULT_EMBEDDINGS_MODEL
from app.data.connection import Database
from app.data.professor_documents import (
    get_paper_author_names,
    get_professor_documents_by_authors,
)
from app.llms.professor_retrieval import retrieve_professor_papers
from app.llms.query_normalization import query_search_variants
from app.schemas.publications import (
    PublicationSchema,
    PublicationSearchResultSchema,
    PublicationSearchSchema,
)

logger = logging.getLogger(__name__)

_TOOL_NAME: Final = "find_publications"
_TOOL_DESCRIPTION: Final = (
    "Пребарува научни трудови (статии, конференциски трудови) на вработените на "
    "ФИНКИ, од OpenAlex и репозиториумот на УКИМ: по автор (`name`), по тема "
    "(`query`) или по двете, со можни години. Користи ја кога корисникот прашува "
    "што објавил или истражува некој вработен, или кој на ФИНКИ се занимава со "
    "некоја тема (авторите се во `finki_authors`). За автор трудовите се од "
    "најновиот, а `total` е вкупниот број; за тема се од најблискиот, па изостави "
    "ги тие што не се за неа. Линкувај го секој труд со неговиот `url`. За "
    "дипломски, магистерски и докторски трудови користи `find_theses`. Потребно е "
    "`name` или `query`."
)
_NOTE: Final = (
    "Списокот може да не е целосен: трудовите се од OpenAlex и репозиториумот на "
    "УКИМ и не се освежуваат секој ден."
)
# The closest papers read before the author and years narrow them down.
_TOPIC_CANDIDATES: Final = 300
_MAX_SUGGESTIONS: Final = 8


def _words(name: str) -> frozenset[str]:
    return frozenset(name.casefold().replace("-", " ").split())


def _nested(one: str, other: str) -> bool:
    return _words(one) <= _words(other) or _words(other) <= _words(one)


def match_authors(name: str, known: Iterable[str]) -> list[list[str]]:
    """The people a name can stand for, each with every way their name is written.

    A person who changed their surname is stored under both names, one of which
    holds all the words of the other.
    """
    wanted = [_words(variant) for variant in query_search_variants(name)]
    found = sorted(
        (
            author
            for author in known
            if any(words and words <= _words(author) for words in wanted)
            or any(
                len(_words(author)) > 1 and _words(author) <= words for words in wanted
            )
        ),
        key=lambda author: (-len(_words(author)), author),
    )
    exact = [author for author in found if _words(author) in wanted]
    if exact:
        return [[author for author in found if _nested(author, exact[0])]]
    people: list[list[str]] = []
    for author in found:
        person = next((p for p in people if _nested(p[0], author)), None)
        if person is None:
            people.append([author])
        else:
            person.append(author)
    return people


def _url(external_id: str) -> str | None:
    if not external_id.startswith("10."):
        return None
    return f"https://doi.org/{quote(external_id, safe='/:;()._-')}"


def _publication(
    external_id: str,
    title: str,
    year: int | None,
    authors: Iterable[str],
) -> PublicationSchema:
    return PublicationSchema(
        title=" ".join(unescape(title).split()),
        year=year,
        finki_authors=list(authors),
        url=_url(external_id),
    )


def _title_key(title: str) -> str:
    return "".join(filter(str.isalnum, title.casefold()))


def _each_title_once(papers: Iterable[PublicationSchema]) -> list[PublicationSchema]:
    # A preprint, its published version and their copies share a title.
    unique: dict[str, PublicationSchema] = {}
    for paper in papers:
        key = _title_key(paper.title)
        kept = unique.get(key)
        if kept is None:
            unique[key] = paper
        elif kept.url is None and paper.url is not None:
            unique[key] = kept.model_copy(update={"url": paper.url})
    return list(unique.values())


def _in_years(year: int | None, first: int | None, last: int | None) -> bool:
    if first is None and last is None:
        return True
    return (
        year is not None
        and (first is None or year >= first)
        and (last is None or year <= last)
    )


async def find_publications(
    db: Database,
    search: PublicationSearchSchema,
) -> PublicationSearchResultSchema:
    name = (search.name or "").strip()
    query = (search.query or "").strip()
    if not name and not query:
        return PublicationSearchResultSchema(error="Потребно е `name` или `query`.")

    authors: list[str] = []
    if name:
        people = match_authors(name, await get_paper_author_names(db))
        if len(people) != 1:
            return PublicationSearchResultSchema(
                error=(
                    f"„{name}“ може да е повеќе вработени."
                    if people
                    else f"Нема зачувани трудови од „{name}“."
                ),
                suggestions=[person[0] for person in people[:_MAX_SUGGESTIONS]] or None,
            )
        authors = people[0]

    if query:
        found = [
            _publication(paper.external_id, paper.title, paper.year, paper.coauthors)
            for paper in await retrieve_professor_papers(
                db,
                query,
                DEFAULT_EMBEDDINGS_MODEL,
                _TOPIC_CANDIDATES,
            )
            if not authors or not set(authors).isdisjoint(paper.coauthors)
        ]
    else:
        found = [
            _publication(*row)
            for row in await get_professor_documents_by_authors(db, authors)
        ]

    papers = _each_title_once(
        paper
        for paper in found
        if _in_years(paper.year, search.year_from, search.year_to)
    )
    return PublicationSearchResultSchema(
        staff=authors[0] if authors else None,
        total=None if query else len(papers),
        publications=papers[: search.limit],
        note=_NOTE,
    )


def build_publication_tools(db: Database) -> list[BaseTool]:
    async def run(**kwargs: object) -> str:
        search = PublicationSearchSchema.model_validate(kwargs)
        try:
            result = await find_publications(db, search)
        # An error raised by a tool would end the whole answer.
        # ruff: ignore[BLE001] -- every failure must reach the model as a result
        except Exception as exc:
            logger.warning("Paper search failed error_type=%s", type(exc).__name__)
            result = PublicationSearchResultSchema(
                error="Трудовите моментално не се достапни.",
            )
        return result.model_dump_json(exclude_none=True)

    return [
        StructuredTool.from_function(
            coroutine=run,
            name=_TOOL_NAME,
            description=_TOOL_DESCRIPTION,
            args_schema=PublicationSearchSchema,
        ),
    ]
