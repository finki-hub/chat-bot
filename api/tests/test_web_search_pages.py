from collections.abc import AsyncIterator
from typing import cast
from unittest.mock import AsyncMock
from uuid import uuid4

import anyio
import pytest

from app.api import chat as chat_api
from app.api.retrieval_gap_writes import RetrievalGapWrites
from app.data.connection import Database
from app.data.retrieval_gaps import RetrievalGap
from app.data.web_search_pages import WebSearchPage, web_search_pages
from app.llms.agents import StreamObservation
from app.llms.models import Model
from app.llms.retrieval_result import RetrievalSourcePayload
from app.schemas.chat import ChatSchema
from app.utils.timing import RequestTimings

LABS: RetrievalSourcePayload = {
    "id": "https://finki.ukim.mk/labs",
    "kind": "web",
    "title": "Лаборатории",
    "ref": 2,
}
RECTOR: RetrievalSourcePayload = {
    "id": "https://ukim.edu.mk/rektor",
    "kind": "web",
    "title": "Ректор",
    "ref": 3,
}
FAQ: RetrievalSourcePayload = {"id": "q1", "kind": "faq", "title": "Упис", "ref": 1}


def test_keeps_web_sources_and_marks_the_cited_ones() -> None:
    pages = web_search_pages(
        [FAQ, LABS, RECTOR, LABS],
        "Лабораториите се во зградата Б [2][1].",
    )

    assert pages == [
        WebSearchPage(url=LABS["id"], title="Лаборатории", cited=True),
        WebSearchPage(url=RECTOR["id"], title="Ректор", cited=False),
    ]


def test_a_web_source_without_a_number_is_never_cited() -> None:
    source: RetrievalSourcePayload = {
        "id": "https://finki.ukim.mk/",
        "kind": "web",
        "title": "ФИНКИ",
    }

    assert web_search_pages([source], "Одговор [1].") == [
        WebSearchPage(url="https://finki.ukim.mk/", title="ФИНКИ", cited=False),
    ]


class _RecordingWrites(RetrievalGapWrites):
    def __init__(self) -> None:
        super().__init__()
        self.pages: list[list[WebSearchPage]] = []

    def schedule(self, db: Database, gap: RetrievalGap) -> None:
        pass

    def schedule_web_pages(self, db: Database, pages: list[WebSearchPage]) -> None:
        self.pages.append(pages)


async def _answer() -> AsyncIterator[str]:
    yield 'event: token\ndata: {"text":"Во зградата Б [2]."}\n\n'
    yield "event: done\ndata: {}\n\n"


async def _failed() -> AsyncIterator[str]:
    yield 'event: error\ndata: {"code":"agent_error"}\n\n'
    yield "event: done\ndata: {}\n\n"


def _run(monkeypatch, body: AsyncIterator[str]) -> list[list[WebSearchPage]]:
    monkeypatch.setattr(chat_api, "capture", lambda *args, **kwargs: None)
    writes = _RecordingWrites()
    observation = StreamObservation(distinct_id="d", response_id="r")
    observation.sources.extend([FAQ, LABS, RECTOR])
    payload = ChatSchema.model_validate(
        {
            "interface": "web",
            "inference_model": Model.GPT_6_LUNA,
            "messages": [{"role": "user", "content": "Каде се лабораториите?"}],
        },
    )

    async def collect() -> None:
        stream = chat_api._instrument_stream(  # noqa: SLF001
            body,
            payload=payload,
            response_id=uuid4(),
            timings=RequestTimings(),
            distinct_id="d",
            session_id=None,
            observation=observation,
            gap_writes=(writes, cast("Database", object())),
        )
        async for _ in stream:
            pass

    anyio.run(collect)
    return writes.pages


def test_a_finished_answer_records_its_web_pages(monkeypatch) -> None:
    assert _run(monkeypatch, _answer()) == [
        [
            WebSearchPage(url=LABS["id"], title="Лаборатории", cited=True),
            WebSearchPage(url=RECTOR["id"], title="Ректор", cited=False),
        ],
    ]


def test_a_failed_answer_records_no_web_pages(monkeypatch) -> None:
    assert _run(monkeypatch, _failed()) == []


@pytest.mark.anyio
async def test_writes_upsert_the_pages_and_skip_an_empty_list() -> None:
    db = AsyncMock()
    writes = RetrievalGapWrites()

    writes.schedule_web_pages(cast("Database", db), [])
    writes.schedule_web_pages(
        cast("Database", db),
        [WebSearchPage(url=LABS["id"], title="Лаборатории", cited=True)],
    )
    await writes.drain()

    [(sql, urls, titles, cited)] = [call.args for call in db.execute.await_args_list]
    assert "INSERT INTO web_search_page" in sql
    assert "ON CONFLICT (url) DO UPDATE" in sql
    assert (urls, titles, cited) == ([LABS["id"]], ["Лаборатории"], [True])
