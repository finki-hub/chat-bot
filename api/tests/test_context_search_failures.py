import asyncio
from unittest.mock import AsyncMock

import anyio
import pytest

from app.data.connection import Database
from app.llms import context as context_module
from app.llms.context import _search_both, get_retrieved_context_with_sources
from app.llms.models import Model
from app.llms.query_variants import QueryVariant, QueryVariantBundle
from app.utils.exceptions import RetrievalError


def _two_variants(query: str) -> QueryVariantBundle:
    return QueryVariantBundle(
        variants=(
            QueryVariant(kind="raw", text=query, is_document=False),
            QueryVariant(kind="transliteration", text="друго", is_document=False),
        ),
        rerank_query=query,
    )


def test_search_both_cancellation_cancels_and_drains_both_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: set[str] = set()
    both_started = asyncio.Event()
    children: dict[str, asyncio.Task[object]] = {}
    cleaned: list[str] = []

    async def blocked(source: str):
        task = asyncio.current_task()
        assert task is not None
        children[source] = task
        started.add(source)
        if len(started) == 2:
            both_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.append(source)

    async def get_questions(*args, **kwargs):
        return await blocked("faq")

    async def get_chunks(*args, **kwargs):
        return await blocked("chunk")

    monkeypatch.setattr(context_module, "get_closest_questions", get_questions)
    monkeypatch.setattr(context_module, "get_closest_chunks", get_chunks)

    async def run():
        search_task = asyncio.create_task(
            _search_both(
                Database("postgresql://unused"), [1.0], Model.BGE_M3_LOCAL, 31
            ),
        )
        await both_started.wait()
        search_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await search_task

    anyio.run(run)

    assert set(cleaned) == {"faq", "chunk"}
    assert set(children) == {"faq", "chunk"}
    assert all(task.done() for task in children.values())


@pytest.mark.parametrize("failed_source", ["faq", "chunk", None])
def test_vector_search_failure_and_cancellation_drain_all_search_tasks(
    monkeypatch: pytest.MonkeyPatch,
    failed_source: str | None,
) -> None:
    raw_query = "Каде е службата?"
    rerank = AsyncMock(side_effect=AssertionError("stopped retrieval must not rerank"))
    parents: list[asyncio.Task[object]] = []
    children: dict[tuple[str, str], asyncio.Task[object]] = {}
    cleaned: set[tuple[str, str]] = set()
    all_started = asyncio.Event()
    raw_error = TimeoutError("raw search timed out")

    async def embed(text, *args, **kwargs):
        return [1.0] if text == raw_query else [2.0]

    async def search(db, embedding, model, limit):
        task = asyncio.current_task()
        assert task is not None
        parents.append(task)
        return await _search_both(db, embedding, model, limit)

    async def database_search(source, embedding):
        variant = "raw" if embedding == [1.0] else "transliteration"
        key = (variant, source)
        task = asyncio.current_task()
        assert task is not None
        children[key] = task
        if len(children) == 4:
            all_started.set()
        try:
            await all_started.wait()
            if (source, variant) == (failed_source, "raw"):
                raise raw_error
            await asyncio.Event().wait()
        finally:
            cleaned.add(key)
        return []

    async def questions(_db, embedding, _model, *, limit, threshold):
        return await database_search("faq", embedding)

    async def chunks(_db, embedding, _model, *, limit, threshold):
        return await database_search("chunk", embedding)

    monkeypatch.setattr(context_module, "build_query_variants", _two_variants)
    monkeypatch.setattr(context_module, "_embed_variant", embed)
    monkeypatch.setattr(context_module, "_search_both", search)
    monkeypatch.setattr(context_module, "get_closest_questions", questions)
    monkeypatch.setattr(context_module, "get_closest_chunks", chunks)
    monkeypatch.setattr(context_module, "_post_rerank", rerank)

    async def run():
        with anyio.fail_after(5):
            retrieval_task = asyncio.create_task(
                get_retrieved_context_with_sources(
                    Database("postgresql://unused"),
                    raw_query,
                    Model.BGE_M3_LOCAL,
                ),
            )
            try:
                await all_started.wait()
                if failed_source is None:
                    retrieval_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await retrieval_task
                else:
                    with pytest.raises(RetrievalError) as exc_info:
                        await retrieval_task
                    assert exc_info.value.__cause__ is raw_error

                # Assert before runner shutdown can clean up any leaked tasks.
                assert retrieval_task.done()
                assert len(parents) == 2
                assert len(children) == 4
                assert all(task.done() for task in parents)
                assert all(task.done() for task in children.values())
                assert cleaned == set(children)
            finally:
                # Keep a failing regression run isolated as well.
                tasks = [retrieval_task, *parents, *children.values()]
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    anyio.run(run)

    rerank.assert_not_awaited()


def test_search_failure_is_a_retrieval_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def embed(text, *args, **kwargs):
        return [1.0]

    async def search(_db, embedding, _model, _limit):
        raise RuntimeError("index failed")

    async def unexpected_rerank(*args, **kwargs):
        raise AssertionError("failed search must not rerank")

    monkeypatch.setattr(context_module, "_embed_variant", embed)
    monkeypatch.setattr(context_module, "_search_both", search)
    monkeypatch.setattr(context_module, "_post_rerank", unexpected_rerank)

    async def run():
        return await get_retrieved_context_with_sources(
            Database("postgresql://unused"),
            "Каде е службата?",
            Model.BGE_M3_LOCAL,
        )

    with pytest.raises(RetrievalError, match="multi-query vector search") as exc_info:
        anyio.run(run)
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_knowledge_base_search_has_no_vector_distance_cutoff(monkeypatch) -> None:
    thresholds: list[float | None] = []

    async def capture(_db, _embedding, _model, *, limit, threshold):
        thresholds.append(threshold)
        return []

    monkeypatch.setattr(context_module, "get_closest_questions", capture)
    monkeypatch.setattr(context_module, "get_closest_chunks", capture)

    anyio.run(
        _search_both,
        Database.__new__(Database),
        [0.0],
        Model.BGE_M3,
        5,
    )

    assert thresholds == [2.0, 2.0]
