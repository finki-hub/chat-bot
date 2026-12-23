from types import SimpleNamespace
from typing import cast

import pytest

from app.data.connection import Database
from app.llms import context
from app.llms.models import Model

_DB = cast("Database", object())


def _mock(monkeypatch, *, found: int, scores: list[float]) -> list[dict[str, object]]:
    payloads: list[dict[str, object]] = []

    async def embed(*args, **kwargs) -> list[float]:
        return [0.1]

    async def search(*args) -> tuple[list[str], list[str]]:
        return [f"faq {n}" for n in range(found)], []

    async def rerank(payload: dict[str, object]) -> SimpleNamespace:
        payloads.append(payload)
        documents = [{"index": n, "score": score} for n, score in enumerate(scores)]
        return SimpleNamespace(json=lambda: {"reranked_documents": documents})

    monkeypatch.setattr(context, "_embed_variant", embed)
    monkeypatch.setattr(context, "_search_both", search)
    monkeypatch.setattr(
        context,
        "_question_candidate",
        lambda text: SimpleNamespace(rerank_text=text),
    )
    monkeypatch.setattr(context, "_post_rerank", rerank)
    return payloads


@pytest.mark.anyio
async def test_returns_the_best_rerank_score(monkeypatch) -> None:
    payloads = _mock(monkeypatch, found=2, scores=[0.2, 0.8])

    assert await context.best_match_score(_DB, "упис", Model.BGE_M3) == 0.8
    assert payloads == [{"query": "упис", "documents": ["faq 0", "faq 1"]}]


@pytest.mark.anyio
async def test_scores_zero_without_a_match(monkeypatch) -> None:
    payloads = _mock(monkeypatch, found=0, scores=[])

    assert await context.best_match_score(_DB, "упис", Model.BGE_M3) == 0.0
    assert payloads == []


@pytest.mark.anyio
async def test_a_broken_reranker_is_not_a_missing_source(monkeypatch) -> None:
    _mock(monkeypatch, found=2, scores=[])

    with pytest.raises(ValueError, match="empty"):
        await context.best_match_score(_DB, "упис", Model.BGE_M3)
