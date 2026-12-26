import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import anyio
import pytest

from app.data.connection import Database
from app.llms.models import Model
from app.llms.query_variants import QueryVariant, QueryVariantBundle
from app.schemas.questions import QuestionSchema
from tests.eval import run_eval


def test_main_async_json_reports_requested_and_effective_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    golden_path = tmp_path / "golden.jsonl"
    output_path = tmp_path / "results.json"
    golden_path.write_text(
        '{"id":"case","query":"query","anchor":{"type":"none"},'
        '"cohort":"romanized_macedonian"}\n'
        '{"id":"moved","query":"query","anchor":{"type":"Q","name":"Нема"},'
        '"also":[{"type":"Q","name":"Пракса"}]}\n'
        '{"id":"gone","query":"query","anchor":{"type":"Q","name":"Нема"}}\n',
        encoding="utf-8",
    )

    class FakeDatabase:
        async def init(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

    async def close_http_client() -> None:
        return None

    async def corpus_keys(_db: object) -> frozenset[run_eval.NaturalKey]:
        return frozenset({("Q", "Пракса")})

    async def evaluate_one(*args, **kwargs) -> run_eval.Result:
        return run_eval.Result(
            example=args[1],
            effective_initial_k=30,
            effective_per_query_k=31,
        )

    monkeypatch.setattr(run_eval, "Database", lambda dsn: FakeDatabase())
    monkeypatch.setattr(run_eval, "load_corpus_keys", corpus_keys)
    monkeypatch.setattr(run_eval, "init_http_client", lambda: None)
    monkeypatch.setattr(run_eval, "close_http_client", close_http_client)
    monkeypatch.setattr(run_eval, "evaluate_one", evaluate_one)

    namespace = argparse.Namespace(
        concurrency=1,
        embedding_model=Model.BGE_M3_LOCAL.value,
        golden=str(golden_path),
        ideal_limit=60,
        initial_k=30,
        json=str(output_path),
        limit=None,
        top_k=10,
    )

    exit_code = anyio.run(run_eval.main_async, namespace)
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 2
    assert [row["error_type"] for row in payload["results"]] == [
        None,
        None,
        "MissingSourceError",
    ]
    errors = capsys.readouterr().err
    assert "moved: source not in the corpus: ('Q', 'Нема')" in errors
    assert "gone: source not in the corpus: ('Q', 'Нема')" in errors
    assert "Пракса" not in errors
    assert payload["results"][1]["also"] == [{"type": "Q", "name": "Пракса"}]
    assert payload["config"] == {
        "embedding_model": Model.BGE_M3_LOCAL.value,
        "initial_k": 30,
        "per_query_k": 31,
        "ideal_limit": 60,
        "requested_initial_k": 30,
        "ideal_limit_floor": 60,
        "top_k": 10,
        "reranker_min_score": run_eval.settings.RERANKER_MIN_SCORE,
    }
    assert "effective_transform_mode" not in payload["results"][0]
    assert payload["results"][0]["effective_initial_k"] == 30
    assert payload["results"][0]["effective_per_query_k"] == 31
    assert payload["results"][0]["cohort"] == "romanized_macedonian"
    assert payload["results"][0]["n_candidates"] == 0
    assert payload["results"][0]["candidate_hit"] is False


def test_aggregate_report_breaks_down_named_cohorts() -> None:
    aggregate = run_eval.Aggregate(
        results=[
            run_eval.Result(
                example=run_eval.Example(
                    id="romanized-faq",
                    query="koi smerovi gi ima finki",
                    anchor={"type": "Q", "name": "Студиски програми (Смерови)"},
                    cohort="romanized_macedonian",
                ),
                final=True,
                rank=2,
            ),
        ],
    )

    report = aggregate.report()

    assert "cohort=romanized_macedonian (n=1)" in report
    assert "final recall@k    : 1/1  (100.0%)" in report
    assert "MRR (reranked)    : 0.500" in report


def test_evaluate_one_splits_budget_across_query_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def return_transliterated_bundle(*args, **kwargs):
        transliterated = QueryVariant(
            kind="transliteration", text="кверија", is_document=False
        )
        raw = QueryVariant(kind="raw", text="query", is_document=False)
        return QueryVariantBundle(
            variants=(transliterated, raw), rerank_query=transliterated.text
        )

    async def return_embedding(*args, **kwargs):
        return [0.1]

    async def return_no_results(*args, **kwargs):
        return []

    monkeypatch.setattr(run_eval, "build_query_variants", return_transliterated_bundle)
    monkeypatch.setattr(run_eval, "_embed_variant", return_embedding)
    monkeypatch.setattr(run_eval, "get_closest_questions", return_no_results)
    monkeypatch.setattr(run_eval, "get_closest_chunks", return_no_results)
    monkeypatch.setattr(run_eval, "get_matching_questions", return_no_results)

    async def evaluate() -> run_eval.Result:
        return await run_eval.evaluate_one(
            Database("postgresql://unused"),
            run_eval.Example(
                id="romanized",
                query="query",
                anchor={"type": "none"},
            ),
            embedding_model=Model.BGE_M3_LOCAL,
            initial_k=30,
            top_k=10,
            ideal_limit=60,
        )

    result = anyio.run(evaluate)

    assert result.effective_initial_k == 30
    assert result.effective_per_query_k == 16


def test_evaluate_one_can_recover_faq_from_lexical_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    faq = QuestionSchema(
        id=uuid4(),
        name="Студиски програми",
        content="SEIS е студиска програма.",
        links={},
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    vector_faq = QuestionSchema(
        id=uuid4(),
        name="Контакт",
        content="Контакт информации.",
        links={},
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        distance=0.2,
    )

    def return_raw_bundle(*args, **kwargs):
        raw = QueryVariant(kind="raw", text="smerovi SEIS23", is_document=False)
        return QueryVariantBundle(variants=(raw,), rerank_query=raw.text)

    async def return_embedding(*args, **kwargs):
        return [0.1]

    async def return_no_results(*args, **kwargs):
        return []

    async def return_vector_faq(*args, **kwargs):
        return [vector_faq]

    async def return_lexical_result(_db, query, *, limit):
        return [faq] if query.startswith("смерови") else []

    class RerankResponse:
        def json(self):
            return {
                "reranked_documents": [
                    {"index": 1, "score": 0.9},
                    {"index": 0, "score": 0.05},
                ],
            }

    async def rerank(*args, **kwargs):
        return RerankResponse()

    monkeypatch.setattr(run_eval, "build_query_variants", return_raw_bundle)
    monkeypatch.setattr(run_eval, "_embed_variant", return_embedding)
    monkeypatch.setattr(run_eval, "get_closest_questions", return_vector_faq)
    monkeypatch.setattr(run_eval, "get_closest_chunks", return_no_results)
    monkeypatch.setattr(run_eval, "get_matching_questions", return_lexical_result)
    monkeypatch.setattr(run_eval, "_post_rerank", rerank)

    async def evaluate() -> run_eval.Result:
        return await run_eval.evaluate_one(
            Database("postgresql://unused"),
            run_eval.Example(
                id="lexical-faq",
                query="smerovi SEIS23",
                anchor={"type": "Q", "name": faq.name},
            ),
            embedding_model=Model.BGE_M3_LOCAL,
            initial_k=30,
            top_k=10,
            ideal_limit=60,
        )

    result = anyio.run(evaluate)

    assert result.ann_prod is False
    assert result.final is True
    assert result.rank == 1


def test_evaluate_one_skips_lexical_without_vector_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lexical_calls = 0

    def return_raw_bundle(*args, **kwargs):
        raw = QueryVariant(kind="raw", text="рецепт за торта", is_document=False)
        return QueryVariantBundle(variants=(raw,), rerank_query=raw.text)

    async def return_embedding(*args, **kwargs):
        return [0.1]

    async def return_no_results(*args, **kwargs):
        return []

    async def count_lexical_calls(*args, **kwargs):
        nonlocal lexical_calls
        lexical_calls += 1
        return []

    monkeypatch.setattr(run_eval, "build_query_variants", return_raw_bundle)
    monkeypatch.setattr(run_eval, "_embed_variant", return_embedding)
    monkeypatch.setattr(run_eval, "get_closest_questions", return_no_results)
    monkeypatch.setattr(run_eval, "get_closest_chunks", return_no_results)
    monkeypatch.setattr(run_eval, "get_matching_questions", count_lexical_calls)

    async def evaluate() -> run_eval.Result:
        return await run_eval.evaluate_one(
            Database("postgresql://unused"),
            run_eval.Example(
                id="abstain",
                query="рецепт за торта",
                anchor={"type": "none"},
            ),
            embedding_model=Model.BGE_M3_LOCAL,
            initial_k=30,
            top_k=10,
            ideal_limit=60,
        )

    result = anyio.run(evaluate)

    assert result.final is False
    assert lexical_calls == 0


def test_ann_pair_failure_drains_sibling_and_preserves_original_error(monkeypatch):
    drained = []

    async def questions(*_args, **_kwargs):
        raise ValueError("original read failure")

    async def chunks(*_args, **_kwargs):
        future: asyncio.Future[None] = asyncio.Future()
        try:
            await future
        finally:
            drained.append(True)
        return []

    monkeypatch.setattr(run_eval, "get_closest_questions", questions)
    monkeypatch.setattr(run_eval, "get_closest_chunks", chunks)

    async def run():
        before = set(asyncio.all_tasks())
        with pytest.raises(ValueError, match="original read failure"):
            await run_eval._search_pair(
                Database("postgresql://unused"), [0.1], Model.BGE_M3_LOCAL, limit=31
            )
        assert set(asyncio.all_tasks()) == before

    anyio.run(run)
    assert drained == [True]
