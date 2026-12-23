import asyncio
from types import SimpleNamespace
from typing import cast

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from app.api import chat_suggestions
from app.data.connection import Database
from app.llms.models import Model
from app.main import make_app
from app.schemas.chat_suggestions import ChatSuggestionsSchema
from app.utils.settings import Settings
from tests.test_api_endpoints import HealthyDatabase

_SETTINGS = Settings(
    API_KEY="test-api-key",
    CREDENTIAL_ENCRYPTION_KEY="test-credential-key",
    MCP_API_KEY="test-mcp-key",
)
_PAYLOAD = ChatSuggestionsSchema(
    question="Колку чини уписот?",
    answer="Уписот чини 200 денари.",
)
_REQUEST = cast(
    "Request",
    SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(settings=_SETTINGS))),
)
_DB = cast("Database", object())


def test_parse_drops_markers_quotes_duplicates_and_the_question() -> None:
    raw = (
        """1. Како се плаќа уписот?
- „Како се плаќа уписот?“
* Колку чини уписот?

Кој е рокот за упис?
"""
        + "Д" * 101
    )

    assert chat_suggestions.parse_suggestions(raw, "колку чини уписот") == (
        [],
        ["Како се плаќа уписот?", "Кој е рокот за упис?"],
    )


def test_parse_keeps_at_most_five_candidates() -> None:
    raw = "\n".join(f"Прашање {n}?" for n in range(8))

    assert len(chat_suggestions.parse_suggestions(raw, "q")[1]) == 5


def _mock(
    monkeypatch,
    *,
    output: str | None,
    scores: dict[str, float] | None = None,
    model: object = Model.GPT_6_LUNA,
) -> list[dict[str, object]]:
    captured: list[dict[str, object]] = []

    async def select(**kwargs):
        return None if model is None else (model, None)

    async def transform(query: str, *args, **kwargs) -> str:
        return query if output is None else output

    async def score(_db: object, query: str, _model: object) -> float:
        return (scores or {}).get(query, 0.0)

    monkeypatch.setattr(chat_suggestions, "select_helper_model", select)
    monkeypatch.setattr(chat_suggestions, "transform_query", transform)
    monkeypatch.setattr(chat_suggestions, "best_match_score", score)
    monkeypatch.setattr(
        chat_suggestions,
        "capture",
        lambda _id, _event, props: captured.append(props),
    )
    return captured


@pytest.mark.anyio
async def test_offers_the_choices_the_answer_asked_for_without_a_search(
    monkeypatch,
) -> None:
    captured = _mock(
        monkeypatch,
        output="Избор: Мобилни информациски системи\n- Избор: „Моделирање и симулација“",
    )

    response = await chat_suggestions.generate_chat_suggestions(
        _PAYLOAD,
        _DB,
        _REQUEST,
    )

    assert response.suggestions == [
        "Мобилни информациски системи",
        "Моделирање и симулација",
    ]
    assert captured[0]["reply_count"] == 2


@pytest.mark.anyio
@pytest.mark.parametrize(("replies", "expected"), [(1, 3), (4, 4), (6, 4)])
async def test_questions_only_fill_the_places_replies_leave(
    monkeypatch,
    replies: int,
    expected: int,
) -> None:
    choices = [f"Избор: Предмет {n}" for n in range(replies)]
    questions = [f"Прашање {n}?" for n in range(3)]
    _mock(
        monkeypatch,
        output="\n".join([*choices, *questions]),
        scores=dict.fromkeys(questions, 0.7),
    )

    response = await chat_suggestions.generate_chat_suggestions(
        _PAYLOAD,
        _DB,
        _REQUEST,
    )

    assert response.suggestions[0] == "Предмет 0"
    assert len(response.suggestions) == expected


@pytest.mark.anyio
async def test_keeps_only_suggestions_the_knowledge_base_can_answer(
    monkeypatch,
) -> None:
    captured = _mock(
        monkeypatch,
        output="Прво?\nСлабо?\nБез резиме?\nВторо?\nТрето?\n",
        scores={
            "Прво?": 0.7,
            "Слабо?": 0.2,
            "Второ?": 0.7,
            "Трето?": 0.7,
        },
    )

    response = await chat_suggestions.generate_chat_suggestions(
        _PAYLOAD,
        _DB,
        _REQUEST,
    )

    assert response.suggestions == ["Прво?", "Второ?", "Трето?"]
    assert captured[0]["candidate_count"] == 5
    assert captured[0]["suggestion_count"] == 3


@pytest.mark.anyio
async def test_caps_suggestions_at_three(monkeypatch) -> None:
    lines = [f"Прашање {n}?" for n in range(5)]
    _mock(
        monkeypatch,
        output="\n".join(lines),
        scores=dict.fromkeys(lines, 0.7),
    )

    response = await chat_suggestions.generate_chat_suggestions(
        _PAYLOAD,
        _DB,
        _REQUEST,
    )

    assert response.suggestions == lines[:3]


@pytest.mark.parametrize(
    ("answer", "asks"),
    [
        ("За кој од нив сакаш информации?", True),
        ("Дали мислиш на **Марјан Гушев**? Можеби е друг.", True),
        ("Ако студираш по акредитацијата од **2018**, кажи ми.", True),
        ("Напиши ми го целото име.", True),
        ("Which one do you mean?", True),
        ("За кој предмет мислиш?[1][2]", True),
        ("(За кој предмет прашуваш?)", True),
        ("Напишете ми го предметот.", True),
        ("Ако ми кажеш акредитација, ќе проверам.", True),
        ("Please specify the course.", True),
        ("Акредитација 2023: 144 кредити.\nАкредитација 2018: нема услов.", False),
        ("Види на [распоред](https://finki.ukim.mk/?p=1) и /?", False),
        ("Избери ја улогата **ОС** во „Канали и улоги“.", False),
        ("Exams are held in January.", False),
    ],
)
def test_offers_choices_only_when_the_answer_asks(answer: str, *, asks: bool) -> None:
    prompt = chat_suggestions._system_prompt(answer)

    assert ("Избор:" in prompt) is asks


@pytest.mark.parametrize(
    ("answer", "foreign"),
    [
        ("Exams are held in January.", True),
        ("Do you mean the course Бази на податоци or another course?", True),
        ("Испитите се пријавуваат во iKnow.", False),
        ("Види https://finki.ukim.mk/mk/raspored/long/path/here", False),
    ],
)
def test_suggestions_follow_the_language_of_the_answer(
    answer: str,
    *,
    foreign: bool,
) -> None:
    prompt = chat_suggestions._system_prompt(answer)

    assert ("not in Macedonian" in prompt) is foreign


def test_kinds_of_things_are_not_choices() -> None:
    raw = "Избор: Предмет\nИзбор: Група и програма\nИзбор: Предмети од 2018"

    assert chat_suggestions.parse_suggestions(raw, "q") == (["Предмети од 2018"], [])


def test_parse_strips_markdown_emphasis() -> None:
    raw = "**Кој е рокот?**\n_Каде?_"

    assert chat_suggestions.parse_suggestions(raw, "q")[1] == ["Кој е рокот?", "Каде?"]


def test_parse_reads_replies_however_the_model_writes_them() -> None:
    raw = """Избор: 1. година
- „Избор: 2. година“
избор: **бази на податоци**
Choice: databases
Избор: МИС
Бази на податоци
Кој е рокот?"""

    assert chat_suggestions.parse_suggestions(raw, "мис") == (
        ["1. година", "2. година", "Бази на податоци", "Databases"],
        ["Кој е рокот?"],
    )


@pytest.mark.anyio
async def test_a_slow_check_drops_only_its_suggestion(monkeypatch) -> None:
    _mock(monkeypatch, output="Прво?\nБавно?\nВторо?")
    monkeypatch.setattr(chat_suggestions, "_CHECK_TIMEOUT_SECONDS", 0.05)

    async def score(_db: object, query: str, _model: object) -> float:
        if query == "Бавно?":
            await asyncio.sleep(5)
        return 0.7

    monkeypatch.setattr(chat_suggestions, "best_match_score", score)

    response = await chat_suggestions.generate_chat_suggestions(
        _PAYLOAD,
        _DB,
        _REQUEST,
    )

    assert response.suggestions == ["Прво?", "Второ?"]


@pytest.mark.anyio
async def test_a_failed_search_drops_the_suggestion(monkeypatch) -> None:
    _mock(monkeypatch, output="Прво?")

    async def failing(*args) -> float:
        raise RuntimeError

    monkeypatch.setattr(chat_suggestions, "best_match_score", failing)

    response = await chat_suggestions.generate_chat_suggestions(
        _PAYLOAD,
        _DB,
        _REQUEST,
    )

    assert response.suggestions == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("output", "model"),
    [(None, Model.GPT_6_LUNA), ("Прво?", None)],
    ids=["model_failed", "no_model"],
)
async def test_returns_no_suggestions_without_a_working_model(
    monkeypatch,
    output: str | None,
    model: object,
) -> None:
    _mock(
        monkeypatch,
        output=output,
        scores={"Прво?": 0.7},
        model=model,
    )

    response = await chat_suggestions.generate_chat_suggestions(
        _PAYLOAD,
        _DB,
        _REQUEST,
    )

    assert response.suggestions == []


def test_endpoint_requires_the_api_key_and_a_valid_conversation_id(
    monkeypatch,
) -> None:
    monkeypatch.setattr("app.main.Database", HealthyDatabase)
    _mock(monkeypatch, output="Прво?", scores={"Прво?": 0.7})
    body = {"question": "Колку чини уписот?", "answer": "200 денари."}

    with TestClient(make_app(_SETTINGS)) as client:
        unauthorized = client.post("/chat/suggestions", json=body)
        invalid_id = client.post(
            "/chat/suggestions",
            headers={"x-api-key": "test-api-key", "x-conversation-id": "x"},
            json=body,
        )
        ok = client.post(
            "/chat/suggestions",
            headers={"x-api-key": "test-api-key"},
            json=body,
        )

    assert unauthorized.status_code == 401
    assert invalid_id.status_code == 422
    assert ok.status_code == 200
    assert ok.json() == {"suggestions": ["Прво?"]}
