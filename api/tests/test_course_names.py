from collections.abc import Mapping

import httpx
import pytest

from app.data import courses
from app.llms import widgets
from app.llms.widgets import Widget, with_english_names

_URL = "https://data.example.test/items/courses"


class _Client:
    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.calls = 0

    async def get(self, _url: str, **_: object) -> httpx.Response:
        self.calls += 1
        return self.response


def _serve(monkeypatch: pytest.MonkeyPatch, response: httpx.Response) -> _Client:
    response.request = httpx.Request("GET", _URL)
    client = _Client(response)
    monkeypatch.setattr(courses, "get_http_client", lambda: client)
    return client


@pytest.fixture(autouse=True)
def _empty_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(courses, "_cache", None)


@pytest.mark.anyio
async def test_reads_the_names_once(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {"name": "Бази  на податоци ", "name_en": " Databases"},
        {"name": "Без превод", "name_en": None},
    ]
    client = _serve(monkeypatch, httpx.Response(200, json={"data": rows}))

    names = await courses.get_english_course_names()

    assert names == {courses.course_key("бази на податоци"): "Databases"}
    assert await courses.get_english_course_names() == names
    assert client.calls == 1


@pytest.mark.anyio
async def test_does_without_the_names(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _serve(monkeypatch, httpx.Response(503))

    assert await courses.get_english_course_names() == {}
    # The next answer does not wait for it again.
    assert await courses.get_english_course_names() == {}
    assert client.calls == 1


@pytest.mark.anyio
async def test_keeps_the_last_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(courses, "_cache", (0.0, {"калкулус": "Calculus"}))
    _serve(monkeypatch, httpx.Response(200, json={"data": "?"}))

    assert await courses.get_english_course_names() == {"калкулус": "Calculus"}


async def _with_names(
    monkeypatch: pytest.MonkeyPatch, cards: list[Widget]
) -> list[Widget]:
    async def names() -> Mapping[str, str]:
        return {"калкулус": "Calculus", "математика 1": "Mathematics 1"}

    monkeypatch.setattr(widgets, "get_english_course_names", names)
    return await with_english_names(cards)


@pytest.mark.anyio
async def test_adds_english_names_to_a_timetable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    known, unknown = {"course": "Калкулус"}, {"course": "Непознат"}
    card: Widget = {"type": "timetable", "entries": [known, unknown]}

    assert await _with_names(monkeypatch, [card]) == [
        {**card, "entries": [{**known, "courseEn": "Calculus"}, unknown]}
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("exam", "english"),
    [
        ({"title": "Калкулус"}, ["Calculus"]),
        (
            {
                "title": "Калкулус/ Математика 1",
                "courses": ["Калкулус", "Математика 1"],
            },
            ["Calculus", "Mathematics 1"],
        ),
        ({"title": "Заеднички", "courses": ["Калкулус", "Непознат"]}, None),
        ({"title": "Непознат"}, None),
    ],
)
async def test_adds_english_names_to_exams(
    monkeypatch: pytest.MonkeyPatch,
    exam: dict[str, object],
    english: list[str] | None,
) -> None:
    card: Widget = {"type": "exams", "items": [exam]}
    expected = exam if english is None else {**exam, "coursesEn": english}

    assert await _with_names(monkeypatch, [card]) == [{**card, "items": [expected]}]


@pytest.mark.anyio
async def test_other_cards_need_no_names(monkeypatch: pytest.MonkeyPatch) -> None:
    async def names() -> Mapping[str, str]:
        raise AssertionError

    monkeypatch.setattr(widgets, "get_english_course_names", names)
    card: Widget = {"type": "rooms", "rooms": []}

    assert await with_english_names([card]) == [card]
