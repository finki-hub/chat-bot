import json
from typing import cast

import pytest
from langchain_core.messages import ToolMessage

from app.llms import agents
from app.llms.widgets import build_widget
from tests.test_agent_error_log_privacy import TestAgentGraph


def _mcp(payload: object) -> ToolMessage:
    """An MCP tool result: a list of text blocks holding JSON."""
    return ToolMessage(
        content=[{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        tool_call_id="call",
    )


def _announcement(**fields: object) -> dict[str, object]:
    return {
        "id": 21779,
        "title": "Распоред  за  парцијални испити",
        "published": "2026-11-03",
        "url": "https://finki.ukim.mk/?p=21779",
        "excerpt": "…втората колоквиумска недела (\u200bлинк\u200b) ќе се одржи…",
        **fields,
    }


def test_announcement_search_becomes_cards() -> None:
    widget = build_widget(
        "search_announcements",
        {"query": "испити", "board": "настани"},
        _mcp({"announcements": [_announcement()], "stale": False}),
    )

    assert widget == {
        "type": "announcements",
        "board": "настани",
        "items": [
            {
                "id": 21779,
                "title": "Распоред за парцијални испити",
                "url": "https://finki.ukim.mk/?p=21779",
                "published": "2026-11-03",
                "excerpt": "втората колоквиумска недела (линк) ќе се одржи",
            },
        ],
    }


def test_opened_announcement_text_is_shortened() -> None:
    long_text = "Почитувани студенти, " + "рокот е утре " * 40
    widget = build_widget(
        "get_announcement",
        {"id": 21779},
        _mcp({**_announcement(excerpt=None), "text": long_text}),
    )

    assert widget is not None
    assert widget["board"] == "огласи"
    [item] = cast("list[dict[str, str]]", widget["items"])
    assert item["excerpt"].endswith("…")
    assert len(item["excerpt"]) <= 241


def test_announcements_drop_foreign_links_bad_dates_and_unknown_boards() -> None:
    widget = build_widget(
        "search_announcements",
        {"board": "друго"},
        _mcp(
            {
                "announcements": [
                    _announcement(id=1, url="https://evil.example/?p=1"),
                    _announcement(id=2, url="javascript:alert(1)"),
                    _announcement(id=3, published="вчера"),
                ],
            },
        ),
    )

    assert widget is not None
    assert widget["board"] == "огласи"
    assert widget["items"] == [
        {
            "id": 3,
            "title": "Распоред за парцијални испити",
            "url": "https://finki.ukim.mk/?p=21779",
            "excerpt": "втората колоквиумска недела (линк) ќе се одржи",
        },
    ]


def _entry(**fields: object) -> dict[str, object]:
    return {
        "course": "Линеарна алгебра",
        "kind": "п",
        "day": "Понеделник",
        "starts": "10:00",
        "ends": "11:45",
        "room": "203 (ТМФ)",
        "staff": ["Марија Михова"],
        "groups": "2г-КН",
        **fields,
    }


def test_timetable_keeps_valid_entries_and_the_semester_period() -> None:
    widget = build_widget(
        "schedule",
        {"group": "2г-КН"},
        _mcp(
            {
                "timetable": "raspored-zimski-2026-27-W (10/10/2026 - 15/1/2027)",
                "entries": [
                    _entry(),
                    _entry(day="Funday"),
                    _entry(starts="25:00"),
                    _entry(starts="12:00", ends="11:00"),
                    _entry(kind=None, room=None, groups=None, staff=[" "]),
                ],
            },
        ),
    )

    assert widget == {
        "type": "timetable",
        "start": "2026-10-10",
        "end": "2027-01-15",
        "entries": [
            {
                "course": "Линеарна алгебра",
                "day": "Понеделник",
                "starts": "10:00",
                "ends": "11:45",
                "staff": ["Марија Михова"],
                "kind": "п",
                "room": "203 (ТМФ)",
                "groups": "2г-КН",
            },
            {
                "course": "Линеарна алгебра",
                "day": "Понеделник",
                "starts": "10:00",
                "ends": "11:45",
                "staff": [],
            },
        ],
    }


def test_timetable_without_a_period_has_no_dates_and_is_capped() -> None:
    widget = build_widget(
        "schedule",
        {},
        _mcp({"timetable": "raspored", "entries": [_entry()] * 60}),
    )

    assert widget is not None
    assert "start" not in widget
    assert len(cast("list[object]", widget["entries"])) == 40


@pytest.mark.parametrize(
    ("name", "output"),
    [
        ("schedule", _mcp({"timetable": "x", "entries": []})),
        ("schedule", _mcp({"suggestions": ["АПС"]})),
        ("search_announcements", _mcp({"announcements": []})),
        ("search_announcements", ToolMessage(content="not json", tool_call_id="c")),
        ("list_rooms", _mcp({"rooms": []})),
    ],
)
def test_no_widget_without_usable_data(name: str, output: ToolMessage) -> None:
    assert build_widget(name, {}, output) is None


class _Graph:
    def __init__(self, events: list[dict]) -> None:
        self._events = events

    async def astream_events(self, *args, **kwargs):
        for event in self._events:
            yield event


def _tool(run_id: str, name: str, output: ToolMessage) -> list[dict]:
    return [
        {
            "event": "on_tool_start",
            "run_id": run_id,
            "name": name,
            "data": {"input": {"board": "настани"}},
        },
        {
            "event": "on_tool_end",
            "run_id": run_id,
            "name": name,
            "data": {"output": output},
        },
    ]


async def _frames(events: list[dict]) -> list[tuple[str, dict]]:
    frames = []
    async for frame in agents.create_agent_token_generator(
        cast("TestAgentGraph", _Graph(events)),
        [],
    ):
        name_line, data_line = frame.strip().split("\n", 1)
        frames.append(
            (name_line.removeprefix("event: "), json.loads(data_line[len("data: ") :])),
        )
    return frames


@pytest.mark.anyio
async def test_stream_sends_a_widget_after_the_tool_result() -> None:
    frames = await _frames(
        _tool("a", "search_announcements", _mcp({"announcements": [_announcement()]})),
    )

    names = [name for name, _ in frames]
    assert names.index("widget") == names.index("tool_result") + 1
    widget = next(data for name, data in frames if name == "widget")
    assert widget["id"] == "a"
    assert widget["widget"]["board"] == "настани"


@pytest.mark.anyio
async def test_failed_tool_sends_no_widget() -> None:
    failed = _mcp({"announcements": [_announcement()]})
    failed.status = "error"

    frames = await _frames(_tool("a", "search_announcements", failed))

    assert "widget" not in [name for name, _ in frames]
