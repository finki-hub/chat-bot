import json
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest

from app.llms import agents, mcp
from app.llms.prompts import to_history_messages
from app.llms.site_status import SERVICE_STATUS_TOOL, down_sites_note
from tests.test_agent_error_log_privacy import TestAgentGraph
from tests.test_agent_tool_events import _frames, _Graph, _text

pytestmark = pytest.mark.anyio

STATUS = {
    "checked_at": "24.12.2026 12:39",
    "down": [
        {"name": "Молби", "url": "http://molbi.finki.ukim.mk"},
        {"name": "Students", "url": "https://students.finki.ukim.mk"},
        {"name": "Главна страна", "url": "https://finki.ukim.mk"},
        {"name": "iKnow", "url": "https://finki.iknow.ukim.mk"},
        {"name": "BigBlueButton"},
    ],
    "url": "https://status.finki-hub.com/status/finki",
}
DETAILS = (
    "(проверено на 24.12.2026 12:39, "
    "[статус](https://status.finki-hub.com/status/finki))."
)


@pytest.fixture(autouse=True)
def status_tool(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    ainvoke = AsyncMock(return_value=[{"type": "text", "text": json.dumps(STATUS)}])
    tool = SimpleNamespace(name=SERVICE_STATUS_TOOL, ainvoke=ainvoke)
    monkeypatch.setattr(mcp, "mcp_tools", [tool])
    return ainvoke


@pytest.mark.parametrize(
    ("answer", "note"),
    [
        (
            "Поднеси преку [системот](http://molbi.finki.ukim.mk/).",
            f"⚠️ **Молби** моментално не работи {DETAILS}",
        ),
        (
            "Види students.finki.ukim.mk или провери во iKnow.",
            f"⚠️ **Students** и **iKnow** моментално не работат {DETAILS}",
        ),
        (
            "Види ја [страницата](https://www.finki.ukim.mk/mk/rasporedi).",
            f"⚠️ **Главна страна** моментално не работи {DETAILS}",
        ),
        (
            "Submit it on http://molbi.finki.ukim.mk.",
            (
                "⚠️ **Молби** is down right now (checked 24.12.2026 12:39, "
                "[status](https://status.finki-hub.com/status/finki))."
            ),
        ),
        (
            "Submit the request through Молби at http://molbi.finki.ukim.mk.",
            (
                "⚠️ **Молби** is down right now (checked 24.12.2026 12:39, "
                "[status](https://status.finki-hub.com/status/finki))."
            ),
        ),
        (
            "Kërkesën mund ta paraqisësh në http://molbi.finki.ukim.mk.",
            (
                "⚠️ **Молби** nuk punon për momentin (kontrolluar më 24.12.2026 12:39, "
                "[statusi](https://status.finki-hub.com/status/finki))."
            ),
        ),
        (
            "Sınav kaydı için iKnow ve students.finki.ukim.mk kullanılır.",
            (
                "⚠️ **Students** ve **iKnow** şu anda çalışmıyor (kontrol: 24.12.2026 "
                "12:39, [durum](https://status.finki-hub.com/status/finki))."
            ),
        ),
        ("Види https://courses.finki.ukim.mk.", None),
        ("Пиши на studentski@finki.ukim.mk.", None),
        ("Students submit молби at the faculty.", None),
    ],
)
async def test_names_the_mentioned_sites_that_are_down(
    answer: str,
    note: str | None,
) -> None:
    assert await down_sites_note(answer) == note


async def test_an_answer_without_sites_is_not_checked(status_tool: AsyncMock) -> None:
    assert await down_sites_note("Цената е 6.200 ден. до 15.09.2026.") is None
    status_tool.assert_not_awaited()


@pytest.mark.parametrize("failure", [OSError("down"), None])
async def test_an_unknown_status_adds_nothing(
    status_tool: AsyncMock,
    failure: OSError | None,
) -> None:
    status_tool.side_effect = failure
    status_tool.return_value = [{"type": "text", "text": '{"error": "непознато"}'}]

    assert await down_sites_note("Види во iKnow.") is None


def test_history_drops_the_note() -> None:
    note = f"\n\n⚠️ **Students** и **iKnow** моментално не работат {DETAILS}"
    albanian = "\n\n⚠️ **iKnow** nuk punon për momentin (kontrolluar më 24.12.2026)."
    turkish = "\n\n⚠️ **iKnow** şu anda çalışmıyor (kontrol: 24.12.2026 12:39)."
    english = "\n\n⚠️ **iKnow** is down right now (checked 24.12.2026 12:39)."
    kept = "Провери во iKnow.\n\n⚠️ **Важно:** рокот истекува."

    history = to_history_messages(
        [
            *(
                ("assistant", kept + ending)
                for ending in (note, english, albanian, turkish)
            ),
            ("user", note),
        ],
    )

    assert [message.content for message in history] == [kept, kept, kept, kept, note]


@pytest.mark.parametrize("looked_up", [False, True])
async def test_the_note_ends_the_answer_unless_the_model_checked(
    *,
    looked_up: bool,
) -> None:
    run = {"run_id": "a", "name": SERVICE_STATUS_TOOL}
    lookup = [
        {**run, "event": "on_tool_start", "data": {"input": {}}},
        {**run, "event": "on_tool_end", "data": {"output": "{}"}},
    ]
    events = [*(lookup if looked_up else []), _text("Провери во iKnow.")]
    frames = _frames(
        [
            event
            async for event in agents.create_agent_token_generator(
                cast("TestAgentGraph", _Graph(events)),
                [],
            )
        ],
    )

    tokens = [data["text"] for name, data in frames if name == "token"]
    expected = ["Провери во iKnow."]
    if not looked_up:
        expected.append(f"\n\n⚠️ **iKnow** моментално не работи {DETAILS}")
    assert tokens == expected
    assert frames[-1][0] == "done"
