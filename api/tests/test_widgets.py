import json
from datetime import date
from typing import cast

import pytest
from langchain_core.messages import ToolMessage

from app.llms import widgets
from app.llms.widgets import Widget, build_widgets
from tests.test_agent_tool_events import _run


def build_widget(name: str, tool_input: object, output: object) -> Widget | None:
    """The one card a result gives, or None."""
    cards = build_widgets(name, tool_input, output)
    assert len(cards) <= 1
    return cards[0] if cards else None


def _slots_card(output: ToolMessage) -> Widget | None:
    """The consultations card a get_staff result gives next to the contact card."""
    cards = build_widgets("get_staff", {}, output)
    assert cards[0]["type"] == "staff"
    return next((card for card in cards if card["type"] == "consultations"), None)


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
                "excerpt": "втората колоквиумска недела ќе се одржи",
            },
        ],
    }


@pytest.mark.parametrize(
    ("excerpt", "expected"),
    [
        ("Одлуката е достапна на следниот ЛИНК", "Одлуката е достапна"),
        ("Распоредот е тука (link).", "Распоредот е тука"),
        (
            "Распоредот е во прилог (линк). Погледнете го",
            "Распоредот е во прилог. Погледнете го",
        ),
        ("Линкот за пријава е во прилог", "Линкот за пријава е во прилог"),
    ],
)
def test_announcement_excerpts_drop_link_words(excerpt: str, expected: str) -> None:
    widget = build_widget(
        "search_announcements",
        {},
        _mcp({"announcements": [_announcement(excerpt=excerpt)]}),
    )

    assert widget is not None
    [item] = cast("list[dict[str, str]]", widget["items"])
    assert item["excerpt"] == expected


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
            "excerpt": "втората колоквиумска недела ќе се одржи",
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


def test_timetable_ends_with_the_classes_and_names_the_days_off() -> None:
    days = {
        "timetable": "raspored-zimski-2026-27-W (10/10/2026 - 15/1/2027)",
        "classes_until": "2027-01-12",
        "days_without_classes": ["2027-01-07", "2027-13-01"],
    }
    expected = {
        "start": "2026-10-10",
        "end": "2027-01-12",
        "daysOff": ["2027-01-07"],
    }
    member = {"name": "Костадин Мишев", "staff": {}, "schedule": [_entry()], **days}

    group = build_widget("schedule", {}, _mcp({"entries": [_entry()], **days}))
    staff = build_widgets("get_staff", {"include": ["schedule"]}, _mcp(member))

    assert group is not None
    assert expected.items() <= group.items()
    assert expected.items() <= staff[-1].items()


def test_a_planned_timetable_shows_the_best_plan() -> None:
    plans = [
        {"days": 1, "entries": [_entry(course="Прв")]},
        {"days": 2, "entries": [_entry(course="Втор")]},
    ]
    result = {
        "timetable": "raspored-zimski-2026-27-W (10/10/2026 - 15/1/2027)",
        "classes_until": "2027-01-12",
        "plans": plans,
    }

    widget = build_widget("plan_timetable", {}, _mcp(result))

    assert widget is not None
    assert widget["type"] == "timetable"
    assert widget["end"] == "2027-01-12"
    entries = widget["entries"]
    assert isinstance(entries, list)
    assert [entry["course"] for entry in entries] == ["Прв"]
    assert build_widget("plan_timetable", {}, _mcp({"clashes": ["А и Б"]})) is None


def _listed(**fields: object) -> dict[str, object]:
    return {
        "course": "Вештачка интелигенција",
        "professors": ["Кире Триводалиев"],
        "groups": [{"name": "1г-СИИС"}, {"name": "1г-КН", "subgroups": ["Прва"]}],
        "room": "Барака 2.2",
        "day": "Понеделник",
        "start_time": "08:00",
        "end_time": "09:45",
        "duration_periods": 2,
        "lesson_types": ["предавање", "аудиториски вежби"],
        **fields,
    }


@pytest.mark.parametrize("blocks", [False, True])
def test_listed_timetable_entries_give_the_same_card(*, blocks: bool) -> None:
    entries = [_listed(), _listed(day="Funday")]
    output = (
        ToolMessage(
            content=[
                {"type": "text", "text": json.dumps(entry, ensure_ascii=False)}
                for entry in entries
            ],
            tool_call_id="call",
        )
        if blocks
        else _mcp(entries)
    )

    assert build_widget("list_timetable_entries", {"group_id": "1"}, output) == {
        "type": "timetable",
        "entries": [
            {
                "course": "Вештачка интелигенција",
                "day": "Понеделник",
                "starts": "08:00",
                "ends": "09:45",
                "staff": ["Кире Триводалиев"],
                "room": "Барака 2.2",
                "groups": "1г-СИИС, 1г-КН",
                "kind": "п/ав",
            },
        ],
    }


def test_listed_entries_skip_bad_entries_and_whitespace() -> None:
    good = json.dumps(_listed(), ensure_ascii=False)
    bad = json.dumps(_listed(start_time=None), ensure_ascii=False)
    output = ToolMessage(content=f"{good}\n {bad}\n{good[:20]}", tool_call_id="c")

    widget = build_widget("list_timetable_entries", {"group_id": "1"}, output)

    assert widget is not None
    assert len(cast("list[object]", widget["entries"])) == 1


def test_timetable_without_a_period_has_no_dates_and_is_capped() -> None:
    widget = build_widget(
        "schedule",
        {},
        _mcp({"timetable": "raspored", "entries": [_entry()] * 60}),
    )

    assert widget is not None
    assert "start" not in widget
    assert len(cast("list[object]", widget["entries"])) == 40


def test_staff_card_keeps_checked_contact_details() -> None:
    widget = build_widget(
        "get_staff",
        {"name": "Бобан Јоксимоски"},
        _mcp(
            {
                "name": "Бобан Јоксимоски",
                "staff": {
                    "title": "д-р",
                    "position": "Вонреден професор",
                    "active": True,
                    "email": "Boban.Joksimoski@finki.ukim.mk",
                    "cabinet": "Ф14",
                    "consultations": "https://consultations.finki.ukim.mk/display/boban.joksimoski",
                    "profile": "https://finki.ukim.mk/kadar/d-r-boban-joksimoski/",
                    "photo": "https://evil.example/photo.jpg",
                },
                "institute": "Институт за софтверско инженерство",
                "roles": ["Член на ННС"],
                "timetable_url": "https://timetables.finki-hub.com/?view=teacher&entity=%D0%91%D0%BE%D0%B1%D0%B0%D0%BD",
            },
        ),
    )

    assert widget == {
        "type": "staff",
        "name": "Бобан Јоксимоски",
        "title": "д-р",
        "position": "Вонреден професор",
        "email": "boban.joksimoski@finki.ukim.mk",
        "office": "Ф14",
        "institute": "Институт за софтверско инженерство",
        "profile": "https://finki.ukim.mk/kadar/d-r-boban-joksimoski/",
        "consultations": "https://consultations.finki.ukim.mk/display/boban.joksimoski",
        "timetable": "https://timetables.finki-hub.com/?view=teacher&entity=%D0%91%D0%BE%D0%B1%D0%B0%D0%BD",
    }


def _slot(**fields: object) -> dict[str, object]:
    return {
        "date": "2026-12-01",
        "day": "вторник",
        "start": "14:00",
        "end": "16:00",
        "location": "Ф14, Online",
        **fields,
    }


def _with_slots(*slots: dict[str, object]) -> ToolMessage:
    return _mcp(
        {
            "name": "Бобан Јоксимоски",
            "staff": {"email": "boban.joksimoski@finki.ukim.mk"},
            "consultations": {
                "url": "https://consultations.finki.ukim.mk/display/boban.joksimoski",
                "slots": list(slots),
            },
        },
    )


def test_staff_with_consultations_gets_a_dated_sorted_slots_card() -> None:
    widget = _slots_card(
        _with_slots(
            _slot(day="понеделник", start="12:00", date="2026-12-07"),
            _slot(),
            _slot(),
            _slot(start="17:00"),
            _slot(date="2026-13-45"),
        ),
    )

    assert widget == {
        "type": "consultations",
        "name": "Бобан Јоксимоски",
        "slots": [
            {
                "date": "2026-12-01",
                "day": "Вторник",
                "starts": "14:00",
                "ends": "16:00",
                "place": "Ф14, Online",
            },
            {
                "date": "2026-12-07",
                "day": "Понеделник",
                "starts": "12:00",
                "ends": "16:00",
                "place": "Ф14, Online",
            },
        ],
    }


def test_staff_with_their_schedule_gets_a_timetable_card() -> None:
    cards = build_widgets(
        "get_staff",
        {"name": "Костадин Мишев", "include": ["schedule"]},
        _mcp(
            {
                "name": "Костадин Мишев",
                "staff": {"title": "д-р"},
                "timetable": "raspored-zimski-2026-27-W (10/10/2026 - 15/1/2027)",
                "schedule": [
                    _entry(staff=["Костадин Мишев"]),
                    {"course": "Без време", "day": "Вторник"},
                ],
            },
        ),
    )

    assert [card["type"] for card in cards] == ["staff", "timetable"]
    assert cards[1] == {
        "type": "timetable",
        "start": "2026-10-10",
        "end": "2027-01-15",
        "entries": [
            {
                "course": "Линеарна алгебра",
                "day": "Понеделник",
                "starts": "10:00",
                "ends": "11:45",
                "staff": ["Костадин Мишев"],
                "kind": "п",
                "room": "203 (ТМФ)",
                "groups": "2г-КН",
            },
        ],
    }


def test_a_bad_schedule_keeps_the_contact_card() -> None:
    cards = build_widgets(
        "get_staff",
        {},
        _mcp({"name": "Костадин Мишев", "staff": {}, "schedule": {"error": "x"}}),
    )

    assert [card["type"] for card in cards] == ["staff"]


def test_staff_without_coming_consultations_gets_only_the_contact_card() -> None:
    assert _slots_card(_with_slots()) is None


def test_slots_keep_known_meeting_links_and_when_stale_slots_were_read() -> None:
    output = _mcp(
        {
            "name": "Бобан Јоксимоски",
            "staff": {},
            "consultations": {
                "slots": [
                    _slot(link="https://teams.microsoft.com/l/meetup-join/a"),
                    _slot(date="2026-12-02", link="https://evil.example/x"),
                    _slot(date="2026-12-03", link="http://teams.microsoft.com/x"),
                ],
                "updated_at": "2026-12-12T21:40+01:00",
            },
        },
    )

    widget = _slots_card(output)

    assert widget is not None
    slots = cast("list[dict[str, str]]", widget["slots"])
    assert [slot.get("link") for slot in slots] == [
        "https://teams.microsoft.com/l/meetup-join/a",
        None,
        None,
    ]
    assert widget["updatedAt"] == "2026-12-12T21:40+01:00"


@pytest.mark.parametrize(
    ("photo", "kept"),
    [
        ("https://finki.ukim.mk/wp-content/uploads/2026/06/a.jpg", True),
        ("https://finki.ukim.mk/kadar/a.jpg", False),
        ("https://www.finki.ukim.mk/wp-content/uploads/a.jpg", False),
        ("http://finki.ukim.mk/wp-content/uploads/a.jpg", False),
    ],
)
def test_staff_photo_comes_only_from_the_uploads_folder(photo: str, kept: bool) -> None:
    widget = build_widget(
        "get_staff",
        {},
        _mcp({"name": "Бобан Јоксимоски", "staff": {"photo": photo}}),
    )

    assert widget is not None
    assert ("photo" in widget) is kept


def test_consultation_places_are_listed_once() -> None:
    widget = _slots_card(_with_slots(_slot(location="Online (линк), Online")))

    assert widget is not None
    [only] = cast("list[dict[str, str]]", widget["slots"])
    assert only["place"] == "Online"


def test_room_card_has_directions_and_booking_link() -> None:
    widget = build_widget(
        "get_room_data",
        {"name": "203"},
        _mcp(
            {
                "name": "203",
                "rooms": [
                    {
                        "name": "203",
                        "type": "Предавална",
                        "location": "ТМФ",
                        "description": "Нагоре по скалите,  па десно",
                        "floor": "1",
                        "capacity": "60",
                        "mrbs": "https://mrbs.finki.ukim.mk/index.php?room=13",
                        "timetable_url": "https://timetables.finki-hub.com/?view=classroom&entity=203",
                    },
                    {
                        "name": "Б2.1",
                        "capacity": "много",
                        "mrbs": "ftp://x",
                        "timetable_url": "https://evil.example/?view=classroom&entity=1",
                    },
                ],
                "match_info": {"match_type": "exact"},
            },
        ),
    )

    assert widget == {
        "type": "rooms",
        "rooms": [
            {
                "name": "203",
                "kind": "Предавална",
                "building": "ТМФ",
                "floor": "1",
                "capacity": 60,
                "directions": "Нагоре по скалите, па десно",
                "booking": "https://mrbs.finki.ukim.mk/index.php?room=13",
                "timetable": "https://timetables.finki-hub.com/?view=classroom&entity=203",
            },
            {"name": "Б2.1"},
        ],
    }


def test_payment_card_keeps_the_prices_per_credit() -> None:
    page = "https://payments.finki-hub.com/participation/"
    widget = build_widget(
        "list_payments",
        {},
        _mcp(
            {
                "payee": "Трезор",
                "payments": [
                    {
                        "title": "Партиципација",
                        "revenue_code": "723012",
                        "programme": "41",
                        "url": page,
                        "credit_options": [
                            {
                                "label": "Државна квота",
                                "price": 205,
                                "url": f"{page}?choice=state",
                            },
                            {
                                "label": "Лажна",
                                "price": 1,
                                "url": "https://evil.example/?choice=state",
                            },
                        ],
                    },
                ],
            },
        ),
    )

    assert widget is not None
    [item] = cast("list[dict]", widget["items"])
    assert item["creditPrices"] == [
        {"label": "Државна квота", "price": 205, "url": f"{page}?choice=state"},
    ]


def test_payment_card_keeps_checked_fees_and_their_order_pages() -> None:
    widget = build_widget(
        "list_payments",
        {"query": "индекс"},
        _mcp(
            {
                "payee": "Трезор на Министерството за финансии, 100000000063095",
                "purpose_code": "STDY",
                "credit_prices": ["Државна квота: 205 ден."],
                "payments": [
                    {
                        "title": "Индекс",
                        "group": "Документи",
                        "amount": 300,
                        "variants": [
                            {
                                "label": "Индекс-продолжение",
                                "amount": 300,
                                "url": "https://payments.finki-hub.com/index/?choice=extension",
                            },
                            {
                                "label": "Дупликат индекс",
                                "amount": 300.5,
                                "url": "https://evil.example/index/?choice=duplicate",
                            },
                        ],
                        "budget_account": "ФИНКИ: 160016170078813",
                        "revenue_code": "723012",
                        "programme": "41",
                        "url": "https://payments.finki-hub.com/index/",
                    },
                    {
                        "title": "Административна такса",
                        "amount": 50,
                        "revenue_code": "722315",
                        "programme": "41",
                        "purpose_code": "без шифра",
                        "url": "https://payments.finki-hub.com/administrative-fee/",
                    },
                    {"title": "Без шифра", "programme": "41"},
                    {
                        "title": "Лажна",
                        "amount": 1,
                        "revenue_code": "1",
                        "programme": "41",
                        "url": "https://evil.example/fee/",
                    },
                ],
                "url": "https://payments.finki-hub.com/",
            },
        ),
    )

    assert widget == {
        "type": "payments",
        "payee": "Трезор на Министерството за финансии, 100000000063095",
        "items": [
            {
                "title": "Индекс",
                "revenueCode": "723012",
                "url": "https://payments.finki-hub.com/index/",
                "group": "Документи",
                "amount": 300,
                "variants": [
                    {
                        "label": "Индекс-продолжение",
                        "amount": 300,
                        "url": "https://payments.finki-hub.com/index/?choice=extension",
                    },
                    {"label": "Дупликат индекс", "amount": 300.5},
                ],
                "account": "ФИНКИ: 160016170078813",
                "programme": "41",
                "purposeCode": "STDY",
            },
            {
                "title": "Административна такса",
                "revenueCode": "722315",
                "url": "https://payments.finki-hub.com/administrative-fee/",
                "amount": 50,
                "programme": "41",
                "purposeCode": "без шифра",
            },
        ],
    }


def test_unusual_digits_are_dropped() -> None:
    rooms = build_widget(
        "get_room_data",
        {},
        _mcp({"rooms": [{"name": "203", "capacity": "²"}]}),
    )
    assert rooms == {"type": "rooms", "rooms": [{"name": "203"}]}


@pytest.mark.parametrize(
    ("name", "output"),
    [
        ("schedule", _mcp({"timetable": "x", "entries": []})),
        ("schedule", _mcp({"suggestions": ["АПС"]})),
        ("list_timetable_entries", _mcp([])),
        ("list_timetable_entries", ToolMessage(content="x", tool_call_id="c")),
        ("search_announcements", _mcp({"announcements": []})),
        ("search_announcements", ToolMessage(content="not json", tool_call_id="c")),
        ("list_rooms", _mcp({"rooms": []})),
        ("get_staff", _mcp({"suggestions": ["Бобан Јоксимоски"]})),
        ("get_room_data", _mcp({"rooms": [], "suggestions": ["203"]})),
    ],
)
def test_no_widget_without_usable_data(name: str, output: ToolMessage) -> None:
    assert build_widget(name, {}, output) is None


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


@pytest.mark.anyio
async def test_stream_sends_a_widget_after_the_tool_result() -> None:
    frames = await _run(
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

    frames = await _run(_tool("a", "search_announcements", failed))

    assert "widget" not in [name for name, _ in frames]


def _course(**fields: object) -> dict[str, object]:
    return {
        "name": "Веб  програмирање",
        "name_en": "Web programming",
        "abbreviation": "ВебП",
        "cycle": "first",
        "curricula": [
            {
                "accreditation": "2018",
                "code": "F18L3W024",
                "semester": 5,
                "credits": 6,
                "available": True,
                "prerequisites": "Алгоритми и податочни структури",
                "programs": {"КН": "изборен"},
            },
            {
                "accreditation": "2023",
                "code": "F23L3W024",
                "semester": 5,
                "credits": 6,
                "available": True,
                "prerequisites": "Алгоритми и податочни структури",
                "programs": {
                    "КН": "задолжителен (сем. 5)",
                    "СИИС": "изборен (сем. 5)",
                    "ССП": "задолжителен",
                },
            },
        ],
        "teaching": [
            {"staff": "Костадин Мишев", "role": "professor", "periods": 2},
            {"staff": "Бојана Маројевиќ", "role": "assistant", "periods": 2},
            {"staff": "Костадин Мишев", "role": "professor", "periods": 1},
        ],
        **fields,
    }


def test_course_card_uses_the_newest_accreditation() -> None:
    widget = build_widget("get_course", {"name": "ВебП"}, _mcp(_course()))

    assert widget == {
        "type": "course",
        "name": "Веб програмирање",
        "nameEn": "Web programming",
        "abbreviation": "ВебП",
        "accreditation": "2023",
        "code": "F23L3W024",
        "semester": 5,
        "credits": 6,
        "prerequisites": "Алгоритми и податочни структури",
        "professors": ["Костадин Мишев"],
        "assistants": ["Бојана Маројевиќ"],
        "mandatory": ["КН", "ССП"],
        "elective": ["СИИС"],
    }


def test_course_without_curricula_or_teaching_has_no_card() -> None:
    widget = build_widget(
        "get_course",
        {"name": "ВебП"},
        _mcp(_course(curricula=[], teaching=[])),
    )

    assert widget is None


_APS_CHAT = "https://discord.com/channels/810997107376914444/811007810309324861"
_APS_MATERIALS = "https://discord.com/channels/810997107376914444/811362023043498004"


def test_course_card_links_the_discord_channels() -> None:
    discord = [
        {"role": "ВебП", "chat": _APS_CHAT, "materials": _APS_MATERIALS},
        {"role": "Без канали"},
    ]
    widget = build_widget(
        "get_course",
        {"name": "ВебП"},
        _mcp(_course(discord=discord)),
    )

    assert widget is not None
    assert widget["discord"] == [
        {"role": "ВебП", "chat": _APS_CHAT, "materials": _APS_MATERIALS},
    ]


_APS_RECORDINGS = "https://recordings.finki-hub.com/courses/semester-3/aps"


def test_course_card_links_the_recordings_page() -> None:
    recordings = {
        "available": True,
        "url": _APS_RECORDINGS,
        "groups": [
            {"section": "Предавања", "recordings": 12},
            {"section": "Аудиториски вежби", "recordings": 4},
        ],
    }
    widget = build_widget(
        "get_course", {"name": "ВебП"}, _mcp(_course(recordings=recordings))
    )

    assert widget is not None
    assert widget["recordings"] == {"url": _APS_RECORDINGS, "count": 16}


def test_course_card_links_a_recordings_page_without_a_count() -> None:
    recordings = {"available": True, "url": _APS_RECORDINGS}
    widget = build_widget(
        "get_course", {"name": "ВебП"}, _mcp(_course(recordings=recordings))
    )

    assert widget is not None
    assert widget["recordings"] == {"url": _APS_RECORDINGS}


def test_course_card_skips_missing_or_foreign_recordings() -> None:
    for recordings in (
        {"available": False},
        {"available": True, "url": "https://example.com/courses/aps"},
        {"available": True, "url": f"{_APS_RECORDINGS}\n"},
        {"available": True, "url": _APS_RECORDINGS, "groups": [{"recordings": None}]},
    ):
        widget = build_widget(
            "get_course", {"name": "ВебП"}, _mcp(_course(recordings=recordings))
        )

        assert widget is not None
        assert "recordings" not in widget


def test_course_card_with_only_discord_channels() -> None:
    widget = build_widget(
        "get_course",
        {"name": "ВебП"},
        _mcp(
            _course(
                curricula=[],
                teaching=[],
                discord=[{"role": "ВебП", "chat": _APS_CHAT}],
            ),
        ),
    )

    assert widget == {
        "type": "course",
        "name": "Веб програмирање",
        "nameEn": "Web programming",
        "abbreviation": "ВебП",
        "discord": [{"role": "ВебП", "chat": _APS_CHAT}],
    }


def test_course_card_drops_links_outside_the_server() -> None:
    discord = [
        {"role": "ВебП", "chat": "https://discord.com/channels/1/2"},
        {
            "role": "ВебП",
            "chat": "https://example.com/channels/810997107376914444/811007810309324861",
        },
    ]
    widget = build_widget(
        "get_course",
        {"name": "ВебП"},
        _mcp(_course(discord=discord)),
    )

    assert widget is not None
    assert "discord" not in widget


def test_ambiguous_course_name_has_no_card() -> None:
    payload = {
        "name": "веб",
        "error": "Повеќе предмети одговараат на „веб“",
        "suggestions": ["Веб програмирање", "Веб базирани системи"],
    }

    assert build_widget("get_course", {"name": "веб"}, _mcp(payload)) is None


def test_exam_session_card_keeps_checked_dates_and_schedules() -> None:
    widget = build_widget(
        "list_exam_session_schedules",
        {"query": "Јануари"},
        _mcp(
            {
                "total": 1,
                "items": [{"session": "2025/2026 Јануари", "download_url": "x"}],
                "coming": [
                    {
                        "session": "2026/2027 Јануари",
                        "starts": "2027-01-18",
                        "ends": "2027-02-12",
                        "download_url": "https://data.finki-hub.com/exam-sessions/2026-2027-januari",
                    },
                    {
                        "session": "2026/2027 Јуни",
                        "starts": "2027-06-02",
                        "ends": "2027-07-02",
                        "download_url": "https://evil.example/exam-sessions/x",
                    },
                    {"session": "Лоша", "starts": "2027-13-45", "ends": "2027-07-02"},
                ],
            },
        ),
    )

    assert widget == {
        "type": "examSessions",
        "items": [
            {
                "session": "2026/2027 Јануари",
                "starts": "2027-01-18",
                "ends": "2027-02-12",
                "url": "https://data.finki-hub.com/exam-sessions/2026-2027-januari",
            },
            {
                "session": "2026/2027 Јуни",
                "starts": "2027-06-02",
                "ends": "2027-07-02",
            },
        ],
    }


def test_exam_card_keeps_checked_exams_still_to_come(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(widgets, "_today", lambda: date(2027, 1, 20))

    def exam(day: str | None, **fields: object) -> dict:
        return {
            "session": "2026/2027 Јануари",
            "title": "Математика 3",
            "date": day,
            "by_arrangement": day is None,
            **fields,
        }

    rooms = [
        {"name": "315", "location": "ТМФ", "floor": "2"},
        {"name": "117", "location": "ТМФ", "floor": "0"},
        {"name": "Б1", "location": "Бараки", "floor": "0"},
    ]
    widget = build_widget(
        "list_exams",
        {"course": "мат 3"},
        _mcp(
            {
                "total": 6,
                "course": "Математика 3",
                "items": [
                    exam(
                        "2027-01-20",
                        starts="12:00",
                        ends="15:00",
                        rooms="315, 117, Б1",
                        matched_rooms=rooms,
                        program_status="задолжителен",
                    ),
                    exam(
                        "2027-01-25",
                        starts="12:00",
                        ends="11:00",
                        rooms="online",
                        program_status="изборен",
                    ),
                    exam("2027-01-26", starts="25:00", ends="26:00"),
                    exam("2027-01-19", starts="12:00", ends="15:00"),
                    exam("2027-02-30", starts="12:00", ends="15:00"),
                    exam(None),
                ],
            },
        ),
    )

    common = {"title": "Математика 3", "session": "2026/2027 Јануари"}
    assert widget == {
        "type": "exams",
        "course": "Математика 3",
        "items": [
            {
                **common,
                "date": "2027-01-20",
                "starts": "12:00",
                "ends": "15:00",
                "rooms": "315, 117, Б1",
                "buildings": ["ТМФ", "Бараки"],
                "mandatory": True,
            },
            {
                **common,
                "date": "2027-01-25",
                "starts": "12:00",
                "rooms": "online",
                "mandatory": False,
            },
            {**common, "date": "2027-01-26"},
        ],
    }


def test_an_exam_card_names_its_courses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(widgets, "_today", lambda: date(2027, 1, 20))
    exam = {
        "session": "Јануари",
        "title": "Калкулус/ Математика 1",
        "courses": ["Калкулус", "Математика 1"],
        "date": "2027-01-21",
    }

    assert build_widget("list_exams", {}, _mcp({"total": 1, "items": [exam]})) == {
        "type": "exams",
        "items": [exam],
    }


def test_past_exams_do_not_crowd_out_coming_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(widgets, "_today", lambda: date(2027, 1, 20))
    days = ["2027-01-19"] * 40 + ["2027-01-21"] * 40
    items = [{"session": "Јануари", "title": "Мрежи", "date": day} for day in days]

    widget = build_widget("list_exams", {}, _mcp({"total": 80, "items": items}))

    assert widget is not None
    shown = cast("list[dict]", widget["items"])
    assert [item["date"] for item in shown] == ["2027-01-21"] * 30


def test_past_exams_have_no_card(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(widgets, "_today", lambda: date(2026, 12, 23))
    exam = {
        "session": "2026/2027 Зимски - Прв Колоквиум",
        "title": "Математика 3",
        "date": "2026-11-19",
        "starts": "12:00",
        "ends": "15:00",
    }

    assert build_widget("list_exams", {}, _mcp({"total": 1, "items": [exam]})) is None


def test_exam_schedules_without_coming_sessions_have_no_card() -> None:
    assert (
        build_widget("list_exam_session_schedules", {}, _mcp({"total": 0, "items": []}))
        is None
    )


def test_the_calendar_gives_a_card_for_its_coming_sessions_only() -> None:
    def event(session: str | None, starts: str, ends: str, status: str) -> dict:
        return {"session": session, "starts": starts, "ends": ends, "status": status}

    widget = build_widget(
        "academic_calendar",
        {},
        _mcp(
            {
                "today": "2026-12-22",
                "events": [
                    event("2025/2026 Јануари", "2026-01-20", "2026-02-13", "past"),
                    event(None, "2026-11-23", "2027-01-12", "ongoing"),
                    event("2026/2027 Јануари", "2027-01-18", "2027-02-12", "upcoming"),
                ],
            },
        ),
    )

    assert widget == {
        "type": "examSessions",
        "items": [
            {
                "session": "2026/2027 Јануари",
                "starts": "2027-01-18",
                "ends": "2027-02-12",
            },
        ],
    }
