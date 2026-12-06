import json
from typing import cast

import pytest
from langchain_core.messages import ToolMessage

from app.llms.widgets import build_widget
from tests.test_agent_tool_events import _run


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
    }


def _slot(**fields: object) -> dict[str, object]:
    return {
        "title": "Бобан Јоксимоски-Ф14, Online",
        "start": "/Date(1796133600000)/",
        "Day": "вторник",
        "TimeFrom": "14:00",
        "TimeTo": "16:00",
        "Classroom": "Ф14, Online",
        "Deactivated": [],
        "DeactivatedStr": [],
        "dateFormatted": "01-12-2026",
        **fields,
    }


def test_consultations_are_dated_sorted_and_skip_cancelled_slots() -> None:
    widget = build_widget(
        "get_professor_consultations",
        {"name": "Јоксимоски"},
        _mcp(
            [
                _slot(Day="понеделник", TimeFrom="12:00", dateFormatted="07-12-2026"),
                _slot(),
                _slot(),
                _slot(dateFormatted="08-12-2026", DeactivatedStr=["08-12-2026"]),
                _slot(TimeFrom="17:00"),
            ],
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


def test_consultations_of_several_people_give_no_card() -> None:
    other = _slot(title="Ана Мадевска-Ф14, Online")

    assert (
        build_widget("get_professor_consultations", {}, _mcp([_slot(), other])) is None
    )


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
    slot = _slot(
        Classroom="Online (линк), Online",
        title="Бобан Јоксимоски-Online (линк), Online",
    )

    widget = build_widget("get_professor_consultations", {}, _mcp([slot]))

    assert widget is not None
    [only] = cast("list[dict[str, str]]", widget["slots"])
    assert only["place"] == "Online"


def test_staff_details_give_consultations_only_for_one_match() -> None:
    person = {
        "name": "Бобан Јоксимоски",
        "regularConsultations": [_slot()],
        "irregularConsultations": [],
    }

    one = build_widget("search_staff_details_by_name", {}, _mcp([person]))
    two = build_widget("search_staff_details_by_name", {}, _mcp([person, person]))

    assert one is not None
    assert one["name"] == "Бобан Јоксимоски"
    assert two is None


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
                    },
                    {"name": "Б2.1", "capacity": "много", "mrbs": "ftp://x"},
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
            },
            {"name": "Б2.1"},
        ],
    }


def test_unusual_digits_and_impossible_dates_are_dropped() -> None:
    rooms = build_widget(
        "get_room_data",
        {},
        _mcp({"rooms": [{"name": "203", "capacity": "²"}]}),
    )
    semester = build_widget(
        "get_academic_calendar",
        {},
        _mcp(
            {
                "activeSemesters": [
                    {
                        "year": "2026-27",
                        "semesterType": "WINTER",
                        "startDate": "2026-10-01",
                        "endDate": "2026-13-45",
                    },
                ],
            },
        ),
    )

    assert rooms == {"type": "rooms", "rooms": [{"name": "203"}]}
    assert semester is None


def test_semester_card_keeps_dates_and_enrollment() -> None:
    semester = {
        "code": "2026-27-W",
        "year": "2026-27",
        "semesterType": "WINTER",
        "startDate": "2026-10-01",
        "endDate": "2027-01-15",
        "enrollmentStartDate": "2026-09-15",
        "enrollmentEndDate": "2026-09-23",
        "state": "STARTED",
    }
    widget = build_widget(
        "get_academic_calendar",
        {},
        _mcp(
            {
                "activeSemesters": [
                    semester,
                    {**semester, "semesterType": "OTHER"},
                    {**semester, "enrollmentEndDate": None},
                ],
                "upcomingHolidays": [],
            },
        ),
    )

    assert widget == {
        "type": "semester",
        "semesters": [
            {
                "year": "2026-27",
                "kind": "WINTER",
                "start": "2026-10-01",
                "end": "2027-01-15",
                "enrollmentStart": "2026-09-15",
                "enrollmentEnd": "2026-09-23",
            },
            {
                "year": "2026-27",
                "kind": "WINTER",
                "start": "2026-10-01",
                "end": "2027-01-15",
            },
        ],
    }


@pytest.mark.parametrize(
    ("name", "output"),
    [
        ("schedule", _mcp({"timetable": "x", "entries": []})),
        ("schedule", _mcp({"suggestions": ["АПС"]})),
        ("search_announcements", _mcp({"announcements": []})),
        ("search_announcements", ToolMessage(content="not json", tool_call_id="c")),
        ("list_rooms", _mcp({"rooms": []})),
        ("get_staff", _mcp({"suggestions": ["Бобан Јоксимоски"]})),
        ("get_professor_consultations", _mcp([])),
        ("get_room_data", _mcp({"rooms": [], "suggestions": ["203"]})),
        ("get_academic_calendar", _mcp({"activeSemesters": []})),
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


def test_course_topics_card_lists_weeks_in_order() -> None:
    topics = [
        {"weekNumber": 2, "lectureTopic": "Сервлети", "exerciseTopic": ""},
        {"weekNumber": 1, "lectureTopic": "Вовед", "exerciseTopic": "Spring"},
        {"weekNumber": 3, "lectureTopic": "", "exerciseTopic": ""},
    ]

    widget = build_widget(
        "get_course_weekly_topics",
        {"code": "F23L3W024"},
        _mcp(topics),
    )

    assert widget == {
        "type": "courseTopics",
        "code": "F23L3W024",
        "weeks": [
            {"week": 1, "lecture": "Вовед", "exercise": "Spring"},
            {"week": 2, "lecture": "Сервлети"},
        ],
    }


def test_course_topics_need_a_valid_code() -> None:
    topics = [{"weekNumber": 1, "lectureTopic": "Вовед", "exerciseTopic": ""}]

    assert (
        build_widget("get_course_weekly_topics", {"code": "bad code"}, _mcp(topics))
        is None
    )
