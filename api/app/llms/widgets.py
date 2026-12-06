"""Cards the web chat draws next to an answer, built from known tool results.

Only fields that were checked here reach the client, never the raw tool output.
"""

import re
from datetime import date
from typing import Final
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, TypeAdapter

_MAX_OUTPUT_CHARS: Final = 200_000
_MAX_ANNOUNCEMENTS: Final = 5
_MAX_EXCERPT_CHARS: Final = 240
# Where the site had an inline link, its text reads "(линк)" or ends "на следниот
# ЛИНК"; the card links the whole announcement, so those words are dropped.
_LINK_WORD: Final = re.compile(r"\s*\(\s*(?:линк|link)\s*\)", re.IGNORECASE)
_TRAILING_LINK: Final = re.compile(
    r"(?:\s+на)?(?:\s+следниот|\s+овој)?\s+(?:линк|link)[\s.:!]*$",
    re.IGNORECASE,
)
_MAX_TIMETABLE_ENTRIES: Final = 40
_MAX_CONSULTATIONS: Final = 10
_MAX_ROOMS: Final = 10
_BOARDS: Final = frozenset({"огласи", "настани", "работа и пракса"})
_DAYS: Final = frozenset(
    {"Понеделник", "Вторник", "Среда", "Четврток", "Петок", "Сабота", "Недела"},
)
_DATE_SHAPE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Consultation dates come as "01-12-2026".
_DMY = re.compile(r"^(\d{2})-(\d{2})-(\d{4})$")
_EMAIL = re.compile(r"^[a-z0-9._-]+@finki\.ukim\.mk$")
_SEMESTER_KINDS: Final = frozenset({"WINTER", "SUMMER"})
# Course codes look like "F23L3W024".
_COURSE_CODE = re.compile(r"^[A-Z0-9]{4,16}$")
# A channel on the FINKI Hub Discord server, as get_course links it.
_DISCORD_CHANNEL = re.compile(
    r"^https://discord\.com/channels/810997107376914444/[0-9]{17,20}$",
)
_MAX_DISCORD_ROLES: Final = 3
_MAX_PROGRAMS: Final = 16
_MAX_TEACHERS: Final = 8
_MAX_WEEKS: Final = 16
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
# The timetable label ends with its period, e.g. "(10/10/2026 - 15/1/2027)".
_PERIOD = re.compile(
    r"\((\d{1,2})/(\d{1,2})/(\d{4})\s*-\s*(\d{1,2})/(\d{1,2})/(\d{4})\)",
)

type Widget = dict[str, object]


def _is_date(value: str) -> bool:
    """An ISO date that exists on the calendar, so 2026-13-45 is rejected."""
    if not _DATE_SHAPE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


class _Announcement(BaseModel):
    id: int
    title: str = Field(min_length=1)
    published: str | None = None
    url: str
    excerpt: str | None = None
    text: str | None = None


class _AnnouncementList(BaseModel):
    announcements: list[_Announcement] = Field(default_factory=list)


class _TimetableEntry(BaseModel):
    course: str = Field(min_length=1)
    kind: str | None = None
    day: str
    starts: str
    ends: str
    room: str | None = None
    staff: list[str] = Field(default_factory=list)
    groups: str | None = None


class _Timetable(BaseModel):
    timetable: str | None = None
    entries: list[_TimetableEntry] = Field(default_factory=list)


class _Staff(BaseModel):
    title: str | None = None
    position: str | None = None
    email: str | None = None
    cabinet: str | None = None
    consultations: str | None = None
    profile: str | None = None
    photo: str | None = None


class _StaffMember(BaseModel):
    name: str = Field(min_length=1)
    staff: _Staff
    institute: str | None = None


class _Consultation(BaseModel):
    title: str = ""
    day: str = Field(alias="Day")
    starts: str = Field(alias="TimeFrom")
    ends: str = Field(alias="TimeTo")
    place: str | None = Field(default=None, alias="Classroom")
    date: str = Field(alias="dateFormatted")
    cancelled: list[str] = Field(default_factory=list, alias="DeactivatedStr")


class _StaffDetails(BaseModel):
    name: str = Field(min_length=1)
    regular: list[_Consultation] = Field(
        default_factory=list,
        alias="regularConsultations",
    )
    irregular: list[_Consultation] = Field(
        default_factory=list,
        alias="irregularConsultations",
    )


class _Room(BaseModel):
    name: str = Field(min_length=1)
    type: str | None = None
    location: str | None = None
    description: str | None = None
    floor: str | None = None
    capacity: str | None = None
    mrbs: str | None = None


class _Rooms(BaseModel):
    rooms: list[_Room] = Field(default_factory=list)


class _Semester(BaseModel):
    year: str = Field(min_length=1, max_length=10)
    kind: str = Field(alias="semesterType")
    start: str = Field(alias="startDate")
    end: str = Field(alias="endDate")
    enrollment_start: str | None = Field(default=None, alias="enrollmentStartDate")
    enrollment_end: str | None = Field(default=None, alias="enrollmentEndDate")


class _Calendar(BaseModel):
    semesters: list[_Semester] = Field(
        default_factory=list,
        alias="activeSemesters",
    )


class _Curriculum(BaseModel):
    accreditation: str = ""
    code: str | None = None
    semester: int | None = None
    credits: float | None = None
    available: bool = True
    prerequisites: str | None = None
    programs: dict[str, str | None] = Field(default_factory=dict)


class _Teacher(BaseModel):
    staff: str
    role: str | None = None


class _DiscordChannel(BaseModel):
    role: str
    chat: str | None = None
    materials: str | None = None


class _Course(BaseModel):
    name: str = Field(min_length=1)
    name_en: str | None = None
    abbreviation: str | None = None
    # An ambiguous name returns suggestions and an error instead of a course.
    error: str | None = None
    curricula: list[_Curriculum] = Field(default_factory=list)
    teaching: list[_Teacher] = Field(default_factory=list)
    discord: list[_DiscordChannel] = Field(default_factory=list)


class _WeeklyTopic(BaseModel):
    week: int = Field(alias="weekNumber", ge=1, le=20)
    lecture: str | None = Field(default=None, alias="lectureTopic")
    exercise: str | None = Field(default=None, alias="exerciseTopic")


_CONSULTATION_LIST: Final = TypeAdapter(list[_Consultation])
_WEEKLY_TOPICS: Final = TypeAdapter(list[_WeeklyTopic])
_STAFF_DETAILS_LIST: Final = TypeAdapter(list[_StaffDetails])


def _output_text(output: object) -> str:
    content = getattr(output, "content", output)
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return ("" if content is None else str(content))[:_MAX_OUTPUT_CHARS]


def _finki_url(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme in ("http", "https") and (
        host == "finki.ukim.mk" or host.endswith(".finki.ukim.mk")
    )


def _excerpt(text: str | None) -> str | None:
    if not text:
        return None
    # The FINKI site leaves zero-width spaces around its inline links.
    visible = text.replace("\u200b", "").replace("\ufeff", "")
    unlinked = _TRAILING_LINK.sub("", _LINK_WORD.sub("", visible).rstrip("…. "))
    collapsed = " ".join(unlinked.split()).strip("…. ")
    if len(collapsed) <= _MAX_EXCERPT_CHARS:
        return collapsed or None
    return collapsed[:_MAX_EXCERPT_CHARS].rsplit(" ", 1)[0] + "…"


def _announcement_item(item: _Announcement) -> dict[str, object] | None:
    if not _finki_url(item.url):
        return None
    return {
        "id": item.id,
        "title": " ".join(item.title.split()),
        "url": item.url,
        **(
            {"published": item.published}
            if item.published and _is_date(item.published)
            else {}
        ),
        **(
            {"excerpt": excerpt}
            if (excerpt := _excerpt(item.excerpt or item.text))
            else {}
        ),
    }


def _board(tool_input: object) -> str:
    board = tool_input.get("board") if isinstance(tool_input, dict) else None
    return board if isinstance(board, str) and board in _BOARDS else "огласи"


def _announcements(text: str, tool_input: object, *, single: bool) -> Widget | None:
    if single:
        found = [_Announcement.model_validate_json(text)]
    else:
        found = _AnnouncementList.model_validate_json(text).announcements
    items = [
        item
        for announcement in found[:_MAX_ANNOUNCEMENTS]
        if (item := _announcement_item(announcement)) is not None
    ]
    if not items:
        return None
    return {"type": "announcements", "board": _board(tool_input), "items": items}


def _period(label: str | None) -> dict[str, str]:
    match = _PERIOD.search(label or "")
    if match is None:
        return {}
    d1, m1, y1, d2, m2, y2 = match.groups()
    return {
        "start": f"{y1}-{int(m1):02d}-{int(d1):02d}",
        "end": f"{y2}-{int(m2):02d}-{int(d2):02d}",
    }


def _timetable(text: str) -> Widget | None:
    timetable = _Timetable.model_validate_json(text)
    entries = [
        {
            "course": " ".join(entry.course.split()),
            "day": entry.day,
            "starts": entry.starts,
            "ends": entry.ends,
            "staff": [name for name in entry.staff if name.strip()][:6],
            **({"kind": entry.kind} if entry.kind else {}),
            **({"room": entry.room} if entry.room else {}),
            **({"groups": entry.groups} if entry.groups else {}),
        }
        for entry in timetable.entries
        if entry.day in _DAYS
        and _TIME.match(entry.starts)
        and _TIME.match(entry.ends)
        and entry.starts < entry.ends
    ][:_MAX_TIMETABLE_ENTRIES]
    if not entries:
        return None
    return {"type": "timetable", **_period(timetable.timetable), "entries": entries}


def _clean(value: str | None, limit: int) -> str | None:
    collapsed = " ".join((value or "").split())[:limit]
    return collapsed or None


def _link(url: str | None) -> str | None:
    return url if url and _finki_url(url) else None


def _photo(url: str | None) -> str | None:
    """Only the uploads folder the web app's image optimizer may fetch from."""
    if not url:
        return None
    parts = urlsplit(url)
    return (
        url
        if parts.scheme == "https"
        and parts.hostname == "finki.ukim.mk"
        and parts.path.startswith("/wp-content/uploads/")
        else None
    )


def _present(**fields: object) -> dict[str, object]:
    return {key: value for key, value in fields.items() if value is not None}


def _staff(text: str) -> Widget | None:
    member = _StaffMember.model_validate_json(text)
    staff = member.staff
    email = (staff.email or "").strip().lower()
    return {
        "type": "staff",
        "name": " ".join(member.name.split()),
        **_present(
            title=_clean(staff.title, 40),
            position=_clean(staff.position, 80),
            email=email if _EMAIL.match(email) else None,
            office=_clean(staff.cabinet, 40),
            institute=_clean(member.institute, 120),
            photo=_photo(staff.photo),
            profile=_link(staff.profile),
            consultations=_link(staff.consultations),
        ),
    }


def _place(value: str | None) -> str | None:
    """The listed places once each: "Online (линк), Online" becomes "Online"."""
    places: dict[str, str] = {}
    for part in (value or "").split(","):
        place = _clean(part.replace("(линк)", ""), 80)
        if place:
            places.setdefault(place.casefold(), place)
    return _clean(", ".join(places.values()), 80)


def _slot(item: _Consultation) -> dict[str, object] | None:
    match = _DMY.match(item.date)
    day = item.day.strip().capitalize()
    if (
        match is None
        or item.date in item.cancelled
        or day not in _DAYS
        or not _TIME.match(item.starts)
        or not _TIME.match(item.ends)
        or item.starts >= item.ends
    ):
        return None
    d, m, y = match.groups()
    return {
        "date": f"{y}-{m}-{d}",
        "day": day,
        "starts": item.starts,
        "ends": item.ends,
        **_present(place=_place(item.place)),
    }


def _consultation_owner(items: list[_Consultation]) -> str | None:
    """The one person the slots belong to; a partial name can match several."""
    # A slot's title is "<name>-<place>".
    owners = {
        _clean(item.title.removesuffix(f"-{item.place}"), 120)
        for item in items
        if item.place and item.title.endswith(f"-{item.place}")
    }
    return owners.pop() if len(owners) == 1 else None


def _consultations(name: str | None, items: list[_Consultation]) -> Widget | None:
    slots: dict[tuple[object, ...], dict[str, object]] = {}
    for item in items:
        slot = _slot(item)
        if slot is not None:
            slots.setdefault((slot["date"], slot["starts"], slot.get("place")), slot)
    if name is None or not slots:
        return None
    ordered = sorted(slots.values(), key=lambda s: (str(s["date"]), str(s["starts"])))
    return {
        "type": "consultations",
        "name": name,
        "slots": ordered[:_MAX_CONSULTATIONS],
    }


def _staff_consultations(text: str, *, detailed: bool) -> Widget | None:
    if not detailed:
        items = _CONSULTATION_LIST.validate_json(text)
        return _consultations(_consultation_owner(items), items)
    people = _STAFF_DETAILS_LIST.validate_json(text)
    # Several matches mean the name was ambiguous; the answer settles which one.
    if len(people) != 1:
        return None
    [person] = people
    return _consultations(
        _clean(person.name, 120),
        [*person.regular, *person.irregular],
    )


def _rooms(text: str) -> Widget | None:
    rooms = [
        {
            "name": name,
            **_present(
                kind=_clean(room.type, 40),
                building=_clean(room.location, 40),
                floor=_clean(room.floor, 10),
                capacity=(
                    int(room.capacity)
                    if room.capacity
                    and room.capacity.isascii()
                    and room.capacity.isdigit()
                    else None
                ),
                directions=_clean(room.description, 300),
                booking=_link(room.mrbs),
            ),
        }
        for room in _Rooms.model_validate_json(text).rooms[:_MAX_ROOMS]
        if (name := _clean(room.name, 40)) is not None
    ]
    return {"type": "rooms", "rooms": rooms} if rooms else None


def _enrollment(semester: _Semester) -> dict[str, str]:
    start, end = semester.enrollment_start, semester.enrollment_end
    if start and end and _is_date(start) and _is_date(end) and start <= end:
        return {"enrollmentStart": start, "enrollmentEnd": end}
    return {}


def _semesters(text: str) -> Widget | None:
    semesters = [
        {
            "year": semester.year,
            "kind": semester.kind,
            "start": semester.start,
            "end": semester.end,
            **_enrollment(semester),
        }
        for semester in _Calendar.model_validate_json(text).semesters
        if semester.kind in _SEMESTER_KINDS
        and _is_date(semester.start)
        and _is_date(semester.end)
        and semester.start < semester.end
    ][:2]
    return {"type": "semester", "semesters": semesters} if semesters else None


def _programs(programs: dict[str, str | None]) -> dict[str, object]:
    """Program codes by status; the status reads "задолжителен (сем. 5)"."""
    mandatory: list[str] = []
    elective: list[str] = []
    for program, status in list(programs.items())[:_MAX_PROGRAMS]:
        code = _clean(program, 10)
        if code is None or status is None:
            continue
        if status.startswith("задолжителен"):
            mandatory.append(code)
        elif status.startswith("изборен"):
            elective.append(code)
    return _present(mandatory=mandatory or None, elective=elective or None)


def _teachers(teaching: list[_Teacher], role: str) -> list[str] | None:
    names = {
        name: None
        for teacher in teaching
        if teacher.role == role and (name := _clean(teacher.staff, 120))
    }
    return list(names)[:_MAX_TEACHERS] or None


def _credits(value: float | None) -> int | float | None:
    if value is None or not 0 < value <= 60:
        return None
    return int(value) if value.is_integer() else value


def _discord_channel(url: str | None) -> str | None:
    return url if url and _DISCORD_CHANNEL.match(url) else None


def _discord(channels: list[_DiscordChannel]) -> list[dict[str, object]] | None:
    """The course's channels on the server and the role that opens them."""
    found = [
        {"role": role, **links}
        for channel in channels[:_MAX_DISCORD_ROLES]
        if (role := _clean(channel.role, 40))
        and (
            links := _present(
                chat=_discord_channel(channel.chat),
                materials=_discord_channel(channel.materials),
            )
        )
    ]
    return found or None


def _course(text: str) -> Widget | None:
    course = _Course.model_validate_json(text)
    if course.error is not None:
        return None
    # The newest accreditation the course is still offered in.
    curricula = sorted(
        course.curricula,
        key=lambda item: (item.available, item.accreditation),
        reverse=True,
    )
    current = curricula[0] if curricula else None
    code = current.code if current else None
    semester = current.semester if current else None
    details = {
        **_present(
            accreditation=_clean(current.accreditation, 10) if current else None,
            code=code if code and _COURSE_CODE.match(code) else None,
            semester=semester if semester and 1 <= semester <= 10 else None,
            credits=_credits(current.credits) if current else None,
            prerequisites=_clean(current.prerequisites, 300) if current else None,
            professors=_teachers(course.teaching, "professor"),
            assistants=_teachers(course.teaching, "assistant"),
            discord=_discord(course.discord),
        ),
        **(_programs(current.programs) if current else {}),
    }
    # Without curricula or teaching the card would repeat only the name.
    if not details:
        return None
    return {
        "type": "course",
        "name": " ".join(course.name.split()),
        **_present(
            nameEn=_clean(course.name_en, 160),
            abbreviation=_clean(course.abbreviation, 20),
        ),
        **details,
    }


def _course_topics(text: str, tool_input: object) -> Widget | None:
    code = tool_input.get("code") if isinstance(tool_input, dict) else None
    if not isinstance(code, str) or not _COURSE_CODE.match(code):
        return None
    weeks = {
        topic.week: _present(
            week=topic.week,
            lecture=_clean(topic.lecture, 200),
            exercise=_clean(topic.exercise, 200),
        )
        for topic in _WEEKLY_TOPICS.validate_json(text)
    }
    shown = [
        week
        for _, week in sorted(weeks.items())
        if "lecture" in week or "exercise" in week
    ][:_MAX_WEEKS]
    return {"type": "courseTopics", "code": code, "weeks": shown} if shown else None


def build_widget(name: str, tool_input: object, output: object) -> Widget | None:
    """The card for a successful tool result, or None for tools without one."""
    if name not in _WIDGET_TOOLS:
        return None
    text = _output_text(output)
    try:
        match name:
            case "schedule":
                return _timetable(text)
            case "get_staff":
                return _staff(text)
            case "get_professor_consultations" | "search_staff_details_by_name":
                return _staff_consultations(
                    text,
                    detailed=name == "search_staff_details_by_name",
                )
            case "get_room_data":
                return _rooms(text)
            case "get_academic_calendar":
                return _semesters(text)
            case "get_course":
                return _course(text)
            case "get_course_weekly_topics":
                return _course_topics(text, tool_input)
            case _:
                return _announcements(
                    text,
                    tool_input,
                    single=name == "get_announcement",
                )
    # ValidationError is a ValueError; a bad value must never break the answer.
    except ValueError:
        return None


_WIDGET_TOOLS: Final = frozenset(
    {
        "search_announcements",
        "get_announcement",
        "schedule",
        "get_staff",
        "get_professor_consultations",
        "search_staff_details_by_name",
        "get_room_data",
        "get_academic_calendar",
        "get_course",
        "get_course_weekly_topics",
    },
)
