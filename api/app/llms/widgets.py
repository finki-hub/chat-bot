"""Cards the web chat draws next to an answer, built from known tool results.

Only fields that were checked here reach the client, never the raw tool output.
"""

import json
import re
from collections.abc import Callable, Mapping
from datetime import date, datetime
from typing import Final
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.data.courses import course_key, get_english_course_names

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
_MAX_DAYS_OFF: Final = 40
_MAX_CONSULTATIONS: Final = 10
_MEETING_HOSTS: Final = frozenset(
    {"teams.microsoft.com", "teams.live.com", "meet.google.com", "zoom.us"},
)
_MEETING_HOST_SUFFIXES: Final = (".finki.ukim.mk", ".zoom.us")
_MAX_LINK_CHARS: Final = 1_000
_MAX_ROOMS: Final = 10
_MAX_PAYMENTS: Final = 20
_MAX_VARIANTS: Final = 12
_PAYMENT_PAGE: Final = re.compile(r"https://payments\.finki-hub\.com/[a-z0-9-]+/")
_PAYMENT_CHOICE: Final = re.compile(
    r"https://payments\.finki-hub\.com/[a-z0-9-]+/\?choice=[a-z0-9-]+"
)
_MAX_EXAM_SESSIONS: Final = 8
_MAX_EXAMS: Final = 30
_MAX_BUILDINGS: Final = 6
_MAX_EXAM_COURSES: Final = 8
_EXAM_SCHEDULE: Final = re.compile(
    r"https://data\.finki-hub\.com/exam-sessions/[a-z0-9-]+",
)
_DIGITS_CODE: Final = re.compile(r"^[0-9A-Z]{2,8}$")
_BOARDS: Final = frozenset({"огласи", "настани", "работа и пракса"})
_DAYS: Final = frozenset(
    {"Понеделник", "Вторник", "Среда", "Четврток", "Петок", "Сабота", "Недела"},
)
_DATE_SHAPE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EMAIL = re.compile(r"^[a-z0-9._-]+@finki\.ukim\.mk$")
# Course codes look like "F23L3W024".
_COURSE_CODE = re.compile(r"^[A-Z0-9]{4,16}$")
# A channel on the FINKI Hub Discord server, as get_course links it.
_DISCORD_CHANNEL = re.compile(
    r"^https://discord\.com/channels/810997107376914444/[0-9]{17,20}$",
)
_MAX_DISCORD_ROLES: Final = 3
_RECORDINGS_PAGE = re.compile(
    r"^https://recordings\.finki-hub\.com/courses/[a-z0-9/-]+$"
)
_MAX_PROGRAMS: Final = 16
_MAX_TEACHERS: Final = 8
# A person's or room's page on the timetables site, as the MCP links it.
_TIMETABLE_PAGE = re.compile(
    r"https://timetables\.finki-hub\.com/\?view=(teacher|classroom)&entity=[A-Za-z0-9_%.~-]+",
)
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


class _EntryGroup(BaseModel):
    name: str


_LESSON_KINDS: Final = {
    "предавање": "п",
    "аудиториски вежби": "ав",
    "лабораториски вежби": "лаб",
}


class _ListedEntry(BaseModel):
    """A term from list_timetable_entries, which has no period."""

    course: str = Field(min_length=1)
    professors: list[str] = Field(default_factory=list)
    groups: list[_EntryGroup] = Field(default_factory=list)
    room: str | None = None
    day: str
    start_time: str
    end_time: str
    lesson_types: list[str] | None = None


class _Timetable(BaseModel):
    timetable: str | None = None
    # When the classes really end, and the coming days they are not held on.
    classes_until: str | None = None
    days_without_classes: list[str] | None = None
    entries: list[_TimetableEntry] = Field(default_factory=list)


class _PlannedTimetable(_Timetable):
    # The best plan first.
    plans: list[_Timetable] = Field(default_factory=list)


class _Staff(BaseModel):
    title: str | None = None
    position: str | None = None
    email: str | None = None
    cabinet: str | None = None
    consultations: str | None = None
    profile: str | None = None
    photo: str | None = None


class _ConsultationSlot(BaseModel):
    date: str
    day: str | None = None
    start: str
    end: str
    location: str | None = None
    link: str | None = None


class _StaffConsultations(BaseModel):
    slots: list[_ConsultationSlot] = Field(default_factory=list)
    # Set only when the page was unavailable and these are the last slots read.
    updated_at: str | None = None


class _StaffMember(BaseModel):
    name: str = Field(min_length=1)
    staff: _Staff
    institute: str | None = None
    consultations: _StaffConsultations | None = None
    timetable_url: str | None = None
    # The latest main timetable and the person's classes in it, with `schedule`.
    timetable: object = None
    classes_until: str | None = None
    days_without_classes: list[str] | None = None
    # Checked apart, so a bad schedule never drops the contact card.
    schedule: object = None


class _Room(BaseModel):
    name: str = Field(min_length=1)
    type: str | None = None
    location: str | None = None
    description: str | None = None
    floor: str | None = None
    capacity: str | None = None
    mrbs: str | None = None
    timetable_url: str | None = None


class _Rooms(BaseModel):
    rooms: list[_Room] = Field(default_factory=list)


class _PaymentVariant(BaseModel):
    label: str = Field(min_length=1)
    amount: float | None = None
    url: str | None = None


class _CreditPrice(BaseModel):
    label: str = Field(min_length=1)
    price: float
    url: str


class _Payment(BaseModel):
    title: str = Field(min_length=1)
    group: str | None = None
    amount: float | None = None
    amount_note: str | None = None
    per_item: str | None = None
    variants: list[_PaymentVariant] = Field(default_factory=list)
    credit_options: list[_CreditPrice] = Field(default_factory=list)
    when: str | None = None
    budget_account: str | None = None
    revenue_code: str
    programme: str
    purpose_code: str | None = None
    url: str


class _PaymentList(BaseModel):
    payee: str = Field(min_length=1)
    purpose_code: str | None = None
    # Checked one by one, so one bad fee does not drop the others.
    payments: list[object] = Field(default_factory=list)


class _ComingSession(BaseModel):
    session: str
    starts: str
    ends: str
    download_url: str | None = None


class _CalendarEvent(BaseModel):
    session: str | None = None
    starts: str
    ends: str
    status: str
    schedule_url: str | None = None


class _Calendar(BaseModel):
    events: list[_CalendarEvent] = Field(default_factory=list)


class _ExamRoom(BaseModel):
    location: str | None = None


class _Exam(BaseModel):
    session: str
    title: str
    courses: list[str] | None = None
    date: str | None = None
    starts: str | None = None
    ends: str | None = None
    rooms: str | None = None
    matched_rooms: list[_ExamRoom] | None = None
    program_status: str | None = None


class _Exams(BaseModel):
    course: str | None = None
    items: list[_Exam] = Field(default_factory=list)


class _ExamSessions(BaseModel):
    coming: list[_ComingSession] = Field(default_factory=list)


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


class _RecordingGroup(BaseModel):
    recordings: int = 0


class _Recordings(BaseModel):
    available: bool = False
    url: str | None = None
    groups: list[_RecordingGroup] = Field(default_factory=list)


class _Course(BaseModel):
    name: str = Field(min_length=1)
    name_en: str | None = None
    abbreviation: str | None = None
    # An ambiguous name returns suggestions and an error instead of a course.
    error: str | None = None
    curricula: list[_Curriculum] = Field(default_factory=list)
    teaching: list[_Teacher] = Field(default_factory=list)
    discord: list[_DiscordChannel] = Field(default_factory=list)
    recordings: _Recordings | None = None

    @field_validator("recordings", mode="wrap")
    @classmethod
    def _optional_recordings(
        cls, value: object, handler: Callable[[object], object]
    ) -> object:
        # A malformed recordings part drops only the link, not the whole card.
        try:
            return handler(value)
        except ValidationError:
            return None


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


def _class_days(timetable: _Timetable) -> dict[str, object]:
    """The period the classes repeat in, and the days in it they are not held on."""
    period: dict[str, object] = {**_period(timetable.timetable)}
    if not period:
        return period
    until = timetable.classes_until
    if until and _is_date(until):
        period["end"] = until
    off = [day for day in timetable.days_without_classes or [] if _is_date(day)]
    return {**period, "daysOff": off[:_MAX_DAYS_OFF]} if off else period


def _listed_entries(text: str) -> _Timetable:
    """list_timetable_entries gives a list, as one array or one object per block."""
    decoder = json.JSONDecoder()
    values: list[object] = []
    position = 0
    while (position := len(text) - len(text[position:].lstrip())) < len(text):
        try:
            value, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            # Output cut at _MAX_OUTPUT_CHARS keeps what parsed before the cut.
            break
        values.extend(value if isinstance(value, list) else [value])
    entries: list[_ListedEntry] = []
    for value in values:
        try:
            entries.append(_ListedEntry.model_validate(value))
        except ValidationError:
            continue
    return _Timetable(
        entries=[
            _TimetableEntry(
                course=entry.course,
                day=entry.day,
                starts=entry.start_time,
                ends=entry.end_time,
                room=entry.room,
                staff=entry.professors,
                groups=", ".join(group.name for group in entry.groups) or None,
                kind="/".join(
                    _LESSON_KINDS.get(kind, kind) for kind in entry.lesson_types or []
                )
                or None,
            )
            for entry in entries
        ],
    )


def _timetable(text: str, *, listed: bool = False) -> Widget | None:
    timetable = (
        _listed_entries(text) if listed else _Timetable.model_validate_json(text)
    )
    return _timetable_card(timetable)


def _planned_timetable(text: str) -> Widget | None:
    """The week of the best plan; the answer tells the others."""
    planned = _PlannedTimetable.model_validate_json(text)
    if not planned.plans:
        return None
    return _timetable_card(
        planned.model_copy(update={"entries": planned.plans[0].entries}),
    )


def _staff_timetable(member: _StaffMember) -> Widget | None:
    """The person's week, from a get_staff asked with its schedule."""
    if not isinstance(member.schedule, list):
        return None
    entries: list[_TimetableEntry] = []
    for value in member.schedule:
        try:
            entries.append(_TimetableEntry.model_validate(value))
        except ValueError:
            continue
    label = member.timetable if isinstance(member.timetable, str) else None
    return _timetable_card(
        _Timetable(
            timetable=label,
            classes_until=member.classes_until,
            days_without_classes=member.days_without_classes,
            entries=entries,
        ),
    )


def _timetable_card(timetable: _Timetable) -> Widget | None:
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
    return {"type": "timetable", **_class_days(timetable), "entries": entries}


def _clean(value: str | None, limit: int) -> str | None:
    collapsed = " ".join((value or "").split())[:limit]
    return collapsed or None


def _link(url: str | None) -> str | None:
    return url if url and _finki_url(url) else None


def _meeting_link(url: str | None) -> str | None:
    """An online consultation's link, only on FINKI or a known meeting service."""
    if not url:
        return None
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    known = host in _MEETING_HOSTS or any(
        host.endswith(suffix) for suffix in _MEETING_HOST_SUFFIXES
    )
    return url if parts.scheme == "https" and known else None


def _timetable_page(url: str | None) -> str | None:
    return url if url and _TIMETABLE_PAGE.fullmatch(url) else None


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


def _staff(text: str) -> list[Widget]:
    member = _StaffMember.model_validate_json(text)
    cards = [_contact(member)]
    # Asked with its consultations, the person also gets the slots card; the
    # clients join the two by name.
    if member.consultations is not None:
        slots = _consultations(
            _clean(member.name, 120),
            member.consultations.slots,
            member.consultations.updated_at,
        )
        if slots is not None:
            cards.append(slots)
    timetable = _staff_timetable(member)
    if timetable is not None:
        cards.append(timetable)
    return cards


def _contact(member: _StaffMember) -> Widget:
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
            timetable=_timetable_page(member.timetable_url),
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


def _slot(item: _ConsultationSlot) -> dict[str, object] | None:
    day = (item.day or "").strip().capitalize()
    if (
        not _is_date(item.date)
        or day not in _DAYS
        or not _TIME.match(item.start)
        or not _TIME.match(item.end)
        or item.start >= item.end
    ):
        return None
    link = _meeting_link(item.link)
    return {
        "date": item.date,
        "day": day,
        "starts": item.start,
        "ends": item.end,
        **_present(
            place=_place(item.location),
            link=link if link and len(link) <= _MAX_LINK_CHARS else None,
        ),
    }


def _consultations(
    name: str | None,
    items: list[_ConsultationSlot],
    updated_at: str | None = None,
) -> Widget | None:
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
        **_present(updatedAt=_read_at(updated_at)),
    }


def _read_at(value: str | None) -> str | None:
    """When stale slots were read, as an ISO time with its offset."""
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment.isoformat(timespec="minutes") if moment.tzinfo else None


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
                timetable=_timetable_page(room.timetable_url),
            ),
        }
        for room in _Rooms.model_validate_json(text).rooms[:_MAX_ROOMS]
        if (name := _clean(room.name, 40)) is not None
    ]
    return {"type": "rooms", "rooms": rooms} if rooms else None


def _amount(value: float | None) -> int | float | None:
    if value is None or not 0 < value < 1_000_000:
        return None
    return int(value) if float(value).is_integer() else round(value, 2)


def _code(value: str | None) -> str | None:
    return value if value and _DIGITS_CODE.fullmatch(value) else None


def _payment(payment: _Payment, purpose_code: str | None) -> dict[str, object] | None:
    title = _clean(payment.title, 80)
    revenue_code = _code(payment.revenue_code)
    if (
        title is None
        or revenue_code is None
        or not _PAYMENT_PAGE.fullmatch(payment.url)
    ):
        return None
    variants = [
        {
            "label": label,
            **_present(
                amount=_amount(variant.amount),
                url=variant.url
                if variant.url and _PAYMENT_CHOICE.fullmatch(variant.url)
                else None,
            ),
        }
        for variant in payment.variants[:_MAX_VARIANTS]
        if (label := _clean(variant.label, 60)) is not None
    ]
    credit_prices = [
        {"label": label, "price": price, "url": option.url}
        for option in payment.credit_options[:_MAX_VARIANTS]
        if (label := _clean(option.label, 60)) is not None
        and (price := _amount(option.price)) is not None
        and _PAYMENT_CHOICE.fullmatch(option.url)
    ]
    return {
        "title": title,
        "revenueCode": revenue_code,
        "url": payment.url,
        **_present(
            group=_clean(payment.group, 60),
            amount=_amount(payment.amount),
            amountNote=_clean(payment.amount_note, 200),
            perItem=_clean(payment.per_item, 80),
            variants=variants or None,
            creditPrices=credit_prices or None,
            when=_clean(payment.when, 60),
            account=_clean(payment.budget_account, 80),
            programme=_code(payment.programme),
            # A fee's own code ("без шифра" too) replaces the usual one.
            purposeCode=_clean(payment.purpose_code, 20) or _clean(purpose_code, 20),
        ),
    }


def _payments(text: str) -> Widget | None:
    listing = _PaymentList.model_validate_json(text)
    payee = _clean(listing.payee, 120)
    items = []
    for value in listing.payments[:_MAX_PAYMENTS]:
        try:
            payment = _Payment.model_validate(value)
        except ValidationError:
            continue
        if (item := _payment(payment, listing.purpose_code)) is not None:
            items.append(item)
    if payee is None or not items:
        return None
    return {"type": "payments", "payee": payee, "items": items}


def _calendar_sessions(text: str) -> Widget | None:
    """The academic calendar's current and coming exam sessions."""
    return _exam_sessions(
        [
            _ComingSession(
                session=event.session,
                starts=event.starts,
                ends=event.ends,
                download_url=event.schedule_url,
            )
            for event in _Calendar.model_validate_json(text).events
            if event.session and event.status != "past"
        ],
    )


def _exam_sessions(coming: list[_ComingSession]) -> Widget | None:
    """The current and coming exam sessions, with their published schedules."""
    items = [
        _present(
            session=name,
            starts=item.starts,
            ends=item.ends,
            url=item.download_url
            if item.download_url and _EXAM_SCHEDULE.fullmatch(item.download_url)
            else None,
        )
        for item in coming[:_MAX_EXAM_SESSIONS]
        if (name := _clean(item.session, 60))
        and _is_date(item.starts)
        and _is_date(item.ends)
        and item.starts <= item.ends
    ]
    return {"type": "examSessions", "items": items} if items else None


def _today() -> date:
    return datetime.now(ZoneInfo("Europe/Skopje")).date()


def _exam_time(value: str | None) -> str | None:
    return value if value and _TIME.match(value) else None


def _exam(exam: _Exam) -> dict[str, object] | None:
    title = _clean(exam.title, 120)
    session = _clean(exam.session, 60)
    if title is None or session is None or not exam.date or not _is_date(exam.date):
        return None
    starts = _exam_time(exam.starts)
    ends = _exam_time(exam.ends)
    buildings = {
        name: None
        for room in exam.matched_rooms or []
        if (name := _clean(room.location, 40))
    }
    # Schedules write "Калкулус/ Математика 1" or "Дискретна математика (КИ)",
    # so the clients also look for the names of the courses.
    courses = [
        name
        for course in (exam.courses or [])[:_MAX_EXAM_COURSES]
        if (name := _clean(course, 120)) and name != title
    ]
    return {
        "title": title,
        "session": session,
        "date": exam.date,
        **_present(
            courses=courses or None,
            starts=starts,
            ends=ends if starts and ends and starts < ends else None,
            rooms=_clean(exam.rooms, 200),
            # Only a lookup for a program knows which of its courses are mandatory.
            mandatory=exam.program_status.startswith("задолж")
            if exam.program_status
            else None,
            buildings=list(buildings)[:_MAX_BUILDINGS] or None,
        ),
    }


def _exams(text: str) -> Widget | None:
    """The exams still to come; a past one needs no countdown or calendar."""
    page = _Exams.model_validate_json(text)
    today = _today().isoformat()
    items = [
        item
        for exam in page.items
        if (item := _exam(exam)) is not None and str(item["date"]) >= today
    ][:_MAX_EXAMS]
    if not items:
        return None
    return {
        "type": "exams",
        **_present(course=_clean(page.course, 120)),
        "items": items,
    }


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


def _recordings(recordings: _Recordings | None) -> dict[str, object] | None:
    """The course's page on the recordings site and how many recordings it has."""
    if (
        recordings is None
        or not recordings.available
        or not recordings.url
        or not _RECORDINGS_PAGE.fullmatch(recordings.url)
    ):
        return None
    count = sum(max(group.recordings, 0) for group in recordings.groups)
    return {"url": recordings.url, **_present(count=count or None)}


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
            recordings=_recordings(course.recordings),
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


def _entry_with_english(
    entry: dict[str, object], names: Mapping[str, str]
) -> dict[str, object]:
    english = names.get(course_key(str(entry["course"])))
    return {**entry, "courseEn": english} if english else entry


def _exam_with_english(
    exam: dict[str, object], names: Mapping[str, str]
) -> dict[str, object]:
    """The names of all the exam's courses, or none when one is missing."""
    title = names.get(course_key(str(exam["title"])))
    courses = exam.get("courses")
    found = (
        [title]
        if title
        else [
            names.get(course_key(str(course)))
            for course in (courses if isinstance(courses, list) else [])
        ]
    )
    return {**exam, "coursesEn": found} if found and all(found) else exam


async def with_english_names(widgets: list[Widget]) -> list[Widget]:
    """The timetable and exam cards with their courses' English names added."""
    fields = {"timetable": "entries", "exams": "items"}
    if not any(widget["type"] in fields for widget in widgets):
        return widgets
    names = await get_english_course_names()
    add = {"timetable": _entry_with_english, "exams": _exam_with_english}
    return [
        {**widget, field: [add[kind](row, names) for row in rows]}
        if (field := fields.get(kind := str(widget["type"])))
        and isinstance(rows := widget[field], list)
        else widget
        for widget in widgets
    ]


def build_widgets(name: str, tool_input: object, output: object) -> list[Widget]:
    """The cards for a successful tool result, none for tools without one."""
    if name not in _WIDGET_TOOLS:
        return []
    text = _output_text(output)
    try:
        if name == "get_staff":
            return _staff(text)
        match name:
            case "schedule":
                card = _timetable(text)
            case "plan_timetable":
                card = _planned_timetable(text)
            case "list_timetable_entries":
                card = _timetable(text, listed=True)
            case "get_room_data":
                card = _rooms(text)
            case "get_course":
                card = _course(text)
            case "list_payments":
                card = _payments(text)
            case "list_exam_session_schedules":
                card = _exam_sessions(_ExamSessions.model_validate_json(text).coming)
            case "list_exams":
                card = _exams(text)
            case "academic_calendar":
                card = _calendar_sessions(text)
            case _:
                card = _announcements(
                    text,
                    tool_input,
                    single=name == "get_announcement",
                )
    # ValidationError is a ValueError; a bad value must never break the answer.
    except ValueError:
        return []
    return [] if card is None else [card]


_WIDGET_TOOLS: Final = frozenset(
    {
        "search_announcements",
        "get_announcement",
        "schedule",
        "plan_timetable",
        "list_timetable_entries",
        "get_staff",
        "get_room_data",
        "get_course",
        "list_payments",
        "list_exam_session_schedules",
        "list_exams",
        "academic_calendar",
    },
)
