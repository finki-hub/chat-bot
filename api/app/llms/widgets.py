"""Cards the web chat draws next to an answer, built from known tool results.

Only fields that were checked here reach the client, never the raw tool output.
"""

import re
from typing import Final
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, ValidationError

_MAX_OUTPUT_CHARS: Final = 200_000
_MAX_ANNOUNCEMENTS: Final = 5
_MAX_EXCERPT_CHARS: Final = 240
_MAX_TIMETABLE_ENTRIES: Final = 40
_BOARDS: Final = frozenset({"огласи", "настани", "работа и пракса"})
_DAYS: Final = frozenset(
    {"Понеделник", "Вторник", "Среда", "Четврток", "Петок", "Сабота", "Недела"},
)
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
# The timetable label ends with its period, e.g. "(10/10/2026 - 15/1/2027)".
_PERIOD = re.compile(
    r"\((\d{1,2})/(\d{1,2})/(\d{4})\s*-\s*(\d{1,2})/(\d{1,2})/(\d{4})\)",
)

type Widget = dict[str, object]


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
    collapsed = " ".join(visible.split()).strip("…. ")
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
            if item.published and _DATE.match(item.published)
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


def build_widget(name: str, tool_input: object, output: object) -> Widget | None:
    """The card for a successful tool result, or None for tools without one."""
    if name not in ("search_announcements", "get_announcement", "schedule"):
        return None
    text = _output_text(output)
    try:
        if name == "schedule":
            return _timetable(text)
        return _announcements(
            text,
            tool_input,
            single=name == "get_announcement",
        )
    except ValidationError:
        return None
