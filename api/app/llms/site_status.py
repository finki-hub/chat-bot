import asyncio
import json
import logging
import re
from collections.abc import Mapping
from typing import Final
from urllib.parse import urlsplit

from app.llms import mcp
from app.utils.language import albanian_or_turkish

logger = logging.getLogger(__name__)

SERVICE_STATUS_TOOL: Final = "list_service_status"
_TIMEOUT_SECONDS: Final = 3
# Not after "@", so an e-mail address does not count as its site.
_HOST_RE: Final = re.compile(
    r"(?<![@\w.-])(?:[a-z0-9-]+\.)+[a-z]{2,}\b",
    re.IGNORECASE,
)
# Names that mean only the site. The others ("Молби", "Students") are also words.
_DISTINCT_NAMES: Final = ("iKnow", "BigBlueButton", "EduVPN", "MRBS")
_URL_RE: Final = re.compile(r"https?://\S+")
# The note at the end of an answer, as `_note` writes it.
_NOTE_RE: Final = re.compile(
    r"\n\n⚠️ \*\*[^\n]+(?:моментално не работ|down right now"
    r"|nuk pun(?:on|ojnë) për momentin|şu anda çalışmıyor)[^\n]*\Z",
)
_CYRILLIC_RE: Final = re.compile(r"[\u0400-\u04ff]")
_LATIN_RE: Final = re.compile(r"[a-z]", re.IGNORECASE)


def _text(output: object) -> str:
    if isinstance(output, list):
        return "".join(
            str(block.get("text", "")) if isinstance(block, dict) else str(block)
            for block in output
        )
    return str(output)


def _host(value: str) -> str:
    return value.lower().removeprefix("www.")


def _mentions(answer: str) -> tuple[set[str], set[str]]:
    hosts = {_host(match) for match in _HOST_RE.findall(answer)}
    names = {name for name in _DISTINCT_NAMES if name in answer}
    return hosts, names


def _down_names(answer: str, status: Mapping[str, object]) -> list[str]:
    hosts, names = _mentions(answer)
    down = status.get("down")
    found: list[str] = []
    for service in down if isinstance(down, list) else []:
        name = service["name"]
        host = _host(urlsplit(service.get("url") or "").hostname or "")
        if (host in hosts or name in names) and name not in found:
            found.append(name)
    return found


def _is_macedonian(answer: str) -> bool:
    text = _HOST_RE.sub("", _URL_RE.sub("", answer))
    return len(_CYRILLIC_RE.findall(text)) >= len(_LATIN_RE.findall(text))


def _joined(names: list[str], conjunction: str) -> str:
    bold = [f"**{name}**" for name in names]
    if len(bold) == 1:
        return bold[0]
    return f"{', '.join(bold[:-1])} {conjunction} {bold[-1]}"


def _note(answer: str, names: list[str], status: Mapping[str, object]) -> str:
    # "24.12.2026 12:39"; an answer is read on the day it is written.
    checked = str(status.get("checked_at") or "")
    url = status.get("url")
    if _is_macedonian(answer):
        verb = "не работи" if len(names) == 1 else "не работат"
        details = [f"проверено на {checked}"] if checked else []
        details += [f"[статус]({url})"] if url else []
        text = f"⚠️ {_joined(names, 'и')} моментално {verb}"
    elif (language := albanian_or_turkish(_URL_RE.sub("", answer))) == "sq":
        verb = "punon" if len(names) == 1 else "punojnë"
        details = [f"kontrolluar më {checked}"] if checked else []
        details += [f"[statusi]({url})"] if url else []
        text = f"⚠️ {_joined(names, 'dhe')} nuk {verb} për momentin"
    elif language == "tr":
        details = [f"kontrol: {checked}"] if checked else []
        details += [f"[durum]({url})"] if url else []
        text = f"⚠️ {_joined(names, 've')} şu anda çalışmıyor"
    else:
        verb = "is" if len(names) == 1 else "are"
        details = [f"checked {checked}"] if checked else []
        details += [f"[status]({url})"] if url else []
        text = f"⚠️ {_joined(names, 'and')} {verb} down right now"
    return f"{text} ({', '.join(details)})." if details else f"{text}."


def without_down_note(answer: str) -> str:
    """The answer as history, where an outage may long be over."""
    return _NOTE_RE.sub("", answer)


async def down_sites_note(answer: str) -> str | None:
    """A note naming the FINKI sites the answer mentions that do not answer now."""
    if not any(_mentions(answer)):
        return None
    tool = next(
        (tool for tool in mcp.mcp_tools or [] if tool.name == SERVICE_STATUS_TOOL),
        None,
    )
    if tool is None:
        return None
    try:
        async with asyncio.timeout(_TIMEOUT_SECONDS):
            output = await tool.ainvoke({})
        status = json.loads(_text(output))
        names = _down_names(answer, status)
        return _note(answer, names, status) if names else None
    # ruff: ignore[BLE001] -- the note is extra; the answer must finish without it
    except Exception as exc:
        logger.warning("The sites' status is unavailable: %s", type(exc).__name__)
        return None
