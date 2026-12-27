import logging
import time
from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

from app.utils.http_client import get_http_client
from app.utils.settings import Settings

logger = logging.getLogger(__name__)


class _CourseName(BaseModel):
    name: str
    name_en: str | None = None


class _DirectusCoursesResponse(BaseModel):
    data: list[_CourseName]


_COURSES_ADAPTER: Final = TypeAdapter(_DirectusCoursesResponse)
# An answer is waiting, and its cards do without the names.
_TIMEOUT_SECONDS: Final = 3.0
_CACHE_TTL_SECONDS: Final = 3600
_RETRY_SECONDS: Final = 60

settings = Settings()

# When to fetch again, and the names until then.
_cache: tuple[float, Mapping[str, str]] | None = None


def course_key(name: str) -> str:
    return " ".join(name.split()).casefold()


async def get_english_course_names() -> Mapping[str, str]:
    """The courses' English names by `course_key` of the Macedonian, best effort."""
    global _cache  # ruff: ignore[PLW0603] -- this function owns the process-local TTL cache

    now = time.monotonic()
    if _cache is not None and now < _cache[0]:
        return _cache[1]

    try:
        response = await get_http_client().get(
            f"{settings.DIRECTUS_COURSES_URL}?limit=-1&fields=name,name_en",
            timeout=_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        courses = _COURSES_ADAPTER.validate_json(response.content).data
    # RuntimeError: there is no client outside the running app.
    except httpx.HTTPError, ValidationError, RuntimeError:
        logger.warning("English course names are unavailable")
        names = _cache[1] if _cache is not None else {}
        _cache = (now + _RETRY_SECONDS, names)
        return names

    names = {
        course_key(course.name): " ".join(course.name_en.split())
        for course in courses
        if course.name_en and course.name_en.strip()
    }
    _cache = (now + _CACHE_TTL_SECONDS, names)
    return names
