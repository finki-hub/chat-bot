from datetime import datetime, timedelta
from typing import Final

_WEEKDAYS: Final = (
    "понеделник",
    "вторник",
    "среда",
    "четврток",
    "петок",
    "сабота",
    "недела",
)
_DAYS_AHEAD: Final = 7


def date_context(now: datetime) -> str:
    """Today and the coming week for the agent, which guesses weekdays wrong.

    The time lets it leave out consultation slots that already ended.
    """
    today, *coming = (
        f"{_WEEKDAYS[day.weekday()]} {day:%d.%m.%Y}"
        for day in (now.date() + timedelta(ahead) for ahead in range(_DAYS_AHEAD + 1))
    )
    return (
        f"Денешен датум: {today}. Моментално време: {now:%H:%M}. "
        f"Следни денови: {', '.join(coming)}."
    )
