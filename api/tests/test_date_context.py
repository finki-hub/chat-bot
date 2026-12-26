from datetime import datetime

from app.utils.date_context import date_context


def test_the_context_names_the_weekdays_of_today_and_the_coming_week() -> None:
    context = date_context(datetime(2026, 12, 26, 17, 5))  # noqa: DTZ001

    assert context == (
        "Денешен датум: сабота 26.12.2026. Моментално време: 17:05. "
        "Следни денови: недела 27.12.2026, понеделник 28.12.2026, "
        "вторник 29.12.2026, среда 30.12.2026, четврток 31.12.2026, "
        "петок 01.01.2027, сабота 02.01.2027."
    )
