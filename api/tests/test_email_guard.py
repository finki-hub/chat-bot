import pytest

from app.llms.email_guard import EmailGuard

_KNOWN = (
    "Контакт: ana.petrovska@finki.ukim.mk, fss@finki.ukim.mk, "
    "studentski@finki.ukim.mk, st.pravobranitel@ukim.edu.mk."
)


def _answer(text: str, size: int, known: str = _KNOWN) -> str:
    guard = EmailGuard()
    guard.learn(known)
    parts = [guard.feed(text[i : i + size]) for i in range(0, len(text), size)]
    return "".join([*parts, guard.flush()])


@pytest.mark.parametrize("size", [1, 3, 7, 1000])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Пиши на **ana.petrovska@finki.ukim.mk** [1].",
            "Пиши на **ana.petrovska@finki.ukim.mk** [1].",
        ),
        ("Ana.Petrovska@finki.ukim.mk", "Ana.Petrovska@finki.ukim.mk"),
        ("на ana.petroska@finki.ukim.mk.", "на ana.petrovska@finki.ukim.mk."),
        (
            "[ana.petrovka@finki.ukim.mk](mailto:ana.petrovka@finki.ukim.mk), да",
            "[ana.petrovska@finki.ukim.mk](mailto:ana.petrovska@finki.ukim.mk), да",
        ),
        ("Мејл: **uverenija@finki.ukim.mk**.", "Мејл: ."),
        ("**Мејл:**uverenija@finki.ukim.mk б", "**Мејл:** б"),
        ("Мејл (**fst@finki.ukim.mk**), б", "Мејл (), б"),
        ("Мејл: `library@ukim.edu.mk`, тел.", "Мејл: , тел."),
        (
            "а [x.y@finki.ukim.mk](mailto:x.y@finki.ukim.mk) б",
            "а  б",
        ),
        ("[Пиши им](mailto:nema@finki.ukim.mk?subject=a) б", "Пиши им б"),
        ("fst@finki.ukim.mk", ""),
        ("на ana.petrova@finki.ukim.mk", "на "),
        ("на _fss@finki.ukim.mk_.", "на _fss@finki.ukim.mk_."),
        ("на _ana.petroska@finki.ukim.mk_", "на _ana.petrovska@finki.ukim.mk_"),
        ("на *fst@finki.ukim.mk* или __fst@finki.ukim.mk__.", "на  или ."),
        (
            "me@gmail.com и a.b@students.finki.ukim.mk",
            "me@gmail.com и a.b@students.finki.ukim.mk",
        ),
        (
            "Види [распоред](https://finki.ukim.mk/a_b) и [2][3] **важно** (да) `x`",
            "Види [распоред](https://finki.ukim.mk/a_b) и [2][3] **важно** (да) `x`",
        ),
    ],
)
def test_answer_keeps_only_known_addresses(text: str, expected: str, size: int) -> None:
    assert _answer(text, size) == expected


def test_address_close_to_two_known_ones_is_left_out() -> None:
    known = "ana.petrova@finki.ukim.mk ana.petrove@finki.ukim.mk"
    assert _answer("ana.petrovi@finki.ukim.mk", 4, known) == ""


def test_ordinary_text_is_not_held_back() -> None:
    guard = EmailGuard()
    assert guard.feed("Испитот е ") == "Испитот е "
    assert guard.feed("во јануари") == "во јануари"
