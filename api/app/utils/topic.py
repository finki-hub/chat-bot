"""Residency-safe coarse topic labelling for chat queries (keyword match; label only)."""

import re
from collections.abc import Iterable, Sequence
from typing import Literal
from unicodedata import combining, name, normalize

from app.llms.query_normalization import romanized_macedonian_variant
from app.utils.language import (
    ENGLISH_WORDS,
    MACEDONIAN_WORDS,
    SiteLanguage,
    albanian_or_turkish,
    refused_languages,
    without_requests,
)

type QueryScript = Literal["latin", "cyrillic", "mixed", "other"]

OTHER_TOPIC = "other"

_TOPIC_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "thesis_diploma",
        (
            "дипломск",
            "дипломир",
            "ментор",
            "магистер",
            "магистр",
            "завршна работа",
            "завршната работа",
            "докторск",
            "thesis",
            "diploma",
            "mentor",
        ),
    ),
    (
        "exams_grades",
        (
            "испит",
            "колоквиум",
            "оцен",
            "обврск",
            "полож",
            "полага",
            "падна",
            "препиш",
            "пријав",
            "рокови",
            "сесиј",
            "поправ",
            "exam",
            "grades",
            "my grade",
            "what grade",
            "colloqui",
            "midterm",
            "retake",
            "resit",
        ),
    ),
    (
        "schedule_timetable",
        (
            "распоред",
            "термин",
            "предавањ",
            "вежб",
            "часови",
            "сала",
            "schedule",
            "timetable",
            "lecture",
        ),
    ),
    (
        "admissions_enrollment",
        (
            "упис",
            "запиш",
            "конкурс",
            "бруцош",
            "прв циклус",
            "втор циклус",
            "enrol",
            "admiss",
            "applic",
            "freshman",
        ),
    ),
    (
        "fees_payments",
        (
            "уплат",
            "плаќ",
            "наплаќ",
            "школарин",
            "партиципациј",
            "стипенди",
            "цена",
            "чини",
            "кошта",
            "денар",
            "fee",
            "payment",
            "tuition",
            "scholarship",
            "refund",
        ),
    ),
    (
        "technical_account",
        (
            "лозинк",
            "најав",
            "логира",
            "eduroam",
            "профил",
            "налог",
            "платформ",
            "пристап",
            "courses.finki",
            "iknow",
            "moodle",
            "portal",
            "login",
            "log in",
            "password",
            "account",
        ),
    ),
    (
        "courses_syllabus",
        (
            "предмет",
            "силабус",
            "програм",
            "кредит",
            "ектс",
            "изборн",
            "изборен",
            "смер",
            "course",
            "subject",
            "syllabus",
            "curricul",
            "ects",
            "elective",
        ),
    ),
    (
        "administration_documents",
        (
            "документ",
            "потврд",
            "уверение",
            "барањ",
            "индекс",
            "index",
            "легитимаци",
            "книшк",
            "студентско книж",
            "студентското книж",
            "студентски прашањ",
            "архив",
            "печат",
            "молб",
            "document",
            "certificate",
            "transcript",
            "stamp",
        ),
    ),
    (
        "professors_contacts",
        (
            "професор",
            "асистент",
            "кабинет",
            "контакт",
            "мејл",
            "е-пошт",
            "professor",
            "assistant",
            "office hour",
            "contact",
            "email",
            "e-mail",
        ),
    ),
    (
        "study_status",
        (
            "мирува",
            "пауз",
            "префрл",
            "премин",
            "трансфер",
            "испиша",
            "вонредн",
            "редовен студент",
            "продолжам со студии",
            "transfer",
            "part-time stud",
            "drop out",
        ),
    ),
    (
        "jobs_internships",
        (
            "пракс",
            "вработ",
            "работно искуство",
            "компани",
            "internship",
            "job",
            "career",
            "compan",
        ),
    ),
    (
        "student_life",
        (
            "студентски дом",
            "студентскиот дом",
            "еразмус",
            "размена",
            "оброк",
            "исхрана",
            "јсп",
            "erasmus",
            "exchange",
            "dormitor",
        ),
    ),
    (
        "rules_governance",
        (
            "статут",
            "закон",
            "правилник",
            "дисциплинск",
            "жалб",
            "сенат",
            "ректор",
            "декан ",
            "деканот",
            "продекан",
            "наставно-научн",
            "студентско собрание",
            "студентското собрание",
            "студентски парламент",
            "студентскиот парламент",
            "мандат",
            "statute",
            "disciplin",
        ),
    ),
    (
        "offices_locations",
        (
            "служб",
            "деканат",
            "библиотек",
            "лаборатори",
            "компјутерски центар",
            "компјутерскиот центар",
            "адреса",
            "телефон",
            "работно време",
            "работното време",
            "до колку работи",
            "во колку работи",
            "каде е",
            "каде се",
            "library",
            "address",
            "located",
            "opening hours",
            "working hours",
        ),
    ),
)

_CYRILLIC_TO_LATIN = str.maketrans(
    {
        "а": "a",
        "б": "b",
        "в": "v",
        "г": "g",
        "д": "d",
        "е": "e",
        "ж": "z",
        "з": "z",
        "ѕ": "z",
        "и": "i",
        "ј": "j",
        "к": "k",
        "л": "l",
        "љ": "l",
        "м": "m",
        "н": "n",
        "њ": "n",
        "о": "o",
        "п": "p",
        "р": "r",
        "с": "s",
        "т": "t",
        "у": "u",
        "ф": "f",
        "х": "h",
        "ц": "c",
        "ч": "c",
        "џ": "z",
        "ш": "s",
    },
)
_DIGRAPH_RE = re.compile(r"(?<=[zsc])h|(?<=[kgln])j|d(?=z)")


def _fold(text: str) -> str:
    """Bring Cyrillic and the usual Latin spellings of it ("služba", "sluzhba",
    "sluzba") to one form."""
    decomposed = normalize("NFKD", text.casefold())
    letters = "".join(character for character in decomposed if not combining(character))
    return _DIGRAPH_RE.sub("", letters.translate(_CYRILLIC_TO_LATIN))


# Keywords match from the start of a word: "чини" is not in "начини".
_TOPIC_PATTERNS = tuple(
    (topic, re.compile(rf"\b(?:{'|'.join(re.escape(_fold(k)) for k in keywords)})"))
    for topic, keywords in _TOPIC_KEYWORDS
)


def classify_topic(query: str, earlier_questions: Iterable[str] = ()) -> str:
    """Topic of ``query``; a follow-up without one takes it from the latest earlier
    question that has one."""
    for question in (query, *reversed(tuple(earlier_questions))):
        text = _fold(question)
        for topic, pattern in _TOPIC_PATTERNS:
            if pattern.search(text):
                return topic
    return OTHER_TOPIC


def classify_language(query: str) -> str:
    """Coarse language label of ``query``: "mk", "en", "sq", "tr" or "other".

    Macedonian in Latin letters counts as "mk"."""
    cyrillic = sum("Ѐ" <= ch <= "ӿ" for ch in query)
    latin = sum(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in query)
    if cyrillic == 0 and latin == 0:
        return "other"
    if language := albanian_or_turkish(query):
        return language
    if cyrillic >= latin or romanized_macedonian_variant(query) is not None:
        return "mk"
    return "en"


_LATIN_WORD_RE = re.compile(r"[a-z]+")


def may_be_english(query: str) -> bool:
    """Whether ``query`` may be English, even with Macedonian names in it."""
    if albanian_or_turkish(query):
        return False
    words = _LATIN_WORD_RE.findall(query.casefold())
    return not ENGLISH_WORDS.isdisjoint(words) or classify_language(query) == "en"


def language_is_unclear(query: str) -> bool:
    """Whether ``query`` has no words that tell its language, as in "315?" or "MIS".

    A single word can be shared: "po" is also Albanian for "yes"."""
    lowered = query.casefold()
    language = classify_language(lowered)
    if language == "other":
        return True
    plain = "".join(ch for ch in normalize("NFKD", lowered) if not combining(ch))
    words = _LATIN_WORD_RE.findall(plain)
    if language == "mk":
        return (
            len(words) == 1
            and classify_script(query) == "latin"
            and MACEDONIAN_WORDS.isdisjoint(words)
        )
    return language == "en" and ENGLISH_WORDS.isdisjoint(words)


def conversation_language(earlier_questions: Sequence[str]) -> SiteLanguage | None:
    """The language of the latest earlier question that tells it, unless refused."""
    weak: SiteLanguage | None = None
    found: SiteLanguage | None = None
    for question in reversed(earlier_questions):
        # "Don't answer in English" is not a question in English.
        text = without_requests(question)
        if language_is_unclear(text):
            continue
        if language := albanian_or_turkish(text, margin=2):
            found = language
            break
        if language := albanian_or_turkish(text):
            # "Kim?" alone is likely a name.
            if len(text.split()) > 1:
                weak = weak or language
            continue
        found = "mk" if classify_language(text) == "mk" else "en"
        break
    # A single word of Albanian or Turkish counts only after English: otherwise it may
    # be a name or a typo.
    if found == "en" and weak:
        found = weak
    return None if found in refused_languages(earlier_questions) else found


def classify_script(query: str) -> QueryScript:
    has_cyrillic = False
    has_latin = False
    for character in query:
        character_name = name(character, "")
        has_cyrillic = has_cyrillic or "CYRILLIC" in character_name
        has_latin = has_latin or "LATIN" in character_name
        if has_cyrillic and has_latin:
            return "mixed"
    if has_cyrillic:
        return "cyrillic"
    if has_latin:
        return "latin"
    return "other"
