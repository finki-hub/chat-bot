import re
from collections.abc import Iterable, Iterator
from typing import Final, Literal
from unicodedata import normalize

type LatinLanguage = Literal["sq", "tr"]
type SiteLanguage = Literal["en", "mk", "sq", "tr"]

LANGUAGE_NAMES: Final[dict[SiteLanguage, str]] = {
    "en": "English",
    "mk": "Macedonian",
    "sq": "Albanian",
    "tr": "Turkish",
}

# Common English words that Macedonian in Latin letters does not use ("do", "to", "me",
# "on" and "i" are left out for that reason).
ENGLISH_WORDS: Final = frozenset(
    {
        "the", "is", "are", "was", "does", "did", "can", "could", "should", "will",
        "would", "have", "has", "what", "when", "where", "which", "who", "why", "how",
        "my", "you", "your", "for", "of", "from", "with", "and", "or", "if", "about",
        "there", "this", "that", "many", "much", "please", "tell", "explain", "am", "an",
        "any", "at", "in", "need", "get", "take", "pass", "show", "give",
    },
)  # fmt: skip

# Words of Macedonian in Latin letters that Albanian and Turkish do not use, unlike "e",
# "ne", "se", "po", "ke", "na" and "da".
MACEDONIAN_WORDS: Final = frozenset(
    {
        "za", "od", "vo", "li", "ili", "kje", "ima", "nema", "kade", "koga", "kako",
        "zosto", "zoshto", "zasto", "sto", "shto", "sho", "koj", "koja", "koe", "koi",
        "kolku", "dali", "mozam", "mozhe", "moze", "treba", "sakam", "kaj", "ako",
        "samo", "sme", "ste", "gi",
    },
)  # fmt: skip

# Common words and word beginnings, without diacritics, as people often type them. None
# is also English or Macedonian in Latin letters, as "si", "te", "ve" and "mi" are.
_ALBANIAN_WORD: Final = re.compile(
    r"sa|ku|kur|kush|cil(?:a|at|in|et)|cfare|eshte|jane|kam|kemi|dhe|ose|nga|nuk"
    r"|nje|mund|duhet|ndonje|mundem|ndodhet|kushton|punon"
    r"|(?:provim|lend[ae]|regjistr|kolokuium|shkollim|diplomim|konsultim|pagua)\w*",
)
_TURKISH_WORD: Final = re.compile(
    r"bir|icin|kac|kadar|zaman|hangi|kim|nedir|nelerdir|miyim|degil|olarak|gerekiyor"
    r"|(?:nasil|nere(?:de|ye)|sinav|ders[il]|kayit|ucret|yariyil|donem|ogren[ci]"
    r"|mezun|calis|gorusme)\w*",
)
_ALBANIAN_LETTERS: Final = frozenset("ë")
_TURKISH_LETTERS: Final = frozenset("ışğ")
_PLAIN: Final = str.maketrans("ëçışğöü", "ecisgou")
_WORD_RE: Final = re.compile(r"[^\W\d_]+")

_LANGUAGE_WORDS: Final[dict[str, SiteLanguage]] = {
    **dict.fromkeys(("english", "anglisht", "ingilizce", "англиски", "angliski"), "en"),
    **dict.fromkeys(
        ("macedonian", "maqedonisht", "makedonca", "македонски", "makedonski"), "mk"
    ),
    **dict.fromkeys(("albanian", "shqip", "arnavutca", "албански", "albanski"), "sq"),
    **dict.fromkeys(("turkish", "turqisht", "turkce", "турски", "turski"), "tr"),
}
_NAME: Final = f"(?P<name>{'|'.join(_LANGUAGE_WORDS)})"

# Requests for an answer in a language, without diacritics. Each has to be the start of
# its clause, so "Can I answer in English?" and "Does the professor speak English?" are
# none. "no" marks the refusals.
_ENGLISH_REQUEST: Final = (
    r"^(?:(?:please|just|now|then|but|actually|ok) )*"
    r"(?:(?:can|could|will|would) you (?:please )?|i (?:want|need|would like|d like) you to "
    r"|(?P<refusal>i (?:don t|dont|do not) want you to ))?"
    r"(?P<no>(?:don t|dont|do not|never|not) )?"
    r"(?:(?:answer|reply|respond|write|explain)(?: me| it| to me)? in|speak(?: in)?) "
    rf"{_NAME}\b"
)
_ALBANIAN_REQUEST: Final = (
    r"^(?:(?:te lutem|ju lutem|tani) )*"
    r"(?:(?:a )?mund te (?:me |m )?(?:pergjigjesh|pergjigjeni|shkruash|flasesh)"
    r"|(?P<no>mos (?:me |m )?(?:u )?)?(?:pergjigj(?:u|uni|mu)?|shkruaje?|shkruani|fol|folni|flisni))"
    rf"(?: ne)? {_NAME}\b"
)
_ALBANIAN_REQUEST_VERB_LAST: Final = (
    rf"^(?:(?:te|ju) lutem )?ne {_NAME} pergjigj(?:u|uni|mu)\b"
)
_MACEDONIAN_REQUEST: Final = (
    r"^(?:(?:те молам|ве молам|сега) )*"
    r"(?:(?:дали )?(?:можеш|може)(?: ли)? да (?:ми )?(?:одговориш|одговараш|пишуваш|зборуваш)"
    r"|(?P<no>не )?(?:ми )?(?:одгов[ао]рај|одговори|одговорете|пишувај|пиши|напиши|зборувај)(?: ми)?)"
    r" на "
)
_CYRILLIC_TO_LATIN: Final = str.maketrans(
    dict(zip("абвгдезијклмнопрсту", "abvgdezijklmnoprstu", strict=True))
    | {"ж": "zh?", "ш": "sh?"},
)
# The verb comes last in Turkish: "yaz" is also "summer", as in "İngilizce yaz okulu".
_TURKISH_VERB: Final = r"(?:yanitla|cevapla|acikla|anlat|yaz|konus|(?:cevap|yanit) ver)"
_TURKISH_REQUEST: Final = (
    rf"\b{_NAME} (?:olarak )?(?:{_TURKISH_VERB}"
    r"(?:(?:y?[ae]bilir|[aeiu]?r) m[iu]s[iu]n(?:iz|uz)?|y?[iu]n(?:[iu]z)?)?"
    rf"|(?P<no>{_TURKISH_VERB}m[ae](?:y[iu]n(?:[iu]z)?)?))(?: lutfen)?$"
)
_REQUESTS: Final = tuple(
    re.compile(request)
    for request in (
        _ENGLISH_REQUEST,
        _ALBANIAN_REQUEST,
        _ALBANIAN_REQUEST_VERB_LAST,
        rf"{_MACEDONIAN_REQUEST}{_NAME}\b",
        rf"{_MACEDONIAN_REQUEST.translate(_CYRILLIC_TO_LATIN)}{_NAME}\b",
        _TURKISH_REQUEST,
    )
)
# A whole sentence, as "In English, please."
_COURTESY: Final = r"(?:please|lutfen|(?:te|ju) lutem|(?:те|ве) молам|(?:te|ve) molam)"
_SHORT_REQUEST: Final = re.compile(
    rf"(?:{_COURTESY} )?(?:in |ne |на |na )?{_NAME}(?: {_COURTESY})?",
)
# "Write in English an email to the professor" asks for a text, not for an answer.
_WRITE_VERB: Final = re.compile(r"\b(?:write|shkrua|пиш|напиш|pish?|napish?)")
_AFTER_WRITE: Final = re.compile(
    rf"(?: (?:{_COURTESY}|from now on|now|always|for me|for the rest of (?:this|the|our) (?:conversation|chat)|tani|отсега|otsega))*",
)
_SENTENCE_END_RE: Final = re.compile(r"[.;:!?\n]+")
_CLAUSE_END_RE: Final = re.compile(r"[,()]+")


def lowered(text: str) -> str:
    return normalize("NFC", text).replace("İ", "i").lower()


def _plain_words(text: str) -> list[str]:
    return [word.translate(_PLAIN) for word in _WORD_RE.findall(text)]


def _short_request(sentence: str) -> re.Match[str] | None:
    """The request that is the whole sentence, as "In English, please"."""
    words = _plain_words(sentence)
    # The name alone may be a course.
    return _SHORT_REQUEST.fullmatch(" ".join(words)) if len(words) > 1 else None


def _clause_request(clause: str) -> re.Match[str] | None:
    plain = " ".join(_plain_words(clause))
    for request in _REQUESTS:
        match = request.search(plain)
        if match and (
            _WRITE_VERB.search(match[0]) is None
            or _AFTER_WRITE.fullmatch(plain[match.end() :])
        ):
            return match
    return None


def _request_in(sentence: str) -> re.Match[str] | None:
    """The last request in the sentence, or None."""
    if short := _short_request(sentence):
        return short
    found = None
    for clause in _CLAUSE_END_RE.split(sentence):
        match = _clause_request(clause)
        # "Answer in English, don't answer in Turkish" still asks for English.
        if match and (found is None or _refuses(found) or not _refuses(match)):
            found = match
    return found


def _refuses(request: re.Match[str]) -> bool:
    groups = request.groupdict()
    return bool(groups.get("no") or groups.get("refusal"))


def _requests(messages: Iterable[str]) -> Iterator[tuple[SiteLanguage, bool]]:
    """Each language asked for or refused, in order, and whether it was refused."""
    for message in messages:
        for sentence in _SENTENCE_END_RE.split(lowered(message)):
            if request := _request_in(sentence):
                yield _LANGUAGE_WORDS[request["name"]], _refuses(request)


def asked_language(messages: Iterable[str]) -> SiteLanguage | None:
    """The language the user last asked for, as in "Përgjigju në anglisht"."""
    asked = None
    for language, refused in _requests(messages):
        if not refused:
            asked = language
        elif asked == language:
            asked = None
    return asked


def refused_languages(messages: Iterable[str]) -> set[SiteLanguage]:
    """The languages the user does not want, as in "Don't answer in English"."""
    last = dict(_requests(messages))
    return {language for language, refused in last.items() if refused}


def without_requests(message: str) -> str:
    """The message in lower case, without what asks for a language or refuses one."""
    return ". ".join(
        ", ".join(
            clause
            for clause in _CLAUSE_END_RE.split(sentence)
            if _clause_request(clause) is None
        )
        for sentence in _SENTENCE_END_RE.split(lowered(message))
        if _short_request(sentence) is None
    )


def albanian_or_turkish(text: str, *, margin: int = 1) -> LatinLanguage | None:
    """Whether ``text`` is in Albanian or Turkish, also when typed without diacritics.

    Its words must outnumber the ones of English and of Macedonian in Latin letters, so
    a name such as "Gëzim" does not decide the language of a question. A larger ``margin``
    of words makes it surer."""
    plain = lowered(text)
    words = _plain_words(plain)
    letters = set(plain)
    albanian = sum(_ALBANIAN_WORD.fullmatch(word) is not None for word in words) + (
        not _ALBANIAN_LETTERS.isdisjoint(letters)
    )
    turkish = sum(_TURKISH_WORD.fullmatch(word) is not None for word in words) + (
        not _TURKISH_LETTERS.isdisjoint(letters)
    )
    others = max(
        sum(word in ENGLISH_WORDS for word in words),
        sum(word in MACEDONIAN_WORDS for word in words),
    )
    if albanian >= max(turkish, others) + margin:
        return "sq"
    if turkish >= max(albanian, others) + margin:
        return "tr"
    return None
