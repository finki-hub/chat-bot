import re
from collections.abc import Iterable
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
_NAME: Final = f"({'|'.join(_LANGUAGE_WORDS)})"
# "cevapla", "cevap ver", "cevap verebilir misin". Before a noun, "yaz" is "summer".
_TURKISH_REQUEST: Final = (
    "(?:yanitla|cevapla|acikla|yaz(?= lutfen|$|[aiy])|konus|anlat|(?:cevap|yanit) ver)"
    "(?:(?:y?[ae]bilir|[aei]?r) misin(?:iz)?|y?in(?:iz)?)?"
)
# Requests for an answer in a language, without diacritics. Its name must be next to the
# request: "the answer to the English exam" and "cevaplar" ("answers") are none.
_REQUESTS: Final = tuple(
    re.compile(rf"\b(?:{request})\b")
    for request in (
        # Not "Can I answer in English?" or "Does the professor speak English?".
        (
            r"(?:^|(?:please|you|you to|just|then|and|but|now|actually|always|don t|dont|not|never) )"
            rf"(?:(?:answer|reply|respond|write|explain)(?: me| it| to me)? in|speak(?: in)?) {_NAME}"
        ),
        # Not "të shkruaj", which is "that I write".
        rf"(?:pergjigj(?:u|uni|mu|esh|eni)|(?<!\bte )shkruaj|shkruani|fol|folni)(?: ne)? {_NAME}",
        rf"ne {_NAME} pergjigj(?:u|uni|mu)",
        rf"(?<!\bима )(?<!\bима ли )(?:одгов[ао]р(?:и|ај|ете|ајте|иш|аш)|пишувај|напиши|зборувај)(?: ми)? на {_NAME}",
        rf"(?<!\bne )(?<!\bima )(?<!\bima li )(?:odgov[ao]r(?:i|aj|ete|ajte|is|ish|as|ash)|napisi)(?: mi)? na {_NAME}",
        rf"{_NAME}(?: olarak)? {_TURKISH_REQUEST}",
        # "In English, please."
        rf"^(?:please )?in {_NAME}(?: please)?$",
        rf"^(?:(?:te|ju) lutem )?ne {_NAME}(?: (?:te|ju) lutem)?$",
        rf"^(?:на|na) {_NAME}$",
        rf"^(?:lutfen {_NAME}|{_NAME} (?:please|lutfen|(?:te|ju) lutem))$",
    )
)
_NEGATIONS: Final = frozenset({"not", "don", "dont", "never", "mos", "не"})
_CLAUSE_END_RE: Final = re.compile(r"[.,;:!?()\n]+")


def _lowered(text: str) -> str:
    return normalize("NFC", text).replace("İ", "i").lower()


def _plain_words(lowered: str) -> list[str]:
    return [word.translate(_PLAIN) for word in _WORD_RE.findall(lowered)]


def asked_language(messages: Iterable[str]) -> SiteLanguage | None:
    """The language the user last asked for, as in "Përgjigju në anglisht"."""
    asked = None
    for message in messages:
        for clause in _CLAUSE_END_RE.split(_lowered(message)):
            words = " ".join(_plain_words(clause))
            for request in _REQUESTS:
                for match in request.finditer(words):
                    before = words[: match.start()].split()[-2:]
                    named = next(name for name in match.groups() if name)
                    language = _LANGUAGE_WORDS[named]
                    if _NEGATIONS.isdisjoint([*before, *match[0].split()]):
                        asked = language
                    elif asked == language:
                        asked = None
    return asked


def albanian_or_turkish(text: str, *, margin: int = 1) -> LatinLanguage | None:
    """Whether ``text`` is in Albanian or Turkish, also when typed without diacritics.

    Its words must outnumber the ones of English and of Macedonian in Latin letters, so
    a name such as "Gëzim" does not decide the language of a question. A larger ``margin``
    of words makes it surer."""
    lowered = _lowered(text)
    words = _plain_words(lowered)
    letters = set(lowered)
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
