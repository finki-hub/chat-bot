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

# What a request for an answer in some language is made of, without diacritics.
_NAMED_LANGUAGES: Final[dict[str, SiteLanguage]] = {
    **dict.fromkeys(("english", "anglisht", "ingilizce", "англиски", "angliski"), "en"),
    **dict.fromkeys(
        ("macedonian", "maqedonisht", "makedonca", "македонски", "makedonski"), "mk"
    ),
    **dict.fromkeys(("albanian", "shqip", "arnavutca", "албански", "albanski"), "sq"),
    **dict.fromkeys(("turkish", "turqisht", "turkce", "турски", "turski"), "tr"),
}
# Only what is said to the assistant: "përgjigjem" and "cevap verebilir miyim" are about
# the user, who may be asking about an exam.
_ANSWER_WORD: Final = re.compile(
    r"answer|reply|respond|pergjigj(?:u|uni|esh|eni)?|yanitla(?:yin|r)?"
    r"|cevapla(?:yin|r)?|одгов[ао]р(?:ај|ајте|и|ете)|odgov[ao]r(?:aj|ajte|i|ete)",
)
_GIVE_WORDS: Final = frozenset({"ver", "verin", "verir"})
_PLEASE_WORDS: Final = frozenset({"please", "lutem", "lutfen", "молам", "molam"})
_NOT_A_REQUEST: Final = frozenset({"i", "not", "t", "dont", "never", "mos", "не", "ne"})
_SHORT_REQUEST_WORDS: Final = 4
_SENTENCE_END_RE: Final = re.compile(r"[.!?\n]+")


def _lowered(text: str) -> str:
    return normalize("NFC", text.replace("İ", "i")).lower()


def _plain_words(lowered: str) -> list[str]:
    return [word.translate(_PLAIN) for word in _WORD_RE.findall(lowered)]


def _language_asked_in(sentence: str) -> SiteLanguage | None:
    words = _plain_words(sentence)
    named = [i for i, word in enumerate(words) if word in _NAMED_LANGUAGES]
    if not named:
        return None
    if len(words) <= _SHORT_REQUEST_WORDS and not _PLEASE_WORDS.isdisjoint(words):
        return _NAMED_LANGUAGES[words[named[0]]]
    for i, word in enumerate(words):
        gives = word in {"cevap", "yanit"} and not _GIVE_WORDS.isdisjoint(
            words[i + 1 : i + 2],
        )
        if (gives or _ANSWER_WORD.fullmatch(word)) and _NOT_A_REQUEST.isdisjoint(
            words[max(0, i - 2) : i],
        ):
            # "Answer in English, even when I write in Turkish."
            return _NAMED_LANGUAGES[words[min(named, key=lambda at: abs(at - i))]]
    return None


def asked_language(messages: Iterable[str]) -> SiteLanguage | None:
    """The language the user last asked to be answered in, as in "Përgjigju në anglisht"."""
    asked = None
    for message in messages:
        for sentence in _SENTENCE_END_RE.split(_lowered(message)):
            asked = _language_asked_in(sentence) or asked
    return asked


def albanian_or_turkish(text: str) -> LatinLanguage | None:
    """Whether ``text`` is in Albanian or Turkish, also when typed without diacritics.

    Its words must outnumber the ones of English and of Macedonian in Latin letters, so
    a name such as "Gëzim" does not decide the language of a question."""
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
    if albanian > max(turkish, others):
        return "sq"
    if turkish > max(albanian, others):
        return "tr"
    return None
