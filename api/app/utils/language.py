import re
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
_MACEDONIAN_WORDS: Final = frozenset(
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


def albanian_or_turkish(text: str) -> LatinLanguage | None:
    """Whether ``text`` is in Albanian or Turkish, also when typed without diacritics.

    Its words must outnumber the ones of English and of Macedonian in Latin letters, so
    a name such as "Gëzim" does not decide the language of a question."""
    lowered = normalize("NFC", text.replace("İ", "i")).lower()
    words = [word.translate(_PLAIN) for word in _WORD_RE.findall(lowered)]
    letters = set(lowered)
    albanian = sum(_ALBANIAN_WORD.fullmatch(word) is not None for word in words) + (
        not _ALBANIAN_LETTERS.isdisjoint(letters)
    )
    turkish = sum(_TURKISH_WORD.fullmatch(word) is not None for word in words) + (
        not _TURKISH_LETTERS.isdisjoint(letters)
    )
    others = max(
        sum(word in ENGLISH_WORDS for word in words),
        sum(word in _MACEDONIAN_WORDS for word in words),
    )
    if albanian > max(turkish, others):
        return "sq"
    if turkish > max(albanian, others):
        return "tr"
    return None
