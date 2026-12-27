import logging
import re
from typing import Final

logger = logging.getLogger(__name__)

_LOCAL: Final = r"[A-Za-z0-9_%+-]+(?:\.[A-Za-z0-9_%+-]+)*"
_ADDRESS: Final = (
    rf"{_LOCAL}@(?:finki\.ukim\.mk|ukim\.edu\.mk)(?![A-Za-z0-9-]|\.[A-Za-z0-9])"
)
_ADDRESS_RE: Final = re.compile(_ADDRESS, re.IGNORECASE)
_MAILTO: Final = rf"\[(?P<label>[^\[\]\n]*)\]\(mailto:{_ADDRESS}[^()\s]*\)"
_MAILTO_RE: Final = re.compile(_MAILTO, re.IGNORECASE)
# An address with the Markdown around it, so removing one leaves no empty bold or code.
_WRAPPED_RE: Final = re.compile(
    "|".join(
        f"{before}(?:{re.sub(r'[?]P<label>', '?:', _MAILTO)}|{_ADDRESS}){after}"
        for before, after in (
            (r"\*\*", r"\*\*"),
            ("`", "`"),
            ("<", ">"),
            (r"\(", r"\)"),
            ("", ""),
        )
    ),
    re.IGNORECASE,
)
# The end of the text so far that may still grow into an address or a link to one. It
# does not start at the Markdown that closes a word, which belongs to that word.
_UNFINISHED_RE: Final = re.compile(
    r"(?<![A-Za-z0-9])(?<![A-Za-z0-9][*`>)])(?<![A-Za-z0-9]\*\*)"
    r"[*`<(]{0,3}"
    r"(?:\[[^\[\]\n]{0,200}(?:\](?:\([^()\s]{0,300}\)?)?)?|(?:[A-Za-z0-9_%+@-][A-Za-z0-9_.%+@-]*)?)"
    r"[*`>)]{0,3}$",
)
# A short name such as fss is one typo away from another office.
_MIN_CORRECTED_LENGTH: Final = 6
_LONG_NAME_LENGTH: Final = 10


def _distance(left: str, right: str) -> int:
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        previous, row[0] = row[0], i
        for j, b in enumerate(right, 1):
            previous, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, previous + (a != b)),
            )
    return row[-1]


class EmailGuard:
    """Keeps the faculty and university addresses in a streamed answer to those the
    model was given: corrects a mistyped one and leaves out an unknown one."""

    def __init__(self) -> None:
        self._known: set[str] = set()
        self._pending = ""

    def learn(self, text: str) -> None:
        self._known.update(a.lower() for a in _ADDRESS_RE.findall(text))

    def feed(self, text: str) -> str:
        """The text that is ready to show, holding back a possibly unfinished address."""
        self._pending += text
        unfinished = _UNFINISHED_RE.search(self._pending)
        cut = unfinished.start() if unfinished else len(self._pending)
        ready, self._pending = self._pending[:cut], self._pending[cut:]
        return self._check(ready)

    def flush(self) -> str:
        ready, self._pending = self._pending, ""
        return self._check(ready)

    def _check(self, text: str) -> str:
        return _WRAPPED_RE.sub(self._replace, text) if "@" in text else text

    def _replace(self, match: re.Match[str]) -> str:
        found = match[0]
        replacements = {a: self._resolve(a) for a in _ADDRESS_RE.findall(found)}
        if None in replacements.values():
            logger.warning("answer.email_removed")
            link = _MAILTO_RE.search(found)
            label = link["label"] if link else ""
            return "" if _ADDRESS_RE.search(label) else label
        if any(a != r for a, r in replacements.items()):
            logger.warning("answer.email_corrected")
        return _ADDRESS_RE.sub(lambda m: replacements[m[0]] or "", found)

    def _resolve(self, address: str) -> str | None:
        lowered = address.lower()
        if lowered in self._known:
            return address
        name, domain = lowered.split("@")
        if len(name) < _MIN_CORRECTED_LENGTH:
            return None
        limit = 2 if len(name) >= _LONG_NAME_LENGTH else 1
        close = sorted(
            (distance, known)
            for known in self._known
            if known.endswith(f"@{domain}")
            and (distance := _distance(name, known.split("@")[0])) <= limit
        )
        if not close or (len(close) > 1 and close[0][0] == close[1][0]):
            return None
        return close[0][1]
