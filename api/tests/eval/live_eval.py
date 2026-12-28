"""Live answer regression set: ask the running /chat/ endpoint and check the answers.

Usage, inside the api container (from /app):

    python -m tests.eval.live_eval run --model gpt-6-luna --out /tmp/live.jsonl
    python -m tests.eval.live_eval score /tmp/live.jsonl --baseline /tmp/base.jsonl
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import httpx

from app.utils.language import ENGLISH_WORDS, albanian_or_turkish, lowered

_GOLDEN: Final = Path(__file__).with_name("live_golden.jsonl")
_DEFAULT_URL: Final = "http://127.0.0.1:8880/chat/"
# "1.500", "1 500" and "1500" are the same amount.
_DIGIT_GROUP: Final = re.compile(r"(?<=\d)[.\s  ](?=\d{3}(?!\d))")
_SPACES: Final = re.compile(r"[\s  ]+")
_LETTER: Final = re.compile(r"[^\W\d_]")
_ADDRESS_OR_CODE: Final = re.compile(r"https?://\S+|`[^`]*`")
_CYRILLIC: Final = re.compile(r"[Ѐ-ӿ]")
_MK_MIN_CYRILLIC: Final = 0.6
_EN_MAX_CYRILLIC: Final = 0.3
# Letters with marks that an answer in the language can have. Others show that it is in
# another one, as Hungarian, except for a few in names.
_MARKED_LETTERS: Final = {"sq": "çë", "tr": "çğıöşüâîû"}
_MAX_FOREIGN_LETTERS: Final = 2
_MAX_FOREIGN_RATIO: Final = 0.02
# Macedonian names in Latin letters.
_NAME_LETTERS: Final = "čšžćđǵḱ"
_QUOTA_ERROR: Final = "free_quota_exhausted"
# The run or the comparison is missing answers it needs.
_EXIT_INCOMPLETE: Final = 2


@dataclass(frozen=True, slots=True)
class LiveCase:
    id: str
    category: str
    query: str
    # Every group must match; a group matches when any of its phrases appears.
    must: tuple[tuple[str, ...], ...]
    must_not: tuple[str, ...]
    language: str
    # At least one of these tools must run, when given.
    tools: tuple[str, ...]
    history: tuple[dict[str, str], ...]


@dataclass(frozen=True, slots=True)
class LiveResult:
    id: str
    answer: str
    tools: tuple[str, ...]
    error: str | None


def normalize(text: str) -> str:
    text = _DIGIT_GROUP.sub("", text.casefold())
    return _SPACES.sub(" ", text)


def _phrases(value: Any, path: str) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise ValueError(f"{path}: expected a non-empty string or list of strings")
    return tuple(value)


def _case(row: Any, path: str) -> LiveCase:
    if not isinstance(row, dict):
        raise TypeError(f"{path}: expected an object")
    for key in ("id", "category", "query"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{path}.{key}: expected a non-empty string")
    must = tuple(
        _phrases(group, f"{path}.must[{index}]")
        for index, group in enumerate(row.get("must", []))
    )
    must_not = row.get("must_not", [])
    if not must and not must_not:
        raise ValueError(f"{path}: a case needs must or must_not")
    language = row.get("language", "mk")
    if language not in {"mk", "en", "sq", "tr", "any"}:
        raise ValueError(f"{path}.language: expected mk, en, sq, tr or any")
    history = tuple(row.get("history", []))
    if not all(
        isinstance(turn, dict)
        and turn.get("role") in {"user", "assistant"}
        and isinstance(turn.get("content"), str)
        for turn in history
    ):
        raise ValueError(f"{path}.history: expected role/content turns")
    return LiveCase(
        id=row["id"],
        category=row["category"],
        query=row["query"],
        must=must,
        must_not=_phrases(must_not, f"{path}.must_not") if must_not else (),
        language=language,
        tools=_phrases(row["tools"], f"{path}.tools") if "tools" in row else (),
        history=history,
    )


def load_cases(path: Path = _GOLDEN) -> tuple[LiveCase, ...]:
    cases: list[LiveCase] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            cases.append(_case(json.loads(line), f"{path.name}:{number}"))
    ids = [case.id for case in cases]
    if duplicates := sorted({case_id for case_id in ids if ids.count(case_id) > 1}):
        raise ValueError(f"duplicate case ids: {', '.join(duplicates)}")
    return tuple(cases)


def _cyrillic_ratio(text: str) -> float:
    letters = _LETTER.findall(_ADDRESS_OR_CODE.sub("", text))
    if not letters:
        return 0.0
    return sum(1 for letter in letters if _CYRILLIC.match(letter)) / len(letters)


def _is_foreign(text: str, language: str) -> bool:
    letters = _LETTER.findall(lowered(_ADDRESS_OR_CODE.sub("", text)))
    foreign = sum(
        not letter.isascii()
        and _CYRILLIC.match(letter) is None
        and letter not in _MARKED_LETTERS[language] + _NAME_LETTERS
        for letter in letters
    )
    return foreign > max(_MAX_FOREIGN_LETTERS, _MAX_FOREIGN_RATIO * len(letters))


def score(case: LiveCase, result: LiveResult | None) -> tuple[str, ...]:
    if result is None:
        return ("no result",)
    if result.error is not None:
        return (f"error: {result.error}",)
    if not result.answer.strip():
        return ("empty answer",)
    answer = normalize(result.answer)
    failures = [
        f"missing: {' | '.join(group)}"
        for group in case.must
        if not any(normalize(phrase) in answer for phrase in group)
    ]
    failures.extend(
        f"forbidden: {phrase}"
        for phrase in case.must_not
        if normalize(phrase) in answer
    )
    ratio = _cyrillic_ratio(result.answer)
    if case.language == "mk" and ratio < _MK_MIN_CYRILLIC:
        failures.append(f"not Macedonian (cyrillic {ratio:.2f})")
    if case.language in {"sq", "tr"} and (
        ratio > _EN_MAX_CYRILLIC or albanian_or_turkish(result.answer) != case.language
    ):
        failures.append(f"not {case.language} (cyrillic {ratio:.2f})")
    if case.language in _MARKED_LETTERS and _is_foreign(result.answer, case.language):
        failures.append(f"not {case.language} (letters of another language)")
    if case.language == "en" and (
        other := albanian_or_turkish(
            _ADDRESS_OR_CODE.sub("", result.answer),
            margin=2,
        )
    ):
        failures.append(f"not English ({other})")
    if case.language == "en" and ENGLISH_WORDS.isdisjoint(
        re.findall(r"[a-z]+", result.answer.lower()),
    ):
        failures.append("not English (no common English word)")
    if case.language == "en" and ratio > _EN_MAX_CYRILLIC:
        failures.append(f"not English (cyrillic {ratio:.2f})")
    if case.tools and not set(case.tools) & set(result.tools):
        failures.append(f"no tool: {' | '.join(case.tools)}")
    return tuple(failures)


def load_results(path: Path) -> dict[str, tuple[LiveResult, ...]]:
    """The saved answers of each case: one for each time it was asked."""
    results: dict[str, tuple[LiveResult, ...]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            result = LiveResult(
                id=row["id"],
                answer=row.get("answer", ""),
                tools=tuple(row.get("tools", [])),
                error=row.get("error"),
            )
            results[result.id] = (*results.get(result.id, ()), result)
    return results


def pass_rate(case: LiveCase, results: tuple[LiveResult, ...]) -> float:
    if not results:
        return 0.0
    return sum(not score(case, result) for result in results) / len(results)


def compare(
    cases: tuple[LiveCase, ...],
    current: Mapping[str, tuple[LiveResult, ...]],
    baseline: Mapping[str, tuple[LiveResult, ...]],
) -> tuple[list[str], list[str]]:
    regressed, fixed = [], []
    for case in cases:
        if case.id not in baseline or case.id not in current:
            continue
        before = pass_rate(case, baseline[case.id])
        after = pass_rate(case, current[case.id])
        if after < before:
            regressed.append(case.id)
        elif after > before:
            fixed.append(case.id)
    return regressed, fixed


def _event_data(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw


async def _ask(
    client: httpx.AsyncClient,
    case: LiveCase,
    args: argparse.Namespace,
) -> dict[str, Any]:
    body = {
        "interface": args.interface,
        "inference_model": args.model,
        "messages": [*case.history, {"role": "user", "content": case.query}],
        "user_id": str(uuid.uuid4()),
    }
    headers = {
        "Accept": "text/event-stream",
        "X-Conversation-Id": str(uuid.uuid4()),
        "x-api-key": os.environ["API_KEY"],
    }
    text: list[str] = []
    tools: list[str] = []
    error: str | None = None
    event = None
    started = time.monotonic()
    try:
        async with client.stream("POST", args.url, json=body, headers=headers) as r:
            if r.status_code != httpx.codes.OK:
                error = f"HTTP {r.status_code}"
            else:
                async for line in r.aiter_lines():
                    if line.startswith("event:"):
                        event = line.removeprefix("event:").strip()
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = _event_data(line.removeprefix("data:").strip())
                    if event == "token":
                        text.append(
                            data.get("text", "")
                            if isinstance(data, dict)
                            else str(data)
                        )
                    elif event == "reset":
                        text = []
                    elif (
                        event == "status"
                        and isinstance(data, dict)
                        and data.get("tool")
                    ):
                        tools.append(str(data["tool"]))
                    elif event == "error":
                        error = (
                            data.get("code", str(data))
                            if isinstance(data, dict)
                            else str(data)
                        )
    except httpx.HTTPError as exc:
        error = type(exc).__name__
    return {
        "answer": "".join(text),
        "error": error,
        "id": case.id,
        "secs": round(time.monotonic() - started, 1),
        "tools": tools,
    }


async def _run(args: argparse.Namespace) -> int:
    cases = load_cases(args.golden)
    if args.only:
        cases = tuple(case for case in cases if case.id in set(args.only))
    if args.category:
        cases = tuple(case for case in cases if case.category in set(args.category))
    limit = asyncio.Semaphore(args.concurrency)

    quota_left = True

    async def one(case: LiveCase) -> dict[str, Any] | None:
        """Ask one case; None when the free quota refused it or ran out before."""
        nonlocal quota_left
        async with limit:
            if not quota_left:
                return None
            row = await _ask(client, case, args)
            if row["error"] == _QUOTA_ERROR:
                quota_left = False
                return None
            return row

    async with httpx.AsyncClient(timeout=args.timeout) as client:
        asked = await asyncio.gather(
            *(one(case) for case in cases for _ in range(args.repeat))
        )
    rows = [row for row in asked if row is not None]
    args.out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} answers to {args.out}")
    status = _score(args.golden, args.out, None)
    if refused := len(asked) - len(rows):
        print(
            f"STOPPED: the free quota ran out, {refused} of {len(asked)} questions "
            "have no answer and are not scored"
        )
        return _EXIT_INCOMPLETE
    return status


def _score(golden: Path, results_path: Path, baseline_path: Path | None) -> int:
    cases = load_cases(golden)
    results = load_results(results_path)
    failed = 0
    for case in cases:
        if case.id not in results:
            continue
        answers = results[case.id]
        failing = [failures for r in answers if (failures := score(case, r))]
        failed += bool(failing)
        status = "FAIL" if failing else "PASS"
        if len(answers) > 1:
            status += f" {len(answers) - len(failing)}/{len(answers)}"
        reasons = dict.fromkeys("; ".join(failures) for failures in failing)
        print(f"{case.id}: {status}" + "".join(f"  {reason}" for reason in reasons))
    ran = sum(case.id in results for case in cases)
    print(f"\n{ran - failed}/{ran} passed")
    if baseline_path is None:
        return int(failed > 0)
    baseline = load_results(baseline_path)
    regressed, fixed = compare(cases, results, baseline)
    print(f"fixed: {', '.join(fixed) or '-'}")
    print(f"regressed: {', '.join(regressed) or '-'}")
    if missing := baseline.keys() - results.keys():
        print(f"not compared, no answer in this run: {len(missing)}")
    if not baseline.keys() & results.keys():
        return _EXIT_INCOMPLETE
    return int(bool(regressed))


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected at least 1")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="live_eval")
    parser.add_argument("--golden", type=Path, default=_GOLDEN)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="ask every case and score the answers")
    run.add_argument("--model", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--url", default=_DEFAULT_URL)
    run.add_argument("--interface", default="web", choices=["web", "discord"])
    run.add_argument("--concurrency", type=int, default=3)
    run.add_argument("--timeout", type=float, default=300)
    run.add_argument("--only", nargs="*", help="case ids to run")
    run.add_argument("--category", nargs="*", help="categories to run")
    run.add_argument(
        "--repeat", type=_positive, default=1, help="times to ask every case"
    )
    check = commands.add_parser("score", help="score saved answers")
    check.add_argument("results", type=Path)
    check.add_argument("--baseline", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        return asyncio.run(_run(args))
    return _score(args.golden, args.results, args.baseline)


if __name__ == "__main__":
    sys.exit(main())
