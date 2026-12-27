import json
from pathlib import Path
from typing import Any

import pytest

from tests.eval import live_eval
from tests.eval.live_eval import (
    LiveCase,
    LiveResult,
    compare,
    load_cases,
    load_results,
    normalize,
    pass_rate,
    score,
)


def _case(**overrides: object) -> LiveCase:
    fields: dict[str, object] = {
        "category": "fees",
        "history": (),
        "id": "case",
        "language": "mk",
        "must": (("1000",),),
        "must_not": (),
        "query": "Колку е казната?",
        "tools": (),
    }
    fields.update(overrides)
    return LiveCase(**fields)  # type: ignore[arg-type]


def _result(answer: str, *, tools: tuple[str, ...] = (), error: str | None = None):
    return LiveResult(id="case", answer=answer, tools=tools, error=error)


def test_golden_set_loads_with_unique_ids() -> None:
    cases = load_cases()

    assert len(cases) >= 50
    assert len({case.id for case in cases}) == len(cases)


@pytest.mark.parametrize("amount", ["1.000 ден.", "1 000 денари", "1000 ден", "1 000"])
def test_amount_spellings_match(amount: str) -> None:
    assert score(_case(), _result(f"Казната е {amount} за секој испит.")) == ()


def test_dates_and_decimals_are_not_merged() -> None:
    assert normalize("20.11.2026 и 8,5") == "20.11.2026 и 8,5"


def test_missing_and_forbidden_phrases_fail() -> None:
    case = _case(must=(("1000",), ("е-документи",)), must_not=("бесплатно",))

    failures = score(case, _result("Тоа е бесплатно, пријавете го во iKnow."))

    assert failures == (
        "missing: 1000",
        "missing: е-документи",
        "forbidden: бесплатно",
    )


def test_language_is_checked() -> None:
    english = "The late exam registration fee is 1000 denars per exam."

    assert score(_case(), _result(english))[0].startswith("not Macedonian")
    assert score(_case(language="en"), _result(english)) == ()
    albanian = "Gjoba për paraqitje të vonuar është 1000 denarë për provim."
    assert score(_case(language="sq"), _result(albanian)) == ()
    assert score(_case(language="tr"), _result(albanian))[0].startswith("not tr")
    assert score(_case(language="en"), _result(albanian))[0].startswith("not English")
    plain = "Gjoba per provimin eshte 1000 denare dhe duhet paguar."
    assert score(_case(language="en"), _result(plain))[0] == "not English (sq)"
    names = "The fine is 1000. Ask Ǵorǵi Madžarov, Miloš or Gëzim in Umeå, Jönköping or Malmö, https://x.mk/ëëëë."
    assert score(_case(language="en"), _result(names)) == ()
    hungarian = "„Veritabanları“ tárgy ZH-ja január 13-án 1000 dénár között lesz."
    assert score(_case(language="tr"), _result(hungarian)) == (
        "not tr (letters of another language)",
    )


def test_required_tool_must_run() -> None:
    case = _case(tools=("get_room_data", "list_rooms"))

    assert score(case, _result("Казната е 1000 денари.")) == (
        "no tool: get_room_data | list_rooms",
    )
    assert score(case, _result("Казната е 1000 денари.", tools=("list_rooms",))) == ()


def test_errors_and_empty_answers_fail() -> None:
    assert score(_case(), _result("", error="free_tier_unavailable")) == (
        "error: free_tier_unavailable",
    )
    assert score(_case(), _result("  ")) == ("empty answer",)
    assert score(_case(), None) == ("no result",)


def test_compare_reports_regressions_and_fixes() -> None:
    cases = (_case(id="a"), _case(id="b"), _case(id="c"))
    good = "Казната е 1000 денари."
    bad = "Не знам."
    baseline = {
        "a": (LiveResult("a", good, (), None),),
        "b": (LiveResult("b", bad, (), None),),
        "c": (LiveResult("c", good, (), None),),
    }
    current = {
        "a": (LiveResult("a", bad, (), None),),
        "b": (LiveResult("b", good, (), None),),
        "c": (LiveResult("c", good, (), None),),
    }

    assert compare(cases, current, baseline) == (["a"], ["b"])


def test_unanswered_cases_are_not_regressions() -> None:
    passed = {"case": (_result("Казната е 1.000 ден."),)}

    assert compare((_case(),), {}, passed) == ([], [])


def test_run_stops_when_the_free_quota_runs_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        "".join(
            json.dumps(
                {"id": str(n), "category": "c", "query": "Колку?", "must": ["1000"]}
            )
            + "\n"
            for n in range(4)
        ),
        encoding="utf-8",
    )
    asked: list[str] = []

    async def ask(_client: object, case: LiveCase, _args: object) -> dict[str, Any]:
        asked.append(case.id)
        refused = len(asked) > 1
        return {
            "answer": "" if refused else "Казната е 1.000 ден.",
            "error": "free_quota_exhausted" if refused else None,
            "id": case.id,
            "tools": [],
        }

    monkeypatch.setattr(live_eval, "_ask", ask)
    out = tmp_path / "out.jsonl"

    status = live_eval.main(
        [
            "--golden",
            str(golden),
            "run",
            "--model",
            "m",
            "--out",
            str(out),
            "--concurrency",
            "1",
        ]
    )

    assert status == 2
    assert asked == ["0", "1"]
    assert list(load_results(out)) == ["0"]
    printed = capsys.readouterr().out
    assert "1/1 passed" in printed
    assert "3 of 4 questions" in printed


def test_comparison_without_common_cases_is_not_a_pass(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before, after = tmp_path / "before.jsonl", tmp_path / "after.jsonl"
    before.write_text('{"id": "case", "answer": "Да."}\n', encoding="utf-8")
    after.write_text("", encoding="utf-8")

    assert live_eval.main(["score", str(after), "--baseline", str(before)]) == 2
    assert "not compared, no answer in this run: 1" in capsys.readouterr().out


def test_repeated_answers_are_compared_by_how_many_pass(tmp_path: Path) -> None:
    def saved(name: str, *answers: str) -> Path:
        path = tmp_path / name
        path.write_text(
            "".join(json.dumps({"id": "case", "answer": a}) + "\n" for a in answers),
            encoding="utf-8",
        )
        return path

    good, bad = "Казната е 1000 денари.", "Не знам колку е казната."
    before = load_results(saved("before.jsonl", good, good, bad))
    after = load_results(saved("after.jsonl", good, bad, bad))

    assert pass_rate(_case(), before["case"]) == pytest.approx(2 / 3)
    assert compare((_case(),), after, before) == (["case"], [])
    assert compare((_case(),), before, after) == ([], ["case"])


def test_invalid_case_is_rejected(tmp_path: Path) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps({"category": "x", "id": "a", "query": "Прашање?"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="needs must or must_not"):
        load_cases(golden)
