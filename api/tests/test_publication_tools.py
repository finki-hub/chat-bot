import json

import pytest

from app.data.connection import Database
from app.llms import publication_tools
from app.llms.publication_tools import build_publication_tools, match_authors
from app.recommenders.recommend import RetrievedPaper

_KNOWN = [
    "Билјана Стојкоска",
    "Билјана Стојкоска Ристеска",
    "Билјана Тојтовска",
    "Ефтим Здравевски",
    "Димитар Трајанов",
    "Димитар Китановски",
    "Иван Китановски",
]
_ROWS = [
    ("10.1/new", "Edge &amp; Cloud:  a Survey", 2026, ["Ефтим Здравевски"]),
    ("T:abc", "Fall Detection", 2024, ["Ефтим Здравевски"]),
    ("10.1/fall", "Fall detection.", 2023, ["Ефтим Здравевски"]),
    ("T:none", "Undated", None, ["Ефтим Здравевски"]),
]


@pytest.mark.parametrize(
    ("name", "people"),
    [
        ("Ефтим Здравевски", [["Ефтим Здравевски"]]),
        ("eftim zdravevski", [["Ефтим Здравевски"]]),
        ("Здравевски", [["Ефтим Здравевски"]]),
        # Both surnames of one person, from either of them.
        (
            "Билјана Стојкоска",
            [["Билјана Стојкоска Ристеска", "Билјана Стојкоска"]],
        ),
        (
            "Билјана Ристеска Стојкоска",
            [["Билјана Стојкоска Ристеска", "Билјана Стојкоска"]],
        ),
        ("Китановски", [["Димитар Китановски"], ["Иван Китановски"]]),
        ("Непознат", []),
    ],
)
def test_a_name_stands_for_a_person(name: str, people: list[list[str]]) -> None:
    assert match_authors(name, _KNOWN) == people


@pytest.fixture(autouse=True)
def _papers(monkeypatch: pytest.MonkeyPatch) -> None:
    async def names(_db: Database) -> list[str]:
        return _KNOWN

    async def by_authors(_db: Database, authors: list[str]) -> list[tuple]:
        assert authors == ["Ефтим Здравевски"]
        return _ROWS

    async def closest(*_args: object) -> list[RetrievedPaper]:
        return [
            RetrievedPaper("10.1/a", "Topic A", ("Димитар Трајанов",), 0.2, 2020),
            RetrievedPaper("10.1/b", "Topic B", ("Ефтим Здравевски",), 0.3, 2025),
        ]

    monkeypatch.setattr(publication_tools, "get_paper_author_names", names)
    monkeypatch.setattr(
        publication_tools, "get_professor_documents_by_authors", by_authors
    )
    monkeypatch.setattr(publication_tools, "retrieve_professor_papers", closest)


async def _search(**arguments: object) -> dict:
    tool = build_publication_tools(Database("postgresql://test"))[0]
    return json.loads(await tool.ainvoke(arguments))


@pytest.mark.anyio
async def test_the_papers_of_an_author_each_title_once() -> None:
    result = await _search(name="Ефтим Здравевски", limit=2)

    assert result["staff"] == "Ефтим Здравевски"
    assert result["total"] == 3
    assert [(p["title"], p["url"]) for p in result["publications"]] == [
        ("Edge & Cloud: a Survey", "https://doi.org/10.1/new"),
        # The copy without a DOI takes the link of the one that has it.
        ("Fall Detection", "https://doi.org/10.1/fall"),
    ]


@pytest.mark.anyio
async def test_years_leave_out_the_others_and_the_undated() -> None:
    result = await _search(name="Здравевски", year_from=2025, year_to=2026)

    assert [p["year"] for p in result["publications"]] == [2026]
    assert result["total"] == 1


@pytest.mark.anyio
async def test_a_topic_keeps_the_closest_first_and_the_author_asked_for() -> None:
    result = await _search(query="тема")

    assert [p["title"] for p in result["publications"]] == ["Topic A", "Topic B"]
    assert "total" not in result

    result = await _search(query="тема", name="Здравевски")

    assert [p["title"] for p in result["publications"]] == ["Topic B"]


@pytest.mark.anyio
async def test_an_unclear_or_unknown_name_and_an_empty_search_are_errors() -> None:
    unclear = await _search(name="Китановски")

    assert unclear["suggestions"] == ["Димитар Китановски", "Иван Китановски"]
    assert unclear["publications"] == []
    assert "Непознат" in (await _search(name="Непознат"))["error"]
    assert (await _search())["error"]


@pytest.mark.anyio
async def test_a_failed_search_reaches_the_model_as_a_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail(*_args: object) -> list[RetrievedPaper]:
        raise RuntimeError

    monkeypatch.setattr(publication_tools, "retrieve_professor_papers", fail)

    assert (await _search(query="тема"))["error"]
