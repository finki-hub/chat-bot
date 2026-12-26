from time import perf_counter

import pytest

from app.llms.chunking import chunk_markdown, join_chunks


def _sections_and_content(markdown: str) -> list[tuple[str | None, str]]:
    return [(chunk.section, chunk.content) for chunk in chunk_markdown(markdown)]


def test_unclosed_comment_markers_complete_within_conservative_bound() -> None:
    start = perf_counter()

    chunk_markdown("<!--" * 25_000)

    assert perf_counter() - start < 2.0


def test_comment_removal_preserves_surrounding_markdown() -> None:
    assert _sections_and_content("before<!-- hidden\ntext -->after") == [
        (None, "beforeafter"),
    ]


def test_unclosed_comment_is_preserved() -> None:
    assert _sections_and_content("before<!-- unfinished") == [
        (None, "before<!-- unfinished"),
    ]


def test_heading_with_long_whitespace_prefix_is_parsed() -> None:
    title = " " * 100_000 + "Title"

    assert _sections_and_content(f"#{title}\nbody") == [
        ("Title", "body"),
    ]


def test_heading_label_is_trimmed() -> None:
    assert _sections_and_content("# Title   \nbody") == [("Title", "body")]


def test_blank_heading_is_preserved_as_content() -> None:
    assert _sections_and_content("#   \nbody") == [(None, "#   \nbody")]


def test_heading_marker_without_title_is_preserved_as_content() -> None:
    assert _sections_and_content("#\nЧлен 1\nbody") == [
        (None, "#\nЧлен 1\nbody"),
    ]


def test_member_heading_with_long_number_is_parsed() -> None:
    member_number = "0" * 100_000

    assert _sections_and_content(f"# Член {member_number}\nbody") == [
        (f"Член {member_number}", "body"),
    ]


@pytest.mark.parametrize("level", range(1, 7))
def test_member_heading_is_parsed_at_every_supported_level(level: int) -> None:
    assert _sections_and_content(f"{'#' * level} Член 12\nbody") == [
        ("Член 12", "body"),
    ]


def test_member_heading_label_is_trimmed() -> None:
    assert _sections_and_content("# Член 12   \nbody") == [("Член 12", "body")]


def test_member_document_preserves_preamble_and_skips_empty_sections() -> None:
    assert _sections_and_content("intro\n# Член 1\n# Член 2\nbody") == [
        ("Преамбула", "intro"),
        ("Член 2", "body"),
    ]


def test_join_chunks_restores_a_split_table_without_repeating_rows() -> None:
    header = "| No. | Course | Credits |\n| --- | --- | --- |\n"
    table = header + "\n".join(
        f"| {number} | Elective course for advanced knowledge | 6 |"
        for number in range(1, 80)
    )

    chunks = chunk_markdown(table)

    assert len(chunks) > 2
    assert join_chunks((c.section, c.content) for c in chunks) == table


def test_join_chunks_keeps_equal_text_of_separate_sections() -> None:
    line = "The student submits a request."
    markdown = f"## A\n### Terms\n{line}\n## B\n### Terms\n{line}"

    chunks = chunk_markdown(markdown)

    assert join_chunks((c.section, c.content) for c in chunks) == f"{line}\n{line}"


def test_join_chunks_keeps_rows_that_only_share_empty_cells() -> None:
    left = f"| {'a' * 1200} |  |"
    right = f"|  | {'b' * 200} |"

    assert join_chunks([(None, left), (None, right)]) == f"{left}\n{right}"


def test_join_chunks_keeps_a_match_inside_a_word() -> None:
    left = "a" * 1300 + " registration"
    right = "ration card"

    assert join_chunks([(None, left), (None, right)]) == f"{left}\n{right}"
