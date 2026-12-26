import os

import anyio
import pytest

from app.data.questions import get_questions_by_word_stems
from tests.integration.embedding_postgres_test_support import database

pytestmark = pytest.mark.skipif(
    os.getenv("TEST_DATABASE_URL") is None,
    reason="set TEST_DATABASE_URL to run real-PostgreSQL lexical FAQ tests",
)


def test_word_stem_search_matches_endings_and_prefers_rare_title_words() -> None:
    async def run() -> None:
        async with database() as current_database:
            await current_database.execute(
                """
                INSERT INTO question (id, name, content) VALUES
                    ('00000000-0000-0000-0000-000000000411', 'Мирување на студии', 'Студиите може да мируваат една година.'),
                    ('00000000-0000-0000-0000-000000000412', 'Запишување семестар', 'Студентите поднесуваат барање за мирување посебно.'),
                    ('00000000-0000-0000-0000-000000000413', 'Паркинг', 'Местото е пред зградата.'),
                    ('00000000-0000-0000-0000-000000000414', 'Библиотека', 'Книгите се позајмуваат.'),
                    ('00000000-0000-0000-0000-000000000415', 'Смерови', 'КН, КИ и ПИТ.')
                """,
            )

            matched = await get_questions_by_word_stems(
                current_database,
                "Како се бара мирувањето на студиите?",
            )
            acronym = await get_questions_by_word_stems(current_database, "што е КН")
            unmatched = await get_questions_by_word_stems(
                current_database,
                "https://example.com/?ad=qwe&",
            )

        assert [question.name for question in matched] == [
            "Мирување на студии",
            "Запишување семестар",
        ]
        assert [question.name for question in acronym] == ["Смерови"]
        assert unmatched == []

    anyio.run(run)
