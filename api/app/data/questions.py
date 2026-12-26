# mypy: disable-error-code="arg-type"

import json

from asyncpg import Record
from pydantic import HttpUrl

from app.data.connection import Database
from app.data.embedding_sql import (
    current_embedding_predicate,
    dirty_embedding_predicate,
    embedding_column_name,
    embedding_vector_sql,
)
from app.llms.models import (
    MODEL_DISTANCE_THRESHOLDS,
    Model,
)
from app.schemas.questions import (
    CreateQuestionSchema,
    QuestionSchema,
    UpdateQuestionSchema,
)
from app.utils.database import embedding_to_pgvector

_QUESTION_ALLOWED_COLUMNS: frozenset[str] = frozenset(
    {"name", "content", "user_id", "links", "assistant_note"},
)

_QUESTION_COLUMNS = (
    "id, name, content, user_id, links, assistant_note, created_at, updated_at"
)


def _serialize_links(links: dict[str, HttpUrl] | None) -> str:
    serializable = (
        {label: str(url) for label, url in links.items()} if links is not None else None
    )
    return json.dumps(serializable)


def _question_from_row(row: Record) -> QuestionSchema:
    return QuestionSchema(
        id=row["id"],
        name=row["name"],
        content=row["content"],
        user_id=row["user_id"],
        links=json.loads(row["links"]) if row["links"] else {},
        assistant_note=row.get("assistant_note"),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        distance=row.get("distance"),
    )


async def get_questions_query(db: Database) -> list[QuestionSchema]:
    query = f"SELECT {_QUESTION_COLUMNS} FROM question ORDER BY name ASC"  # noqa: S608
    result = await db.fetch(query)

    return [_question_from_row(row) for row in result]


async def get_question_names_query(db: Database) -> list[str]:
    result = await db.fetch("SELECT name FROM question ORDER BY name ASC")

    return [str(row["name"]) for row in result]


async def get_question_by_name_query(db: Database, name: str) -> QuestionSchema | None:
    query = "SELECT * FROM question WHERE name = $1"
    result = await db.fetchrow(query, name)

    if not result:
        return None

    return _question_from_row(result)


async def get_questions_without_embeddings_query(
    db: Database,
    model: Model,
) -> list[QuestionSchema]:
    embedding_column = embedding_column_name(model)
    predicate = dirty_embedding_predicate(model, embedding_column)
    query = (
        f"SELECT {_QUESTION_COLUMNS} FROM question "  # noqa: S608
        f"WHERE {predicate.sql} ORDER BY name ASC"
    )
    result = await db.fetch(query, *predicate.parameters)

    return [_question_from_row(row) for row in result]


async def create_question_query(
    db: Database,
    question: CreateQuestionSchema,
) -> QuestionSchema | None:
    query = """
    INSERT INTO question (name, content, user_id, links, assistant_note)
    VALUES ($1, $2, $3, $4::jsonb, $5)
    RETURNING *
    """
    result = await db.fetchrow(
        query,
        question.name,
        question.content,
        question.user_id,
        _serialize_links(question.links),
        question.assistant_note,
    )

    if not result:
        return None

    return _question_from_row(result)


async def update_question_query(
    db: Database,
    name: str,
    question: UpdateQuestionSchema,
) -> QuestionSchema | None:
    updates = question.model_dump(exclude_unset=True)

    if not updates:
        raise ValueError("No fields to update")

    invalid = set(updates) - _QUESTION_ALLOWED_COLUMNS

    if invalid:
        raise ValueError(f"Invalid column(s) for update: {invalid}")

    query = "UPDATE question SET "

    update_values = []
    for i, (key, value) in enumerate(updates.items()):
        if key == "links":
            value = _serialize_links(question.links)  # noqa: PLW2901
            query += f"{key} = ${i + 1}::jsonb, "
        else:
            query += f"{key} = ${i + 1}, "
        update_values.append(value)

    query += "updated_at = NOW()"
    query += f" WHERE name = ${len(updates) + 1} RETURNING *"

    result = await db.fetchrow(query, *update_values, name)

    if not result:
        return None

    return _question_from_row(result)


async def delete_question_query(db: Database, name: str) -> None:
    query = "DELETE FROM question WHERE name = $1"
    await db.execute(query, name)


async def get_nth_question_query(db: Database, n: int) -> QuestionSchema | None:
    query = "SELECT * FROM question ORDER BY name ASC LIMIT 1 OFFSET $1"
    result = await db.fetchrow(query, n)

    if result is None:
        return None

    return _question_from_row(result)


async def get_matching_questions(
    db: Database,
    query: str,
    limit: int = 8,
) -> list[QuestionSchema]:
    """Return FAQ rows matching any normalized lexical query token."""
    sql = """
    WITH lexical_query AS (
        SELECT websearch_to_tsquery(
            'simple',
            array_to_string(
                tsvector_to_array(to_tsvector('simple', $1)),
                ' OR '
            )
        ) AS value
    ), ranked AS (
        SELECT
            q.id,
            q.name,
            q.content,
            q.user_id,
            q.links,
            q.assistant_note,
            q.created_at,
            q.updated_at,
            ts_rank_cd(
                lexical_document.value,
                lexical_query.value
            ) AS lexical_score
        FROM question q
        CROSS JOIN lexical_query
        CROSS JOIN LATERAL (
            SELECT
                setweight(to_tsvector('simple', q.name), 'A') ||
                setweight(to_tsvector('simple', q.content), 'B') AS value
        ) AS lexical_document
        WHERE lexical_document.value @@ lexical_query.value
    )
    SELECT id, name, content, user_id, links, assistant_note, created_at, updated_at
    FROM ranked
    ORDER BY lexical_score DESC, name ASC
    LIMIT $2
    """
    result = await db.fetch(sql, query, limit)
    return [_question_from_row(row) for row in result]


async def get_questions_by_word_stems(
    db: Database,
    query: str,
    limit: int = 10,
) -> list[QuestionSchema]:
    """Rank FAQs by the query words they contain, without embeddings.

    Words match by their beginning, because Macedonian endings vary. Rare words
    count more, and a match in the title counts on top of one in the text.
    """
    sql = """
    WITH stem AS (
        SELECT DISTINCT left(word, greatest(4, length(word) - 2)) AS value
        FROM unnest(tsvector_to_array(to_tsvector('simple', $1))) AS word
        WHERE length(word) > 2
    ), faq AS (
        SELECT
            id,
            tsvector_to_array(to_tsvector('simple', name)) AS name_words,
            tsvector_to_array(to_tsvector('simple', content)) AS content_words
        FROM question
    ), hit AS (
        SELECT
            faq.id,
            stem.value AS stem,
            EXISTS (
                SELECT 1 FROM unnest(faq.name_words) AS word
                WHERE starts_with(word, stem.value)
            ) AS in_name,
            EXISTS (
                SELECT 1 FROM unnest(faq.content_words) AS word
                WHERE starts_with(word, stem.value)
            ) AS in_content
        FROM faq CROSS JOIN stem
    ), weight AS (
        SELECT
            stem,
            ln(
                count(*)::float
                / (1 + count(*) FILTER (WHERE in_name OR in_content))
            ) AS value
        FROM hit
        GROUP BY stem
    ), ranked AS (
        SELECT
            hit.id,
            sum(weight.value * (hit.in_name::int * 2 + hit.in_content::int)) AS score
        FROM hit JOIN weight USING (stem)
        GROUP BY hit.id
    )
    SELECT q.id, q.name, q.content, q.user_id, q.links, q.assistant_note,
           q.created_at, q.updated_at
    FROM ranked JOIN question q USING (id)
    WHERE ranked.score > 0
    ORDER BY ranked.score DESC, q.name ASC
    LIMIT $2
    """
    result = await db.fetch(sql, query, limit)
    return [_question_from_row(row) for row in result]


async def get_closest_questions(
    db: Database,
    embedded_query: list[float],
    model: Model,
    limit: int = 8,
    threshold: float | None = None,
) -> list[QuestionSchema]:
    embedding = embedding_vector_sql(model, embedded_query)
    predicate = current_embedding_predicate(
        model,
        embedding.column_ref,
        version_parameter=4,
    )

    if threshold is None:
        threshold = MODEL_DISTANCE_THRESHOLDS.get(model, 0.5)

    sql = f"""
    SELECT
        id,
        name,
        content,
        user_id,
        links,
        assistant_note,
        created_at,
        updated_at,
        {embedding.distance_operand} <=> {embedding.query_operand} AS distance
    FROM question
    WHERE {predicate.sql}
        AND {embedding.distance_operand} <=> {embedding.query_operand} < $3
    ORDER BY distance
    LIMIT $2
    """  # noqa: S608

    result = await db.fetch(
        sql,
        embedding_to_pgvector(embedded_query),
        limit,
        threshold,
        *predicate.parameters,
    )

    return [_question_from_row(row) for row in result]


async def fetch_question_rows_for_fill(
    db: Database,
    model: Model,
    questions: list[str] | None,
    *,
    all_questions: bool,
) -> list[Record]:
    """Return question fill inputs together with the source revision captured for writing."""
    select = "SELECT id, name, content, embedding_revision FROM question"
    if all_questions:
        return await db.fetch(select)
    if questions:
        placeholders = ",".join("$" + str(index + 1) for index in range(len(questions)))
        return await db.fetch(
            f"{select} WHERE name IN ({placeholders})",
            *questions,
        )
    embedding_column = embedding_column_name(model)
    predicate = dirty_embedding_predicate(model, embedding_column)
    return await db.fetch(
        f"{select} WHERE {predicate.sql} ORDER BY name ASC",
        *predicate.parameters,
    )
