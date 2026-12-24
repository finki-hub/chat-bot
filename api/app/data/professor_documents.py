# mypy: disable-error-code="arg-type"

import json

from asyncpg import Record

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
from app.utils.database import embedding_to_pgvector


async def upsert_professor_document(
    db: Database,
    *,
    external_id: str,
    title: str,
    abstract: str | None,
    year: int | None,
    topics: list[str],
    canonical_authors: list[str],
    sources: list[str],
) -> str:
    query = """
    INSERT INTO professor_document (
        external_id, title, abstract, year, topics, canonical_authors, sources
    )
    VALUES ($1, $2, $3, $4, $5, $6, $7)
    ON CONFLICT (external_id) DO UPDATE SET
        title = EXCLUDED.title,
        abstract = EXCLUDED.abstract,
        year = EXCLUDED.year,
        topics = EXCLUDED.topics,
        canonical_authors = EXCLUDED.canonical_authors,
        sources = EXCLUDED.sources,
        updated_at = NOW()
    RETURNING external_id
    """
    result = await db.fetchval(
        query,
        external_id,
        title,
        abstract,
        year,
        json.dumps(topics, ensure_ascii=False),
        json.dumps(canonical_authors, ensure_ascii=False),
        json.dumps(sources, ensure_ascii=False),
    )
    return str(result)


async def fetch_professor_document_rows_for_fill(
    db: Database,
    model: Model,
) -> list[Record]:
    predicate = dirty_embedding_predicate(model, embedding_column_name(model))
    return await db.fetch(
        f"SELECT id, title, abstract, embedding_revision FROM professor_document WHERE {predicate.sql} ORDER BY external_id ASC",  # ruff: ignore[S608] -- predicate comes from a closed model mapping
        *predicate.parameters,
    )


async def get_all_paper_authors(db: Database) -> list[list[str]]:
    rows = await db.fetch("SELECT canonical_authors FROM professor_document")
    out: list[list[str]] = []
    for row in rows:
        authors = row["canonical_authors"]
        if isinstance(authors, str):
            authors = json.loads(authors)
        out.append(list(authors or []))
    return out


async def get_paper_author_names(db: Database) -> list[str]:
    rows = await db.fetch(
        """
        SELECT DISTINCT jsonb_array_elements_text(canonical_authors) AS name
        FROM professor_document
        """,
    )
    return [row["name"] for row in rows]


async def get_professor_documents_by_authors(
    db: Database,
    authors: list[str],
) -> list[tuple[str, str, int | None, list[str]]]:
    """The papers of any of the authors as (id, title, year, authors), newest first."""
    rows = await db.fetch(
        """
        SELECT external_id, title, year, canonical_authors
        FROM professor_document
        WHERE canonical_authors ?| $1::text[]
        ORDER BY year DESC NULLS LAST, title, external_id
        """,
        authors,
    )
    return [
        (
            row["external_id"],
            row["title"],
            row["year"],
            json.loads(row["canonical_authors"])
            if isinstance(row["canonical_authors"], str)
            else list(row["canonical_authors"]),
        )
        for row in rows
    ]


async def get_closest_professor_documents(
    db: Database,
    embedded_query: list[float],
    model: Model,
    limit: int = 50,
    threshold: float | None = None,
    *,
    published_through: int | None = None,
) -> list[Record]:
    embedding = embedding_vector_sql(model, embedded_query)
    predicate = current_embedding_predicate(
        model,
        embedding.column_ref,
        version_parameter=4,
    )
    if threshold is None:
        threshold = MODEL_DISTANCE_THRESHOLDS.get(model, 0.5)

    args: list[object] = [
        embedding_to_pgvector(embedded_query),
        limit,
        threshold,
        *predicate.parameters,
    ]
    year_clause = ""
    order_by = "distance"
    if published_through is not None:
        args.append(published_through)
        year_clause = f"AND (year IS NULL OR year <= ${len(args)})"
        # An approximate index scan would filter too late and return too few rows.
        order_by = f"({embedding.distance_operand} <=> {embedding.query_operand}) + 0"

    # ruff: ignore[S608] -- fragments come from closed model mappings
    sql = f"""
    SELECT
        external_id,
        title,
        year,
        canonical_authors,
        {embedding.distance_operand} <=> {embedding.query_operand} AS distance
    FROM professor_document
    WHERE {predicate.sql}
        AND {embedding.distance_operand} <=> {embedding.query_operand} < $3
        {year_clause}
    ORDER BY {order_by}
    LIMIT $2
    """

    return await db.fetch(sql, *args)
