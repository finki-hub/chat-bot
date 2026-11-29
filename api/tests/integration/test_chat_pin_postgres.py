import os
from datetime import datetime, timedelta
from typing import cast
from uuid import uuid4

import anyio
import pytest

from app.data.chat_persistence import (
    ChatPersistenceDatabase,
    list_conversations,
    set_conversation_pinned,
)
from app.data.connection import Database

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    DATABASE_URL is None,
    reason="set TEST_DATABASE_URL to run real-PostgreSQL chat pin tests",
)


def test_pinned_conversations_list_first_and_keep_their_recency() -> None:
    async def run() -> None:
        assert DATABASE_URL is not None
        database = Database(DATABASE_URL, min_size=1, max_size=2)
        await database.init()
        await database.run_migrations()
        db = cast(ChatPersistenceDatabase, database)

        owner_id = uuid4()
        old, new = uuid4(), uuid4()
        now = datetime.fromisoformat("2026-11-02T12:00:00+00:00")

        try:
            await database.execute(
                """
                INSERT INTO chat_user (id, provider, provider_subject)
                VALUES ($1, 'google', $2)
                """,
                owner_id,
                f"pin-owner-{owner_id}",
            )
            await database.execute(
                """
                INSERT INTO chat_conversation (id, user_id, title, updated_at)
                VALUES ($1, $3, 'Old', $4), ($2, $3, 'New', $5)
                """,
                old,
                new,
                owner_id,
                now - timedelta(days=30),
                now,
            )

            pinned = await set_conversation_pinned(
                db,
                conversation_id=old,
                user_id=owner_id,
                pinned=True,
            )
            repinned = await set_conversation_pinned(
                db,
                conversation_id=old,
                user_id=owner_id,
                pinned=True,
            )
            listed = await list_conversations(db, user_id=owner_id, limit=1)

            assert pinned is not None
            assert pinned.pinned_at is not None
            assert pinned.updated_at == now - timedelta(days=30)
            assert repinned is not None
            assert repinned.pinned_at == pinned.pinned_at
            assert [c.id for c in listed] == [old]

            unpinned = await set_conversation_pinned(
                db,
                conversation_id=old,
                user_id=owner_id,
                pinned=False,
            )
            listed = await list_conversations(db, user_id=owner_id, limit=10)

            assert unpinned is not None
            assert unpinned.pinned_at is None
            assert [c.id for c in listed] == [new, old]
        finally:
            await database.execute("DELETE FROM chat_user WHERE id = $1", owner_id)
            await database.disconnect()

    anyio.run(run)
