import json
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import UTC, datetime
from uuid import uuid4


class FakeChatDatabase:
    def __init__(self) -> None:
        self.conversations: dict[object, dict[str, object]] = {}
        self.feedback: dict[tuple[object, object, object], dict[str, object]] = {}
        self.messages: dict[object, dict[str, object]] = {}
        self.users: dict[tuple[object, object], dict[str, object]] = {}
        self.credentials: dict[tuple[object, object], dict[str, object]] = {}
        self.tombstones: set[object] = set()
        self.retrieval_gaps: set[object] = set()
        self.now = datetime(2026, 7, 7, tzinfo=UTC)

    @asynccontextmanager
    async def transaction(self):
        snapshot = deepcopy(
            (
                self.conversations,
                self.messages,
                self.feedback,
                self.users,
                self.tombstones,
            )
        )
        try:
            yield self
        except BaseException:
            (
                self.conversations,
                self.messages,
                self.feedback,
                self.users,
                self.tombstones,
            ) = snapshot
            raise

    async def fetchrow(self, query: str, *args: object) -> dict[str, object] | None:
        if "SELECT * FROM chat_user WHERE id = $1 FOR NO KEY UPDATE" in query:
            (user_id,) = args
            account = next(
                (user for user in self.users.values() if user["id"] == user_id), None
            )
            if account is not None:
                return account
            # Existing state fixtures predate explicit account seeding.
            if any(row["user_id"] == user_id for row in self.conversations.values()):
                return {
                    "id": user_id,
                    "provider": "google",
                    "provider_subject": str(user_id),
                    "history_generation": 0,
                }
            return None
        if "SELECT id FROM chat_conversation" in query and "FOR UPDATE" in query:
            conversation_id, user_id, active_stream_id = args
            conversation = self._owned_conversation(conversation_id, user_id)
            if (
                conversation is None
                or conversation["active_stream_id"] != active_stream_id
            ):
                return None
            return conversation
        if "UPDATE chat_message\n" in query:
            message_id, conversation_id, content, response_id, metadata, parts = args
            target = self.messages.get(message_id)
            if target is None or target["conversation_id"] != conversation_id:
                return None
            target.update(
                content=content,
                response_id=response_id,
                metadata=metadata,
                parts=parts,
                updated_at=self.now,
            )
            return target
        if "INSERT INTO chat_user (" in query:
            provider, provider_subject, email, name, avatar_url = args
            user_key = (provider, provider_subject)
            current = self.users.get(user_key)
            if current is None:
                current = {
                    "id": uuid4(),
                    "provider": provider,
                    "provider_subject": provider_subject,
                    "email": email,
                    "name": name,
                    "avatar_url": avatar_url,
                    "created_at": self.now,
                    "updated_at": self.now,
                }
                self.users[user_key] = current
                return current
            current["email"] = email
            current["name"] = name
            current["avatar_url"] = avatar_url
            current["updated_at"] = self.now
            return current

        if "INSERT INTO chat_user_credential" in query:
            user_id, provider, encrypted_api_key, base_url = args
            credential_key = (user_id, provider)
            current = self.credentials.get(credential_key)
            if current is None:
                current = {
                    "user_id": user_id,
                    "provider": provider,
                    "encrypted_api_key": encrypted_api_key,
                    "base_url": base_url,
                    "created_at": self.now,
                    "updated_at": self.now,
                }
                self.credentials[credential_key] = current
                return current
            current["encrypted_api_key"] = encrypted_api_key
            current["base_url"] = base_url
            current["updated_at"] = self.now
            return current

        if "FROM chat_user_credential" in query and "encrypted_api_key" in query:
            user_id, provider = args
            return self.credentials.get((user_id, provider))

        if "SELECT" in query and "assistant.content AS answer_text" in query:
            response_id, user_id = args
            for assistant in self.messages.values():
                conversation = self.conversations.get(assistant["conversation_id"])
                if (
                    assistant["response_id"] != response_id
                    or assistant["role"] != "assistant"
                    or conversation is None
                    or str(conversation["user_id"]) != user_id
                ):
                    continue
                prior_questions = [
                    message
                    for message in self.messages.values()
                    if message["conversation_id"] == assistant["conversation_id"]
                    and message["role"] == "user"
                    and self._created_at(message) <= self._created_at(assistant)
                ]
                question = max(prior_questions, key=self._created_at, default=None)
                metadata = assistant["metadata"]
                parsed = json.loads(metadata) if isinstance(metadata, str) else metadata
                inference_model = None
                if isinstance(parsed, dict):
                    inference_model = parsed.get("inferenceModel")
                return {
                    "answer_text": assistant["content"],
                    "inference_model": inference_model,
                    "question_text": None if question is None else question["content"],
                }
            return None

        if "INSERT INTO feedback" in query:
            (
                response_id,
                client,
                user_id,
                feedback_type,
                client_ref,
                channel_id,
                guild_id,
                question_text,
                answer_text,
                inference_model,
                embeddings_model,
                query_transform_model,
            ) = args
            feedback_key = (response_id, client, user_id)
            current = self.feedback.get(feedback_key)
            if current is None:
                current = {
                    "id": uuid4(),
                    "response_id": response_id,
                    "client": client,
                    "user_id": user_id,
                    "feedback_type": feedback_type,
                    "client_ref": client_ref,
                    "channel_id": channel_id,
                    "guild_id": guild_id,
                    "question_text": question_text,
                    "answer_text": answer_text,
                    "inference_model": inference_model,
                    "embeddings_model": embeddings_model,
                    "query_transform_model": query_transform_model,
                    "created_at": self.now,
                    "updated_at": self.now,
                }
                self.feedback[feedback_key] = current
            else:
                current["feedback_type"] = feedback_type
                current["updated_at"] = self.now
            return current

        if "UPDATE chat_message AS assistant" in query:
            response_id, user_id, feedback_type = args
            for assistant in self.messages.values():
                conversation = self.conversations.get(assistant["conversation_id"])
                if (
                    assistant["response_id"] != response_id
                    or assistant["role"] != "assistant"
                    or conversation is None
                    or str(conversation["user_id"]) != user_id
                ):
                    continue
                metadata = assistant["metadata"]
                parsed = json.loads(metadata) if isinstance(metadata, str) else metadata
                if not isinstance(parsed, dict):
                    parsed = {}
                parsed["feedback"] = feedback_type
                assistant["metadata"] = parsed
                assistant["updated_at"] = self.now
                return {"id": assistant["id"]}
            return None

        if "INSERT INTO chat_conversation" in query:
            conversation_id, user_id, model, title = args
            inserted = self._conversation_row(
                conversation_id=conversation_id,
                user_id=user_id,
                active_stream_id=None,
                active_response_id=None,
                active_replacement_message_id=None,
                active_status=None,
                model=model,
                title=title,
                updated_at=self.now,
            )
            self.conversations[conversation_id] = inserted
            return inserted

        if (
            "UPDATE chat_conversation" in query
            and "SET active_stream_id = NULL" in query
        ):
            conversation_id, user_id, active_stream_id = args
            current = self._owned_conversation(conversation_id, user_id)
            if current is None or current["active_stream_id"] != active_stream_id:
                return None
            current["active_stream_id"] = None
            current["active_response_id"] = None
            current["active_replacement_message_id"] = None
            current["active_status"] = None
            current["updated_at"] = self.now
            return current

        if "UPDATE chat_conversation" in query and "SET active_stream_id = $3" in query:
            (
                conversation_id,
                user_id,
                active_stream_id,
                active_response_id,
                active_replacement_message_id,
                status,
            ) = args
            current = self._owned_conversation(conversation_id, user_id)
            if current is None:
                return None
            current["active_stream_id"] = active_stream_id
            current["active_response_id"] = active_response_id
            current["active_replacement_message_id"] = active_replacement_message_id
            current["active_status"] = status
            current["updated_at"] = self.now
            return current

        if (
            "UPDATE chat_conversation" in query
            and "active_status = 'streaming'" in query
        ):
            conversation_id, user_id, active_stream_id = args
            current = self._owned_conversation(conversation_id, user_id)
            if (
                current is None
                or current["active_stream_id"] != active_stream_id
                or current["active_status"] != "pending"
            ):
                return None
            current["active_status"] = "streaming"
            current["updated_at"] = self.now
            return current

        if "UPDATE chat_conversation" in query and "active_status = 'stopped'" in query:
            conversation_id, user_id, active_stream_id = args
            current = self._owned_conversation(conversation_id, user_id)
            if current is None or current["active_stream_id"] != active_stream_id:
                return None
            current["active_status"] = "stopped"
            current["updated_at"] = self.now
            return current

        if "UPDATE chat_conversation" in query and "SET pinned_at" in query:
            conversation_id, user_id, pinned = args
            current = self._owned_conversation(conversation_id, user_id)
            if current is None:
                return None
            if not pinned:
                current["pinned_at"] = None
            elif current["pinned_at"] is None:
                current["pinned_at"] = self.now
            return current

        if "UPDATE chat_conversation" in query and "model = COALESCE" in query:
            conversation_id, user_id, model, title, status = args
            current = self._owned_conversation(conversation_id, user_id)
            if current is None:
                return None
            if model is not None:
                current["model"] = model
            if title is not None:
                current["title"] = title
            if status is not None:
                current["active_status"] = status
            current["updated_at"] = self.now
            return current

        if "SELECT user_id FROM chat_conversation" in query:
            (conversation_id,) = args
            current = self.conversations.get(conversation_id)
            return None if current is None else {"user_id": current["user_id"]}

        if "SELECT * FROM chat_conversation" in query:
            conversation_id, user_id = args
            return self._owned_conversation(conversation_id, user_id)

        if "DELETE FROM chat_conversation" in query:
            conversation_id, user_id = args
            current = self._owned_conversation(conversation_id, user_id)
            if current is None:
                return None
            deleted = self.conversations.pop(conversation_id)
            stale_message_ids = [
                message_id
                for message_id, message in self.messages.items()
                if message["conversation_id"] == conversation_id
            ]
            for message_id in stale_message_ids:
                del self.messages[message_id]
            return deleted

        if "ON CONFLICT (conversation_id, response_id)" in query:
            if "FOR UPDATE OF conversation" not in query:
                raise AssertionError("assistant upsert must lock stream ownership")
            (
                conversation_id,
                response_id,
                message_id,
                content,
                metadata_json,
                parts_json,
                user_id,
                active_stream_id,
            ) = args
            conversation = self._owned_conversation(conversation_id, user_id)
            if (
                conversation is None
                or conversation["active_stream_id"] != active_stream_id
            ):
                return None
            for existing in self.messages.values():
                if (
                    existing["conversation_id"] == conversation_id
                    and existing["response_id"] == response_id
                    and existing["role"] == "assistant"
                ):
                    existing["content"] = content
                    existing["metadata"] = metadata_json
                    existing["parts"] = parts_json
                    existing["updated_at"] = self.now
                    return existing
            inserted_assistant = {
                "id": message_id,
                "conversation_id": conversation_id,
                "role": "assistant",
                "content": content,
                "response_id": response_id,
                "metadata": metadata_json,
                "parts": parts_json,
                "created_at": self.now,
                "updated_at": self.now,
            }
            self.messages[message_id] = inserted_assistant
            return inserted_assistant

        if "INSERT INTO chat_message" in query:
            (
                message_id,
                conversation_id,
                role,
                content,
                response_id,
                metadata_json,
                parts_json,
            ) = args
            current_message = self.messages.get(message_id)
            if current_message is None:
                inserted_message = {
                    "id": message_id,
                    "conversation_id": conversation_id,
                    "role": role,
                    "content": content,
                    "response_id": response_id,
                    "metadata": metadata_json,
                    "parts": parts_json,
                    "created_at": self.now,
                    "updated_at": self.now,
                }
                self.messages[message_id] = inserted_message
                return inserted_message
            if (
                current_message["conversation_id"] != conversation_id
                or current_message["role"] != role
                or current_message["response_id"] != response_id
            ):
                return None
            current_message["role"] = role
            current_message["content"] = content
            current_message["response_id"] = response_id
            current_message["metadata"] = metadata_json
            current_message["parts"] = parts_json
            current_message["updated_at"] = self.now
            return current_message

        msg = f"Unhandled fetchrow query: {query}"
        raise AssertionError(msg)

    async def fetch(self, query: str, *args: object) -> list[dict[str, object]]:
        if "SELECT stored.id FROM feedback AS stored" in query:
            return []
        if "FROM chat_message" in query and "id = $2 OR" in query:
            conversation_id, target_id, retained_ids = args
            assert isinstance(retained_ids, list)
            return [
                row
                for row in self.messages.values()
                if row["conversation_id"] == conversation_id
                and (row["id"] == target_id or row["id"] not in retained_ids)
            ]
        if "FROM chat_conversation" in query and "FOR UPDATE" in query:
            user_id, conversation_id = args
            return [
                row
                for row in self.conversations.values()
                if row["user_id"] == user_id
                and (conversation_id is None or row["id"] == conversation_id)
            ]
        if "FROM chat_message" in query and "FOR UPDATE" in query:
            (conversation_ids,) = args
            assert isinstance(conversation_ids, list)
            return [
                row
                for row in self.messages.values()
                if row["conversation_id"] in conversation_ids
            ]
        if "FROM chat_user_credential" in query:
            (user_id,) = args
            rows = [
                row for row in self.credentials.values() if row["user_id"] == user_id
            ]
            return sorted(rows, key=lambda row: str(row["provider"]))

        if "DELETE FROM chat_conversation" in query:
            conversation_ids, user_id = args
            assert isinstance(conversation_ids, list)
            deleted = [
                row
                for row in self.conversations.values()
                if row["user_id"] == user_id and row["id"] in conversation_ids
            ]
            deleted_ids = {row["id"] for row in deleted}
            for conversation_id in deleted_ids:
                del self.conversations[conversation_id]
            stale_message_ids = [
                message_id
                for message_id, message in self.messages.items()
                if message["conversation_id"] in deleted_ids
            ]
            for message_id in stale_message_ids:
                del self.messages[message_id]
            return deleted

        if "WHERE user_id = $1" in query:
            user_id = args[0]
            limit = args[1]
            if not isinstance(limit, int):
                raise AssertionError("conversation list limit must be int")
            rows = [
                row for row in self.conversations.values() if row["user_id"] == user_id
            ]
            by_recency = sorted(rows, key=self._updated_at, reverse=True)
            pinned = sorted(
                (row for row in by_recency if row["pinned_at"] is not None),
                key=self._pinned_at,
                reverse=True,
            )
            unpinned = [row for row in by_recency if row["pinned_at"] is None]
            return [*pinned, *unpinned][:limit]

        if "FROM chat_message" in query:
            (conversation_id,) = args
            rows = [
                row
                for row in self.messages.values()
                if row["conversation_id"] == conversation_id
            ]
            return sorted(rows, key=self._created_at)

        msg = f"Unhandled fetch query: {query}"
        raise AssertionError(msg)

    async def fetchval(self, query: str, *args: object, column: int = 0) -> int:
        if "WITH cleared AS" not in query:
            msg = f"Unhandled fetchval query: {query}"
            raise AssertionError(msg)
        (stale_before,) = args
        if not isinstance(stale_before, datetime):
            raise TypeError("stale cutoff must be datetime")
        cleared = 0
        for row in self.conversations.values():
            if (
                row["active_stream_id"] is not None
                and self._updated_at(row) < stale_before
            ):
                row["active_stream_id"] = None
                row["active_response_id"] = None
                row["active_replacement_message_id"] = None
                row["active_status"] = None
                cleared += 1
        return cleared

    async def execute(self, query: str, *args: object) -> str:
        if "UPDATE chat_user SET history_generation" in query:
            for user in self.users.values():
                if user["id"] == args[0]:
                    generation = user.get("history_generation", 0)
                    assert isinstance(generation, int)
                    user["history_generation"] = generation + 1
            return "UPDATE 1"
        if "DELETE FROM retrieval_gap" in query:
            (conversation_ids,) = args
            assert isinstance(conversation_ids, list)
            gap_response_ids = {
                row["response_id"]
                for row in self.messages.values()
                if row["conversation_id"] in conversation_ids
                and row["role"] == "assistant"
            }
            deleted_gaps = self.retrieval_gaps & gap_response_ids
            self.retrieval_gaps -= deleted_gaps
            return f"DELETE {len(deleted_gaps)}"
        if "INSERT INTO chat_conversation_tombstone" in query:
            assert isinstance(args[0], list)
            self.tombstones.update(args[0])
            return "INSERT 0 1"
        if "DELETE FROM chat_message" in query:
            conversation_id, retained_ids = args
            assert isinstance(retained_ids, list)
            deleted_message_ids = [
                key
                for key, row in self.messages.items()
                if row["conversation_id"] == conversation_id and key not in retained_ids
            ]
            for key in deleted_message_ids:
                del self.messages[key]
            return f"DELETE {len(deleted_message_ids)}"
        if "DELETE FROM feedback" in query and "response_id = ANY($2" in query:
            user_id, response_ids = args
            assert isinstance(response_ids, list)
            deleted_feedback_keys = [
                key
                for key in self.feedback
                if key[0] in response_ids and key[1:] == ("web", user_id)
            ]
            for key in deleted_feedback_keys:
                del self.feedback[key]
            return f"DELETE {len(deleted_feedback_keys)}"
        if query == "SET TRANSACTION ISOLATION LEVEL READ COMMITTED":
            return "SET"
        if "DELETE FROM feedback" in query:
            conversation_ids, user_id, *authored = args
            assert isinstance(conversation_ids, list)
            response_ids = {
                row["response_id"]
                for row in self.messages.values()
                if row["conversation_id"] in conversation_ids
                and row["response_id"] is not None
            }
            discord_response_ids = set()
            for row in self.messages.values():
                metadata = row["metadata"]
                if isinstance(metadata, str):
                    metadata = json.loads(metadata)
                if (
                    row["conversation_id"] in conversation_ids
                    and row["role"] == "assistant"
                    and isinstance(metadata, dict)
                    and metadata.get("interface") == "discord"
                ):
                    discord_response_ids.add(row["response_id"])
            deleted_conversation_feedback_keys = [
                key
                for key in self.feedback
                if (
                    (key[0] in response_ids and key[1:] == ("web", user_id))
                    or (key[0] in discord_response_ids and key[1] == "discord")
                    or (
                        authored
                        and authored[0]
                        and (
                            key[1:] == ("web", user_id)
                            or (
                                authored[1] == "discord"
                                and key[1:] == ("discord", authored[2])
                            )
                        )
                    )
                )
            ]
            for key in deleted_conversation_feedback_keys:
                del self.feedback[key]
            return f"DELETE {len(deleted_conversation_feedback_keys)}"
        if "DELETE FROM chat_user_credential" in query:
            user_id, provider = args
            self.credentials.pop((user_id, provider), None)
            return "DELETE 1"

        msg = f"Unhandled execute query: {query}"
        raise AssertionError(msg)

    def _created_at(self, row: dict[str, object]) -> datetime:
        created_at = row["created_at"]
        if not isinstance(created_at, datetime):
            raise TypeError("created_at must be datetime")
        return created_at

    def _pinned_at(self, row: dict[str, object]) -> datetime:
        pinned_at = row["pinned_at"]
        if not isinstance(pinned_at, datetime):
            raise TypeError("pinned_at must be datetime")
        return pinned_at

    def _updated_at(self, row: dict[str, object]) -> datetime:
        updated_at = row["updated_at"]
        if not isinstance(updated_at, datetime):
            raise TypeError("updated_at must be datetime")
        return updated_at

    def _conversation_row(
        self,
        *,
        conversation_id: object,
        user_id: object,
        active_stream_id: object,
        active_response_id: object,
        active_replacement_message_id: object,
        active_status: object,
        model: object,
        title: object,
        updated_at: datetime,
    ) -> dict[str, object]:
        return {
            "id": conversation_id,
            "user_id": user_id,
            "active_stream_id": active_stream_id,
            "active_response_id": active_response_id,
            "active_replacement_message_id": active_replacement_message_id,
            "active_status": active_status,
            "model": model,
            "title": title,
            "pinned_at": None,
            "created_at": self.now,
            "updated_at": updated_at,
        }

    def _owned_conversation(
        self,
        conversation_id: object,
        user_id: object,
    ) -> dict[str, object] | None:
        current = self.conversations.get(conversation_id)
        if current is None or current["user_id"] != user_id:
            return None
        return current
