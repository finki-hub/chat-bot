from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import JsonValue

from app.data.chat_conversation_delete import delete_conversation, delete_conversations
from app.data.chat_credentials import (
    delete_chat_credential,
    list_chat_credentials,
    upsert_chat_credential,
)
from app.data.chat_persistence import (
    ChatMessageConflictError,
    ChatPersistenceDatabase,
    clear_active_stream_if_current,
    clear_stale_active_streams,
    create_conversation,
    get_conversation_owner,
    list_conversations,
    load_conversation,
    search_conversations,
    set_active_stream,
    set_conversation_pinned,
    update_conversation,
    upsert_message,
)
from app.data.chat_state import (
    mark_active_stream_stopped_if_current,
    mark_active_stream_streaming_if_pending,
    prune_messages_after_user_message,
    replace_assistant_message_and_prune_after,
    upsert_assistant_message_by_response_id,
)
from app.data.chat_users import upsert_chat_user
from app.data.connection import Database
from app.data.db import get_db
from app.data.discord_conversations import delete_chat_history
from app.schemas.chat_credentials import (
    OLLAMA_DEFAULT_BASE_URL,
    ChatCredentialProvider,
    ChatCredentialPublic,
    ChatCredentialUpsert,
    normalize_opencode_go_base_url,
)
from app.schemas.chat_persistence import (
    ChatConversation,
    ChatConversationCreate,
    ChatConversationUpdate,
    ChatConversationWithMessages,
    ChatMessage,
    ChatMessageRole,
    ChatMessageUpsert,
    ChatSearchResponse,
)
from app.schemas.chat_state import (
    AssistantMessageReplacementRequest,
    AssistantMessageUpsertRequest,
    ChatHistoryDeleteResponse,
    ClearStaleActiveStreamsRequest,
    ClearStaleActiveStreamsResponse,
    ConversationPinRequest,
    ConversationUpdateRequest,
    SetActiveStreamRequest,
    UserMessageUpsertRequest,
    UserScopedRequest,
)
from app.schemas.chat_user import ChatUser, ChatUserUpsert
from app.utils.auth import verify_api_key
from app.utils.settings import Settings

db_dep = Depends(get_db)
api_key_dep = Depends(verify_api_key)
UserIdQuery = Annotated[UUID, Query()]
ConversationLimitQuery = Annotated[int, Query(ge=1, le=100)]
SearchQuery = Annotated[str, Query(min_length=2, max_length=200)]
SearchLimitQuery = Annotated[int, Query(ge=1, le=50)]
SearchOffsetQuery = Annotated[int, Query(ge=0)]

router = APIRouter(
    prefix="/chat/state",
    tags=["Chat State"],
    dependencies=[db_dep, api_key_dep],
)


def _not_found() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Conversation not found",
    )


def _normalize_default_base_url(payload: ChatCredentialUpsert) -> ChatCredentialUpsert:
    if payload.provider == "opencode-go":
        return payload.model_copy(
            update={"base_url": normalize_opencode_go_base_url(payload.base_url)},
        )
    if (
        payload.provider == "ollama"
        and payload.base_url is not None
        and payload.base_url.rstrip("/") == OLLAMA_DEFAULT_BASE_URL
    ):
        return payload.model_copy(update={"base_url": None})
    return payload


def _ensure_allowed_base_url(payload: ChatCredentialUpsert, settings: Settings) -> None:
    if payload.base_url is None:
        return
    if settings.is_byok_base_url_allowed(payload.base_url):
        return
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail="Custom credential base_url is not allowed",
    )


async def _ensure_owned(
    db: ChatPersistenceDatabase,
    *,
    conversation_id: UUID,
    user_id: UUID,
) -> None:
    owner = await get_conversation_owner(db, conversation_id)
    if owner != user_id:
        raise _not_found()


@router.post(
    "/users",
    status_code=status.HTTP_200_OK,
    operation_id="upsertChatUser",
)
async def upsert_user_state(
    payload: ChatUserUpsert,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatUser:
    return await upsert_chat_user(db, payload)


@router.get(
    "/users/{user_id}/credentials",
    status_code=status.HTTP_200_OK,
    operation_id="listChatUserCredentials",
)
async def list_user_credentials_state(
    user_id: UUID,
    db: ChatPersistenceDatabase = db_dep,
) -> list[ChatCredentialPublic]:
    return await list_chat_credentials(db, user_id=user_id)


@router.put(
    "/users/{user_id}/credentials/{provider}",
    status_code=status.HTTP_200_OK,
    operation_id="upsertChatUserCredential",
)
async def upsert_user_credential_state(
    user_id: UUID,
    provider: ChatCredentialProvider,
    payload: ChatCredentialUpsert,
    request: Request,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatCredentialPublic:
    if payload.provider != provider:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Credential provider must match the route provider",
        )
    payload = _normalize_default_base_url(payload)
    settings = request.app.state.settings
    _ensure_allowed_base_url(payload, settings)
    return await upsert_chat_credential(
        db,
        user_id=user_id,
        credential=payload,
        settings=settings,
    )


@router.delete(
    "/users/{user_id}/credentials/{provider}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteChatUserCredential",
)
async def delete_user_credential_state(
    user_id: UUID,
    provider: ChatCredentialProvider,
    db: ChatPersistenceDatabase = db_dep,
) -> None:
    await delete_chat_credential(db, user_id=user_id, provider=provider)


@router.delete(
    "/users/{user_id}/history",
    status_code=status.HTTP_200_OK,
    operation_id="deleteChatUserHistory",
)
async def delete_user_history_state(
    user_id: UUID,
    db: Database = db_dep,
) -> ChatHistoryDeleteResponse:
    """Delete every stored conversation and feedback of a user, on their request."""
    deleted = await delete_chat_history(db, user_id=user_id)
    return ChatHistoryDeleteResponse(
        deleted_conversations=deleted.conversations,
        deleted_feedback=deleted.feedback,
    )


@router.post(
    "/conversations",
    status_code=status.HTTP_200_OK,
    operation_id="upsertChatStateConversation",
)
async def upsert_conversation_state(
    payload: ChatConversationCreate,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatConversation:
    owner = await get_conversation_owner(db, payload.id)
    if owner is not None and owner != payload.user_id:
        raise _not_found()
    return await create_conversation(db, payload)


@router.get(
    "/conversations",
    status_code=status.HTTP_200_OK,
    operation_id="listChatStateConversations",
)
async def list_conversation_state(
    user_id: UserIdQuery,
    limit: ConversationLimitQuery = 50,
    db: ChatPersistenceDatabase = db_dep,
) -> list[ChatConversation]:
    return await list_conversations(db, user_id=user_id, limit=limit)


@router.get(
    "/search",
    status_code=status.HTTP_200_OK,
    operation_id="searchChatState",
)
async def search_conversation_state(
    user_id: UserIdQuery,
    q: SearchQuery,
    limit: SearchLimitQuery = 20,
    offset: SearchOffsetQuery = 0,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatSearchResponse:
    query = q.strip()
    return ChatSearchResponse(
        query=query,
        results=await search_conversations(
            db,
            user_id=user_id,
            query=query,
            limit=limit,
            offset=offset,
        ),
    )


@router.delete(
    "/conversations",
    status_code=status.HTTP_200_OK,
    operation_id="deleteChatStateConversations",
)
async def delete_conversation_state_all(
    user_id: UserIdQuery,
    db: Database = db_dep,
) -> list[ChatConversation]:
    return await delete_conversations(db, user_id=user_id)


@router.get(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_200_OK,
    operation_id="loadChatStateConversation",
)
async def load_conversation_state(
    conversation_id: UUID,
    user_id: UserIdQuery,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatConversationWithMessages:
    loaded = await load_conversation(
        db,
        conversation_id=conversation_id,
        user_id=user_id,
    )
    if loaded is None:
        raise _not_found()
    return loaded


@router.patch(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_200_OK,
    operation_id="updateChatStateConversation",
)
async def update_conversation_state(
    conversation_id: UUID,
    payload: ConversationUpdateRequest,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatConversation:
    updated = await update_conversation(
        db,
        conversation_id=conversation_id,
        user_id=payload.user_id,
        update=ChatConversationUpdate(model=payload.model, title=payload.title),
    )
    if updated is None:
        raise _not_found()
    return updated


@router.put(
    "/conversations/{conversation_id}/pin",
    status_code=status.HTTP_200_OK,
    operation_id="pinChatStateConversation",
)
async def pin_conversation_state(
    conversation_id: UUID,
    payload: ConversationPinRequest,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatConversation:
    updated = await set_conversation_pinned(
        db,
        conversation_id=conversation_id,
        user_id=payload.user_id,
        pinned=payload.pinned,
    )
    if updated is None:
        raise _not_found()
    return updated


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_200_OK,
    operation_id="deleteChatStateConversation",
)
async def delete_conversation_state(
    conversation_id: UUID,
    user_id: UserIdQuery,
    db: Database = db_dep,
) -> ChatConversation:
    deleted = await delete_conversation(
        db,
        conversation_id=conversation_id,
        user_id=user_id,
    )
    if deleted is None:
        raise _not_found()
    return deleted


def _web_metadata(metadata: dict[str, JsonValue]) -> dict[str, JsonValue]:
    # Discord messages are stored elsewhere, so these endpoints only see web ones.
    return {**metadata, "interface": "web"}


@router.post(
    "/conversations/{conversation_id}/messages/user",
    status_code=status.HTTP_200_OK,
    operation_id="upsertChatStateUserMessage",
)
async def upsert_user_message_state(
    conversation_id: UUID,
    payload: UserMessageUpsertRequest,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatMessage:
    await _ensure_owned(db, conversation_id=conversation_id, user_id=payload.user_id)
    try:
        return await upsert_message(
            db,
            ChatMessageUpsert(
                id=payload.id,
                conversation_id=conversation_id,
                role=ChatMessageRole.USER,
                content=payload.content,
                metadata=_web_metadata(payload.metadata),
                parts=payload.parts,
            ),
        )
    except ChatMessageConflictError as error:
        raise _not_found() from error


@router.put(
    "/conversations/{conversation_id}/messages/assistant/{response_id}",
    status_code=status.HTTP_200_OK,
    operation_id="upsertChatStateAssistantMessage",
)
async def upsert_assistant_message_state(
    conversation_id: UUID,
    response_id: UUID,
    payload: AssistantMessageUpsertRequest,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatMessage:
    updated = await upsert_assistant_message_by_response_id(
        db,
        ChatMessageUpsert(
            id=payload.id,
            conversation_id=conversation_id,
            role=ChatMessageRole.ASSISTANT,
            content=payload.content,
            response_id=response_id,
            metadata=_web_metadata(payload.metadata),
            parts=payload.parts,
        ),
        active_stream_id=payload.active_stream_id or response_id,
        user_id=payload.user_id,
    )
    if updated is None:
        raise _not_found()
    return updated


@router.put(
    "/conversations/{conversation_id}/messages/assistant/{message_id}/replacement/{response_id}",
    status_code=status.HTTP_200_OK,
    operation_id="replaceChatStateAssistantMessage",
)
async def replace_assistant_message_state(
    conversation_id: UUID,
    message_id: UUID,
    response_id: UUID,
    payload: AssistantMessageReplacementRequest,
    db: Database = db_dep,
) -> ChatMessage:
    if message_id not in payload.retained_message_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Replacement target must be retained",
        )
    updated = await replace_assistant_message_and_prune_after(
        db,
        ChatMessageUpsert(
            id=message_id,
            conversation_id=conversation_id,
            role=ChatMessageRole.ASSISTANT,
            content=payload.content,
            response_id=response_id,
            metadata=_web_metadata(payload.metadata),
            parts=payload.parts,
        ),
        active_stream_id=payload.active_stream_id or response_id,
        retained_message_ids=payload.retained_message_ids,
        user_id=payload.user_id,
    )
    if updated is None:
        raise _not_found()
    return updated


@router.delete(
    "/conversations/{conversation_id}/messages/user/{message_id}/following",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="pruneChatStateMessagesAfterUserMessage",
)
async def prune_after_user_message_state(
    conversation_id: UUID,
    message_id: UUID,
    user_id: UserIdQuery,
    db: Database = db_dep,
) -> None:
    """Drop everything after a user message the user is about to edit and resend."""
    if not await prune_messages_after_user_message(
        db,
        conversation_id=conversation_id,
        message_id=message_id,
        user_id=user_id,
    ):
        raise _not_found()


@router.put(
    "/conversations/{conversation_id}/active-stream",
    status_code=status.HTTP_200_OK,
    operation_id="setChatStateActiveStream",
)
async def set_active_stream_state(
    conversation_id: UUID,
    payload: SetActiveStreamRequest,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatConversation:
    updated = await set_active_stream(
        db,
        conversation_id=conversation_id,
        user_id=payload.user_id,
        active_stream_id=payload.active_stream_id,
        active_response_id=payload.active_response_id,
        active_replacement_message_id=payload.active_replacement_message_id,
        active_status=payload.active_status,
    )
    if updated is None:
        raise _not_found()
    return updated


@router.delete(
    "/conversations/{conversation_id}/active-stream/{active_stream_id}",
    status_code=status.HTTP_200_OK,
    operation_id="clearChatStateActiveStreamIfCurrent",
)
async def clear_active_stream_state(
    conversation_id: UUID,
    active_stream_id: UUID,
    user_id: UserIdQuery,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatConversation:
    updated = await clear_active_stream_if_current(
        db,
        conversation_id=conversation_id,
        user_id=user_id,
        active_stream_id=active_stream_id,
    )
    if updated is None:
        raise _not_found()
    return updated


@router.post(
    "/conversations/{conversation_id}/active-stream/{active_stream_id}/streaming",
    status_code=status.HTTP_200_OK,
    operation_id="markChatStateActiveStreamStreamingIfPending",
)
async def mark_active_stream_streaming_state(
    conversation_id: UUID,
    active_stream_id: UUID,
    payload: UserScopedRequest,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatConversation:
    updated = await mark_active_stream_streaming_if_pending(
        db,
        conversation_id=conversation_id,
        user_id=payload.user_id,
        active_stream_id=active_stream_id,
    )
    if updated is None:
        raise _not_found()
    return updated


@router.post(
    "/conversations/{conversation_id}/active-stream/{active_stream_id}/stop",
    status_code=status.HTTP_200_OK,
    operation_id="stopChatStateActiveStreamIfCurrent",
)
async def stop_active_stream_state(
    conversation_id: UUID,
    active_stream_id: UUID,
    payload: UserScopedRequest,
    db: ChatPersistenceDatabase = db_dep,
) -> ChatConversation:
    updated = await mark_active_stream_stopped_if_current(
        db,
        conversation_id=conversation_id,
        user_id=payload.user_id,
        active_stream_id=active_stream_id,
    )
    if updated is None:
        raise _not_found()
    return updated


@router.post(
    "/active-streams/clear-stale",
    status_code=status.HTTP_200_OK,
    operation_id="clearStaleChatStateActiveStreams",
)
async def clear_stale_active_stream_state(
    payload: ClearStaleActiveStreamsRequest,
    db: ChatPersistenceDatabase = db_dep,
) -> ClearStaleActiveStreamsResponse:
    cleared_count = await clear_stale_active_streams(
        db,
        stale_before=payload.stale_before,
    )
    return ClearStaleActiveStreamsResponse(cleared_count=cleared_count)
