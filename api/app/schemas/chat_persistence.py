from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

_BLANK_MESSAGE = "must not be blank or whitespace-only"

type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
)


class ActiveStreamStatus(StrEnum):
    PENDING = "pending"
    STREAMING = "streaming"
    COMPLETED = "completed"
    STOPPED = "stopped"
    ERROR = "error"


class ChatMessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ChatConversationCreate(BaseModel):
    id: UUID = Field(description="Stable web conversation id minted by the BFF")
    user_id: UUID = Field(
        description="API-owned user id that owns the conversation",
    )
    model: str | None = Field(
        default=None,
        description="Selected inference model, if known",
    )
    title: str | None = Field(default=None, description="Display title, if known")

    @field_validator("model", "title")
    @classmethod
    def _strip_present_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError(_BLANK_MESSAGE)
        return stripped


class ChatConversationUpdate(BaseModel):
    model: str | None = Field(
        default=None,
        description="Selected inference model, if known",
    )
    title: str | None = Field(default=None, description="Display title, if known")
    active_status: ActiveStreamStatus | None = Field(default=None)

    @field_validator("model", "title")
    @classmethod
    def _strip_present_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError(_BLANK_MESSAGE)
        return stripped


class ChatConversation(BaseModel):
    id: UUID
    user_id: UUID
    active_stream_id: UUID | None = None
    active_response_id: UUID | None = None
    active_replacement_message_id: UUID | None = None
    active_status: ActiveStreamStatus | None = None
    model: str | None = None
    title: str | None = None
    pinned_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class ChatConversationShare(BaseModel):
    share_token: UUID


class ChatMessageUpsert(BaseModel):
    id: UUID
    conversation_id: UUID
    role: ChatMessageRole
    content: str = Field(min_length=1)
    response_id: UUID | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    parts: list[JsonValue] | None = None

    @field_validator("content")
    @classmethod
    def _strip_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError(_BLANK_MESSAGE)
        return stripped


class ChatMessage(BaseModel):
    id: UUID
    conversation_id: UUID
    role: ChatMessageRole
    content: str
    response_id: UUID | None = None
    metadata: dict[str, JsonValue]
    parts: list[JsonValue] | None = None
    created_at: datetime
    updated_at: datetime


class ChatConversationWithMessages(BaseModel):
    conversation: ChatConversation
    messages: list[ChatMessage]


class ChatSearchMessage(BaseModel):
    id: UUID
    role: ChatMessageRole
    created_at: datetime


class ChatSearchResult(BaseModel):
    conversation_id: UUID
    conversation_title: str | None
    conversation_updated_at: datetime
    message: ChatSearchMessage | None
    snippet: str | None


class ChatSearchResponse(BaseModel):
    query: str
    results: list[ChatSearchResult]
