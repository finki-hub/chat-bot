from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.constants.defaults import DEFAULT_QUERY_TRANSFORM_MODEL
from app.llms.models import QUERY_TRANSFORM_MODELS, ChatModel, parse_chat_model
from app.schemas.chat import ConversationTurn
from app.utils.language import SiteLanguage


class ChatTitleSchema(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: UUID | None = Field(
        None,
        description="Authenticated chat user id used to resolve per-user provider credentials.",
    )
    messages: list[ConversationTurn] = Field(
        min_length=1,
        max_length=4,
        description="The first conversation turns used to generate a concise title.",
    )
    language: SiteLanguage | None = Field(
        None,
        description="The language selected in the client, for a first message whose own is unclear.",
    )
    query_transform_model: ChatModel | None = Field(
        None,
        description="Optional chat-capable model override for title generation.",
    )
    provider_model: ChatModel = Field(
        DEFAULT_QUERY_TRANSFORM_MODEL,
        description="Active model whose provider should be used for automatic selection.",
    )

    @field_validator("messages")
    @classmethod
    def _must_include_user_turn(
        cls,
        value: list[ConversationTurn],
    ) -> list[ConversationTurn]:
        if not any(turn.role == "user" for turn in value):
            raise ValueError("messages must include at least one user turn")
        return value

    @field_validator("provider_model")
    @classmethod
    def _provider_must_support_title_generation(cls, value: ChatModel) -> ChatModel:
        try:
            return parse_chat_model(value, QUERY_TRANSFORM_MODELS)
        except ValueError as error:
            raise ValueError("provider_model must be a chat-capable model") from error

    @field_validator("query_transform_model")
    @classmethod
    def _override_must_support_title_generation(
        cls,
        value: ChatModel | None,
    ) -> ChatModel | None:
        if value is None:
            return None
        try:
            return parse_chat_model(value, QUERY_TRANSFORM_MODELS)
        except ValueError as error:
            raise ValueError(
                "query_transform_model must be a chat-capable model",
            ) from error

    @property
    def first_user_text(self) -> str:
        for turn in self.messages:
            if turn.role == "user":
                return turn.content
        return ""

    @property
    def transcript(self) -> str:
        return "\n".join(
            f"{'User' if turn.role == 'user' else 'Assistant'}: {turn.content}"
            for turn in self.messages
        )


class ChatTitleResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str = Field(min_length=1, max_length=60)
