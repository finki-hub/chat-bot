from collections.abc import Iterator
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool

from app.llms.agents import create_agent_token_generator
from app.llms.prompts import language_reminder
from app.llms.tools import agent_middleware, agent_request_tools


@pytest.mark.parametrize(
    ("question", "earlier", "language"),
    [
        ("Kur është provimi i Kalkulus 2 në janar 2027?", (), "Albanian"),
        ("Ocak 2027'de Kalkulus 2 sınavı ne zaman?", (), "Turkish"),
        ("Кога е испитот по Калкулус 2?", ("Please answer in English.",), "English"),
        ("Кога е испитот по Калкулус 2?", (), None),
        ("koga e ispitot po kalkulus 2", (), None),
        ("315?", (), None),
        ("Kur është provimi? Përgjigju në maqedonisht.", (), None),
    ],
)
def test_the_reminder_names_only_a_certain_other_language(
    question: str, earlier: tuple[str, ...], language: str | None
) -> None:
    reminder = language_reminder(question, earlier)

    if language is None:
        assert reminder is None
    else:
        assert reminder is not None
        assert f"in {language}" in reminder


@tool
def list_exams() -> str:
    """Exams."""
    return "Калкулус 2, 20 јануари"


class _OneToolModel(GenericFakeChatModel):
    """Calls the tool once, then answers, and keeps the messages of each call."""

    seen: list[list[BaseMessage]]

    def bind_tools(self, tools: Any, **_kwargs: Any) -> Any:  # noqa: ANN401, ARG002
        return self

    def _stream(
        self,
        messages: list[BaseMessage],
        *_args: Any,
        **_kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        self.seen.append(messages)
        if len(self.seen) > 1:
            yield ChatGenerationChunk(message=AIMessageChunk(content="Më 20 janar."))
            return
        call = tool_call_chunk(name="list_exams", args="{}", id="1", index=0)
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", tool_call_chunks=[call])
        )


@pytest.mark.anyio
@pytest.mark.parametrize("reminder", ["In Albanian.", None])
async def test_the_reminder_follows_the_tool_results(reminder: str | None) -> None:
    model = _OneToolModel(messages=iter(()), seen=[])
    with agent_request_tools([], language_reminder=reminder):
        agent = create_agent(model, [list_exams], middleware=agent_middleware())

    async for _ in create_agent_token_generator(agent, [HumanMessage("Kur?")]):
        pass

    first, second = model.seen
    assert [message.type for message in first] == ["human"]
    after_question = [message.type for message in second[1:]]
    assert after_question == ["ai", "tool", *(["human"] if reminder else [])]
    if reminder:
        assert second[-1].content == reminder
