import logging
from datetime import UTC, datetime

from fastapi.responses import StreamingResponse

from app.data.connection import Database
from app.data.web_search_usage import reserve_web_search
from app.llms.agents import SearchAttempt, StreamObservation
from app.llms.models import model_id
from app.llms.prompts import (
    AGENT_ANNOUNCEMENTS_PROMPT,
    AGENT_CALENDAR_PROMPT,
    AGENT_COURSES_PROMPT,
    AGENT_ELECTIVES_PROMPT,
    AGENT_PAYMENTS_PROMPT,
    AGENT_SEARCH_TOOLS_PROMPT,
    AGENT_STAFF_PROMPT,
    AGENT_WEB_SEARCH_PROMPT,
    DEFAULT_AGENT_SYSTEM_PROMPT,
    build_user_agent_prompt,
    language_reminder,
    markdown_instructions,
    to_history_messages,
)
from app.llms.provider_credentials import LlmProviderCredentials
from app.llms.publication_tools import build_publication_tools
from app.llms.recommendation_tools import build_recommendation_tools
from app.llms.retrieval_result import CitationRefs, strip_citation_markers
from app.llms.search_tools import KnowledgeSearch
from app.llms.streams import stream_response_with_agent
from app.llms.tools import (
    MAX_SEARCHES_PER_ANSWER,
    agent_request_tools,
    get_agent_tools,
)
from app.llms.web_search import MAX_WEB_SEARCHES_PER_ANSWER, WebSearch
from app.schemas.chat import ChatSchema
from app.schemas.chat_credentials import ChatCredentialSecret
from app.utils.settings import Settings

logger = logging.getLogger(__name__)

settings = Settings()

PROMPT_SEPARATOR = "\n\n"
AGENT_SEARCH_CONTEXT = "Изворите не се пребарани однапред; пребарај ги со алатката."
NO_SOURCES = "Не можев да пронајдам релевантни информации во базата на податоци."
ANNOUNCEMENTS_TOOL_NAME = "search_announcements"
STAFF_TOOL_NAME = "get_staff"
COURSE_TOOL_NAME = "get_course"
QUERY_TOOL_NAME = "query_data"
PAYMENTS_TOOL_NAME = "list_payments"
CALENDAR_TOOL_NAME = "academic_calendar"


async def _tool_names() -> set[str]:
    try:
        tools = await get_agent_tools()
    except Exception:  # ruff: ignore[BLE001] -- the agent reports tool loading failures itself
        return set()
    return {tool.name for tool in tools}


async def handle_chat(
    payload: ChatSchema,
    context: str,
    *,
    observation: StreamObservation | None = None,
    db: Database | None = None,
    inference_credential: ChatCredentialSecret | None = None,
    upstream_model: str | None = None,
    conversation_id: str | None = None,
    max_tokens: int | None = None,
    retrieval_credentials: LlmProviderCredentials | None = None,
) -> StreamingResponse:
    """
    Handle chat using an agent with MCP tool support.
    Falls back to regular streaming if no tools are available.
    """
    logger.info(
        "Handling chat for user prompt length: '%d' with model: %s",
        len(payload.query),
        model_id(payload.inference_model),
    )

    interface_format = markdown_instructions(payload.interface)
    tool_rules = [
        AGENT_SEARCH_TOOLS_PROMPT.replace(
            "{max_searches}",
            str(MAX_SEARCHES_PER_ANSWER),
        ),
    ]
    turns = payload.capped_history(settings.CHAT_HISTORY_MAX_TURNS)
    earlier_questions = [turn.content for turn in turns if turn.role == "user"]
    user_prompt = build_user_agent_prompt(
        PROMPT_SEPARATOR.join([context, AGENT_SEARCH_CONTEXT]),
        payload.query,
        payload.language,
        earlier_questions,
    )
    history = to_history_messages(
        [
            (
                turn.role,
                turn.content
                if turn.role == "user"
                else strip_citation_markers(turn.content),
            )
            for turn in turns
        ],
    )

    tools = (
        [*build_recommendation_tools(db), *build_publication_tools(db)]
        if db is not None
        else []
    )
    # Only the web client turns `[N]` markers into links to its sources.
    citations = CitationRefs() if payload.interface == "web" else None
    search = (
        KnowledgeSearch(
            db,
            payload.embeddings_model,
            retrieval_credentials,
            citations,
        )
        if db is not None
        else None
    )
    if search is not None:
        tools.extend(search.tools())
    # The daily budget lives in the database, so without one there is no web search.
    if (
        payload.web_search
        and db is not None
        and settings.EXA_API_KEY is not None
        and settings.WEB_SEARCH_DOMAINS
    ):
        budget_db = db

        async def reserve() -> bool:
            return await reserve_web_search(
                budget_db,
                usage_date=datetime.now(UTC).date(),
                daily_limit=settings.WEB_SEARCH_DAILY_LIMIT,
            )

        web_search = WebSearch(
            settings.EXA_API_KEY.get_secret_value(),
            tuple(settings.WEB_SEARCH_DOMAINS),
            citations,
            excluded=tuple(settings.WEB_SEARCH_EXCLUDED_DOMAINS),
            reserve=reserve,
        )
        tools.extend(web_search.tools())
        tool_rules.append(
            AGENT_WEB_SEARCH_PROMPT.replace(
                "{max_searches}",
                str(MAX_WEB_SEARCHES_PER_ANSWER),
            ),
        )

    async def fallback() -> tuple[str, str]:
        found = (
            await search.search(payload.query, cite=False)
            if search is not None
            else None
        )
        if found is not None and observation is not None:
            observation.searches.append(
                SearchAttempt(
                    query=None,
                    hit=found.hit,
                    weak=found.weak,
                    top_score=found.top_score,
                ),
            )
        sources = found.content if found is not None and found.content else NO_SOURCES
        return (
            PROMPT_SEPARATOR.join([DEFAULT_AGENT_SYSTEM_PROMPT, interface_format]),
            build_user_agent_prompt(
                PROMPT_SEPARATOR.join([context, sources]),
                payload.query,
                payload.language,
                earlier_questions,
            ),
        )

    reminder = language_reminder(payload.query, earlier_questions)
    with agent_request_tools(tools, fallback, reminder):
        # Only point the model at MCP tools the server provides.
        available = await _tool_names()
        if ANNOUNCEMENTS_TOOL_NAME in available:
            tool_rules.append(AGENT_ANNOUNCEMENTS_PROMPT)
        if STAFF_TOOL_NAME in available:
            tool_rules.append(AGENT_STAFF_PROMPT)
        if COURSE_TOOL_NAME in available:
            tool_rules.append(AGENT_COURSES_PROMPT)
        if QUERY_TOOL_NAME in available:
            tool_rules.append(AGENT_ELECTIVES_PROMPT)
        if PAYMENTS_TOOL_NAME in available:
            tool_rules.append(AGENT_PAYMENTS_PROMPT)
        if CALENDAR_TOOL_NAME in available:
            tool_rules.append(AGENT_CALENDAR_PROMPT)
        system_prompt = PROMPT_SEPARATOR.join(
            [DEFAULT_AGENT_SYSTEM_PROMPT, *tool_rules, interface_format],
        )
        return await stream_response_with_agent(
            user_prompt,
            payload.inference_model,
            system_prompt=system_prompt,
            history=history,
            temperature=payload.temperature,
            top_p=payload.top_p,
            max_tokens=payload.max_tokens if max_tokens is None else max_tokens,
            reasoning=payload.reasoning,
            observation=observation,
            interface=payload.interface,
            credential=inference_credential,
            upstream_model=upstream_model,
            conversation_id=conversation_id,
        )
