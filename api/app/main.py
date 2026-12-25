import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.api.chat_sharing import router as chat_sharing_router
from app.api.chat_state import router as chat_state_router
from app.api.chat_suggestions import router as chat_suggestions_router
from app.api.chat_title import router as chat_title_router
from app.api.diplomas import router as diplomas_router
from app.api.discord_storage import DiscordWriteRegistry
from app.api.documents import router as documents_router
from app.api.embedding_administration import router as embedding_administration_router
from app.api.feedback import router as feedback_router
from app.api.groups import router as groups_router
from app.api.health import router as health_router
from app.api.links import router as links_router
from app.api.professors import router as professors_router
from app.api.questions import router as questions_router
from app.api.recommendations import router as recommendations_router
from app.api.retrieval_gap_writes import RetrievalGapWrites
from app.data.connection import Database
from app.llms.mcp import keep_mcp_tools_fresh
from app.utils.exceptions import RetrievalError
from app.utils.http_client import close_http_client, init_http_client
from app.utils.logger import setup_logging
from app.utils.posthog_client import (
    capture_request_exception,
    register_request_middleware,
)
from app.utils.settings import Settings

logger = logging.getLogger(__name__)

settings = Settings()

setup_logging(level=settings.LOG_LEVEL)


def _warn_on_insecure_defaults(current: Settings) -> None:
    insecure_names = current.insecure_secret_names()
    if not insecure_names:
        return

    logger.warning(
        "One or more authentication secrets are using insecure built-in defaults; "
        "set non-default values to protect authenticated endpoints. Affected settings: %s",
        ", ".join(insecure_names),
    )


# Shutdown still has to store pending writes, so it never waits long for the refresh.
_REFRESH_STOP_SECONDS = 5.0


@asynccontextmanager
async def _background_mcp_refresh(current: Settings) -> AsyncGenerator[None]:
    if not current.mcp_server_configs():
        yield
        return
    task = asyncio.create_task(keep_mcp_tools_fresh())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.wait([task], timeout=_REFRESH_STOP_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """
    App startup/shutdown: init DB and shared HTTP client.
    """
    current_settings: Settings = app.state.settings
    app.state.discord_writes = DiscordWriteRegistry()
    app.state.retrieval_gap_writes = RetrievalGapWrites()
    _warn_on_insecure_defaults(current_settings)

    db = Database(
        dsn=current_settings.DATABASE_URL,
        min_size=current_settings.DATABASE_POOL_MIN_SIZE,
        max_size=current_settings.DATABASE_POOL_MAX_SIZE,
    )
    app.state.db = db

    await db.init()
    try:
        init_http_client()
        try:
            async with _background_mcp_refresh(current_settings):
                yield
        finally:
            await close_http_client()
    finally:
        try:
            with anyio.CancelScope(shield=True):
                await app.state.discord_writes.drain()
                await app.state.retrieval_gap_writes.drain()
        finally:
            await db.disconnect()


def make_app(settings: Settings) -> FastAPI:
    """
    Create and configure the FastAPI application.
    """
    app = FastAPI(
        title=settings.APP_TITLE,
        description=settings.APP_DESCRIPTION,
        version=settings.API_VERSION,
        lifespan=lifespan,
        openapi_tags=[
            {"name": "Chat", "description": "Chat with LLMs"},
            {"name": "Feedback", "description": "Submit response feedback"},
            {"name": "Questions", "description": "Manage questions"},
            {"name": "Documents", "description": "Manage source-of-truth documents"},
            {
                "name": "Embeddings",
                "description": "Operate BGE-M3 embedding lifecycle administration",
            },
            {"name": "Diplomas", "description": "Manage diplomas"},
            {
                "name": "Recommendations",
                "description": "Recommend thesis committees",
            },
            {
                "name": "Professors",
                "description": "Public faculty directory for the committee planner",
            },
            {
                "name": "Groups",
                "description": "Temporal staff groups (who works together, by era)",
            },
            {"name": "Links", "description": "Manage links"},
            {"name": "Health", "description": "Health check and API status"},
        ],
    )
    app.state.settings = settings
    app.state.discord_writes = DiscordWriteRegistry()
    app.state.retrieval_gap_writes = RetrievalGapWrites()

    # Wildcard origin + credentials is browser-rejected and unsafe; enable credentials
    # only for an explicit allowlist.
    allow_credentials = "*" not in settings.ALLOWED_ORIGINS

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=settings.EXPOSE_HEADERS,
    )

    # Added last so it sits outermost and times the whole request.
    register_request_middleware(app)

    app.include_router(health_router)
    app.include_router(questions_router)
    app.include_router(documents_router)
    app.include_router(embedding_administration_router)
    app.include_router(diplomas_router)
    app.include_router(recommendations_router)
    app.include_router(professors_router)
    app.include_router(groups_router)
    app.include_router(links_router)
    app.include_router(chat_router)
    app.include_router(chat_state_router)
    app.include_router(chat_sharing_router)
    app.include_router(chat_title_router)
    app.include_router(chat_suggestions_router)
    app.include_router(feedback_router)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # Don't echo the raw request body back (avoids reflecting arbitrary/oversized input).
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": jsonable_encoder(exc.errors(), exclude={"input"})},
        )

    @app.exception_handler(RetrievalError)
    async def retrieval_exception_handler(
        _request: Request,
        exc: RetrievalError,
    ) -> JSONResponse:
        logger.error("Context retrieval failed", exc_info=exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Failed to retrieve or re-rank context for the query."},
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.error("Unhandled exception", exc_info=exc)
        capture_request_exception(request, exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal server error occurred."},
        )

    return app


app = make_app(settings)
