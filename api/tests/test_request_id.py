import logging
import re

import pytest
from fastapi import FastAPI
from starlette.responses import StreamingResponse
from starlette.testclient import TestClient

from app.utils.logger import setup_logging
from app.utils.posthog_client import register_request_middleware

_LINE = re.compile(r"\[INFO\] \[(?P<id>[^\]]+)\] (?P<message>.+)")


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.mark.usefixtures("restore_logging")
def test_the_log_lines_of_a_request_share_an_id(capsys):
    setup_logging()
    logger = logging.getLogger("tests.request_id")
    app = FastAPI()
    register_request_middleware(app)

    @app.get("/answer")
    async def answer() -> StreamingResponse:
        async def body():
            logger.info("streaming")
            yield b"ok"

        logger.info("received")
        return StreamingResponse(body())

    logger.info("outside")
    with TestClient(app) as client:
        client.get("/answer")
        client.get("/answer")

    lines = [
        (match["id"], match["message"])
        for match in _LINE.finditer(capsys.readouterr().out)
        if match["message"] in {"outside", "received", "streaming"}
    ]
    ids = [request_id for request_id, _message in lines]

    assert [message for _request_id, message in lines] == [
        "outside",
        "received",
        "streaming",
        "received",
        "streaming",
    ]
    assert ids[0] == "-"
    assert ids[1] == ids[2]
    assert ids[3] == ids[4]
    assert ids[1] != ids[3]
