import logging
import re
import socket
import threading

import httpx
import pytest
import uvicorn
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


@pytest.mark.usefixtures("restore_logging")
def test_the_traceback_of_a_failed_request_has_its_id(capsys):
    setup_logging()
    app = FastAPI()
    register_request_middleware(app)

    @app.get("/fail")
    async def fail() -> None:
        logging.getLogger("tests.request_id").info("received")
        raise RuntimeError

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        # A request sent before the server is up waits for it.
        listener.listen()
        server = uvicorn.Server(uvicorn.Config(app, log_config=None))
        thread = threading.Thread(target=server.run, args=([listener],))
        thread.start()
        try:
            response = httpx.get(
                f"http://127.0.0.1:{listener.getsockname()[1]}/fail",
                timeout=10,
            )
        finally:
            server.should_exit = True
            thread.join(timeout=10)

    output = capsys.readouterr().out
    received = re.search(r"\[INFO\] \[([0-9a-f]{8})\] received", output)

    assert response.status_code == 500
    assert received is not None
    assert f"[ERROR] [{received[1]}] Exception in ASGI application" in output
