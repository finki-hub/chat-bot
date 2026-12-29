import logging
from contextvars import ContextVar
from secrets import token_hex

_NO_REQUEST = "-"

_request_id: ContextVar[str] = ContextVar("request_id", default=_NO_REQUEST)


def assign_request_id() -> None:
    """Give the request being handled an ID that all its log lines carry.

    It is never reset: the server runs each request in a task of its own and logs
    the traceback of a failed one there, after the application has returned.
    """
    _request_id.set(token_hex(4))


class RequestIdFilter(logging.Filter):
    """Adds the ID of the current request, or "-" outside one, to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True
