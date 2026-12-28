from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})

_test_traffic: ContextVar[bool] = ContextVar("test_traffic", default=False)


def is_test_host(host: str | None) -> bool:
    """Test scripts run inside the API container; the web app and the Discord bot
    never call from the loopback address."""
    return host in _LOOPBACK_HOSTS


def is_test_traffic() -> bool:
    """Whether the request being handled was sent by a test script."""
    return _test_traffic.get()


@contextmanager
def request_from(host: str | None) -> Iterator[None]:
    """Handle a request sent from ``host``."""
    token = _test_traffic.set(is_test_host(host))
    try:
        yield
    finally:
        _test_traffic.reset(token)
