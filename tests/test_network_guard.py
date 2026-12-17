# SPDX-License-Identifier: MIT
"""The suite's network guard: nothing a test runs reaches past this machine.

A download thread a test left running once sent a real request to the model
hub. The guard is installed for the whole session, so it also holds for a
thread that outlives its test's own patches.
"""

from __future__ import annotations

import socket
import threading
from typing import cast

import pytest

from tests.network_guard import NetworkBlockedError

# A documentation-only address (RFC 5737): nothing answers it.
_OUTSIDE = ("192.0.2.1", 443)


def test_outside_connect_raises() -> None:
    """A plain connect to an outside address is refused before any packet."""
    with socket.socket() as sock:
        sock.settimeout(0.2)
        with pytest.raises(NetworkBlockedError):
            sock.connect(_OUTSIDE)
        with pytest.raises(NetworkBlockedError):
            _ = sock.connect_ex(_OUTSIDE)


@pytest.mark.parametrize("host", ["192.0.2.1", "model-hub.invalid"])
def test_outside_lookup_and_create_connection_raise(host: str) -> None:
    """A name lookup, and the helper every HTTP client connects through, are refused."""
    with pytest.raises(NetworkBlockedError):
        _ = socket.getaddrinfo(host, 443)
    with pytest.raises(NetworkBlockedError):
        _ = socket.create_connection((host, 443), timeout=0.2)


def test_guard_holds_on_another_thread() -> None:
    """A worker thread meets the same guard as the test's own thread."""
    seen: list[BaseException] = []

    def reach_out() -> None:
        try:
            _ = socket.create_connection(_OUTSIDE, timeout=0.2)
        except NetworkBlockedError as error:
            seen.append(error)

    worker = threading.Thread(target=reach_out)
    worker.start()
    worker.join()
    assert len(seen) == 1


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_loopback_stays_open(host: str) -> None:
    """The local test servers keep working: loopback connects go through."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        bound = cast("tuple[str, int]", server.getsockname())
        with socket.create_connection((host, bound[1]), timeout=2) as client:
            assert cast("tuple[str, int]", client.getpeername()) == bound
