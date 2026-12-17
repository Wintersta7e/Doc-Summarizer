# SPDX-License-Identifier: MIT
"""Refuse every connection and name lookup that would leave this machine.

``tests/conftest.py`` installs it once for the whole session. Loopback stays
open for the local test servers; a test that patches a socket function itself
stacks on top and puts the guard back when it ends.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest


class NetworkBlockedError(RuntimeError):
    """A test reached for a host outside this machine.

    Not an ``OSError``, so code that turns a refused connection into a
    network failure cannot quietly absorb it.
    """


def _is_local(host: object) -> bool:
    if host is None or host in {"", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(str(host).split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _check(what: str, host: object) -> None:
    if not _is_local(host):
        msg = f"tests may not reach outside this machine: {what} {host!r}"
        raise NetworkBlockedError(msg)


def _host_of(address: object) -> object:
    # AF_INET/AF_INET6 addresses are tuples; anything else (a Unix socket path) is local.
    if isinstance(address, tuple) and address:
        return cast("tuple[object, ...]", address)[0]
    return None


def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ``connect``, ``connect_ex`` and ``getaddrinfo`` to refuse non-loopback hosts.

    ``socket.create_connection`` resolves through the module's ``getaddrinfo``
    and connects through ``socket.connect``, so both guards cover it.
    """
    real_connect = cast("Callable[..., None]", socket.socket.connect)
    real_connect_ex = cast("Callable[..., int]", socket.socket.connect_ex)
    real_getaddrinfo = cast("Callable[..., object]", socket.getaddrinfo)

    def connect(sock: socket.socket, address: object) -> None:
        _check("connect", _host_of(address))
        real_connect(sock, address)

    def connect_ex(sock: socket.socket, address: object) -> int:
        _check("connect_ex", _host_of(address))
        return real_connect_ex(sock, address)

    def getaddrinfo(host: object, *args: object, **kwargs: object) -> object:
        _check("getaddrinfo", host)
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
