# SPDX-License-Identifier: MIT
"""Synthetic model bytes, catalog entries, guards and child processes for the acquisition tests.

Every entry is a copy of the real catalog's first entry with a project-written
name and the pin of the bytes the test wrote, so no real model is ever read.
Run as a script, this file is a child process in one of ``main``'s modes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, NoReturn, Self, cast

from typing_extensions import override

from docsummarizer import acquisition
from docsummarizer.acquisition import (
    CatalogEntry,
    _PartLock,
    _signature,
    _signing_key,
    _write_sidecar,
    download,
)
from docsummarizer.model_manager import CATALOG, ModelConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import pytest
    import trustme


def signed(record: dict[str, object]) -> dict[str, object]:
    """``record`` as this install would have written it: with its signature."""
    key = _signing_key(create=True)
    assert key is not None
    return {**record, "mac": _signature(record, key)}


def refuse_connections(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make every connect and name lookup raise ``OSError``; return the list they are logged to."""
    attempts: list[str] = []

    def _guard(name: str) -> Callable[..., NoReturn]:
        def refuse(*args: object, **_kwargs: object) -> NoReturn:
            target = next((arg for arg in args if not isinstance(arg, socket.socket)), None)
            attempts.append(f"{name} {target!r}")
            msg = f"a connection was attempted: {name} {target!r}"
            raise OSError(msg)

        return refuse

    monkeypatch.setattr(socket.socket, "connect", _guard("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", _guard("connect_ex"))
    monkeypatch.setattr(socket, "create_connection", _guard("create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", _guard("getaddrinfo"))
    return attempts


def snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    """Map every file under ``root`` (relative, ``/``-separated) to its bytes and ``mtime_ns``."""
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def payload(n: int, seed: int = 0) -> bytes:
    """Return ``n`` deterministic bytes: sha256 blocks of ``seed`` and a counter."""
    blocks = (n + 31) // 32
    data = b"".join(hashlib.sha256(f"{seed}:{i}".encode()).digest() for i in range(blocks))
    return data[:n]


def entry_for(data: bytes, **changes: object) -> ModelConfig:
    """Return a catalog entry pinned to ``data``: its sha256 and size, a test name."""
    fields: dict[str, object] = {
        "id": "test-model",
        "repo_id": "owner/test-model",
        "filename": "test-model.gguf",
        "revision": "0" * 40,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "retired": False,
    }
    fields.update(changes)
    return dataclasses.replace(CATALOG[0], **fields)


class Connection(NamedTuple):
    """One recorded connect: its address and the package module that opened it."""

    address: str
    # "" when no frame of the package is on the connecting thread's stack.
    owner: str


def _innermost_package_module() -> str:
    """The module of the innermost ``docsummarizer.*`` frame on this thread's stack."""
    for frame, _line in traceback.walk_stack(inspect.currentframe()):
        name = cast("str", frame.f_globals.get("__name__", ""))
        if name.startswith("docsummarizer."):
            return name
    return ""


def count_connections(monkeypatch: pytest.MonkeyPatch) -> list[Connection]:
    """Record every ``socket.socket.connect`` (its address and owner) and let it through."""
    seen: list[Connection] = []
    real = socket.socket.connect

    def connect(sock: socket.socket, address: object) -> None:
        seen.append(Connection(repr(address), _innermost_package_module()))
        real(sock, cast("tuple[str, int]", address))

    monkeypatch.setattr(socket.socket, "connect", connect)
    return seen


def hub_path(entry: CatalogEntry, revision: str | None = None) -> str:
    """Return the path a download of ``entry`` asks the hub for."""
    return f"/{entry.repo_id}/resolve/{revision or entry.revision}/{entry.filename}"


def trust_ca(monkeypatch: pytest.MonkeyPatch, ca: trustme.CA) -> None:
    """Make the transfer's own OS-store context trust ``ca`` too; the client stays the real one."""
    real = acquisition._ssl_context

    def context() -> ssl.SSLContext:
        ctx = real()
        ca.configure_trust(ctx)
        return ctx

    monkeypatch.setattr(acquisition, "_ssl_context", context)


_UNIT = 64 * 1024
_RANGE = re.compile(r"bytes=(\d+)-")


class FakeHub:
    """A loopback file server shaped like the model hub's resolve endpoint.

    ``files`` is keyed ``"<repo_id>/<filename>"`` and served at any revision.
    The body goes out in 64 KiB units. Switches, set before the first request
    (attributes): ``ignore_range`` answers a
    Range with the whole file; ``total_override`` advertises another total;
    ``etag`` answers the resolve path with a redirect carrying it as
    ``x-linked-etag``; ``stall_at`` sends that many bytes of the first body,
    then waits for ``release()`` or ``close()`` and ends the response there;
    ``script`` lists statuses
    answered (with no body) one per GET before normal service;
    ``missing_revision`` is a revision answered 404; ``throttle`` sleeps after
    each unit; ``stall_before_headers`` holds the first GET's answer until
    ``release()`` or ``close()``.

    With ``tls`` the hub speaks HTTPS with that certificate; a client that
    refuses it costs the hub only that connection.
    """

    def __init__(self, files: dict[str, bytes], tls: trustme.LeafCert | None = None) -> None:
        """Serve ``files`` on a free loopback port once entered; every switch off."""
        context: ssl.SSLContext | None = None
        if tls is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls.configure_cert(context)
        self.files: dict[str, bytes] = files
        self.ignore_range: bool = False
        self.total_override: int | None = None
        self.etag: str | None = None
        self.stall_at: int | None = None
        self.script: list[int] = []
        self.missing_revision: str | None = None
        self.throttle: float = 0.0
        self.stall_before_headers: bool = False
        # (path, headers with lower-case names) per GET.
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.bytes_served: int = 0
        self._released: threading.Event = threading.Event()
        self._bodies: int = 0
        self._server: _HubServer = _HubServer(self, context)
        self._thread: threading.Thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )

    @property
    def url(self) -> str:
        """The endpoint tests put in ``HF_ENDPOINT``."""
        scheme = "http" if self._server.context is None else "https"
        return f"{scheme}://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> Self:
        """Start serving."""
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Stop serving."""
        self.close()

    def release(self) -> None:
        """Let a stalled body go on."""
        self._released.set()

    def close(self) -> None:
        """Release any stall, stop the server and close its socket."""
        self.release()
        if self._thread.is_alive():
            self._server.shutdown()
            self._thread.join()
        self._server.server_close()

    def answer(self, handler: _HubHandler) -> None:
        """Answer one GET: a redirect, a 404 or the file from the requested offset."""
        path = handler.path
        self.requests.append((path, {k.lower(): v for k, v in handler.headers.items()}))
        if self.stall_before_headers and len(self.requests) == 1:
            _ = self._released.wait()
        if self.script:
            handler.send_response(self.script.pop(0))
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        if self.etag is not None and not path.startswith("/cdn/"):
            handler.send_response(302)
            handler.send_header("Location", f"/cdn{path}")
            handler.send_header("x-linked-etag", f'"{self.etag}"')
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        repo, _, rest = path.removeprefix("/cdn").lstrip("/").partition("/resolve/")
        revision, _, filename = rest.partition("/")
        data = self.files.get(f"{repo}/{filename}")
        if data is None or revision == self.missing_revision:
            handler.send_error(404)
            return
        self._send_file(handler, data)

    def _send_file(self, handler: _HubHandler, data: bytes) -> None:
        match = _RANGE.fullmatch(handler.headers.get("Range") or "")
        start = int(match[1]) if match and not self.ignore_range else 0
        total = len(data) if self.total_override is None else self.total_override
        if match and not self.ignore_range:
            handler.send_response(206)
            handler.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{total}")
            handler.send_header("Content-Length", str(len(data) - start))
        else:
            handler.send_response(200)
            handler.send_header("Content-Length", str(total))
        handler.end_headers()
        self._bodies += 1
        stall_at = self.stall_at if self._bodies == 1 else None
        sent = 0
        for offset in range(start, len(data), _UNIT):
            if stall_at is not None and sent >= stall_at:
                # Every test that stalls a body drops its client meanwhile:
                # the rest would only count bytes sent into a dead socket.
                _ = self._released.wait()
                return
            unit = data[offset : offset + _UNIT]
            _ = handler.wfile.write(unit)
            handler.wfile.flush()
            sent += len(unit)
            self.bytes_served += len(unit)
            time.sleep(self.throttle)


class _HubServer(ThreadingHTTPServer):
    daemon_threads: bool = True

    def __init__(self, hub: FakeHub, context: ssl.SSLContext | None) -> None:
        super().__init__(("127.0.0.1", 0), _HubHandler)
        self.hub: FakeHub = hub
        self.context: ssl.SSLContext | None = context

    @override
    def get_request(self) -> tuple[socket.socket, object]:
        """Accept a connection; with TLS, leave its handshake to the connection's own thread.

        A handshake here would run on the serving thread, where one client
        that never completes it would hold up every other.
        """
        sock, address = cast("tuple[socket.socket, object]", super().get_request())
        if self.context is None:
            return sock, address
        return self.context.wrap_socket(
            sock, server_side=True, do_handshake_on_connect=False
        ), address

    @override
    def finish_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        """On the connection's thread: finish a TLS handshake, then answer.

        A refused handshake raises here and ends in ``handle_error``.
        """
        if isinstance(request, ssl.SSLSocket):
            request.do_handshake()
        super().finish_request(request, client_address)

    @override
    def handle_error(self, request: object, client_address: object) -> None:
        """Stay quiet: a client that hangs up mid-body or refuses the certificate is a test case."""
        _ = (request, client_address)


class _HubHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        cast("_HubServer", self.server).hub.answer(self)

    @override
    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output clean."""


_SRC = Path(__file__).resolve().parents[1] / "src"


def run_child(*args: str) -> subprocess.Popen[str]:
    """Start this file as a child in mode ``args[0]``; its stdin and stdout are text pipes."""
    env = {**os.environ, "PYTHONPATH": str(_SRC)}
    return subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )


def release_child(child: subprocess.Popen[str]) -> str:
    """Ask a ``hold-lock`` child to let go; return its answer once it has exited.

    Killing it is no release: on Windows ``sys.executable`` may be a venv
    launcher, and the interpreter holding the lock outlives the killed launcher
    for a moment. The child closes its lock before it answers.
    """
    assert child.stdin is not None
    assert child.stdout is not None
    child.stdin.close()  # end of input = the request
    answer = cast("str", child.stdout.readline())  # a text pipe, typed IO[Any]
    _ = child.wait()
    return answer


def _record_opens() -> list[str]:
    """Return a list that collects every path this process opens from now on, on any thread."""
    opened: list[str] = []

    def record(event: str, args: tuple[object, ...]) -> None:
        if event == "open":
            opened.append(str(args[0]))

    sys.addaudithook(record)
    return opened


def main(argv: Sequence[str]) -> int:
    """Run a child mode.

    ``hold-lock <models_dir> <stem>``: hold the part lock, say ``held``; at a
    line or the end of stdin, release it, say ``released`` and exit.
    ``download <url> <models_dir> <sha256> <size> <filename> <repo_id> <revision>``:
    download that entry from the hub at ``url``.
    ``download-opens <the same arguments>``: the same download, then print the
    paths opened meanwhile as one JSON list.
    ``record <path>``: say ``ready``; at a line on stdin, record a hash for the
    file at ``path``, say ``recorded`` and exit.
    """
    mode, *rest = argv
    if mode in {"download", "download-opens"}:
        url, models_dir, sha256, size, filename, repo_id, revision = rest
        os.environ["HF_ENDPOINT"] = url
        entry = dataclasses.replace(
            CATALOG[0],
            sha256=sha256,
            size_bytes=int(size),
            filename=filename,
            repo_id=repo_id,
            revision=revision,
            retired=False,
        )
        opened = _record_opens() if mode == "download-opens" else None
        _ = download(entry, Path(models_dir), on_progress=lambda _p: None, should_cancel=bool)
        if opened is not None:
            _ = sys.stdout.write(json.dumps(opened))
        return 0
    if mode == "hold-lock":
        models_dir, stem = rest
        with _PartLock(Path(models_dir), stem):
            _ = sys.stdout.write("held\n")
            _ = sys.stdout.flush()
            _ = sys.stdin.readline()
        _ = sys.stdout.write("released\n")
        _ = sys.stdout.flush()
        return 0
    if mode == "record":
        _ = sys.stdout.write("ready\n")
        _ = sys.stdout.flush()
        _ = sys.stdin.readline()
        _ = _write_sidecar(Path(rest[0]), sha256="0" * 64, source="existing")
        _ = sys.stdout.write("recorded\n")
        _ = sys.stdout.flush()
        return 0
    msg = f"unknown child mode: {mode}"
    raise SystemExit(msg)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
