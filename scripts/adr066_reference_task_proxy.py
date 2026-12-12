#!/usr/bin/env python3
"""Developer-only loopback recorder; no request repair or model behavior.

Sequential client keepalive is supported without rewriting Connection. Each
transaction owns a fresh upstream socket, closed after Content-Length or EOF.
Only identity responses are supported; unsupported framing is retained and fails
closed. No HTTP error response is fabricated. Budgets include HTTP headers.
"""

import hashlib
import json
import math
from pathlib import Path
import socket
import threading
import time


_HEADER_LIMIT = 65536
_MAX_HANDLERS = 16
_MAX_TRANSACTIONS = 64


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _headers(data):
    lines = data.decode("iso-8859-1").split("\r\n")
    headers = {}
    for line in lines[1:]:
        key, separator, value = line.partition(":")
        _require(separator and key and key == key.strip(), "malformed HTTP header")
        key = key.lower()
        _require(key not in headers, "duplicate HTTP header")
        headers[key] = value.strip()
    return lines[0], headers


def _length(headers):
    value = headers.get("content-length")
    if value is None:
        return None
    _require(value.isascii() and value.isdecimal(), "invalid HTTP content length")
    return int(value)


class _ResponseFraming:
    """Observe framing only, leaving every captured and forwarded byte untouched."""

    def __init__(self):
        self.pending = bytearray()
        self.status = None
        self.length = None
        self.body_bytes = 0

    def feed(self, block):
        if self.status is None:
            self.pending.extend(block)
            end = self.pending.find(b"\r\n\r\n")
            _require(end >= 0 or len(self.pending) <= _HEADER_LIMIT,
                     "HTTP response headers too large")
            if end < 0:
                return
            _require(end + 4 <= _HEADER_LIMIT, "HTTP response headers too large")
            first, headers = _headers(bytes(self.pending[:end]))
            parts = first.split(" ", 2)
            _require(len(parts) >= 2 and parts[0] in ("HTTP/1.0", "HTTP/1.1")
                     and len(parts[1]) == 3 and parts[1].isdigit(),
                     "malformed HTTP response status")
            self.status = int(parts[1])
            _require(self.status >= 200, "unsupported interim HTTP response")
            _require("transfer-encoding" not in headers,
                     "unsupported HTTP response transfer encoding")
            _require(headers.get("content-encoding", "identity") == "identity",
                     "unsupported HTTP response content encoding")
            self.length = _length(headers)
            self.body_bytes = len(self.pending) - end - 4
            self.pending.clear()
        else:
            self.body_bytes += len(block)
        _require(self.length is None or self.body_bytes <= self.length,
                 "bytes past HTTP response content length")

    @property
    def framed(self):
        return self.status is not None and self.length is not None and self.body_bytes == self.length

    def finish(self):
        _require(self.status is not None, "missing HTTP response headers")
        _require(self.length is None or self.body_bytes == self.length,
                 "truncated HTTP response body")
        _require(self.status == 200, f"HTTP status {self.status}")


class RecordingProxy:
    """Record original HTTP transactions, associated at first request receipt.

    Records are directories in receive order; transport.json is compatible with
    adr066_reference_wire.replay. Read timestamps are taken immediately after
    upstream recv, before writing or forwarding. complete means framing, status
    200 and delivery succeeded, not that JSON/SSE semantics have been validated.
    Handler count, transaction count, bytes and absolute deadlines are bounded.
    """

    # A different upstream may use an explicitly inspected framing dialect.
    response_framing = _ResponseFraming

    def __init__(self, root: Path, upstream_port: int, client_id: str,
                 timeout: float = 30, max_bytes: int = 8 * 1024 * 1024):
        _require(type(upstream_port) is int and 0 < upstream_port < 65536,
                 "upstream_port must be a numeric loopback port")
        _require(isinstance(client_id, str) and bool(client_id), "missing client_id")
        _require(isinstance(timeout, (int, float)) and math.isfinite(timeout) and timeout > 0,
                 "timeout must be finite and positive")
        _require(type(max_bytes) is int and max_bytes > 0, "max_bytes must be positive")
        self.root = Path(root)
        self.upstream_port = upstream_port
        self.client_id = client_id
        self.timeout = float(timeout)
        self.max_bytes = max_bytes
        self.port = None
        self.cleanup = {"complete": False}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._association = {"session_id": None, "turn": None, "pid": None}
        self._records = []
        self._sockets = set()
        self._handlers = set()
        self._errors = []
        self._listener = None
        self._accept_thread = None
        self._entered = False

    @property
    def records(self):
        with self._lock:
            return list(self._records)

    def associate(self, session_id: str, turn: int, pid: int | None = None):
        _require(isinstance(session_id, str) and bool(session_id), "missing session_id")
        _require(type(turn) is int and turn >= 0, "turn must be nonnegative")
        _require(pid is None or (type(pid) is int and pid > 0), "invalid client PID")
        with self._lock:
            _require(not self._stop.is_set(), "proxy is closed")
            self._association = {"session_id": session_id, "turn": turn, "pid": pid}

    def __enter__(self):
        _require(not self._entered, "proxy cannot be entered twice")
        self.root.mkdir()
        self._entered = True
        try:
            self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._listener.bind(("127.0.0.1", 0))
            self._listener.listen(_MAX_HANDLERS)
            self._listener.settimeout(0.2)
            self.port = self._listener.getsockname()[1]
            self._accept_thread = threading.Thread(target=self._accept, name="b6-proxy-listener")
            self._accept_thread.start()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _error(self, error):
        with self._lock:
            self._errors.append(f"{type(error).__name__}: {error}")

    @staticmethod
    def _close_socket(connection):
        try:
            connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        connection.close()

    def _own(self, connection):
        with self._lock:
            if self._stop.is_set():
                self._close_socket(connection)
                raise ValueError("proxy cleanup interrupted transport")
            self._sockets.add(connection)

    def _release(self, connection):
        try:
            self._close_socket(connection)
        finally:
            with self._lock:
                self._sockets.discard(connection)

    def _budget(self, connection, deadline):
        _require(not self._stop.is_set(), "proxy cleanup interrupted transport")
        remaining = deadline - time.monotonic()
        _require(remaining > 0, "HTTP total deadline exceeded")
        connection.settimeout(remaining)

    def _accept(self):
        try:
            while not self._stop.is_set():
                try:
                    connection, _ = self._listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    if self._stop.is_set():
                        break
                    raise
                self._own(connection)
                with self._lock:
                    self._handlers = {thread for thread in self._handlers if thread.is_alive()}
                    overloaded = len(self._handlers) >= _MAX_HANDLERS
                    if not overloaded:
                        thread = threading.Thread(target=self._handle, args=(connection,),
                                                  name="b6-proxy-handler")
                        self._handlers.add(thread)
                        thread.start()
                if overloaded:
                    try:
                        self._transaction(connection, time.monotonic(),
                                          ValueError("proxy handler limit exceeded"))
                    finally:
                        self._release(connection)
        except BaseException as error:
            if not self._stop.is_set():
                self._error(error)

    def _new_record(self):
        with self._lock:
            started = time.monotonic_ns()
            directory = self.root / f"{len(self._records):06d}"
            directory.mkdir()
            self._records.append(directory)
            association = dict(self._association)
        return directory, {"route": None, "started_ns": started, "send_finished_ns": None,
                           "reads": [], "finished_ns": None, "complete": False,
                           "client_id": self.client_id, **association}

    def _handle(self, connection):
        lifetime = time.monotonic() + self.timeout * _MAX_TRANSACTIONS
        try:
            for _ in range(_MAX_TRANSACTIONS):
                deadline = min(lifetime, time.monotonic() + self.timeout)
                try:
                    self._budget(connection, deadline)
                    if not connection.recv(1, socket.MSG_PEEK):
                        break
                except BaseException as error:
                    if not self._stop.is_set():
                        self._transaction(connection, deadline, error)
                    break
                if not self._transaction(connection, deadline):
                    break
            else:
                self._transaction(connection, lifetime,
                                  ValueError("proxy connection transaction limit exceeded"))
        except BaseException as error:
            self._error(error)
        finally:
            self._release(connection)

    def _request(self, connection, deadline, raw, digest, record):
        request = bytearray()
        end = -1
        # Peek so a header read never consumes body or a pipelined next request.
        while end < 0:
            self._budget(connection, deadline)
            room = min(_HEADER_LIMIT, self.max_bytes) - len(request) + 1
            peek = connection.recv(min(65536, room), socket.MSG_PEEK)
            _require(peek, "truncated HTTP request headers")
            tail = bytes(request[-3:])
            boundary = (tail + peek).find(b"\r\n\r\n")
            size = len(peek) if boundary < 0 else boundary + 4 - len(tail)
            block = connection.recv(size)
            _require(block, "truncated HTTP request headers")
            raw.write(block)
            digest.update(block)
            request.extend(block)
            _require(len(request) <= self.max_bytes, "HTTP request exceeds wire budget")
            _require(len(request) <= _HEADER_LIMIT, "HTTP request headers too large")
            end = request.find(b"\r\n\r\n")
        first, headers = _headers(bytes(request[:end]))
        parts = first.split(" ")
        _require(len(parts) == 3 and parts[2] in ("HTTP/1.0", "HTTP/1.1"),
                 "malformed HTTP request line")
        record["route"] = parts[1]
        _require(parts[:2] == ["POST", "/v1/chat/completions"], "unsupported HTTP route or method")
        _require("transfer-encoding" not in headers, "unsupported HTTP request transfer encoding")
        _require(headers.get("content-encoding", "identity") == "identity",
                 "unsupported HTTP request content encoding")
        _require("expect" not in headers, "unsupported HTTP request Expect header")
        length = _length(headers)
        _require(length is not None, "HTTP request requires Content-Length")
        _require(len(request) + length <= self.max_bytes, "HTTP request exceeds wire budget")
        remaining = length
        while remaining:
            self._budget(connection, deadline)
            block = connection.recv(min(65536, remaining))
            _require(block, "truncated HTTP request body")
            raw.write(block)
            digest.update(block)
            request.extend(block)
            remaining -= len(block)
        return request, headers.get("connection", "").lower() == "close" or parts[2] == "HTTP/1.0"

    def _transaction(self, connection, deadline, initial_error=None):
        directory, record = self._new_record()
        request_digest = hashlib.sha256()
        response_digest = hashlib.sha256()
        upstream = None
        close_client = True
        try:
            with (directory / "request.http").open("xb") as request_raw, \
                    (directory / "response.http").open("xb") as response_raw:
                if initial_error is not None:
                    raise initial_error
                request, close_client = self._request(connection, deadline, request_raw,
                                                      request_digest, record)
                _require(record["session_id"] is not None, "request has no session association")
                upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._own(upstream)
                self._budget(upstream, deadline)
                upstream.connect(("127.0.0.1", self.upstream_port))
                self._budget(upstream, deadline)
                upstream.sendall(request)
                record["send_finished_ns"] = time.monotonic_ns()
                del request
                framing = self.response_framing()
                total = 0
                while not framing.framed:
                    self._budget(upstream, deadline)
                    block = upstream.recv(min(65536, self.max_bytes - total + 1))
                    timestamp = time.monotonic_ns()
                    if not block:
                        break
                    response_raw.write(block)
                    response_digest.update(block)
                    record["reads"].append([len(block), timestamp])
                    total += len(block)
                    _require(total <= self.max_bytes, "HTTP response exceeds wire budget")
                    self._budget(connection, deadline)
                    connection.sendall(block)
                    framing.feed(block)
                framing.finish()
                record["complete"] = True
        except BaseException as error:
            record["error"] = f"{type(error).__name__}: {error}"
        finally:
            if upstream is not None:
                self._release(upstream)
            record["finished_ns"] = time.monotonic_ns()
            record["request_sha256"] = request_digest.hexdigest()
            record["response_sha256"] = response_digest.hexdigest()
            (directory / "transport.json").write_text(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
        return record["complete"] and not close_client and not self._stop.is_set()

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        if self._listener is not None:
            self._close_socket(self._listener)
        with self._lock:
            sockets = list(self._sockets)
        for connection in sockets:
            self._close_socket(connection)
        deadline = time.monotonic() + 2
        if self._accept_thread is not None:
            self._accept_thread.join(max(0, deadline - time.monotonic()))
        with self._lock:
            handlers = list(self._handlers)
        for thread in handlers:
            thread.join(max(0, deadline - time.monotonic()))
        alive = [thread.name for thread in handlers if thread.is_alive()]
        if self._accept_thread is not None and self._accept_thread.is_alive():
            alive.append(self._accept_thread.name)
        with self._lock:
            open_sockets = sum(connection.fileno() >= 0 for connection in self._sockets)
            errors = list(self._errors)
        listener_closed = self._listener is None or self._listener.fileno() < 0
        self.cleanup = {"complete": not alive and not open_sockets and listener_closed and not errors,
                        "listener_closed": listener_closed, "open_sockets": open_sockets,
                        "threads_alive": alive, "errors": errors}
        if not self.cleanup["complete"] and exc_type is None:
            raise RuntimeError(f"proxy cleanup failed: {self.cleanup}")
        return False
