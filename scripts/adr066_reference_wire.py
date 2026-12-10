#!/usr/bin/env python3
"""Developer-only pinned mlx-serve HTTP/SSE capture, not a model/performance simulator.

Authority: ddalcu/mlx-serve c05df81c58d671a718e067b63ebba7e2d2f86f6d:
http/respond.zig (close-delimited SSE, Content-Length JSON), http/sse.zig,
api/chat_stream.zig:1048-1055 and api/format.zig:130-205 (usage/timings).
Client times are receipt-of-complete-event boundaries, NOT engine token times.
"""
import hashlib
import json
import math
from pathlib import Path
import socket
import time

from verify_adr066_reference_lock import require


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        while block := source.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


class SSE:
    """Incremental SSE byte parser; event timestamps belong to the terminating read."""
    def __init__(self):
        self.pending = bytearray()
        self.data = []
        self.event = "message"
        self.done = 0
        self.identity = None
        self.usage = None
        self.timings = None
        self.finish = None
        self.finish_details = None
        self.first = {}
        self.text = []
        self.reasoning = []
        self.tool_fragments = []

    def feed(self, block, received_ns):
        self.pending.extend(block)
        while (end := self.pending.find(b"\n")) >= 0:
            line = bytes(self.pending[:end]).removesuffix(b"\r")
            del self.pending[:end + 1]
            if not line:
                if self.data:
                    self.dispatch(b"\n".join(self.data).decode("utf-8"), received_ns)
                self.data = []
                self.event = "message"
            elif line.startswith(b":"):
                continue
            else:
                key, _, value = line.partition(b":")
                value = value.removeprefix(b" ")
                if key == b"data":
                    self.data.append(value)
                elif key == b"event":
                    self.event = value.decode("utf-8")

    def dispatch(self, data, received_ns):
        require(not self.done, "SSE event after DONE")
        if data == "[DONE]":
            self.done += 1
            return
        value = json.loads(data)
        require(self.event != "error" and "error" not in value, f"SSE error: {value}")
        identity = (value["id"], value["model"])
        require(self.identity is None or self.identity == identity, "stream identity changed")
        self.identity = identity
        for choice in value["choices"]:
            require(choice["index"] == 0, "unexpected choice index")
            delta = choice.get("delta", {})
            require(isinstance(delta, dict), "non-object SSE delta channel")
            for kind, field, target in (("content", "content", self.text),
                                        ("reasoning", "reasoning_content", self.reasoning)):
                fragment = delta.get(field)
                require(fragment is None or isinstance(fragment, str), "non-text semantic delta")
                if fragment:
                    require(self.finish is None, "semantic delta after finish")
                    target.append(fragment)
                    if fragment.strip():
                        self.first.setdefault(kind, received_ns)
                        self.first.setdefault("semantic", received_ns)
            for call in delta.get("tool_calls") or []:
                self.tool_fragments.append(call)
                function = call.get("function", {})
                if any(isinstance(function.get(k), str) and function[k].strip() for k in ("name", "arguments")):
                    require(self.finish is None, "tool delta after finish")
                    self.first.setdefault("tool", received_ns)
                    self.first.setdefault("semantic", received_ns)
            if choice.get("finish_reason") is not None:
                require(self.finish is None, "duplicate finish_reason")
                self.finish = choice["finish_reason"]
                self.finish_details = choice.get("finish_details")
        if value.get("usage") is not None:
            require(self.usage is None, "duplicate usage")
            require(not value["choices"], "usage chunk must have empty choices")
            self.usage = value["usage"]
        if value.get("timings") is not None:
            require(self.timings is None, "duplicate timings")
            self.timings = value["timings"]

    def finish_stream(self, expected_prompt, output_budget, model):
        require(not self.pending and not self.data, "truncated SSE event")
        require(self.done == 1 and self.finish is not None, "missing DONE or finish_reason")
        require(self.finish in ("stop", "length", "tool_calls"), "unexpected finish_reason")
        require(self.identity is not None and self.identity[1] == model, "wrong response model")
        require("semantic" in self.first, "no semantic streamed token (metadata/empty role is not TTFT)")
        require(self.usage is not None, "missing exact usage")
        p, c, n = usage_counts(self.usage)
        require(p == expected_prompt, "prompt count differs from preflight tokenization")
        require(0 < n <= output_budget, "completion count outside declared output budget")
        content = "".join(self.text)
        require(not any(tag in content for tag in ("<｜DSML｜", "<think>", "</think>", "<｜")),
                "control markup leaked into content")
        return {"response_id": self.identity[0], "model": model, "usage": self.usage,
                "timings": self.timings, "rates": timing_rates(self.usage, self.timings),
                "first_ns": self.first, "finish_reason": self.finish,
                "content": content, "reasoning": "".join(self.reasoning),
                "finish_details": self.finish_details,
                "tool_fragments": self.tool_fragments, "done_count": self.done}


def usage_counts(usage):
    p = usage["prompt_tokens"]
    c = usage["prompt_tokens_details"]["cached_tokens"]
    n = usage["completion_tokens"]
    require(all(type(v) is int and v >= 0 for v in (p, c, n)), "invalid usage counts")
    require(c <= p and usage["total_tokens"] == p + n, "inconsistent usage counts")
    return p, c, n


def timing_rates(usage, timings):
    # Never divide counts by TTFT: that includes render, queueing and delivery.
    # The published counters are rounded to .001 ms; retain the raw counters and
    # their source-defined rates rather than manufacture sub-counter precision.
    if timings is None:
        return {"status": "required-not-collected", "reason": "no server timing object"}
    p, c, n = usage_counts(usage)
    require((timings["prompt_n"], timings["cached_n"], timings["predicted_n"]) == (p, c, n),
            "timings and usage counts disagree")
    for key in ("prompt_ms", "predicted_ms", "tokenize_ms", "prompt_per_second", "predicted_per_second"):
        value = timings[key]
        require(type(value) in (float, int) and math.isfinite(value) and value >= 0, "invalid timing counter")
    for count, duration, rate in ((p - c, timings["prompt_ms"], timings["prompt_per_second"]),
                                  (n, timings["predicted_ms"], timings["predicted_per_second"])):
        if duration > 0:
            lower = count * 1000 / (duration + .0005)
            upper = count * 1000 / max(duration - .0005, 1e-12)
            require(lower - .001 <= rate <= upper + .001, "rate outside rounded counter bounds")
    return {"status": "server-reported", "prefill_compute_tokens": p - c,
            "prefill_tokens_per_second": timings["prompt_per_second"] if timings["prompt_ms"] > 0 else None,
            "decode_tokens_per_second": timings["predicted_per_second"] if timings["predicted_ms"] > 0 else None,
            "boundary": "installed slot counters: prefill includes cache lookup/restore, excludes interleaved decode; decode charges each slot the full participating tick; not additive aggregate throughput"}


class HTTPStatusError(ValueError):
    """A fully framed non-200 response, never a successful completion."""
    def __init__(self, status, body, headers):
        self.status, self.body, self.headers = status, bytes(body), headers
        super().__init__(f"HTTP status {status}: {self.body!r}")


class HTTP:
    """Framing of the pinned release, deliberately refusing uninspected encodings."""
    def __init__(self, consumer=None):
        self.pending = bytearray()
        self.headers = None
        self.status = None
        self.length = None
        self.body_bytes = 0
        self.body = bytearray() if consumer is None else None
        self.consumer = consumer

    def feed(self, data, timestamp):
        if self.headers is None:
            self.pending.extend(data)
            end = self.pending.find(b"\r\n\r\n")
            require(end >= 0 or len(self.pending) <= 65536, "HTTP headers too large")
            if end < 0:
                return
            head = bytes(self.pending[:end]).decode("iso-8859-1").split("\r\n")
            self.status = int(head[0].split()[1])
            self.headers = {}
            for line in head[1:]:
                key, value = line.split(":", 1)
                key = key.lower()
                require(key not in self.headers, "duplicate HTTP header")
                self.headers[key] = value.strip()
            require("transfer-encoding" not in self.headers, "uninspected transfer encoding")
            require(self.headers.get("content-encoding", "identity") == "identity", "encoded HTTP body")
            if "content-length" in self.headers:
                self.length = int(self.headers["content-length"])
                require(self.length >= 0, "negative HTTP content length")
            if self.consumer is not None:
                if self.status != 200:
                    # Drain and retain the entire framed HTTP error, then fail.
                    self.consumer = None
                    self.body = bytearray()
                else:
                    require(self.headers.get("content-type", "").split(";")[0] == "text/event-stream", "not SSE")
            data = bytes(self.pending[end + 4:])
            self.pending.clear()
        self.body_bytes += len(data)
        require(self.length is None or self.body_bytes <= self.length, "bytes past HTTP content length")
        if self.consumer is None:
            self.body.extend(data)
        else:
            self.consumer.feed(data, timestamp)

    def finish(self):
        require(self.headers is not None, "missing HTTP headers")
        require(self.length is None or self.body_bytes == self.length, "truncated HTTP body")
        if self.status != 200:
            raise HTTPStatusError(self.status, self.body, self.headers)


def exchange(port, route, value, directory, timeout, max_bytes, stream=False, barrier=None, *, deadline=None):
    """One request, no retry. Retains exact HTTP bytes and read-boundary timestamps on failure too."""
    directory = Path(directory)
    directory.mkdir()
    body = b"" if value is None else encode(value)
    method = "GET" if value is None else "POST"
    request = (f"{method} {route} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
               "Accept-Encoding: identity\r\nConnection: close\r\n\r\n").encode() + body
    (directory / "request.http").write_bytes(request)
    sse = SSE() if stream else None
    parser = HTTP(sse)
    record = {"route": route, "started_ns": None, "send_finished_ns": None, "reads": [], "complete": False}
    try:
        connect_timeout = timeout if deadline is None else min(timeout, deadline - time.monotonic())
        require(connect_timeout > 0, "HTTP total deadline exceeded")
        with socket.create_connection(("127.0.0.1", port), timeout=connect_timeout) as connection:
            if barrier is not None:
                barrier.wait(timeout=timeout)
            record["started_ns"] = time.monotonic_ns()
            deadline = min(time.monotonic() + timeout, deadline) if deadline is not None else time.monotonic() + timeout
            remaining = deadline - time.monotonic()
            require(remaining > 0, "HTTP total deadline exceeded")
            connection.settimeout(remaining)
            connection.sendall(request)
            record["send_finished_ns"] = time.monotonic_ns()
            total = 0
            with (directory / "response.http").open("xb") as raw:
                while True:
                    remaining = deadline - time.monotonic()
                    require(remaining > 0, "HTTP total deadline exceeded")
                    connection.settimeout(remaining)
                    block = connection.recv(65536)
                    timestamp = time.monotonic_ns()
                    if not block:
                        break
                    raw.write(block)
                    record["reads"].append([len(block), timestamp])
                    total += len(block)
                    require(total <= max_bytes, "HTTP response exceeds declared wire budget")
                    parser.feed(block, timestamp)
            parser.finish()
            record["finished_ns"] = time.monotonic_ns()
            record["complete"] = True
            return sse if stream else json.loads(parser.body), record
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"
        if barrier is not None:
            barrier.abort()
        raise
    finally:
        record["http_status"] = parser.status
        (directory / "transport.json").write_bytes(encode(record) + b"\n")


def replay(directory, stream=False):
    """Reparse retained read boundaries, not regenerated/synthetic timing data."""
    directory = Path(directory)
    record = json.loads((directory / "transport.json").read_bytes())
    require(record["complete"], "incomplete HTTP capture")
    parser = HTTP(SSE() if stream else None)
    with (directory / "response.http").open("rb") as raw:
        previous = record["started_ns"]
        for size, timestamp in record["reads"]:
            require(timestamp >= previous and size > 0, "invalid read timestamp/size")
            block = raw.read(size)
            require(len(block) == size, "read ledger exceeds wire bytes")
            parser.feed(block, timestamp)
            previous = timestamp
        require(not raw.read(1), "wire bytes absent from read ledger")
    parser.finish()
    return parser.consumer if stream else json.loads(parser.body), record
