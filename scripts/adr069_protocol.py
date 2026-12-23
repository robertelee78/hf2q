"""ADR-069 E2. Exercise a running, graph-backed endpoint. Never loads a model.

Redirect stdout to a fresh .jsonl file. Each request number joins its POST
payload, received HTTP body or SSE data lines and decoded result. Times are
client-observed ns from that request's start, not server execution times.
Failures retain the received prefix. Only a final complete record indicates
that all semantic checks passed. print-schema emits just the schema.
"""
import argparse
import copy
import http.client
import json
import re
import time
import uuid


SCHEMA = {
    "type": "object", "properties": {"label": {"const": "東京"}, "value": {"const": 7}},
    "required": ["label", "value"], "additionalProperties": False,
}
CODE = '    return value < 7 and name != ""\n'
TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a source file",
        "parameters": {"type": "object", "required": ["path"], "additionalProperties": False,
                       "properties": {"path": {"type": "string"}}},
    }},
    {"type": "function", "function": {
        "name": "replace_line", "description": "Replace one line verbatim in the open file",
        "parameters": {"type": "object", "required": ["line", "code", "ticket"], "additionalProperties": False,
                       "properties": {"line": {"type": "integer"}, "code": {"type": "string"},
                                      "ticket": {"type": "string"}}},
    }},
]


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def message(prompt):
    return {"role": "user", "content": prompt}


def clean(text):
    check(not re.search(r"</?(?:think|tool_call)>|<\|(?:im_start|im_end|endoftext)\|>", text or ""), text)


def consume(stream, cancel=False):
    answer = {"role": "assistant"}
    calls = []
    terminal = None
    done = False
    identity = None
    for line in stream:
        if not line.strip() or line.startswith(b":"):
            continue
        check(line.startswith(b"data:") and not done, line)
        payload = line[5:].strip()
        if payload == b"[DONE]":
            check(terminal is not None, "missing finish reason")
            done = True
            continue
        packet = json.loads(payload)
        check(terminal is None and packet["object"] == "chat.completion.chunk", packet)
        identity = identity or packet["id"]
        check(packet["id"] == identity and len(packet["choices"]) == 1, packet)
        choice = packet["choices"][0]
        delta = choice["delta"]
        for field in ("content", "reasoning_content"):
            if delta.get(field):
                if cancel:
                    return None
                answer[field] = answer.get(field, "") + delta[field]
        for event in delta.get("tool_calls", []):
            index = event["index"]
            if index == len(calls):
                calls.append({"id": event["id"], "type": event["type"], "function": {"name": "", "arguments": ""}})
            else:
                check(0 <= index < len(calls) and not event.get("id"), event)
            for field in ("name", "arguments"):
                calls[index]["function"][field] += event.get("function", {}).get(field) or ""
        if choice.get("finish_reason"):
            terminal = (choice["finish_reason"], packet["usage"])
    check(done and not cancel, "incomplete SSE or cancelled before first semantic token")
    if calls:
        answer["tool_calls"] = calls
    return answer, *terminal


class Endpoint:
    def __init__(self, args):
        self.args = args
        self.number = 0

    def emit(self, stage, **row):
        print(json.dumps({"mode": self.args.mode, "request": self.number, "stage": stage,
                          "elapsed_ns": time.monotonic_ns() - self.start, **row},
                         ensure_ascii=False, allow_nan=False), flush=True)

    def lines(self, response):
        for line in response:
            if line.strip() and not line.startswith(b":"):
                self.emit("sse", data=line.decode("utf-8", errors="backslashreplace").rstrip("\r\n"))
            yield line

    def ask(self, messages, *, stream=False, reject=False, cancel=False, **fields):
        payload = {"model": self.args.model, "messages": messages, "temperature": 0, "stream": stream,
                   "max_tokens": 1024, **fields}
        if stream:
            payload["stream_options"] = {"include_usage": True}
        self.number += 1
        self.start = time.monotonic_ns()
        self.emit("request", payload=payload, expect_rejection=reject, cancel=cancel)
        conn = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=self.args.timeout)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.emit("headers", status=response.status, content_type=response.getheader("content-type"),
                      cached_tokens=response.getheader("x-hf2q-cached-tokens"))
            if not stream or response.status != 200 or reject:
                body = response.read()
                self.emit("body", data=body.decode("utf-8", errors="backslashreplace"))
            if reject:
                check(response.status == 400 and json.loads(body)["error"]["param"], payload)
                self.emit("rejected")
                return None
            if response.status != 200:
                raise AssertionError((response.status, body))
            if stream:
                check(response.getheader("content-type", "").startswith("text/event-stream"), response.getheaders())
                result = consume(self.lines(response), cancel)
                if cancel:
                    response.close()
                    self.emit("disconnected")
                    return None
                answer, finish, usage = result
            else:
                obj = json.loads(body)
                check(obj["object"] == "chat.completion" and len(obj["choices"]) == 1, obj)
                choice = obj["choices"][0]
                answer, finish, usage = choice["message"], choice["finish_reason"], obj["usage"]
                check(int(response.getheader("x-hf2q-cached-tokens")) == usage["prompt_tokens_details"]["cached_tokens"], obj)
        finally:
            conn.close()
        check(answer["role"] == "assistant", answer)
        clean(answer.get("content"))
        clean(answer.get("reasoning_content"))
        n = usage["completion_tokens"]
        check(usage["prompt_tokens"] + n == usage["total_tokens"] and 0 < n <= payload["max_tokens"], usage)
        reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
        check(0 <= reasoning <= n and bool(reasoning) == bool(answer.get("reasoning_content")), usage)
        check(0 <= usage["prompt_tokens_details"]["cached_tokens"] <= usage["prompt_tokens"], usage)
        if fields.get("reasoning_effort") == "off":
            check(not reasoning, answer)
        self.emit("answer", stream=stream, finish=finish, usage=usage, answer=answer)
        return answer, finish, usage


def functions(answer, finish):
    check(finish == "tool_calls", answer)
    calls = answer["tool_calls"]
    ids = [call["id"] for call in calls]
    check(len(ids) == len(set(ids)) and all(ids) and all(c["type"] == "function" for c in calls), calls)
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]


def coding(api):
    nonce = api.args.nonce or uuid.uuid4().hex
    tools = TOOLS
    if api.args.line_contract:
        tools = copy.deepcopy(TOOLS)
        code = tools[1]["function"]["parameters"]["properties"]["code"]
        code["description"] = "One complete source line, including its terminating LF."
        code["pattern"] = r"^[^\r\n]+\n$"
    messages = [message(f"Review {nonce}. Use read_file twice in parallel for src/rule.py and tests/test_rule.py. Do not edit yet.")]
    answer, finish, _ = api.ask(messages, stream=True, tools=tools, tool_choice="required", parallel_tool_calls=True, reasoning_effort="off")
    reads = functions(answer, finish)
    check(sorted(reads, key=lambda p: p[1]["path"]) == [("read_file", {"path": path}) for path in ("src/rule.py", "tests/test_rule.py")], reads)
    messages.append(answer)
    data = {"src/rule.py": "def ok(value, name):\n    return value <= 7\n",
            "tests/test_rule.py": "assert not ok(7, 'x') and not ok(6, '')\n"}
    for call, (_, args) in reversed(list(zip(answer["tool_calls"], reads))):
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": data[args["path"]]})
    messages.append(message(f"Fix line 2 with replace_line. Use ticket string '42' and exact code (JSON escaped here) {json.dumps(CODE)} including indentation and final newline."))
    answer, finish, usage = api.ask(messages, tools=tools, tool_choice={"type": "function", "function": {"name": "replace_line"}}, parallel_tool_calls=False, reasoning_effort="off")
    check(usage["prompt_tokens_details"]["cached_tokens"] > 0, usage)
    check(functions(answer, finish) == [("replace_line", {"line": 2, "code": CODE, "ticket": "42"})], answer)
    messages.extend([answer, {"role": "tool", "tool_call_id": answer["tool_calls"][0]["id"], "content": "Patch applied. Reply only PATCHED; no further tool calls."}])
    final, finish, usage = api.ask(messages, stream=True, tools=tools, tool_choice="auto", reasoning_effort="off")
    check(finish == "stop" and final["content"].strip() == "PATCHED" and usage["prompt_tokens_details"]["cached_tokens"] > 0, final)
    auto, finish, _ = api.ask([message("Use read_file exactly once to read src/main.rs. Do not answer in text.")], tools=TOOLS, tool_choice="auto", reasoning_effort="off")
    check(functions(auto, finish) == [("read_file", {"path": "src/main.rs"})], auto)


def paired_stop(api):
    # A model can interpret /END/ as formatting. Distinguish a missing
    # delimiter from a leaked one, and require a real positive match.
    marker = "/END/"
    literal = "BEFORE/END/AFTER"
    for prompt in ("Output exactly " + literal,
                   "Copy this single line verbatim, including both forward slashes. No Markdown:\n" + literal):
        messages = [message(prompt)]
        full, finish, _ = api.ask(messages, stream=True, reasoning_effort="off")
        check(finish == "stop", full)
        prefix, found, _ = full["content"].partition(marker)
        answer, finish, _ = api.ask(messages, stream=True, reasoning_effort="off", stop=marker)
        api.emit("stop_comparison", marker=marker, generated=bool(found), prefix=prefix,
                 literal_match=full["content"].strip() == literal, delivered=answer.get("content"))
        check(finish == "stop" and answer.get("content") == prefix, answer)
    check(full["content"].strip() == literal and prefix.strip() == "BEFORE", full)


def run(api, mode):
    prompt = [message("Reply with exactly WRONG and no JSON.")]
    if mode == "ordinary":
        for fields in [{"reasoning_effort": "medium"}, {"reasoning_effort": "off", "reasoning": {"enabled": True}},
                       {"reasoning": {"enabled": False}, "enable_thinking": True}]:
            api.ask(prompt, reject=True, **fields)
        coding(api)
        answer, finish, usage = api.ask([message("Compute 24 * 37 carefully. Give only the number.")], stream=True, reasoning_effort="low", thinking_token_budget=256)
        check(finish == "stop" and answer["content"].strip() == "888" and usage["completion_tokens_details"]["reasoning_tokens"] > 0, answer)
        paired_stop(api)
        answer, finish, usage = api.ask(prompt, reasoning_effort="off", grammar='root ::= "abcdef"+', max_tokens=1)
        check(finish == "length" and usage["completion_tokens"] == 1, answer)
        api.ask([message("Count upward from zero through 5000.")], stream=True, cancel=True, reasoning_effort="off")
    elif mode == "gcd":
        answer, _, _ = api.ask([message("Explain merge sort.")], max_tokens=64)
        check(answer["content"].startswith("Here is the technical breakdown.\n\nThe mechanism is "), answer)
    elif mode == "locked":
        api.ask(prompt, reject=True, grammar='root ::= "other"')
        api.ask(prompt, reject=True, tools=TOOLS, tool_choice="required")
    for stream in (False, True):
        fields = {} if mode in ("schema", "locked") else {"reasoning_effort": "off", "response_format": {
            "type": "json_schema", "json_schema": {"name": "receipt", "strict": True, "schema": SCHEMA}}}
        answer, finish, usage = api.ask(prompt, stream=stream, **fields)
        check(finish == "stop" and json.loads(answer["content"]) == {"label": "東京", "value": 7}, answer)
        check(not usage["completion_tokens_details"]["reasoning_tokens"], usage)
    if mode != "locked":
        answer, finish, _ = api.ask(prompt, structured_outputs={"choice": ["東京", "東京駅"]}, reasoning_effort="off", stream=True)
        check(finish == "stop" and answer["content"] in ("東京", "東京駅"), answer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--nonce", help="Replay the review identifier from an earlier request")
    parser.add_argument("--line-contract", action="store_true",
                        help="Declare a single LF-terminated line in the replace_line schema. The expected code is unchanged.")
    parser.add_argument("--mode", choices=("ordinary", "gcd", "schema", "locked", "print-schema"), default="ordinary")
    args = parser.parse_args()
    if args.mode == "print-schema":
        print(json.dumps(SCHEMA))
    else:
        api = Endpoint(args)
        run(api, args.mode)
        print(json.dumps({"stage": "complete", "mode": args.mode, "requests": api.number}))
