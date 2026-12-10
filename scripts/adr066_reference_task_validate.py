"""Replay-only semantic validation; no B6 thresholds or model-quality acceptance."""
import hashlib
import json
from pathlib import Path
import re

from adr066_reference_task_fixture import (expected_call, final_content, bootstrap_content, STRUCTURED_SCHEMA,
    STRUCTURED_EXPECTED, IMAGE_DATA_URL, IMAGE_EXPECTED, IMAGE_PROMPT)
from capture_adr066_reference_baseline import ARMS, SAMPLING
from adr066_reference_wire import digest, encode, replay, timing_rates, usage_counts
from verify_adr066_reference_lock import require
from adr066_reference_task_client import PIN
from adr066_reference_task_fixture import expected_diff, fixture_files
from capture_adr066_reference_baseline import CONTEXT, SERVER_PROFILE, SOURCE_BLOBS, TAG_COMMIT
from capture_adr066_reference_runtime import LEVERS
from verify_adr066_reference_lock import DEFAULT_LOCK
from verify_adr066_release_binary import BINARY_SHA256

SCHEMA = "hf2q.adr066-reference-tasks.v1"
MARKERS = ("<｜DSML｜", "<think>", "</think>", "<｜")


def loads(raw):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, "duplicate JSON field")
            value[key] = item
        return value
    return json.loads(raw, object_pairs_hook=unique)


def inside(root, name):
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()), "evidence path escapes bundle")
    return path


def request_body(directory):
    raw = (directory / "request.http").read_bytes()
    head, separator, body = raw.partition(b"\r\n\r\n")
    require(separator and head.startswith(b"POST /v1/chat/completions HTTP/1.1\r\n"), "wrong request route")
    lengths = [line.split(b":", 1)[1].strip() for line in head.split(b"\r\n") if line.lower().startswith(b"content-length:")]
    require(len(lengths) == 1 and int(lengths[0]) == len(body), "request length differs")
    return loads(body)


def schema_valid(value, schema, root=None):
    """Validate the JSON Schema constructs used by the pinned real tool surface."""
    root = schema if root is None else root
    if "$ref" in schema:
        ref = schema["$ref"]
        require(ref.startswith("#/"), "external tool schema reference")
        target = root
        for piece in ref[2:].split("/"):
            target = target[piece.replace("~1", "/").replace("~0", "~")]
        schema_valid(value, target, root)
    for group in ("anyOf", "oneOf", "allOf"):
        if group in schema:
            matches = 0
            for option in schema[group]:
                try:
                    schema_valid(value, option, root)
                    matches += 1
                except (ValueError, TypeError, KeyError):
                    pass
            require(matches > 0 if group == "anyOf" else matches == 1 if group == "oneOf" else matches == len(schema[group]), "tool schema alternatives differ")
    kinds = {"object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str),
             "integer": type(value) is int, "number": type(value) in (int, float), "boolean": type(value) is bool, "null": value is None}
    declared = schema.get("type")
    if declared:
        require(any(kinds.get(t, False) for t in (declared if isinstance(declared, list) else [declared])), "tool argument type differs")
    if "enum" in schema:
        require(value in schema["enum"], "tool argument enum differs")
    if "const" in schema:
        require(value == schema["const"], "tool argument const differs")
    if isinstance(value, dict):
        require(set(schema.get("required", [])) <= value.keys(), "missing required tool argument")
        properties = schema.get("properties", {})
        for key, item in value.items():
            if key in properties:
                schema_valid(item, properties[key], root)
            elif schema.get("additionalProperties") is False:
                raise ValueError("unexpected tool argument")
            elif isinstance(schema.get("additionalProperties"), dict):
                schema_valid(item, schema["additionalProperties"], root)
    if isinstance(value, list):
        require(len(value) >= schema.get("minItems", 0) and len(value) <= schema.get("maxItems", float("inf")), "tool array bounds")
        if "items" in schema:
            for item in value:
                schema_valid(item, schema["items"], root)
    if isinstance(value, str):
        require(len(value) >= schema.get("minLength", 0) and len(value) <= schema.get("maxLength", float("inf")), "tool string bounds")
        if "pattern" in schema:
            require(re.search(schema["pattern"], value) is not None, "tool argument pattern differs")
    if type(value) in (float, int):
        require(value >= schema.get("minimum", -float("inf")) and value <= schema.get("maximum", float("inf")), "tool number bounds")


def assemble_calls(fragments):
    calls = {}
    for fragment in fragments:
        index = fragment.get("index")
        require(type(index) is int and index >= 0, "tool delta index missing")
        if index not in calls:
            require(fragment.get("id") and fragment.get("type") == "function", "tool head lacks id/type")
            calls[index] = {"id": fragment["id"], "name": "", "arguments": ""}
        elif "id" in fragment:
            require(fragment["id"] == calls[index]["id"], "tool id changed")
        function = fragment.get("function", {})
        for key in ("name", "arguments"):
            if key in function:
                require(isinstance(function[key], str), "nontext tool fragment")
                calls[index][key] += function[key]
    require(set(calls) == set(range(len(calls))), "missing tool delta index")
    result = list(calls.values())
    require(len({c["id"] for c in result}) == len(result), "duplicate tool call id")
    for call in result:
        require(call["name"], "missing tool name")
        call["arguments"] = loads(call["arguments"])
        require(isinstance(call["arguments"], dict), "tool arguments not an object")
    return result


def validate_call(calls, body, expected):
    require(len(calls) == 1, "expected exactly one planned tool call")
    call = calls[0]
    require(call["name"] == expected["name"], "semantically wrong tool")
    schemas = [t["function"]["parameters"] for t in body.get("tools", []) if t.get("type") == "function" and t.get("function", {}).get("name") == call["name"]]
    require(len(schemas) == 1, "tool absent/duplicated in actual client schema")
    schema_valid(call["arguments"], schemas[0])
    # Descriptions are informational; paths, commands and write payload are not.
    actual = {k: v for k, v in call["arguments"].items() if k != "i" and v is not None}
    wanted = {k: v for k, v in expected["arguments"].items() if k != "i" and v is not None}
    require(actual == wanted, "semantically wrong tool arguments")
    return call


def text_content(message):
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    require(isinstance(content, list), "nontext tool result")
    require(all(isinstance(x, dict) and x.get("type") == "text" for x in content), "unsupported tool result blocks")
    return "".join(x["text"] for x in content)


def validate_prompt(message, prompt, workspace, turn):
    content = message["content"]
    blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
    require(bool(blocks) and all(b.get("type") == "text" for b in blocks) and blocks[-1]["text"] == prompt, "resumed user turn changed")
    if turn == 0:
        reminder = r"<system-reminder>\nToday: \d{4}-\d{2}-\d{2}; current working directory: '" + re.escape(workspace) + r"'\. Do not repeat this information in your reply\.\n</system-reminder>"
        require(len(blocks) == 2 and re.fullmatch(reminder, blocks[0]["text"]) is not None, "unrecognized startup context")
    else:
        require(len(blocks) == 1, "unexpected resumed context injection")


def complete_history(messages):
    calls, results = {}, {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            require(call["id"] not in calls, "duplicate historical tool call")
            calls[call["id"]] = call
        if message.get("role") == "tool":
            key = message.get("tool_call_id")
            require(key in calls and key not in results, "orphan/duplicate tool result")
            results[key] = message
    require(calls.keys() == results.keys(), "unanswered historical tool call")
    return calls, results


def validate_settings(body, plan):
    require(body["model"] == plan["model"], "request model changed")
    require(all(body.get(k) == v for k, v in {**SAMPLING, **ARMS[plan["arm"]], "enable_thinking": plan["thinking"] != "off"}.items()), "sampling/numerical arm changed")
    require(body.get("reasoning_effort") == (plan["thinking"] if plan["thinking"] != "off" else None), "per-session effort changed")
    require(body.get("max_tokens", body.get("max_completion_tokens")) == plan["output_tokens"], "output budget changed")


def reasoning_observation(body, trace):
    return {"requested_enable_thinking": body.get("enable_thinking"),
            "requested_effort": body.get("reasoning_effort"),
            "reasoning_present": bool(trace.strip()), "reasoning_characters": len(trace)}


def validate_stream(directory, body):
    stream, transport = replay(directory, True)
    require(transport["complete"] and not transport.get("error"), "incomplete/error transaction")
    for filename, field in (("request.http", "request_sha256"), ("response.http", "response_sha256")):
        if field in transport:
            require(digest(directory / filename) == transport[field], "wire digest differs")
    p, _, n = usage_counts(stream.usage)
    budget = body.get("max_tokens", body.get("max_completion_tokens"))
    require(type(budget) is int and budget > 0, "missing explicit output budget")
    observed = stream.finish_stream(p, budget, body["model"])
    observed["reasoning_observation"] = reasoning_observation(body, observed["reasoning"])
    calls = assemble_calls(observed["tool_fragments"])
    require((observed["finish_reason"] == "tool_calls") == bool(calls), "tool finish_reason inconsistent")
    if observed["finish_reason"] == "length":
        require(n == budget, "length finish before output budget")
        raise ValueError("real output truncation: retained, task incomplete")
    observed["calls"] = calls
    observed["semantic_ttft_ms"] = (observed["first_ns"]["semantic"] - transport["started_ns"]) / 1e6
    observed["prompt_count_provenance"] = "server usage; no independent general-chat template/token ledger"
    require(observed["semantic_ttft_ms"] >= 0, "semantic token predates request")
    return observed, transport


def validate_unary(value, body, expected=None, expected_text=None):
    require(value.get("model") == body["model"] and len(value["choices"]) == 1, "unary identity/choices differ")
    choice = value["choices"][0]
    require(choice.get("index") == 0, "wrong unary choice index")
    message = choice["message"]
    require(isinstance(message, dict) and message.get("role") == "assistant", "invalid unary message channel")
    for field in ("content", "reasoning_content"):
        require(message.get(field) is None or isinstance(message[field], str), "non-text unary " + field)
    content = message.get("content") if message.get("content") is not None else ""
    trace = message.get("reasoning_content") if message.get("reasoning_content") is not None else ""
    require(not any(marker in content for marker in MARKERS), "unary content control markers")
    usage_counts(value["usage"])
    timing_rates(value["usage"], value.get("timings"))
    raw_calls = message.get("tool_calls") or []
    calls = [{"id": c["id"], "name": c["function"]["name"], "arguments": loads(c["function"]["arguments"])} for c in raw_calls]
    require((choice["finish_reason"] == "tool_calls") == bool(calls), "unary finish inconsistent")
    require(choice["finish_reason"] in ("stop", "tool_calls"), "unary truncated/error finish")
    if expected is not None:
        validate_call(calls, body, expected)
    elif expected_text is not None:
        require(not calls and content.strip() == expected_text, "unary semantic task mismatch")
    return {"content": content, "reasoning_observation": reasoning_observation(body, trace)}


def validate_direct(root, manifest, source_requests):
    observations = manifest["direct_observations"]
    replays = [row for row in observations if row["kind"] == "unary-replay"]
    require(len(replays) == len(source_requests), "missing unary replay observations")
    seen = set()
    summaries = []
    for row in replays:
        key = row["source"]
        require(key in source_requests and key not in seen, "duplicate/unknown replay association")
        seen.add(key)
        original, expected, expected_text = source_requests[key]
        body = request_body(inside(root, row["wire"]))
        wanted = {**original, "stream": False}
        wanted.pop("stream_options", None)
        require(body == wanted and row["source_body_sha256"] == hashlib.sha256(encode(original)).hexdigest(), "unary replay changed matched settings/body")
        value, _ = replay(inside(root, row["wire"]))
        validate_settings(body, manifest["plan"])
        observed = validate_unary(value, body, expected, expected_text)
        summaries.append({**row, "reasoning_observation": observed["reasoning_observation"]})
    for kind, expected in (("structured", STRUCTURED_EXPECTED), ("image", IMAGE_EXPECTED)):
        rows = [r for r in observations if r["kind"] == kind]
        require(len(rows) == 1 and rows[0]["surface"] == "direct-api-not-omp", "direct observation surface mislabeled/missing")
        wire = inside(root, rows[0]["wire"])
        body = request_body(wire)
        require(body["stream"] is False and body["model"] == manifest["plan"]["model"], "direct request model/mode differs")
        validate_settings(body, manifest["plan"])
        value, _ = replay(wire)
        observed = validate_unary(value, body)
        text = observed["content"]
        summaries.append({**rows[0], "reasoning_observation": observed["reasoning_observation"]})
        if kind == "structured":
            require(body.get("response_format", {}).get("type") == "json_schema", "no structured schema requested")
            require(body["response_format"]["json_schema"]["schema"] == STRUCTURED_SCHEMA, "structured schema differs from fixture")
            data = loads(text)
            schema_valid(data, body["response_format"]["json_schema"]["schema"])
            require(data == expected, "schema-valid but semantically wrong result")
        else:
            images = [part["image_url"]["url"] for m in body["messages"] if isinstance(m.get("content"), list) for part in m["content"] if part.get("type") == "image_url"]
            require(images == [IMAGE_DATA_URL], "vision request differs from actual fixture image")
            require(body["messages"] == [{"role": "user", "content": [
                {"type": "text", "text": IMAGE_PROMPT},
                {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}}]}],
                "vision prompt differs from frozen visible-content task")
            require(text == expected, "semantically wrong image result")
    require(len(observations) == len(replays) + 2, "unknown direct observation")
    return summaries


def validate_reference(root, manifest):
    if manifest["purpose"] == "simulated-external-service":
        return
    before, after = manifest["reference_identity"], manifest["postflight"]
    for binding, phase in ((before, "preflight"), (after, "postflight")):
        require(binding["verified"] and binding["lock_sha256"] == digest(DEFAULT_LOCK)
                and binding["binary_sha256"] == BINARY_SHA256, "reference identity differs from B2")
        require(binding["source"]["tag_commit"] == TAG_COMMIT and binding["source"]["files"] == SOURCE_BLOBS, "reference source provenance differs")
        owner = binding["owner"]
        require(owner["explicit_levers"] == LEVERS and owner["model"] == manifest["plan"]["model"], "reference numerical profile/model changed")
        for name, expected in binding["inputs"].items():
            require(digest(root / phase / (name + ".json")) == expected, "reference input receipt changed")
        props, _ = replay(root / phase / "props")
        models, _ = replay(root / phase / "models")
        require(props == binding["props"] and models == binding["models"], "reference live capture differs from receipt")
        require(props["settings"] == SERVER_PROFILE and props["default_generation_settings"]["n_ctx"] == CONTEXT, "reference effective profile changed")
    require(before["owner"] == after["owner"] and before["inputs"] == after["inputs"], "parent endpoint ownership/input identity changed")


def validate_run(root):
    root = Path(root)
    manifest = loads((root / "manifest.json").read_bytes())
    require(manifest["schema"] == SCHEMA and manifest["collected"], "incomplete collection")
    require(manifest["client_identity"].get("verified") is True and manifest["client_identity"]["pin"] == PIN
            and manifest["client_identity"]["sha256"] == PIN["sha256"], "actual reproducible client identity missing")
    require(manifest["purpose"] in ("reference-observation-only", "simulated-external-service"), "unlabeled service boundary")
    validate_reference(root, manifest)
    for name, expected in manifest["files"].items():
        require(digest(inside(root, name)) == expected, f"evidence changed: {name}")
    for name, expected in manifest["collector_sources"].items():
        require(digest(Path(__file__).parent / name) == expected, "collector source differs from capture")
    transports = {name: loads((inside(root, name) / "transport.json").read_bytes()) for name in manifest["proxy_records"]}
    plan = manifest["plan"]
    require(plan["clients"] in (1, 4) and len(manifest["clients"]) == plan["clients"], "incomplete client cohort")
    clients = manifest["clients"]
    for field in ("session_id", "root", "workspace", "session_dir", "sentinel"):
        require(len({c[field] for c in clients}) == len(clients), "shared conversation state roots")
    source_requests, summaries, sessions = {}, [], []
    all_sentinels = {c["sentinel"] for c in clients}
    for client in clients:
        require(client["thinking"] == plan["thinking"] and len(client["turns"]) == 6, "effort/resumed turn count changed")
        require(client["fixture"].get("verified") is True, "fixture final code/test outcome failed")
        current = inside(root, Path(client["root"]).name)
        require(client["pin"] == PIN and client["sandbox"]["enforced"], "client pin or sandbox missing")
        require(digest(current / "sandbox.sb") == client["sandbox"]["sha256"], "sandbox identity differs")
        for name, expected in client["config_sha256"].items():
            require(digest(current / "agent" / name) == expected, "isolated config identity differs")
        wanted = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in fixture_files(client["sentinel"], final=True).items()}
        require(client["fixture"]["sha256"] == wanted and client["fixture"]["diff"] == expected_diff(), "final fixture identity/diff differs")
        for name, expected in wanted.items():
            require(digest(current / "workspace" / name) == expected, "final fixture bytes differ")
        cargo = client["fixture"]["cargo"]
        require(cargo["exit"] == 0 and cargo["cleanup"]["reaped"] and cargo["cleanup"]["process_group_absent"], "actual final tiny-crate test failed")
        for receipt in (client["fixture"]["diff_command"], cargo, client["bootstrap"], *client["turns"]):
            require(receipt.get("confinement") == {
                "policy_sha256": client["sandbox"]["sha256"],
                "env_sha256": client["env_sha256"], "controls_verified": True},
                "verification/client confinement identity differs")
            require(receipt["argv"][:3] == ["/usr/bin/sandbox-exec", "-p", client["sandbox"]["text"]]
                    and receipt["env"] == client["env"], "trusted inline policy/environment not reused")
        require(len(client["prompts"]) == 6, "missing frozen resumed prompts")
        bootstrap_records = [name for name, t in transports.items() if t.get("session_id") == client["session_id"] and t.get("turn") == 0]
        require(len(bootstrap_records) == 1, "missing/duplicate actual session bootstrap")
        bootstrap = client["bootstrap"]
        require(bootstrap["exit"] == 0 and bootstrap["cleanup"]["reaped"] and bootstrap["cleanup"]["process_group_absent"]
                and "--session-id" in bootstrap["argv"] and "--resume" not in bootstrap["argv"], "actual session bootstrap failed")
        initial_body = request_body(inside(root, bootstrap_records[0]))
        require(initial_body["model"] == plan["model"] and initial_body["stream"] is True, "bootstrap model/mode differs")
        validate_settings(initial_body, plan)
        require(not any(s in encode(initial_body).decode() for s in all_sentinels - {client["sentinel"]}), "bootstrap leaked another client state")
        initial_observed, _ = validate_stream(inside(root, bootstrap_records[0]), initial_body)
        require(not initial_observed["calls"] and initial_observed["content"].strip() == bootstrap_content(client["sentinel"]), "bootstrap semantic outcome differs")
        validate_prompt(initial_body["messages"][-1], client["bootstrap_prompt"], client["workspace"], 0)
        source_requests[bootstrap_records[0]] = (initial_body, None, bootstrap_content(client["sentinel"]))
        summaries.append({"wire": bootstrap_records[0], "client": client["sentinel"], "session_id": client["session_id"],
                          "client_pid": bootstrap["pid"], "turn": "bootstrap", "usage": initial_observed["usage"],
                          "rates": initial_observed["rates"], "semantic_ttft_ms": initial_observed["semantic_ttft_ms"],
                          "reasoning_observation": initial_observed["reasoning_observation"]})
        reasoning_responses = int(initial_observed["reasoning_observation"]["reasoning_present"])
        reasoning_characters = initial_observed["reasoning_observation"]["reasoning_characters"]
        response_count = 1
        prior = initial_body["messages"]
        seen_ids = set()
        for turn, receipt in enumerate(client["turns"]):
            require(receipt["exit"] == 0 and receipt["cleanup"]["reaped"] and receipt["cleanup"]["process_group_absent"], "client process failed or cleanup unproven")
            require(receipt["session_id"] == client["session_id"] and receipt["turn"] == turn and type(receipt["pid"]) is int and receipt["pid"] > 0, "client process/session/turn association differs")
            require("--resume" in receipt["argv"] and "--session-id" not in receipt["argv"], "coding turn is not explicitly resumed")
            records = [name for name, transport in transports.items() if transport.get("session_id") == client["session_id"] and transport.get("turn") == turn + 1]
            require(len(records) == 2, "unexpected/missing request, retry or repair")
            entries = []
            for name in records:
                wire = inside(root, name)
                body = request_body(wire)
                require(body["model"] == plan["model"] and body["stream"] is True, "client model/mode changed")
                require({t["function"]["name"] for t in body.get("tools", [])} == {"read", "write", "bash"}, "unrestricted/unexpected tool surface")
                validate_settings(body, plan)
                if prior is not None:
                    require(body["messages"][:len(prior)] == prior, "resumed conversation prefix changed")
                users = [m for m in body["messages"] if m.get("role") == "user"]
                require(len(users) == turn + 2, "resumed user turn duplicated or missing")
                validate_prompt(users[-1], client["prompts"][turn], client["workspace"], turn + 1)
                if not entries:
                    extension = body["messages"][len(prior):]
                    require(len(extension) == 2 and extension[0].get("role") == "assistant"
                            and text_content(extension[0]).strip() == (bootstrap_content(client["sentinel"]) if turn == 0 else final_content(turn - 1, client["sentinel"])),
                            "previous assistant final was not resumed")
                observed, transport = validate_stream(wire, body)
                require(transport.get("client_id") == client["sentinel"], "proxy/client association differs")
                require(transport.get("pid") in (None, receipt["pid"]), "proxy/client PID association differs")
                require(not any(s in encode(body).decode() + observed["content"] for s in all_sentinels - {client["sentinel"]}), "foreign client sentinel leaked")
                history_calls, _ = complete_history(body["messages"])
                allowed = seen_ids if not entries else seen_ids | {call["id"] for call in entries[0][1]["calls"]}
                require(history_calls.keys() == allowed, "unobserved/injected historical tool call")
                summaries.append({"wire": name, "client": client["sentinel"], "session_id": client["session_id"], "client_pid": receipt["pid"], "turn": turn, "usage": observed["usage"], "rates": observed["rates"], "semantic_ttft_ms": observed["semantic_ttft_ms"],
                                  "reasoning_observation": observed["reasoning_observation"],
                                  "common_prefix_messages": len(prior) if prior else 0,
                                  "common_prefix_tokens": {"status": "required-not-collected", "reason": "general omp/tool template tokens not exposed; JSON/message prefix is not a token ledger"}})
                entries.append((body, observed))
                prior = body["messages"]
                reasoning_responses += int(observed["reasoning_observation"]["reasoning_present"])
                reasoning_characters += observed["reasoning_observation"]["reasoning_characters"]
                response_count += 1
            expected = expected_call(turn, Path(client["workspace"]), client["sentinel"])
            call = validate_call(entries[0][1]["calls"], entries[0][0], expected)
            require(call["id"] not in seen_ids, "reused tool id across turns")
            seen_ids.add(call["id"])
            messages = entries[1][0]["messages"]
            calls, results = complete_history(messages)
            require(call["id"] in calls and call["id"] in results, "tool not answered exactly once")
            historical = calls[call["id"]]
            require(historical["function"]["name"] == call["name"] and loads(historical["function"]["arguments"]) == call["arguments"], "tool call changed before execution")
            result = text_content(results[call["id"]])
            require(all(piece in result for piece in expected.get("result_contains", [])), "tool result semantically wrong")
            require(not entries[1][1]["calls"] and entries[1][1]["content"].strip() == final_content(turn, client["sentinel"]), "turn semantic outcome differs")
            source_requests[records[0]] = (entries[0][0], expected, None)
            source_requests[records[1]] = (entries[1][0], None, final_content(turn, client["sentinel"]))
        require(len(seen_ids) == 6, "incomplete tools")
        require(plan["thinking"] == "off" or reasoning_responses > 0,
                f'client {client["sentinel"]} lacks nonempty SSE reasoning evidence')
        sessions.append({"client": client["sentinel"], "session_id": client["session_id"],
                         "requested_mode": client["thinking"], "sse_responses": response_count,
                         "reasoning_responses": reasoning_responses,
                         "reasoning_characters": reasoning_characters})
    require(len(source_requests) == len(manifest["proxy_records"]), "orphan proxy transactions")
    require(manifest["cleanup"].get("verified") is True, "owned proxy/client cleanup incomplete")
    direct_summaries = validate_direct(root, manifest, source_requests)
    require(manifest["required_not_collected"], "remaining B6 gaps erased")
    return {"verified": True, "meaning": "captured client/tool/wire consistency, NOT B6 threshold freeze or model acceptance", "purpose": manifest["purpose"], "observations": summaries,
            "sessions": sessions, "direct_observations": direct_summaries,
            "required_not_collected": manifest["required_not_collected"]}
