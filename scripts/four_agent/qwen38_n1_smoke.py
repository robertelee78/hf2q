#!/usr/bin/env python3
"""Live coding agent for N1 or one of four N4 clients; one external server only."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import time
from urllib.parse import urlsplit

from qwen38_n1_verdict import (FIXTURE_SHA, PROFILE, RAW_LIMIT, WORKFLOW, Invalid, SSE, Workflow,
                              loads, max_tools, qualify, require, streamed, unary, wire)
from qwen38_n1_tools import Tools
import qwen38_n1_process as child
import coding_family as family_contract
from f2_semantic import semantic_timing_v3, append_semantic_event, clock_ns, CLOCK_ID

PREFLIGHT = {"source_binary_bound", "model_identity_bound", "ctx262144_slots1_verified",
             "auto_tq8_text_only_verified", "profile24g_ack_verified",
             "no_glp_graft_disk_persistence", "greedy_omissions_rep105_thinking2048_512",
             "auto_lazy_tool_grammar_charged", "cpu_owned_io_3g_tool2g_client128m",
             "external_memory_guard_running", "sandbox_confinement_verified"}
INTERRUPTED = False


def interrupted(signum, _frame):
    global INTERRUPTED
    INTERRUPTED = True
    raise KeyboardInterrupt(f"signal {signum}")


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def new_output(path):
    path = Path(path).absolute()
    require(not path.exists(), "output must be new")
    for ancestor in (path.parent, *path.parents):
        require(not (ancestor / ".git").exists(), "private output must be outside Git")
    require(path.parent.is_dir() and not path.parent.is_symlink(), "output parent")
    path.mkdir(mode=0o700)
    return path.resolve()


def approval(args):
    require(child.digest(args.approval) == args.approval_sha256, "approval hash")
    packet = loads(Path(args.approval).read_bytes())
    n4 = args.diagnostic_slots == 4
    workload = variant = None
    if n4:
        from qwen_n4_live_smoke import (
            preflight, task_instance, validate_agent_binding, workload_variant, agent_cache_control)
        validate_agent_binding(packet, args.agent_id, args.run_id, args.server_pid,
                               args.barrier_dir, args.barrier_token, args.output, args.family, args.engine_kind,
                               args.instance)
        workload = task_instance(packet, args.instance)
        variant = workload_variant(packet, args.workload)
        require(variant is None or (getattr(args, "benchmark_profile", None) is None and
                (workload is None or variant.composes_with_instance)),
                "this workload variant does not compose with a task instance or benchmark profile")
    else:
        require(args.instance is None, "task instances are four-agent only")
        require(args.workload is None, "workload variants are four-agent only")
        require(packet.get("schema") == family_contract.schema(args.family, "approval", 1), "approval schema")
    family_contract.validate_selection(args.family, args.engine_kind, args.diagnostic_slots)
    require(packet.get("engine_kind", "hf2q") == args.engine_kind, "engine approval mismatch")
    family_contract.validate_binding(packet, args.family, args.diagnostic_slots)
    require(packet.get("base_url") == args.base_url and packet.get("model") == args.model and
            packet.get("server_pid") == args.server_pid, "server identity drift")
    keys = family_contract.preflight(preflight(PREFLIGHT) if n4 else PREFLIGHT, args.family)
    if args.engine_kind == "peer":
        from family_peer import preflight as peer_preflight
        keys = peer_preflight(keys, args.family)
    elif args.engine_kind in family_contract.ADAPTER_KINDS:
        from native_peers import adapter
        keys = adapter(args.engine_kind).preflight(keys, args.family)
    setup = getattr(args, "request_setup", None)
    if setup is not None:
        import request_setup
        request_setup.validate_activation(setup, packet, args.family, args.engine_kind, args.diagnostic_slots)
        keys = request_setup.preflight(keys, setup)
    else:
        require(packet.get("request_setup") is None, "request-setup approval requires explicit CLI opt-in")
    repair = getattr(args, "repair_turns", 0)
    if repair:
        require(n4 and family_contract.repair_allowed(args.family, args.engine_kind, packet.get("family_controls"))
                and getattr(args, "benchmark_profile", None) is None,
                "repair turns are four-agent Qwen hf2q/peer/Splash-qwen36 runs without a benchmark profile")
    require(packet.get("repair_turns") == (repair or None), "repair-turn approval binding")
    require(set(packet.get("preflight", {})) == keys and
            all(v is True for v in packet["preflight"].values()), "preflight unknown")
    require(packet.get("sandbox_proof_sha256") == args.sandbox_proof_sha256,
            "sandbox proof binding")
    require(packet.get("cargo_sha256") == child.digest(args.cargo), "compiler provenance")
    require(packet.get("sandbox_exec_sha256") == child.digest(args.sandbox_exec), "sandbox executable")
    require(packet.get("fixture_sha256") == FIXTURE_SHA and packet.get("workflow_sha256") ==
            hashlib.sha256(WORKFLOW.encode()).hexdigest(), "new N1 workload identity")
    source_paths = [Path(__file__).with_name(n) for n in (
        "qwen38_n1_smoke.py", "qwen38_n1_tools.py", "qwen38_n1_process.py",
        "qwen38_n1_verdict.py", "test_qwen38_n1_verdict.py",
        "coding_family.py", "test_coding_family.py", "f2_semantic.py")]
    if args.family == "gemma4" and args.engine_kind == "peer":
        source_paths.append(Path(__file__).with_name("ds4_file_digest.py"))
    if n4:
        native = ()
        if args.engine_kind in family_contract.ADAPTER_KINDS:
            from native_peers import adapter
            native = adapter(args.engine_kind).CLIENT_MODULES
        source_paths += [Path(__file__).with_name(n) for n in
                         ("qwen_n4_live_smoke.py", "test_qwen_n4_live_smoke.py",
                          "qwen_n4_peer.py", "test_qwen_n4_peer.py",
                          "family_peer.py", "test_family_peer.py") + native]
    if getattr(args, "benchmark_profile", None) is not None:
        from gemma_matched_profile import EXTRA_MODULES, validate_activation
        validate_activation(args.benchmark_profile, packet, args.family, args.engine_kind, args.diagnostic_slots)
        source_paths += [Path(__file__).with_name(n) for n in EXTRA_MODULES]
    else:
        require(packet.get("benchmark_profile") is None, "benchmark approval requires explicit CLI opt-in")
    if setup is not None:
        source_paths += [Path(__file__).with_name(n) for n in request_setup.EXTRA_MODULES]
    if workload is not None:
        from coding_instances import MODULES as INSTANCE_MODULES
        require(getattr(args, "benchmark_profile", None) is None,
                "task instances use the canonical scorer, not a benchmark profile")
        source_paths += [Path(__file__).with_name(n) for n in INSTANCE_MODULES]
    if variant is not None:
        source_paths += [Path(__file__).with_name(n) for n in variant.modules]
    require(packet.get("sources") == {p.name: child.digest(p) for p in source_paths}, "client source drift")
    require(packet.get("approved") is True, "explicit internal operating approval absent")
    if n4:
        agent_cache_control(packet, variant, args.family, args.engine_kind, args.run_id, args.server_pid)
    else:
        require(packet.get("c2_cache_control") is None and packet.get("c2_observation_sources") is None,
                "C2 cold control is four-agent only")
    proof = child.validate_proof(args.sandbox_proof, args.sandbox_proof_sha256)
    require(proof.get("cargo_sha256") == packet["cargo_sha256"] and
            proof.get("sandbox_exec_sha256") == packet["sandbox_exec_sha256"],
            "sandbox capability executable mismatch")
    sdk = Path(packet.get("sdk_root", "")).resolve()
    require(sdk.is_absolute() and sdk.name.endswith(".sdk") and
            str(sdk).startswith(("/Library/Developer/", "/Applications/")), "exact trusted SDK root")
    require(proof.get("sdk_root") == str(sdk) and
            proof.get("toolchain_root") == str(Path(args.cargo).resolve().parent.parent),
            "sandbox toolchain/SDK proof mismatch")
    os.kill(args.server_pid, 0)
    return packet, workload, variant


def initial_messages(fixture_messages, prompt_identity=None, workload=None):
    """Turn-0 history: canonical fixture request, optional N4 identity, the instance's task, then the workflow."""
    messages = [dict(m) for m in fixture_messages]
    require(len(messages) == 2 and messages[-1]["role"] == "user", "initial task")
    if prompt_identity is not None:
        messages[0]["content"] = prompt_identity + "\n\n" + messages[0]["content"]
    if workload is not None:
        messages[-1]["content"] = workload.user
    messages[-1]["content"] += "\n\n" + (WORKFLOW if workload is None else workload.workflow)
    return messages


def request_timeout(_signum, _frame):
    raise TimeoutError("absolute request deadline")


def build_request(model, messages, schemas, turn, family="qwen", engine_kind="hf2q", setup=None):
    """Actual shared request construction, before the exchange wire boundary.
    `setup` is an explicit request_setup.py name; None is the canonical request."""
    if family == "deepseek41":
        family_contract.validate_selection(family, engine_kind, 4)
    request = {"model": model, "messages": messages, "tools": schemas,
               "tool_choice": "auto", "max_completion_tokens": 8192,
               "logprobs": False, "hf2q_overflow_policy": "reject", "stream": streamed(family, turn)}
    family_contract.request_controls(request, family)
    if setup is not None:
        import request_setup
        require(family == "qwen", "request setups are Qwen only")
        request_setup.apply(request, setup)
    require(engine_kind in family_contract.ENGINE_KINDS, "unknown request engine")
    if engine_kind == "peer":
        from family_peer import request_controls as peer_request_controls
        request = peer_request_controls(request, family, setup)
    elif engine_kind in family_contract.ADAPTER_KINDS:
        require(setup is None, "request setups run on hf2q or the same-GGUF peer only")
        from native_peers import adapter
        request = adapter(engine_kind).request_controls(request, family)
    if request["stream"]:
        request["stream_options"] = {"include_usage": True}
    return request


def exchange(base, request, output, turn, seen, deadline=900, engine_kind="hf2q", family="qwen", on_first_token=None,
             setup=None, assistant_policy=None, *, cache_miss_allowed=False):
    """`on_first_token(monotonic_ns)` runs once, at the first streamed reasoning or semantic token.
    `assistant_policy` replaces the canonical per-turn protocol (a repair-turn `Workflow.policy`)."""
    if family == "deepseek41":
        family_contract.validate_selection(family, engine_kind, 4)
        require(not cache_miss_allowed, "Flash-1214 requires follow-up prefix reuse")
    if engine_kind != "hf2q":
        if engine_kind == "peer":
            from family_peer import canonical
            native = canonical(request, family, setup)
        else:
            from native_peers import adapter
            native = adapter(engine_kind).canonical(request, family)
        # Validate the unchanged canonical envelope (native fields must be the
        # adapter's exact values), then serialize the actual native-engine wire.
        wire(native, family, setup)
        raw_request = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
    else:
        raw_request = wire(request, family, setup)
    (output / "request.json").write_bytes(raw_request)
    endpoint = urlsplit(base)
    require(endpoint.scheme == "http" and endpoint.hostname == "127.0.0.1" and endpoint.port and
            endpoint.path == "/v1" and not endpoint.query and not endpoint.fragment and
            endpoint.username is None, "only bound loopback /v1 endpoint allowed")
    connection = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=900)
    started_ns = clock_ns()
    semantic_events_ns, progress_events_ns = [], []
    started = time.monotonic()
    previous_alarm = signal.signal(signal.SIGALRM, request_timeout)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, deadline)
    record = {"turn": turn, "stream": request["stream"], "request_bytes": len(raw_request),
              "request_sha256": hashlib.sha256(raw_request).hexdigest(), "semantic_ttft_seconds": None,
              "first_reasoning_seconds": None, "first_frame_seconds": None}
    total = 0
    try:
        require(not INTERRUPTED, "interrupted before request")
        connection.request("POST", "/v1/chat/completions", raw_request,
                           {"Content-Type": "application/json", "Connection": "close"})
        response = connection.getresponse()
        record["http_status"] = response.status
        record["headers"] = response.getheaders()
        save(output / "response-headers.json", record)
        require(response.status == 200, "API/context reject; no retry or summary")
        content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip()
        require(content_type == ("text/event-stream" if request["stream"] else "application/json"),
                "response media type")
        with (output / "response.bin").open("xb") as archive:
            if not request["stream"]:
                chunks = []
                while True:
                    require(time.monotonic() - started <= deadline and not INTERRUPTED, "request deadline")
                    if connection.sock is not None:
                        connection.sock.settimeout(max(0.001, deadline - (time.monotonic() - started)))
                    block = response.read1(16384)
                    require(time.monotonic() - started <= deadline, "absolute postread deadline")
                    if not block:
                        break
                    archive.write(block)
                    total += len(block)
                    require(total <= RAW_LIMIT, "response wire32MiB envelope")
                    chunks.append(block)
                message, call, stats = unary(b"".join(chunks), request["model"], turn, seen, engine_kind,
                                             assistant_policy=assistant_policy,
                                             cache_miss_allowed=cache_miss_allowed)
            else:
                parser = SSE(request["model"], turn, seen, engine_kind, assistant_policy=assistant_policy,
                             cache_miss_allowed=cache_miss_allowed)
                frame, pending = [], bytearray()
                while True:
                    require(time.monotonic() - started <= deadline and not INTERRUPTED, "request deadline")
                    block = response.read1(16384)
                    require(time.monotonic() - started <= deadline, "absolute postread deadline")
                    if not block:
                        break
                    archive.write(block)
                    total += len(block)
                    require(total <= RAW_LIMIT, "SSE raw32MiB envelope")
                    pending.extend(block)
                    while b"\n" in pending:
                        raw_line, _, rest = pending.partition(b"\n")
                        pending = bytearray(rest)
                        line = raw_line[:-1] if raw_line.endswith(b"\r") else raw_line
                        if line.startswith(b":"):
                            continue
                        if line:
                            require(line.startswith(b"data: "), "unexpected SSE field")
                            frame.append(line[6:])
                        else:
                            require(len(frame) <= 1, "unexpected multiline SSE data")
                            if not frame:
                                continue
                            elapsed = time.monotonic() - started
                            if record["first_frame_seconds"] is None:
                                record["first_frame_seconds"] = elapsed
                            before = len(parser.message["reasoning_content"])
                            semantic = parser.feed(frame[0].decode("utf8", "strict"))
                            grew = len(parser.message["reasoning_content"]) > before
                            if semantic or grew:
                                # Progress is any decoded delta (reasoning or semantic); semantic
                                # events are the subset that counts for TTFT.
                                event_ns = clock_ns()
                                append_semantic_event(progress_events_ns, event_ns)
                                if semantic:
                                    append_semantic_event(semantic_events_ns, event_ns)
                            if semantic and record["semantic_ttft_seconds"] is None:
                                record["semantic_ttft_seconds"] = elapsed
                            if on_first_token is not None and (semantic or grew):
                                on_first_token(clock_ns())
                                on_first_token = None
                            if grew and record["first_reasoning_seconds"] is None:
                                record["first_reasoning_seconds"] = elapsed
                            frame = []
                require(not frame and not pending, "incomplete SSE line/frame")
                require(record["semantic_ttft_seconds"] is not None, "no semantic SSE progress")
                message, call, stats = parser.result()
        terminal_ns = clock_ns()
        if family == "deepseek41":
            require(not message.get("reasoning_content"), "Flash-1214 thinking-off response drift")
        record["f2_clock_id"] = CLOCK_ID
        record["semantic_timing_v3"] = semantic_timing_v3(
            started_ns, semantic_events_ns, terminal_ns, request["stream"], True)
        record["semantic_event_monotonic_ns"] = semantic_events_ns
        record["progress_event_monotonic_ns"] = progress_events_ns
        record["send_monotonic_ns"] = started_ns
        record["validated_terminal_monotonic_ns"] = terminal_ns
        record.update({"usage": stats, "elapsed_seconds": time.monotonic() - started,
                       "response_bytes": total, "response_sha256": child.digest(output / "response.bin")})
        save(output / "assembled-assistant.json", message)
        save(output / "receipt.json", record)
        return message, call, record
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base-url", "model", "output", "cargo", "toolchain", "sandbox-exec",
                   "sandbox-proof", "sandbox-proof-sha256", "approval", "approval-sha256"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--server-pid", required=True, type=int)
    parser.add_argument("--diagnostic-slots", type=int, choices=(1, 4), default=1)
    for name in ("agent-id", "run-id", "barrier-dir", "barrier-token"):
        parser.add_argument("--" + name)
    parser.add_argument("--family", choices=family_contract.FAMILIES, default="qwen")
    parser.add_argument("--engine-kind", choices=family_contract.ENGINE_KINDS, default="hf2q")
    parser.add_argument("--benchmark-profile", choices=("gemma-matched-v1",))
    parser.add_argument("--instance", type=int, help="N4 quality-campaign task instance (coding_instances.py)")
    parser.add_argument("--workload", help="N4 workload variant (long-context-v1 or divergent-edit-v1)")
    parser.add_argument("--phase-plan", help="Q3 phase plan from the four-agent coordinator (qwen_n4_live_smoke.py)")
    parser.add_argument("--phase-cohort", type=int, help="this agent's release cohort under --phase-plan")
    parser.add_argument("--request-setup", choices=("qwen36-vendor-coding-v1",),
                        help="explicit vendor request setup (request_setup.py), bound by the approval")
    parser.add_argument("--repair-turns", type=int, choices=(0, 1), default=0,
                        help="repair cycles after a failed run_tests (Workflow; Qwen3.6 operator decision), "
                             "bound by the approval; 0 is the canonical six-step protocol")
    args = parser.parse_args()
    family_contract.validate_selection(args.family, args.engine_kind, args.diagnostic_slots)
    phase = None
    if args.phase_plan is not None or args.phase_cohort is not None:
        from qwen_n4_live_smoke import agent_phase
        require(args.diagnostic_slots == 4 and args.instance is None and args.benchmark_profile is None
                and args.request_setup is None, "phase plans are four-agent controls of the canonical workload")
        phase = {"plan": args.phase_plan, "cohort": args.phase_cohort}
        require(agent_phase(args.phase_plan, args.agent_id) == phase, "agent outside its phase cohort")
    os.umask(0o077)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupted)
    output = new_output(args.output)
    n4 = args.diagnostic_slots == 4
    summary = {"schema": family_contract.schema(args.family, "agent-result" if n4 else "result", args.diagnostic_slots),
               "profile": family_contract.profile(args.family, args.diagnostic_slots), "family": args.family,
               "status": "Pending", "cleanup": False, "model_qualified": False,
               "turns": [], "tools": [], "independent_patch_review_required": True}
    if n4:
        summary.update(agent_id=args.agent_id, run_id=args.run_id, server_pid=args.server_pid,
                       diagnostic_slots=4, full_prefix_reuse="PendingPostOracle", barrier={"status": "Pending"})
        if phase is not None:
            summary["phase"] = phase
    tools = None
    try:
        packet, workload, variant = approval(args)
        cache_control = packet.get("c2_cache_control")
        if cache_control is not None:
            from qwen_n4_live_smoke import edit_cache_miss_allowed
            summary["c2_cache_control"] = cache_control
        if workload is not None:
            summary["instance"] = workload.record()
        if variant is not None:
            summary["workload_variant"] = variant.record()
        if args.request_setup is not None:
            summary["request_setup"] = args.request_setup
        if args.repair_turns:
            summary["repair_turns"] = args.repair_turns
        summary["engine_kind"] = args.engine_kind
        if args.family in ("deepseek4", "gemma4", "deepseek41"):
            summary["family_controls"] = packet["family_controls"]
        if args.family == "deepseek41":
            summary["model"] = args.model
        save(output / "approval-copy.json", packet)
        require(Path(args.cargo).is_absolute() and Path(args.cargo).is_file(), "verified absolute cargo")
        require(Path(args.sandbox_exec).is_absolute(), "verified absolute sandbox executable")
        require(args.toolchain == packet.get("toolchain"), "toolchain identity")
        fixture_path = Path(__file__).with_name("fixtures") / "canonical-coding-requests.json"
        require(child.digest(fixture_path) == FIXTURE_SHA, "canonical fixture drift")
        fixture = loads(fixture_path.read_bytes())
        initial = fixture[0]["request"]
        prompt_identity = None
        if n4:
            from qwen_n4_live_smoke import identity
            prompt_identity = identity(args.agent_id, args.run_id, args.instance)
            summary["initial_identity_sha256"] = hashlib.sha256(prompt_identity.encode()).hexdigest()
        messages = initial_messages(initial["messages"], prompt_identity, workload)
        initial_hash = hashlib.sha256(json.dumps(messages, ensure_ascii=False,
                                               separators=(",", ":")).encode()).hexdigest()
        summary["initial_messages_sha256"] = initial_hash
        schemas = initial["tools"]
        for tool in schemas:
            tool["function"]["strict"] = False
        tool_class = Tools
        if args.benchmark_profile is not None:
            from gemma_matched_profile import BenchmarkTools
            tool_class = BenchmarkTools
            summary["benchmark_profile"] = args.benchmark_profile
        files = {} if workload is None else {"immutable": workload.immutable, "initial": workload.initial}
        if variant is not None and workload is None and hasattr(variant, "immutable"):
            files = {"immutable": variant.immutable, "initial": variant.initial,
                     "read_limit": variant.read_limit}
        tools = tool_class(output / "tools", args.cargo, args.sandbox_exec, packet["sdk_root"], **files,
                           max_calls=max_tools(args.repair_turns))
        protocol = Workflow(args.repair_turns) if args.repair_turns else None
        seen = set()
        first_stream_gate = []
        if n4:
            from qwen_n4_live_smoke import (
                first_stream_ready_marker, phase_cohorts, wait_barrier, wait_stream_release,
            )
            save(output / "summary.json", summary)
            summary["barrier"] = wait_barrier(args.barrier_dir, args.agent_id, args.run_id,
                                               args.server_pid, args.barrier_token, output,
                                               initial_hash, args.approval_sha256, args.instance, phase)
            if phase is None or len(phase_cohorts(phase["plan"])) > 1:
                stream_cohort = 1 if phase is None else phase["cohort"]
                def gate(turn0):
                    first_stream_ready_marker(args.barrier_dir, args.agent_id, args.run_id,
                                              args.barrier_token, turn0)
                    wait_stream_release(args.barrier_dir, stream_cohort, args.run_id,
                                        args.barrier_token, args.server_pid)
                first_stream_gate.append(gate)
        started = time.monotonic()
        variant_edits = []
        for turn in range(max_tools(args.repair_turns) + 1):
            require(not INTERRUPTED and time.monotonic() - started < 7200, "whole client deadline")
            os.kill(args.server_pid, 0)
            edit = None
            if variant is not None:
                edit = variant.before_request(messages, turn)
                if edit is not None:
                    variant_edits.append(edit)
                    summary["workload_variant_edits"] = variant_edits
            request = build_request(args.model, messages, schemas, turn, args.family, args.engine_kind,
                                    args.request_setup)
            turn_output = output / f"turn-{turn}"
            turn_output.mkdir(mode=0o700)
            if first_stream_gate and request["stream"]:
                first_stream_gate.pop()(summary["turns"][0])
            message, call, receipt = exchange(args.base_url, request, turn_output, turn, seen,
                                               deadline=min(900, 7200 - (time.monotonic() - started)), engine_kind=args.engine_kind, family=args.family,
                                               setup=args.request_setup,
                                               assistant_policy=None if protocol is None else protocol.policy,
                                               cache_miss_allowed=(cache_control is not None and
                                                   edit_cache_miss_allowed(cache_control, variant, turn, edit)))
            summary["turns"].append(receipt)
            messages.append(message)
            if call is not None:
                cid, name, arguments = call
                seen.add(cid)
                result = tools.invoke(name, arguments)
                messages.append({"role": "tool", "tool_call_id": cid, "name": name, "content": result})
                summary["tools"] = tools.receipts
            save(output / "transcript.json", messages)
            save(output / "summary.json", summary)
            if protocol is not None:
                protocol.advance(None if call is None else call[1],
                                 tools.receipts[-1].get("passed") if call is not None and call[1] == "run_tests" else None)
            if call is None:
                break
        tools.invariant()
        final_hash = child.digest(tools.fixture / "src/ports.rs")
        summary["status"] = qualify(summary["turns"], tools.receipts, True,
                                    tools.source_hash, final_hash, args.repair_turns, family=args.family)
        summary["final_source_sha256"] = final_hash
        summary["f2_clock_id"] = CLOCK_ID
        summary["task_completed_monotonic_ns"] = clock_ns()
        workflow = WORKFLOW if workload is None else workload.workflow
        summary["workflow_sha256"] = hashlib.sha256(workflow.encode()).hexdigest()
        summary["full_prefix_reuse"] = "PendingPostOracle"
        summary["runtime_qualified"] = False
    except BaseException as exc:
        summary["status"] = "Failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if tools is not None:
            tools.close()
        summary["tools"] = [] if tools is None else tools.receipts
        # No server ownership: outer supervisor alone proves server/listener teardown.
        summary["cleanup"] = all(x.get("cleanup") is True for x in summary["tools"])
        summary["server_cleanup_owned_by_outer_supervisor"] = True
        save(output / "summary.json", summary)
    return 0 if summary["status"] == "ProtocolCompleteAwaitingIndependentPatchReview" else 1


if __name__ == "__main__":
    raise SystemExit(main())
