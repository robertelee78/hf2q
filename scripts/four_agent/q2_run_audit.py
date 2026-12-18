"""ADR-063 Q2 settled-run audit: re-derive a four-agent client run from its raw evidence.

The Q3 speed campaign and the task-quality campaign call `check_run` before a Pass counts.
It does not trust the coordinator's status, makespan or timing fields. It re-reads every
archived request/response, replays it through the client's own parser, recomputes the
v3 timing and makespan arithmetic, checks the cohort/phase membership, and measures how
many agents made streamed progress at the same time.

Co-progress is measured from client progress events (`progress_event_monotonic_ns`: every
SSE frame that grew reasoning or semantic output). A streamed request is active from its
first to its last progress frame. A set of agents is co-active when one active request per
agent shares a common window [latest first frame, earliest last frame] of positive length that
either lasts at least MIN_OVERLAP_FRACTION of the shortest member's active interval, or holds
at least MIN_FRAMES_IN_WINDOW progress frames of every member. The width is the largest
co-active set. A server that serves requests one at a time (or at most N at a time) cannot
keep N+1 requests mid-stream together, so its width stays at 1 (or N) however many HTTP
requests it holds open: such a common window must open after one member's service started
and close before an earlier member's last frame, which that capped slot sent before the later
member was served, so only client receive lag of the earlier member can make it non-empty. That
is a vanishing fraction of an interval, and too short for the later-served member to reach its
first frame (after its prefill) and stream more frames inside it.
Bursty low-frame streams (one reasoning frame, then a semantic burst) still qualify because
no frame alternation is required. This is a client-side lower bound on concurrent slot
progress. A server that parks a request mid-generation while finishing another looks the
same as a model whose tokens are buffered; physical batch membership (which owners share
one forward) needs the server phase trace (f2_trace.qualify_window).
"""
import hashlib
import itertools
import json
from pathlib import Path
import coding_long_context

from f2_semantic import semantic_timing_v3
from q2_certify import checked_cleanup, replay_response, request_wire, require_clock
from qwen38_n1_verdict import RAW_LIMIT, Workflow, loads, max_tools, require
import qwen_n4_live_smoke as coordinator

SUCCESS = "FourAgentProtocolCompleteAwaitingIndependentReview"
MIN_OVERLAP_FRACTION = 0.5
MIN_FRAMES_IN_WINDOW = 3
PASSING_Q5 = ("CalibrationPass", "AdmittedRunPass")


def expected_width(phase_plan):
    """Co-progress a genuine run of this plan must show at some point: every active agent.
    For K+M plans the later cohort is released while the earlier one is still running."""
    return len(coordinator.active_agents(phase_plan))


def active_intervals(agents):
    """{agent: [(turn, first_progress_ns, last_progress_ns, stamps)]} for streamed requests with two or more frames."""
    found = {}
    for name, turns in agents.items():
        for turn in turns:
            stamps = turn.get("progress_event_monotonic_ns") or []
            if len(stamps) >= 2 and stamps[-1] > stamps[0]:
                found.setdefault(name, []).append((turn.get("turn"), stamps[0], stamps[-1], stamps))
    return found


def progress_width(agents):
    """{agent: turn receipts} -> largest co-active agent set; 1 with progress but no qualifying overlap, 0 without.

    A set qualifies by route 'fraction' (common window >= MIN_OVERLAP_FRACTION of the shortest member's
    active interval) or else by route 'frames' (every member has >= MIN_FRAMES_IN_WINDOW progress frames
    inside the closed common window). The larger set wins; ties go to the larger fraction, then to the
    larger smallest per-member frame count, then to the first set found."""
    spans = active_intervals(agents)
    width = 1 if any(turn.get("progress_event_monotonic_ns") for turns in agents.values() for turn in turns) else 0
    witness, best = None, None
    for anchor_agent, anchor_spans in spans.items():
        others = [[None] + [(agent, span) for span in found] for agent, found in spans.items() if agent != anchor_agent]
        for anchor in anchor_spans:
            for choice in itertools.product(*others):
                members = [(anchor_agent, anchor)] + [c for c in choice if c is not None]
                if len(members) < 2 or len(members) < width:
                    continue
                low = max(span[1] for _, span in members)
                high = min(span[2] for _, span in members)
                if high <= low:
                    continue
                fraction = (high - low) / min(span[2] - span[1] for _, span in members)
                frames = [sum(low <= t <= high for t in span[3]) for _, span in members]
                if fraction >= MIN_OVERLAP_FRACTION:
                    route = "fraction"
                elif min(frames) >= MIN_FRAMES_IN_WINDOW:
                    route = "frames"
                else:
                    continue
                rank = (len(members), fraction, min(frames))
                if best is None or rank > best:
                    width, best = len(members), rank
                    chosen = sorted((agent, span[0], count) for (agent, span), count in zip(members, frames))
                    witness = {"route": route, "members": [[agent, turn] for agent, turn, _ in chosen],
                               "window_ns": [low, high], "overlap_fraction": round(fraction, 4),
                               "frames_in_window": [count for _, _, count in chosen]}
    return {"width": width, "witness": witness, "min_overlap_fraction": MIN_OVERLAP_FRACTION,
            "min_frames_in_window": MIN_FRAMES_IN_WINDOW,
            "basis": "streamed requests' first-to-last progress frames sharing a common window that lasts "
                     "min_overlap_fraction of the shortest member or holds min_frames_in_window frames of every member"}


def http_overlap(agents):
    """Maximum number of simultaneously open requests; never evidence of progress by itself."""
    edges = sorted(edge for turns in agents.values() for turn in turns
                   for edge in ((turn["send_monotonic_ns"], 1), (turn["validated_terminal_monotonic_ns"], -1)))
    open_now = peak = 0
    for _, step in edges:
        open_now += step
        peak = max(peak, open_now)
    return peak


def archived(path, sha256, size, what):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"archived {what} missing")
    require(type(size) is int and 0 <= size <= RAW_LIMIT and path.stat().st_size == size,
            f"archived {what} size differs from its receipt")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == sha256, f"archived {what} hash differs from its receipt")
    return data



def argv_value(argv, name):
    require(type(argv) is list and all(type(value) is str for value in argv) and
            argv.count(name) == 1 and argv.index(name) + 1 < len(argv),
            "one bound command argument required: " + name)
    return argv[argv.index(name) + 1]


def authenticated_cache_control(receipt, client_dir, summary, phase_plan, engine_kind):
    control = summary.get("c2_cache_control")
    if control is None:
        return None
    require(engine_kind == "hf2q" and summary.get("family") == "qwen" and phase_plan is None and
            summary.get("workload_variant", {}).get("id") == "divergent-edit-v1",
            "C2 cache context outside its dedicated edited-history cohort")
    require(type(receipt) is dict, "C2 cache context requires the actual outer receipt")
    client = Path(client_dir).resolve()
    command = receipt.get("client_argv")
    approval = Path(argv_value(command, "--approval"))
    require(approval.resolve() == client.parent / "client-approval.json" and
            Path(argv_value(command, "--output")).resolve() == client and
            argv_value(command, "--server-pid") == str(summary["server_pid"]),
            "C2 coordinator approval/output/server command join")
    packet = loads(archived(approval, argv_value(command, "--approval-sha256"),
                            approval.stat().st_size, "coordinator approval"))
    require(packet.get("approved") is True and
            packet.get("schema") == coordinator.family_contract.schema("qwen", "coordinator-approval", 4) and
            packet.get("server_pid") == summary["server_pid"] and
            packet.get("run_id") == summary["run_id"] and
            packet.get("base_url") == argv_value(command, "--base-url") and
            packet.get("model") == argv_value(command, "--model") and
            "c2_cache_control" not in packet and
            "c2_cache_control" not in packet.get("agent_template", {}),
            "authenticated C2 coordinator identity/capability")
    variant = coding_long_context.select(summary["workload_variant"]["id"])
    sources = packet.get("sources")
    names = set(coordinator.MODULES) | set(variant.modules)
    require(type(sources) is dict and names <= sources.keys() and all(
        type(name) is str and Path(name).name == name and
        coordinator.child.digest(Path(__file__).with_name(name)) == digest
        for name, digest in sources.items()), "C2 cache-context source packet")
    from c2_observation import activation, checked_cache_control, check_startup_identity, regular_evidence
    log = argv_value(command, "--c2-server-log")
    require(Path(log).resolve() == client.parent / "server.stderr" and control["server_log"] == log and
            Path(control["startup_log"]["path"]).resolve() == client / "c2-startup.log",
            "C2 startup evidence must belong to the actual cohort")
    activation(packet, log, "qwen", engine_kind, phase_plan)
    checked_cache_control(control, summary["server_pid"], summary["run_id"])
    with regular_evidence(log) as stream:
        check_startup_identity(control, stream)
    for name in coordinator.AGENTS:
        child_command = loads((client / f"{name}.command.json").read_bytes())["argv"]
        path = client / f"{name}.approval.json"
        digest = argv_value(child_command, "--approval-sha256")
        require(Path(argv_value(child_command, "--approval")).resolve() == path and
                summary["barrier"]["ready"][name]["approval_sha256"] == digest,
                "C2 child command/ready approval join")
        child_packet = loads(archived(path, digest, path.stat().st_size, "agent approval"))
        require(loads((client / name / "approval-copy.json").read_bytes()) == child_packet and
                child_packet.get("schema") == coordinator.family_contract.schema("qwen", "agent-approval", 4) and
                child_packet.get("agent_id") == name and child_packet.get("run_id") == summary["run_id"] and
                child_packet.get("server_pid") == summary["server_pid"] and
                child_packet.get("base_url") == packet["base_url"] and child_packet.get("model") == packet["model"] and
                child_packet.get("sources") == sources and
                child_packet.get("c2_observation_sources") == packet.get("c2_observation_sources") and
                child_packet.get("c2_cache_control") == control and
                summary["agents"][name].get("c2_cache_control") == control,
                "C2 coordinator/approved child/copy/result context join")
        coordinator.agent_cache_control(child_packet, variant, "qwen", engine_kind,
                                        summary["run_id"], summary["server_pid"])
    return control

def response_id(raw, stream):
    if not stream:
        return loads(raw)["id"]
    for line in raw.split(b"\n"):
        if line.startswith(b"data: {"):
            return loads(line[6:])["id"]
    raise ValueError("SSE response without an identified frame")


def ordered_within(stamps, low, high):
    return (type(stamps) is list and all(type(t) is int and low <= t <= high for t in stamps)
            and all(a <= b for a, b in zip(stamps, stamps[1:])))


def audit_agent(directory, name, result, family, engine, response_ids, cache_control=None):
    """Replay one agent's archived exchanges (seven, plus two per repair cycle); returns its turn receipts."""
    turns, tools = result["turns"], result["tools"]
    foreign = [f"coding agent {other}, workload {coordinator.WORKLOAD_ID}"
               for other in coordinator.AGENTS if other != name]
    seen, messages, model, previous_terminal = set(), None, None, None
    require(result.get("c2_cache_control") == cache_control, "agent C2 cache context differs from outer authority")
    repair = result.get("repair_turns") or 0
    protocol = Workflow(repair) if repair else None
    metadata = result.get("workload_variant")
    variant = None
    if metadata is not None:
        require(isinstance(metadata, dict), "malformed workload variant")
        variant = coding_long_context.select(metadata.get("id"))
        require(metadata == variant.record(), "workload variant configuration differs from pinned transform")
    require(len(tools) <= max_tools(repair) and len(turns) == len(tools) + 1, "turn/tool count")
    for turn, receipt in enumerate(turns):
        require_clock(receipt)
        base = Path(directory) / f"turn-{turn}"
        request_raw = archived(base / "request.json", receipt.get("request_sha256"), receipt.get("request_bytes"), "request")
        response_raw = archived(base / "response.bin", receipt.get("response_sha256"), receipt.get("response_bytes"),
                                "response")
        request = loads(request_raw)
        require(receipt.get("turn") == turn and receipt.get("stream") is request.get("stream")
                is coordinator.family_contract.streamed(family, turn),
                "turn/transport receipt")
        request_wire(request, request_raw, family, engine, result.get("request_setup"))
        model = request["model"] if model is None else model
        require(request["model"] == model, "model identity changed between turns")
        edit = None
        if turn == 0:
            initial = json.dumps(request["messages"], ensure_ascii=False, separators=(",", ":")).encode()
            require(hashlib.sha256(initial).hexdigest() == result.get("initial_messages_sha256"),
                    "stale lineage: first request is not this agent's initial transcript")
        else:
            if variant is not None:
                edit = variant.before_request(messages, turn)
            require(request["messages"] == messages, "stale lineage: request history does not extend the validated transcript")
        semantic, progress = [], []
        message, call, stats = replay_response(response_raw, request, turn, seen, engine, semantic,
                                               progress_frames=progress,
                                               assistant_policy=None if protocol is None else protocol.policy,
                                               cache_miss_allowed=coordinator.edit_cache_miss_allowed(
                                                   cache_control, variant, turn, edit))
        require(receipt.get("usage") == stats, "receipt usage differs from the raw response (usage/cache accounting)")
        rid = response_id(response_raw, request["stream"])
        require(rid not in response_ids, f"stale lineage: response id of {name} turn {turn} repeats {response_ids.get(rid)}")
        response_ids[rid] = f"{name} turn {turn}"
        text = "".join([message.get("content") or "", message.get("reasoning_content") or ""] +
                       [c["function"]["arguments"] for c in message.get("tool_calls") or []])
        require(not any(marker in text for marker in foreign), f"cross-slot leakage: {name} output carries another agent's identity")
        send, terminal = receipt.get("send_monotonic_ns"), receipt.get("validated_terminal_monotonic_ns")
        sem, prog = receipt.get("semantic_event_monotonic_ns"), receipt.get("progress_event_monotonic_ns")
        require(type(sem) is list and type(prog) is list and len(sem) == len(semantic) and len(prog) == len(progress),
                "receipt event counts differ from the raw SSE frames")
        require(receipt.get("semantic_timing_v3") == semantic_timing_v3(send, sem, terminal, request["stream"], True),
                "receipt timing differs from its clocks (timer direction/unit corruption)")
        require(ordered_within(prog, send, terminal) and set(sem) <= set(prog), "progress events outside their request")
        require(previous_terminal is None or send >= previous_terminal, "request sent before the previous response was validated")
        previous_terminal = terminal
        messages = request["messages"] + [message]
        if call is not None:
            cid, function, args = call
            seen.add(cid)
            tool = tools[turn]
            require(tool.get("name") == function and tool.get("arguments") == args and tool.get("status") == "Complete"
                    and tool.get("cleanup") is True and isinstance(tool.get("result"), str), "tool/argument join")
            messages.append({"role": "tool", "tool_call_id": cid, "name": function, "content": tool["result"]})
        if protocol is not None:
            protocol.advance(None if call is None else call[1],
                             tools[turn].get("passed") if call is not None and call[1] == "run_tests" else None)
    return turns


def cohort_releases(summary, phase_plan, cohorts, results):
    """Release clock of each cohort, after checking the recorded phase plan and its triggers."""
    started = summary.get("makespan_started_ns")
    require(type(started) is int and started == summary["barrier"]["release_monotonic_ns"],
            "makespan start is not the recorded release")
    if phase_plan is None:
        require("phase" not in summary, "canonical run carries a phase record")
        return [started]
    phase = summary["phase"]
    require(phase["plan"] == phase_plan and phase["cohorts"] == [list(c) for c in cohorts], "recorded phase plan differs")
    releases = phase["releases"]
    require([r["cohort"] for r in releases] == list(range(1, len(cohorts) + 1)), "missing cohort release")
    require(releases[0]["release_monotonic_ns"] == started and
            releases[0]["trigger_first_stream_ready"] is None and
            releases[0]["later_first_stream_ready"] is None and
            releases[0]["stream_release_monotonic_ns"] is None and
            releases[0]["prefill_headstart_ns"] is None, "first cohort release")
    clocks = [started]
    for index, release in enumerate(releases[1:], 1):
        earlier, later = cohorts[index - 1], cohorts[index]
        trigger = release["trigger_first_stream_ready"]
        later_trigger = release["later_first_stream_ready"]
        at = release["release_monotonic_ns"]
        stream_release = release["stream_release_monotonic_ns"]
        headstart = release["prefill_headstart_ns"]
        require(isinstance(trigger, dict) and set(trigger) == set(earlier) and
                isinstance(later_trigger, dict) and set(later_trigger) == set(later) and
                all(type(value) is int for value in (at, stream_release, headstart)),
                "cohort trigger membership")
        for agent in earlier:
            record = trigger[agent]
            turn0, first_stream = results[agent]["turns"][:2]
            send, terminal = turn0["send_monotonic_ns"], turn0["validated_terminal_monotonic_ns"]
            ready = record.get("first_stream_ready_monotonic_ns") if isinstance(record, dict) else None
            require(isinstance(record, dict) and record.get("turn0_send_monotonic_ns") == send and
                    record.get("turn0_terminal_monotonic_ns") == terminal and
                    type(ready) is int and terminal <= ready <= at,
                    "first-stream-ready trigger outside the agent's turn-0-to-release window")
            require(first_stream["send_monotonic_ns"] >= stream_release,
                    "first cohort streamed before its stream release")
            require(results[agent]["task_completed_monotonic_ns"] > stream_release,
                    f"population never mixed: {agent} finished before cohort {index + 1} streamed")
        later_ready = []
        for agent in later:
            record = later_trigger[agent]
            turn0, first_stream = results[agent]["turns"][:2]
            send, terminal = turn0["send_monotonic_ns"], turn0["validated_terminal_monotonic_ns"]
            ready = record.get("first_stream_ready_monotonic_ns") if isinstance(record, dict) else None
            require(isinstance(record, dict) and record.get("turn0_send_monotonic_ns") == send and
                    record.get("turn0_terminal_monotonic_ns") == terminal and
                    type(ready) is int and at <= send < terminal <= ready <= stream_release,
                    "later first-stream-ready trigger outside its prefill-to-stream window")
            require(first_stream["send_monotonic_ns"] >= stream_release,
                    "later cohort streamed before the all-cohort stream release")
            require(results[agent]["task_completed_monotonic_ns"] > stream_release,
                    f"population never mixed: {agent} finished before all-cohort stream release")
            later_ready.append(ready)
        target = max(at + coordinator.PHASE_MIN_HEADSTART_NS, max(later_ready))
        require(headstart == stream_release - at and
                target <= stream_release <= target + 1_000_000_000,
                "mixed-phase all-cohort stream release")
        clocks.append(at)
    return clocks


def audit_run(client_dir, summary, phase_plan, engine_kind, require_width, *, receipt=None):
    """Raises ValueError with the rejection reason; returns the observed progress report."""
    require(summary.get("status") == SUCCESS, "client did not claim four-agent success")
    require_clock(summary)
    require(summary.get("engine_kind") == engine_kind, "client summary engine differs from the arm")
    family, cohorts = summary.get("family"), coordinator.phase_cohorts(phase_plan)
    agents = coordinator.active_agents(phase_plan)
    results = summary.get("agents")
    require(isinstance(results, dict) and set(results) == set(agents), "agent set differs from the phase plan")
    cleanup = summary["client_cleanup"]
    for name in agents:
        checked_cleanup(cleanup[name])
    cache_control = authenticated_cache_control(receipt, client_dir, summary, phase_plan, engine_kind)
    require(coordinator.aggregate(results, summary["exits"], {n: cleanup[n]["verified"] for n in agents},
                                  summary["server_pid"], summary["run_id"], engine_kind, family,
                                  summary.get("instance"), phase_plan, summary.get("workload_variant"),
                                  summary.get("request_setup"), summary.get("repair_turns") or 0,
                                  cache_control=cache_control) == summary["status"],
            "result scoring disagrees with the claimed status")
    releases = cohort_releases(summary, phase_plan, cohorts, results)
    response_ids, turns = {}, {}
    for index, cohort in enumerate(cohorts):
        for name in cohort:
            result = results[name]
            require_clock(result["barrier"])
            require(result["barrier"]["release_monotonic_ns"] == releases[index], "agent did not observe its cohort release")
            turns[name] = audit_agent(Path(client_dir) / name, name, result, family, engine_kind,
                                      response_ids, cache_control=cache_control)
            require(turns[name][0]["send_monotonic_ns"] >= releases[index], "agent request before its cohort release")
            require(type(result.get("task_completed_monotonic_ns")) is int and
                    result["task_completed_monotonic_ns"] >= turns[name][-1]["validated_terminal_monotonic_ns"],
                    "task completion before its last validated response")
    finished = max(results[name]["task_completed_monotonic_ns"] for name in agents)
    require(summary.get("makespan_finished_ns") == finished, "makespan end is not the last task completion")
    require(summary.get("own_output_four_task_makespan_seconds") == (finished - releases[0]) / 1e9,
            "makespan seconds disagree with its clocks (unit/arithmetic corruption)")
    progress = progress_width(turns)
    report = {"progress": progress, "expected_width": expected_width(phase_plan), "http_overlap_max": http_overlap(turns),
              "response_ids": len(response_ids), "cohort_release_ns": releases}
    require(not require_width or progress["width"] >= report["expected_width"],
            f"serialized or slot-capped service: observed co-progress width {progress['width']} < {report['expected_width']} "
            f"with up to {report['http_overlap_max']} overlapping HTTP requests")
    if engine_kind not in ("hf2q", "peer"):  # the arm's server-side record bound to these requests (native_peers AUDIT)
        from native_peers import audit
        report["native_trace"] = audit(engine_kind).audit_run(summary, client_dir, turns)
    return report


def audit_receipt(receipt):
    """A passing Q5 verdict must agree with the receipt's own cleanup proof."""
    if (receipt.get("verdict") or {}).get("verdict") in PASSING_Q5:
        require(receipt.get("cleanup_proven") is True and (receipt.get("cleanup") or {}).get("proven") is True,
                "Q5 receipt contradiction: passing verdict without proven cleanup")


def check_run(receipt, client_dir, summary, phase_plan, engine_kind, require_width):
    """(report, None) for an audited run, (None, reason) for one whose evidence contradicts the claimed Pass."""
    try:
        audit_receipt(receipt)
        return audit_run(client_dir, summary, phase_plan, engine_kind, require_width, receipt=receipt), None
    except ValueError as error:
        return None, f"run audit: {error}"
    except (KeyError, TypeError, IndexError, AttributeError, OSError) as error:
        return None, f"run audit: malformed evidence ({type(error).__name__}: {error})"


def audit_quality_agents(receipt, client_dir, summary, engine_kind):
    """Replay each completed quality task; a failed peer is not four failed tasks."""
    require(receipt.get("cleanup_proven") is True and (receipt.get("cleanup") or {}).get("proven") is True,
            "quality run cleanup is unproven")
    if summary.get("status") == SUCCESS:
        report = audit_run(client_dir, summary, None, engine_kind, False, receipt=receipt)
        report["agents"] = {
            name: {"status": result["status"], "error": result.get("error"), "outcome": "Pass",
                   "final_source_sha256": result["final_source_sha256"]}
            for name, result in summary["agents"].items()}
        return report
    require_clock(summary)
    require(summary.get("engine_kind") == engine_kind, "quality engine differs from its arm")
    family = summary.get("family")
    coordinator.family_contract.validate_selection(family, engine_kind, 4)
    results = summary.get("agents")
    require(isinstance(results, dict) and set(results) <= set(coordinator.AGENTS), "foreign quality agent")
    barrier = summary.get("barrier") or {}
    release = barrier.get("release_monotonic_ns")
    require(barrier.get("status") == "Released" and type(release) is int, "quality cohort was not released")
    control = authenticated_cache_control(receipt, client_dir, summary, None, engine_kind)
    response_ids, turns, outcomes, initial = {}, {}, {}, set()
    for name in coordinator.AGENTS:
        result = results.get(name) or {}
        outcome = {"status": result.get("status"), "error": result.get("error"), "outcome": "Fail"}
        outcomes[name] = outcome
        if result.get("status") != "ProtocolCompleteAwaitingIndependentPatchReview":
            continue
        cleanup = summary.get("client_cleanup", {}).get(name) or {}
        checked_cleanup(cleanup)
        identity = coordinator.validate_agent_result(
            name, result, summary.get("exits", {}).get(name), cleanup.get("verified"),
            summary.get("server_pid"), summary.get("run_id"), engine_kind, family,
            summary.get("instance"), None, summary.get("workload_variant"),
            summary.get("request_setup"), summary.get("repair_turns") or 0, control)
        require(identity is not None and identity not in initial, "quality agent prompts not independent")
        initial.add(identity)
        require_clock(result["barrier"])
        require(result["barrier"].get("release_monotonic_ns") == release,
                "quality agent did not observe its cohort release")
        turns[name] = audit_agent(Path(client_dir) / name, name, result, family, engine_kind,
                                  response_ids, cache_control=control)
        require(turns[name][0]["send_monotonic_ns"] >= release, "quality request before cohort release")
        completed = result.get("task_completed_monotonic_ns")
        require(type(completed) is int and completed >= turns[name][-1]["validated_terminal_monotonic_ns"],
                "quality task completion before its terminal response")
        outcome.update(outcome="Pass", final_source_sha256=result["final_source_sha256"])
    report = {"agents": outcomes, "response_ids": len(response_ids)}
    if turns and engine_kind not in ("hf2q", "peer"):
        from native_peers import audit
        report["native_trace"] = audit(engine_kind).audit_run(summary, client_dir, turns)
    return report
