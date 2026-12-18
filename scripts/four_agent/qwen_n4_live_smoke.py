#!/usr/bin/env python3
"""Four independent coding clients; NEVER starts a server or model process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from qwen38_n1_verdict import Invalid, WORKFLOW, loads, max_tools, require, qualify
import qwen38_n1_process as child
import coding_family as family_contract

from f2_semantic import clock_ns, CLOCK_ID

AGENTS = tuple(f"agent-{i}" for i in range(4))
PROFILE = "adr063-qwen-n4-live-v1"
WORKLOAD_ID = "adr063-qwen-n4-parse-port-v1"
MODULES = ("qwen38_n1_smoke.py", "qwen38_n1_tools.py", "qwen38_n1_verdict.py",
           "qwen38_n1_process.py", "test_qwen38_n1_verdict.py",
           "qwen_n4_live_smoke.py", "test_qwen_n4_live_smoke.py",
           "coding_family.py", "test_coding_family.py", "qwen_n4_peer.py", "test_qwen_n4_peer.py",
           "family_peer.py", "test_family_peer.py", "f2_semantic.py")
INTERRUPTED = False
# ADR-063 Q3 controls (--phase-plan): agents in release cohorts on the same four-slot server.
# A phase plan divides the canonical four agents into K+M cohorts. After turn 0,
# both cohorts wait immediately before their first streamed request. The later
# cohort is released only after the first cohort is ready; once the later cohort
# is also ready, one bound clock releases every cohort into streaming together.
# Absent, all four start together (pure phase), byte-identical to runs before
# phase plans existed.
PHASE_PLANS = {"1": (1,), "3+1": (3, 1), "2+2": (2, 2), "1+3": (1, 3)}
FIRST_STREAM_READY_SCHEMA = "hf2q.n4-first-stream-ready.v1"
STREAM_RELEASE_SCHEMA = "hf2q.n4-stream-release.v1"
PHASE_MIN_HEADSTART_NS = 1_000_000_000


def phase_cohorts(plan):
    """Agent ids per release cohort; None is the canonical single release of all four agents."""
    if plan is None:
        return (AGENTS,)
    require(plan in PHASE_PLANS, "unknown phase plan")
    cohorts, start = [], 0
    for size in PHASE_PLANS[plan]:
        cohorts.append(AGENTS[start:start + size])
        start += size
    return tuple(cohorts)


def active_agents(plan):
    return tuple(agent for cohort in phase_cohorts(plan) for agent in cohort)


def agent_phase(plan, agent):
    """The per-agent phase record ({"plan", "cohort"}), None for the canonical workload."""
    if plan is None:
        return None
    for index, cohort in enumerate(phase_cohorts(plan), 1):
        if agent in cohort:
            return {"plan": plan, "cohort": index}
    raise Invalid("agent outside the phase plan")


def release_name(cohort):
    return "release.json" if cohort == 1 else f"release-{cohort}.json"


def identity(agent, run, instance=None):
    require(agent in AGENTS and isinstance(run, str) and re.fullmatch(r"[a-zA-Z0-9_-]{16,64}", run),
            "invalid independent agent/run identity")
    require(instance is None or (type(instance) is int and instance >= 0), "invalid task instance")
    label = "" if instance is None else f", task instance {instance}"
    return (f"Independent coding agent {agent}, workload {WORKLOAD_ID}{label}. "
            "Use only your own isolated fixture and this conversation's tool results. "
            "Do not reuse another agent's transcript, files, or claimed test results.")


def task_instance(packet, instance):
    """Explicit quality-campaign instance bound by the approval, or None for the canonical task."""
    if instance is None:
        require("instance" not in packet and "instance_table_sha256" not in packet,
                "canonical workload approval carries a task instance")
        return None
    from coding_instances import select
    workload = select(instance)
    require(type(packet.get("instance")) is int and packet["instance"] == instance and
            packet.get("instance_table_sha256") == workload.table_sha256, "task instance approval binding")
    return workload


def workload_variant(packet, name):
    """Explicit pinned workload variant, or None for the canonical task."""
    if name is None:
        require("workload_variant" not in packet and "workload_fixture_sha256" not in packet,
                "canonical workload approval carries a workload variant")
        return None
    from coding_long_context import select
    variant = select(name)
    require(packet.get("workload_variant") == name and
            packet.get("workload_fixture_sha256") == variant.fixture_sha256, "workload variant approval binding")
    return variant


def agent_cache_control(packet, variant, family, engine_kind, run_id, server_pid):
    """Validate the coordinator-observed capability, never a child skip flag."""
    control = packet.get("c2_cache_control")
    if control is None:
        require(packet.get("c2_observation_sources") is None, "C2 cache capability without observed context")
        return None
    require(family == "qwen" and engine_kind == "hf2q" and variant is not None and
            variant.id == "divergent-edit-v1", "C2 cold control requires the pinned Qwen history edit")
    require(packet.get("c2_observation_sources") ==
            {"c2_observation.py": child.digest(Path(__file__).with_name("c2_observation.py"))},
            "C2 cache-control source binding")
    from c2_observation import checked_cache_control
    return checked_cache_control(control, server_pid, run_id)


def edit_cache_miss_allowed(control, variant, turn, edit):
    """Only a checked K1 control's current, real history edit may go cold."""
    if control is None:
        return False
    require(variant is not None and variant.id == "divergent-edit-v1" and
            type(control.get("anchor_depth")) is int and control["anchor_depth"] in (1, 4),
            "observed C2 history-edit control required")
    if edit is None:
        return False
    require(type(edit) is dict and edit.get("turn") == turn and turn in (3, 5) and
            edit.get("target_turn") == turn - 2 and
            all(type(edit.get(key)) is str and re.fullmatch(r"[0-9a-f]{64}", edit[key])
                for key in ("original_sha256", "edited_sha256")),
            "current pinned history mutation required")
    return control["anchor_depth"] == 1 and edit["original_sha256"] != edit["edited_sha256"]


def preflight(base):
    return (set(base) - {"ctx262144_slots1_verified", "cpu_owned_io_3g_tool2g_client128m",
                         "profile24g_ack_verified"}) | {
        "ctx262144_slots4_verified", "dedicated_host_live_pressure_availablememory",
        "pool_profile_selection_verified"}


def validate_preflight(value, base, engine_kind="hf2q", family="qwen", setup=None):
    family_contract.validate_selection(family, engine_kind, 4)
    keys = family_contract.preflight(preflight(base), family)
    if engine_kind == "peer":
        from family_peer import preflight as peer_preflight
        keys = peer_preflight(keys, family)
    elif engine_kind in family_contract.ADAPTER_KINDS:
        from native_peers import adapter
        keys = adapter(engine_kind).preflight(keys, family)
    if setup is not None:
        require(family == "qwen", "request setups are Qwen only")
        import request_setup
        keys = request_setup.preflight(keys, setup)
    require(isinstance(value, dict) and set(value) == keys and
            all(v is True for v in value.values()), "four-slot actual pool selection/preflight")


def validate_agent_binding(packet, agent, run, server_pid, barrier, token, output, family="qwen", engine_kind="hf2q",
                           instance=None):
    family_contract.validate_selection(family, engine_kind, 4)
    require(packet.get("engine_kind", "hf2q") == engine_kind, "engine approval mismatch")
    family_contract.validate_binding(packet, family, 4)
    require(packet.get("schema") == family_contract.schema(family, "agent-approval", 4) and
            packet.get("profile") == family_contract.profile(family, 4) and packet.get("diagnostic_slots") == 4,
            "N4 approval cannot claim slots1")
    identity(agent, run, instance)
    expected = {"agent_id": agent, "run_id": run, "server_pid": server_pid,
                "barrier_dir": str(Path(barrier).resolve()), "barrier_token": token,
                "agent_output": str(Path(output).resolve()),
                "initial_identity_sha256": hashlib.sha256(identity(agent, run, instance).encode()).hexdigest()}
    require(all(packet.get(k) == v for k, v in expected.items()), "agent/server/barrier identity drift")
    require(isinstance(token, str) and re.fullmatch(r"[a-f0-9]{32}", token), "barrier nonce")


def save_new(path, value):
    path = Path(path)
    pending = path.with_name(path.name + f".pending-{os.getpid()}")
    with pending.open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(pending, path)  # atomic publication, refuses an existing/stale record
    finally:
        pending.unlink()


def validate_ready(records, run, pid, token, instance=None, agents=AGENTS):
    require(set(records) == set(agents), "all four independent agents required")
    outputs, hashes = set(), set()
    for agent in agents:
        record = records[agent]
        require(record.get("schema") == "hf2q.n4-agent-ready.v1" and record.get("agent_id") == agent
                and record.get("run_id") == run and record.get("server_pid") == pid
                and record.get("barrier_token") == token, "ready binding")
        require(record.get("identity_sha256") == hashlib.sha256(identity(agent, run, instance).encode()).hexdigest(),
                "ready initial identity")
        require(isinstance(record.get("initial_messages_sha256"), str) and
                re.fullmatch(r"[a-f0-9]{64}", record["initial_messages_sha256"]), "ready prompt fingerprint")
        outputs.add(record.get("output"))
        hashes.add(record["initial_messages_sha256"])
    require(len(outputs) == len(agents) and None not in outputs and len(hashes) == len(agents),
            "shared agent output/prompt")


def barrier_release(records, run, pid, token, hashes, instance=None, agents=AGENTS):
    validate_ready(records, run, pid, token, instance, agents)
    require(set(hashes) == set(agents), "missing ready hashes")
    return {"schema": "hf2q.n4-barrier-release.v1", "run_id": run, "server_pid": pid,
            "barrier_token": token, "agents": list(agents), "ready_sha256": hashes}


def validate_release(value, agent, run, pid, token, own_hash, agents=AGENTS):
    require(value.get("schema") == "hf2q.n4-barrier-release.v1" and value.get("run_id") == run and
            value.get("server_pid") == pid and value.get("barrier_token") == token and
            value.get("agents") == list(agents), "stale/mismatched barrier release")
    hashes = value.get("ready_sha256", {})
    require(set(hashes) == set(agents) and all(isinstance(v, str) and re.fullmatch(r"[a-f0-9]{64}", v)
                                               for v in hashes.values()), "incomplete release hashes")
    require(hashes[agent] == own_hash, "own ready changed")


def wait_barrier(directory, agent, run, pid, token, output, initial_hash, approval_hash, instance=None, phase=None):
    """`phase` is the agent's {"plan", "cohort"} under --phase-plan, None for the canonical release."""
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(), "owned barrier directory")
    agents, name, limit = AGENTS, "release.json", 120
    if phase is not None:
        require(agent_phase(phase["plan"], agent) == phase, "agent outside its phase cohort")
        agents, name = active_agents(phase["plan"]), release_name(phase["cohort"])
        if phase["cohort"] > 1:
            limit = 7200  # a later cohort waits for the earlier cohort's first-stream-ready markers
    record = {"schema": "hf2q.n4-agent-ready.v1", "agent_id": agent, "run_id": run,
              "server_pid": pid, "barrier_token": token, "output": str(Path(output).resolve()),
              "identity_sha256": hashlib.sha256(identity(agent, run, instance).encode()).hexdigest(),
              "initial_messages_sha256": initial_hash, "approval_sha256": approval_hash}
    ready_path = directory / f"{agent}.ready.json"
    save_new(ready_path, record)
    started = time.monotonic()
    release = directory / name
    while not release.exists():
        require(time.monotonic() - started < limit, "four-client barrier timeout")
        time.sleep(0.02)
    value = loads(release.read_bytes())
    validate_release(value, agent, run, pid, token, child.digest(ready_path), agents)
    if phase is not None:
        require(value.get("phase_plan") == phase["plan"] and value.get("cohort") == phase["cohort"],
                "phase release mismatch")
    return {"status": "Released", "ready_sha256": child.digest(ready_path),
            "release_sha256": child.digest(release), "wait_seconds": time.monotonic() - started,
            "release_monotonic_ns": value.get("release_monotonic_ns"),
            "f2_clock_id": value.get("f2_clock_id")}


def first_stream_ready_marker(directory, agent, run, token, turn0):
    """Publish after turn 0 and local tool work, immediately before the first streamed request."""
    send = turn0.get("send_monotonic_ns")
    terminal = turn0.get("validated_terminal_monotonic_ns")
    require(type(send) is int and type(terminal) is int and terminal > send, "turn-0 timing for phase marker")
    ready = clock_ns()
    save_new(Path(directory) / f"{agent}.first-stream-ready.json",
             {"schema": FIRST_STREAM_READY_SCHEMA, "agent_id": agent, "run_id": run, "barrier_token": token,
              "f2_clock_id": CLOCK_ID, "first_stream_ready_monotonic_ns": ready,
              "turn0_send_monotonic_ns": send, "turn0_terminal_monotonic_ns": terminal})


def phase_trigger(directory, agents, run, token):
    """Every requested agent's ready and unary-turn clocks, or None until all are present."""
    found = {}
    for agent in agents:
        path = Path(directory) / f"{agent}.first-stream-ready.json"
        if not path.exists():
            return None
        value = loads(path.read_bytes())
        require(value.get("schema") == FIRST_STREAM_READY_SCHEMA and value.get("agent_id") == agent and
                value.get("run_id") == run and value.get("barrier_token") == token and
                value.get("f2_clock_id") == CLOCK_ID and
                all(type(value.get(key)) is int for key in ("first_stream_ready_monotonic_ns",
                                                            "turn0_send_monotonic_ns",
                                                            "turn0_terminal_monotonic_ns")) and
                value["turn0_send_monotonic_ns"] < value["turn0_terminal_monotonic_ns"]
                <= value["first_stream_ready_monotonic_ns"], "first-stream-ready marker binding")
        found[agent] = value
    return found


def wait_stream_release(directory, cohort, run, token, pid):
    """Wait until the coordinator starts a first cohort's streamed turns."""
    path = Path(directory) / f"stream-release-{cohort}.json"
    started = time.monotonic()
    while not path.exists():
        require(time.monotonic() - started < 7200, "stream release timeout")
        os.kill(pid, 0)
        time.sleep(0.02)
    value = loads(path.read_bytes())
    require(value.get("schema") == STREAM_RELEASE_SCHEMA and value.get("run_id") == run and
            value.get("barrier_token") == token and value.get("cohort") == cohort and
            value.get("f2_clock_id") == CLOCK_ID and type(value.get("release_monotonic_ns")) is int,
            "stream release binding")
    return value


def validate_agent_result(agent, result, exit_code, cleaned, pid, run, engine_kind="hf2q", family="qwen",
                          instance_record=None, phase_plan=None, variant_record=None, request_setup=None,
                          repair_turns=0, cache_control=None):
    """Validate one completed task without requiring its peers to have succeeded."""
    require(result.get("engine_kind", "hf2q") == engine_kind, "mixed engine result")
    require(result.get("family", "qwen") == family, "mixed diagnostic family result")
    if family == "deepseek41":
        family_contract.validate_binding(result, family, 4)
    require(exit_code == 0 and cleaned is True and result.get("cleanup") is True,
            "client exit/cleanup unknown")
    require(result.get("schema") == family_contract.schema(family, "agent-result", 4) and result.get("profile") == family_contract.profile(family, 4)
            and result.get("agent_id") == agent and result.get("run_id") == run
            and result.get("server_pid") == pid and result.get("diagnostic_slots") == 4,
            "aggregate agent/server identity")
    require(result.get("status") == "ProtocolCompleteAwaitingIndependentPatchReview", "agent incomplete")
    require(result.get("barrier", {}).get("status") == "Released", "agent bypassed barrier")
    require(result.get("full_prefix_reuse") == "PendingPostOracle" and
            result.get("model_qualified") is False and result.get("runtime_qualified") is False,
            "qualification/prefix verdict scope")
    require(result.get("repair_turns") == (repair_turns or None), "aggregate repair turns")
    require(len(result.get("tools", [])) <= max_tools(repair_turns) and
            len(result.get("turns", [])) == len(result.get("tools", [])) + 1 and
            (repair_turns or len(result.get("tools", [])) == 6), "not all28requests/24tools")
    instance = None if instance_record is None else instance_record["id"]
    require(result.get("initial_identity_sha256") == hashlib.sha256(identity(agent, run, instance).encode()).hexdigest(),
            "aggregate prompt identity")
    require(result.get("instance") == instance_record, "aggregate task instance")
    require(result.get("workload_variant") == variant_record, "aggregate workload variant")
    require(result.get("c2_cache_control") == cache_control, "aggregate observed C2 cache control")
    require(result.get("request_setup") == request_setup, "aggregate request setup")
    require(result.get("phase") == agent_phase(phase_plan, agent), "aggregate phase cohort")
    require(result.get("final_source_sha256") == result.get("observed_final_source_sha256")
            and isinstance(result.get("final_source_sha256"), str), "final fixture changed")
    require(qualify(result["turns"], result["tools"], result["cleanup"],
                    result["final_source_sha256"], result["observed_final_source_sha256"],
                    repair_turns, family=family) == result["status"],
            "child protocol receipt contradiction")
    return result.get("initial_messages_sha256")


def aggregate(results, exits, cleanup, pid, run, engine_kind="hf2q", family="qwen", instance_record=None,
              phase_plan=None, variant_record=None, request_setup=None, repair_turns=0, cache_control=None):
    """`instance_record` is the coordinator's {"id", "table_sha256"}; None for the canonical task.
    `phase_plan` selects the active agents and each agent's cohort; None is all four together.
    `variant_record` is the coordinator's workload variant {"id", "fixture_sha256"}; None for the canonical files.
    `request_setup` is the run's request_setup.py name; None for the canonical request.
    `repair_turns` is the run's repair-cycle budget (qwen38_n1_verdict.Workflow); 0 for the canonical protocol."""
    family_contract.validate_selection(family, engine_kind, 4)
    agents = active_agents(phase_plan)
    require(set(results) == set(exits) == set(cleanup) == set(agents), "missing agent result")
    initial = set()
    for agent in agents:
        initial.add(validate_agent_result(
            agent, results[agent], exits[agent], cleanup[agent], pid, run, engine_kind, family,
            instance_record, phase_plan, variant_record, request_setup, repair_turns, cache_control))
    require(len(initial) == len(agents) and None not in initial, "agent prompts not independent")
    return "FourAgentProtocolCompleteAwaitingIndependentReview"


def descendants(rows, leader, known):
    require(all(p not in rows or rows[p][3] == stamp for p, stamp in known.items()), "client PID reused")
    owned = {leader} | (set(rows) & set(known))
    while True:
        extra = {p for p, row in rows.items() if row[0] in owned or row[1] == leader}
        if extra <= owned:
            break
        owned |= extra
    known.update({p: rows[p][3] for p in owned if p in rows})


def agent_command(args, module_dir, agent, path, approval_path, barrier, run, token):
    """Exact child argv; phase options are appended only under --phase-plan."""
    command = [sys.executable, "-E", "-s", "-B", str(module_dir / "qwen38_n1_smoke.py")]
    for key in ("base_url", "model", "cargo", "toolchain", "sandbox_exec", "sandbox_proof",
                "sandbox_proof_sha256", "server_pid"):
        command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
    command += ["--output", str(path), "--approval", str(approval_path), "--approval-sha256",
                child.digest(approval_path), "--diagnostic-slots", "4", "--family", args.family, "--engine-kind", args.engine_kind, "--agent-id", agent,
                "--run-id", run, "--barrier-dir", str(barrier), "--barrier-token", token]
    if args.benchmark_profile is not None:
        command += ["--benchmark-profile", args.benchmark_profile]
    if args.instance is not None:
        command += ["--instance", str(args.instance)]
    if args.workload is not None:
        command += ["--workload", args.workload]
    if args.request_setup is not None:
        command += ["--request-setup", args.request_setup]
    if args.repair_turns:
        command += ["--repair-turns", str(args.repair_turns)]
    phase = agent_phase(args.phase_plan, agent)
    if phase is not None:
        command += ["--phase-plan", phase["plan"], "--phase-cohort", str(phase["cohort"])]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-url", "model", "output", "cargo", "toolchain", "sandbox-exec", "sandbox-proof",
                 "sandbox-proof-sha256", "approval", "approval-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--family", choices=family_contract.FAMILIES, default="qwen")
    parser.add_argument("--engine-kind", choices=family_contract.ENGINE_KINDS, default="hf2q")
    parser.add_argument("--benchmark-profile", choices=("gemma-matched-v1",))
    parser.add_argument("--instance", type=int,
                        help="quality-campaign task instance (row of fixtures/coding-instances.json); "
                             "omit for the canonical parse_port workload")
    parser.add_argument("--workload",
                        help="workload variant (long-context-v1 or divergent-edit-v1); "
                             "omit for the canonical files")
    parser.add_argument("--phase-plan", choices=sorted(PHASE_PLANS),
                        help="ADR-063 Q3 control: '1' runs agent-0 alone; 'K+M' releases K agents, then the "
                             "other M once each of the K has its first decoded token; omit for all four at once")
    parser.add_argument("--request-setup", choices=("qwen36-vendor-coding-v1",),
                        help="explicit vendor request setup (request_setup.py), bound by the approval; "
                             "omit for the canonical greedy request")
    parser.add_argument("--repair-turns", type=int, choices=(0, 1), default=0,
                        help="repair cycles after a failed run_tests (Qwen3.6 operator decision 2026-11-03), "
                             "bound by the approval's repair_turns; omit for the canonical six-step protocol")
    parser.add_argument("--c2-server-log",
                        help="C2-only owned stderr path; separately source-bound in coordinator approval")
    args = parser.parse_args()
    family_contract.validate_selection(args.family, args.engine_kind, 4)
    from qwen38_n1_smoke import new_output, PREFLIGHT
    os.umask(0o077)
    def stop(_signum, _frame):
        global INTERRUPTED
        INTERRUPTED = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    output = new_output(args.output)
    summary = {"schema": family_contract.schema(args.family, "coordinator-result", 4),
               "profile": family_contract.profile(args.family, 4), "family": args.family,
               "status": "Pending", "server_pid": args.server_pid, "diagnostic_slots": 4,
               "cleanup": False, "runtime_qualified": False, "model_qualified": False,
               "full_prefix_reuse": "PendingPostOracle", "server_owned_by_outer_supervisor": True}
    processes, known, streams, receipts = {}, {}, [], {}
    results, exits, cleanup = {}, {}, {}
    cohorts, agents = phase_cohorts(args.phase_plan), active_agents(args.phase_plan)
    started = time.monotonic()
    native = None
    c2_observer = None
    cache_control = None
    try:
        require(child.digest(args.approval) == args.approval_sha256, "coordinator approval hash")
        packet = loads(Path(args.approval).read_bytes())
        require("c2_cache_control" not in packet and
                "c2_cache_control" not in packet.get("agent_template", {}),
                "C2 cache control is coordinator-derived")
        require(packet.get("schema") == family_contract.schema(args.family, "coordinator-approval", 4) and
                packet.get("profile") == family_contract.profile(args.family, 4) and packet.get("approved") is True, "N4 approval")
        family_contract.validate_binding(packet, args.family, 4)
        if args.family == "deepseek41":
            summary.update(model=packet["model"], family_controls=packet["family_controls"])
        require(packet.get("server_pid") == args.server_pid and packet.get("base_url") == args.base_url
                and packet.get("model") == args.model, "single server binding")
        module_dir = Path(__file__).resolve().parent
        names = MODULES
        if args.family == "gemma4" and args.engine_kind == "peer":
            names += ("ds4_file_digest.py",)
        if args.benchmark_profile is not None:
            from gemma_matched_profile import EXTRA_MODULES, validate_activation
            validate_activation(args.benchmark_profile, packet, args.family, args.engine_kind, 4)
            validate_activation(args.benchmark_profile, packet.get("agent_template", {}), args.family, args.engine_kind, 4)
            names += EXTRA_MODULES
            summary["benchmark_profile"] = args.benchmark_profile
        else:
            require(packet.get("benchmark_profile") is None and
                    packet.get("agent_template", {}).get("benchmark_profile") is None,
                    "benchmark approval requires explicit CLI opt-in")
        workload = task_instance(packet, args.instance)
        if workload is not None:
            require(args.benchmark_profile is None, "task instances use the canonical scorer, not a benchmark profile")
            from coding_instances import MODULES as INSTANCE_MODULES
            names += INSTANCE_MODULES
            summary["instance"] = workload.record()
        variant = workload_variant(packet, args.workload)
        if variant is not None:
            require(args.benchmark_profile is None and
                    (workload is None or variant.composes_with_instance),
                    "this workload variant does not compose with a task instance")
            names += variant.modules
            summary["workload_variant"] = variant.record()
        require(args.phase_plan is None or (workload is None and args.benchmark_profile is None),
                "phase plans are controls of the canonical workload")
        if args.request_setup is not None:
            import request_setup
            request_setup.validate_activation(args.request_setup, packet, args.family, args.engine_kind, 4)
            request_setup.validate_activation(args.request_setup, packet.get("agent_template", {}), args.family,
                                              args.engine_kind, 4)
            require(args.phase_plan is None and args.benchmark_profile is None,
                    "a request setup runs the canonical workflow, without a phase plan or benchmark profile")
            names += request_setup.EXTRA_MODULES
            summary["request_setup"] = args.request_setup
        else:
            require(packet.get("request_setup") is None and
                    packet.get("agent_template", {}).get("request_setup") is None,
                    "request-setup approval requires explicit CLI opt-in")
        require(packet.get("repair_turns") == (args.repair_turns or None)
                and "repair_turns" not in packet.get("agent_template", {}), "repair-turn approval binding")
        if args.repair_turns:
            require(family_contract.repair_allowed(args.family, args.engine_kind, packet.get("family_controls"))
                    and args.benchmark_profile is None,
                    "repair turns are Qwen hf2q/peer/Splash-qwen36 runs without a benchmark profile")
            summary["repair_turns"] = args.repair_turns
        if args.c2_server_log is not None:
            import c2_observation
            c2_observation.activation(packet, args.c2_server_log, args.family, args.engine_kind, args.phase_plan)
        else:
            require(packet.get("c2_server_log") is None and packet.get("c2_observation_sources") is None,
                    "C2 observation approval requires explicit CLI activation")
        if args.engine_kind in family_contract.ADAPTER_KINDS:  # the arm's registry, client modules and test
            from native_peers import adapter
            native = adapter(args.engine_kind)
            names += native.CLIENT_MODULES
        sources = {name: child.digest(module_dir / name) for name in names}
        require(packet.get("engine_kind", "hf2q") == args.engine_kind, "engine approval mismatch")
        summary["engine_kind"] = args.engine_kind
        if args.engine_kind == "peer":
            from family_peer import readiness
            summary["peer_readiness"] = readiness(args.base_url, args.model, output, args.family, packet=packet)
        elif native is not None:
            summary["native_readiness"] = native.readiness(args.base_url, args.model, output, packet)
        require(packet.get("sources") == sources, "N4 source freeze drift")
        require(packet.get("python_sha256") == child.digest(Path(sys.executable).resolve()), "Python binary")
        run, token = packet.get("run_id"), packet.get("barrier_token")
        identity(AGENTS[0], run)
        require(isinstance(token, str) and re.fullmatch(r"[a-f0-9]{32}", token), "barrier nonce")
        template = packet.get("agent_template", {})
        validate_preflight(template.get("preflight"), PREFLIGHT, args.engine_kind, args.family, args.request_setup)
        summary["run_id"] = run
        if args.c2_server_log is not None and variant is not None and variant.id == "divergent-edit-v1":
            cache_control = c2_observation.cache_control(args.c2_server_log, output, args.server_pid, run)
            summary["c2_cache_control"] = cache_control
        if args.phase_plan is not None:
            summary["phase"] = {"plan": args.phase_plan, "cohorts": [list(c) for c in cohorts], "releases": []}
        barrier = output / "barrier"
        barrier.mkdir(mode=0o700)
        for agent in agents:
            require(not INTERRUPTED, "interrupted before any further client launch")
            path = output / agent
            binding = {**template, "schema": family_contract.schema(args.family, "agent-approval", 4),
                       "profile": family_contract.profile(args.family, 4), "family": args.family,
                       "engine_kind": args.engine_kind, "family_controls": packet.get("family_controls"),
                       "diagnostic_slots": 4, "agent_id": agent, "run_id": run,
                       "barrier_dir": str(barrier), "barrier_token": token, "agent_output": str(path),
                       "initial_identity_sha256": hashlib.sha256(identity(agent, run, args.instance).encode()).hexdigest(),
                       "sources": sources, "server_pid": args.server_pid, "base_url": args.base_url,
                       "model": args.model, "approved": True, **({} if workload is None else workload.binding()),
                       **({} if variant is None else variant.binding()),
                       **({"repair_turns": args.repair_turns} if args.repair_turns else {})}
            if cache_control is not None:
                binding.update(c2_cache_control=cache_control,
                               c2_observation_sources=packet["c2_observation_sources"])
            approval_path = output / f"{agent}.approval.json"
            save_new(approval_path, binding)
            command = agent_command(args, module_dir, agent, path, approval_path, barrier, run, token)
            stdout, stderr = [(output / f"{agent}.{name}").open("xb") for name in ("stdout", "stderr")]
            streams += [stdout, stderr]
            require(not INTERRUPTED, "interrupted immediately before child launch")
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                       start_new_session=True, cwd=output)
            processes[agent], known[agent] = process, {}
            save_new(output / f"{agent}.command.json", {"argv": command, "pid": process.pid})
        records, hashes = {}, {}
        until = time.monotonic() + 120
        while len(records) != len(agents):
            require(not INTERRUPTED and time.monotonic() < until, "N4 barrier deadline/interruption")
            for agent, process in processes.items():
                if process.poll() is not None:
                    result_path = output / agent / "summary.json"
                    detail = ""
                    if result_path.exists():
                        try:
                            result = loads(result_path.read_bytes())
                            if result.get("error"):
                                detail = f": {result['error']}"
                        except (OSError, Invalid) as exc:
                            detail = f": startup result unavailable ({type(exc).__name__}: {exc})"
                    raise Invalid(f"{agent} exited before shared release{detail}")
                ready = barrier / f"{agent}.ready.json"
                if ready.exists():
                    records[agent], hashes[agent] = loads(ready.read_bytes()), child.digest(ready)
                    require(records[agent].get("output") == str(output / agent) and
                            records[agent].get("approval_sha256") == child.digest(output / f"{agent}.approval.json"),
                            "ready output/approval mismatch")
            time.sleep(0.02)
        release = barrier_release(records, run, args.server_pid, token, hashes, args.instance, agents)
        if args.c2_server_log is not None:
            c2_observer = c2_observation.Observation(args.base_url, args.c2_server_log, output, run,
                                                   args.server_pid, cache_control=cache_control)
        require(not INTERRUPTED, "interrupted before shared release")
        if args.phase_plan is not None:
            release.update(phase_plan=args.phase_plan, cohort=1)
        release["f2_clock_id"] = CLOCK_ID
        release["release_monotonic_ns"] = clock_ns()
        summary["f2_clock_id"] = CLOCK_ID
        save_new(barrier / "release.json", release)
        summary["makespan_started_ns"] = release["release_monotonic_ns"]
        summary["barrier"] = {"status": "Released", "ready": records,
                              "release_sha256": child.digest(barrier / "release.json"),
                              "release_monotonic_ns": release["release_monotonic_ns"]}
        if args.phase_plan is not None:
            summary["phase"]["releases"].append({"cohort": 1, "release_monotonic_ns": release["release_monotonic_ns"],
                                                 "trigger_first_stream_ready": None,
                                                 "later_first_stream_ready": None,
                                                 "stream_release_monotonic_ns": None, "prefill_headstart_ns": None})
        next_cohort = 2
        canonical_stream_released = False
        while any(process.poll() is None for process in processes.values()):
            require(not INTERRUPTED and time.monotonic() - started < 7320, "N4 deadline/interruption")
            os.kill(args.server_pid, 0)
            rows = child.process_snapshot()
            for agent, process in processes.items():
                descendants(rows, process.pid, known[agent])
                require(process.poll() in (None, 0), "one agent failed; no partial success")
            if args.phase_plan is None and not canonical_stream_released:
                trigger = phase_trigger(barrier, agents, run, token)
                if trigger is None:
                    require(all(processes[a].poll() is None for a in agents),
                            "canonical agent exited before first-stream readiness")
                else:
                    stream_at = clock_ns()
                    save_new(barrier / "stream-release-1.json",
                             {"schema": STREAM_RELEASE_SCHEMA, "run_id": run,
                              "barrier_token": token, "cohort": 1,
                              "f2_clock_id": CLOCK_ID,
                              "release_monotonic_ns": stream_at})
                    summary["stream_release"] = {
                        "trigger_first_stream_ready": trigger,
                        "release_monotonic_ns": stream_at,
                    }
                    canonical_stream_released = True
            if next_cohort <= len(cohorts):
                waiting_on = cohorts[next_cohort - 2]
                trigger = phase_trigger(barrier, waiting_on, run, token)
                if trigger is None:
                    require(all(processes[a].poll() is None for a in waiting_on),
                            "phase trigger agent exited before first-stream readiness")
                else:
                    later = {**release, "cohort": next_cohort, "release_monotonic_ns": clock_ns()}
                    save_new(barrier / release_name(next_cohort), later)
                    later_trigger = None
                    while later_trigger is None:
                        require(not INTERRUPTED and all(process.poll() is None for process in processes.values()),
                                "agent exited before all-cohort first-stream readiness")
                        os.kill(args.server_pid, 0)
                        later_trigger = phase_trigger(barrier, cohorts[next_cohort - 1], run, token)
                        if later_trigger is None:
                            time.sleep(0.02)
                    target = max(later["release_monotonic_ns"] + PHASE_MIN_HEADSTART_NS,
                                 max(value["first_stream_ready_monotonic_ns"]
                                     for value in later_trigger.values()))
                    while clock_ns() < target:
                        require(not INTERRUPTED and all(process.poll() is None for process in processes.values()),
                                "agent exited during mixed-phase prefill head start")
                        os.kill(args.server_pid, 0)
                        time.sleep(0.02)
                    stream_at = clock_ns()
                    for cohort in range(1, next_cohort + 1):
                        stream_release = {"schema": STREAM_RELEASE_SCHEMA, "run_id": run, "barrier_token": token,
                                          "cohort": cohort, "f2_clock_id": CLOCK_ID,
                                          "release_monotonic_ns": stream_at}
                        save_new(barrier / f"stream-release-{cohort}.json", stream_release)
                    summary["phase"]["releases"].append({
                        "cohort": next_cohort, "release_monotonic_ns": later["release_monotonic_ns"],
                        "trigger_first_stream_ready": trigger,
                        "later_first_stream_ready": later_trigger,
                        "stream_release_monotonic_ns": stream_at,
                        "prefill_headstart_ns": stream_at - later["release_monotonic_ns"]})
                    next_cohort += 1
            time.sleep(0.05)
    except BaseException as exc:
        summary["status"], summary["error"] = "Failed", f"{type(exc).__name__}: {exc}"
    finally:
        for agent, process in processes.items():
            receipt = child.stop_group(process, known[agent])
            receipts[agent], cleanup[agent] = receipt, receipt["verified"]
            exits[agent] = process.returncode
            result_path = output / agent / "summary.json"
            if result_path.exists():
                try:
                    results[agent] = loads(result_path.read_bytes())
                except BaseException as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    summary.setdefault("result_observation_errors", {})[agent] = error
                    summary.setdefault("error", error)
                    summary["status"] = "Failed"
                    continue
                try:
                    source = output / agent / "tools" / "fixture" / "src" / "ports.rs"
                    results[agent]["observed_final_source_sha256"] = child.digest(source)
                except BaseException as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    summary.setdefault("fixture_observation_errors", {})[agent] = error
                    summary.setdefault("error", error)
                    summary["status"] = "Failed"
        for stream in streams:
            stream.close()
        if processes and native is not None and native.closing is not None:
            try:
                summary["native_closing"] = native.closing(args.base_url, output)
            except BaseException as exc:
                if summary["status"] == "Failed":
                    summary["native_closing_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    summary["status"], summary["error"] = "Failed", f"{type(exc).__name__}: {exc}"
        if summary["status"] != "Failed":
            try:
                summary["status"] = aggregate(results, exits, cleanup, args.server_pid, run, args.engine_kind, args.family,
                                              summary.get("instance"), args.phase_plan, summary.get("workload_variant"),
                                              args.request_setup, args.repair_turns, cache_control=cache_control)
                if (args.engine_kind == "peer" and packet.get("peer_reference") is not None
                        and summary["status"] == "FourAgentProtocolCompleteAwaitingIndependentReview"):
                    from family_peer import validate_speculation_proof
                    summary["peer_speculation_proof"] = validate_speculation_proof(output, packet)
            except BaseException as exc:
                summary["status"], summary["error"] = "Failed", str(exc)
        if summary["status"] == "FourAgentProtocolCompleteAwaitingIndependentReview":
            completed = [results[agent].get("task_completed_monotonic_ns") for agent in agents]
            if all(type(t) is int and t >= summary["makespan_started_ns"] for t in completed):
                summary["makespan_finished_ns"] = max(completed)
                summary["own_output_four_task_makespan_seconds"] = (
                    summary["makespan_finished_ns"] - summary["makespan_started_ns"]) / 1e9
            else:
                summary["status"], summary["error"] = "Failed", "missing validated task completion clocks"
        summary.update(agents=results, exits=exits, client_cleanup=receipts,
                       cleanup=len(cleanup) == len(agents) and all(cleanup.values()),
                       elapsed_seconds=time.monotonic() - started)
        if args.benchmark_profile is not None and summary["status"] == "FourAgentProtocolCompleteAwaitingIndependentReview":
            try:
                from gemma_matched_stats import cohort_score
                summary["benchmark_metrics"] = cohort_score(results)
            except BaseException as exc:
                summary["status"], summary["error"] = "Failed", str(exc)
        if c2_observer is not None:
            try:
                summary["c2_observation"] = c2_observer.finish()
                summary["c2_observation"]["sha256"] = child.digest(summary["c2_observation"]["path"])
            except BaseException as exc:
                summary["status"] = "Failed"
                summary["c2_observation_error"] = f"{type(exc).__name__}: {exc}"
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["status"] == "FourAgentProtocolCompleteAwaitingIndependentReview" else 1


if __name__ == "__main__":
    raise SystemExit(main())
