#!/usr/bin/env python3
"""ADR-063 Q1 paired task-quality campaign over distinct four-agent coding instances.

Runs instance labels 0..N-1 (default six) of the four-agent coding client
(qwen_n4_live_smoke.py --instance) on a subject arm and, unless floor-only,
a reference arm. Each label contributes four paired task instances, not one
all-or-nothing cohort. Arm order alternates: subject first for even labels,
reference first for odd labels. Every runtime exits before the next starts.

Completed tasks are re-derived from their raw evidence. Successful patches
must then receive independent Pass/Fail verdicts in the existing Q3 patch-review
format (--patch-review). Until every successful source is reviewed, the
campaign is AwaitingPatchReview and publishes no paired verdict. Review can
be supplied with --resume without launching any settled task again.
The Q1 paired policy and its thresholds are unchanged. No task is repeated
after it started; a run that never reached the release may be resumed.
See README "Quality campaign".
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import signal
import time
import q5_calibration
import q5_policy
import q5_runtime

import coding_instances
import coding_long_context
import native_peers
import q2_run_audit
import quality_outcomes
import quality_launch
import q5_case
import qwen_n4_live_smoke as coordinator

HERE = Path(__file__).resolve().parent
SCHEMA = "hf2q.adr063.quality-campaign.v2"
OUTCOMES_SCHEMA = "hf2q.q1.paired-task-outcomes.v1"
CLIENT = "{REPO}/scripts/four_agent/qwen_n4_live_smoke.py"
TABLE = "{REPO}/scripts/four_agent/fixtures/coding-instances.json"
SUCCESS = "FourAgentProtocolCompleteAwaitingIndependentReview"
# Supervisor stops that are the arm's own failure once the task has started.
ARM_FAILURE_STOPS = ("server_exited", "client_timeout")
# Reference kind -> the reference client's --engine-kind. "<kind>-native" is a separately labeled
# native-engine arm (native_peers.py: its own different artifact, or for a ds4 case declaring artifact_relation
# same_as_hf2q the ds4 file the hf2q arm loads), never the same-GGUF peer. "splash" is the same-artifact
# Splash peer of record (Qwen families; ADR-063 "Splash peer of record for the Qwen families").
REFERENCE_KINDS = {"peer": "peer", "stock-hf2q": "hf2q", "splash": "splash",
                   **{f"{kind}-native": kind for kind in native_peers.KINDS}}
OVERRIDE = q5_case.OVERRIDE_PREFIX

# Port of q1_decision_policy.py `paired` (hf2q.q1.numeric-policy.v1,
# docs/research/adr063-q1-numeric-policy.md §3.5); thresholds are frozen there.
POLICY = {"schema": "hf2q.q1.numeric-policy.v1", "paired_min_instances": 24, "paired_alpha": 0.05,
          "paired_max_excess_failure_fraction": 0.125, "paired_min_pass_fraction": 0.75}


class CampaignError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise CampaignError(reason)


def one_sided_sign_p(b, c):
    n = b + c
    return math.fsum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n if n else 1.0


def paired(document, policy=POLICY):
    require(document.get("schema") == OUTCOMES_SCHEMA, "unexpected outcomes schema")
    instances = document["instances"]
    ids = [i["id"] for i in instances]
    require(len(ids) == len(set(ids)), "duplicate instance id")
    require(all(type(i["subject"]) is bool and (i["reference"] is None or type(i["reference"]) is bool)
                for i in instances), "outcomes must be booleans (reference may be null)")
    with_reference = {i["reference"] is not None for i in instances}
    require(len(with_reference) <= 1, "mixed referenced and unreferenced instances")
    n = len(instances)
    subject = sum(i["subject"] for i in instances)
    out = {"schema": "hf2q.q1.paired-task-verdict.v1", "policy": policy["schema"],
           "reference_kind": document.get("reference_kind"), "instances": n, "subject_pass": subject}
    if n < policy["paired_min_instances"]:
        return {**out, "verdict": "Insufficient"}
    floor_ok = subject >= policy["paired_min_pass_fraction"] * n
    if with_reference == {False}:
        return {**out, "verdict": "Pass" if floor_ok else "BelowFloor"}
    b = sum(not i["subject"] and i["reference"] for i in instances)
    c = sum(i["subject"] and not i["reference"] for i in instances)
    p = one_sided_sign_p(b, c)
    out.update(reference_pass=sum(i["reference"] for i in instances),
               subject_only_fail=b, reference_only_fail=c, one_sided_p=p)
    if p < policy["paired_alpha"]:
        return {**out, "verdict": "Loss"}
    if not floor_ok:
        return {**out, "verdict": "BelowFloor"}
    if b - c > math.floor(policy["paired_max_excess_failure_fraction"] * n):
        return {**out, "verdict": "Inconclusive"}
    return {**out, "verdict": "Pass"}


def schedule(instances, arms):
    """ABBA: instance i runs `arms` in order when i is even, reversed when odd."""
    order = []
    for instance in range(instances):
        for arm in (arms if instance % 2 == 0 else arms[::-1]):
            order.append({"index": len(order), "instance": instance, "arm": arm})
    return order


def engine_kind(case):
    argv = case["client"]["argv"]
    return argv[argv.index("--engine-kind") + 1] if "--engine-kind" in argv else "hf2q"


def derive_case(case, instance):
    """The arm's Q5 case pinned to one task instance, optionally on divergent-edit-v1."""
    q5_case.validate(case)
    derived = json.loads(json.dumps(case))
    client = derived["client"]
    argv = client["argv"]
    require(len(argv) > 4 and argv[1:4] == ["-E", "-s", "-B"] and "--instance" not in argv and
            "--phase-plan" not in argv and "--benchmark-profile" not in argv,
            "case client must be the four-agent coding client without instance, phase or profile")
    workload = argv[argv.index("--workload") + 1] if "--workload" in argv[:-1] else None
    require(workload in (None, "divergent-edit-v1"),
            "quality instances compose only with the canonical or divergent-edit-v1 workload")
    require(set(q5_case.PLACEHOLDER.findall(client.get("summary", ""))) == {"OUT"},
            "client.summary must be a path under {OUT}")
    approval = client.get("approval")
    require(approval is not None and
            not {"instance", "instance_table_sha256", "benchmark_profile"} & set(approval["set"]),
            "case approval must not already set a task instance")
    if workload is None:
        require(not coding_long_context.FOREIGN_KEYS & set(approval["set"]),
                "canonical case approval must not select a workload variant")
    else:
        require(approval["set"].get("workload_variant") == workload and
                "workload_fixture_sha256" in approval["set"],
                "divergent workload approval binding missing")
    sources = approval["set"].get("sources")
    require(isinstance(sources, dict) and set(sources) == {"sha256_of"} and isinstance(sources["sha256_of"], list),
            "case approval must freeze client sources with sha256_of")
    client_root = Path(coordinator.__file__).resolve().parents[2]
    coordinator_path = Path(q5_case.expand(argv[4], {"REPO": str(client_root)}))
    bound_sources = {str(Path(q5_case.expand(path, {"REPO": str(client_root)})).resolve())
                     for path in sources["sha256_of"]}
    require(coordinator_path.is_absolute() and coordinator_path.name == "qwen_n4_live_smoke.py" and
            str(coordinator_path.resolve()) in bound_sources and
            sha256(coordinator_path) == sha256(coordinator.__file__),
            "quality coordinator must be the actual source-bound four-agent coding client")
    client["argv"] = argv + ["--instance", str(instance)]
    approval["set"]["instance"] = instance
    approval["set"]["instance_table_sha256"] = {"sha256_of": TABLE}
    sources["sha256_of"] = sources["sha256_of"] + [f"{{REPO}}/scripts/four_agent/{name}"
                                                   for name in coding_instances.MODULES]
    derived["workload"]["id"] = f"{case['workload']['id']}-quality-i{instance:02d}"
    derived["notes"] = list(case.get("notes", [])) + [
        f"Derived by quality_campaign.py: task instance {instance} of fixtures/coding-instances.json."]
    return q5_case.validate(derived)


def overrides(case, explicit, environ):
    """Effective HF2Q_Q5_<NAME> overrides for one arm: ambient ones it declares, then explicit ones."""
    declared = case.get("variables", {})
    values = {k[len(OVERRIDE):]: v for k, v in environ.items()
              if k.startswith(OVERRIDE) and k[len(OVERRIDE):] in declared}
    for item in explicit:
        name, sep, value = item.partition("=")
        require(sep and name in declared, f"arm variable {name!r} is not declared by its case")
        values[name] = value
    return dict(sorted(values.items()))


def arm_environ(environ, values):
    env = {k: v for k, v in environ.items() if not k.startswith(OVERRIDE)}
    env.update({OVERRIDE + k: v for k, v in values.items()})
    return env


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_plan(args, environ):
    rows, table_sha = coding_instances.load()
    require(1 <= args.instances <= len(rows), f"--instances must be 1..{len(rows)} (rows in the instance table)")
    arms, cases = {}, {}
    specs = [("subject", args.subject_case, args.subject_var)]
    if args.reference_case is not None:
        specs.append(("reference", args.reference_case, args.reference_var))
    for arm, path, explicit in specs:
        path = Path(path).resolve()
        cases[arm] = q5_case.validate(q5_case.loads(path.read_bytes()))
        arms[arm] = {"case": str(path), "case_sha256": sha256(path), "family": cases[arm]["family"],
                     "engine_kind": engine_kind(cases[arm]),
                     "overrides": overrides(cases[arm], explicit or [], environ)}
    require(arms["subject"]["engine_kind"] == "hf2q", "the subject arm must be an hf2q case")
    require(len({q5_case.repair_turns(case) for case in cases.values()}) == 1,
            "both arms must grant the same repair turns (client --repair-turns)")
    require(len({q5_case.request_setup(case) for case in cases.values()}) == 1,
            "both arms must use the same request setup (client --request-setup)")
    if "reference" in arms:
        require(arms["reference"]["family"] == arms["subject"]["family"], "arms must be the same model family")
        require(arms["reference"]["engine_kind"] == REFERENCE_KINDS[args.reference_kind],
                f"--reference-kind {args.reference_kind} needs a {REFERENCE_KINDS[args.reference_kind]} client case")
    ambient = {k[len(OVERRIDE):] for k in environ if k.startswith(OVERRIDE)}
    unused = sorted(ambient - {n for c in cases.values() for n in c.get("variables", {})})
    require(not unused, "ambient overrides name no variable of either case: " + ",".join(unused))
    plan = {"schema": SCHEMA, "policy": POLICY["schema"], "instances": args.instances,
            "reference_kind": args.reference_kind if "reference" in arms else None,
            "instance_table": {"path": str(coding_instances.TABLE), "sha256": table_sha},
            "supervisor_source_bindings": q5_calibration.source_bindings(),
            "supervisor_sources": q5_calibration.supervisor_sources(),
            "native_ownership_sources": q5_runtime.source_bindings(),
            "sources": {name: sha256(HERE / name) for name in
                        ("quality_campaign.py", "quality_outcomes.py", "quality_launch.py", "q2_run_audit.py",
                         *coding_instances.MODULES, "qwen_n4_live_smoke.py")},
            "arms": arms, "schedule": schedule(args.instances, tuple(arms)), "cooldown_seconds": 60}
    if args.negative_control_receipt is not None:
        receipt = Path(args.negative_control_receipt).resolve()
        plan["negative_control_receipt"] = {"path": str(receipt), "sha256": sha256(receipt)}
    return plan, cases


def plan_sha256(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def run_name(entry, attempt):
    return f"{entry['index']:02d}-i{entry['instance']:02d}-{entry['arm']}-a{attempt}"


def q5_argv(case_path, output, negative_control):
    return [sys.executable, "-B", str(HERE / "q5_calibration.py"), str(case_path), "--output", str(output),
            "--negative-control-receipt", negative_control]


def classify(receipt, summary, instance, table_sha256):
    """(outcome, reason): Pass/Fail are task outcomes; NotStarted is resumable; Invalid is terminal."""
    if receipt is None:
        return "Invalid", "Q5 receipt missing"
    verdict = receipt.get("verdict", {})
    started = summary is not None and (
        summary.get("barrier", {}).get("status") == "Released" or
        summary.get("barrier", {}).get("release_monotonic_ns") is not None or
        any(agent.get("turns") for agent in summary.get("agents", {}).values()))
    if receipt.get("client") is None:
        if started:
            return "Invalid", "receipt claims no client but task-start evidence exists"
        return "NotStarted", f"no client launched: {verdict.get('verdict')}: {verdict.get('reason')}"
    if summary is None:
        return "Invalid", "client launched but wrote no summary"
    if summary.get("barrier", {}).get("status") != "Released":
        if started:
            return "Invalid", "pending barrier contradicts task-start evidence"
        return "NotStarted", "client ended before the four-agent release: " + str(summary.get("error"))
    if summary.get("instance") != {"id": instance, "table_sha256": table_sha256}:
        return "Invalid", "client summary task instance differs from the campaign's"
    if receipt.get("supervisor_error"):
        return "Invalid", "supervisor error after the task started: " + receipt["supervisor_error"]
    stop = receipt.get("stop")
    if stop is not None and stop.get("reason") not in ARM_FAILURE_STOPS:
        return "Invalid", f"supervisor stop {stop.get('reason')} after the task started"
    if stop is None and receipt["client"].get("exit_code") == 0 and summary.get("status") == SUCCESS:
        return "Pass", None
    return "Fail", (f"supervisor stop {stop['reason']}" if stop is not None else str(summary.get("error")))


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def save(path, value):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(pending, path)


def launch(entry, case, plan, out):
    """Write the derived case and append a Launched attempt (saved before the run starts)."""
    case_path = out / "cases" / f"i{entry['instance']:02d}-{entry['arm']}.json"
    text = json.dumps(derive_case(case, entry["instance"]), indent=2) + "\n"
    if case_path.exists():
        require(case_path.read_text() == text, f"derived case {case_path.name} changed")
    else:
        case_path.write_text(text)
    name = run_name(entry, len(entry["attempts"]))
    output = out / "runs" / name
    record = {"name": name, "output": str(output), "case": str(case_path), "case_sha256": sha256(case_path),
              "argv": q5_argv(case_path, output, plan["negative_control_receipt"]["path"]), "outcome": "Launched"}
    entry["attempts"].append(record)
    return record


def settle(entry, record, case, plan, code):
    """Score an attempt from its Q5 receipt and client summary on disk."""
    output = Path(record["output"])
    proof = output.parents[1] / "logs" / (record["name"] + ".stdout.ownership.json")
    receipt = load_json(output / "receipt.json")
    summary_path = Path(q5_case.expand(case["client"]["summary"], {"OUT": str(output)}))
    summary = load_json(summary_path)
    report = None
    if output.exists():
        outcome, reason = classify(receipt, summary, entry["instance"], plan["instance_table"]["sha256"])
    else:
        outcome, reason = "NotStarted", "Q5 never created the run directory"
    try:
        reference = {"path": str(proof), "sha256": sha256(proof)}
        require(record.get("runner_ownership", reference) == reference, "outer Native9 evidence changed")
        record["runner_ownership"] = reference
        quality_launch.validate_runner(record, plan["supervisor_source_bindings"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        outcome, reason = "Invalid", "outer Native9 ownership: " + str(error)
    if outcome in ("Pass", "Fail"):
        try:
            quality_launch.validate(derive_case(case, entry["instance"]), plan["arms"][entry["arm"]]["overrides"],
                                    record, receipt, summary, summary_path, plan)
            report = q2_run_audit.audit_quality_agents(
                receipt, summary_path.parent, summary, plan["arms"][entry["arm"]]["engine_kind"])
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError) as error:
            outcome, reason = "Invalid", f"quality run audit: {error}"
    record.update(q5_exit=code, outcome=outcome, reason=reason,
                  receipt_sha256=sha256(output / "receipt.json") if receipt is not None else None,
                  q5_verdict=None if receipt is None else receipt.get("verdict"),
                  stop=None if receipt is None else receipt.get("stop"), audit=report)
    if summary is not None:
        record.update(client_summary=str(summary_path), client_summary_sha256=sha256(summary_path),
                      client_status=summary.get("status"), client_error=summary.get("error"),
                      agents=None if report is None else report["agents"])
    if outcome in ("Pass", "Fail"):
        entry["outcome"] = outcome


def release_power(helper):
    """Existing release power gate, not a replacement power policy."""
    mode = q5_calibration.q5_host.run([
        "/bin/bash", "-c",
        'set -euo pipefail; source "$1"; qwen36_validate_release_power_policy; '
        'printf "%s:%s" "$QWEN36_POWER_SOURCE" "$QWEN36_POWER_MODE_CODE"',
        "canonical-peer-power", str(helper)], timeout=10).strip()
    thermal = q5_calibration.q5_host.thermal_state()
    require(mode in ("ac:0", "ac:2", "battery:2") and thermal in (0, 1),
            "unknown/disallowed release power or thermal state")
    return {"mode": mode, "thermal": thermal}


def subprocess_runner(argv, env, stdout, stderr, *, deadline_seconds=None,
                      strict_policy=None, strict_deadline_seconds=None, negative_control_receipt=None,
                      power_helper=None):
    """Shared Native9 callback; optional strict envelope reuses the canonical sampler."""
    deadline = q5_runtime.CommandDeadline(deadline_seconds)
    strict_deadline = q5_runtime.CommandDeadline(strict_deadline_seconds, deadline.started_ns)
    latch = q5_runtime.StopLatch()
    owner = latch.ownership
    custody = q5_calibration.q5_host.ObserverCustody()
    latch.observer_custody = custody
    proof_path = Path(str(stdout.name) + ".ownership.json")
    require(not proof_path.exists(), "campaign ownership evidence already exists")
    handlers, strict = {}, None
    power = None
    proc = cleanup = sampler = monitor = None
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, lambda signum, _frame: latch.trip(
                {"reason": "campaign_signal", "signal": signum}))
        if power_helper is not None:
            power = {"helper": {"path": str(power_helper), "sha256": sha256(power_helper)}, "errors": []}
            try:
                with q5_calibration.q5_host.observer_scope(custody):
                    power["before"] = release_power(power_helper)
            except BaseException as error:
                power["errors"].append(repr(error))
                raise
            # The old strict guard began after the outer power-before gate.
            # Only the encompassing 450-second budget charges that gate.
            strict_deadline = q5_runtime.CommandDeadline(strict_deadline_seconds)
        if strict_policy is not None:
            policy = q5_policy.effective_policy(strict_policy)
            require(policy["normal_pressure_only"] and policy["swap_growth_tolerance_bytes"] == 0,
                    "strict callback requires normal-only pressure and exactly-zero swap tolerance")
            control = q5_calibration.load_json(negative_control_receipt)
            require(control.get("supervisor_source_bindings") == q5_calibration.source_bindings() and
                    control.get("supervisor_sources") == q5_calibration.supervisor_sources(),
                    "strict callback needs a fresh source-matched negative control")
            latency = q5_calibration.q5_admission.negative_control_latency(control)
            strict = {"policy": policy, "floor_inputs": {"latency_ns": latency,
                      "latency_source": str(negative_control_receipt), "seed_rate_bytes_per_s": 0},
                      "negative_control": {"path": str(negative_control_receipt),
                                           "sha256": sha256(negative_control_receipt)}}
            with q5_calibration.q5_host.observer_scope(custody):
                reason = q5_calibration.preflight({"port": None}, policy, strict)
            require(reason is None, "strict callback preflight refused: " + str(reason))
            require(custody.apply(None) is None, "strict callback native observer cleanup unproven")
            monitor = q5_policy.Monitor(strict["baseline"], policy, latency, str(negative_control_receipt), 0)
            sampler = q5_runtime.Sampler(monitor, policy["interval_seconds"],
                                         Path(str(stdout.name) + ".samples.jsonl"), latch)
            sampler.deadline = strict_deadline
            sampler.start()
        if not deadline.trip(latch) and not strict_deadline.trip(latch):
            proc = q5_runtime.launch(argv, env=env, stdin=subprocess.DEVNULL, stdout=stdout,
                                     stderr=stderr, cwd=HERE, latch=latch)
            if sampler is not None:
                sampler.pgid, sampler.roots = proc.pid, {proc.pid}
        while proc is not None and not latch.event.is_set():
            if deadline.trip(latch) or strict_deadline.trip(latch):
                break
            with owner.lock:
                owner.observe()
            try:
                proc.wait(timeout=0.05)
                break
            except subprocess.TimeoutExpired:
                pass
    finally:
        try:
            latch.armed = False
            try:
                cleanup = q5_runtime.terminate(list(owner.root_identities), owner, owner.popens,
                                               q5_policy.DEFAULT_POLICY["term_grace_seconds"],
                                               q5_policy.DEFAULT_POLICY["kill_grace_seconds"], latch.signal_ns)
            except BaseException as error:
                cleanup = {**owner.evidence(), "proven": False, "error": repr(error)}
                raise
            finally:
                try:
                    if sampler is not None:
                        # Like the frozen guard: observe through empty/reaped cleanup,
                        # then take the same-rule final observation after halting.
                        time.sleep(policy["interval_seconds"] * 2)
                        sampler.halt.set()
                        sampler.join(10)
                        with q5_calibration.q5_host.observer_scope(custody):
                            after = q5_runtime.take_sample(-1)
                        with latch.lock:
                            ready_ns = monitor.ready_ns if not sampler.is_alive() else None
                            if not sampler.is_alive():
                                monitor.feed(after)
                        strict.update(samples={"file": str(sampler.path), **monitor.summary()},
                                      sampler_alive=sampler.is_alive(), sampler_error=sampler.error,
                                      deadline=strict_deadline.record(),
                                      post_cleanup_observation={
                                          **{key: after[key] for key in ("index", "start_ns", "end_ns", "group", "errors")},
                                          "monitor_ready_ns": ready_ns,
                                          "host": q5_runtime.compact(after["host"])})
                    if power is not None and "before" in power:
                        try:
                            with q5_calibration.q5_host.observer_scope(custody):
                                power["after"] = release_power(power_helper)
                            require(power["after"]["mode"] == power["before"]["mode"], "live_power_mode_changed")
                        except BaseException as error:
                            power["errors"].append(repr(error))
                            raise
                finally:
                    cleanup = custody.apply(cleanup)
                    if sampler is not None and sampler.is_alive():
                        cleanup = dict(cleanup or {}, proven=False)
                    save(proof_path, {"argv": argv, "launch": None if proc is None else proc.native_launch,
                                      "source_bindings": q5_calibration.source_bindings(), "stop": latch.stop,
                                      "cleanup": cleanup, "deadline": deadline.record(), "strict": strict,
                                      "runner_sha256": sha256(__file__), "power": power})
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    require(cleanup is not None and cleanup["proven"], "campaign Native9 cleanup unproven")
    require(latch.stop is None, "campaign interrupted; retained Native9 ownership evidence")
    require(not deadline.expired(), "campaign deadline exceeded through cleanup; retained Native9 evidence")
    require(not (strict["deadline"]["exceeded"] if monitor is not None else strict_deadline.expired()),
            "strict command deadline exceeded through cleanup")
    if monitor is not None:
        require(not sampler.is_alive() and sampler.error is None and monitor.stop is None and
                monitor.observed > 0 and monitor.max_blind_run == 0 and monitor.sample_error_count == 0,
                "strict callback observation/cleanup failed")
    return proc.returncode


def load_review(path):
    if path is None:
        return None, {"file": None, "sha256": None}
    path = Path(path).resolve()
    before = sha256(path)
    document = load_json(path)
    require(document is not None and sha256(path) == before, "patch review unreadable or changed")
    return document, {"file": str(path), "sha256": before}


def checked_verdict(manifest):
    """Reproduce a settled per-agent quality verdict from its bound raw evidence."""
    require(manifest.get("schema") == SCHEMA and manifest.get("status") == "Complete",
            "quality campaign is not a complete per-agent campaign")
    require(manifest.get("plan_sha256") == plan_sha256(manifest["plan"]), "quality plan changed")
    plan = manifest["plan"]
    require(plan.get("cooldown_seconds") == 60, "quality campaign lacks the frozen 60-second cooldown")
    arms = ("subject",) if plan["reference_kind"] is None else ("subject", "reference")
    expected = schedule(plan["instances"], arms)
    require(set(plan["arms"]) == set(arms) and plan["schedule"] == expected,
            "quality arm schedule differs from its frozen plan")
    require(len(manifest["runs"]) == len(expected), "quality run set differs from its schedule")
    cases = {arm: quality_launch.bound_json(spec["case"], spec["case_sha256"])
             for arm, spec in plan["arms"].items()}
    consumed = set()
    previous_empty_ns = None
    for run, slot in zip(manifest["runs"], expected):
        require(all(run.get(key) == value for key, value in slot.items()), "quality task slot changed")
        require(bool(run["attempts"]), "quality task has no attempt")
        for index, record in enumerate(run["attempts"]):
            receipt, summary, summary_path, references = quality_outcomes.read_attempt(record)
            require(not consumed.intersection(references), "quality evidence reused across attempts or tasks")
            consumed.update(references)
            outcome = ("NotStarted" if receipt is None else
                       classify(receipt, summary, slot["instance"], plan["instance_table"]["sha256"])[0])
            quality_launch.validate_runner(record, plan["supervisor_source_bindings"])
            if receipt is not None and receipt.get("server") is not None:
                launches = [receipt["server"]["native_launch"]]
                if receipt.get("client_native_launch") is not None:
                    launches.append(receipt["client_native_launch"])
                quality_launch.validate_cleanup(receipt.get("cleanup"), launches)
                started_ns = receipt["server"]["native_launch"]["registered_ns"]
                empty_ns = receipt["cleanup"]["empty_ns"]
                require(previous_empty_ns is None or started_ns - previous_empty_ns >= 60_000_000_000,
                        "quality runtime started before the 60-second post-cleanup cooldown")
                previous_empty_ns = empty_ns
            if index < len(run["attempts"]) - 1:
                require(outcome == record.get("outcome") == "NotStarted",
                        "quality task was retried after it started or became invalid")
                continue
            require(outcome in ("Pass", "Fail") and outcome == record.get("outcome") == run["outcome"],
                    "quality attempt is not eligible settled task evidence")
            quality_launch.validate(derive_case(cases[slot["arm"]], slot["instance"]),
                                    plan["arms"][slot["arm"]]["overrides"], record, receipt, summary, summary_path, plan)
            actual = q2_run_audit.audit_quality_agents(
                receipt, summary_path.parent, summary, plan["arms"][slot["arm"]]["engine_kind"])
            require(actual["agents"] == record["agents"], "quality agent outcomes changed")
    binding = manifest.get("patch_review") or {}
    review, observed = load_review(binding.get("file"))
    require(observed == {key: binding.get(key) for key in ("file", "sha256")}, "patch review changed")
    document, pending = quality_outcomes.adjudicate(manifest, review)
    require(not pending, "successful quality patches still await independent review")
    actual = paired(document)
    require(actual == manifest.get("verdict"), "claimed quality verdict differs from reviewed tasks")
    return actual


def run(plan, cases, out, environ, runner=subprocess_runner, resume=False, patch_review=None):
    path = out / "manifest.json"
    digest = plan_sha256(plan)
    require(plan.get("cooldown_seconds") == 60, "quality campaign lacks the frozen 60-second cooldown")
    if resume:
        manifest = load_json(path)
        require(manifest is not None and manifest.get("plan_sha256") == digest,
                "resume needs the same cases, overrides, instance table, sources and negative control")
        require(manifest.get("schema") == SCHEMA, "cannot resume an older cohort-scored campaign")
        require(manifest["status"] != "Complete", "campaign already complete")
    else:
        require(not out.exists(), "campaign output must be a new directory")
        require(not any((p / ".git").exists() for p in (out.parent.resolve(), *out.parent.resolve().parents)),
                "campaign output must be outside any Git tree")
        out.mkdir(mode=0o700)
        for name in ("cases", "runs", "logs"):
            (out / name).mkdir(mode=0o700)
        manifest = {"schema": SCHEMA, "plan": plan, "plan_sha256": digest,
                    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "independent_patch_review_required": True,
                    "runs": [{**entry, "attempts": [], "outcome": None} for entry in plan["schedule"]]}
    for entry in manifest["runs"]:
        case = cases[entry["arm"]]
        if entry["attempts"] and entry["attempts"][-1]["outcome"] == "Launched":
            settle(entry, entry["attempts"][-1], case, plan, None)  # the driver ended during this run
            save(path, manifest)
        if entry["outcome"] is not None:
            continue
        last = entry["attempts"][-1] if entry["attempts"] else {}
        require(last.get("outcome") != "Invalid", f"run {entry['index']} is Invalid ({last.get('reason')}); "
                "no reruns after the task started, so start a new campaign")
        # Start even a resumed campaign cold; review-only resumes never reach this point.
        time.sleep(plan["cooldown_seconds"])
        record = launch(entry, case, plan, out)
        manifest["status"] = "Running"
        save(path, manifest)
        logs = [out / "logs" / f"{record['name']}.{stream}" for stream in ("stdout", "stderr")]
        with open(logs[0], "xb") as stdout, open(logs[1], "xb") as stderr:
            code = runner(record["argv"], arm_environ(environ, plan["arms"][entry["arm"]]["overrides"]),
                          stdout, stderr)
        settle(entry, record, case, plan, code)
        if entry["outcome"] is None:
            manifest.update(status="Halted", halted_at=entry["index"])
            save(path, manifest)
            return manifest
        save(path, manifest)
    review, binding = load_review(patch_review)
    document, pending = quality_outcomes.adjudicate(manifest, review)
    manifest["patch_review"] = {**binding, "pending": pending}
    if pending:
        manifest.update(status="AwaitingPatchReview", verdict=None)
    else:
        save(out / "outcomes.json", document)
        manifest.update(status="Complete", outcomes_sha256=sha256(out / "outcomes.json"), verdict=paired(document))
    manifest.pop("halted_at", None)
    save(path, manifest)
    return manifest


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subject-case", required=True, help="hf2q Q5 case (q5_cases/<family>.json)")
    parser.add_argument("--reference-case", help="peer or stock-hf2q Q5 case; omit for a floor-only verdict")
    parser.add_argument("--reference-kind", choices=sorted(REFERENCE_KINDS))
    parser.add_argument("--subject-var", action="append", metavar="NAME=VALUE",
                        help="HF2Q_Q5_<NAME> override for the subject arm only (repeatable)")
    parser.add_argument("--reference-var", action="append", metavar="NAME=VALUE",
                        help="HF2Q_Q5_<NAME> override for the reference arm only (repeatable)")
    parser.add_argument("--instances", type=int, default=POLICY["paired_min_instances"] // 4,
                        help="run labels 0..N-1 (default six: 24 per-agent task instances)")
    parser.add_argument("--negative-control-receipt", help="accepted NegativeControlPass receipt, passed to every run")
    parser.add_argument("--output", type=Path, help="new campaign directory outside Git (existing with --resume)")
    parser.add_argument("--resume", action="store_true", help="continue a Halted campaign with an identical plan")
    parser.add_argument("--patch-review", type=Path, help="independent Q3-format final-source Pass/Fail review")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and schedule; launch nothing")
    args = parser.parse_args(argv)
    if (args.reference_case is None) != (args.reference_kind is None):
        parser.error("--reference-case and --reference-kind go together")
    if args.reference_var and args.reference_case is None:
        parser.error("--reference-var needs --reference-case")
    if not args.dry_run and (args.output is None or args.negative_control_receipt is None):
        parser.error("--output and --negative-control-receipt are required unless --dry-run")
    return args


def main(argv=None):
    args = parse_args(argv)
    environ = dict(os.environ)
    try:
        plan, cases = build_plan(args, environ)
        if args.dry_run:
            import q5_calibration
            arms = {}
            for arm, case in cases.items():
                derived = derive_case(case, 0)
                values = q5_case.build_plan(derived, q5_calibration.builtins(Path("/DRY-RUN") / arm),
                                            arm_environ(environ, plan["arms"][arm]["overrides"]))
                arms[arm] = {"missing_variables": values["missing_variables"],
                             "client_argv": values["client"]["argv"]}
            print(json.dumps({"valid": True, "dry_run": True, "plan_sha256": plan_sha256(plan), "plan": plan,
                              "instance_0": arms,
                              "q5_argv_template": q5_argv("<OUTPUT>/cases/iNN-<arm>.json",
                                                          "<OUTPUT>/runs/<index>-iNN-<arm>-a0",
                                                          plan.get("negative_control_receipt", {}).get("path", "<NC_RECEIPT>"))},
                             indent=2))
            return 0
        manifest = run(plan, cases, args.output.absolute(), environ, resume=args.resume,
                       patch_review=args.patch_review)
    except (OSError, CampaignError, q5_case.CaseError, ValueError) as error:
        print(json.dumps({"valid": False, "error": f"{type(error).__name__}: {error}"}, indent=2))
        return 2
    print(json.dumps({"manifest": str(args.output.absolute() / "manifest.json"), "status": manifest["status"],
                      "halted_at": manifest.get("halted_at"), "verdict": manifest.get("verdict")}, indent=2))
    return 0 if manifest["status"] == "Complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
