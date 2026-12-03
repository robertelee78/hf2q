"""Offline single-case production-controller composition review; never whole-C2 qualification."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
from c2_matrix_io import read_json, require
from c2_controller_state_authority import PREFIX, closed, authority, current_identity, preflight_launch
from c2_controller_state_core import (controller_core)
from c2_controller_state_runtime import (diagnostic_attempt, native9_checked, observation_document, packet_acquisition, registered_observations, source_review_checked, strict_production_predecessor)
from c2_controller_state_launch import (launch_envelopes_checked, spend_claims_checked)


def review_context(reference):
    """Authenticate actual outer Native9/source/matched-footprint context, then CASE."""
    context = authority(reference)
    closed(context, "schema index expected_identity test_binary source_manifest prepared diagnostic_receipt calibration_receipt production_predecessor_chain server_log native9_proof native9_source_bindings layout_source_review spend_index launch_envelopes launch_source_review", "controller review context")
    require(context["schema"] == PREFIX + "review-context.v1", "unsupported controller review context")
    identity = authority(context["expected_identity"])
    current_identity(identity)
    native_files = native9_checked(context)
    prepared, receipt, peak, log_raw = diagnostic_attempt(context["prepared"], context["diagnostic_receipt"], "matched-cap")
    cfg = prepared["config"]
    source_review_checked(context, identity, prepared)
    packet = authority(cfg["packet"])
    packet_fields = "schema execution_approved mode owner_decision family identity acquisition model output port server_argv inputs registration selected_cell arm keep route expected payload_limit ready_timeout_seconds controller_state"
    closed(packet, packet_fields + (" localization" if "localization" in packet else ""), "current production fresh HTTP packet")
    require(packet["schema"] == "hf2q.c2.fresh-fixed-input-http-packet.v1" and packet["execution_approved"] is True
            and packet["identity"] == identity and packet["family"] == identity["family"]
            and packet["mode"] == "replay" and packet["arm"] == "resumed" and packet["keep"] == 4,
            "not current approved source-bound resumed Replay")
    require(native_files.items() <= prepared["file_sha256"].items(), "actual diagnostic lacks frozen Native9 supervisor closure")
    require(context["server_log"] == receipt["stderr"], "server log not the actual completed owned outer stderr")
    require(context["calibration_receipt"] == cfg["footprint_record"]
            and context["production_predecessor_chain"] == cfg["production_predecessor"],
            "outer context calibrated/production predecessor join differs")
    cal_root = Path(context["calibration_receipt"]["path"]).parent
    cal_prepared_path = cal_root.parent / "prepared.json"
    cal_prepared_binding = {"path": str(cal_prepared_path), "sha256": hashlib.sha256(cal_prepared_path.read_bytes()).hexdigest()}
    cal_prepared, cal_receipt, cal_peaks, _ = diagnostic_attempt(
        cal_prepared_binding,
        context["calibration_receipt"], "footprint-calibration")
    require(cal_root != Path(prepared["output"]) and not cal_root.is_relative_to(Path(prepared["output"]))
            and not Path(prepared["output"]).is_relative_to(cal_root)
            and context["calibration_receipt"]["sha256"] != context["diagnostic_receipt"]["sha256"]
            and cal_prepared["diagnostic_key_sha256"] == prepared["diagnostic_key_sha256"],
            "matched footprint calibration is not distinct same-key earlier acquisition")
    require(cal_receipt["completed_monotonic_ns"] < receipt["spawn_ns"], "measured footprint calibration did not precede matched acquisition")
    for key in ("test_binary", "production_binary", "source_manifest", "build_receipt", "env", "allocation", "resource_policy", "observers"):
        require(cal_prepared["config"][key] == cfg[key], "measured calibration exact source/argv/environment/resource key changed")
    require(cal_prepared["plan"] == prepared["plan"], "measured calibration exact native endpoint/plan changed")
    shared = cal_prepared["file_sha256"].keys() & prepared["file_sha256"].keys()
    require(all(cal_prepared["file_sha256"][path] == prepared["file_sha256"][path] for path in shared),
            "measured calibration shared transitive source changed")
    cal_packet = authority(cal_prepared["config"]["packet"])
    require({key: value for key, value in cal_packet.items() if key != "output"}
            == {key: value for key, value in packet.items() if key != "output"},
            "calibration/reference semantic packet changed beyond output")
    require(cal_prepared["config"]["test_binary"] == context["test_binary"]
            and cal_prepared["config"]["source_manifest"] == context["source_manifest"],
            "measured calibration is not own current TEST IMAGE/source")
    cap = prepared["matched_cap"]
    require(cap["kind"] == "MatchedDiagnosticCapNotQ5Admission" and cap["record"] == context["calibration_receipt"]
            and cap["process_footprint_limit_bytes"] == (cal_peaks[0] * 5 + 3) // 4
            and cap["process_rss_limit_bytes"] == (cal_peaks[1] * 5 + 3) // 4
            and cap["charged_bytes"] == cal_peaks[2]
            and peak[0] <= cap["process_footprint_limit_bytes"] and peak[1] <= cap["process_rss_limit_bytes"],
            "actual measured own calibrated process growth cap differs")
    require(receipt["admission_reservation"]["charged_bytes"] == cap["charged_bytes"]
            and receipt["admission_reservation"]["calibrated_host_charge_bytes"] == cap["charged_bytes"],
            "actual prelaunch own measured host charge differs")
    owner = authority(packet["owner_decision"])
    plan, _, decision, bound_prepared = preflight_launch(owner["prospective_plan"], packet["owner_decision"], 1, context["prepared"])
    cal_plan, _, cal_owner, bound_cal = preflight_launch(owner["prospective_plan"], packet["owner_decision"], 0, cal_prepared_binding)
    require(bound_prepared == prepared and bound_cal == cal_prepared and cal_plan == plan and cal_owner == decision,
            "actual two-role shared authority/prepared custody differs")
    prepared_pairs = [(cal_prepared_binding, cal_prepared, context["calibration_receipt"], cal_receipt),
                      (context["prepared"], prepared, context["diagnostic_receipt"], receipt)]
    spend, claims = spend_claims_checked(context, packet, decision, plan, prepared_pairs)
    launch_envelopes_checked(context, packet, decision, plan, claims, prepared_pairs)
    strict_production_predecessor(context["production_predecessor_chain"], cfg, identity)
    inputs, requests, original = registered_observations(packet)
    require(inputs["workload_kind"] == authority(context["production_predecessor_chain"])["kind"],
            "production predecessor/input workload kind differs")
    root = Path(packet["output"])
    replay_path = root / "replay.json"
    replay, replay_sha = read_json(replay_path)
    require(replay["schema"] == "hf2q.c2.fresh-fixed-input-replay.v1" and replay["registration"] == packet["registration"]
            and replay["selected_cell"] == packet["selected_cell"] and replay["arm"] == packet["arm"]
            and replay["route"] == packet["route"] and replay["teacher_forced_diagnostic"] is True
            and replay["whole_c2_pass"] is False and len(replay["lanes"]) == 4,
            "actual completed original replay context differs")
    require(replay["acquisition_nonce"] == receipt["artifacts"]["acquisition_nonce"]
            and replay["acquisition_nonce"] != cal_receipt["artifacts"]["acquisition_nonce"],
            "measured calibration/replay acquisition nonce reused")
    observations, actual = {}, None
    for lane in range(4):
        turns = sorted(turn for l, turn in requests if l == lane and turn <= packet["selected_cell"][1])
        require(len(replay["lanes"][lane]) == len(turns), "whole prerequisite replay wave inventory absent")
        for turn, binding in zip(turns, replay["lanes"][lane]):
            require(Path(binding["path"]) == root / f"agent-{lane}-turn-{turn}" / "observation.json",
                    "actual completed observation escaped owned replay wave")
            observed = observation_document(binding, requests[lane, turn], packet, cfg["packet"], actual)
            if actual is None:
                actual = observed["acquisition"]
            native = original[lane, turn]
            require(observed["prepared"]["prompt"] == native["prepared"]["prompt"]
                    and observed["prepared"]["params"] == native["prepared"]["params"]
                    and observed["prepared"]["registration_architecture"] == native["prepared"]["registration_architecture"]
                    and all(observed["terminal"][key] == native["terminal"][key] for key in ("generated", "decisions", "finish_reason"))
                    and observed["acquisition"]["nonce"] == replay["acquisition_nonce"]
                    and observed["ticket"] not in observations, "original replay preparation/tape/owner/source custody changed")
            observations[observed["ticket"]] = {**observed, "cell": [lane, turn]}
    require(actual is not None, "actual opened-model acquisition absent")
    require(Path(context["index"]["path"]) == root / "controller-state-index.json", "outer context selected another controller index")
    result = controller_core(root, packet, packet["controller_state"], context["index"], actual, observations, log_raw)
    # Re-authenticate the index's retained FIRST-admission acquisition, not the
    # arbitrary first joined HTTP lane (which need not have admitted first).
    index = authority(context["index"], limit=packet["payload_limit"])
    packet_acquisition(packet, cfg["packet"], index["scope_acquisition"])
    result.update(schema=PREFIX + "case-verdict.v1", verdict="CASE", scope="single-controller-composition-component-only", context=reference,
                  replay={"path": str(replay_path), "sha256": replay_sha},
                  admission_kind="MatchedDiagnosticFootprintNotTestBinaryQ5",
                  layout_trust_boundary="IndependentReviewedCompiledBeforeReadSource",
                  original148_audit=False, release_qualified=False)
    result.update(owner_decision=packet["owner_decision"], prospective_plan=decision["prospective_plan"],
                  spend_index=context["spend_index"], launch_envelopes=context["launch_envelopes"],
                  launch_source_review=context["launch_source_review"])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, help='JSON FileBinding {\"path\":\"/absolute/context.json\",\"sha256\":\"...\"}')
    args = parser.parse_args(argv)
    try:
        binding = json.loads(args.context)
        result = review_context(binding)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, struct.error) as error:
        result = {"schema": PREFIX + "case-verdict.v1", "verdict": "Incomplete",
                  "component": "single-controller-composition", "missing_or_invalid": str(error),
                  "whole_c2_pass": False, "native_qualification": False,
                  "numeric_qualification": False, "statistical_qualification": False, "release_qualified": False}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["verdict"] == "CASE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
