"""Pure controls for the paired quality campaign: verdict math, ABBA schedule, derived cases, scoring."""
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import threading

import coding_instances
import q2_fake_service as fake
import q5_calibration
import q5_case
import quality_campaign as qc
from qwen_n4_live_smoke import MODULES
from test_q5_native_ownership import identity as native_identity

HERE = Path(__file__).resolve().parent
QWEN38 = HERE / "q5_cases" / "qwen38.json"


def document(pairs, reference_kind="peer"):
    return {"schema": qc.OUTCOMES_SCHEMA, "reference_kind": reference_kind,
            "instances": [{"id": f"i{i:02d}", "subject": s, "reference": r} for i, (s, r) in enumerate(pairs)]}


def operating(subject, reference, n=24):
    """Exact verdict probabilities for independent instances (policy §3.5 table)."""
    cells = (subject * reference, (1 - subject) * reference, subject * (1 - reference),
             (1 - subject) * (1 - reference))
    totals = dict.fromkeys(("Pass", "Loss", "Inconclusive", "BelowFloor"), 0.0)
    for b in range(n + 1):
        for c in range(n + 1 - b):
            for d in range(n + 1 - b - c):
                a = n - b - c - d
                weight = (math.factorial(n) // (math.factorial(a) * math.factorial(b) * math.factorial(c)
                                                * math.factorial(d))) * cells[0] ** a * cells[1] ** b * \
                    cells[2] ** c * cells[3] ** d
                if weight:
                    pairs = [(True, True)] * a + [(False, True)] * b + [(True, False)] * c + [(False, False)] * d
                    totals[qc.paired(document(pairs))["verdict"]] += weight
    return totals


class Verdict(unittest.TestCase):
    def test_policy_examples(self):
        self.assertEqual(qc.one_sided_sign_p(2, 0), 0.25)  # the recorded Qwen3.6 cohort
        self.assertAlmostEqual(qc.one_sided_sign_p(5, 1), 7 / 64)
        self.assertEqual(qc.one_sided_sign_p(0, 0), 1.0)
        both = [(True, True)]
        cases = [(both * 23, "Insufficient"), (both * 24, "Pass"),
                 (both * 19 + [(False, True)] * 5, "Loss"),            # p = 1/32
                 (both * 20 + [(False, True)] * 4, "Inconclusive"),    # p = 1/16, b - c = 4 > 3
                 (both * 21 + [(False, True)] * 3, "Pass"),            # b - c = 3 is allowed
                 (both * 17 + [(False, False)] * 7, "BelowFloor"),     # 17/24 < 75%
                 (both * 18 + [(False, False)] * 6, "Pass")]
        for pairs, verdict in cases:
            with self.subTest(verdict=verdict, n=len(pairs)):
                self.assertEqual(qc.paired(document(pairs))["verdict"], verdict)
        loss = qc.paired(document(both * 19 + [(False, True)] * 5))
        self.assertEqual((loss["subject_only_fail"], loss["reference_only_fail"], loss["one_sided_p"]), (5, 0, 1 / 32))

    def test_floor_only_without_reference(self):
        self.assertEqual(qc.paired(document([(True, None)] * 18 + [(False, None)] * 6, None))["verdict"], "Pass")
        self.assertEqual(qc.paired(document([(True, None)] * 17 + [(False, None)] * 7, None))["verdict"], "BelowFloor")
        with self.assertRaises(qc.CampaignError):
            qc.paired(document([(True, None)] * 23 + [(True, True)]))
        with self.assertRaises(qc.CampaignError):
            qc.paired(document([(1, True)] * 24))

    def test_operating_characteristics_match_policy_table(self):
        for (subject, reference), expected in {
                (1.0, 1.0): (1.00, 0, 0, 0), (0.95, 1.0): (0.97, 0.006, 0.024, 0),
                (0.80, 1.0): (0.26, 0.54, 0.20, 0), (0.80, 0.90): (0.65, 0.12, 0.12, 0.11)}.items():
            totals = operating(subject, reference)
            observed = (totals["Pass"], totals["Loss"], totals["Inconclusive"], totals["BelowFloor"])
            with self.subTest(subject=subject, reference=reference):
                for got, want in zip(observed, expected):
                    self.assertAlmostEqual(got, want, delta=0.005 if want < 0.05 else 0.01)

    def test_port_matches_q1_policy_tool_when_present(self):
        try:
            import q1_decision_policy
        except ImportError:
            self.skipTest("q1_decision_policy.py is not on this branch")
        self.assertEqual(q1_decision_policy.POLICY["schema"], qc.POLICY["schema"])
        for counts in itertools.product(range(0, 25, 3), repeat=3):
            if sum(counts) <= 24:
                pairs = ([(False, True)] * counts[0] + [(True, False)] * counts[1] + [(False, False)] * counts[2] +
                         [(True, True)] * (24 - sum(counts)))
                self.assertEqual(q1_decision_policy.paired(document(pairs)), qc.paired(document(pairs)))


class Schedule(unittest.TestCase):
    def test_abba_order_and_one_run_per_arm(self):
        order = qc.schedule(4, ("subject", "reference"))
        self.assertEqual("".join(e["arm"][0] for e in order), "srrssrrs")
        self.assertEqual([e["index"] for e in order], list(range(8)))
        self.assertEqual(sorted((e["instance"], e["arm"]) for e in order),
                         sorted(itertools.product(range(4), ("reference", "subject"))))
        self.assertEqual([(e["instance"], e["arm"]) for e in qc.schedule(2, ("subject",))],
                         [(0, "subject"), (1, "subject")])


class DerivedCase(unittest.TestCase):
    def test_derived_case_freezes_the_sources_the_client_checks(self):
        case = q5_case.loads(QWEN38.read_bytes())
        derived = qc.derive_case(case, 7)
        self.assertEqual(derived["client"]["argv"][-2:], ["--instance", "7"])
        self.assertEqual(case["client"]["argv"], derived["client"]["argv"][:-2])
        values = {"REPO": str(HERE.parent.parent)}
        approval = derived["client"]["approval"]["set"]
        self.assertEqual(approval["instance"], 7)
        self.assertEqual(q5_calibration.resolve_set(approval["instance_table_sha256"], values),
                         coding_instances.load()[1])
        sources = q5_calibration.resolve_set(approval["sources"], values)
        self.assertEqual(set(sources), set(MODULES) | set(coding_instances.MODULES))
        self.assertNotEqual(derived["workload"]["id"], case["workload"]["id"])
        builtins = q5_calibration.builtins(Path("/private/tmp/quality-campaign-dry"))
        plan = q5_case.build_plan(derived, builtins, {})
        self.assertIn("--instance", plan["client"]["argv"])

    def test_absolute_bound_coordinator_is_not_a_different_workload(self):
        case = q5_case.loads(QWEN38.read_bytes())
        actual = str(HERE / "qwen_n4_live_smoke.py")
        case["client"]["argv"][4] = actual
        paths = case["client"]["approval"]["set"]["sources"]["sha256_of"]
        paths[paths.index(qc.CLIENT)] = actual
        derived = qc.derive_case(case, 0)
        self.assertEqual(derived["client"]["argv"][:-2], case["client"]["argv"])
        paths.remove(actual)
        with self.assertRaisesRegex(qc.CampaignError, "source-bound"):
            qc.derive_case(case, 0)


    def test_refuses_pinned_or_foreign_clients(self):
        case = q5_case.loads(QWEN38.read_bytes())
        for mutate in (lambda c: c["client"]["argv"].extend(["--instance", "1"]),
                       lambda c: c["client"]["approval"]["set"].update(instance=1),
                       lambda c: c["client"]["argv"].__setitem__(4, "{REPO}/scripts/other_client.py"),
                       lambda c: c["client"]["approval"]["set"].pop("sources")):
            bad = json.loads(json.dumps(case))
            mutate(bad)
            with self.assertRaises((qc.CampaignError, q5_case.CaseError)):
                qc.derive_case(bad, 0)


def receipt(stop=None, client=True, verdict="CalibrationPass", exit_code=0):
    return {"verdict": {"verdict": verdict, "reason": None}, "stop": stop,
            **({"client": {"exit_code": exit_code}} if client else {})}


def summary(status=qc.SUCCESS, released=True, instance=0, table=None):
    return {"status": status, "barrier": {"status": "Released" if released else "Pending"},
            "instance": {"id": instance, "table_sha256": table or coding_instances.load()[1]},
            "agents": {"agent-0": {"status": "ProtocolCompleteAwaitingIndependentPatchReview"}}}


class Classify(unittest.TestCase):
    def outcome(self, r, s):
        return qc.classify(r, s, 0, coding_instances.load()[1])[0]

    def test_task_outcomes_only_after_the_four_agent_release(self):
        self.assertEqual(self.outcome(receipt(), summary()), "Pass")
        self.assertEqual(self.outcome(receipt(verdict="CalibrationFailed"), summary()), "Pass")
        self.assertEqual(self.outcome(receipt(verdict="ClientFailed", exit_code=1), summary("Failed")), "Fail")
        self.assertEqual(self.outcome(receipt({"reason": "server_exited"}), summary("Failed")), "Fail")
        self.assertEqual(self.outcome(receipt({"reason": "client_timeout"}), summary("Failed")), "Fail")
        self.assertEqual(self.outcome(receipt(verdict="PreflightRefused", client=False), None), "NotStarted")
        self.assertEqual(self.outcome(receipt(verdict="ClientFailed", exit_code=1),
                                      summary("Failed", released=False)), "NotStarted")
        self.assertEqual(self.outcome(receipt({"reason": "footprint_cap"}), summary("Failed")), "Invalid")
        self.assertEqual(self.outcome(receipt({"reason": "interrupted"}), summary("Failed")), "Invalid")
        self.assertEqual(self.outcome(receipt(), summary(instance=1)), "Invalid")
        self.assertEqual(self.outcome(receipt(), summary(table="0" * 64)), "Invalid")
        self.assertEqual(self.outcome(None, None), "Invalid")
        self.assertEqual(self.outcome(receipt(), None), "Invalid")
        self.assertEqual(self.outcome(receipt(client=False), summary()), "Invalid")
        started = summary(released=False)
        started["agents"]["agent-0"]["turns"] = [{"request": "already sent"}]
        self.assertEqual(self.outcome(receipt(client=False), started), "Invalid")
        self.assertEqual(self.outcome(receipt(), started), "Invalid")


def native_cleanup(roots):
    return {"schema": qc.q5_runtime.OWNERSHIP_SCHEMA, "proven": True,
            "root_identities": roots, "known_identities": roots, "remaining": [], "errors": [],
            "refused_pgids": [], "direct_child_reaped": True, "empty_ns": 2,
            "native_observations": 1, "signal_events": []}


def runner_proof(argv):
    root = native_identity(20001)
    return {"argv": argv, "source_bindings": q5_calibration.source_bindings(), "stop": None,
            "launch": {"root_identity": root, "registered_ns": 1, "exec_argv": argv,
                       "gate_argv": [sys.executable, "-E", "-s", "-B", str(HERE / "native_owned.py"),
                                     "--exec-gate", "3", "--", *argv]},
            "cleanup": native_cleanup([root])}


class FakeRuns:
    """Stands in for q5_calibration.py: writes the receipt and client directory a run would leave.

    A passing client directory comes from the model-free fake service (raw turns + coordinator
    summary), so the Q2 run audit re-derives the task success instead of trusting its status."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, argv, env, stdout, stderr):
        case = json.loads(Path(argv[3]).read_text())
        output = Path(argv[argv.index("--output") + 1]).resolve()
        instance = int(case["client"]["argv"][-1])
        arm = "reference" if "-reference.json" in argv[3] else "subject"
        self.calls.append((instance, arm))
        kind = self.result(instance, arm)
        Path(str(stdout.name) + ".ownership.json").write_text(json.dumps(runner_proof(argv)))
        if kind == "refused":
            output.mkdir()
            (output / "receipt.json").write_text(json.dumps(receipt(verdict="PreflightRefused", client=False)))
            return 2
        output.mkdir()
        stop = {"reason": "footprint_cap"} if kind == "stopped" else None
        value = receipt(stop, exit_code=0 if kind == "pass" else 1)
        value.update(cleanup={"proven": True}, cleanup_proven=True)
        (output / "receipt.json").write_text(json.dumps(value))
        if kind in ("pass", "fail"):
            fake.honest_run(output / "client", instance=instance)
            if kind == "fail":
                path = output / "client" / "summary.json"
                value = json.loads(path.read_text())
                value["status"] = "Failed"
                value["agents"]["agent-0"]["status"] = "Failed"
                value["agents"]["agent-0"]["error"] = "task failed"
                path.write_text(json.dumps(value))
            self.bind_launch(case, argv, output, env,
                             json.loads((output / "client/summary.json").read_bytes()),
                             launch_ns=(int(output.name.split("-", 1)[0]) + 1) * 61_000_000_000)
            return 0 if kind == "pass" else 1
        (output / "client").mkdir()
        (output / "client" / "summary.json").write_text(json.dumps(summary("Failed", instance=instance)))
        return 1

    @staticmethod
    def bind_launch(case, argv, output, env, summary, launch_ns=61_000_000_000):
        case_path = argv[3]
        q5 = qc.quality_launch.q5_calibration
        builtins = q5.builtins(output)
        builtins.update(RUN_ID=summary["run_id"], NONCE32="0" * 32)
        plan = qc.q5_case.build_plan(case, builtins, env)
        values, missing = qc.q5_case.resolve_variables(case, builtins, env)
        if missing:
            raise ValueError("model-free launch fixture needs complete case variables")
        values.update(SERVED_MODEL=plan["served_model"], SERVER_PID=summary["server_pid"])
        spec = plan["client"]["approval"]
        approval = json.loads(Path(spec["template"]).read_bytes())
        approval.update({key: q5.resolve_set(value, values) for key, value in spec["set"].items()})
        path = output / "client-approval.json"
        path.write_text(json.dumps(approval))
        values.update(CLIENT_APPROVAL=str(path), CLIENT_APPROVAL_SHA256=qc.sha256(path))
        path = output / "receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt["client"]["summary_path"] = str(output / "client/summary.json")
        receipt.update(case={"path": case_path, "sha256": qc.sha256(case_path)},
                       plan_sha256=qc.plan_sha256(plan), serve_argv=plan["serve"]["argv"],
                       serve_env=plan["serve"]["env"], server={"pid": summary["server_pid"]},
                       client_argv=qc.q5_case.expand(plan["client"]["argv"], values),
                       supervisor_sources=q5.supervisor_sources(),
                       supervisor_source_bindings=q5.source_bindings(),
                       native_ownership_sources=qc.q5_runtime.source_bindings(),
                       cleanup_proven=True,
                       cleanup={"schema": "hf2q.private.native-owned-lifetime.v1", "proven": True,
                                "root_identities": [{"pid": summary["server_pid"]}, {"pid": 12345}]},
                       client_native_launch={"root_identity": {"pid": 12345}},
                       inputs={spec["template"]: qc.sha256(spec["template"])})
        roots = [native_identity(summary["server_pid"]), native_identity(12345)]
        receipt["server"]["native_launch"] = {"root_identity": roots[0], "registered_ns": launch_ns}
        receipt["client_native_launch"] = {"root_identity": roots[1], "registered_ns": launch_ns + 1}
        receipt["cleanup"] = native_cleanup(roots)
        receipt["cleanup"]["empty_ns"] = launch_ns + 1_000_000_000
        receipt["client"]["pid"] = 12345
        path.write_text(json.dumps(receipt))


def launch_variables(root):
    template = root / "approval-template.json"
    template.write_text("{}")
    variables = {"CARGO": "/fake/cargo", "TOOLCHAIN": "stable", "SANDBOX_PROOF": "/fake/proof",
                 "SANDBOX_PROOF_SHA256": "0" * 64, "CLIENT_APPROVAL_TEMPLATE": str(template)}
    return [f"{key}={value}" for key, value in variables.items()]


def review_patches(out, manifest):
    sources = {value["final_source_sha256"]
               for run in manifest["runs"] for value in run["attempts"][-1]["agents"].values()
               if value["outcome"] == "Pass"}
    path = out / "patch-review.json"
    path.write_text(json.dumps({"schema": "hf2q.adr063.q3-patch-review.v1",
                               "verdicts": {sha: "Pass" for sha in sources}}))
    return path


class Campaign(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(qc, "time", Mock()))
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        (root / "nc.json").write_text("{}")
        self.out = root / "campaign"
        self.args = qc.parse_args(["--subject-case", str(QWEN38), "--reference-case", str(QWEN38),
                                   "--reference-kind", "stock-hf2q", "--instances", "6",
                                   "--negative-control-receipt", str(root / "nc.json"), "--output", str(self.out)])
        variables = launch_variables(root)
        self.args.subject_var = variables + ["DFLASH2=0"]
        self.args.reference_var = variables + ["DFLASH2=1"]

    def completed_capture(self):
        plan, cases = qc.build_plan(self.args, {})
        runs = FakeRuns(lambda i, arm: "pass")
        manifest = qc.run(plan, cases, self.out, {}, runs)
        return qc.run(plan, cases, self.out, {}, runs, resume=True,
                      patch_review=review_patches(self.out, manifest))

    def test_capture_remains_admissible_from_another_checkout_and_interpreter_path(self):
        import shutil
        manifest = self.completed_capture()
        consumer = self.out / "other-checkout/scripts/four_agent"
        consumer.mkdir(parents=True)
        for name in ("quality_campaign.py", "quality_launch.py", "q5_calibration.py"):
            shutil.copyfile(HERE / name, consumer / name)
        python = self.out / "other-python"
        python.symlink_to(sys.executable)
        script = (
            f"import sys,json;sys.path[:0]=[{str(consumer)!r},{str(HERE)!r}];"
            "import quality_campaign as qc;"
            f"print(json.dumps(qc.checked_verdict(json.load(open({str(self.out / 'manifest.json')!r})))))")
        result = subprocess.run([str(python), "-E", "-s", "-B", "-c", script],
                                check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(result.stdout), manifest["verdict"])

    def assert_admission_rejects(self, manifest):
        import f2_q3_tier
        with self.assertRaises(ValueError):
            qc.checked_verdict(manifest)
        with self.assertRaises(ValueError):
            f2_q3_tier.gate_status(manifest, "stock-hf2q", "qwen38", {})

    def test_one_label_cannot_be_copied_into_six_task_slots(self):
        import shutil
        manifest = self.completed_capture()
        donors = {run["arm"]: run for run in manifest["runs"] if run["instance"] == 0}
        for run in manifest["runs"]:
            if run["instance"] == 0:
                continue
            record = json.loads(json.dumps(donors[run["arm"]]["attempts"][-1]))
            copied = self.out / f"copied-{run['index']}"
            shutil.copytree(record["output"], copied)
            record.update(output=str(copied), client_summary=str(copied / "client/summary.json"))
            run["attempts"] = [record]
        self.assert_admission_rejects(manifest)

    def test_bound_receipt_does_not_make_invalid_stops_eligible(self):
        manifest = self.completed_capture()
        path = Path(manifest["runs"][0]["attempts"][-1]["output"]) / "receipt.json"
        original = path.read_bytes()
        for failure in ("footprint_cap", "interrupted", "supervisor_error"):
            with self.subTest(failure=failure):
                changed = json.loads(json.dumps(manifest))
                receipt = json.loads(original)
                if failure == "supervisor_error":
                    receipt["supervisor_error"] = "observer failed"
                else:
                    receipt["stop"] = {"reason": failure}
                path.write_text(json.dumps(receipt))
                changed["runs"][0]["attempts"][-1]["receipt_sha256"] = qc.sha256(path)
                self.assert_admission_rejects(changed)
        path.write_bytes(original)

    def test_receipt_cannot_self_declare_a_new_source_graph_or_cleanup(self):
        manifest = self.completed_capture()
        path = Path(manifest["runs"][0]["attempts"][-1]["output"]) / "receipt.json"
        original = path.read_bytes()
        for key in ("supervisor_sources", "supervisor_source_bindings", "native_ownership_sources", "cleanup"):
            changed = json.loads(json.dumps(manifest))
            value = json.loads(original)
            value[key] = {} if key != "cleanup" else {**value[key], "proven": False}
            path.write_text(json.dumps(value))
            changed["runs"][0]["attempts"][-1]["receipt_sha256"] = qc.sha256(path)
            with self.subTest(key=key):
                self.assert_admission_rejects(changed)
        path.write_bytes(original)

    def test_runtime_cannot_launch_until_post_cleanup_cooldown(self):
        self.args.instances = 1
        plan, cases = qc.build_plan(self.args, {})
        runs = FakeRuns(lambda i, arm: "pass")
        now, last_empty = 0, 0

        def pause(seconds):
            nonlocal now
            now += seconds

        def runner(*args):
            nonlocal now, last_empty
            self.assertGreaterEqual(now - last_empty, 60)
            code = runs(*args)
            now += 1
            last_empty = now
            return code

        qc.time.sleep.side_effect = pause
        manifest = qc.run(plan, cases, self.out, {}, runner)
        self.assertEqual(manifest["status"], "AwaitingPatchReview")

    def test_quality_rejects_launch_before_previous_runtime_cooled_down(self):
        manifest = self.completed_capture()
        previous, current = (run["attempts"][-1] for run in manifest["runs"][:2])
        previous_receipt = json.loads((Path(previous["output"]) / "receipt.json").read_bytes())
        path = Path(current["output"]) / "receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt["server"]["native_launch"]["registered_ns"] = (
            previous_receipt["cleanup"]["empty_ns"] + 59_999_999_999)
        path.write_text(json.dumps(receipt))
        current["receipt_sha256"] = qc.sha256(path)
        with self.assertRaisesRegex(qc.CampaignError, "60-second post-cleanup cooldown"):
            qc.checked_verdict(manifest)

    def test_pre_release_runtime_cannot_be_hidden_from_cooldown_history(self):
        manifest = self.completed_capture()
        previous = manifest["runs"][0]["attempts"][-1]
        current = manifest["runs"][1]["attempts"][-1]
        previous_receipt = json.loads((Path(previous["output"]) / "receipt.json").read_bytes())
        original_receipt = json.loads((Path(current["output"]) / "receipt.json").read_bytes())
        for gap in (59_000_000_000, 60_000_000_000):
            with self.subTest(gap_before_pre_release_runtime=gap):
                output = self.out / f"pre-release-{gap}"
                output.mkdir()
                value = json.loads(json.dumps(original_receipt))
                launched_ns = previous_receipt["cleanup"]["empty_ns"] + gap
                value["server"]["native_launch"]["registered_ns"] = launched_ns
                value["client_native_launch"]["registered_ns"] = launched_ns + 1
                value["cleanup"]["empty_ns"] = launched_ns + 1_000_000_000
                value["verdict"]["verdict"] = "ClientFailed"
                (output / "receipt.json").write_text(json.dumps(value))
                (output / "summary.json").write_text(json.dumps(summary("Failed", released=False)))
                record = {**current, "output": str(output), "outcome": "NotStarted",
                          "receipt_sha256": qc.sha256(output / "receipt.json"),
                          "client_summary": str(output / "summary.json"),
                          "client_summary_sha256": qc.sha256(output / "summary.json")}
                changed = json.loads(json.dumps(manifest))
                changed["runs"][1]["attempts"].insert(0, record)
                with self.assertRaisesRegex(qc.CampaignError, "60-second post-cleanup cooldown"):
                    qc.checked_verdict(changed)

    def test_matching_truncated_plan_and_receipt_sources_are_not_admissible(self):
        manifest = self.completed_capture()
        for name in ("q5_policy.py", "native_owned.py"):
            changed = json.loads(json.dumps(manifest))
            for key in ("supervisor_sources", "supervisor_source_bindings", "native_ownership_sources"):
                changed["plan"][key] = {path: digest for path, digest in changed["plan"][key].items()
                                        if Path(path).name != name}
            changed["plan_sha256"] = qc.plan_sha256(changed["plan"])
            saved = []
            try:
                for run in changed["runs"]:
                    record = run["attempts"][-1]
                    path = Path(record["output"]) / "receipt.json"
                    saved.append((path, path.read_bytes()))
                    value = json.loads(path.read_bytes())
                    for key in ("supervisor_sources", "supervisor_source_bindings", "native_ownership_sources"):
                        value[key] = changed["plan"][key]
                    path.write_text(json.dumps(value))
                    record["receipt_sha256"] = qc.sha256(path)
                    proof_path = Path(record["runner_ownership"]["path"])
                    saved.append((proof_path, proof_path.read_bytes()))
                    proof = json.loads(proof_path.read_bytes())
                    proof["source_bindings"] = changed["plan"]["supervisor_source_bindings"]
                    proof_path.write_text(json.dumps(proof))
                    record["runner_ownership"]["sha256"] = qc.sha256(proof_path)
                with self.subTest(missing=name):
                    self.assert_admission_rejects(changed)
            finally:
                for path, raw in saved:
                    path.write_bytes(raw)

    def test_outer_proof_boolean_cannot_replace_registered_empty_cleanup(self):
        manifest = self.completed_capture()
        reference = manifest["runs"][0]["attempts"][-1]["runner_ownership"]
        path = Path(reference["path"])
        original = path.read_bytes()
        for missing in ("launch", "root_identities", "known_identities", "remaining",
                        "direct_child_reaped", "native_observations"):
            changed = json.loads(json.dumps(manifest))
            proof = json.loads(original)
            if missing == "launch":
                del proof["launch"]
            else:
                del proof["cleanup"][missing]
            path.write_text(json.dumps(proof))
            changed["runs"][0]["attempts"][-1]["runner_ownership"]["sha256"] = qc.sha256(path)
            with self.subTest(missing=missing):
                self.assert_admission_rejects(changed)
        path.write_bytes(original)

    def test_started_attempt_cannot_be_hidden_before_a_successful_retry(self):
        import shutil
        manifest = self.completed_capture()
        record = json.loads(json.dumps(manifest["runs"][0]["attempts"][-1]))
        earlier = self.out / "earlier-started-attempt"
        shutil.copytree(record["output"], earlier)
        record.update(output=str(earlier), client_summary=str(earlier / "client/summary.json"))
        manifest["runs"][0]["attempts"].insert(0, record)
        self.assert_admission_rejects(manifest)

    def test_reference_raw_tree_cannot_replace_subject_evidence(self):
        import shutil
        manifest = self.completed_capture()
        subject, reference = manifest["runs"][:2]
        donor = reference["attempts"][-1]
        copied = self.out / "copied-reference-client"
        shutil.copytree(Path(donor["client_summary"]).parent, copied)
        record = subject["attempts"][-1]
        record.update(client_summary=str(copied / "summary.json"),
                      client_summary_sha256=qc.sha256(copied / "summary.json"), agents=donor["agents"])
        self.assert_admission_rejects(manifest)

    def test_subject_receipt_must_match_its_frozen_arm_configuration(self):
        manifest = self.completed_capture()
        subject, reference = manifest["runs"][:2]
        path = Path(subject["attempts"][-1]["output"]) / "receipt.json"
        original = json.loads(path.read_bytes())
        donor = json.loads((Path(reference["attempts"][-1]["output"]) / "receipt.json").read_bytes())
        for key in ("plan_sha256", "serve_env"):
            with self.subTest(key=key):
                changed = json.loads(json.dumps(manifest))
                receipt = {**original, key: donor[key]}
                path.write_text(json.dumps(receipt))
                changed["runs"][0]["attempts"][-1]["receipt_sha256"] = qc.sha256(path)
                self.assert_admission_rejects(changed)
        path.write_text(json.dumps(original))

    def test_no_client_receipt_cannot_hide_a_released_attempt_before_retry(self):
        import shutil
        manifest = self.completed_capture()
        record = json.loads(json.dumps(manifest["runs"][0]["attempts"][-1]))
        earlier = self.out / "earlier-contradictory-attempt"
        shutil.copytree(record["output"], earlier)
        path = earlier / "receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt.pop("client")
        path.write_text(json.dumps(receipt))
        record.update(output=str(earlier), client_summary=str(earlier / "client/summary.json"),
                      receipt_sha256=qc.sha256(path), outcome="NotStarted")
        manifest["runs"][0]["attempts"].insert(0, record)
        self.assert_admission_rejects(manifest)

    def test_complete_campaign_scores_paired_outcomes(self):
        plan, cases = qc.build_plan(self.args, {})
        runs = FakeRuns(lambda i, arm: "fail" if arm == "subject" and i < 5 else "pass")
        manifest = qc.run(plan, cases, self.out, {}, runs)
        self.assertEqual(manifest["status"], "AwaitingPatchReview")
        self.assertIsNone(manifest["verdict"])
        calls = list(runs.calls)
        manifest = qc.run(plan, cases, self.out, {}, runs, resume=True,
                          patch_review=review_patches(self.out, manifest))
        self.assertEqual(manifest["status"], "Complete")
        self.assertEqual(runs.calls, calls)
        self.assertEqual(manifest["verdict"]["verdict"], "Loss")
        self.assertEqual(manifest["verdict"]["subject_only_fail"], 5)
        self.assertEqual(manifest["verdict"]["subject_pass"], 19)
        self.assertEqual(qc.checked_verdict(manifest), manifest["verdict"])
        outcomes = json.loads((self.out / "outcomes.json").read_text())
        self.assertEqual(outcomes["reference_kind"], "stock-hf2q")
        self.assertEqual([i["subject"] for i in outcomes["instances"][:6]],
                         [False, True, True, True, False, True])
        first = manifest["runs"][0]["attempts"][0]
        self.assertEqual((first["outcome"], first["client_status"]), ("Fail", "Failed"))
        review = self.out / "patch-review.json"
        changed = json.loads(review.read_text())
        changed["verdicts"] = {sha: "Fail" for sha in changed["verdicts"]}
        review.write_text(json.dumps(changed))
        with self.assertRaises(qc.CampaignError):
            qc.checked_verdict(manifest)

    def test_refusal_halts_and_resumes_but_started_tasks_never_rerun(self):
        plan, cases = qc.build_plan(self.args, {})
        refused = {3}
        runs = FakeRuns(lambda i, arm: "refused" if (i, arm) == (1, "subject") and refused else "pass")
        manifest = qc.run(plan, cases, self.out, {}, runs)
        self.assertEqual((manifest["status"], manifest["halted_at"]), ("Halted", 3))
        refused.clear()
        manifest = qc.run(plan, cases, self.out, {}, runs, resume=True)
        self.assertEqual(manifest["status"], "AwaitingPatchReview")
        calls = list(runs.calls)
        manifest = qc.run(plan, cases, self.out, {}, runs, resume=True,
                          patch_review=review_patches(self.out, manifest))
        self.assertEqual((manifest["status"], manifest["verdict"]["verdict"]), ("Complete", "Pass"))
        self.assertEqual(runs.calls, calls)
        self.assertEqual(qc.checked_verdict(manifest), manifest["verdict"])
        self.assertEqual([a["outcome"] for a in manifest["runs"][3]["attempts"]], ["NotStarted", "Pass"])
        self.assertEqual(len(runs.calls), 13)
        with self.assertRaises(qc.CampaignError):
            qc.run(plan, cases, self.out, {}, runs, resume=True)

        other = Path(self.directory.name) / "other"
        args = qc.parse_args([*self.args_list(other)])
        plan, cases = qc.build_plan(args, {})
        manifest = qc.run(plan, cases, other, {}, FakeRuns(lambda i, arm: "stopped" if i == 0 else "pass"))
        self.assertEqual(manifest["status"], "Halted")
        with self.assertRaises(qc.CampaignError):
            qc.run(plan, cases, other, {}, FakeRuns(lambda i, arm: "pass"), resume=True)

    def test_resume_refuses_a_changed_plan(self):
        plan, cases = qc.build_plan(self.args, {})
        qc.run(plan, cases, self.out, {}, FakeRuns(lambda i, arm: "refused"))
        changed, _ = qc.build_plan(qc.parse_args([*self.args_list(self.out), "--subject-var", "PORT=18240"]), {})
        with self.assertRaises(qc.CampaignError):
            qc.run(changed, cases, self.out, {}, FakeRuns(lambda i, arm: "pass"), resume=True)

    def test_plan_refuses_mismatched_arms_and_unknown_overrides(self):
        with self.assertRaises(qc.CampaignError):
            qc.build_plan(self.args, {"HF2Q_Q5_NOT_A_VARIABLE": "x"})
        with self.assertRaises(qc.CampaignError):
            qc.build_plan(qc.parse_args([*self.args_list(self.out), "--subject-var", "NOPE=1"]), {})
        peer = qc.parse_args([*self.args_list(self.out)[:4], "--reference-kind", "peer",
                              *self.args_list(self.out)[6:]])
        with self.assertRaises(qc.CampaignError):  # an hf2q case cannot be the peer arm
            qc.build_plan(peer, {})
        plan, _ = qc.build_plan(self.args, {"HF2Q_Q5_MODEL": "/abs/model.gguf"})
        self.assertEqual(plan["arms"]["reference"]["overrides"]["MODEL"], "/abs/model.gguf")
        env = qc.arm_environ({"HF2Q_Q5_MODEL": "/x", "PATH": "/bin"}, {"PORT": "1"})
        self.assertEqual(env, {"PATH": "/bin", "HF2Q_Q5_PORT": "1"})

    def args_list(self, out):
        root = Path(self.directory.name)
        return ["--subject-case", str(QWEN38), "--reference-case", str(QWEN38), "--reference-kind", "stock-hf2q",
                "--instances", "6", "--negative-control-receipt", str(root / "nc.json"), "--output", str(out)]


class OwnedRunner(unittest.TestCase):
    def test_callback_preserves_exit_code_but_never_accepts_unproven_cleanup(self):
        for proven in (True, False):
            with self.subTest(proven=proven), tempfile.TemporaryDirectory() as directory:
                owner = SimpleNamespace(lock=threading.RLock(), observe=Mock(),
                                        root_identities={71: {"pid": 71}}, popens=[])
                latch = SimpleNamespace(ownership=owner, event=threading.Event(), armed=True,
                                        signal_ns=None, stop=None)
                proc = SimpleNamespace(wait=Mock(return_value=7), returncode=7,
                                       native_launch={"root_identity": {"pid": 71}})
                owner.popens.append(proc)
                cleanup = {"proven": proven}
                root = Path(directory)
                with (root / "stdout").open("wb") as stdout, (root / "stderr").open("wb") as stderr:
                    with patch.object(qc.q5_runtime, "StopLatch", return_value=latch), \
                         patch.object(qc.q5_runtime, "launch", return_value=proc) as launch, \
                         patch.object(qc.q5_runtime, "terminate", return_value=cleanup) as terminate:
                        if proven:
                            self.assertEqual(qc.subprocess_runner(["/bound/python", "-B", "/bound/q5.py"],
                                                                 {"PATH": "/bin"}, stdout, stderr), 7)
                        else:
                            with self.assertRaisesRegex(qc.CampaignError, "cleanup unproven"):
                                qc.subprocess_runner(["/bound/python", "-B", "/bound/q5.py"],
                                                     {"PATH": "/bin"}, stdout, stderr)
                        self.assertEqual(launch.call_args.kwargs["env"], {"PATH": "/bin"})
                        self.assertIs(launch.call_args.kwargs["stdout"], stdout)
                        self.assertIs(launch.call_args.kwargs["stderr"], stderr)
                        self.assertIs(terminate.call_args.args[1], owner)
                        self.assertFalse(latch.armed)
                proof = json.loads((root / "stdout.ownership.json").read_bytes())
                self.assertEqual(proof["cleanup"], cleanup)
                self.assertEqual(proof["launch"], proc.native_launch)


if __name__ == "__main__":
    unittest.main()
