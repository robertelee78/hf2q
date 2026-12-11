"""Explicitly bounded recovery of completed B1 invocations, never timestamp reconstruction."""
import hashlib
import os
from pathlib import Path
import re
import time

RECOVERY_SCHEMA = "hf2q-deepseek4-golden-recovered-window-v1"
SEAL_SCHEMA = "hf2q-deepseek4-golden-recovery-seal-v1"
WITNESS_SCHEMA = "hf2q-deepseek4-golden-recovery-witness-v1"
SEAL_PATH = "receipts/recovery-seal.json"


def checkpoint(g, root, manifest):
    temporary = root / "checkpoint.json.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        import json
        json.dump(manifest, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, root / "checkpoint.json")


def validate_bounds(g, seal, envelope, count):
    g.keys(seal, ("schema", "witness", "sealed_unix_ns", "observations", "files"), "recovery seal")
    g.require(seal["schema"] == SEAL_SCHEMA, "wrong recovery seal schema")
    witness = seal["witness"]
    g.keys(witness, ("schema", "observed_unix_ns", "lower_bound_unix_ns", "controller_pid", "supervisor_pid",
                     "process_evidence", "root", "controller_source", "host", "binary", "binary_sha256",
                     "model", "corpus_sha256", "original_reservation"), "original-controller witness")
    g.require(witness["schema"] == WITNESS_SCHEMA, "wrong recovery witness schema")
    lower = g.integer(witness["lower_bound_unix_ns"], low=1, high=2**63 - 1)
    witnessed = g.integer(witness["observed_unix_ns"], low=1, high=2**63 - 1)
    upper = g.integer(seal["sealed_unix_ns"], low=1, high=2**63 - 1)
    g.require(lower < witnessed < upper, "invalid witnessed recovery interval")
    controller = g.integer(witness["controller_pid"], low=1)
    supervisor = g.integer(witness["supervisor_pid"], low=1)
    process = g.text(witness["process_evidence"])
    g.require(re.match(rf"^{controller}\s+{supervisor}\s+", process)
              and "scripts/deepseek4_golden.py capture " in process and witness["root"] in process,
              "missing retained original-supervisor/capture-start witness")
    g.keys(witness["controller_source"], ("source", "sha256"), "original controller identity")
    g.digest(witness["controller_source"]["sha256"])
    g.require(witness["controller_source"]["source"] == envelope["binaries"]["baseline"]["build"]["source"],
              "original controller source differs from admitted producer source")
    g.require(witness["host"] == envelope["host"] and witness["binary"] == envelope["binaries"]["baseline"]["file_identity"]
              and witness["binary_sha256"] == envelope["binaries"]["baseline"]["sha256"]
              and witness["model"] == envelope["model"]["file_identity"]
              and witness["corpus_sha256"] == envelope["corpus_sha256"], "recovery changed original numerical/host identity")
    g.validate_reservation(witness["original_reservation"], envelope["reservation_session"], lower, upper)
    g.require(type(seal["observations"]) is list and len(seal["observations"]) == count
              and 0 < count < len(g.observation_order("capture")), "wrong recovered prefix count")
    g.require(type(seal["files"]) is dict and seal["files"], "missing sealed raw inventory")
    return lower, upper


def successful_log(g, raw):
    text = raw.decode("utf-8")
    g.require(f"test {g.TEST} ... " in text
              and re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; \d+ filtered out; finished in [\d.]+s\s*\Z", text),
              "recovery lacks successful original execution evidence")


def seal_partial(g, args):
    root = g.physical(args.partial, directory=True)
    witness = g.load_json(args.witness)
    g.require(witness.get("root") == str(root), "witness names another original capture")
    # Never seal artifacts while the original controller can still write them.
    try:
        os.kill(g.integer(witness["controller_pid"], low=1), 0)
    except ProcessLookupError:
        pass
    else:
        raise g.Refusal("original controller must exit before sealing")
    corpus_raw = g.relative(root, "corpus.json").read_bytes()
    corpus_sha = hashlib.sha256(corpus_raw).hexdigest()
    corpus = g.validate_corpus(g.decode_json(corpus_raw))
    build = g.load_json(root / "receipts/baseline-build.json")
    reservation_names = [path.relative_to(root).as_posix() for path in (root / "receipts").glob("reservation-*.json")
                         if g.load_json(path) == witness["original_reservation"]]
    g.require(len(reservation_names) == 1, "original agreed claim bytes not uniquely retained")
    reservation = reservation_names[0]
    model_proof = g.load_json(root / "receipts/model-proof.json")
    envelope = {"host": g.collect_host(), "corpus_sha256": corpus_sha,
                "reservation_session": witness["original_reservation"]["session"],
                "model": {"file_identity": g.file_identity(Path(witness["model"]["path"]))},
                "binaries": {"baseline": {"file_identity": g.file_identity(Path(witness["binary"]["path"])),
                             "sha256": g.sha_file(Path(witness["binary"]["path"])), "build": build}}}
    g.validate_build(build, envelope["binaries"]["baseline"]["sha256"], build["source"])
    g.validate_model_proof(model_proof, envelope["model"]["file_identity"])
    files = {"corpus.json": corpus_sha, reservation: g.sha_file(g.relative(root, reservation))}
    for name in ("receipts/baseline-build.json", "receipts/model-proof.json", "receipts/model-origin.json"):
        files[name] = g.sha_file(g.relative(root, name))
    observations = []
    for arm, corpus_id, route, runs in g.observation_order("capture"):
        report_dir = f"{arm}/{corpus_id}/{route}"
        report_name = f"{report_dir}/report.json"
        log_name = f"logs/{arm}-{corpus_id}-{route}.log"
        if not (root / report_name).is_file() or not (root / log_name).is_file():
            break
        # A present but unsuccessful invocation is not eligible for recovery.
        raw_log = g.relative(root, log_name).read_bytes()
        try:
            successful_log(g, raw_log)
        except g.Refusal:
            break
        report = g.validate_report(root / report_dir, corpus[corpus_id], corpus_sha, corpus_id, route, runs,
                                   {item["sha256"] for item in build["metallibs"]})
        files[report_name] = g.sha_file(g.relative(root, report_name))
        files[log_name] = hashlib.sha256(raw_log).hexdigest()
        for index, run in enumerate(report["runs"]):
            for item in run["payload"]["files"]:
                name = f"{report_dir}/run-{index}/{item['path']}"
                files[name] = g.sha_file(g.relative(root, name))
        observations.append({"arm": arm, "corpus_id": corpus_id, "route": route, "runs": runs,
                             "binary": "baseline", "report_dir": report_dir,
                             "report_sha256": files[report_name], "log": log_name,
                             "log_sha256": files[log_name], "sealed_interval": SEAL_PATH,
                             "reservation": reservation})
    seal = {"schema": SEAL_SCHEMA, "witness": witness, "sealed_unix_ns": time.time_ns(),
            "observations": observations, "files": files}
    validate_bounds(g, seal, envelope, len(observations))
    output = g.physical(args.output.absolute().parent, directory=True) / args.output.name
    g.require(not output.is_relative_to(root), "seal must be outside original capture")
    g.write_json(output, seal)
    return {"output": str(output), "completed_invocations": len(observations),
            "interval": "witnessed conservative bounds, not reconstructed per-invocation timestamps"}


def recover_prefix(g, args, root, envelope):
    seal = g.retain_input(root, SEAL_PATH, args.recover_seal, envelope)
    count = len(seal["observations"])
    lower, upper = validate_bounds(g, seal, envelope, count)
    g.validate_inventory("capture", seal["observations"], recovered_count=count, partial=True)
    g.require(upper < envelope["started_unix_ns"], "seal must precede recovery controller")
    original = g.physical(seal["witness"]["root"], directory=True)
    # Inputs were admitted independently above. Every original input must still
    # agree byte-for-byte; raw outputs are hardlinked, not copied or rewritten.
    for name, sha in seal["files"].items():
        source = g.relative(original, name)
        target = root / name
        if target.exists():
            g.require(g.sha_file(target) == sha, "admitted recovery input differs from original")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
        if name.startswith("receipts/"):
            envelope["receipts"][name] = sha
    validate_sealed_inventory(g, root, seal, seal["observations"],
                              {name: g.load_json(root / name) for name in envelope["receipts"]})
    envelope["started_unix_ns"] = lower
    return seal, upper


def validate_sealed_inventory(g, root, seal, observations, receipts):
    count = len(seal["observations"])
    g.require(observations[:count] == seal["observations"], "recovered observation relabelled or changed")
    expected = {"corpus.json", "receipts/baseline-build.json", "receipts/model-proof.json", "receipts/model-origin.json"}
    for entry in observations[:count]:
        g.require(entry["sealed_interval"] == SEAL_PATH, "recovered observation missing explicit interval provenance")
        g.require(receipts[entry["reservation"]] == seal["witness"]["original_reservation"], "original reservation changed")
        successful_log(g, g.relative(root, entry["log"]).read_bytes())
        report = g.load_json(root / entry["report_dir"] / "report.json")
        expected.update((entry["log"], f"{entry['report_dir']}/report.json"))
        expected.add(entry["reservation"])
        for index, run in enumerate(report["runs"]):
            expected.update(f"{entry['report_dir']}/run-{index}/{item['path']}" for item in run["payload"]["files"])
    g.require(set(seal["files"]) == expected, "missing/extra sealed raw inventory")
    for name, sha in seal["files"].items():
        g.require(g.sha_file(g.relative(root, name)) == g.digest(sha), "sealed raw bytes changed")
