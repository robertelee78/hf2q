"""Pure metadata/source authority shared by claim controller and CASE consumer.

preflight_launch does not claim an ordinal, sample the host, spawn, import a
metadata-named module, or open/load model weights. The caller must exclusively
create/fsync the exact reserved claim BEFORE runtime preflight or model start.
"""
import hashlib
from pathlib import Path
import re

from c2_matrix_io import bound, digest, integer, payload, require, resolve

PREFIX = "hf2q.c2.controller-state-"
LEDGER = (1 << 32) - 1


def closed(value, fields, label):
    require(type(value) is dict and set(value) == set(fields.split()), "closed " + label + " schema required")
    return value


def tokens(value, label):
    require(type(value) is list, label + " token vector absent")
    for token in value:
        integer(token, label + " token", 0, LEDGER)
    return value


def cell(value):
    require(type(value) is list and len(value) == 2, "original cell absent")
    integer(value[0], "lane", 0, 3)
    integer(value[1], "turn")
    return value
def config_document(config, packet):
    closed(config, "schema execution_approved owner_decision registration identity creation_cell restore_cell checkpoint_prefix limits", "controller config")
    require(config["schema"] == PREFIX + "config.v1" and config["execution_approved"] is True,
            "controller configuration unapproved")
    for key in ("identity", "owner_decision", "registration"):
        require(config[key] == packet[key], "controller config/outer " + key + " differs")
    cell(config["creation_cell"])
    cell(config["restore_cell"])
    require(config["restore_cell"] == packet["selected_cell"] and
            config["creation_cell"][1] < config["restore_cell"][1], "not original prerequisite/resumed cells")
    require(packet["mode"] == "replay" and packet["arm"] == "resumed", "not registered resumed Replay")
    limits = closed(config["limits"], "events readback_bytes live_bytes disk_bytes", "controller limits")
    integer(limits["events"], "event grant", 1, 128)
    for name in ("readback_bytes", "live_bytes", "disk_bytes"):
        integer(limits[name], name + " grant", 1)
    require(limits["disk_bytes"] <= integer(packet["payload_limit"], "outer payload grant", 1), "controller exceeds outer disk grant")
    require(packet["keep"] == 4 and config["creation_cell"][0] == config["restore_cell"][0],
            "not original same-lane K4 controller composition")
    return config


def bound_authority(root, reference):
    """Original approved bindings may be outside the new store output root."""
    anchor = Path("/") if Path(reference["path"]).is_absolute() else root
    return bound(anchor, reference, absolute=True)
NATIVE9_PROOF_SHA = "8a95376c45675eda54abae8aee21eb11b6836d74e2a9510589630e535e95a991"
NATIVE9_SOURCES = {
    "bounded_native_outer_v4.py": "3bc10ef70c82dc07b00d555096d43b2b20d19255480fe415951e4d9c68be7e2b",
    "native_owned.py": "3eb58eeb0f423655ca8817d4bc83664a68c66b2d4c18a2a058f38f907bbc5831",
    "proof_fixture.py": "14e062a77e173b5c60c4f5cfadcf2de3c1b519cc615c39e94440b6aa8e577cfd",
    "prove_native_exec_collection_v5.py": "72dc8bff97d3404f0afbc01ddb47175a0f2b090bcddcec133c779d430c90f8d9",
    "prove_native_orphans_v9.py": "7cc71606a53353683d9c5235706524017cc9aa2ab03f134f7edd2382fb42715c",
    "prove_native_outer_v4.py": "a7cf54062880d143a203712ad5320b784b1580c4f7bb16fa84f6a1fb6d1d16e8",
    "prove_native_transitions_v9.py": "1f782d76bf70a7e638df7209114afe5f67d334f7bd4fe9578b1e391b3babc987",
    "prove_retention_alert_v9.py": "1d7347882533d988efcd025eb5e1797a1db840e61e7c5fcdbfb41d5960ee0f5f",
}
ORIGINAL_INVENTORY_SHA = "7cdeda4ff353a52631c49ee2b2556d27dcd28a49b6df694a7074dd9e271f8745"
NATIVE_CHECKSUM = "522f97e41655e16367e57116e7f18fa2132ab933d3c6db390bd8a34e8d7900a6"
MODELS = {"Qwen38": "cf0eb0103c1ffe7b3702670aa794a669bafbe328b95e892268305dd87c2c30d7",
          "Qwen36": "815a22cab21649948352c0eea6e9be0d9d15606e2024d86e7bdb71fb9df08220"}


def authority(reference, limit=16 * 1024 * 1024):
    require(type(reference) is dict and Path(reference.get("path", "")).is_absolute(),
            "absolute bound outer authority required")
    return bound(Path("/"), reference, absolute=True, limit=limit)[0]


def file_bytes(reference, maximum=None):
    path = resolve(Path("/"), reference, absolute=True)
    size = path.stat().st_size
    if maximum is not None:
        require(size <= maximum, "bound raw evidence exceeds admitted extent")
    payload(path, reference["sha256"], size)
    # Stable descriptor/hash checking is provided by the ordinary IO primitive.
    raw = path.read_bytes()
    require(len(raw) == size and hashlib.sha256(raw).hexdigest() == reference["sha256"],
            "bound raw evidence changed")
    return raw


def check_sources(files):
    require(type(files) is dict and files, "nonempty authenticated source hash closure required")
    for filename, sha in files.items():
        path = Path(filename)
        require(path.is_absolute() and path.resolve(strict=True) == path, "source aliases its reviewed identity")
        payload(path, digest(sha), path.stat().st_size)


def current_identity(identity):
    closed(identity, "family source_commit binary_sha256 native_version native_checksum model_sha256 tokenizer_sha256 template_sha256 config_sha256 token_vectors_sha256", "current TEST IMAGE Identity")
    require(identity["family"] in MODELS and re.fullmatch(r"[0-9a-f]{40}", identity["source_commit"]),
            "invalid current image family/source identity")
    for key, value in identity.items():
        if key not in ("family", "source_commit", "native_version"):
            digest(value)
    require(identity["native_version"] == "0.24.0" and identity["native_checksum"] == NATIVE_CHECKSUM
            and identity["model_sha256"] == MODELS[identity["family"]], "published current Native/model identity differs")


def controller_authority(packet):
    """Actual release-objective instruction + separate current finite case plan."""
    config = authority(packet["controller_state"])
    config_document(config, packet)
    current_identity(packet["identity"])
    decision = authority(packet["owner_decision"])
    closed(decision, "schema approved work_key purpose authorization_reference prospective_plan identity registration inputs creation_cell restore_cell max_model_starts retries roles", "current controller owner decision")
    require(decision["schema"] == PREFIX + "owner-decision.v1" and decision["approved"] is True
            and decision["work_key"] == "robertelee78/hf2q:ADR-063:C2"
            and decision["purpose"] == "production-mixed-state-composition"
            and decision["max_model_starts"] == 2 and decision["retries"] == 0
            and decision["roles"] == ["footprint-calibration", "matched-cap"],
            "no genuine current finite controller-state authority")
    integer(decision["max_model_starts"], "current finite model-start reservation", 2, 2)
    integer(decision["retries"], "current finite retry reservation", 0, 0)
    instruction = file_bytes(decision["authorization_reference"])
    require(instruction.strip(), "actual retained operator release-objective instruction absent")
    plan = authority(decision["prospective_plan"])
    closed(plan, "schema source_commit identity test_binary production_binary source_manifest registration inputs creation_cell restore_cell checkpoint_prefix limits roles max_model_starts retries preserved_spent_budgets", "current prospective one-case plan")
    require(plan["schema"] == PREFIX + "one-case-plan.v1"
            and plan["source_commit"] == packet["identity"]["source_commit"]
            and plan["max_model_starts"] == 2 and plan["retries"] == 0,
            "not separately frozen current one-case/no-retry plan")
    integer(plan["max_model_starts"], "plan model-start reservation", 2, 2)
    integer(plan["retries"], "plan retry reservation", 0, 0)
    for key in ("identity", "registration", "inputs"):
        require(decision[key] == plan[key] == packet[key], "current owner/plan/outer " + key + " differs")
    for key in ("creation_cell", "restore_cell"):
        require(decision[key] == plan[key] == config[key], "current owner/plan/original " + key + " differs")
    for key in ("checkpoint_prefix", "limits"):
        require(plan[key] == config[key], "current frozen plan/controller " + key + " differs")
    roles = plan["roles"]
    require(type(roles) is list and len(roles) == 2, "exact two nonretry Native9 role reservations absent")
    ids, paths = set(), set()
    source_root = Path(authority(plan["source_manifest"])["root"])
    model_root = Path(packet["model"]).parent
    for ordinal, role in enumerate(roles):
        closed(role, "ordinal role id output prepared_path claim_path native_driver lease_name claim_controller native_outer outer_manifest_path outer_receipt_path", "one-case Native9 role")
        integer(role["ordinal"], "reserved role ordinal", 0, 1)
        require(role["ordinal"] == ordinal and role["role"] == ("footprint-calibration", "matched-cap")[ordinal]
                and type(role["id"]) is str and re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", role["id"])
                and role["id"] not in ids and role["lease_name"] == role["id"],
                "Native9 role ordinal/id/lease reused or changed")
        ids.add(role["id"])
        for key in ("output", "prepared_path", "claim_path", "outer_manifest_path", "outer_receipt_path"):
            path = Path(role[key])
            require(path.is_absolute() and str(path) == role[key] and path.resolve(strict=False) == path and str(path) not in paths,
                    "prospective role output/prepared/claim path aliases/reuses another reservation")
            paths.add(str(path))
        require(not Path(role["output"]).is_relative_to(source_root)
                and not Path(role["output"]).is_relative_to(model_root), "role output is under protected source/model root")
        for key in ("native_driver", "claim_controller", "native_outer"):
            driver = resolve(Path("/"), role[key], absolute=True)
            payload(driver, role[key]["sha256"], driver.stat().st_size)
        require(role["claim_controller"] != role["native_driver"]
                and role["native_outer"]["sha256"] == NATIVE9_SOURCES["bounded_native_outer_v4.py"],
                "claim controller/diagnostic/native outer source roles conflated")
    require(not Path(roles[0]["output"]).is_relative_to(Path(roles[1]["output"]))
            and not Path(roles[1]["output"]).is_relative_to(Path(roles[0]["output"])), "role outputs overlap")
    for key in ("native_driver", "claim_controller", "native_outer"):
        require(roles[0][key] == roles[1][key], "fixed two-role launcher source closure changed")
    preserved = plan["preserved_spent_budgets"]
    required_scopes = {"original-c23-seven-total", "original3449-append20",
                       "current332-first-append-invalid10", "original148-roster"}
    require(type(preserved) is list and len(preserved) == 4
            and {value["scope"] for value in preserved} == required_scopes, "immutable original spent-budget scopes omitted/relabelled")
    for value in preserved:
        closed(value, "scope receipt", "preserved original spent budget")
        require(file_bytes(value["receipt"]).strip(), "actual preserved original spent-budget receipt absent")
    return decision, plan


def current_authority(packet, prepared, context):
    """Add actual prepared/config/compiled-subject joins to shared pure authority."""
    decision, plan = controller_authority(packet)
    cfg = prepared["config"]
    require(plan["test_binary"] == context["test_binary"] == cfg["test_binary"]
            and plan["source_manifest"] == context["source_manifest"] == cfg["source_manifest"]
            and plan["production_binary"] == cfg["production_binary"],
            "current finite authority binds another actual compiled subject")
    return decision, plan


def preflight_launch(plan_ref, owner_ref, ordinal, prepared_ref):
    """Validate immutable metadata only; never claim/spawn/sample/load a model."""
    integer(ordinal, "requested prospective role ordinal", 0, 1)
    prepared = authority(prepared_ref)
    require(prepared["schema"] == "hf2q.private.c2-diagnostic-prepared.v1"
            and prepared["whole_C2_qualified"] is False, "not actual immutable Native9 diagnostic preparation")
    cfg = prepared["config"]
    closed(cfg, "schema name mode endpoint test_binary production_binary source_manifest build_receipt packet env allocation resource_policy observers production_predecessor previous_cleanup footprint_record root_identity operating_review retained_outputs resource_compatibility",
           "actual diagnostic configuration")
    require(cfg["schema"] == "hf2q.private.c2-diagnostic-config.v1"
            and authority(prepared["config_binding"]) == cfg, "prepared Native9 config binding changed")
    packet = authority(cfg["packet"])
    fields = "schema execution_approved mode owner_decision family identity acquisition model output port server_argv inputs registration selected_cell arm keep route expected payload_limit ready_timeout_seconds controller_state"
    closed(packet, fields + (" localization" if "localization" in packet else ""), "current fresh HTTP packet")
    require(packet["schema"] == "hf2q.c2.fresh-fixed-input-http-packet.v1"
            and packet["execution_approved"] is True and packet["owner_decision"] == owner_ref,
            "prospective prepared packet belongs to another authority")
    decision, plan = current_authority(packet, prepared, cfg)
    require(decision["prospective_plan"] == plan_ref, "requested plan differs from immutable current owner decision")
    role = plan["roles"][ordinal]
    require(role["id"] == role["lease_name"] == "c2-diagnostic-" + cfg["name"],
            "prospective role does not match the existing Native9 driver's fixed actual lease name")
    require(role["prepared_path"] == prepared_ref["path"] and role["output"] == prepared["output"]
            and Path(packet["output"]) == Path(role["output"]) / "output"
            and cfg["mode"] == role["role"], "prospective role/attempt/packet output or mode differs")
    require(Path(prepared_ref["path"]) == Path(role["output"]).parent / "prepared.json",
            "prepared file not at actual Native9 attempt reservation")
    claim_parent = Path(role["claim_path"]).parent
    output_parent = Path(role["output"]).parent
    require(Path(prepared["config_binding"]["path"]).parent == claim_parent
            and Path(cfg["packet"]["path"]).parent == claim_parent
            and Path(role["outer_manifest_path"]).is_relative_to(output_parent)
            and Path(role["outer_receipt_path"]).is_relative_to(output_parent),
            "claim/config/packet and prepared/outer metadata escape their charged parents")
    source = authority(plan["source_manifest"])
    require(source["schema"] == "hf2q.private.c2-diagnostic-source-manifest.v1"
            and source["source_commit"] == plan["source_commit"], "prospective compiled source manifest differs")
    root = Path(source["root"])
    require(root.is_absolute() and root.resolve(strict=True) == root, "prospective compiled source root aliases")
    required = {str(path) for path in (root / "src").rglob("*.rs")}
    required.update(str(root / name) for name in ("Cargo.toml", "Cargo.lock", "build.rs") if (root / name).is_file())
    require(required and required <= source["file_sha256"].keys(), "complete prospective Rust/Cargo source closure absent")
    check_sources(source["file_sha256"])
    from c2_controller_state_disk import prepared_sources_checked
    prepared_sources_checked(prepared)
    for key in ("test_binary", "production_binary"):
        path = resolve(Path("/"), plan[key], absolute=True)
        payload(path, plan[key]["sha256"], path.stat().st_size)
    require(plan["test_binary"]["sha256"] == packet["identity"]["binary_sha256"]
            and plan["production_binary"]["sha256"] != plan["test_binary"]["sha256"], "production and TEST IMAGE identities conflated")
    build = authority(cfg["build_receipt"])
    require(build["schema"] == "hf2q.private.c2-diagnostic-build.v1" and build["kind"] == "cfg(test)-libtest"
            and build["binary"] == plan["test_binary"] and build["source_manifest"] == plan["source_manifest"]
            and build["source_commit"] == plan["source_commit"]
            and prepared["plan"]["test"] in build["exact_tests"]
            and prepared["plan"]["packet_env"] == "HF2Q_C2_FRESH_HTTP_PACKET" and prepared["plan"]["kind"] == "fresh-http",
            "actual prospective Native9 libtest/source/endpoint identity differs")
    for key in ("native_driver", "claim_controller", "native_outer"):
        require(prepared["file_sha256"].get(role[key]["path"]) == role[key]["sha256"],
                "prospective source closure omitted " + key)
    registration, inputs = authority(plan["registration"]), authority(plan["inputs"])
    require(registration["schema"] == "hf2q.c2.fresh-fixed-input-registration.v1"
            and registration["reference_id"] == registration["capture"]["sha256"]
            and inputs["schema"] == "hf2q.c2.fresh-fixed-inputs.v1"
            and inputs["origin_inventory"]["sha256"] == ORIGINAL_INVENTORY_SHA,
            "original prospective registration/input authority differs")
    capture = authority(registration["capture"])
    require(capture["inputs"] == plan["inputs"] and capture["complete"] is True and capture["unforced"] is True
            and capture["whole_c2_pass"] is False, "not original immutable independently registered reference")
    prefix = tokens(authority(plan["checkpoint_prefix"]), "independent prospective checkpoint prefix")
    require(prefix, "independent prospective checkpoint prefix empty")
    lanes = capture.get("lanes")
    require(type(lanes) is list and len(lanes) == 4,
            "complete original four-lane reference inventory required")
    for lane, turn in (plan["creation_cell"], plan["restore_cell"]):
        entry = lanes[lane]
        require(entry["lane"] == lane and turn < len(entry["observations"]), "original prospective cell outside registration")
        observation = authority(entry["observations"][turn])
        require(observation["prepared"]["prompt"][:len(prefix)] == prefix, "prospective checkpoint prefix differs from original registered prompt")
    return plan, role, decision, prepared
