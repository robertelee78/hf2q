#!/usr/bin/env python3
"""Load both ADR-066 C8b synthetic pairs with the pinned CPU peer, without inference.

Pass the pair that the deepseek41_iq_paired_checkpoint test wrote (that test
was last present at 811d6d47) as --fixtures and the B5 receipt's peer.archive_url download as --archive.
Requires Python 3.12+, CMake, Ninja and C/C++17 compilers. No network access,
installed peer or shared build cache is needed. Only a complete pass emits JSON.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile
from uuid import UUID


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "scripts/adr066_iq_peer"
B5 = ROOT / "docs/research/adr066-peer-fixture-receipt.json"
PROFILES = {
    "deepseek41-iq3": ("iq3_xxs", "iq3_s", "q6_k"),
    "deepseek41-iq2": ("iq2_xxs", "iq2_s", "q5_k"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_peer(archive, work, jobs, *, values=False):
    receipt = json.loads(B5.read_bytes())
    peer = receipt["peer"]
    pin = (ROOT / "data/llama_cpp_pin.txt").read_text().strip()
    require(pin == peer["commit"], "peer pin and B5 receipt disagree")
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        require(digest == peer["archive_sha256"], "peer archive SHA-256 mismatch")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:gz") as tar:
            tar.extractall(work, filter="data")

    # B5 only built the codec libraries. Build the actual text and projector
    # loaders from the same source, statically linked into one hashed program.
    source = work / f"llama.cpp-{pin}"
    build = work / "build"
    flags = receipt["build"]["configuration"] + [
        "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_BUILD_MTMD=ON", "-DMTMD_VIDEO=OFF",
        f"-DLLAMA_BUILD_COMMIT={pin}",
    ]
    subprocess.run(["cmake", "-G", "Ninja", "-S", HARNESS, "-B", build,
                    f"-DPEER_SOURCE={source}", *flags], check=True, stdout=sys.stderr)
    targets = ["iq-peer-load"]
    sources = [HARNESS / "CMakeLists.txt", HARNESS / "load.cpp", Path(__file__)]
    if values:
        targets.append("iq-peer-values")
        sources.append(HARNESS / "values.cpp")
    subprocess.run(["cmake", "--build", build, "--target", *targets, "-j", str(jobs)],
                   check=True, stdout=sys.stderr)
    binary = build / "iq-peer-load"
    observed = {
        "repository": peer["repository"], "commit": pin, "tree": peer["tree"],
        "archive_sha256": digest, "configuration": flags, "binary_sha256": sha256(binary),
        "harness_sha256": {p.name: sha256(p) for p in sources},
    }
    if values:
        observed["values_binary_sha256"] = sha256(build / "iq-peer-values")
    return binary, observed


def member(directory, record, name):
    path = directory / name
    require(name == record["name"] and path.name == name and path.parent == directory
            and not path.is_symlink() and path.is_file(), f"invalid member: {name}")
    require(0 < path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"],
            f"member identity mismatch: {name}")
    return path


def load_profile(binary, root, profile, imatrix):
    descriptor = root / f"{profile}.hf2q.json"
    require(not descriptor.is_symlink() and descriptor.stat().st_size <= 64 * 1024,
            f"invalid descriptor: {descriptor}")
    document = descriptor.read_bytes()
    publication = json.loads(document)
    generation = publication["generation"]
    require(publication["kind"] == "hf2q.split-gguf.publication" and publication["schema_version"] == 1
            and str(UUID(generation)) == generation, "invalid split publication")
    leaf = descriptor.name.encode()
    key = hashlib.sha256(b"hf2q\0split-gguf-publication\0v1\0" + struct.pack("<Q", len(leaf)) + leaf)
    directory = root / ".hf2q-split-generations" / key.hexdigest() / generation
    require(directory.resolve(strict=True) == directory, "unexpected generation symlink")
    seal = publication["manifest"]
    receipt_seal = publication["conversion_receipt"]
    require(max(seal["bytes"], receipt_seal["bytes"]) <= 32 * 1024**2, "oversized manifest or receipt")
    manifest = json.loads(member(directory, seal, "manifest.hf2q.json").read_bytes())
    receipt = json.loads(member(directory, receipt_seal, "manifest.hf2q.json.receipt.json").read_bytes())
    require(manifest["kind"] == "hf2q.split-gguf.manifest" and manifest["schema_version"] == 1
            and manifest["generation"] == generation and manifest["profile"] == profile
            and receipt["quant_selector"] == profile and receipt["source"]["kind"] == "local_directory"
            and receipt["output"]["size"] == seal["bytes"] and receipt["output"]["sha256"] == seal["sha256"],
            "manifest or local conversion receipt is not bound to this profile")
    calibration = receipt["imatrix"]
    require((calibration["sha256"], calibration["bytes"]) == imatrix
            and calibration["origin_url"].startswith("fixture://"), "wrong synthetic imatrix identity or origin")

    text = manifest["text"]
    shards = text["shards"]
    companion, = manifest["companions"]
    projector = companion["file"]
    require(text["architecture"] == "deepseek41" and companion["role"] == "vision-projector"
            and companion["architecture"] == "deepseek41v"
            and text["embedding_length"] == companion["embedding_length"] == 5120,
            "expected a DeepSeek-V4.1 vision pair")
    count = len(shards)
    require(2 <= count <= 65535 and sum(s["bytes"] for s in shards) + projector["bytes"] <= 2 * 1024**3,
            "not a synthetic split fixture")
    stem = shards[0]["name"].removesuffix(f"-00001-of-{count:05}.gguf")
    identity = hashlib.sha256(b"hf2q\0split-gguf-set\0v1\0" + struct.pack("<Q", count))
    paths = []
    for i, shard in enumerate(shards):
        paths.append(member(directory, shard, f"{stem}-{i + 1:05}-of-{count:05}.gguf"))
        identity.update(struct.pack("<QQ", i, shard["bytes"]))
        identity.update(bytes.fromhex(shard["sha256"]))
    require(identity.hexdigest() == text["identity_sha256"] == companion["target_identity_sha256"],
            "projector does not target this ordered shard set")
    mmproj = member(directory, projector, "mmproj.gguf")
    for item in manifest["evidence"]:
        member(directory, item, item["name"])

    print(f"Loading {profile} ({count} shards + projector)", file=sys.stderr)
    result = subprocess.run([binary, mmproj, *paths], check=True, stdout=subprocess.PIPE)
    observed = json.loads(result.stdout)
    metadata = observed.pop("metadata")
    gate_up, down, engram = PROFILES[profile]
    require(observed["layers"] == 2 and observed["embedding_length"] == text["embedding_length"]
            and observed["projector_type"] == companion["architecture"] and observed["projector_tensors"] == 298
            and observed["projector_generation"] == generation == metadata["hf2q.pair_generation"]
            and metadata["hf2q.mmproj_sha256"] == projector["sha256"]
            and metadata["general.architecture"] == text["architecture"]
            and metadata["hf2q.quantization.profile"] == profile
            and metadata["deepseek41.engram.encoding"] == engram,
            "peer loaded the wrong pair, profile or Engram encoding")
    require(metadata["hf2q.imatrix.sha256"] == calibration["sha256"]
            and metadata["hf2q.imatrix.origin_url"] == calibration["origin_url"]
            and json.loads(metadata["hf2q.imatrix.bindings"]) == calibration["bindings"],
            "peer imatrix metadata differs from the conversion receipt")
    codecs = {name: ty.lower() for name, ty in observed.pop("types").items()}
    require(codecs.pop("per_layer_token_embd.weight") == engram, "wrong Engram tensor type")
    bindings = {b["target_tensor"]: b for b in calibration["bindings"]}
    for layer in range(observed["layers"]):
        for role, codec in (("gate", gate_up), ("up", gate_up), ("down", down)):
            name = f"blk.{layer}.ffn_{role}_exps.weight"
            binding = bindings[name]
            require(codecs.pop(name) == codec == binding["codec"].lower() and binding["n_mat"] == 2
                    and len(binding["counts"]) == 2 and min(binding["counts"]) > 0
                    and binding["disposition"] == "applied_tensor", f"wrong codec or calibration: {name}")
    require({"q8_0", "f32"} <= set(codecs.values()) <= {"q8_0", "f32", "bf16"}, "unexpected non-expert storage")
    return {
        "profile": profile, "descriptor_sha256": hashlib.sha256(document).hexdigest(),
        "manifest_sha256": seal["sha256"], "receipt_sha256": receipt_seal["sha256"],
        "source_snapshot_sha256": receipt["source"]["snapshot_sha256"], "converter": receipt["converter"],
        "text_identity_sha256": identity.hexdigest(), "shards": shards, "projector": projector,
        "gate_up": gate_up, "down": down, "engram_encoding": engram, "imatrix": calibration,
        **observed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    require(args.jobs > 0, "--jobs must be positive")
    root = args.fixtures.resolve(strict=True)
    matrix = root / "imatrix.gguf"
    require(not matrix.is_symlink() and matrix.is_file(), "missing local imatrix.gguf")
    imatrix = sha256(matrix), matrix.stat().st_size
    with tempfile.TemporaryDirectory(prefix="adr066-iq-peer-") as work:
        binary, peer = build_peer(args.archive, Path(work), args.jobs)
        pairs = [load_profile(binary, root, profile, imatrix) for profile in PROFILES]
    require(pairs[0]["source_snapshot_sha256"] == pairs[1]["source_snapshot_sha256"]
            and pairs[0]["converter"] == pairs[1]["converter"], "different sources or converters")
    print(json.dumps({"schema": "hf2q.adr066-iq-peer-load.v1", "status": "PASS",
                      "scope": "synthetic CPU weight and paired projector load only",
                      "peer": peer, "pairs": pairs}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
