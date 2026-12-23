#!/usr/bin/env python3
"""ADR-069/070 B1: verify publisher declarations, bounded catalogs or local bytes.

Default: rederive and compare the reviewed lock over HTTPS. --propose emits a
candidate for review on stdout only. --local-root hashes a complete local pack
under ROOT/REPO/REVISION instead; no mode downloads weights or executes Hub code.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import quote

from family_reference_catalog import MAX_METADATA, decode, fetch, read_header, verify_index
from verify_adr066_reference_lock import normalize_hub, require, verify_bytes, verify_local

RESEARCH = Path(__file__).resolve().parents[1] / "docs/research"
INDEX = "model.safetensors.index.json"
SOURCES = {
    "069": {
        "target": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"),
        "comparator": ("mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "b2ba2a33a33b9885ec2795ad418bcf54735499d1"),
        "radix": ("RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"),
        "inco": ("incoai/Qwen4-35B-A3B-DFlash2", "c5a9152602aa9af9165e518f1df3aa09688217fe"),
    },
    "070": {
        "target": ("thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"),
        "inco": ("incoai/Inkling-2-Mini-DFlash2", "4f9088ea66c21f2b99ed657d1941c306b03e84d2"),
    },
}
# Other proposals in the audit are NOT interchangeable with either BF16 draft.
# Only their published identities are admissible for research; never fetch an
# unlicensed weight, execute its code, or silently substitute it for a draft.
EXCLUDED = {
    "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF": ("66d7eb473e4a26ce6331e7cf78a2551b439e341a", "GGUF conversion, remapped taps and borrowed tokenizer"),
    "exa-quants/Qwen4-35B-A3B-Dflash2-MLX-8bit": ("103e29d464f29f8985235845d1b5215a9184397d", "Inco affine derivative, not BF16"),
    "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter": ("6db9639f26e5ee7fb969c811823c7275b0604511", "unlicensed custom nvfp4r"),
    "j2ipper/Qwen4-35B-A3B-MTP-draft-head": ("96aa7efe8968f681051b0d4bfde7ce96c196b651", "pre-refresh Talus overlay with a separate vocabulary"),
    "jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim": ("7c81e9cabf3740979455d99d519a5fd207d01a51", "unlicensed trimmed vocabulary"),
    "Distilledoreo/qwen4-p100-drafter-moe16": ("7e359776855b345614d1d8c9c290081cf5fce9e5", "unlicensed shortlist, target unresolved"),
}


def publisher(repo, revision):
    info = decode(fetch(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"))
    require(info["id"] == repo, f"repository mismatch: {repo}")
    files = normalize_hub(info, revision)
    for name, identity in files.items():
        require(identity.get("lfs_size", identity["size"]) == identity["size"], f"LFS extent: {name}")
    card = info.get("cardData") or {}
    return {"repo": repo, "revision": revision, "license": card.get("license"),
            "base_model": card.get("base_model"), "files": files}


def check_target(family, files, card, shards, index):
    mtp = shards.pop("mtp.safetensors", None)
    owners = verify_index(index, shards)
    visual = sum(k.startswith("model.visual.") for k in owners)
    if family == "069":
        audit = decode((RESEARCH / "adr069-reference-inventory.json").read_bytes())
        for item in audit["files"]:
            name = item["rfilename"]
            observed = files[name]
            require(observed["size"] == item["size"] and
                    observed.get("lfs_sha256") == (item["lfs"] or {}).get("sha256"),
                    f"publisher inventory differs from design: {name}")
        names = [k for k in owners if k.startswith("mtp.")]
        require(mtp is None and len(owners) == 1466 and visual == 333 and len(names) == 31 and
                {owners[k] for k in names} == {f"model-000{i}-of-00033.safetensors" for i in (31, 32, 33)}
                and b"Update (2026/12/07)" in card, "wrong Qwen4 target or revised MTP")
        before = "849378c8db0d4537b7c6731738147378729d8920"
        previous = publisher(audit["model"], before)["files"]
        changed = {k: v["lfs_sha256"] for k, v in previous.items() if k.endswith(".safetensors")
                   and files[k]["lfs_sha256"] != v["lfs_sha256"]}
        require(changed.keys() == {owners[k] for k in names}, "unexpected MTP shard delta")
        return {"indexed": len(owners), "visual": visual, "indexed_mtp": len(names),
                "publisher_mtp_update": "2026-12-07", "previous_revision": before,
                "replaced_publisher_sha256": changed}
    notice = "https://thinkingmachines.ai/model-acceptable-use-policy/"
    require(notice.encode() in card, "missing separate acceptable-use notice")
    require(len(owners) == 1244 and visual == 422 and mtp and len(mtp[1]) == 54 and
            mtp[0]["dtypes"] == {"BF16": 54} and not owners.keys() & mtp[1].keys(),
            "wrong Inkling target or separate native MTP")
    return {"indexed": len(owners), "visual": visual, "separate_mtp": len(mtp[1]),
            "acceptable_use_notice": notice}


def derive(family, key):
    repo, revision = SOURCES[family][key]
    entry = publisher(repo, revision)
    require(entry["license"] == "apache-2.0", f"license unresolved: {repo}")
    files = entry["files"]
    require(len(files) <= 128, "too many Hub members")
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"

    def inspect(name):
        try:
            return inspect_member(name)
        except OSError as error:
            raise OSError(f"{repo}/{name}: {error}") from error

    def inspect_member(name):
        identity = files[name]
        url = base + quote(name)
        if name.endswith(".safetensors"):
            require("lfs_sha256" in identity, f"missing payload digest: {name}")
            return read_header(url, identity["size"])
        require(identity["size"] <= MAX_METADATA, f"unexpected large member: {name}")
        data = fetch(url, identity["size"])
        verify_bytes(data, identity, name)
        identity["sha256"] = hashlib.sha256(data).hexdigest()
        return data if name in (INDEX, "README.md", "config.json") else None

    with ThreadPoolExecutor(max_workers=4) as pool:
        members = dict(zip(files, pool.map(inspect, files)))
    shards = {k: v for k, v in members.items() if k.endswith(".safetensors")}
    entry["headers"] = {k: v[0] for k, v in shards.items()}
    card = members["README.md"]
    config = decode(members["config.json"])
    if key == "target":
        entry["catalog"] = check_target(family, files, card, shards, decode(members[INDEX]))
    elif key == "comparator":
        # The oQ exporter reports whole file sizes; official HF indices do not.
        owners = verify_index(decode(members[INDEX]), shards, includes_headers=True)
        entry["catalog"] = {"indexed": len(owners), "index_includes_headers": True}
        require(b"2026-12-07" in card and any(k.startswith("mtp.") for k in owners),
                "comparison pack lacks revised MTP provenance")
        entry["role"] = "mixed-precision comparison only; not source-equivalent or an owned conversion"
    else:
        require(set(shards) == {"model.safetensors"} and
                shards["model.safetensors"][0]["dtypes"] == {"BF16": 81}, f"draft catalog: {repo}")
        entry["descriptor"] = config
        # Neither a benchmark commit nor inference code authenticates a training run.
        entry["training_reference"] = {"publisher_card": "README.md", "training_commit": None}
        if family == "069":
            entry["export_reference"] = config["specforge_artifact"]
        else:
            entry["runtime_reference"] = "sglang_inkling_dflash2.py"
            entry["export_reference"] = None
        entry["admission"] = "withheld: exact training target and capture compatibility unresolved"
        if key == "radix":
            entry["benchmark_only"] = {"RadixArk/Qwen4-35B-A3B-NVFP4": "7d83fac3c8f038eebf69d6373e332853fb5001a7",
                                       "sgl-project/SpecForge": "9d585d675ad21c83adb2a33b15d74dc0aba17d85"}
    return entry


def propose(family):
    lock = {"schema": "hf2q.hub-reference.v1", "provenance": "Hub and bounded headers only; no weight payload proof"}
    for key in SOURCES[family]:
        lock[key] = derive(family, key)
    if family == "069":
        lock["excluded"] = [dict(publisher(repo, rev), refusal=reason)
                            for repo, (rev, reason) in EXCLUDED.items()]
    return lock


def local(family, lock, key, root, allow_large):
    require(key in SOURCES[family], f"unknown or excluded source: {key}")
    entry = lock[key]
    repo, revision = SOURCES[family][key]
    require((entry["repo"], entry["revision"]) == (repo, revision), "wrong locked revision")
    require(entry["license"] == "apache-2.0", "unresolved license")
    path = root / repo / revision
    actual = {str(p.relative_to(path)) for p in path.rglob("*")
              if p.is_file() and p.relative_to(path).parts[0] != ".cache"}
    require(actual == entry["files"].keys(), f"local inventory mismatch: {sorted(actual ^ entry['files'].keys())}")
    receipt = verify_local(entry, path, allow_large)
    for name, identity in receipt["files"].items():
        expected = entry["files"][name]
        require(identity["sha256"] == expected.get("sha256", expected.get("lfs_sha256")),
                f"locked SHA-256 differs: {name}")
        del identity["file_identity"]  # Keep host-specific inode and timestamp data out of public receipts.
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=SOURCES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--propose", action="store_true")
    mode.add_argument("--local-root", type=Path)
    parser.add_argument("--member", default="target")
    parser.add_argument("--allow-large-payload", action="store_true")
    args = parser.parse_args()
    if not args.local_root and (args.member != "target" or args.allow_large_payload):
        parser.error("--member and --allow-large-payload require --local-root")
    if args.propose:
        result = propose(args.family)
    else:
        raw = (RESEARCH / f"adr{args.family}-hub-lock.json").read_bytes()
        lock = decode(raw)
        require(lock["schema"] == "hf2q.hub-reference.v1", "unknown lock schema")
        if args.local_root:
            result = local(args.family, lock, args.member, args.local_root, args.allow_large_payload)
        else:
            actual = propose(args.family)
            for key in actual.keys() | lock.keys():
                require(actual.get(key) == lock.get(key), f"Hub lock drift: {key}")
            result = {"proof": "publisher identities, metadata and HTTP 206 catalogs only",
                      "sources": list(SOURCES[args.family])}
        result["lock_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"reference refused: {error}", file=sys.stderr)
        sys.exit(1)
