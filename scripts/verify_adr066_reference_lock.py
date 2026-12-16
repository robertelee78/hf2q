#!/usr/bin/env python3
"""Developer-only ADR-066 identities; never loads weights or starts a server."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import urllib.parse
import urllib.request

DEFAULT_LOCK = Path(__file__).resolve().parents[1] / "docs/research/adr066-reference-inventory.json"
CHUNK_BYTES = 8 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def member_path(name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and name and ".." not in p.parts and "\\" not in name
            and str(p) == name, f"unsafe member: {name}")
    return p


def validate_lock(lock):
    require(lock["schema"] == "hf2q.adr066-reference-lock.v1", "unsupported lock schema")
    for section in ("hub", "sources"):
        for key, entry in lock[section].items():
            require(re.fullmatch(r"[0-9a-f]{40}", entry["revision"]), f"unpinned revision: {key}")
            require(re.fullmatch(r"[\w.-]+/[\w.-]+", entry["repo"]), f"invalid repository: {key}")
            for name, identity in entry["files"].items():
                member_path(name)
                require(isinstance(identity["size"], int) and identity["size"] >= 0,
                        f"invalid size: {name}")
                require(re.fullmatch(r"[0-9a-f]{40}", identity["git_blob_sha1"]), f"invalid blob: {name}")
                if "lfs_sha256" in identity:
                    require(re.fullmatch(r"[0-9a-f]{64}", identity["lfs_sha256"])
                            and identity["lfs_size"] == identity["size"], f"invalid LFS identity: {name}")
    old = lock["hub"]["official_previous"]["files"]
    new = lock["hub"]["official"]["files"]
    # 1214 shares the architecture and vocabulary, not weights or rendering.
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        require(name in new and new[name] == old.get(name), f"official geometry or tokenizer differs: {name}")
    shards = {name for name in new if name.endswith(".safetensors")}
    require(len(shards) == 48 and shards == {k for k in old if k.endswith(".safetensors")},
            "official shard set differs")
    for name in shards:
        require("lfs_sha256" in new[name] and new[name]["lfs_sha256"] != old[name].get("lfs_sha256"),
                f"1214 shard missing or reused from 1017: {name}")
    peer = lock["hub"]["lossless"]["files"]
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        require(name in new and peer.get(name) == new[name], f"Lossless prompt member differs: {name}")
    for index in (47, 48):
        name = f"model-{index:05}-of-00048.safetensors"
        require(name in new and peer.get(f"engram/{name}") == new[name], f"Lossless Engram differs: {name}")


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "hf2q-ADR066-reference-verifier"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def normalize_hub(info, revision):
    require(info["sha"] == revision, "Hub resolved a different revision")
    files = {}
    for item in info["siblings"]:
        name = item["rfilename"]
        member_path(name)
        require(name not in files, f"duplicate Hub member: {name}")
        value = {"size": item["size"], "git_blob_sha1": item["blobId"]}
        if "lfs" in item:
            value.update(lfs_sha256=item["lfs"]["sha256"], lfs_size=item["lfs"]["size"])
        files[name] = value
    return files


def verify_hub(entry, fetcher=fetch):
    url = f'https://huggingface.co/api/models/{entry["repo"]}/revision/{entry["revision"]}?blobs=true'
    actual = normalize_hub(json.loads(fetcher(url)), entry["revision"])
    expected = entry["files"]
    require(actual.keys() == expected.keys(),
            f'Hub membership differs: missing={sorted(expected.keys() - actual.keys())}, '
            f'extra={sorted(actual.keys() - expected.keys())}')
    for name, identity in expected.items():
        require(actual[name] == identity, f"Hub identity differs: {name}")


def verify_bytes(data, identity, name):
    require(len(data) == identity["size"], f"size differs: {name}")
    if "lfs_sha256" in identity:
        require(hashlib.sha256(data).hexdigest() == identity["lfs_sha256"], f"SHA-256 differs: {name}")
    else:
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        require(blob == identity["git_blob_sha1"], f"Git blob differs: {name}")
    if "sha256" in identity:
        require(hashlib.sha256(data).hexdigest() == identity["sha256"], f"SHA-256 differs: {name}")


def verify_geometry(lock):
    import struct
    geometry = lock["type43_geometry"]
    entry = lock["hub"][geometry["hub"]]
    url = f'https://huggingface.co/{entry["repo"]}/resolve/{entry["revision"]}/{geometry["member"]}'
    request = urllib.request.Request(url, headers={"Range": "bytes=0-191"})
    with urllib.request.urlopen(request, timeout=30) as response:
        require(response.status == 206, "geometry server ignored bounded Range request")
        require(response.headers.get("Content-Range") == f'bytes 0-191/{geometry["file_bytes"]}',
                "geometry Content-Range differs")
        header = response.read(193)
    require(header.hex() == geometry["header_hex"], "published type-43 header differs")
    name = b"per_layer_token_embd.weight"
    position = header.index(name) + len(name)
    dims, width, rows, wire_type, offset = struct.unpack_from("<IQQIQ", header, position)
    require((dims, width, rows, wire_type, offset) == (2, 256, 768022850, 43, 0),
            "published tensor geometry differs")
    require(rows * width // 32 * 33 + 192 == entry["files"][geometry["member"]]["size"],
            "MXFP8 extent differs")
    require(rows * width + 192 != geometry["file_bytes"], "upstream byte extent unexpectedly fits")


def verify_sources(entry, fetcher=fetch):
    base = f'https://api.github.com/repos/{entry["repo"]}'
    info = json.loads(fetcher(f'{base}/git/commits/{entry["revision"]}'))
    require(info["sha"] == entry["revision"] and info["tree"]["sha"] == entry["tree"],
            f'Git commit/tree differs: {entry["repo"]}')
    for name, identity in entry["files"].items():
        data = fetcher(f'https://raw.githubusercontent.com/{entry["repo"]}/{entry["revision"]}/{name}')
        verify_bytes(data, identity, name)


def verify_goldens(lock, fetcher=fetch):
    entry = lock["hub"]["official"]
    with tempfile.TemporaryDirectory(prefix="hf2q-adr066-prompts-") as tmp:
        root = Path(tmp)
        for name, content in lock["prompt_content"].items():
            data = fetcher(f'https://huggingface.co/{entry["repo"]}/resolve/{entry["revision"]}/{name}')
            verify_bytes(data, entry["files"][name], name)
            require(hashlib.sha256(data).hexdigest() == content["sha256"], f"prompt SHA-256 differs: {name}")
            path = root / member_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        # Execute only the pinned, just-verified developer prompt oracle; no inference imports.
        spec = importlib.util.spec_from_file_location("adr066_pinned_encoding", root / "encoding/encoding.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for i in range(1, 6):
            case = module.load_cases(str(root / f"encoding/tests/test_input_{i}.json"))[0]
            actual, _ = module.encode_case(case, thinking_mode="chat")
            expected = (root / f"encoding/tests/test_output_{i}.txt").read_bytes()
            require(actual.encode("utf-8") == expected, f"encoding golden {i} differs")


def file_identity(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def stream_member(root, name, identity, buffer):
    path = root / member_path(name)
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(root.resolve()), f"member escapes local root: {name}")
    with resolved.open("rb", buffering=0) as stream:
        before = os.fstat(stream.fileno())
        require(before.st_size == identity["size"], f"size differs: {name}")
        if sys.platform == "darwin":
            import fcntl
            fcntl.fcntl(stream.fileno(), 48, 1)  # F_NOCACHE: do not retain the pack in the VM cache.
        payload = hashlib.sha256()
        blob = hashlib.sha1(b"blob " + str(before.st_size).encode() + b"\0")
        view = memoryview(buffer)
        total = 0
        while count := stream.readinto(buffer):
            block = view[:count]
            payload.update(block)
            if "lfs_sha256" not in identity:
                blob.update(block)
            total += count
        after = os.fstat(stream.fileno())
    require(file_identity(before) == file_identity(after) == file_identity(path.stat()),
            f"member changed during hashing: {name}")
    require(total == identity["size"], f"short read: {name}")
    if "lfs_sha256" in identity:
        require(payload.hexdigest() == identity["lfs_sha256"], f"SHA-256 differs: {name}")
    else:
        require(blob.hexdigest() == identity["git_blob_sha1"], f"Git blob differs: {name}")
    return {"size": total, "sha256": payload.hexdigest(), "git_blob_sha1": identity["git_blob_sha1"],
            "file_identity": list(file_identity(after))}


def verify_local(entry, root, allow_large=False):
    root = Path(root)
    total = sum(i["size"] for i in entry["files"].values())
    require(allow_large or total <= 64 * 1024 * 1024,
            "large payload hashing requires a reserved host window and --allow-large-payload")
    # Check every required member before starting the expensive pass. Cache files are not pack members.
    for name in entry["files"]:
        path = root / member_path(name)
        require(path.is_file(), f"missing member: {name}")
        require(path.stat().st_size == entry["files"][name]["size"], f"size differs: {name}")
    files = {}
    buffer = bytearray(CHUNK_BYTES)
    for name, identity in entry["files"].items():
        files[name] = stream_member(root, name, identity, buffer)
        print(f"verified {name}", file=sys.stderr, flush=True)
    return {"repo": entry["repo"], "revision": entry["revision"], "files": files,
            "bytes": total, "proof": "fresh-local-payload-hashes", "chunk_bytes": CHUNK_BYTES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--hub", action="store_true", help="re-derive all pinned Hub sizes/blob/LFS identities")
    parser.add_argument("--sources", action="store_true", help="check pinned GitHub commit/tree and type tables")
    parser.add_argument("--goldens", action="store_true", help="reproduce all five pinned official prompt outputs")
    parser.add_argument("--local", type=Path, help="stream every member of a local pack, including Engram")
    parser.add_argument("--geometry", action="store_true", help="re-read only the 192-byte published type-43 header")
    parser.add_argument("--pack", default="lossless", choices=["official", "official_previous", "unsloth", "lossless"])
    parser.add_argument("--allow-large-payload", action="store_true")
    parser.add_argument("--receipt", type=Path, help="write receipt only after every requested operation passes")
    args = parser.parse_args()
    require(args.hub or args.sources or args.goldens or args.geometry or args.local, "choose a verification operation")
    require(not args.receipt or not args.receipt.exists(), "receipt already exists; use a fresh output path")
    raw = args.lock.read_bytes()
    lock = json.loads(raw)
    validate_lock(lock)
    receipt = {"schema": "hf2q.adr066-verification.v1", "lock_sha256": hashlib.sha256(raw).hexdigest(),
               "started_utc": datetime.now(timezone.utc).isoformat(), "operations": []}
    if args.hub:
        for entry in lock["hub"].values():
            verify_hub(entry)
        receipt["operations"].append("hub-metadata-only")
    if args.sources:
        for entry in lock["sources"].values():
            verify_sources(entry)
        receipt["operations"].append("source-identities")
    if args.goldens:
        verify_goldens(lock)
        receipt["operations"].append("five-encoding-goldens")
    if args.geometry:
        verify_geometry(lock)
        receipt["operations"].append("type43-header-and-extent-only")
    if args.local:
        receipt["payload"] = verify_local(lock["hub"][args.pack], args.local, args.allow_large_payload)
        receipt["operations"].append("local-payload")
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["verified"] = True
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.receipt:
        with args.receipt.open("x") as output:
            output.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        print(f"reference verification failed: {error}", file=sys.stderr)
        sys.exit(1)
