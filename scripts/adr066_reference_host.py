#!/usr/bin/env python3
"""ADR-066 Q1 host inventory; reserved window only, never loads a model.

collect writes an ADR-030-style JSON receipt and preserves its raw capture outside
the repository. sanitize republishes an existing raw capture without hardware
probes; check validates it offline. IO is limited to a fresh 256 MiB file, ten
sequential passes and 40 MiB of random reads; Swift uses 256 MiB total memory.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import random
import re
import statistics
import subprocess
import tempfile
import time


BASE = "5f3d488895aa47d2aad3e7f31a7cdfc62182bc1a"
SOURCE = "1932fe6be7bd002c77173ef3dd3729f78ae0acbe"
SNAPSHOT = "85002f89c120efa1bfa10afc497b253d6c90bc2f"
SWIFT = r'''
import Foundation
import Metal
import Darwin
let device = MTLCreateSystemDefaultDevice()!
let n = 128 * 1024 * 1024
let source = UnsafeMutableRawPointer.allocate(byteCount: n, alignment: 4096)
let target = UnsafeMutableRawPointer.allocate(byteCount: n, alignment: 4096)
defer { source.deallocate(); target.deallocate() }
memset(source, 0x5a, n)
memset(target, 0, n)
var samples: [[String: Any]] = []
for _ in 0..<5 {
    let begin = DispatchTime.now().uptimeNanoseconds
    memcpy(target, source, n)
    let elapsed = Double(DispatchTime.now().uptimeNanoseconds - begin) / 1e9
    precondition(target.load(fromByteOffset: n - 1, as: UInt8.self) == 0x5a)
    samples.append(["seconds": elapsed, "payload_bytes": n,
                    "payload_bytes_per_second": Double(n) / elapsed,
                    "logical_read_plus_write_bytes_per_second": Double(2*n) / elapsed])
}
let metal = Bundle(path: "/System/Library/Frameworks/Metal.framework")!
let result: [String: Any] = [
    "device": ["device_name": device.name,
               "max_recommended_working_set_size": device.recommendedMaxWorkingSetSize,
               "max_buffer_length": device.maxBufferLength,
               "current_allocated_size": device.currentAllocatedSize,
               "has_unified_memory": device.hasUnifiedMemory,
               "registry_id": device.registryID],
    "metal_framework": ["bundle_identifier": metal.bundleIdentifier ?? "unknown",
                        "version": metal.infoDictionary?["CFBundleShortVersionString"] ?? "unknown",
                        "build": metal.infoDictionary?["CFBundleVersion"] ?? "unknown"],
    "memory_samples": samples]
let data = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
print(String(decoding: data, as: UTF8.self))
'''


def run(*args):
    return subprocess.run(args, check=True, capture_output=True, timeout=30).stdout


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contention():
    rows = run("/bin/ps", "-axo", "pid=,rss=,comm=").decode().splitlines()
    pattern = re.compile(r"(?:mlx-serve|hf2q|llama-server|llama-cli|ollama|LM Studio|rustc|cargo|xcodebuild)$", re.I)
    found = []
    for row in rows:
        pid, rss, command = row.strip().split(None, 2)
        if pattern.search(command):
            found.append({"pid": int(pid), "rss_kib": int(rss), "command": command})
    if found:
        raise RuntimeError(f"Contending runtime/build; reserve the host first: {found}")
    # Record all listeners as well: process-name matching alone cannot identify
    # a renamed runtime. The integration owner must approve the reserved window.
    listeners = subprocess.run(["/usr/sbin/lsof", "-nP", "-iTCP", "-sTCP:LISTEN"],
                               capture_output=True, timeout=5)
    if listeners.returncode not in (0, 1):
        raise RuntimeError(listeners.stderr.decode())
    return {"matching_processes": found, "listeners": listeners.stdout.decode().splitlines(),
            "scope": "Process-name and listener snapshot, not continuous/exhaustive runtime detection."}


def rate_sample(fd, offsets, size, kind, mode, cycle, deadline):
    begin = time.perf_counter()
    total = 0
    for offset in offsets:
        if time.monotonic() > deadline:
            raise RuntimeError("IO exceeded its 12-second safety deadline")
        block = os.pread(fd, size, offset)
        if len(block) != size:
            raise RuntimeError("Short scratch read")
        total += len(block)
    elapsed = time.perf_counter() - begin
    return {"kind": kind, "mode": mode, "cycle": cycle, "bytes": total,
            "operations": len(offsets), "block_bytes": size, "seconds": elapsed,
            "bytes_per_second": total / elapsed, "iops": len(offsets) / elapsed}


def io_probe(root):
    size = 256 * 1024 * 1024
    chunk_size = 1024 * 1024
    samples = []
    # F_NOCACHE=48 is Darwin's fcntl.h constant. It requests cache bypass;
    # neither it nor fsync proves a cold device/controller cache.
    with tempfile.TemporaryDirectory(prefix="hf2q-q1-", dir=root) as temporary:
        path = Path(temporary) / "scratch.bin"
        with path.open("xb", buffering=0) as stream:
            fcntl.fcntl(stream.fileno(), 48, 1)
            for _ in range(size // chunk_size):
                block = os.urandom(chunk_size)
                if stream.write(block) != len(block):
                    raise RuntimeError("Short scratch write")
            os.fsync(stream.fileno())
        deadline = time.monotonic() + 12
        rng = random.Random(6601)
        offsets = [rng.randrange(size // 4096) * 4096 for _ in range(1024)]
        for mode in ("F_NOCACHE_requested", "buffered"):
            with path.open("rb", buffering=0) as stream:
                if mode == "F_NOCACHE_requested":
                    fcntl.fcntl(stream.fileno(), 48, 1)
                for cycle in range(5):
                    samples.append(rate_sample(stream.fileno(), range(0, size, chunk_size),
                                               chunk_size, "sequential_read", mode, cycle, deadline))
                    samples.append(rate_sample(stream.fileno(), offsets, 4096,
                                               "random_read", mode, cycle, deadline))
    return samples


def sanitize(receipt, raw_digest):
    """Publish logical identities while retaining the exact raw-capture binding."""
    identity = receipt["identity"]
    identity["collection_script_sha256"] = identity.pop("script_sha256")
    identity["reproducer_script_sha256"] = sha256(Path(__file__))
    identity.pop("mlx_serve_source_path")
    identity["mlx_serve_source_repository"] = "https://github.com/ddalcu/mlx-serve"
    identity["binary_basename"] = Path(identity.pop("binary_path")).name
    identity.pop("binary_resolved_path")
    match = re.fullmatch(r"UUID: ([0-9A-Fa-f-]{36}) \(([^)]+)\) .+", identity["binary_macho_uuid"])
    if match is None:
        raise ValueError("Expected one Mach-O UUID and architecture")
    identity["binary_macho_uuid"], identity["binary_architecture"] = match.groups()
    identity.pop("pack_path")
    identity["pack_repository"] = receipt["target"]
    identity["pack_identity_status"] = "Metadata hashes and file sizes only; payload verification belongs to B2."
    receipt["device"].pop("registry_id")
    receipt["host"]["metal_compiler"] = "\n".join(
        line for line in receipt["host"]["metal_compiler"].splitlines()
        if not line.startswith("InstalledDir:"))
    storage = receipt["storage"]
    for key in ("device_node", "mount_point", "physical_store", "scratch_parent"):
        storage.pop(key)
    storage["placement"] = "Model, active Engram and dedicated scratch share one internal APFS SSD."
    for key in ("contention_before", "contention_after"):
        guard = receipt["measurement"][key]
        listeners = guard.pop("listeners")
        guard["listener_commands"] = [line.split()[0] for line in listeners[1:]]
        guard["listener_count"] = len(guard["listener_commands"])
    receipt["reproduce"] = {
        "collect_template": 'python3 scripts/adr066_reference_host.py collect --reserved-window --model "$MODEL_PATH" --source "$MLX_SERVE_SOURCE" --binary "$MLX_SERVE_BINARY" --scratch-parent "$SCRATCH_PARENT" --raw-output "$RAW_RECEIPT_OUTPUT" --reserve-gib 64 --output docs/research/ADR-066-q1-m5ultra-results.json',
        "arguments": "Set the five path variables to operator-supplied paths; raw output must be outside the repository. This is a template, not a claim that the publication tool collected the historical samples.",
        "check": "python3 scripts/adr066_reference_host.py check docs/research/ADR-066-q1-m5ultra-results.json"}
    receipt["provenance"] = {
        "raw_capture_sha256": raw_digest,
        "raw_capture_location": "Retained outside the product repository by the integration owner.",
        "publication_transform": "Removed local filesystem paths, compiler InstalledDir, device registry ID and raw listener identities; retained listener commands/count and normalized UUID/architecture. Measurements, limits, versions, sizes, digests, settings status and cache limitations are unchanged.",
        "script_binding": "collection_script_sha256 identifies the actual original measuring collector; reproducer_script_sha256 identifies the current publication/reproduction tool, not the historical measuring bytes."}
    return receipt


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_no_local_paths(value):
    if isinstance(value, dict):
        for item in value.values():
            check_no_local_paths(item)
    elif isinstance(value, list):
        for item in value:
            check_no_local_paths(item)
    elif isinstance(value, str):
        require(not re.search(r"(^|[\s\"'=])/(?!/)", value), "Local absolute path in publication")
        require("InstalledDir:" not in value, "Compiler installation path in publication")


def validate(receipt):
    require(receipt["schema"] == "hf2q.adr066.reference-host.v1", "Receipt schema")
    identity = receipt["identity"]
    require(identity["hf2q_base"] == BASE, "Immutable hf2q base")
    require(identity["mlx_serve_source_head"] == SOURCE, "Reference source")
    for key in ("binary_sha256", "collection_script_sha256", "reproducer_script_sha256"):
        require(re.fullmatch(r"[0-9a-f]{64}", identity[key]) is not None, key)
    require(identity["reproducer_script_sha256"] == sha256(Path(__file__)), "Publication script digest")
    require(re.fullmatch(r"[0-9a-f]{64}", receipt["provenance"]["raw_capture_sha256"]) is not None, "Raw capture digest")
    require(re.fullmatch(r"[0-9A-Fa-f-]{36}", identity["binary_macho_uuid"]) is not None, "Mach-O UUID")
    for key in ("max_buffer_length", "max_recommended_working_set_size", "memory_size"):
        require(receipt["device"][key] > 0, key)
    require(bool(receipt["host"]["macos_build"]) and receipt["host"]["metal_framework"]["build"] != "unknown", "OS/Metal build")
    require(receipt["host"]["iogpu_wired_limit_mb"] >= 0, "Wired limit")
    storage = receipt["storage"]
    require(storage["internal"] and storage["solid_state"] and storage["filesystem"] == "apfs", "Internal APFS SSD")
    require(storage["same_device_model_engram_scratch"], "Engram placement")
    budget = storage["budget"]
    require(budget["free_after_reserve_bytes"] == max(0, budget["available_bytes"] - budget["operator_reserve_bytes"]), "Storage budget")
    memory = receipt["memory_bandwidth"]
    require(memory["advertised"]["bytes_per_second"] == 1200000000000, "Advertised bandwidth")
    require(len(memory["samples"]) == 5, "Memory sample count")
    for sample in memory["samples"]:
        require(sample["seconds"] > 0 and sample["payload_bytes"] == 128 * 1024**2, "Memory sample extent")
        require(abs(sample["payload_bytes_per_second"] * sample["seconds"] - sample["payload_bytes"]) < 0.01, "Memory rate")
    require(memory["median_payload_bytes_per_second"] == statistics.median(s["payload_bytes_per_second"] for s in memory["samples"]), "Memory median")
    require(len(receipt["samples"]) == 20, "IO sample count")
    for mode in ("F_NOCACHE_requested", "buffered"):
        for kind in ("sequential_read", "random_read"):
            group = [s for s in receipt["samples"] if (s["mode"], s["kind"]) == (mode, kind)]
            require(sorted(s["cycle"] for s in group) == list(range(5)), "IO cycles")
            for sample in group:
                require(sample["seconds"] > 0 and sample["bytes"] > 0, "IO sample extent")
                require(sample["bytes"] == sample["operations"] * sample["block_bytes"], "IO byte count")
                require(abs(sample["bytes_per_second"] * sample["seconds"] - sample["bytes"]) < 0.01, "IO rate")
                require(abs(sample["iops"] * sample["seconds"] - sample["operations"]) < 0.01, "IOPS")
            summary = receipt["summary"][mode][kind]
            require(summary["median_bytes_per_second"] == statistics.median(s["bytes_per_second"] for s in group), "IO median")
            require(summary["median_iops"] == statistics.median(s["iops"] for s in group), "IOPS median")
    require(receipt["measurement"]["scratch_cleaned"], "Scratch cleanup")
    require(receipt["qualification"]["runtime_quality_or_performance_claim"] is False, "No runtime qualification")
    check_no_local_paths(receipt)


def collect(args):
    if not args.reserved_window:
        raise RuntimeError("An integration-owner reserved window is required")
    raw_output = args.raw_output.resolve()
    if raw_output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Raw capture must remain outside the repository")
    if raw_output == args.output.resolve():
        raise ValueError("Raw and publication outputs must differ")
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    guard = contention()
    model = args.model.resolve(strict=True)
    scratch = args.scratch_parent.resolve(strict=True)
    source = args.source.resolve(strict=True)
    binary = args.binary.resolve(strict=True)
    head = run("git", "-C", str(source), "rev-parse", "HEAD").decode().strip()
    if head != SOURCE:
        raise RuntimeError("Reference source changed; B2 review required")
    config = json.loads((model / "config.json").read_text())
    tables = config["omlx_deepseek_v41"]["engram_tables"]
    engram = model / "engram"
    devices = [os.stat(path).st_dev for path in (model, engram, scratch)]
    if len(set(devices)) != 1:
        raise RuntimeError("Model, Engram and scratch must use the same filesystem")
    df = run("/bin/df", "-k", str(model)).decode().splitlines()[-1].split()
    disk = plistlib.loads(run("/usr/sbin/diskutil", "info", "-plist", df[0]))
    if not (disk["Internal"] and disk["SolidState"] and disk["FilesystemType"] == "apfs"):
        raise RuntimeError("Expected internal APFS SSD")
    nvme = json.loads(run("/usr/sbin/system_profiler", "SPNVMeDataType", "-json"))
    physical = disk["APFSPhysicalStores"][0]["APFSPhysicalStore"]
    drives = [drive for controller in nvme["SPNVMeDataType"] for drive in controller.get("_items", [])]
    drive = next(d for d in drives if physical.startswith(d["bsd_name"] + "s"))
    with tempfile.TemporaryDirectory(prefix="hf2q-q1-swift-", dir=scratch) as temporary:
        swift = Path(temporary) / "device.swift"
        swift.write_text(SWIFT)
        environment = dict(os.environ, CLANG_MODULE_CACHE_PATH=str(Path(temporary) / "cache"))
        result = subprocess.run(["/usr/bin/xcrun", "swift", str(swift)], check=True,
                                capture_output=True, env=environment, timeout=30)
        probe = json.loads(result.stdout)
    samples = io_probe(scratch)
    completed = datetime.datetime.now(datetime.timezone.utc).isoformat()
    root_files = list(model.glob("*.safetensors"))
    engram_files = list(engram.glob("*.safetensors"))
    all_files = [p for p in model.rglob("*") if p.is_file()]
    available = os.statvfs(model).f_bavail * os.statvfs(model).f_frsize
    reserve = args.reserve_gib * 1024**3
    memory_samples = probe.pop("memory_samples")
    device = probe.pop("device")
    device["memory_size"] = int(run("/usr/sbin/sysctl", "-n", "hw.memsize"))
    summary = {}
    for mode in ("F_NOCACHE_requested", "buffered"):
        summary[mode] = {}
        for kind in ("sequential_read", "random_read"):
            group = [s for s in samples if s["mode"] == mode and s["kind"] == kind]
            summary[mode][kind] = {"median_bytes_per_second": statistics.median(s["bytes_per_second"] for s in group),
                                   "median_iops": statistics.median(s["iops"] for s in group)}
    receipt = {
        "schema": "hf2q.adr066.reference-host.v1", "spec": "ADR-066 Q1 reference-capable M5 Ultra host",
        "target": "ddalcu/DeepSeek-V4.1-Flash-1017-MLX-Serve-Lossless", "draft": "included pack MTP; not loaded",
        "cycles": 5, "cool_down_sec": 0, "max_tokens": 0, "block_size": None, "prompts": [],
        "device": device,
        "host": {"macos_version": run("/usr/bin/sw_vers", "-productVersion").decode().strip(),
                 "macos_build": run("/usr/bin/sw_vers", "-buildVersion").decode().strip(),
                 "metal_support": json.loads(run("/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"))["SPDisplaysDataType"],
                 "metal_framework": probe["metal_framework"],
                 "metal_compiler": run("/usr/bin/xcrun", "metal", "--version").decode().strip(),
                 "swift_compiler": run("/usr/bin/xcrun", "swift", "--version").decode().strip(),
                 "iogpu_wired_limit_mb": int(run("/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb")),
                 "wired_limit_note": "Observed 0, not changed; record Metal's effective recommendation separately, not as a zero-byte budget."},
        "identity": {"hf2q_base": BASE, "adr_approval": "c8a5fc8f9cf1479ed62f5f4c0bd987e13c86242a",
                     "script_sha256": sha256(Path(__file__)), "mlx_serve_source_path": str(source),
                     "mlx_serve_source_head": head,
                     "mlx_serve_tracked_changes": run("git", "-C", str(source), "status", "--porcelain=v1", "--untracked-files=no").decode(),
                     "binary_path": str(args.binary), "binary_resolved_path": str(binary),
                     "binary_bytes": binary.stat().st_size, "binary_sha256": sha256(binary),
                     "binary_macho_uuid": run("/usr/bin/dwarfdump", "--uuid", str(binary)).decode().strip(),
                     "binary_binding": "Installed executable identity only; not proof it was built from this source HEAD. Not launched.",
                     "pack_snapshot_reference": SNAPSHOT, "pack_path": str(model),
                     "pack_identity_status": "Path, metadata hashes and file sizes only; payload verification belongs to B2.",
                     "config_sha256": sha256(model / "config.json"),
                     "index_sha256": sha256(model / "model.safetensors.index.json"),
                     "runtime_settings": None,
                     "runtime_settings_status": "No runtime resident or launched; effective serving settings are unobserved, not inferred from defaults. B2/B6 bind them for model qualification.",
                     "mlx_native_version": "not applicable to this Python/Swift host probe; no hf2q runtime loaded"},
        "storage": {"filesystem": disk["FilesystemType"], "device_node": disk["DeviceNode"],
                    "mount_point": disk["MountPoint"], "physical_store": physical,
                    "internal": disk["Internal"], "solid_state": disk["SolidState"],
                    "ssd_model": drive["device_model"], "ssd_capacity_bytes": drive["size_in_bytes"],
                    "apfs_container_capacity_bytes": disk["APFSContainerSize"],
                    "apfs_container_free_bytes": disk["APFSContainerFree"],
                    "same_device_model_engram_scratch": len(set(devices)) == 1,
                    "scratch_parent": str(scratch), "engram_tables_metadata": tables,
                    "root_weight_files": len(root_files), "root_weight_bytes": sum(p.stat().st_size for p in root_files),
                    "engram_source_files": len(engram_files), "engram_source_bytes": sum(p.stat().st_size for p in engram_files),
                    "pack_logical_bytes": sum(p.stat().st_size for p in all_files),
                    "pack_size_note": "Logical file sizes, not allocated APFS extents or payload hashes; includes retained download metadata.",
                    "budget": {"available_bytes": available, "operator_reserve_bytes": reserve,
                               "free_after_reserve_bytes": max(0, available - reserve),
                               "reserve_policy": "Explicit inventory planning reserve, not a model admission requirement.",
                               "additional_artifact_allocation_bytes": 0,
                               "allocation_note": "Existing reference pack already staged; no new conversion artifact allocated by Q1. Free headroom is not a promise that all future conversions fit.",
                               "scratch_peak_file_bytes": 256 * 1024**2,
                               "purchase_requirement": "No 8 TB capacity prerequisite."}},
        "memory_bandwidth": {"advertised": {"bytes_per_second": 1200000000000, "display": "1.2 TB/s (decimal)",
                                 "source": "https://www.apple.com/mac-studio/specs/", "accessed_utc": started,
                                 "scope": "Manufacturer M5 Ultra 36-CPU/80-GPU specification, not a measurement."},
                             "method": "Single CPU-thread libc memcpy, 128 MiB source + 128 MiB destination, initialized before timing, five passes, no warm-up excluded.",
                             "samples": memory_samples,
                             "median_payload_bytes_per_second": statistics.median(s["payload_bytes_per_second"] for s in memory_samples),
                             "physical_dram_bandwidth_bytes_per_second": None,
                             "limitations": "Bounded copy throughput includes CPU/libc/cache effects; logical read+write traffic is not measured DRAM bus traffic. No peak/unified-GPU bandwidth qualification."},
        "measurement": {"started_utc": started, "microbenchmarks_completed_utc": completed,
                        "contention_before": guard, "contention_after": contention(),
                        "scratch_file_bytes": 256 * 1024**2, "random_seed": 6601,
                        "random_operations_per_sample": 1024, "random_block_bytes": 4096,
                        "sequential_block_bytes": 1024**2, "io_read_deadline_seconds": 12,
                        "scratch_cleaned": True,
                        "cache_behavior": "Fresh non-sparse random-data file, writer requests F_NOCACHE, fsync before reads. Five sequential/random interleaved cycles with F_NOCACHE requested, then five buffered cycles. No global purge, cache eviction, device counters or cold-SSD proof. Repeated 256 MiB file fits host RAM; buffered samples can be cache-served; F_NOCACHE is a request, not evidence all reads reached physical media.",
                        "limitations": "QD1 synchronous Python pread; syscall/allocation/loop overhead included. Small random requests do not model Engram row batching or 100 GB-class table behavior. Single short window, no thermal or steady-state SSD qualification."},
        "samples": samples, "summary": summary,
        "qualification": {"inventory_status": "observed", "runtime_quality_or_performance_claim": False,
                          "physical_uncached_ssd_bandwidth_established": False,
                          "independent_verdict": "not yet recorded; integration owner arranges independent review",
                          "unresolved_evidence": ["B2 fresh per-member payload hashes and executable-to-source binding", "B2/B6 effective running serving settings", "Cold physical SSD and peak DRAM rates are not established by these bounded probes"]},
        "reproduce": {}}
    with raw_output.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    receipt = sanitize(receipt, sha256(raw_output))
    validate(receipt)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Wrote {args.output}; scratch cleaned; microbenchmark window ended {completed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Offline receipt structure/units validation")
    check.add_argument("receipt", type=Path)
    publication = commands.add_parser("sanitize", help="Offline publication of a retained original capture; no hardware probes")
    publication.add_argument("--raw", required=True, type=Path)
    publication.add_argument("--output", required=True, type=Path)
    inventory = commands.add_parser("collect", help="Reserved host window only")
    inventory.add_argument("--reserved-window", action="store_true")
    for name in ("model", "source", "binary", "scratch-parent", "output"):
        inventory.add_argument("--" + name, required=True, type=Path)
    inventory.add_argument("--raw-output", required=True, type=Path)
    inventory.add_argument("--reserve-gib", type=int, required=True)
    args = parser.parse_args()
    if args.command == "check":
        validate(json.loads(args.receipt.read_text()))
        print("Receipt structure/units checked; not an independent hardware/runtime verdict")
    elif args.command == "sanitize":
        if args.raw.resolve() == args.output.resolve():
            parser.error("Raw and publication outputs must differ")
        receipt = sanitize(json.loads(args.raw.read_text()), sha256(args.raw))
        validate(receipt)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n")
        print("Published sanitized original capture; no hardware measurements rerun")
    else:
        if args.reserve_gib < 0:
            parser.error("--reserve-gib must be nonnegative")
        collect(args)


if __name__ == "__main__":
    main()
