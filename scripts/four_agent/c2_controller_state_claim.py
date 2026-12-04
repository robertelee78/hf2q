#!/usr/bin/env python3
"""Spend one immutable controller-state role before native/host preflight.

Closed source/authority validation does not start a process or inspect the host.
Once reserved, a claim is never removed, including on preflight or exec failure.
The independent Native9 outer supervises this process and its fixed driver.
"""

import argparse
import datetime
import json
import os
from pathlib import Path
import secrets
import sys

from c2_controller_state_authority import preflight_launch


def spend_claim(plan_ref, owner_ref, ordinal, prepared_ref):
    plan, role, owner, prepared = preflight_launch(
        plan_ref, owner_ref, ordinal, prepared_ref
    )
    if Path(role["claim_controller"]["path"]) != Path(__file__).resolve():
        raise ValueError("reserved claim controller is not this source")
    claim = {
        "schema": "hf2q.c2.controller-state-start-claim.v1",
        "plan": plan_ref,
        "owner_decision": owner_ref,
        "role": role["role"],
        "ordinal": role["ordinal"],
        "id": role["id"],
        "output": role["output"],
        "prepared": prepared_ref,
        "native_driver": role["native_driver"],
        "argv": list(sys.orig_argv),
        "claimed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "nonce": secrets.token_hex(32),
    }
    path = Path(role["claim_path"])
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(claim, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    # No cleanup or retry path may remove the spent ordinal, even if exec fails.
    # macOS launcher shims can re-exec Python with a different argv[0].
    # Refuse that mismatch before entering the native driver; never normalize it.
    with Path(role["outer_manifest_path"]).open("rb") as stream:
        manifest_raw = stream.read(4 * 1024 * 1024 + 1)
    if len(manifest_raw) > 4 * 1024 * 1024:
        raise ValueError("actual outer manifest exceeds4MiB")
    manifest = json.loads(manifest_raw)
    if (manifest["schema"] != "hf2q.private.native-owned-outer-manifest.v4"
            or manifest["units"]["outer"]["argv"] != claim["argv"]
            or manifest["runner_sha256"] != role["native_outer"]["sha256"]):
        raise ValueError("actual direct Native9 invocation differs; role remains spent")
    interpreter = str(Path(sys.orig_argv[0]).resolve(strict=True))
    # Driver imports must not mutate frozen source roots or inherit ambient imports.
    argv = [
        interpreter,
        "-E",
        "-s",
        "-B",
        role["native_driver"]["path"],
        "lease",
        "--prepared",
        role["prepared_path"],
        "--sha256",
        prepared_ref["sha256"],
        "--lease-name",
        role["lease_name"],
    ]
    os.execv(interpreter, argv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--owner-sha256", required=True)
    parser.add_argument("--ordinal", type=int, choices=(0, 1), required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--prepared-sha256", required=True)
    args = parser.parse_args()
    spend_claim(
        {"path": args.plan, "sha256": args.plan_sha256},
        {"path": args.owner, "sha256": args.owner_sha256},
        args.ordinal,
        {"path": args.prepared, "sha256": args.prepared_sha256},
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(json.dumps({"status": "Refused", "error": str(error)}), file=sys.stderr)
        raise SystemExit(2)
