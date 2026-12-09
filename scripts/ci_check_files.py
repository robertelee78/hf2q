#!/usr/bin/env python3
"""Check syntax of surviving changed files, without executing repository code.

Python 3.11+ is required for tomllib. Unknown formats, fixtures, non-regular
files, files over 1 MiB, and content beyond an 8 MiB total budget are reported
as skips. Renames are treated as delete/add pairs to avoid rename-search cost.
"""

import argparse
import ast
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import tomllib


MAX_FILE_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 8 * MAX_FILE_BYTES
FIXTURE_DIRS = {"fixtures", "fixture", "testdata", "test_data", "test-fixtures"}


class CheckError(ValueError):
    """The requested local check could not be completed."""


def git(*args):
    result = subprocess.run(
        ["git", *args], input=b"", capture_output=True, timeout=30,
    )
    if result.returncode:
        raise CheckError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def resolve_commit(ref):
    if not ref or "\0" in ref:
        raise CheckError("missing or invalid commit reference")
    return git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()


def changed_files(base, head):
    head = resolve_commit(head)
    if not base or set(base) == {"0"}:
        parents = git("rev-list", "--parents", "-n", "1", head).decode().split()
        base = parents[1] if len(parents) > 1 else git("mktree").decode().strip()
    else:
        base = resolve_commit(base)
    # No rename search is needed: only the new name survives an add/delete pair.
    records = git(
        "diff", "--raw", "-z", "--no-abbrev", "--no-renames", "--no-ext-diff",
        "--no-textconv", base, head, "--",
    ).split(b"\0")
    files = []
    for index in range(0, len(records) - 1, 2):
        metadata = records[index].split()
        if metadata[4] != b"D":
            files.append((os.fsdecode(records[index + 1]), metadata[1], metadata[3]))
    return files


def is_workflow(path):
    path = PurePosixPath(path)
    return path.parent == PurePosixPath(".github/workflows") and path.suffix.lower() in {".yml", ".yaml"}


def file_kind(path):
    if is_workflow(path):
        return "workflow"
    return {".py": "Python", ".json": "JSON", ".toml": "TOML",
            ".sh": "shell", ".bash": "shell"}.get(PurePosixPath(path).suffix.lower())


def shell_interpreter(path, content):
    first = content[:4096].split(b"\n", 1)[0].decode("utf-8", errors="replace")
    if not first.startswith("#!"):
        return "bash" if PurePosixPath(path).suffix.lower() == ".bash" else "sh"
    words = shlex.split(first[2:])
    if words and PurePosixPath(words[0]).name == "env":
        words = words[1:]
        if words and words[0] == "-S":
            words = words[1:]
    name = PurePosixPath(words[0]).name if words else ""
    return name if name in {"sh", "bash"} else None


def validate(path, kind, content):
    if kind == "Python":
        ast.parse(content, filename=path)
    elif kind == "JSON":
        json.loads(content)
    elif kind == "TOML":
        tomllib.loads(content.decode("utf-8"))
    elif kind == "shell":
        interpreter = shell_interpreter(path, content)
        if interpreter is None:
            return "unsupported shell interpreter (only bash/sh are checked)"
        executable = shutil.which(interpreter)
        if not executable:
            raise CheckError(f"required {interpreter} validator not found on PATH")
        env = {key: value for key, value in os.environ.items() if key not in {"BASH_ENV", "ENV"}}
        args = [executable]
        if interpreter == "bash":
            args.extend(["--noprofile", "--norc"])
        result = subprocess.run(
            [*args, "-n", "-s"], input=content, capture_output=True, env=env, timeout=15,
        )
        if result.returncode:
            raise CheckError(result.stderr.decode(errors="replace").strip() or "shell syntax check failed")
    elif kind == "workflow":
        executable = shutil.which("actionlint")
        if not executable:
            raise CheckError("required actionlint validator not found on PATH")
        # Keep the real workflow path so actionlint discovers repository config
        # and local reusable workflows, while parsing the committed blob on stdin.
        result = subprocess.run(
            [executable, "-shellcheck=", "-pyflakes=", "-stdin-filename", path, "-"],
            input=content, capture_output=True, timeout=15,
        )
        if result.returncode:
            diagnostic = (result.stdout + result.stderr).decode(errors="replace").strip()
            raise CheckError(diagnostic or "actionlint failed")
    return None


def check_files(files):
    checked = skipped = failed = total_bytes = 0
    for path, mode, oid in files:
        kind = file_kind(path)
        reason = None
        if set(PurePosixPath(path).parts[:-1]) & FIXTURE_DIRS:
            reason = "fixture/testdata input"
        elif mode not in {b"100644", b"100755"}:
            reason = "not a regular file"
        elif kind is None:
            reason = "unhandled format (no product tests/builds)"
        if reason:
            print(f"SKIP {path!r}: {reason}")
            skipped += 1
            continue
        try:
            if kind == "workflow" and not shutil.which("actionlint"):
                raise CheckError("required actionlint validator not found on PATH")
            size = int(git("cat-file", "-s", oid.decode()))
            if size > MAX_FILE_BYTES:
                reason = f"{size} bytes exceeds {MAX_FILE_BYTES}-byte file budget"
            elif total_bytes + size > MAX_TOTAL_BYTES:
                reason = f"{MAX_TOTAL_BYTES}-byte total content budget exhausted"
            if reason is None:
                total_bytes += size
                content = git("cat-file", "blob", oid.decode())
                reason = validate(path, kind, content)
            if reason:
                skipped += 1
                print(f"SKIP {path!r}: {reason}")
            else:
                checked += 1
                print(f"OK {path!r}: {kind} syntax")
        except (CheckError, SyntaxError, ValueError, UnicodeError, RecursionError,
                OSError, subprocess.TimeoutExpired) as error:
            failed += 1
            print(f"ERROR {path!r}: {error}", file=sys.stderr)
    print(f"Checked {checked + failed} changed files; {skipped} skipped; {failed} failed.")
    if checked + failed == 0:
        print("Zero applicable checks; no product tests or builds run.")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--plan", action="store_true", help="emit workflow requirement only; do not validate files")
    parser.add_argument("--github-output", type=Path, help="append the plan to this GitHub output file")
    args = parser.parse_args()
    if args.github_output and not args.plan:
        parser.error("--github-output requires --plan")
    try:
        files = changed_files(args.base, args.head)
        if args.plan:
            workflows = any(is_workflow(path) and mode in {b"100644", b"100755"}
                            for path, mode, _ in files)
            output = f"workflows={str(workflows).lower()}\n"
            if args.github_output:
                with args.github_output.open("a", encoding="utf-8") as target:
                    target.write(output)
            print(output, end="")
            return 0
        return check_files(files)
    except (CheckError, OSError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
