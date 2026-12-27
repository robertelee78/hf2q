#!/usr/bin/env python3
"""Reads the Metal kernels embedded in an hf2q binary.

usage: check.py HF2Q [OUT.metallib]

macOS refuses a whole library when one function is in a newer Metal language
than it knows: 4.0 needs macOS 26, 4.1 needs macOS 27. A library built for a
newer macOS than the user's can also load and then fail in single kernels. Fails
when a function is newer than 4.0 or built for another macOS than 26.2, whatever
Mac built it, or when no library is found. OUT receives the library, so that
load.swift can load it.
"""
import collections
import re
import struct
import sys

NEWEST = (4, 0)
TARGET = b"26.2.0"


def libraries(data):
    at = 0
    while (at := data.find(b"MTLB", at)) >= 0:
        try:
            size, functions, length = struct.unpack("<QQQ", data[at + 16 : at + 40])
        except struct.error:
            return
        if 88 <= size <= len(data) - at and functions + length <= size:
            yield data[at : at + size], functions
            at += size
        else:
            at += 4


def languages(library, at):
    """Number of functions for each Metal language version."""
    found = collections.Counter()
    (count,) = struct.unpack("<I", library[at : at + 4])
    at += 4
    for _ in range(count):
        (size,) = struct.unpack("<I", library[at : at + 4])
        tag, end, version = at + 4, at + size, None
        while tag < end and library[tag : tag + 4] != b"ENDT":
            (length,) = struct.unpack("<H", library[tag + 4 : tag + 6])
            if library[tag : tag + 4] == b"VERS":
                version = struct.unpack("<4H", library[tag + 6 : tag + 14])[2:]
            tag += 6 + length
        if version is None:
            sys.exit("a function without a language version")
        found[version] += 1
        at = end
    return found


def main():
    data = open(sys.argv[1], "rb").read()
    found = list(libraries(data))
    if not found:
        sys.exit("no Metal library in this file")
    too_new = False
    targets = set()
    for library, at in found:
        versions = languages(library, at)
        text = ", ".join(f"{n} in Metal {a}.{b}" for (a, b), n in sorted(versions.items()))
        print(f"Metal library of {len(library)} bytes: {text}")
        built_for = set(re.findall(rb"-apple-macosx([0-9.]+)", library))
        print("  built for macOS", b", ".join(sorted(built_for)).decode() or "unknown")
        too_new |= max(versions) > NEWEST
        targets |= built_for or {b"unknown"}
    if len(sys.argv) > 2:
        with open(sys.argv[2], "wb") as out:
            out.write(max(found, key=lambda f: len(f[0]))[0])
    if too_new:
        sys.exit("newer than Metal 4.0: macOS 26 refuses this library")
    if targets != {TARGET}:
        sys.exit("not built for macOS 26.2")


if __name__ == "__main__":
    main()
