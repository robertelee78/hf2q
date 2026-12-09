#!/usr/bin/env python3
"""Compare the installed executable with the pinned official release, without running it."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tarfile

from verify_adr066_reference_lock import fetch, require

REPOSITORY = "ddalcu/mlx-serve"
TAG = "v26.12.2"
COMMIT = "c05df81c58d671a718e067b63ebba7e2d2f86f6d"
ASSET = "mlx-serve-bin-macos-arm64.tar.gz"
ASSET_SIZE = 99060437
ASSET_SHA256 = "1a51266901f533323d1167437d9bbc1c26b1b83beb55b8c3347eee6b11c01689"
BINARY_SIZE = 41488944
BINARY_SHA256 = "8d3d621fd48dface0b9bf6bf24294f6f55269eda12b53149362ad2ccc8213346"
BUFFER_SIZE = 1024 * 1024


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.count = 0

    def read(self, size=-1):
        require(size >= 0, "unbounded release read refused")
        data = self.stream.read(size)
        self.digest.update(data)
        self.count += len(data)
        require(self.count <= ASSET_SIZE, "release archive exceeds pinned size")
        return data


def hash_stream(stream):
    digest = hashlib.sha256()
    size = 0
    while data := stream.read(BUFFER_SIZE):
        size += len(data)
        digest.update(data)
    return size, digest.hexdigest()


def main():
    import urllib.request
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    require(not args.receipt.exists(), "receipt already exists")
    with args.binary.open("rb") as binary:
        require(hash_stream(binary) == (BINARY_SIZE, BINARY_SHA256), "installed executable differs")
    base = f"https://api.github.com/repos/{REPOSITORY}"
    ref = json.loads(fetch(f"{base}/git/ref/tags/{TAG}"))
    require(ref["object"] == {"sha": COMMIT, "type": "commit", "url": f"{base}/git/commits/{COMMIT}"},
            "release tag target differs")
    release = json.loads(fetch(f"{base}/releases/tags/{TAG}"))
    asset = next(a for a in release["assets"] if a["name"] == ASSET)
    require(asset["size"] == ASSET_SIZE and asset["digest"] == f"sha256:{ASSET_SHA256}",
            "published release asset identity differs")
    require(asset["browser_download_url"] == f"https://github.com/{REPOSITORY}/releases/download/{TAG}/{ASSET}",
            "unexpected release asset URL")
    found = []
    with urllib.request.urlopen(asset["browser_download_url"], timeout=60) as response:
        archive_stream = HashingReader(response)
        with tarfile.open(fileobj=archive_stream, mode="r|gz") as archive:
            for member in archive:
                if member.isfile() and Path(member.name).name == "mlx-serve":
                    with archive.extractfile(member) as stream:
                        found.append(hash_stream(stream))
        while archive_stream.read(BUFFER_SIZE):
            pass
    require(archive_stream.count == ASSET_SIZE and archive_stream.digest.hexdigest() == ASSET_SHA256,
            "downloaded release archive digest differs")
    require(found == [(BINARY_SIZE, BINARY_SHA256)], "official archive executable differs or is ambiguous")
    receipt = {"schema": "hf2q.adr066-installed-release.v1", "verified": True,
               "verified_utc": datetime.now(timezone.utc).isoformat(), "repository": REPOSITORY,
               "tag": TAG, "tag_commit": COMMIT, "release_url": release["html_url"],
               "asset": {"name": ASSET, "size": ASSET_SIZE, "sha256": ASSET_SHA256},
               "executable": {"size": BINARY_SIZE, "sha256": BINARY_SHA256},
               "proof": "installed-executable-equals-official-release-asset",
               "source_boundary": "release-tag association, not a reproducible-build or signed source attestation"}
    with args.receipt.open("x") as output:
        json.dump(receipt, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, StopIteration) as error:
        print(f"release verification failed: {error}", file=sys.stderr)
        sys.exit(1)
