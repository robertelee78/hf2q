#!/bin/bash
# Smoke the staged release through the installer's explicit local fixture path.
# The release workflow verifies the artifact's signature and notarization first.
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "usage: $0 STANDALONE_STAGE EXPECTED_VERSION" >&2
  exit 2
fi
standalone_stage=$(cd "$1" && pwd -P)
expected_version=$2
binary="$standalone_stage/hf2q-aarch64-apple-darwin"
test -s "$standalone_stage/install.sh"
test -s "$binary"
test -x "$binary"
expected_sha256=$(shasum -a 256 "$binary" | awk '{print $1}')

proof_home=$(mktemp -d "${TMPDIR:-/tmp}/hf2q-standalone-install-home.XXXXXX")
trap 'rm -rf "$proof_home"' EXIT
trap 'exit 1' HUP INT TERM
proof_home=$(cd "$proof_home" && pwd -P)
proof_install="$proof_home/.local/bin"
mkdir "$proof_home/tmp"

# Drop caller HOME/XDG/config overrides so neither install nor startup can use
# the operator's files. Test mode changes only transport/signature handling;
# the existing installer still enforces its immutable size, hash and version.
env -i HOME="$proof_home" TMPDIR="$proof_home/tmp" PATH=/usr/bin:/bin:/usr/sbin:/sbin \
  /usr/bin/curl -q -fsSL --proto '=file' "file://$standalone_stage/install.sh" | \
  env -i HOME="$proof_home" TMPDIR="$proof_home/tmp" SHELL=/bin/bash \
    HF2Q_INSTALL_DIR="$proof_install" \
    HF2Q_RELEASE_BASE_URL="file://$standalone_stage" \
    HF2Q_INSTALL_TEST_MODE=1 PATH=/usr/bin:/bin:/usr/sbin:/sbin \
    /bin/sh >/dev/null

test "$(shasum -a 256 "$proof_install/hf2q" | awk '{print $1}')" = \
  "$expected_sha256"
installed_version=$(env -i HOME="$proof_home" TMPDIR="$proof_home/tmp" SHELL=/bin/bash \
  PATH=/usr/bin:/bin:/usr/sbin:/sbin \
  "$proof_install/hf2q" --version </dev/null)
test "$installed_version" = "hf2q $expected_version"
