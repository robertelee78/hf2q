#!/usr/bin/env python3
"""Exercise the release smoke with a tiny installer and executable fixture."""

import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("smoke_standalone_install.sh")
VERSION = "1.2.3"


class ReleaseInstallSmokeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hf2q-release-smoke-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.stage = self.root / "stage"
        self.stage.mkdir()
        self.user_home = self.root / "user-home"
        self.user_home.mkdir()
        (self.user_home / "sentinel").write_text("do not change\n")
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.binary = self.stage / "hf2q-aarch64-apple-darwin"
        self.installer = self.stage / "install.sh"
        self.events = self.stage / "events"
        self.home_record = self.stage / "installed-home"
        self.fixture()

    def fixture(self, *, install_failure=False, wrong_bytes=False, start_failure=False):
        # Like the real binary, this fixture implements the install bootstrap,
        # completions activation and --version. The installer downloads it and
        # checks its immutable size/hash/version before invoking the bootstrap.
        self.binary.unlink(missing_ok=True)
        self.binary.write_text(f"""#!/bin/sh
set -eu
case "$1" in
  --version)
    printf 'version %s\\n' "$0" >> {shlex.quote(str(self.events))}
    printf 'hf2q {VERSION}\\n'
    case "$0" in
      */hf2q) exit {23 if start_failure else 0} ;;
    esac
    ;;
  __standalone-install)
    shift
    test "$#" = 8
    test "$1" = --install-dir
    test "$3" = --candidate
    test "$5" = --size
    test "$7" = --sha256
    cp "$4" "$2/hf2q"
    chmod 0555 "$2/hf2q"
    printf 'bootstrap\\n' >> {shlex.quote(str(self.events))}
    ;;
  completions)
    test "$2" = --shell
    test "$3" = zsh
    mkdir -p "$HOME/.local/share/zsh/site-functions"
    printf 'fixture completion\\n' > "$HOME/.local/share/zsh/site-functions/_hf2q"
    printf 'completions\\n' >> {shlex.quote(str(self.events))}
    ;;
  *) exit 2 ;;
esac
""")
        self.binary.chmod(0o555)
        digest = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        size = self.binary.stat().st_size
        corrupt_install = (
            'chmod u+w "$HF2Q_INSTALL_DIR/hf2q"; '
            'printf "\\n# changed bytes\\n" >> "$HF2Q_INSTALL_DIR/hf2q"'
            if wrong_bytes else ":"
        )
        self.installer.write_text(f"""#!/bin/sh
set -eu
test "$HF2Q_INSTALL_TEST_MODE" = 1
test "$HF2Q_RELEASE_BASE_URL" = {shlex.quote(self.stage.as_uri())}
test "$HF2Q_INSTALL_DIR" = "$HOME/.local/bin"
test "$SHELL" = /bin/bash
test -z "${{XDG_CONFIG_HOME+x}}"
test -z "${{XDG_STATE_HOME+x}}"
test -z "${{HF2Q_STATE_ROOT+x}}"
test -d "$TMPDIR"
printf '%s\\n' "$HOME" > {shlex.quote(str(self.home_record))}
printf 'installer\\n' >> {shlex.quote(str(self.events))}
{'exit 17' if install_failure else ':'}
mkdir -p "$HF2Q_INSTALL_DIR"
candidate=$(mktemp "$HF2Q_INSTALL_DIR/.hf2q-download.XXXXXX")
trap 'rm -f "$candidate"' EXIT
curl -fsSL --proto '=file' "$HF2Q_RELEASE_BASE_URL/hf2q-aarch64-apple-darwin" -o "$candidate"
test "$(wc -c < "$candidate" | tr -d ' ')" = {size}
test "$(shasum -a 256 "$candidate" | awk '{{print $1}}')" = {digest}
chmod 0555 "$candidate"
test "$(HF2Q_NO_COMPLETION_INSTALL=1 "$candidate" --version)" = 'hf2q {VERSION}'
HF2Q_NO_COMPLETION_INSTALL=1 "$candidate" __standalone-install \
  --install-dir "$HF2Q_INSTALL_DIR" --candidate "$candidate" \
  --size {size} --sha256 {digest}
"$HF2Q_INSTALL_DIR/hf2q" completions --shell zsh
{corrupt_install}
""")

    def smoke(self, *, expected_version=VERSION):
        result = subprocess.run(
            ["bash", str(SCRIPT), str(self.stage), expected_version],
            env={
                **os.environ,
                "HOME": str(self.user_home),
                "TMPDIR": str(self.scratch),
                "XDG_CONFIG_HOME": str(self.user_home / "config"),
                "XDG_STATE_HOME": str(self.user_home / "state"),
                "HF2Q_STATE_ROOT": str(self.user_home / "hf2q-state"),
            },
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(list(self.scratch.iterdir()), [], "temporary HOME leaked")
        self.assertEqual(list(self.user_home.iterdir()), [self.user_home / "sentinel"])
        self.assertEqual((self.user_home / "sentinel").read_text(), "do not change\n")
        if self.home_record.exists():
            installed_home = Path(self.home_record.read_text().strip())
            self.assertNotEqual(installed_home, self.user_home)
            self.assertEqual(installed_home.parent, self.scratch.resolve())
            self.assertFalse(installed_home.exists())
        return result

    def test_installs_and_starts_once_in_isolated_home(self):
        result = self.smoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        events = self.events.read_text().splitlines()
        self.assertEqual(events[0], "installer")
        self.assertIn("/.hf2q-download.", events[1])
        self.assertEqual(events[2:4], ["bootstrap", "completions"])
        self.assertTrue(events[4].endswith("/.local/bin/hf2q"))
        self.assertEqual(len(events), 5)

    def test_missing_installer_fails_before_installation(self):
        self.installer.unlink()
        self.assertNotEqual(self.smoke().returncode, 0)
        self.assertFalse(self.events.exists())

    def test_missing_binary_fails_before_installation(self):
        self.binary.unlink()
        self.assertNotEqual(self.smoke().returncode, 0)
        self.assertFalse(self.events.exists())

    def test_installer_failure_stops_and_cleans_up(self):
        self.fixture(install_failure=True)
        self.assertNotEqual(self.smoke().returncode, 0)
        self.assertEqual(self.events.read_text().splitlines(), ["installer"])

    def test_wrong_installed_bytes_fail_before_start(self):
        self.fixture(wrong_bytes=True)
        self.assertNotEqual(self.smoke().returncode, 0)
        self.assertEqual(self.events.read_text().splitlines()[-1], "completions")

    def test_wrong_expected_version_fails(self):
        self.assertNotEqual(self.smoke(expected_version="1.2.4").returncode, 0)
        self.assertTrue(self.events.read_text().splitlines()[-1].endswith("/.local/bin/hf2q"))

    def test_start_failure_even_with_correct_version_output_fails(self):
        self.fixture(start_failure=True)
        self.assertNotEqual(self.smoke().returncode, 0)
        self.assertTrue(self.events.read_text().splitlines()[-1].endswith("/.local/bin/hf2q"))


if __name__ == "__main__":
    unittest.main()
