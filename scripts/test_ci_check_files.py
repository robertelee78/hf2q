#!/usr/bin/env python3
"""Exercise file checks with actual parsers and disposable Git repositories."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("ci_check_files.py")
ACTIONLINT = shutil.which("actionlint")


class ChangedFilesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hf2q-ci-files-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                        GIT_AUTHOR_NAME="CI test", GIT_AUTHOR_EMAIL="ci@example.invalid",
                        GIT_COMMITTER_NAME="CI test", GIT_COMMITTER_EMAIL="ci@example.invalid")
        self.git("init", "-q")
        self.base = self.commit()

    def git(self, *args):
        return subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", *args],
            cwd=self.root, env=self.env, text=True, capture_output=True, check=True,
        ).stdout.strip()

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    def commit(self):
        self.git("add", "--all")
        self.git("commit", "-qm", "fixture", "--allow-empty")
        return self.git("rev-parse", "HEAD")

    def only_git_path(self):
        directory = self.root / "validator-bin"
        directory.mkdir(exist_ok=True)
        (directory / "git").symlink_to(shutil.which("git"))
        return dict(self.env, PATH=str(directory))

    def check(self, code=0, *, base=None, head=None, extra=(), env=None):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--base=" + (self.base if base is None else base),
             "--head=" + (self.git("rev-parse", "HEAD") if head is None else head), *extra],
            cwd=self.root, env=self.env if env is None else env, text=True, capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result

    def test_docs_only_explicitly_reports_zero_applicable_checks(self):
        self.write("docs/prose.md", "```unclosed\n[broken](missing)\n")
        self.commit()
        result = self.check(env=self.only_git_path())
        self.assertIn("Zero applicable checks", result.stdout)
        self.assertIn("Checked 0 changed files; 1 skipped", result.stdout)

    def test_docs_rust_unknown_and_empty_changes_do_not_run_product_commands(self):
        self.write("legacy.py", "def broken(\n")
        self.base = self.commit()
        self.write("README.md", "```\n[not a link](missing)\n")
        self.write("src/lib.rs", "not valid Rust!\n")
        self.write("image.bin", "\0binary")
        self.commit()
        # Only Git is available: Cargo, shell validators, and product tests cannot run.
        env = self.only_git_path()
        result = self.check(env=env)
        self.assertIn("Zero applicable checks", result.stdout)
        self.assertIn("3 skipped", result.stdout)
        self.assertNotIn("legacy.py", result.stdout + result.stderr)
        result = self.check(base=self.git("rev-parse", "HEAD"), env=env)
        self.assertIn("Checked 0 changed files", result.stdout)

    def test_python_json_toml_and_shell_actual_syntax(self):
        cases = {
            "module.py": ("value = [1, 2]\n", "def broken(\n"),
            "config.json": ('{"value": [1, 2]}\n', '{"value": }\n'),
            "config.toml": ('[section]\nvalue = "ok"\n', '[section\nvalue = 2\n'),
            "script.sh": ("#!/bin/sh\nif true; then :; fi\n", "#!/bin/sh\nif true; then\n"),
        }
        for path, (valid, invalid) in cases.items():
            with self.subTest(path=path):
                self.base = self.git("rev-parse", "HEAD")
                self.write(path, valid)
                self.commit()
                result = self.check()
                self.assertIn("Checked 1 changed files", result.stdout)
                self.write(path, invalid)
                self.commit()
                result = self.check(1)
                self.assertIn(repr(path), result.stderr)
                self.assertIn("1 failed", result.stdout)

    def test_failures_aggregate_instead_of_stopping_after_first_file(self):
        for path, content in (("a.py", "def ("), ("b.json", "{"),
                              ("c.toml", "["), ("d.sh", "if true; then\n")):
            self.write(path, content)
        self.commit()
        result = self.check(1)
        self.assertIn("4 failed", result.stdout)
        for path in ("a.py", "b.json", "c.toml", "d.sh"):
            self.assertIn(repr(path), result.stderr)

    def test_bash_shebang_and_suffix_select_bash_without_execution(self):
        marker = self.root / "executed"
        content = f"values=(one two)\ntouch '{marker}'\n"
        self.write("bash-in-sh.sh", "#!/usr/bin/env bash\n" + content)
        self.write("bash-explicit.bash", content)
        self.write("split-env.sh", "#!/usr/bin/env -S bash -eu\n" + content)
        self.write("sh-explicit.sh", "#!/bin/sh\necho valid\n")
        startup = self.root / "startup"
        startup.write_text(f"touch '{marker}'\n", encoding="utf-8")
        self.commit()
        result = self.check(env=dict(self.env, BASH_ENV=str(startup), ENV=str(startup)))
        self.assertIn("Checked 4 changed files", result.stdout)
        self.assertFalse(marker.exists(), "syntax validation must not execute shell or startup code")

    def test_sh_shebang_requires_sh_even_when_bash_is_available(self):
        self.write("portable.sh", "#!/bin/sh\necho valid\n")
        self.commit()
        env = self.only_git_path()
        (Path(env["PATH"]) / "bash").symlink_to(shutil.which("bash"))
        result = self.check(1, env=env)
        self.assertIn("required sh validator not found on PATH", result.stderr)

    def test_unsupported_shell_is_reported_not_misparsed(self):
        self.write("other.sh", "#!/bin/zsh\nnot bash syntax\n")
        self.commit()
        result = self.check()
        self.assertIn("unsupported shell interpreter", result.stdout)
        self.assertIn("Zero applicable checks", result.stdout)

    def test_deleted_invalid_files_are_not_checked(self):
        target = self.write("deleted.py", "def broken(\n")
        self.base = self.commit()
        target.unlink()
        self.commit()
        result = self.check()
        self.assertIn("Checked 0 changed files", result.stdout)
        self.assertNotIn("deleted.py", result.stderr)

    def test_renamed_destination_is_checked_with_nul_delimited_names(self):
        old = self.write("old.py", "value = 1\n")
        self.base = self.commit()
        new = "a space\tand\nnewline.py"
        old.rename(self.root / new)
        self.commit()
        result = self.check()
        self.assertIn(f"OK {new!r}", result.stdout)
        self.assertNotIn("old.py", result.stdout)
        (self.root / new).rename(self.root / "broken.py")
        self.write("broken.py", "def broken(\n")
        self.commit()
        result = self.check(1)
        self.assertIn("'broken.py'", result.stderr)

    def test_head_content_is_checked_not_uncommitted_worktree_content(self):
        path = self.write("module.py", "value = 1\n")
        head = self.commit()
        path.write_text("def broken(\n", encoding="utf-8")
        self.check(head=head)
        self.commit()
        self.check(1)

    def test_invalid_refs_are_rejected_without_shell_interpolation(self):
        for field, ref in (("base", "missing-ref"), ("head", "missing-ref"),
                           ("base", "--help"), ("head", "HEAD;touch INJECTED")):
            with self.subTest(field=field, ref=ref):
                result = self.check(1, **{field: ref})
                self.assertIn("ERROR:", result.stderr)
        self.assertFalse((self.root / "INJECTED").exists())

    def test_initial_commit_empty_and_zero_bases_use_empty_tree(self):
        # setUp creates an empty root commit; amend it to make an actual initial file.
        self.write("initial.py", "def broken(\n")
        self.git("add", "--all")
        self.git("commit", "--amend", "-qm", "initial file")
        for base in ("", "0" * 40, "0" * 64):
            with self.subTest(base=base):
                result = self.check(1, base=base)
                self.assertIn("'initial.py'", result.stderr)

    def test_empty_and_zero_bases_use_head_parent_when_present(self):
        self.write("legacy.py", "def broken(\n")
        self.commit()
        self.write("current.json", '{"valid": true}\n')
        self.commit()
        for base in ("", "0" * 40):
            with self.subTest(base=base):
                result = self.check(base=base)
                self.assertIn("Checked 1 changed files", result.stdout)
                self.assertNotIn("legacy.py", result.stdout + result.stderr)

    def test_intentionally_invalid_fixtures_and_testdata_are_skipped(self):
        for directory in ("tests/fixtures", "scripts/testdata", "src/setup/testdata", "tests/test_data"):
            self.write(f"{directory}/broken.py", "def (\n")
        self.write("tests/real_test.py", "answer = 42\n")
        self.commit()
        result = self.check()
        self.assertIn("Checked 1 changed files; 4 skipped", result.stdout)
        self.assertEqual(result.stdout.count("fixture/testdata input"), 4)

    def test_large_assets_and_syntax_files_are_honestly_skipped(self):
        self.write("large.py", "#" + "x" * (1024 * 1024))
        self.write("large.asset", "x" * (1024 * 1024 + 1))
        self.commit()
        result = self.check()
        self.assertIn("exceeds 1048576-byte file budget", result.stdout)
        self.assertIn("unhandled format", result.stdout)
        self.assertIn("Checked 0 changed files; 2 skipped", result.stdout)

    def test_total_content_budget_is_reported_without_parsing_remaining_files(self):
        content = "#" + "x" * (1024 * 1024 - 1)
        for index in range(8):
            self.write(f"small-{index}.py", content)
        self.write("z-budget-exceeded.py", "def broken(\n")
        self.commit()
        result = self.check()
        self.assertIn("total content budget exhausted", result.stdout)
        self.assertIn("Checked 8 changed files; 1 skipped; 0 failed", result.stdout)

    def test_nonregular_paths_do_not_follow_symlink_targets(self):
        (self.root / "link.py").symlink_to("/does/not/exist")
        self.commit()
        result = self.check()
        self.assertIn("not a regular file", result.stdout)
        self.assertIn("Zero applicable checks", result.stdout)

    def test_plan_only_emits_workflows_boolean_and_appends_github_output(self):
        self.write(".github/workflows/broken.yml", "not: [valid YAML\n")
        self.write("broken.py", "def (\n")
        self.commit()
        output = self.root / "github-output"
        output.write_text("existing=value\n", encoding="utf-8")
        result = self.check(extra=("--plan", "--github-output", str(output)), env=self.only_git_path())
        self.assertEqual(result.stdout, "workflows=true\n")
        self.assertEqual(result.stderr, "")
        self.assertEqual(output.read_text(), "existing=value\nworkflows=true\n")

    def test_plan_ignores_deleted_nonworkflow_and_symlink_workflows(self):
        path = self.write(".github/workflows/deleted.yaml", "not: [valid YAML\n")
        self.base = self.commit()
        path.unlink()
        self.write("docs/workflow.yml", "not: [valid YAML\n")
        (path.parent / "link.yml").symlink_to("/does/not/exist")
        self.commit()
        result = self.check(extra=("--plan",))
        self.assertEqual(result.stdout, "workflows=false\n")

    def test_plan_detects_workflow_rename_destination(self):
        old = self.write("workflow.txt", "name: workflow\n")
        self.base = self.commit()
        (self.root / ".github/workflows").mkdir(parents=True)
        old.rename(self.root / ".github/workflows/renamed.yaml")
        self.commit()
        self.assertEqual(self.check(extra=("--plan",)).stdout, "workflows=true\n")

    def test_changed_workflow_requires_installed_actionlint(self):
        self.write(".github/workflows/check.yml", "name: check\n")
        self.commit()
        result = self.check(1, env=self.only_git_path())
        self.assertIn("required actionlint validator not found on PATH", result.stderr)
        self.assertIn(".github/workflows/check.yml", result.stderr)

    def test_missing_workflow_validator_is_not_hidden_by_size_skip(self):
        self.write(".github/workflows/large.yml", "#" * (1024 * 1024 + 1))
        self.commit()
        result = self.check(1, env=self.only_git_path())
        self.assertIn("required actionlint validator not found on PATH", result.stderr)

    @unittest.skipUnless(ACTIONLINT, "actionlint is installed separately by CI")
    def test_actual_actionlint_accepts_valid_and_rejects_invalid_workflows(self):
        workflow = """name: Check
on: push
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - run: echo hello
"""
        self.write(".github/workflows/check.yml", workflow)
        self.commit()
        self.check()
        self.write(".github/workflows/check.yml", workflow.replace("runs-on: ubuntu-latest", "runs-on: ["))
        self.commit()
        result = self.check(1)
        self.assertIn(".github/workflows/check.yml", result.stderr)

    @unittest.skipUnless(ACTIONLINT, "actionlint is installed separately by CI")
    def test_actual_actionlint_uses_repository_runner_configuration(self):
        self.write(".github/actionlint.yaml",
                   "self-hosted-runner:\n  labels:\n    - hf2q-gates\n")
        self.base = self.commit()
        self.write(".github/workflows/check.yml", """name: Check
on: push
jobs:
  hosted:
    runs-on: macos-26
    steps:
      - run: echo hello
  local:
    runs-on: [self-hosted, macOS, ARM64, hf2q-gates]
    steps:
      - run: echo hello
""")
        self.commit()
        self.check()


if __name__ == "__main__":
    unittest.main()
