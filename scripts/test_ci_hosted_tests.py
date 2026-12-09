#!/usr/bin/env python3
"""Exercise the hosted entry point against real libtest, without building hf2q."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class HostedTests(unittest.TestCase):
    def test_real_libtest_selection_and_failure_boundaries(self):
        entrypoint = Path(__file__).with_name("test_hosted_safe.sh")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "scripts"
            scripts.mkdir()
            shutil.copyfile(entrypoint, scripts / entrypoint.name)
            source = root / "fixture.rs"
            source.write_text(r'''
mod operator_ui {
    mod tests {
        #[test]
        fn startup_progress() {
            use std::io::Write;
            let mut log = std::fs::OpenOptions::new().create(true).append(true)
                .open(std::env::var("EXECUTION_LOG").unwrap()).unwrap();
            writeln!(log, "{}", std::env::var("TARGET_KIND").unwrap()).unwrap();
            assert!(std::env::var_os("FAIL_FIXTURE").is_none());
        }
    }
}
mod deepseek4 {
    macro_rules! hardware {
        ($($name:ident),*) => { $(#[test] fn $name() { panic!("Metal test executed"); })* };
    }
    hardware!(
        allocator_materializes_the_plan_as_zeroed_bf16_buffers,
        cache_steps_publish_only_complete_groups_and_commit_transactionally,
        partial_token_poison_requires_reset_before_replay,
        start_zero_prefill_span_counts_complete_groups_and_publishes_once,
        ffn_forward_tests,
        raw_matmul_accepts_quality_sensitive_f32_weights,
        embedding_forward_rejects_empty_input,
        q2_k_embeddings_expand_to_four_identical_hc_streams,
        native_model_load_keeps_weights_and_cache_on_one_device,
        native_output_head_produces_finite_vocab_logits_and_rejects_shape_drift,
        loader_preserves_raw_blocks_and_expands_only_elementwise_state,
        loader_rejects_catalog_and_i32_storage_before_residency
    );
    mod attention_forward_tests {
        #[test]
        fn requires_metal() { panic!("excluded hardware test executed"); }
    }
}
#[test]
fn unrelated_hardware() { panic!("unselected test executed"); }
''')
            subprocess.run(["rustc", "--test", str(source), "-o", str(root / "fixture")], check=True)
            cargo = root / "cargo"
            cargo.write_text('''#!/usr/bin/env bash
set -euo pipefail
[[ " $* " == *" --locked "* && " $* " == *" --all-features "* ]]
export TARGET_KIND=other
[[ " $* " != *" --bin hf2q "* ]] || export TARGET_KIND=binary
while (($#)) && [[ "$1" != -- ]]; do shift; done
if (($#)); then shift; else set -- operator_ui::tests::; fi
[[ $TARGET_KIND == binary ]] || set -- operator_ui::tests:: "$@"
if [[ ${EMPTY_FIXTURE:-} == 1 ]]; then set -- no_such_test; fi
exec "$FIXTURE" "$@"
''')
            cargo.chmod(0o755)
            for helper in ("test_standalone_installer.sh", "test_standalone_release_signing_contract.sh"):
                (scripts / helper).write_text('printf "helper\\n" >> "$HELPER_LOG"\n')
            environment = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}",
                               FIXTURE=str(root / "fixture"), EXECUTION_LOG=str(root / "executions"),
                               HELPER_LOG=str(root / "helpers"))
            result = subprocess.run(["bash", "scripts/test_hosted_safe.sh"], cwd=root,
                                    env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            # startup_progress also matches operator_ui::tests::; libtest runs it once.
            self.assertEqual((root / "executions").read_text().splitlines().count("binary"), 1)
            self.assertEqual((root / "helpers").read_text().splitlines(), ["helper", "helper"])
            for variable in ("EMPTY_FIXTURE", "FAIL_FIXTURE"):
                with self.subTest(variable=variable):
                    (root / "helpers").unlink()
                    result = subprocess.run(["bash", "scripts/test_hosted_safe.sh"], cwd=root,
                                            env=dict(environment, **{variable: "1"}),
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertFalse((root / "helpers").exists())
                    if variable == "EMPTY_FIXTURE":
                        self.assertIn("no tests executed", result.stderr)
                    else:
                        self.assertIn("FAILED", result.stdout)
                    # Restore the marker so each subtest starts with the same state.
                    (root / "helpers").touch()


if __name__ == "__main__":
    unittest.main()
