#!/usr/bin/env bash
# Optional local hosted-safe regression selection; never a CI or release gate.
set -euo pipefail

# Stable libtest reports success even when a filter selects nothing. Check execution,
# not a brittle inventory of names. pipefail preserves Cargo and harness failures.
run_tests() {
  local output
  output=$(mktemp)
  if ! cargo test --locked --all-features "$@" | tee "$output"; then
    rm -f "$output"
    return 1
  fi
  if ! awk '/^test result: ok\. [0-9]+ passed;/ { passed += $4; suites++ }
    END { exit !(suites > 0 && passed > 0) }' "$output"; then
    echo "hosted tests: no tests executed: $*" >&2
    rm -f "$output"
    return 1
  fi
  rm -f "$output"
}

run_tests --lib
# Distribution tests mutate process-wide state. Serializing all selected targets
# keeps that requirement explicit without another runner or target inventory.
for target in build_script_contract completions convert_integration distribution_cli frictionless_cli lcp_registry_unit; do
  run_tests --test "$target" -- --test-threads=1
done

# libtest treats positional filters as OR, running an overlapping match only once.
# One serial invocation also isolates setup, environment and integrity fixtures.
# The trailing skip list preserves the existing DeepSeek Metal exclusions.
run_tests --bin hf2q -- --test-threads=1 \
  operator_ui::tests:: \
  startup_progress \
  anchor_c1 \
  serve::api::handlers::capacity_fixture_source_tests:: \
  serve::api::handlers::qwen36_largest_prompt_tests:: \
  serve::api::handlers::qwen38_largest_prompt_tests:: \
  serve::api::handlers::tool_result_capacity_tokens_tests::controls:: \
  chat::startup_ui::tests:: \
  convert::orchestrator::tests:: \
  distribution::standalone:: \
  distribution::purge_tests::cache_purge_removes_only_models_and_resets_manifest \
  setup:: \
  tests::convert_quant_suffix_flag_config_and_conflict_are_deterministic \
  tests::invalid_operator_config_fails_before_convert_source_or_serve_bind \
  tests::concurrent_remote_convert_waiter_reuses_winner_without_entering_conversion \
  tests::conversion_noop_receipt_reads_are_bounded_nofollow_snapshots \
  tests::automatic_pair_lock_plan_defers_extension_validation_until_multimodal_detection \
  tests::extensionless_conditional_pair_conflict_checks_text_without_inventing_a_projector \
  chat::endpoint::tests::retained_listener_rejects_ready_mismatch_and_prevents_exit_rebind \
  serve::tests::chat_lifeline_transport_accepts_only_unix_sockets \
  core::bounded_file::tests::bounded_authority_reads_reject_symlink_fifo_oversize_and_mutation \
  core::bounded_file::tests::retained_sha256_rewinds_after_a_shared_descriptor_read \
  core::bounded_file::tests::direct_operator_file_symlink_retains_target_and_detects_retargeting \
  core::bounded_file::tests::descriptor_identity_path_cannot_be_redirected_to_a_hardlink_namespace_by_swap_restore \
  serve::api::engine::tests::retained_no_general_name_uses_logical_id_for_tool_registration \
  serve::multi_model::tests::retained_activation_path_loads_bytes_but_publishes_operator_path \
  serve::multi_model::tests::retained_activation_size_drives_budget_when_public_symlink_is_swapped_and_restored \
  serve::cache::tests::concurrent_cross_quant_touches_merge_stale_snapshots_under_manifest_lock \
  progress::hub_download_progress_tests::mixed_hub_progress_never_regresses_or_double_counts \
  xet_transfer_policy_tests:: \
  serve::managed_artifacts::inventory::inventory_output_tests::hub_cache_queued_directory_replacement_cannot_escape_snapshot \
  serve::managed_artifacts::inventory::inventory_output_tests::direct_model_directory_symlink_is_a_bounded_scan_root \
  serve::managed_artifacts::inventory::inventory_output_tests::direct_file_symlink_is_discovered_without_traversing_a_linked_tree \
  serve::managed_artifacts::inventory::inventory_output_tests::inventory_classifies_projector_companions_as_non_models \
  serve::managed_artifacts::inventory::inventory_output_tests::inventory_fields_escape_row_and_terminal_control_characters \
  serve::managed_artifacts::inventory::inventory_output_tests::retained_direct_model_symlink_root_cannot_be_retargeted_into_another_tree \
  serve::managed_artifacts::inventory::inventory_output_tests::hub_cache_snapshot_retarget_after_parse_is_not_listed \
  serve::managed_artifacts::inventory::inventory_output_tests::hub_cache_model_ancestor_replacement_cannot_redirect_snapshot_authority \
  core::paired_artifact::tests::conversion_operation_locks_serialize_a_shared_explicit_projector \
  serve::tests::serve_config_defaults_are_used_and_cli_overrides_them \
  serve::tests::configured_lan_requires_runtime_auth \
  serve::tests::direct_health_probe_uses_loopback_for_unspecified_bind_addresses \
  serve::operator_settings::tests::cli_planning_values_override_setup_config \
  serve::operator_settings::tests::max_slots_is_not_silently_ignored_by_fifo \
  input::hf_reference_tests:: \
  input::hf_download_plan_tests:: \
  model_spec::tests:: \
  inference::gguf_contract::tests:: \
  inference::models::gemma4::admission_tests:: \
  inference::models::gemma4::native_matrix::tests::admitted_embedding_types_are_exact_native_intersection \
  inference::models::gemma4::native_matrix::tests::unsupported_and_malformed_embeddings_fail_before_loading \
  inference::models::gemma4::native_matrix::tests::projections_admit_every_native_dense_codec_without_transforming_it \
  inference::models::gemma4::native_matrix::tests::expert_stacks_admit_native_scalar_and_block_codecs \
  inference::models::gemma4::native_matrix::tests::tied_resolution_reuses_the_embedding_object \
  inference::models::qwen35::tensor_admission::tests:: \
  cli::tests::frictionless_ \
  serve::managed_artifacts::tests:: \
  chat::local::tests:: \
  input::hf_download::tests:: \
  input::hf_download::gguf_probe::tests:: \
  serve::auto_pipeline::tests:: \
  convert::cli_driver::paired_transaction::tests:: \
  convert::cli_driver::tests::temporary_conversion_creates_a_fresh_managed_revision_parent \
  models::vit::gguf_emit::tests::planned_mmproj_bytes_match_real_nonempty_aligned_output \
  inference::models::qwen35::source_precision::operator::tests::embedded_qwen38_source_manifest_projects_exact_offline_inventory \
  input::integrity::tests:: \
  convert::cli_driver::tests::deepseek_tiny_official_layout_converts_to_q2_k_s_end_to_end \
  convert::receipt::tests:: \
  tests::convert_source_classifier \
  qwen38 \
  route_host \
  qwen_thinking_budget \
  gqa_q2_policy::tests \
  loaded_registration_overrides \
  serve::operator_ui::tests:: \
  qwen35_serving_tokenizer_is_sidecar_free_and_detects_vision_markers \
  vision_projector_binding \
  model_advertisement_contract_ \
  qwen35_startup_warmup_primes_gpu_for_serial_and_slot_aware \
  qwen35_bounded_prefill_watchdog_tests \
  prompt_cache_ \
  agentic_grammar_contract_ \
  gemma4_bounded_prefill_tests \
  slotaware_fail_stop_tests \
  engine_supervisor::tests \
  public_watchdog_fixture_bytes_are_stable_without_a_model \
  public_watchdog_fixture_consumers_share_the_canonical_digests \
  readiness_guard_tests \
  deepseek4 \
  tool_strict \
  deepseek_dsml_boundary_tests \
  registry::dsml_string::tests \
  gcd_policy::tests \
  gcd_schema_tests \
  gcd_schema_locked_requires_gcd_schema_on_serve_and_chat \
  measurement::tests \
  prefix_post_oracle_tests::prefix_acceptance \
  deepseek_prefix_post_oracle_tests \
  serve::memory_ledger \
  inference::glp::discovery::tests \
  inference::glp::compatibility::tests \
  inference::glp::source_identity::tests \
  calibrate::export_tests \
  inference::glp::reader::tests \
  inference::graft::reader::tests \
  inference::graft::compatibility::tests \
  inference::graft::bind::tests \
  glp_cache_identity_tests \
  --skip attention_forward_tests \
  --skip allocator_materializes_the_plan_as_zeroed_bf16_buffers \
  --skip cache_steps_publish_only_complete_groups_and_commit_transactionally \
  --skip partial_token_poison_requires_reset_before_replay \
  --skip start_zero_prefill_span_counts_complete_groups_and_publishes_once \
  --skip ffn_forward_tests \
  --skip raw_matmul_accepts_quality_sensitive_f32_weights \
  --skip embedding_forward_rejects_empty_input \
  --skip q2_k_embeddings_expand_to_four_identical_hc_streams \
  --skip native_model_load_keeps_weights_and_cache_on_one_device \
  --skip native_output_head_produces_finite_vocab_logits_and_rejects_shape_drift \
  --skip loader_preserves_raw_blocks_and_expands_only_elementwise_state \
  --skip loader_rejects_catalog_and_i32_storage_before_residency

# The integration targets above build target/debug/hf2q for the installer checks.
bash scripts/test_standalone_installer.sh
bash scripts/test_standalone_release_signing_contract.sh
