"""Metadata-only CLI negatives and focused pre-existing Rust consumer selectors."""
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from verify_qwen38_production_default import require, sha


# Include deceptive names even after genuine new-family names are admitted.
REFUSED = ('qwen3moe', 'qwen3vl', 'qwen3_vl', 'qwen3vlmoe', 'llama', 'minimax_m2',
           'bert', 'nomic-bert', 'deepseek41', 'not-qwen35moe', 'gemma4-copy',
           'deepseek4_fake', 'qwen4-not-qwen35', 'inkling2-mini-gemma4')


def cli_probes(binary, published):
    """Only rejected architectures. Do not initialize a GPU or start a server."""
    binary = str(Path(binary).resolve(strict=True))
    def string(value):
        raw = value.encode()
        return struct.pack('<Q', len(raw)) + raw

    result = {}
    with tempfile.TemporaryDirectory() as home:
        model = Path(home) / 'Qwen3.8-27B-Gemma4-DeepSeek-V4-Flash.gguf'
        for arch in REFUSED:
            body = (struct.pack('<4sIQQ', b'GGUF', 3, 0, 2) + string('general.architecture') +
                    struct.pack('<I', 8) + string(arch) + string(arch + '.context_length') +
                    struct.pack('<II', 4, 1048576))
            model.write_bytes(body)
            run = subprocess.run([binary, 'generate', '--model', str(model), '--prompt', '2+2', '--max-tokens', '1'],
                                 env={'HOME': home, 'PATH': os.defpath, 'HF_HUB_OFFLINE': '1'},
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
            expected = f'unsupported GGUF general.architecture="{arch}"'
            if arch in ('qwen3vl', 'qwen3_vl', 'qwen3vlmoe'):
                variant = 'MoE' if arch == 'qwen3vlmoe' else 'dense'
                expected = f'Qwen3-VL ({variant}, general.architecture = "{arch}")'
            elif arch == 'deepseek41' and not published:
                expected = 'deepseek41 inference graph is not qualified or admitted'
            require(run.returncode == 1 and expected.encode() in run.stderr and not run.stdout.strip(),
                    f'wrong CLI refusal {arch}: {run.returncode} {run.stderr[-500:]!r}')
            result[arch] = {'header': sha(body), 'reason': expected, 'exit': run.returncode}
    return result


# Exact filter leaves, not module names: verify that each actually ran once.
# Separate artifact gates must not silently pass by being ignored.
TESTS = {
    'dispatch': (
        'hosted_resolution_kata_unknown_architecture_is_never_approximated',
        'registration_resolves_from_the_gguf_architecture_not_the_display_name',
        'load_engine_rejects_unknown_arch_without_gemma_fallback',
        'iter227_does_not_regress_qwen35_dispatch',
        'iter227_load_engine_rejects_qwen3vlmoe_with_moe_specific_error',
        'deepseek41_ids_never_match_0731_or_leak_either_dsml_surface',
        'deepseek_direct_loader_rejects_1017_before_0731_tokenizer_and_cache',
        'deepseek_generate_distinguishes_native_0731_from_unadmitted_1017'),
    'convert': ('convert_llama3_tiny_round_trip', 'convert_unsupported_arch_errors_typed',
                'convert_qwen38_dense_tiny_round_trip', 'convert_qwen38_default_produces_projector_bound_pair',
                'convert_gemma4_real_arch_round_trip', 'convert_gemma4_default_produces_projector_bound_pair',
                'convert_q5_k_m_tiny_qwen35moe_round_trip'),
    'microscaling': ('raw_mxfp4_production_conversion_preserves_all_codes_scales_and_receipts',
                     'raw_mxfp4_reserved_scale_refusal_preserves_existing_artifact_and_proofs',
                     'engram_mxfp8_crosses_bounded_source_shards_and_preserves_extreme_scale_bytes',
                     'raw_engram_native_type43_has_264_byte_rows_final_member_and_unchanged_source_evidence',
                     'gguf_patch_preserves_extent_classified_mxfp8_in_place'),
    'gdn': ('full_delta_net_layer_gpu_matches_cpu_ref', 'gpu_state_propagation_chunked_vs_monolithic',
            'delta_net_layer_seq1_plus_seq1_eq_seq2_at_same_initial_state',
            'chunk_arena_byte_exact_parity_at_seq128', 'chunk_path_rejects_qk_l2norm_in_kernel'),
    'grammar': ('engine_token_bytes_table_matches_per_id_raw_bytes', 'byte_level_pieces_carry_raw_bytes',
                'gemma_byte_fallback_tokens_carry_raw_bytes', 'grammar_rejects_lone_continuation_byte_inside_json_string',
                'agentic_grammar_contract_cross_family_question_rejects_null_header',
                'locked_policy_rejects_caller_constraints_and_activation_modifiers_before_mutation'),
    'dflash': ('rejects_cross_family_shape_instead_of_approximating', 'cross_family_target_is_rejected',
               'parses_pinned_qwen38_contract', 'parses_nested_gemma4_speculators_contract',
               'the_kill_switch_resolves_exactly_the_route_set_of_main',
               'a_checkpoint_the_adapter_check_does_not_bind_is_not_used',
               'a_target_that_differs_in_one_shape_keeps_the_route_set_of_main',
               'auto_qualifies_a_moe_target_only_with_its_batched_verification_route',
               'configurations_dflash2_never_served_stay_unserved_without_an_error',
               'a_compatible_external_q8_target_publishes_its_partial_profile_without_leaking_routes'),
    'dflash-model': ('pinned_geometry_is_the_gate_artifacts',),
    'glp': ('original_repository_artifacts', 'legacy_site_width_and_mode_matrix',
            'same_family_and_shape_cannot_hide_revision_mismatch',
            'cache_key_partitions_effective_dose_raw_values_mode_and_visit',
            'logical_visits_do_not_broadcast_and_only_declared_physical_sharing_does',
            'locked_four_stream_and_writer_shapes_are_distinct_from_0731_and_the_b3_fixture',
            'extension_cannot_downgrade_or_skip_an_identity_check'),
    'graft': ('frozen_v1_bytes_identity_and_bind_boundaries', 'region_schema_is_closed_typed_and_pinned',
              'linear_attention_layer_in_bank_is_fatal_and_named', 'graft_identity_separates_configurations',
              'no_guessed_missing_aliased_or_corrupt_index_payloads',
              'bound_graft_keeps_eligible_requests_off_mtp_at_admission_and_prefill',
              'graft_configuration_is_part_of_lcp_identity'),
    'cancel': ('paired_restore_and_cancellation_recover_wrapped_parents_without_touching_peers',
               'cancellation_mid_verified_drain_publishes_nothing_and_anchor_rewinds_target_and_mtp',
               'ancestor_fork_cancellation_preserves_native_main_with_stored_or_refused_spill'),
    'gemma-cancel-model': ('gemma_full_input_engine_resume_cancel_evict_match_uncheckpointed_reference',),
    'qwen36-model': ('qwen36_joint_decode_rows_are_cohort_invariant_bitwise',),
    'qwen38-model': ('qwen38_joint_decode_mvn_rows_are_cohort_invariant_bitwise',
                     'qwen38_joint_decode_padded_mv_ext_rows_are_cohort_invariant_bitwise'),
    'ds-state': ('effective_modes_and_each_artifact_have_distinct_keys',
                 'keys_bind_each_source_edge_compression_slot_and_graph_parameters',
                 'keys_bind_actual_engram_geometry_mapping_and_candidate_parameters',
                 'prefix_checks_the_schedule_not_just_buffer_sizes',
                 'restore_rejects_a_snapshot_from_a_different_cache_plan',
                 'supervisor_commit_gate_controls_cache_cursor_publication'),
    'fatal': ('active_stream_receives_one_fatal_error_and_no_done_event',
              'fatal_close_drains_request_sent_through_preclose_permit',
              'saturated_fatal_stream_cannot_block_later_reply_fanout',
              'dead_engine_in_pool_keeps_health_live_and_readiness_unavailable',
              'a_failed_request_on_an_unhealthy_engine_does_not_touch_the_gpu_again'),
}


def rust_probes(group):
    target = ['--test', 'convert_integration'] if group == 'convert' else ['--bin', 'hf2q']
    command = ['cargo', 'test', '--release', '--locked', *target, '--', '--include-ignored',
               '--test-threads=1', *TESTS[group]]
    env = os.environ.copy()
    if group == 'microscaling':
        env['HF2Q_UNSAFE_EXPERIMENTS'] = '1'
    output = subprocess.check_output(command, env=env)
    leaves = re.findall(r'^test (?:\S+::)?(\w+) \.\.\. ok$', output.decode(), re.M)
    for leaf in TESTS[group]:
        require(leaves.count(leaf) == 1, f'{leaf} did not pass exactly once')
    return {'command': command, 'passed': sorted(leaves), 'log_sha256': sha(output)}
