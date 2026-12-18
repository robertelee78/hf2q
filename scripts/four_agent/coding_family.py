"""Explicit HF diagnostic family metadata; never inference routing or fallback."""
from qwen38_n1_verdict import require
FAMILIES = ('qwen', 'deepseek4', 'gemma4', 'deepseek41')
# ADR-066 D4: both arms use this same client approval. The Q5 server receipts
# bind the actual split generation and speculation mode, not a request flag.
DEEPSEEK41_MODEL = 'DeepSeek V4.1 Flash 1214'
DEEPSEEK41_CONTROLS = {
    'cache_family': 'deepseek41', 'checkpoint': 'DeepSeek-V4.1-Flash-1214',
    'source_revision': '1589ebaad349c28fa53ee02584ff0b48c1728522',
    'profile': 'deepseek41-mxfp4-lossless', 'context_per_slot': 262144, 'slots': 4,
    'execution': 'served', 'scheduler': 'inflight-batched', 'prefill_windows': 16,
    'vision': False, 'graft': False, 'disk_persistence': False, 'glp': False,
    'request_temperature': 0, 'request_hf2q_enable_thinking': False,
}
# Native-engine peer arms; native_peers.py resolves kind K to native_peer_K.py.
NATIVE_KINDS = ('ds4', 'tensorfold', 'omlx')
# Same-artifact peers of record served by another engine (the hf2q GGUF itself; ADR-063 "Splash peer of record
# for the Qwen families"). They share the native adapter interface (native_peers.py) but never the native role.
SAME_ARTIFACT_KINDS = ('splash',)
# Every engine kind whose client protocol is an adapter module (native_peers.adapter).
ADAPTER_KINDS = NATIVE_KINDS + SAME_ARTIFACT_KINDS
ENGINE_KINDS = ('hf2q', 'peer') + ADAPTER_KINDS
# Engine kinds that may run the Qwen3.6 repair-turn workload (ADR-063 Q4-QWEN36; Splash, the same-artifact Qwen peer
# of record, by design decision D9). Splash also serves Qwen3.8, so its grant needs family_controls.q3_family qwen36.
REPAIR_KINDS = ('hf2q', 'peer', 'splash')


def repair_allowed(family, engine_kind, family_controls):
    """Whether a client run may carry repair turns (the N4 and benchmark-profile rules stay with the caller)."""
    if family != 'qwen' or engine_kind not in REPAIR_KINDS:
        return False
    return engine_kind != 'splash' or (isinstance(family_controls, dict)
                                       and family_controls.get('q3_family') == 'qwen36')


def validate_selection(family, engine_kind, slots):
    require(family in FAMILIES and engine_kind in ENGINE_KINDS and slots in (1, 4),
            'unsupported diagnostic selection')
    if family == 'deepseek41':
        require(engine_kind == 'hf2q' and type(slots) is int and slots == 4,
                'Flash-1214 requires the four-slot hf2q arm')
    require(engine_kind != 'peer' or slots == 4,
            'the peer arm is the four-slot coding workload only')
    if engine_kind in ADAPTER_KINDS:
        from native_peers import adapter
        native = adapter(engine_kind)
        kind = f'native {engine_kind}' if engine_kind in NATIVE_KINDS else engine_kind
        require(family in native.FAMILIES and slots == native.SLOTS,
                f'the {kind} arm is the four-slot {native.TITLE} coding workload only')


def profile(family, slots):
    require(family in FAMILIES and slots in (1, 4), 'unsupported diagnostic family/slots')
    if family == 'deepseek41':
        validate_selection(family, 'hf2q', slots)
    if family == 'qwen':
        return 'adr063-qwen38-n1-live-v2' if slots == 1 else 'adr063-qwen-n4-live-v1'
    return f'adr063-{family}-n{slots}-live-v1'


def schema(family, role, slots):
    profile(family, slots)
    if family == 'qwen':
        if slots == 1: return f'hf2q.qwen38-n1-client-{role}.v2'
        return f'hf2q.qwen-n4-{role}.v1'
    if slots == 1: return f'hf2q.{family}-n1-client-{role}.v1'
    return f'hf2q.{family}-n4-{role}.v1'


def preflight(keys, family):
    require(family in FAMILIES, 'unsupported diagnostic family')
    if family == 'qwen': return set(keys)
    common = (set(keys) - {'auto_tq8_text_only_verified', 'profile24g_ack_verified',
            'pool_profile_selection_verified', 'no_glp_graft_disk_persistence',
            'greedy_omissions_rep105_thinking2048_512', 'auto_lazy_tool_grammar_charged',
            'cpu_owned_io_3g_tool2g_client128m'})
    if family == 'gemma4':
        return common | {'gemma4_embedded_template_tokenizer_bound', 'gemma4_hybrid_cache_bound',
                         'gemma4_controls_bound', 'gemma4_resource_packet_bound',
                         'gemma4_no_graft_disk_persist_glp_bound'}
    if family == 'deepseek41':
        require('ctx262144_slots4_verified' in common, 'Flash-1214 requires four-slot preflight')
        return common | {
            'deepseek41_flash1214_lossless_bound', 'deepseek41_native_cache_bound',
            'deepseek41_controls_bound', 'deepseek41_no_graft_disk_persist_glp_bound',
            'deepseek41_resource_packet_bound'}
    require(family == 'deepseek4', 'unsupported preflight family')
    return common | {
        'deepseek4_native_cache_bound', 'deepseek4_controls_bound',
        'deepseek4_no_graft_disk_persist_glp_bound', 'deepseek4_resource_packet_bound'}


def validate_binding(packet, family, slots):
    profile(family, slots)
    require(packet.get('family', 'qwen') == family, 'mixed diagnostic family')
    if family == 'deepseek41':
        require(packet.get('engine_kind') == 'hf2q' and packet.get('model') == DEEPSEEK41_MODEL,
                'Flash-1214 hf2q model identity')
        controls = packet.get('family_controls')
        require(controls == DEEPSEEK41_CONTROLS and
                all(type(controls[k]) is type(v) for k, v in DEEPSEEK41_CONTROLS.items()),
                'Flash-1214 lossless controls/cache provenance unknown')
        return
    if packet.get('engine_kind', 'hf2q') == 'peer' and family != 'qwen':
        from family_peer import validate_controls
        validate_controls(packet.get('family_controls'), family)
        return
    if packet.get('engine_kind', 'hf2q') in ADAPTER_KINDS:
        from native_peers import adapter
        adapter(packet['engine_kind']).validate_controls(packet.get('family_controls'), family)
        return
    if family == 'gemma4':
        controls = packet.get('family_controls')
        require(isinstance(controls, dict) and
                type(controls.get('context_per_slot')) is int and type(controls.get('slots')) is int and
                type(controls.get('codebook_bits')) is int and
                type(controls.get('repetition_penalty')) in (int, float) and
                all(type(controls.get(k)) is bool for k in ('hybrid_kv', 'graft', 'disk_persistence', 'glp', 'external_drafter')),
                'Gemma control types')
        require(controls == {'cache_family': 'gemma4', 'context_per_slot': 262144, 'slots': slots,
                'hybrid_kv': True, 'codebook_bits': 8, 'lcp_capacity_bytes': 8589934592,
                'repetition_penalty': 1.05, 'prefill_route': 'auto',
                'graft': False, 'disk_persistence': False, 'glp': False, 'external_drafter': False},
                'Gemma actual selected controls/cache provenance unknown')
    if family == 'deepseek4':
        controls = packet.get('family_controls')
        require(isinstance(controls, dict) and
                all(type(controls.get(k)) is int for k in ('context_per_slot', 'slots', 'required_tool_thinking_budget', 'request_temperature')) and
                type(controls.get('repetition_penalty')) in (int, float) and
                all(type(controls.get(k)) is bool for k in ('graft', 'disk_persistence', 'glp')),
                'DeepSeek control types')
        require(controls == {
            'cache_family': 'deepseek4', 'context_per_slot': 262144, 'slots': slots,
            'repetition_penalty': 1.0, 'required_tool_thinking_budget': 512,
            'prefill_windows': 'adaptive', 'graft': False, 'disk_persistence': False,
            'glp': False, 'request_temperature': 0, 'request_reasoning_effort': 'max'},
            'DeepSeek actual selected controls/cache provenance unknown')


def streamed(family, turn):
    # Flash tools can arrive atomically with thinking off. The final prose
    # must be streamed too, so Q2 can measure co-progress and semantic gaps.
    return turn % 2 == 1 or (family == 'deepseek41' and turn == 6)


def request_controls(request, family):
    require(family in FAMILIES, 'unsupported diagnostic family')
    if family == 'deepseek4':
        # Existing DS agentic gate uses greedy sampling; canonical DS coding
        # controls support native max reasoning. No Qwen thinking kwargs/budget.
        request.update(temperature=0, reasoning_effort='max')
    elif family == 'deepseek41':
        request.update(temperature=0, hf2q_enable_thinking=False)
    return request
