//! Path-free runtime facts for a managed measurement process.
//!
//! This snapshot binds the active tokenizer, template, defaults and controls.
//! It does not infer model/binary hashes from names or hash a model pathname
//! after loading. The measurement launcher supplies artifact hashes for the
//! files it verified before starting its owned child process.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::engine::Engine;
use super::state::{AppState, ServerConfig};
use crate::serve::multi_model::LoadedEngine;
use crate::serve::operator_settings::SettingOrigin;

#[derive(Default)]
pub(super) struct FingerprintCache(Mutex<BTreeMap<u64, (String, String)>>);

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn canonical(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let ordered: BTreeMap<_, _> = map.into_iter().collect();
            Value::Object(
                ordered
                    .into_iter()
                    .map(|(k, v)| (k, canonical(v)))
                    .collect(),
            )
        }
        Value::Array(values) => Value::Array(values.into_iter().map(canonical).collect()),
        other => other,
    }
}

/// ADR-062 D1 — origin of one effective sampling default for the runtime
/// snapshot: `"cli"` when the CLI flag supplied it, `"builtin"` when the
/// family built-in profile did, or `"request-default"` when no server-side
/// value exists (the request supplies or derives it). The former `[serve]`
/// behavior keys are retired, so no `"config"` origin occurs.
fn sampling_origin(
    cli_value: Option<u32>,
    cli_origin: Option<SettingOrigin>,
    builtin_value: Option<u32>,
) -> &'static str {
    match cli_value {
        Some(_) => cli_origin.map(|origin| origin.as_wire_str()).unwrap_or("cli"),
        None if builtin_value.is_some() => "builtin",
        None => "request-default",
    }
}

fn grammar_control(config: &ServerConfig) -> Value {
    // Follow request preparation's precedence: --gcd installs the embedded
    // grammar first; a schema default is considered only without that flag.
    let (kind, grammar) = if config.gcd {
        ("gbnf", Some(include_str!("grammar/gcd_w1.gbnf")))
    } else {
        ("compiled_json_schema", config.gcd_schema_grammar.as_deref())
    };
    json!({
        "active": grammar.is_some(),
        "kind": grammar.map(|_| kind),
        "sha256": grammar.map(|text| digest(text.as_bytes())),
        "locked": config.gcd_schema_locked,
    })
}

/// Whether the loaded model is steered, and the dose that replaces the GLP
/// file's own.
fn glp_control(active: bool, alpha_override_bits: Option<u32>) -> Value {
    json!({"active": active, "alpha_override_bits": alpha_override_bits})
}

/// The same place and names for the servers of Qwen4 and Inkling, which have
/// their own runtime report. The rest of the snapshot is not theirs.
pub(super) fn glp_snapshot(active: bool, alpha_override: Option<f32>) -> Value {
    json!({"active_controls": {"glp": glp_control(active, alpha_override.map(f32::to_bits))}})
}

pub(super) fn snapshot(state: &AppState, engines: &[Arc<LoadedEngine<Engine>>]) -> Value {
    // A measurement uses one owned runtime/model. Refuse an ambiguous pool
    // instead of selecting the first model or silently binding another one.
    let [loaded] = engines else {
        return Value::Null;
    };
    let engine = &loaded.engine;
    let Ok(model_path) = engine.info().model_path.canonicalize() else {
        return Value::Null;
    };
    let Ok(mut cache) = state.measurement_cache.0.lock() else {
        return Value::Null;
    };
    cache.retain(|generation, _| *generation == loaded.generation);
    let fingerprints = match cache.get(&loaded.generation) {
        Some(pair) => pair.clone(),
        None => {
            let Ok(serialized) = engine.tokenizer().to_string(false) else {
                return Value::Null;
            };
            let Ok(tokenizer): Result<Value, _> = serde_json::from_str(&serialized) else {
                return Value::Null;
            };
            let tokenizer_hash = digest(canonical(tokenizer).to_string().as_bytes());
            // Native encoders can use an empty template string. Their named
            // encoder and the launcher's binary digest bind that behavior.
            let template = canonical(json!({
                "source": format!("{:?}", engine.info().chat_template_source),
                "template": engine.chat_template(),
            }));
            let pair = (tokenizer_hash, digest(template.to_string().as_bytes()));
            cache.insert(loaded.generation, pair.clone());
            pair
        }
    };
    drop(cache);
    // ADR-062 D1 — report the effective per-loaded-family sampling
    // defaults (CLI `--default-*` > the family built-in), not just the CLI
    // layer captured at startup.
    let builtin_serve_profile = crate::serve::operator_settings::family_serve_profile(
        engine
            .registration()
            .map(|registration| registration.family),
    );
    canonical(json!({
        "schema_version": "hf2q.measurement-snapshot.v1",
        "phase_trace": crate::serve::phase_trace::snapshot(),
        "worker_pool_census": engine.worker_pool_census(),
        "process_pid": std::process::id(),
        "model_id": engine.model_id(),
        // Locator fingerprint only; the managed launcher separately hashes
        // the file bytes. Never represent a path digest as a model digest.
        "model_locator_sha256": digest(model_path.to_string_lossy().as_bytes()),
        "architecture": engine.info().arch_str,
        "engine_generation": loaded.generation,
        "tokenizer_sha256": fingerprints.0,
        "template_sha256": fingerprints.1,
        "engine_config": super::control::resident_config_json(&loaded),
        "admission": {
            "queue_capacity": state.config.queue_capacity,
            "max_concurrent_requests": state.config.max_concurrent_requests,
            "request_timeout_seconds": state.config.request_timeout_seconds,
        },
        "sampling_defaults": {
            "repetition_penalty": state
                .config
                .default_repetition_penalty
                .unwrap_or(builtin_serve_profile.repetition_penalty),
            "thinking_token_budget": state
                .config
                .default_thinking_token_budget
                .or(builtin_serve_profile.thinking_token_budget),
            "tool_thinking_token_budget": state
                .config
                .default_tool_thinking_token_budget
                .or(builtin_serve_profile.tool_thinking_token_budget),
            "overflow_policy": format!("{:?}", state.config.default_overflow_policy),
        },
        // ADR-062 D1 — origin of each effective sampling default above
        // ("cli" | "builtin" | "request-default"): the CLI layer when a
        // flag supplied the value, otherwise the family built-in profile.
        "sampling_default_origins": {
            "repetition_penalty": state
                .config
                .default_repetition_penalty_origin
                .as_wire_str(),
            "thinking_token_budget": sampling_origin(
                state.config.default_thinking_token_budget,
                state.config.default_thinking_token_budget_origin,
                builtin_serve_profile.thinking_token_budget,
            ),
            "tool_thinking_token_budget": sampling_origin(
                state.config.default_tool_thinking_token_budget,
                state.config.default_tool_thinking_token_budget_origin,
                builtin_serve_profile.tool_thinking_token_budget,
            ),
        },
        "active_controls": {
            "glp": glp_control(
                loaded.config_identity.glp_active,
                loaded.config_identity.glp_alpha_bits,
            ),
            "grammar": grammar_control(&state.config),
            "dwq_overlay": loaded.config_identity.dwq_overlay,
            // ADR-067 D6: the DFlash2 policy as resolved for this engine
            // (policy, selection and qualifying class, descriptor, drafter
            // source, every route switch with its value and source, memory
            // commitment), so a gate receipt binds the route that ran.
            "dflash2": engine.route_decision(),
            "vision_projector": state.mmproj.is_some(),
            // ADR-063 Q4-GEMMA-PREFILL-MOE A/B arm (`flat` | `slotted`);
            // null for other families.
            "gemma_prefill_moe_down": (engine.info().arch_str == "gemma4")
                .then(crate::serve::gemma_prefill_moe::published_prefill_moe_down),
            // Gemma decode dense/lm-head kernel (`HF2Q_GEMMA_DECODE_DENSE`):
            // `Stock` | `RowExact` | `ColumnInvariantMma`; null off Gemma.
            "gemma_decode_dense_kernel": (engine.info().arch_str == "gemma4")
                .then(crate::inference::models::gemma4::decode_dense::published_kernel),
            // ADR-063 gap program decode attention head split (`Stock` |
            // `Ne2` | `Ne4`); null for other families.
            "gemma_decode_attn_ne": (engine.info().arch_str == "gemma4")
                .then(crate::serve::gemma_decode_attention::published_decode_attn_ne),
            // ADR-063: the resolved Gemma warm-prefill attention
            // kernel, so a Q5 receipt binds its arm (`null` off Gemma).
            "gemma_warm_attention_kernel": engine.info().gemma_warm_attention_kernel,
            // Native expert-matmul tile schedule (`HF2Q_MM_ID_SCHEDULE`).
            "mm_id_schedule": crate::serve::gemma_prefill_moe::published_mm_id_schedule(),
            // Native Q5_0 tensor-MM routing (`HF2Q_Q5_0_TENSOR_MM`): on by
            // default for Gemma 4, mlx-native's opt-in for other families.
            "q5_0_tensor_mm": crate::serve::gemma_prefill_moe::published_q5_0_tensor_mm(
                engine.info().arch_str == "gemma4",
            ),
            // Default-on release-gate routes of the loaded family (Gemma 4,
            // DeepSeek-V4; ADR-063 Q4), each `{value, source}` as resolved
            // at model load, so a Q5 receipt binds a default or kill-switch
            // arm. Empty for other families.
            "default_routes": default_routes_control(&engine.info().default_routes),
        },
    }))
}

/// `{name: {value, source}}` of the loaded model's default-on routes.
fn default_routes_control(
    routes: &[crate::inference::models::route_default::RouteAudit],
) -> serde_json::Value {
    serde_json::Value::Object(
        routes
            .iter()
            .map(|route| {
                (
                    route.name.to_string(),
                    json!({"value": route.value, "source": route.source}),
                )
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};

    #[test]
    fn default_routes_control_publishes_value_and_source_per_route() {
        use crate::inference::models::route_default::RouteAudit;
        assert_eq!(default_routes_control(&[]), json!({}));
        let routes = [
            RouteAudit::new("deepseek_row_exact_matvec", "RowExact", "default"),
            RouteAudit::new("deepseek_tail_rows_step", "Off", "env"),
        ];
        assert_eq!(
            default_routes_control(&routes),
            json!({
                "deepseek_row_exact_matvec": {"value": "RowExact", "source": "default"},
                "deepseek_tail_rows_step": {"value": "Off", "source": "env"},
            })
        );
    }

    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    #[test]
    fn measurement_grammar_identity_tracks_real_default_and_lock() {
        let mut config = ServerConfig::default();
        assert_eq!(grammar_control(&config)["active"], false);
        config.gcd_schema_grammar = Some("root ::= \"safe\"".into());
        config.gcd_schema_locked = true;
        let schema = grammar_control(&config);
        assert_eq!(schema["active"], true);
        assert_eq!(schema["locked"], true);
        assert_eq!(schema["sha256"], digest(b"root ::= \"safe\""));
        config.gcd = true;
        assert_ne!(grammar_control(&config)["sha256"], schema["sha256"]);
    }

    #[test]
    fn measurement_config_distinguishes_steering_from_plain_runtime() {
        use crate::serve::multi_model::{EngineConfig, EngineConfigIdentity};
        let mut config = EngineConfig::default();
        let plain = EngineConfigIdentity::from(&config);
        config.glp_reference = Some("private-vector.gguf".into());
        config.glp_alpha = Some(0.0);
        let zero_dose = EngineConfigIdentity::from(&config);
        assert_ne!(plain, zero_dose);
        assert!(zero_dose.glp_active);
        assert_eq!(zero_dose.glp_alpha_bits, Some(0));
        config.glp_alpha = Some(1.0);
        assert_ne!(zero_dose, EngineConfigIdentity::from(&config));
        let wire = super::super::control::engine_config_identity_json(&zero_dose);
        assert!(!wire.to_string().contains("private-vector"));
    }

    #[tokio::test]
    async fn measurement_endpoint_cannot_bind_an_empty_runtime() {
        let app = super::super::build_router(AppState::new(ServerConfig::default()));
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/hf2q/v1/runtime")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        assert!(json["measurement_snapshot"].is_null());
    }
}
