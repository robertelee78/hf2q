//! DeepSeek wire identity is available before model allocation. Never infer a
//! loaded model's protocol from a display name or execute its embedded Jinja.
use crate::convert::quant_selector::Deepseek41Profile;
use crate::core::deepseek_v41_encoding as v41;
use mlx_native::gguf::GgufFile;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum DeepseekEncoding {
    V4Flash0731,
    V41Flash1017,
}

pub(crate) struct DsmlTags {
    pub calls_open: &'static str,
    pub calls_close: &'static str,
    pub invoke_prefix: &'static str,
    pub invoke_close: &'static str,
    pub parameter_prefix: &'static str,
    pub parameter_close: &'static str,
}

pub(crate) const V41_REFUSAL: &str = "deepseek41 is not supported by the DeepSeek-V4 0731 graph; use experimental text serving";

#[derive(Debug, thiserror::Error)]
#[error("unqualified deepseek41 serving requires HF2Q_UNSAFE_EXPERIMENTS=1")]
pub(crate) struct V41AcknowledgementRequired;

/// This lifts only the profile acknowledgement. The family loader still
/// checks storage, geometry, generation/source receipts and host capacity.
pub(crate) fn require_v41_serving(gguf: &GgufFile) -> anyhow::Result<()> {
    require_v41_profile(
        gguf.metadata_string("hf2q.quantization.profile"),
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
    )
}

fn require_v41_profile(profile: Option<&str>, acknowledged: bool) -> anyhow::Result<()> {
    if !acknowledged
        && !profile.and_then(Deepseek41Profile::from_name).is_some_and(Deepseek41Profile::is_qualified)
    {
        return Err(V41AcknowledgementRequired.into());
    }
    Ok(())
}

#[test]
fn v41_acknowledgement_is_lifted_only_for_the_qualified_profile() {
    require_v41_profile(Some(Deepseek41Profile::Lossless.name()), false).unwrap();
    for profile in [
        None,
        Some(Deepseek41Profile::Reduced.name()),
        Some(Deepseek41Profile::Iq3.name()),
        Some(Deepseek41Profile::Iq2.name()),
        Some("UD-IQ1_S"),
        Some("mxfp4_moe-engram-mxfp8"),
        Some("unknown"),
    ] {
        assert!(require_v41_profile(profile, false)
            .unwrap_err().is::<V41AcknowledgementRequired>());
        require_v41_profile(profile, true).unwrap();
    }
}

impl DeepseekEncoding {
    pub(crate) fn for_architecture(arch: &str) -> Option<Self> {
        match arch {
            "deepseek4" => Some(Self::V4Flash0731),
            "deepseek41" => Some(Self::V41Flash1017),
            _ => None,
        }
    }

    pub(crate) fn require_graph(self) -> anyhow::Result<()> {
        match self {
            Self::V4Flash0731 => Ok(()),
            Self::V41Flash1017 => anyhow::bail!(V41_REFUSAL),
        }
    }

    /// Canonical template bytes are also used for provenance and by offline
    /// prompt callers. Neither template is interpreted by the serving engine.
    pub(crate) fn template(self) -> &'static str {
        match self {
            Self::V4Flash0731 => crate::core::chat_templates::DEEPSEEK_V4_FLASH_0731,
            Self::V41Flash1017 => crate::convert::arch::deepseek41::CHAT_TEMPLATE,
        }
    }

    pub(crate) fn for_template(template: &str) -> Option<Self> {
        [Self::V4Flash0731, Self::V41Flash1017]
            .into_iter()
            .find(|kind| kind.template() == template)
    }

    pub(crate) const fn tags(self) -> &'static DsmlTags {
        match self {
            Self::V4Flash0731 => &DsmlTags {
                calls_open: "<｜DSML｜tool_calls>",
                calls_close: "</｜DSML｜tool_calls>",
                invoke_prefix: "<｜DSML｜invoke",
                invoke_close: "</｜DSML｜invoke>",
                parameter_prefix: "<｜DSML｜parameter",
                parameter_close: "</｜DSML｜parameter>",
            },
            Self::V41Flash1017 => &DsmlTags {
                calls_open: v41::CALLS_START,
                calls_close: v41::CALLS_END,
                invoke_prefix: "<｜DSML｜ invoke",
                invoke_close: "</｜DSML｜ invoke>",
                parameter_prefix: "<｜DSML｜ parameter",
                parameter_close: "</｜DSML｜ parameter>",
            },
        }
    }
}

pub(super) fn normalize_v41_roles<'a>(roles: impl Iterator<Item = &'a mut String>) {
    for role in roles {
        if role == "developer" {
            "system".clone_into(role);
        }
    }
}

/// The E1 encoder owns the native controls, ordered arguments and DSML. Pass
/// only native options here, without applying 0731's string-tier defaults.
pub(super) fn render_v41(
    messages: &[super::api::schema::ChatMessage],
    tools: Option<&[super::api::schema::Tool]>,
    enable_thinking: bool,
    kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
) -> anyhow::Result<String> {
    Ok(encode_v41(messages, tools, enable_thinking, kwargs)?.into_text())
}

pub(super) fn encode_v41(
    messages: &[super::api::schema::ChatMessage],
    tools: Option<&[super::api::schema::Tool]>,
    enable_thinking: bool,
    kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
) -> anyhow::Result<v41::EncodedPrompt> {
    let mut messages: Vec<v41::Message> = serde_json::from_value(serde_json::to_value(messages)?)?;
    // Offline render callers do not pass through HTTP request preparation.
    normalize_v41_roles(messages.iter_mut().map(|message| &mut message.role));
    if let Some(tools) = tools.filter(|tools| !tools.is_empty()) {
        if messages.first().is_none_or(|message| message.role != "system") {
            messages.insert(0, v41::Message::new("system", ""));
        }
        messages[0].tools = serde_json::from_value(serde_json::to_value(tools)?)?;
    }
    let options = v41_options(enable_thinking, kwargs)?;
    Ok(v41::encode_messages_with_context(&messages, &[], options)?)
}

pub(super) fn v41_options(
    enable_thinking: bool,
    kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
) -> anyhow::Result<v41::EncodeOptions> {
    let mut options = v41::EncodeOptions::new(if enable_thinking {
        v41::ThinkingMode::Thinking
    } else {
        v41::ThinkingMode::Chat
    });
    if let Some(value) = kwargs.and_then(|v| v.get("reasoning_effort")) {
        let effort: v41::OrderedValue = serde::Deserialize::deserialize(value)?;
        options.reasoning_effort = v41::ReasoningEffort::try_from(&effort)?;
    }
    if let Some(value) = kwargs.and_then(|v| v.get("drop_thinking")) {
        options.drop_thinking = value.as_bool().ok_or_else(|| {
            anyhow::anyhow!("DeepSeek-V4.1 drop_thinking must be boolean")
        })?;
    }
    Ok(options)
}
