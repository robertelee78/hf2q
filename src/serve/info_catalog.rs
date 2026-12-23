//! Header-only context validation shared by `hf2q info` and the pre-load serve
//! path.

use anyhow::Result;
use mlx_native::gguf::GgufFile;

use super::operator_settings::ResolvedContext;

/// Enforce architecture-specific logical-context floors while the caller has
/// only mapped the GGUF header. This keeps `serve` and `info` aligned and
/// prevents a huge model upload that can only fail after its cache geometry is
/// examined.
pub(crate) fn validate_family_context_floor(
    gguf: &GgufFile,
    context: ResolvedContext,
) -> Result<(), String> {
    let (name, window) = match gguf.metadata_string("general.architecture") {
        Some("deepseek4") => {
            let config = crate::inference::models::deepseek4::Deepseek4Model::load_config_only(gguf)
                .map_err(|error| format!("DeepSeek-V4 metadata/config validation failed: {error:#}"))?;
            ("DeepSeek-V4", config.sliding_window)
        }
        Some("deepseek41") => {
            // Metadata-only `info` can inspect storage-only split sets. A
            // declared window still constrains the preview, and must never
            // come from another architecture's metadata.
            let key = "deepseek41.attention.sliding_window";
            if gguf.metadata(key).is_none() {
                return Ok(());
            }
            let window = gguf.metadata_u32(key).filter(|&n| n > 0)
                .ok_or_else(|| format!("invalid {key}: expected a positive window"))?;
            ("DeepSeek-V4.1", window)
        }
        _ => return Ok(()),
    };
    if context.effective_tokens < window {
        return Err(format!(
            "{name} serving context {} must be at least its {window}-token native window",
            context.effective_tokens
        ));
    }
    Ok(())
}
