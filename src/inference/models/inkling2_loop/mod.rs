//! Inkling physical-layer consumers. No family dispatch or product admission.
pub mod copy;
pub mod experts;
pub mod forward;

#[cfg(test)]
#[test]
#[ignore = "requires reserved Metal device and explicit metallib origin"]
fn inkling_native_inventory() -> anyhow::Result<()> {
    use mlx_native::{KernelRegistry, MlxDevice};
    let device = MlxDevice::new()?;
    let mut registry = KernelRegistry::new();
    for (source, ops) in [
        (
            "inkling_activation",
            "nvfp4 mxfp8 nvfp4_control mxfp8_control",
        ),
        (
            "inkling_expert",
            "router top8 nvfp4_mv nvfp4_mm mxfp8_mv mxfp8_mm swiglu reduce \
             nvfp4_ordered_mv nvfp4_ordered_mm mxfp8_ordered_mv mxfp8_ordered_mm",
        ),
        (
            "inkling_state",
            "queries kv attention writer commit depth norm",
        ),
    ] {
        for op in ops.split_ascii_whitespace() {
            let name = format!("{source}_{op}");
            registry.get_pipeline(&name, device.metal_device())?;
            let identity = registry.pipeline_identity(&name)?;
            eprintln!(
                "{}",
                serde_json::json!({
                    "stage":"pipeline", "source":source, "identity":identity,
                    "device":device.metal_device().name(), "registry":device.registry_id()
                })
            );
        }
    }
    Ok(())
}

pub mod vision;

// Per request, in addition to the admitted text-plus-image context.
pub(crate) const MAX_IMAGES: usize = 8;
pub(crate) const MAX_IMAGE_TOKENS: usize = 4096;
pub(crate) const MAX_IMAGE_PIXELS: usize = 4_194_304;
