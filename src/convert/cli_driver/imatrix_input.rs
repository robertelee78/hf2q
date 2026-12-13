//! Explicit input admission and source-derived Engram calibration spans.
use super::*;
use crate::convert::orchestrator::ImatrixRowSegment;
use crate::quantize::imatrix::third_party::ImatrixInputReceipt;
use crate::quantize::imatrix::{ImatrixData, ImatrixError};

pub(super) fn resolve(
    args: &ConvertArgs,
    arch: ArchName,
    locked_loader: impl FnOnce(&Path) -> Result<(ImatrixData, ImatrixInputReceipt), ImatrixError>,
) -> Result<(Option<ImatrixData>, Option<ImatrixInputReceipt>), ConvertError> {
    if args.imatrix.is_some() && args.imatrix_corpus.is_some() {
        return Err(ImatrixError::Parse {
            detail: "--imatrix and --imatrix-corpus are mutually exclusive".into(),
        }
        .into());
    }
    if let QuantSelector::Deepseek41(profile) = args.selector {
        if profile.requires_imatrix() && args.imatrix.is_none() {
            return Err(ImatrixError::Parse {
                detail: format!("--quant {} requires explicit --imatrix <path>", profile.name()),
            }
            .into());
        }
    }
    if arch == ArchName::Deepseek41 {
        if let Some(path) = &args.imatrix {
            let (data, mut receipt) = locked_loader(path)?;
            receipt.interim = matches!(
                args.selector,
                QuantSelector::Deepseek41(profile) if profile.requires_imatrix()
            );
            if let Some(output) = &args.imatrix_out {
                data.write_gguf(output, &data.loaded.datasets)?;
            }
            return Ok((Some(data), Some(receipt)));
        }
    }
    let data = match &args.selector {
        QuantSelector::Apex(tier) => resolve_imatrix_input(
            tier,
            args.imatrix.as_deref(),
            args.imatrix_corpus.as_deref(),
            &args.hf_dir,
            arch,
            args.imatrix_n_ctx.unwrap_or(512),
        )?,
        _ => resolve_optional_imatrix_input(
            args.imatrix.as_deref(),
            args.imatrix_corpus.as_deref(),
            &args.hf_dir,
            arch,
            args.imatrix_n_ctx.unwrap_or(512),
        )?,
    };
    if let (Some(path), Some(data)) = (&args.imatrix_out, data.as_ref()) {
        data.write_gguf(path, &data.loaded.datasets)?;
    }
    Ok((data, None))
}

pub(super) fn bind(
    orch: &mut ConvertOrchestrator,
    plan: &ConvertPlan,
    src: &HfModelSource,
    receipt: &mut ImatrixInputReceipt,
) -> Result<(), ConvertError> {
    let mut segments = Vec::new();
    for step in &plan.steps {
        let PlanStep::Concatenated {
            gguf_name,
            gguf_shape,
            member_hf_names,
            ..
        } = step
        else {
            continue;
        };
        let mut first_row = 0usize;
        for name in member_hf_names {
            let meta = src
                .tensor_metas()
                .find(|meta| meta.name == *name)
                .ok_or_else(|| {
                    ConvertError::Source(SourceError::InvalidDeepseek41(format!(
                        "missing planned Engram source {name}"
                    )))
                })?;
            let (layer, suffix) =
                crate::convert::arch::deepseek41::layer_suffix(name).ok_or_else(|| {
                    ConvertError::Source(SourceError::InvalidDeepseek41(format!(
                        "invalid Engram source {name}"
                    )))
                })?;
            if suffix != "engram.embed.weight"
                || meta.shape.len() != 2
                || meta.shape[1] != gguf_shape[0]
            {
                return Err(ConvertError::Source(SourceError::InvalidDeepseek41(
                    format!("Engram calibration source shape differs: {name}"),
                )));
            }
            segments.push(ImatrixRowSegment {
                source_tensor: format!("blk.{layer}.engram_embd.weight"),
                target_tensor: gguf_name.clone(),
                first_row,
                rows: meta.shape[0],
            });
            first_row = first_row.checked_add(meta.shape[0]).ok_or_else(|| {
                ConvertError::Source(SourceError::InvalidDeepseek41(
                    "Engram row count overflow".into(),
                ))
            })?;
        }
        if first_row != gguf_shape[1] {
            return Err(ConvertError::Source(SourceError::InvalidDeepseek41(
                "Engram calibrated spans do not cover concatenated output".into(),
            )));
        }
    }
    orch.bind_verified_imatrix(&segments, receipt)?;
    Ok(())
}
