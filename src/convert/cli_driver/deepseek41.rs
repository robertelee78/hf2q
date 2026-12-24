//! V4.1 table planning stays outside the legacy architecture driver.
use super::*;
use crate::convert::arch::deepseek41::{layer_suffix, metadata};

fn invalid(detail: impl Into<String>) -> ConvertError {
    ConvertError::Source(SourceError::InvalidDeepseek41(detail.into()))
}

/// Refuse a disk that is too small before the source, about 510 GB, is hashed.
pub(super) fn check_space(args: &ConvertArgs) -> Result<(), ConvertError> {
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(args.hf_dir.join("config.json"))?)
            .map_err(|error| ConvertError::Source(SourceError::ConfigParse(error)))?;
    if detect_arch(&config)? != ArchName::Deepseek41 {
        return Ok(());
    }
    // Clears an earlier unfinished run first, so its space counts as free.
    recover_conversion_publication(&args.output)?;
    let mut plan = args.clone();
    plan.dry_run = true;
    plan.imatrix_out = None;
    let bytes = run_convert_internal(plan, None, PairBinding::default(), false)?.planned_output_bytes;
    crate::input::hf_download::check_conversion_output_preflight(
        "DeepSeek-V4.1",
        &args.output,
        bytes,
    )
    .map_err(ConvertError::HfDownload)
}

/// Decide from the config, tensor names, types and shapes whether this source
/// converts, before anything is hashed or written. Returns its receipt, whose
/// hashes only label the source and guard the native imatrix.
pub(super) fn admit_source(
    args: &ConvertArgs,
    source: &HfModelSource,
    receipt: Option<SourceReceipt>,
    native_imatrix: bool,
    announce: bool,
) -> Result<Option<SourceReceipt>, ConvertError> {
    check_catalog(args, source)?;
    if !args.dry_run {
        // The receipt at the end needs it; say so before the hours of work.
        require_converter_git_commit()?;
    }
    let receipt = match receipt {
        // A silent dry run only measures the output.
        None if (args.imatrix.is_some() && announce) || !args.dry_run => {
            if announce {
                eprintln!("hf2q convert: hashing the source files for the receipt; this takes minutes");
            }
            Some(SourceReceipt::from_local_directory(&args.hf_dir)?)
        }
        receipt => receipt,
    };
    // Planning before a download has no file hashes yet; the real run does.
    let hashed = receipt.as_ref().filter(|receipt| {
        receipt.as_remote().is_none_or(|remote| !remote.files.is_empty())
    });
    let Some(hashed) = hashed else {
        return Ok(receipt);
    };
    let difference = hashed.flash1214_difference().map_err(|error| invalid(error.to_string()))?;
    if let Some(difference) = difference.as_deref().filter(|_| native_imatrix) {
        return Err(invalid(format!(
            "the native Flash-1214 imatrix was measured on the official weights and cannot be \
             used here: {difference}. Use --quant deepseek41-mxfp4-lossless or deepseek41-mxfp4, \
             which need no imatrix"
        )));
    }
    if announce {
        eprintln!("hf2q convert: source weights: {}", match &difference {
            None => "official DeepSeek-V4.1-Flash-1214".into(),
            Some(difference) => format!("not the official Flash-1214 release ({difference})"),
        });
    }
    Ok(receipt)
}

/// The rule a finished file meets when it loads, applied to a header built from
/// the source. Fused experts are covered by the plan itself.
fn check_catalog(args: &ConvertArgs, source: &HfModelSource) -> Result<(), ConvertError> {
    use crate::backends::gguf::writer::GgufWriter;
    use crate::inference::models::deepseek4::{admission, weights};
    use crate::quantize::ggml_quants::GgmlType;
    use std::io::Write;

    let arch = ArchName::Deepseek41;
    let config = &source.config;
    let plan = build_convert_plan(arch, config, source.tensor_metas(), &[])?;
    let packed_only = matches!(
        args.selector,
        QuantSelector::Deepseek41(_)
            | QuantSelector::Deepseek41Engram(_)
            | QuantSelector::Standard(GgufFtype::MostlyMXFP4_MOE)
    );
    for step in &plan.steps {
        if let PlanStep::Fused { member_hf_names, source_dtype, .. } = step {
            if packed_only && *source_dtype != SourceDtype::Mxfp4E2M1 {
                return Err(invalid(format!(
                    "{} is {source_dtype:?}. No deepseek41-* or mxfp4_moe* profile accepts experts \
                     that are not packed MXFP4; a standard type such as q4_k_m does, with \
                     HF2Q_UNSAFE_EXPERIMENTS=1",
                    member_hf_names[0]
                )));
            }
        }
    }
    let mut metadata = metadata::build_metadata(config, &args.hf_dir, 0, None, None, None)
        .map_err(invalid)?;
    metadata.extend(build_tokenizer_metadata(&args.hf_dir, arch)?);
    let write = || -> anyhow::Result<std::fs::File> {
        let mut writer = GgufWriter::new(std::io::Cursor::new(Vec::new()));
        writer.write_header(plan.steps.len() as u64, metadata.len() as u64)?;
        for (key, value) in &metadata {
            writer.write_metadata_kv(key, value)?;
        }
        for entry in plan.steps.iter().map(PlanStep::plan_entry) {
            let shape: Vec<u64> = entry.shape.iter().map(|&n| n as u64).collect();
            writer.reserve_tensor_info(&entry.name, &shape, GgmlType::F32)?;
        }
        writer.pad_to_alignment()?;
        let mut file = tempfile::tempfile()?;
        file.write_all(writer.into_inner().get_ref())?;
        Ok(file)
    };
    let check = || -> anyhow::Result<()> {
        let header = mlx_native::gguf::GgufFile::from_file(write()?)?;
        let cfg = admission::config(&header)?;
        admission::tokenizer(&header)?;
        let specs = weights::validate_tensor_catalog(&header, &cfg)?;
        // Only a source that declares itself text-only may omit these.
        anyhow::ensure!(
            config.get("vision_enabled") == Some(&serde_json::Value::Bool(false))
                || specs.iter().any(|spec| spec.name.ends_with(".exp_probs_b_vl.bias")),
            "missing the image router biases (layers.*.ffn.gate.bias_vl)"
        );
        Ok(())
    };
    check().map_err(|error| {
        invalid(format!("this source is not a complete Flash-1214 model: {error:#}"))
    })
}

pub(super) fn collect_table<'a>(
    tables: &mut Vec<&'a TensorMeta>,
    meta: &'a TensorMeta,
) -> Result<(), ConvertError> {
    if meta.shape.len() != 2 || meta.shape[0] == 0 || meta.shape[1] == 0 || meta.shape[1] % 32 != 0
    {
        return Err(invalid(format!(
            "{}: Engram table requires nonempty [rows,width], width divisible by 32",
            meta.name
        )));
    }
    tables.push(meta);
    Ok(())
}

pub(super) fn table_plan(
    config: &serde_json::Value,
    mut tables: Vec<&TensorMeta>,
) -> Result<Option<PlanStep>, ConvertError> {
    let config = metadata::text_config(config).map_err(invalid)?;
    let layers = config
        .get("engram_layer_ids")
        .map(|_| metadata::u32_array(config, "engram_layer_ids"))
        .transpose()
        .map_err(invalid)?
        .unwrap_or_default();
    if layers.is_empty() && tables.is_empty() {
        return Ok(None);
    }
    let sizes = metadata::u32_array(config, "engram_num_embeddings").map_err(invalid)?;
    let width = config
        .get("engram_head_dim")
        .and_then(|value| value.as_u64())
        .ok_or_else(|| invalid("missing engram_head_dim"))? as usize;
    // Configuration order is the hash-offset order, not source or numeric
    // layer order. Remove each member once so duplicates cannot alias rows.
    let mut ordered = Vec::with_capacity(layers.len());
    for &layer in &layers {
        let index = tables.iter()
            .position(|meta| layer_suffix(&meta.name).map(|parts| parts.0) == Some(layer as usize))
            .ok_or_else(|| invalid(format!("missing layers.{layer}.engram.embed.weight")))?;
        ordered.push(tables.remove(index));
    }
    if let Some(extra) = tables.first() {
        return Err(invalid(format!("{} is not a configured Engram layer", extra.name)));
    }
    let tables = ordered;
    if sizes.len() != layers.len() {
        return Err(invalid(
            "Engram table sizes must cover every configured layer",
        ));
    }
    let mut total_rows = 0usize;
    for ((meta, &layer), &rows) in tables.iter().zip(&layers).zip(&sizes) {
        if layer_suffix(&meta.name).unwrap().0 != layer as usize
            || meta.shape != [rows as usize, width]
        {
            return Err(invalid(format!(
                "{} shape/layer differs from Engram configuration",
                meta.name
            )));
        }
        if meta.source_dtype != tables[0].source_dtype {
            return Err(invalid("Engram tables have inconsistent source dtypes"));
        }
        total_rows = total_rows
            .checked_add(rows as usize)
            .ok_or_else(|| invalid("Engram total row count overflow"))?;
    }
    total_rows
        .checked_mul(width)
        .ok_or_else(|| invalid("Engram shape product overflow"))?;
    Ok(Some(PlanStep::Concatenated {
        gguf_name: "per_layer_token_embd.weight".into(),
        gguf_shape: vec![width, total_rows],
        source_dtype: tables[0].source_dtype,
        layer_index: None,
        member_hf_names: tables.iter().map(|meta| meta.name.clone()).collect(),
    }))
}
