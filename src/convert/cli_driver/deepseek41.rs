//! V4.1 table planning stays outside the legacy architecture driver.
use super::*;
use crate::convert::arch::deepseek41::{layer_suffix, metadata};

fn invalid(detail: impl Into<String>) -> ConvertError {
    ConvertError::Source(SourceError::InvalidDeepseek41(detail.into()))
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
    if layers.len() != tables.len() {
        return Err(invalid(
            "configured Engram table count differs from source tables",
        ));
    }
    if layers.is_empty() {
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
            .ok_or_else(|| invalid(format!("missing or duplicate Engram layer {layer}")))?;
        ordered.push(tables.remove(index));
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
