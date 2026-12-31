use super::wire::{Value, Wire};
use super::{fail, Clamp, Coordinate, Error, Hook, Mode, Row, StandardGlp, Stream};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

type Metadata = BTreeMap<String, Value>;

fn text<'a>(metadata: &'a Metadata, key: &str) -> Result<Option<&'a str>, Error> {
    match metadata.get(key) {
        None => Ok(None),
        Some(Value::Str(value)) => Ok(Some(value)),
        Some(_) => fail(format!("{key} must be a GGUF string")),
    }
}
fn uint(metadata: &Metadata, key: &str) -> Result<Option<u32>, Error> {
    match metadata.get(key) {
        None => Ok(None),
        Some(Value::U32(value)) => Ok(Some(*value)),
        Some(_) => fail(format!("{key} must be GGUF uint32")),
    }
}
fn boolean(metadata: &Metadata, key: &str) -> Result<Option<bool>, Error> {
    match metadata.get(key) {
        None => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => fail(format!("{key} must be GGUF bool")),
    }
}
fn float(metadata: &Metadata, key: &str) -> Result<Option<f32>, Error> {
    match metadata.get(key) {
        None => Ok(None),
        Some(Value::F32(value)) if value.is_finite() => Ok(Some(*value)),
        Some(_) => fail(format!("{key} must be finite GGUF float32")),
    }
}
fn digest(metadata: &Metadata, key: &str) -> Result<Option<String>, Error> {
    text(metadata, key)?
        .map(|value| {
            if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return fail(format!("{key} must be a 64-hex SHA-256 digest"));
            }
            Ok(value.to_ascii_lowercase())
        })
        .transpose()
}
fn number(value: &str, key: &str) -> Result<f32, Error> {
    value
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| Error::Conformance(format!("{key} contains a nonfinite or invalid float32")))
}
fn index(value: &str, key: &str) -> Result<u32, Error> {
    if value.is_empty()
        || (value.len() > 1 && value.starts_with('0'))
        || !value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return fail(format!(
            "{key:?} requires canonical unsigned decimal coordinates"
        ));
    }
    value
        .parse()
        .map_err(|_| Error::Conformance(format!("{key:?} coordinate exceeds uint32")))
}
fn coordinate(value: &str, rank: u32, key: &str, tensor: bool) -> Result<Coordinate, Error> {
    let mut parts = value.split('.');
    let layer = index(parts.next().unwrap_or(""), key)?;
    let suffix = parts.next();
    let direction = match suffix {
        Some(value) => index(value, key)?,
        None => 0,
    };
    if parts.next().is_some()
        || direction >= rank
        || (tensor && suffix.is_some() && direction == 0)
        || (!tensor && ((rank > 1) != suffix.is_some()))
    {
        return fail(format!(
            "{key:?} has an invalid rank-{rank} coordinate {value:?}"
        ));
    }
    Ok(Coordinate { layer, direction })
}
fn coordinate_values(
    metadata: &Metadata,
    key: &str,
    rank: u32,
) -> Result<BTreeMap<Coordinate, f32>, Error> {
    let mut result = BTreeMap::new();
    if let Some(value) = text(metadata, key)? {
        if value.trim().is_empty() {
            return fail(format!("{key} must not be empty"));
        }
        for entry in value.split(',') {
            let (position, value) = entry.trim().split_once(':').ok_or_else(|| {
                Error::Conformance(format!("{key} requires coordinate:value entries"))
            })?;
            let position = coordinate(position.trim(), rank, key, false)?;
            if result.insert(position, number(value, key)?).is_some() {
                return fail(format!("duplicate {key} coordinate"));
            }
        }
    }
    Ok(result)
}
fn layer_values(metadata: &Metadata) -> Result<BTreeMap<u32, f32>, Error> {
    let key = "glp.layer_scales";
    let mut result = BTreeMap::new();
    if let Some(value) = text(metadata, key)? {
        if value.trim().is_empty() {
            return fail(format!("{key} must not be empty"));
        }
        for entry in value.split(',') {
            let (layer, value) = entry
                .trim()
                .split_once(':')
                .ok_or_else(|| Error::Conformance(format!("{key} requires L:m entries")))?;
            let layer = index(layer.trim(), key)?;
            if result.insert(layer, number(value, key)?).is_some() {
                return fail("duplicate glp.layer_scales layer");
            }
        }
    }
    Ok(result)
}
/// `3-5, 9` for {3, 4, 5, 9}.
fn spans(layers: &BTreeSet<u32>) -> String {
    let mut spans: Vec<(u32, u32)> = Vec::new();
    for &layer in layers {
        match spans.last_mut() {
            Some((_, last)) if *last + 1 == layer => *last = layer,
            _ => spans.push((layer, layer)),
        }
    }
    let text = |(first, last)| if first == last { format!("{first}") } else { format!("{first}-{last}") };
    spans.into_iter().map(text).collect::<Vec<_>>().join(", ")
}
/// Does the file's own list of layers contradict its direction tensors? In
/// every version `direction.N` belongs to layer N of the list, without an
/// offset. `Ok(false)` when the list is there but is not a list of numbers.
pub(super) fn layer_list(metadata: &Metadata, found: &BTreeSet<u32>) -> Result<bool, String> {
    let key = "glp.layer_ids_zero_based";
    let listed: BTreeSet<u32> = match metadata.get(key) {
        None => return Ok(true),
        Some(Value::Str(list)) => match list.split(',').map(|id| id.trim().parse()).collect() {
            Ok(listed) => listed,
            Err(_) => return Ok(false),
        },
        Some(_) => return Ok(false),
    };
    if listed == *found {
        return Ok(true);
    }
    Err(format!(
        "the file contradicts itself: {key} lists layers {}, but its directions are for layers {}",
        spans(&listed),
        spans(found)
    ))
}
fn minimum(metadata: &Metadata, key: &str, version: u32, required: u32) -> Result<(), Error> {
    if metadata.contains_key(key) && version < required {
        return fail(format!("{key} requires glp.spec_version >= {required}"));
    }
    Ok(())
}
fn dot(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

pub(super) fn decode(bytes: &[u8], wire: Wire) -> Result<StandardGlp, Error> {
    let metadata = &wire.metadata;
    let legacy = !metadata.keys().any(|key| key.starts_with("glp."));
    let mode = match text(metadata, "glp.mode")? {
        None | Some("add") => Mode::Add,
        Some("project") => Mode::Project,
        Some(value) => {
            return fail(format!(
                "unsupported glp.mode {value:?}; never fall back to add"
            ))
        }
    };
    let version = match uint(metadata, "glp.spec_version")? {
        None if legacy => 1,
        Some(version @ 1..=4) => version,
        None => return fail("glp.spec_version is required for GLP declarations"),
        Some(version) => {
            return fail(format!(
                "unsupported glp.spec_version {version}; recognized versions are 1–4"
            ))
        }
    };
    let hook = match text(metadata, "glp.hook_point")? {
        None if legacy => Hook::ResidualStreamPostLayer,
        Some("residual_stream_post_layer") => Hook::ResidualStreamPostLayer,
        Some("ffn_out_pre_residual") => Hook::FfnOutPreResidual,
        Some("attn_out_pre_residual") => Hook::AttnOutPreResidual,
        Some("hc_fold_pre_engram") if version >= 3 => Hook::HcFoldPreEngram,
        Some("hc_fold_pre_engram") => {
            return fail("hc_fold_pre_engram requires glp.spec_version >= 3")
        }
        None => return fail("glp.hook_point is required; refusing to guess the apply site"),
        Some(value) => return fail(format!("unrecognized glp.hook_point {value:?}")),
    };
    let derived_at = text(metadata, "glp.derived_at")?.map(str::to_owned);
    if derived_at.as_deref() == Some("") {
        return fail("glp.derived_at must not be empty");
    }
    let alpha_default =
        float(metadata, "glp.alpha_default")?.or_else(|| (mode == Mode::Add).then_some(1.0));
    let rank = uint(metadata, "glp.rank")?.unwrap_or(1);
    if rank == 0 || rank > 4096 {
        return fail("glp.rank must be in 1..=4096");
    }
    if rank > 1 && version < 2 {
        return fail("rank > 1 requires glp.spec_version >= 2");
    }
    let orthonormal = boolean(metadata, "glp.orthonormal")?;
    if rank > 1 && orthonormal != Some(true) {
        return fail("rank > 1 requires glp.orthonormal=true");
    }
    for key in ["glp.dir_scales", "glp.layer_scales"] {
        minimum(metadata, key, version, 2)?;
    }
    for key in [
        "glp.clamp",
        "glp.stream_convention",
        "glp.layer_biases",
        "glp.probe_sha256",
    ] {
        minimum(metadata, key, version, 4)?;
    }
    for key in ["glp.clamp_tau", "glp.layer_taus"] {
        if metadata.contains_key(key) {
            return fail(format!(
                "{key} is experimental and has no supported upstream core semantics"
            ));
        }
    }
    let dir_scales = match text(metadata, "glp.dir_scales")? {
        None => vec![1.0; rank as usize],
        Some(value) => {
            let values = value
                .split(',')
                .map(|value| number(value, "glp.dir_scales"))
                .collect::<Result<Vec<_>, _>>()?;
            if values.len() != rank as usize {
                return fail("glp.dir_scales must have exactly glp.rank entries");
            }
            values
        }
    };
    let layer_scales = layer_values(metadata)?;
    let clamp = match text(metadata, "glp.clamp")? {
        None | Some("none") => Clamp::None,
        Some("relu") => Clamp::Relu,
        Some(value) => return fail(format!("unrecognized glp.clamp {value:?}")),
    };
    if clamp != Clamp::None && mode != Mode::Project {
        return fail("glp.clamp=relu requires glp.mode=project");
    }
    let stream_convention = match text(metadata, "glp.stream_convention")? {
        None => None,
        Some("single") => Some(Stream::Single),
        Some("mean") => Some(Stream::Mean),
        Some("per_stream") => Some(Stream::PerStream),
        Some("concat") => Some(Stream::Concat),
        Some(value) => return fail(format!("unrecognized glp.stream_convention {value:?}")),
    };
    // The format gives a length back to projected tokens only.
    let keep_norm = super::support::keeps_norm(metadata).map_err(Error::Conformance)?
        && mode == Mode::Project;
    let layer_biases = coordinate_values(metadata, "glp.layer_biases", rank)?;
    let orientation_margins = coordinate_values(metadata, "glp.orientation_margin", rank)?;
    if metadata.contains_key("glp.layer_biases") && mode != Mode::Project {
        return fail("glp.layer_biases requires glp.mode=project");
    }
    if orientation_margins.values().any(|value| *value <= 0.0) {
        return fail("every glp.orientation_margin must be strictly positive");
    }
    let declared_content_sha256 = digest(metadata, "glp.content_sha256")?;
    let declared_probe_sha256 = digest(metadata, "glp.probe_sha256")?;
    let mut directions = BTreeMap::new();
    let mut probes = BTreeMap::new();
    let mut width = None;
    for tensor in &wire.tensors {
        let (suffix, probe) = if let Some(suffix) = tensor.name.strip_prefix("direction.") {
            (suffix, false)
        } else if let Some(suffix) = tensor.name.strip_prefix("probe.") {
            (suffix, true)
        } else {
            return fail(format!(
                "unrecognized standard GLP tensor {:?}",
                tensor.name
            ));
        };
        if probe && (version < 4 || mode != Mode::Project) {
            return fail("probe tensors require glp.spec_version >= 4 and mode=project");
        }
        let coordinate = coordinate(suffix, rank, &tensor.name, true)?;
        if coordinate.layer == 0 && hook != Hook::ResidualStreamPostLayer {
            return fail("direction.0 is only expressible at residual_stream_post_layer");
        }
        match width {
            None => width = Some(tensor.width),
            Some(width) if width != tensor.width => {
                return fail("all GLP direction/probe widths must match")
            }
            _ => {}
        }
        let raw = &bytes[tensor.start..tensor.end];
        let values = raw
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("F32 chunk")))
            .collect::<Vec<_>>();
        if values.iter().any(|value| !value.is_finite()) {
            return fail(format!(
                "tensor {:?} contains nonfinite values",
                tensor.name
            ));
        }
        let norm_squared = dot(&values, &values);
        if (mode == Mode::Project || probe) && norm_squared == 0.0 {
            return fail(format!("tensor {:?} is all zero", tensor.name));
        }
        if !probe && mode == Mode::Project && (norm_squared - 1.0).abs() > 1e-3 {
            return fail(format!(
                "project direction {:?} is not unit norm (squared norm {norm_squared})",
                tensor.name
            ));
        }
        let row = Row {
            coordinate,
            norm: norm_squared.sqrt(),
            sha256: hex::encode(Sha256::digest(raw)),
            values,
        };
        let rows = if probe { &mut probes } else { &mut directions };
        if rows.insert(coordinate, (row, raw)).is_some() {
            return fail("duplicate GLP layer/direction coordinate");
        }
    }
    if directions.is_empty() {
        return fail("no direction tensors found");
    }
    let width = width.expect("nonempty direction inventory");
    let mut layers = BTreeMap::<u32, usize>::new();
    for coordinate in directions.keys() {
        *layers.entry(coordinate.layer).or_default() += 1;
    }
    if layers.values().any(|count| *count != rank as usize) {
        return fail("each steered layer must contain every direction in 0..glp.rank");
    }
    let readable_list = layer_list(metadata, &layers.keys().copied().collect()).map_err(Error::Conformance)?;
    if !probes.is_empty() && !probes.keys().eq(directions.keys()) {
        return fail("probe inventory must exactly match all direction coordinates");
    }
    if probes.is_empty() && declared_probe_sha256.is_some() {
        return fail("orphan glp.probe_sha256 without probe tensors");
    }
    for (key, values) in [
        ("glp.layer_biases", &layer_biases),
        ("glp.orientation_margin", &orientation_margins),
    ] {
        let mut counts = BTreeMap::<u32, usize>::new();
        for coordinate in values.keys() {
            if key == "glp.layer_biases" && !directions.contains_key(coordinate) {
                return fail(format!("{key} names an absent direction"));
            }
            *counts.entry(coordinate.layer).or_default() += 1;
        }
        if key == "glp.layer_biases" && counts.values().any(|count| *count != rank as usize) {
            return fail("glp.layer_biases must cover every row of each listed layer");
        }
    }
    if let Some(alpha) = alpha_default {
        for &layer in layers.keys() {
            let scale = layer_scales.get(&layer).copied().unwrap_or(1.0);
            if dir_scales
                .iter()
                .any(|direction| !(alpha * *direction * scale).is_finite())
            {
                return fail("effective GLP alpha overflows float32");
            }
        }
    }
    let work = (layers.len() as u64)
        .checked_mul(u64::from(rank))
        .and_then(|n| n.checked_mul(u64::from(rank)))
        .and_then(|n| n.checked_mul(width as u64))
        .unwrap_or(u64::MAX);
    if (rank > 1 || !probes.is_empty()) && work > 32_000_000 {
        return fail("GLP basis validation exceeds the 32M component-product budget");
    }
    if rank > 1 {
        for layer in layers.keys() {
            for i in 0..rank {
                for j in 0..=i {
                    let left = &directions[&Coordinate {
                        layer: *layer,
                        direction: i,
                    }]
                        .0
                        .values;
                    let right = &directions[&Coordinate {
                        layer: *layer,
                        direction: j,
                    }]
                        .0
                        .values;
                    if (dot(left, right) - if i == j { 1.0 } else { 0.0 }).abs() > 1e-3 {
                        return fail(format!("non-orthonormal GLP basis at layer {layer}"));
                    }
                }
            }
        }
    }
    if !probes.is_empty() {
        for layer in layers.keys() {
            for i in 0..rank {
                for j in 0..rank {
                    let left = &probes[&Coordinate {
                        layer: *layer,
                        direction: i,
                    }]
                        .0
                        .values;
                    let right = &directions[&Coordinate {
                        layer: *layer,
                        direction: j,
                    }]
                        .0
                        .values;
                    if (dot(left, right) - if i == j { 1.0 } else { 0.0 }).abs() > 1e-3 {
                        return fail(format!(
                            "probe/write biorthogonality error exceeds 1e-3 at layer {layer}"
                        ));
                    }
                }
            }
        }
    }
    let hash = |rows: &mut dyn Iterator<Item = &(Row, &[u8])>| {
        let mut hash = Sha256::new();
        rows.for_each(|(_, raw)| hash.update(raw));
        hex::encode(hash.finalize())
    };
    let content_sha256 = hash(&mut directions.values().chain(probes.values()));
    let probe_sha256 = (!probes.is_empty()).then(|| hash(&mut probes.values()));
    if declared_probe_sha256
        .as_ref()
        .is_some_and(|expected| Some(expected) != probe_sha256.as_ref())
    {
        return fail("glp.probe_sha256 mismatch");
    }
    // A publisher may hash only the directions when a separate hash, checked
    // above, covers the probes.
    if declared_content_sha256.as_ref().is_some_and(|expected| {
        *expected != content_sha256
            && !(declared_probe_sha256.is_some() && *expected == hash(&mut directions.values()))
    }) {
        return fail("glp.content_sha256 does not match grouped numeric tensor payloads");
    }
    let mut warnings = Vec::new();
    let mut warning_codes = Vec::new();
    if derived_at
        .as_deref()
        .is_some_and(|site| site != hook.as_str())
    {
        warnings.push("capture site differs from apply hook; preserve the declared site transfer and validate its dose".into());
        warning_codes.push(super::WarningCode::SiteTransfer);
    }
    if clamp == Clamp::Relu && !metadata.contains_key("glp.orientation_margin") {
        warnings.push("relu row orientation is unattested; tensors alone cannot prove the target contrast sign".into());
        warning_codes.push(super::WarningCode::OrientationUnattested);
    }
    if probes.values().any(|(row, _)| row.norm > 4.0) {
        warnings.push("probe norm exceeds 4; coefficient gain may amplify noise".into());
        warning_codes.push(super::WarningCode::HighProbeGain);
    }
    if hook == Hook::HcFoldPreEngram {
        warnings.push("execution requires the next fold AND paired attention writer; format recognition enables neither".into());
        warning_codes.push(super::WarningCode::PairedFoldWriter);
    }
    if !readable_list {
        warnings.push("glp.layer_ids_zero_based is not a list of layer numbers; the names of the directions decide".into());
    }
    if stream_convention.is_none() {
        warnings.push("stream convention is undeclared; model binding must resolve it (v1–v3 H-wide multi-copy defaults are mean, not per_stream)".into());
        warning_codes.push(super::WarningCode::UnresolvedStream);
    }
    let mut provenance = BTreeMap::new();
    for (key, value) in metadata {
        // Keep producer statements as provenance, never as semantic aliases.
        let json = match value {
            Value::Str(value) => serde_json::Value::String(value.clone()),
            Value::U32(value) => serde_json::json!(value),
            Value::Bool(value) => serde_json::json!(value),
            Value::F32(value) if value.is_finite() => serde_json::json!(value),
            _ => continue,
        };
        provenance.insert(key.clone(), json);
    }
    let mut result = StandardGlp {
        spec_version: version,
        legacy,
        mode,
        hook,
        derived_at,
        width,
        rank,
        alpha_default,
        orthonormal,
        dir_scales,
        layer_scales,
        clamp,
        keep_norm,
        stream_convention,
        layer_biases,
        orientation_margins,
        directions: directions.into_values().map(|(row, _)| row).collect(),
        probes: probes.into_values().map(|(row, _)| row).collect(),
        content_sha256,
        declared_content_sha256,
        probe_sha256,
        file_sha256: hex::encode(Sha256::digest(bytes)),
        policy_sha256: String::new(),
        provenance,
        warnings,
        warning_codes,
    };
    result.seal_policy();
    Ok(result)
}
