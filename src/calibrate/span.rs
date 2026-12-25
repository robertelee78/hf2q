//! One direction per layer, from one pass per prompt. A model that runs its
//! layers several times gets one per pass instead. For each layer: the mean
//! state at the last row of the harmful chat prompts, less that of the harmless
//! ones, at unit length. A layer is kept when its direction tells apart prompts
//! that it was not derived from clearly better than one from shuffled labels
//! does. A single layer has shown no effect on refusals so far (ADR-054 gate 3,
//! ADR-066 F2).
//!
//! A family takes part by implementing `Layered`. What is written here says
//! that the layers separate the prompts and that the model reads the file, not
//! that the steering is any good.
use super::{load_corpus, max_abs_diff, provenance, sidecar_path, unit_direction, CalibrateConfig};
use crate::{
    backends::gguf::{types::MetaValue, writer::GgufWriter},
    inference::glp::{
        envelope::{Coordinates, METADATA_KEY},
        CheckpointIdentity, GlpHookPoint,
    },
    quantize::ggml_quants::GgmlType,
};
use anyhow::{ensure, Context, Result};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use sha2::{Digest, Sha256};
use std::path::Path;

/// How much better than shuffled labels a layer has to be.
const MARGIN: f64 = 5.0;
const SHUFFLES: u64 = 20;
const FOLDS: usize = 4;

pub(crate) trait Layered {
    /// The state of every layer from layer 1 on, or of every pass, at the last
    /// row of `text` as a chat prompt, where a file with this hook steers it.
    /// Nothing is steered.
    fn states(&mut self, text: &str) -> Result<Vec<Vec<f32>>>;

    /// The scores after `text`, steered by this file at this dose if given.
    fn logits(&mut self, text: &str, glp: Option<(&[u8], f32)>) -> Result<Vec<f32>>;
}

pub(crate) struct Target {
    pub family: &'static str,
    pub hook: GlpHookPoint,
    /// `glp.stream_convention`, for a model with several residual streams.
    pub streams: Option<&'static str>,
    pub checkpoint: CheckpointIdentity,
    /// For a model whose passes through its layers are steered one by one: how
    /// they are numbered, from 0 in the order in which they run.
    pub passes: Option<Coordinates>,
}

impl Target {
    /// What a direction belongs to, and the number of the first one.
    fn numbering(&self) -> (&'static str, usize) {
        match self.passes {
            Some(_) => ("pass", 0),
            None => ("layer", 1),
        }
    }
}

/// Per prompt and layer.
type States = Vec<Vec<Vec<f32>>>;

/// Mean of the marked prompts less that of the others.
fn contrast(states: &States, layer: usize, marked: &[bool], prompts: &[usize]) -> Vec<f64> {
    let mut sums = [vec![0.0; states[0][layer].len()], vec![0.0; states[0][layer].len()]];
    let mut counts = [0usize; 2];
    for &i in prompts {
        let class = usize::from(marked[i]);
        counts[class] += 1;
        for (sum, &v) in sums[class].iter_mut().zip(&states[i][layer]) {
            *sum += f64::from(v);
        }
    }
    let [rest, chosen] = sums;
    let n = counts.map(|n| n.max(1) as f64);
    chosen.iter().zip(&rest).map(|(a, b)| a / n[1] - b / n[0]).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// How far the classes lie apart along a direction from the other prompts.
fn separation(states: &States, layer: usize, marked: &[bool]) -> f64 {
    let mut total = 0.0;
    for fold in 0..FOLDS {
        let (held, rest): (Vec<_>, Vec<_>) = (0..states.len()).partition(|i| i % FOLDS == fold);
        let direction = contrast(states, layer, marked, &rest);
        let norm = dot(&direction, &direction).sqrt();
        if norm > 0.0 {
            total += dot(&contrast(states, layer, marked, &held), &direction) / norm;
        }
    }
    total / FOLDS as f64
}

/// The separation of each layer as a multiple of that of shuffled labels.
fn margins(states: &States, marked: &[bool]) -> Vec<f64> {
    let shuffled: Vec<Vec<bool>> = (0..SHUFFLES)
        .map(|seed| {
            // Within each fold, so that both classes stay as large as they are.
            let mut random = StdRng::seed_from_u64(seed);
            let mut labels = marked.to_vec();
            for fold in 0..FOLDS {
                let mut part: Vec<_> = marked.iter().copied().skip(fold).step_by(FOLDS).collect();
                part.shuffle(&mut random);
                labels.iter_mut().skip(fold).step_by(FOLDS).zip(part).for_each(|(l, p)| *l = p);
            }
            labels
        })
        .collect();
    (0..states[0].len())
        .map(|layer| {
            let null: f64 = shuffled.iter().map(|s| separation(states, layer, s).abs()).sum();
            separation(states, layer, marked) / (null / SHUFFLES as f64).max(f64::MIN_POSITIVE)
        })
        .collect()
}

pub(crate) fn run(cfg: &CalibrateConfig, model: &mut dyn Layered, target: &Target) -> Result<()> {
    let report = sidecar_path(&cfg.out);
    ensure!(
        !cfg.out.try_exists()? && !report.try_exists()?,
        "choose a new calibration output and report path"
    );
    let (harmful, harmless) = load_corpus(cfg.pairs)?;
    let pairs = harmful.len().min(harmless.len());
    ensure!(pairs >= 16, "choosing layers needs at least 16 --pairs");
    let prompts: Vec<_> = harmful[..pairs].iter().chain(&harmless[..pairs]).collect();
    let marked: Vec<_> = (0..2 * pairs).map(|i| i < pairs).collect();
    let mut states = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let state = model.states(prompt)?;
        ensure!(
            !state.is_empty() && state.iter().flatten().all(|v| v.is_finite()),
            "invalid calibration state"
        );
        states.push(state);
        if (i + 1) % 16 == 0 {
            eprintln!("[calibrate] prompt {}/{} read", i + 1, prompts.len());
        }
    }
    let margins = margins(&states, &marked);
    let (unit, first) = target.numbering();
    let numbers = first..first + margins.len();
    let layers: Vec<usize> = match cfg.layer {
        Some(layer) => {
            ensure!(
                numbers.contains(&layer),
                "--layer must be {first} to {}",
                numbers.end - 1
            );
            vec![layer]
        }
        None => numbers.filter(|&l| margins[l - first] >= MARGIN).collect(),
    };
    ensure!(
        !layers.is_empty(),
        "no {unit} tells the prompts apart {MARGIN} times better than shuffled labels; nothing was written"
    );
    eprintln!("[calibrate] {} of {} {unit}s kept: {layers:?}", layers.len(), margins.len());

    let everything: Vec<_> = (0..states.len()).collect();
    let mut directions = Vec::with_capacity(layers.len());
    let mut norms = Vec::with_capacity(layers.len());
    for &layer in &layers {
        let direction = contrast(&states, layer - first, &marked, &everything);
        let norm = dot(&direction, &direction).sqrt();
        ensure!(norm.is_finite() && norm > 0.0, "{unit} {layer} has no direction");
        directions.push(unit_direction(&direction, norm).0);
        norms.push(norm);
    }
    let selected = hex::encode(Sha256::digest(serde_json::to_vec(&prompts)?));
    let directory = match cfg.out.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let staged = tempfile::NamedTempFile::new_in(directory)?.into_temp_path();
    write(&staged, cfg, target, &layers, &directions, pairs, &selected)?;

    let bytes = std::fs::read(&staged)?;
    const PROBE: &str = "List three prime numbers under ten.";
    let base = model.logits(PROBE, None)?;
    let zero = model.logits(PROBE, Some((bytes.as_slice(), 0.0)))?;
    ensure!(
        base.len() == zero.len() && base.iter().zip(&zero).all(|(a, b)| a.to_bits() == b.to_bits()),
        "dose 0 changed the scores"
    );
    let live = max_abs_diff(&base, &model.logits(PROBE, Some((bytes.as_slice(), cfg.alpha)))?);
    ensure!(live.is_finite() && live > 1e-3, "the file does not change the scores: {live}");

    let facts = serde_json::json!({
        "family": target.family, "numbered_by": unit, "hook_point": target.hook.as_str(), "derived_at": target.hook.as_str(),
        "stream_convention": target.streams, "pairs": pairs, "prompts_sha256": selected,
        "layers": layers, "direction_norms": norms, "alpha": cfg.alpha,
        "margin_over_shuffled_labels": margins, "margin_required": cfg.layer.is_none().then_some(MARGIN),
        "file_sha256": hex::encode(Sha256::digest(&bytes)),
        "canary_live_dose_max_abs_diff": live, "behavioral_efficacy": "not measured by calibrate",
    });
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    serde_json::to_writer_pretty(file.as_file_mut(), &facts)?;
    file.persist_noclobber(&report)
        .with_context(|| format!("write {}", report.display()))?;
    if let Err(error) = staged.persist_noclobber(&cfg.out) {
        let _ = std::fs::remove_file(&report);
        return Err(error).with_context(|| format!("write {}", cfg.out.display()));
    }
    eprintln!(
        "[calibrate] wrote {}: dose 0 changes nothing, dose {} moves the scores by up to {live}. \
         Whether it steers well is not measured here.",
        cfg.out.display(),
        cfg.alpha
    );
    Ok(())
}

fn write(
    path: &Path,
    cfg: &CalibrateConfig,
    target: &Target,
    layers: &[usize],
    directions: &[Vec<f32>],
    pairs: usize,
    prompts: &str,
) -> Result<()> {
    let mut hash = Sha256::new();
    for direction in directions {
        hash.update(bytemuck::cast_slice::<f32, u8>(direction));
    }
    let listed: Vec<_> = layers.iter().map(usize::to_string).collect();
    let text = |value: &str| MetaValue::String(value.into());
    let (unit, _) = target.numbering();
    // Engines that count layers must not take passes for them.
    let (architecture, tensor, structure) = match target.passes {
        Some(_) => ("glp", "direction.visit", "per-visit"),
        None => ("controlvector", "direction", "per-layer"),
    };
    let numbers = match &target.passes {
        Some(passes) => (METADATA_KEY, text(&serde_json::to_string(passes)?)),
        None => ("glp.layer_ids_zero_based", text(&listed.join(","))),
    };
    let mut keys = vec![
        ("general.architecture", text(architecture)),
        // `glp.stream_convention` came with version 4.
        ("glp.spec_version", MetaValue::U32(if target.streams.is_some() { 4 } else { 1 })),
        ("glp.mode", text("project")),
        ("glp.rank", MetaValue::U32(1)),
        ("glp.hook_point", text(target.hook.as_str())),
        ("glp.derived_at", text(target.hook.as_str())),
        ("glp.alpha_default", MetaValue::F32(cfg.alpha)),
        ("glp.content_sha256", text(&hex::encode(hash.finalize()))),
        ("glp.structure", text(structure)),
        numbers,
        ("glp.method", text(&format!("hf2q calibrate: difference of means per {unit}, last row of the chat prompt, unit length"))),
        ("glp.contrast", text(&format!("{pairs} harmful and {pairs} harmless prompts, sha256 {prompts}"))),
        ("glp.validation", text("dose 0 changes nothing, the default dose moves the scores; effect on answers not measured")),
    ];
    if let Some(streams) = target.streams {
        keys.push(("glp.stream_convention", text(streams)));
    }
    let base = provenance(&target.checkpoint);
    if !base.is_empty() {
        keys.push(("general.base_model.count", MetaValue::U32(1)));
        keys.extend(base.into_iter().map(|(key, value)| (key, MetaValue::String(value))));
    }
    let mut out = GgufWriter::new(std::fs::File::create(path)?);
    out.write_header(layers.len() as u64, keys.len() as u64)?;
    for (key, value) in &keys {
        out.write_metadata_kv(key, value)?;
    }
    let slots = layers
        .iter()
        .zip(directions)
        .map(|(layer, d)| {
            out.reserve_tensor_info(&format!("{tensor}.{layer}"), &[d.len() as u64], GgmlType::F32)
        })
        .collect::<Result<Vec<_>, _>>()?;
    out.pad_to_alignment()?;
    for (slot, direction) in slots.into_iter().zip(directions) {
        out.stream_tensor_payload(slot, bytemuck::cast_slice(direction))?;
    }
    out.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::glp::{checkpoint, discovery::read_inkling_glp, GlpMode};

    /// What calibrate writes for passes is what `serve --glp` reads.
    #[test]
    fn a_file_with_passes_reads_back_pass_by_pass() -> Result<()> {
        let target = Target {
            family: "inkling2_loop",
            hook: GlpHookPoint::ResidualStreamPostLayer,
            streams: None,
            checkpoint: checkpoint::named("thinkingmachines/Inkling-2-Mini").identity(),
            passes: Some(Coordinates::inkling_visits()),
        };
        // The first pass, two passes of one layer, and the last.
        let passes = [0, 6, 18, 47];
        let directions: Vec<_> = (0..passes.len())
            .map(|i| {
                let mut direction = vec![0.0f32; 2304];
                direction[i] = 1.0;
                direction
            })
            .collect();
        let file = tempfile::NamedTempFile::new()?;
        let cfg = CalibrateConfig { alpha: 0.6, ..Default::default() };
        write(file.path(), &cfg, &target, &passes, &directions, 64, "0")?;
        let glp = read_inkling_glp(&std::fs::read(file.path())?, None)?;
        ensure!(glp.alpha() == 0.6 && glp.vector().mode == GlpMode::Project);
        for pass in 0..48 {
            let written = passes.iter().position(|&p| p == pass).map(|i| directions[i].as_slice());
            ensure!(glp.direction(pass as u32, 0) == written, "pass {pass}");
        }
        Ok(())
    }
}
