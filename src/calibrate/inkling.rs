//! ADR-070 I2: Inkling 2 Mini runs its 24 layers in 48 passes. Each pass gets
//! a direction of its own; the passes of one layer are never averaged.
use super::{
    span::{self, Layered},
    CalibrateConfig,
};
use crate::{
    core::inkling_encoding::{Chat, InklingTokenizer, ASSISTANT, TEXT},
    inference::{
        glp::{
            checkpoint, discovery::read_inkling_glp, envelope::Coordinates, GlpHookPoint,
        },
        models::inkling2_loop::forward::{validate_public, Calibration, Worker},
    },
};
use anyhow::{ensure, Context, Result};
use mlx_native::{gguf::GgufFile, MlxDevice};

struct Reader<'a> {
    tokenizer: InklingTokenizer,
    hook: GlpHookPoint,
    /// Empty only while a GLP file is bound, or after that failed.
    model: Option<Calibration<'a>>,
}

impl Reader<'_> {
    /// The chat prompt up to where the answer begins, thinking off.
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let messages =
            serde_json::value::to_raw_value(&[serde_json::json!({"role": "user", "content": text})])?;
        let mut chat = Chat::from_history(&messages, None)?;
        chat.prepare_completion(0., false)?;
        let mut ids = self.tokenizer.render(&chat, &[])?.ids;
        ids.extend([ASSISTANT, TEXT]);
        Ok(ids)
    }
}

impl Layered for Reader<'_> {
    fn states(&mut self, text: &str) -> Result<Vec<Vec<f32>>> {
        let ids = self.encode(text)?;
        let model = self.model.as_mut().context("no Inkling model")?;
        model.passes(&ids, self.hook)
    }

    fn logits(&mut self, text: &str, glp: Option<(&[u8], f32)>) -> Result<Vec<f32>> {
        let ids = self.encode(text)?;
        let mut model = self.model.take().context("no Inkling model")?;
        if let Some((bytes, dose)) = glp {
            model = model.bind(read_inkling_glp(bytes, Some(dose))?)?;
        }
        self.model.insert(model).scores(&ids)
    }
}

pub(super) fn calibrate(cfg: &CalibrateConfig, file: &GgufFile) -> Result<()> {
    crate::serve::api::inkling::check_gate()?;
    let sites = [cfg.hook_point, cfg.capture_site.map(|site| site.as_hook_point())];
    let hook = sites
        .into_iter()
        .flatten()
        .next()
        .unwrap_or(GlpHookPoint::ResidualStreamPostLayer);
    ensure!(
        sites.into_iter().flatten().all(|site| site == hook),
        "Inkling is steered where it is measured; give --hook-point and --capture-site the same value"
    );
    ensure!(
        cfg.refusal_prefix.is_none()
            && cfg.compliance_prefix == CalibrateConfig::default().compliance_prefix,
        "Inkling is calibrated from prompts alone; it takes no refusal or compliance prefix"
    );
    ensure!(cfg.alpha.is_finite() && cfg.alpha > 0.0, "calibration needs a positive --alpha");
    validate_public(file)?;
    let tokenizer = InklingTokenizer::from_gguf(file)?;
    let finding = checkpoint::identify(file)?;
    eprintln!("[calibrate] {}", finding.text);
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let model = Calibration::load(&worker, &cfg.model, file)?;
    let target = span::Target {
        family: crate::arch::entries::inkling2_loop::ENTRY.arch,
        hook,
        streams: None,
        checkpoint: finding.label(),
        passes: Some(Coordinates::inkling_visits()),
    };
    let mut reader = Reader { tokenizer, hook, model: Some(model) };
    span::run(cfg, &mut reader, &target)
}
