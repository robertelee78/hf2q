//! ADR-069 D1: the native, appended QSA block. It comes with the model file
//! or in a file of its own. No speculation policy: D2 owns execution.
mod fusion;

pub use fusion::Fusion;

use super::{
    files::{Descriptor, Files},
    layout,
};
use anyhow::{Context, Result};
use half::bf16;
use mlx_native::{DType, MlxBuffer, MlxDevice};
use std::collections::HashMap;

pub struct NativeMtp<'d> {
    device: &'d MlxDevice,
    descriptor: Descriptor,
    weights: HashMap<&'static str, MlxBuffer>,
}

impl<'d> NativeMtp<'d> {
    /// The draft of these files in the graph's precision. The vocabulary
    /// matrices stay with the target graph.
    #[allow(dead_code)] // for runtime drafting, ADR-069 D2
    pub(crate) fn load(files: &Files, device: &'d MlxDevice) -> Result<Self> {
        let draft = files.draft().context("this Qwen4 model has no draft")?;
        let mut weights = HashMap::new();
        for m in layout::draft(draft, files.geometry())? {
            let n = m.rows * m.width;
            let mut value = device.alloc_buffer(n * 2, DType::BF16, m.shape())?;
            m.read(0, value.as_logical_mut_slice::<bf16>()?)?;
            weights.insert(m.key, value);
        }
        Ok(Self {
            device,
            descriptor: files.descriptor().clone(),
            weights,
        })
    }

    pub fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    pub fn weight(&self, key: &str) -> Result<&MlxBuffer> {
        self.weights
            .get(key)
            .with_context(|| format!("missing Qwen4 draft weight {key}"))
    }
}
