//! Runtime architecture registrations and their allocation-bounded admission.
//!
//! The Hub resolver consumes these callbacks; it does not maintain its own
//! architecture whitelist. A filename or publisher label grants no capability.

use anyhow::{bail, Result};
use mlx_native::gguf::GgufFile;

use crate::input::hf_download::gguf_set::HubGgufSet;

#[derive(Clone, Copy)]
enum Admission {
    File(fn(&GgufFile) -> Result<()>),
    Set(fn(&GgufFile, &HubGgufSet) -> Result<()>),
}

pub(crate) struct RuntimeContract {
    pub(crate) architecture: &'static str,
    admission: Option<Admission>,
}

const CONTRACTS: &[RuntimeContract] = &[
    RuntimeContract {
        architecture: "gemma4",
        admission: Some(Admission::File(super::models::gemma4::admission::validate)),
    },
    RuntimeContract {
        architecture: "qwen35",
        admission: Some(Admission::File(validate_qwen)),
    },
    RuntimeContract {
        architecture: "qwen35moe",
        admission: Some(Admission::File(validate_qwen)),
    },
    RuntimeContract {
        architecture: "deepseek4",
        // The existing loader owns this forward graph. Its complete bounded
        // hosted contract has not been established; do not imply otherwise.
        admission: None,
    },
    RuntimeContract {
        architecture: super::models::deepseek4::ARCH_DEEPSEEK41,
        admission: Some(Admission::Set(super::models::deepseek4::admission::validate)),
    },
];

pub(crate) fn runtime_contract(architecture: &str) -> Option<&'static RuntimeContract> {
    CONTRACTS
        .iter()
        .find(|entry| entry.architecture == architecture)
}

impl RuntimeContract {
    pub(crate) fn supports_hosted(&self) -> bool {
        self.admission.is_some()
    }

    pub(crate) fn requires_hosted_set(&self) -> bool {
        matches!(self.admission, Some(Admission::Set(_)))
    }

    pub(crate) fn validate_hosted(&self, gguf: &GgufFile) -> Result<()> {
        match self.admission {
            Some(Admission::File(validate)) => validate(gguf),
            Some(Admission::Set(_)) => bail!(
                "architecture {:?} requires the complete locked hosted GGUF set",
                self.architecture
            ),
            None => bail!(
                "architecture {:?} has no complete bounded runtime admission contract",
                self.architecture
            ),
        }
    }

    pub(crate) fn validate_before_load(&self, gguf: &GgufFile) -> Result<()> {
        // Local split bundles have no Hub authority. Their loader checks the
        // generation, profile and actual configured load reservation instead.
        if let Some(Admission::File(validate)) = self.admission {
            validate(gguf)?;
        }
        Ok(())
    }
}

fn validate_qwen(gguf: &GgufFile) -> Result<()> {
    super::models::qwen35::admission::validate_qwen_runtime_admission(gguf)
        .map_err(anyhow::Error::msg)
}

pub(crate) fn validate_hosted(gguf: &GgufFile) -> Result<()> {
    let architecture = gguf.metadata_string("general.architecture").unwrap_or("");
    let contract = runtime_contract(architecture).ok_or_else(|| {
        anyhow::anyhow!("architecture {architecture:?} has no registered primary serving runtime")
    })?;
    contract.validate_hosted(gguf)
}

pub(crate) fn validate_hosted_set(gguf: &GgufFile, set: &HubGgufSet) -> Result<()> {
    let arch = gguf.metadata_string("general.architecture").unwrap_or("");
    match runtime_contract(arch).and_then(|contract| contract.admission) {
        Some(Admission::Set(validate)) => validate(gguf, set),
        _ => bail!("architecture {arch:?} has no complete hosted split-set admission contract"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn hosted_resolution_kata_unknown_architecture_is_never_approximated() {
        assert!(super::runtime_contract("gemma4-assistant").is_none());
        assert!(super::runtime_contract("anything-else").is_none());
        assert!(super::runtime_contract("gemma4").is_some());
    }
}
