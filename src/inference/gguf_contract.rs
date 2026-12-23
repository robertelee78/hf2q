//! Runtime architecture registrations and their allocation-bounded admission.
//!
//! The Hub resolver consumes these callbacks; it does not maintain its own
//! architecture whitelist. A filename or publisher label grants no capability.

use anyhow::Result;
use mlx_native::gguf::GgufFile;

type Admission = fn(&GgufFile) -> Result<()>;

pub(crate) struct RuntimeContract {
    pub(crate) architecture: &'static str,
    /// Header check before a transfer: can this build run these contents?
    /// One file and a complete split set are the same model.
    admission: Admission,
    /// Whether the generic load path repeats it. The V4.1 engine has its own.
    before_load: bool,
}

const CONTRACTS: &[RuntimeContract] = &[
    RuntimeContract {
        architecture: "gemma4",
        admission: super::models::gemma4::admission::validate,
        before_load: true,
    },
    RuntimeContract {
        architecture: "qwen35",
        admission: validate_qwen,
        before_load: true,
    },
    RuntimeContract {
        architecture: "qwen35moe",
        admission: validate_qwen,
        before_load: true,
    },
    RuntimeContract {
        architecture: "deepseek4",
        // Its loader checks the complete tensor catalog and every storage type.
        admission: |_| Ok(()),
        before_load: false,
    },
    RuntimeContract {
        architecture: super::models::deepseek4::ARCH_DEEPSEEK41,
        admission: super::models::deepseek4::admission::validate,
        before_load: false,
    },
];

pub(crate) fn runtime_contract(architecture: &str) -> Option<&'static RuntimeContract> {
    CONTRACTS
        .iter()
        .find(|entry| entry.architecture == architecture)
}

impl RuntimeContract {
    pub(crate) fn validate_before_load(&self, gguf: &GgufFile) -> Result<()> {
        if self.before_load {
            (self.admission)(gguf)?;
        }
        Ok(())
    }
}

fn validate_qwen(gguf: &GgufFile) -> Result<()> {
    super::models::qwen35::admission::validate_qwen_runtime_admission(gguf)
        .map_err(anyhow::Error::msg)
}

/// `gguf` is one file or a merged split set. Neither its publisher nor its
/// name reaches this check.
pub(crate) fn validate_hosted(gguf: &GgufFile) -> Result<()> {
    let architecture = gguf.metadata_string("general.architecture").unwrap_or("");
    if architecture == crate::arch::entries::inkling2_loop::ENTRY.arch {
        anyhow::bail!(crate::arch::entries::inkling2_loop::refusal("hosted serving"));
    }
    let contract = runtime_contract(architecture)
        .ok_or_else(|| anyhow::anyhow!("this build cannot run {architecture:?} models"))?;
    (contract.admission)(gguf)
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
