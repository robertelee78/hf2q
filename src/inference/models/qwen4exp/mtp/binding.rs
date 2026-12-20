use super::{Fingerprint, VerifiedSet, Weight};
use crate::arch::entries::qwen4exp::ENTRY;
use crate::core::qwen4_encoding::TOKENIZER_FILES;
use crate::input::hf_download::qwen4::REVISION;
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    #[error("native Qwen4 MTP cannot bind an external draft")]
    DraftKind,
    #[error("wrong Qwen4 MoE architecture or profile")]
    Architecture,
    #[error("wrong native MTP revision or payload")]
    Revision,
    #[error("wrong Qwen4 target or split identity")]
    Target,
    #[error("wrong native MTP capture site or width")]
    Capture,
    #[error("wrong Qwen4 token map or token outside vocabulary")]
    TokenMap,
    #[error("wrong Qwen4 successor embedding width")]
    Embedding,
    #[error("Qwen4 MTP mapping exceeds admission")]
    Placement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DraftKind {
    NativeMtp,
    DFlash2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum CaptureSite {
    /// Decoder index is zero-based. Capture the *writer output*, before
    /// applying the target's learned final HC mixer.
    PreFinalMixer {
        after_layer: usize,
    },
    PostMixer,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Descriptor {
    pub kind: DraftKind,
    pub architecture: String,
    pub profile: String,
    pub revision: String,
    pub model_set: Fingerprint,
    pub target_payload: Fingerprint,
    pub draft_payload: Fingerprint,
    pub token_map: Fingerprint,
    pub hidden: usize,
    pub block: usize,
    pub capture: CaptureSite,
    pub capture_width: usize,
}

impl Descriptor {
    pub(super) fn inspect(set: &VerifiedSet) -> Result<Self> {
        let text = set.text();
        let profile = text
            .metadata_string("hf2q.qwen4.profile")
            .context(Refusal::Architecture)?;
        ensure!(profile == set.profile.name(), Refusal::Architecture);
        let revision = set.profile.pick(REVISION, "adr069-b2");
        let pins = set.profile.pins().context(Refusal::Architecture)?;
        let field = |key| {
            text.metadata_u32(key)
                .map(|n| n as usize)
                .context(Refusal::Architecture)
        };
        let block = field("qwen4exp.block_count")? - field("qwen4exp.nextn_predict_layers")?;
        let hidden = field("qwen4exp.embedding_length")?;
        let streams = field("qwen4exp.hyper_connection.count")?;
        let (target_payload, draft_payload) = set.payloads()?;
        ensure!(hex::encode(target_payload) == pins.0, Refusal::Target);
        ensure!(hex::encode(draft_payload) == pins.1, Refusal::Revision);

        // All three original members were identity-checked by VerifiedSet.
        // Bind the actual ranks, regex, reserved spellings and both stop IDs.
        let mut token_map = Sha256::new();
        for (_, key) in TOKENIZER_FILES {
            let value = text.metadata_string(key).context(Refusal::TokenMap)?;
            token_map.update((value.len() as u64).to_le_bytes());
            token_map.update(value);
        }
        Ok(Self {
            kind: DraftKind::NativeMtp,
            architecture: ENTRY.hf_architecture.into(),
            profile: profile.into(),
            revision: revision.into(),
            model_set: set.identity(),
            target_payload,
            draft_payload,
            token_map: token_map.finalize().into(),
            hidden,
            block,
            capture: CaptureSite::PreFinalMixer {
                after_layer: block - 1,
            },
            capture_width: streams * hidden,
        })
    }

    pub(super) fn name(&self, role: Weight) -> String {
        format!("blk.{}.{}", self.block, role.suffix())
    }

    pub(super) fn check(&self, expected: &Self) -> Result<()> {
        ensure!(self.kind == expected.kind, Refusal::DraftKind);
        ensure!(
            self.architecture == expected.architecture
                && self.profile == expected.profile
                && self.block == expected.block
                && self.hidden == expected.hidden,
            Refusal::Architecture
        );
        ensure!(
            self.revision == expected.revision && self.draft_payload == expected.draft_payload,
            Refusal::Revision
        );
        ensure!(
            self.model_set == expected.model_set && self.target_payload == expected.target_payload,
            Refusal::Target
        );
        ensure!(self.token_map == expected.token_map, Refusal::TokenMap);
        ensure!(
            self.capture == expected.capture && self.capture_width == expected.capture_width,
            Refusal::Capture
        );
        Ok(())
    }

    pub(crate) fn fingerprint(&self) -> Result<Fingerprint> {
        let mut hash = Sha256::new();
        hash.update(b"hf2q.qwen4exp.native-mtp.bf16.v1");
        serde_json::to_writer(&mut hash, self)?;
        Ok(hash.finalize().into())
    }
}
