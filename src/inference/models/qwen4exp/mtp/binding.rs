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

// Generation-independent C2 value pins for the B1 revision and reviewed B2
// source. SHA256 over sorted GGUF name || NUL || lowercase payload SHA256.
// Hash the verified physical values, not declared source names or shard zero.
// C2 separately verifies the exact typed geometry, controls and canonical
// headers. Split identity additionally distinguishes two publications.
const B1: (&str, &str) = (
    "b425792a59af0a5604f120c8740a26ab30e98d565c055099e1d3c2c3b876a937",
    "1edd05ff503fd332d18876914644c6502ca09598944c306fca253e3c6c993a35",
);
const B2: (&str, &str) = (
    "1f46319fdd12bd649243836a93975f977550d3193ca5c95bca938a86724712fc",
    "131e72eb5427d21bacab04e5d030e3d6d128589d9874287587a39da2538a51be",
);

impl Descriptor {
    pub(super) fn inspect(set: &VerifiedSet) -> Result<Self> {
        let text = set.text();
        let profile = text
            .metadata_string("hf2q.qwen4.profile")
            .context(Refusal::Architecture)?;
        let (revision, pins) = match profile {
            "qwen4exp-bf16" => (REVISION, B1),
            "qwen4exp-b2-bf16" => ("adr069-b2", B2),
            _ => return Err(Refusal::Architecture.into()),
        };
        let field = |key| {
            text.metadata_u32(key)
                .map(|n| n as usize)
                .context(Refusal::Architecture)
        };
        let block = field("qwen4exp.block_count")? - field("qwen4exp.nextn_predict_layers")?;
        let hidden = field("qwen4exp.embedding_length")?;
        let streams = field("qwen4exp.hyper_connection.count")?;
        let prefix = format!("blk.{block}.");
        let mut names = text.tensor_names();
        names.sort_unstable();
        let mut target = Sha256::new();
        let mut draft = Sha256::new();
        for name in names {
            let hash = if name.starts_with(&prefix) {
                &mut draft
            } else {
                &mut target
            };
            hash.update(name);
            hash.update([0]);
            hash.update(
                set.tensor_sha256(name)
                    .context("missing verified tensor digest")?,
            );
        }
        let target_payload: Fingerprint = target.finalize().into();
        let draft_payload: Fingerprint = draft.finalize().into();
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
