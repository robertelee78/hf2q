//! Observed original-source bytes bound to actual native GGUF members.
//! These local seals do not authenticate source, lossless profiles or runtime.
use super::validation::{verify_raw_evidence, Destination};
use super::*;
use crate::convert::source_reader::RawSourceTensorEvidence;
use std::fs::{self, Metadata, OpenOptions};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::PathBuf;

const KIND: &str = "hf2q.split-gguf.stored-evidence";
const SCOPE: &str = "observed_source_bytes_to_split_stored_bytes_v1";

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemberRecord {
    name: String,
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredDestination {
    member_index: usize,
    member_name: String,
    /// Member-local offset relative to this member's data section.
    tensor_offset: u64,
    /// Absolute offset in the named member, never in a concatenated set.
    absolute_payload_offset: u64,
}

// Closed private views keep the legacy evidence types and their wire schemas
// unchanged while refusing unknown fields at every level of the new schema.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservedSourceRegion {
    artifact_id: String,
    absolute_byte_offset: u64,
    byte_len: u64,
    sha256: String,
}
impl From<RawSourceTensorEvidence> for ObservedSourceRegion {
    fn from(value: RawSourceTensorEvidence) -> Self {
        Self {
            artifact_id: value.artifact_id,
            absolute_byte_offset: value.absolute_byte_offset,
            byte_len: value.byte_len,
            sha256: value.sha256,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservedExpert {
    tensor_name: String,
    source_tensor_name: String,
    logical_shape: Vec<usize>,
    expert_index: usize,
    element_offset: usize,
    wire_type: u32,
    source_payload: ObservedSourceRegion,
    source_scales: ObservedSourceRegion,
    output_payload_bytes: usize,
    output_payload_sha256: String,
}
impl From<RawMxfp4ExpertEvidence> for ObservedExpert {
    fn from(value: RawMxfp4ExpertEvidence) -> Self {
        Self {
            tensor_name: value.tensor_name,
            source_tensor_name: value.source_tensor_name,
            logical_shape: value.logical_shape,
            expert_index: value.expert_index,
            element_offset: value.element_offset,
            wire_type: value.wire_type,
            source_payload: value.source_payload.into(),
            source_scales: value.source_scales.into(),
            output_payload_bytes: value.output_payload_bytes,
            output_payload_sha256: value.output_payload_sha256,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservedEngramTable {
    source_tensor_name: String,
    logical_shape: Vec<usize>,
    row_offset: usize,
    encoding: String,
    wire_type: u32,
    source_payload: ObservedSourceRegion,
    source_scales: Option<ObservedSourceRegion>,
    output_payload_bytes: usize,
    output_payload_sha256: String,
}
impl From<EngramTableEvidence> for ObservedEngramTable {
    fn from(value: EngramTableEvidence) -> Self {
        Self {
            source_tensor_name: value.source_tensor_name,
            logical_shape: value.logical_shape,
            row_offset: value.row_offset,
            encoding: value.encoding,
            wire_type: value.wire_type,
            source_payload: value.source_payload.into(),
            source_scales: value.source_scales.map(Into::into),
            output_payload_bytes: value.output_payload_bytes,
            output_payload_sha256: value.output_payload_sha256,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredExpert {
    original: ObservedExpert,
    tensor_shape_outermost_first: Vec<usize>,
    destination: StoredDestination,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredTable {
    original: ObservedEngramTable,
    destination: StoredDestination,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitStoredEvidenceReceipt {
    schema_version: u32,
    kind: String,
    scope: String,
    source_identity: RawMxfp4SourceIdentity,
    quant_selector: String,
    shards: Vec<MemberRecord>,
    experts: Vec<StoredExpert>,
    engram: Vec<StoredTable>,
}

struct Member {
    path: PathBuf,
    name: String,
    file: File,
    before: Metadata,
}
struct SplitSnapshot {
    gguf: GgufFile,
    members: Vec<Member>,
}

fn same_metadata(before: &Metadata, after: &Metadata) -> Result<()> {
    if !after.is_file()
        || after.nlink() != 1
        || before.dev() != after.dev()
        || before.ino() != after.ino()
        || before.len() != after.len()
        || before.modified()? != after.modified()?
        || (before.ctime(), before.ctime_nsec()) != (after.ctime(), after.ctime_nsec())
    {
        bail!("split stored-evidence member identity/metadata changed");
    }
    Ok(())
}

impl SplitSnapshot {
    fn open(first_shard: &Path) -> Result<Self> {
        let name = first_shard
            .file_name()
            .and_then(|s| s.to_str())
            .context("split first member name is not UTF-8")?;
        let (prefix, count) = name
            .strip_suffix(".gguf")
            .and_then(|s| s.rsplit_once("-00001-of-"))
            .context("split stored evidence requires the canonical first member")?;
        if prefix.is_empty() || count.len() != 5 || !count.bytes().all(|b| b.is_ascii_digit()) {
            bail!("split stored evidence requires a canonical member count");
        }
        let count: usize = count.parse()?;
        if !(2..=u16::MAX as usize).contains(&count) {
            bail!("split stored evidence member count is out of range");
        }
        let parent = first_shard
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut members = Vec::with_capacity(count);
        let mut identities = BTreeSet::new();
        // Snapshot before parsing: otherwise a header mutation during parsing
        // could be sealed after the parser had retained obsolete metadata.
        for index in 0..count {
            let name = format!("{prefix}-{:05}-of-{count:05}.gguf", index + 1);
            let path = parent.join(&name);
            let file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&path)?;
            let before = file.metadata()?;
            if !before.is_file()
                || before.nlink() != 1
                || !identities.insert((before.dev(), before.ino()))
            {
                bail!("split stored-evidence members must be distinct regular owned files");
            }
            same_metadata(&before, &fs::symlink_metadata(&path)?)?;
            members.push(Member {
                path,
                name,
                file,
                before,
            });
        }
        let gguf = GgufFile::open(first_shard)
            .map_err(|error| anyhow::anyhow!("parse complete stored GGUF set: {error}"))?;
        if gguf.shard_count() != count {
            bail!("native stored GGUF member count changed");
        }
        for (index, member) in members.iter_mut().enumerate() {
            let info = gguf
                .shard_info(index)
                .context("native stored member missing")?;
            if info.index != index
                || info.path.as_deref() != Some(member.path.as_path())
                || info.file_len != member.before.len()
            {
                bail!("native stored GGUF member identity/order mismatch");
            }
            let retained = gguf.try_clone_shard_file(index)?;
            same_metadata(&member.before, &retained.metadata()?)?;
            // All subsequent payload reads and seals use the parser's exact FD,
            // including zero-tensor shard0; no pathname is reopened.
            member.file = retained;
        }
        let snapshot = Self { gguf, members };
        snapshot.verify_unchanged()?;
        if snapshot.gguf.tensor_names().iter().any(|name| {
            snapshot
                .gguf
                .tensor_info(name)
                .is_some_and(|info| info.shard_index == 0)
        }) {
            bail!("split stored evidence requires metadata-only shard0");
        }
        Ok(snapshot)
    }

    fn verify_unchanged(&self) -> Result<()> {
        for member in &self.members {
            same_metadata(&member.before, &member.file.metadata()?)?;
            same_metadata(&member.before, &fs::symlink_metadata(&member.path)?)?;
        }
        Ok(())
    }

    fn destination(&self, name: &str) -> Result<Destination<'_>> {
        let info = self
            .gguf
            .tensor_info(name)
            .context("split destination tensor missing")?;
        let index = info.shard_index;
        let member = self
            .members
            .get(index)
            .context("split destination member out of range")?;
        let shard = self
            .gguf
            .shard_info(index)
            .context("native destination member missing")?;
        let tensor_start = shard
            .tensor_data_offset
            .checked_add(info.offset)
            .context("split destination offset overflow")?;
        Ok(Destination {
            file: &member.file,
            tensor_start,
            file_bytes: member.before.len(),
        })
    }

    fn stored_destination(
        &self,
        name: &str,
        absolute_payload_offset: u64,
    ) -> Result<StoredDestination> {
        let info = self
            .gguf
            .tensor_info(name)
            .context("split destination tensor missing")?;
        let member_index = info.shard_index;
        Ok(StoredDestination {
            member_index,
            member_name: self.members[member_index].name.clone(),
            tensor_offset: info.offset,
            absolute_payload_offset,
        })
    }

    fn seal(&self) -> Result<Vec<SealedConversionOutput>> {
        self.verify_unchanged()?;
        let seals = self
            .members
            .iter()
            .map(|member| seal_conversion_output(&member.file, &member.before).map_err(Into::into))
            .collect::<Result<Vec<_>>>()?;
        self.verify_seals(&seals)?;
        Ok(seals)
    }

    fn verify_seals(&self, seals: &[SealedConversionOutput]) -> Result<()> {
        self.verify_unchanged()?;
        for (member, seal) in self.members.iter().zip(seals) {
            seal.verify_metadata(&member.file.metadata()?)?;
        }
        Ok(())
    }
}

fn validate_source_region(region: &RawSourceTensorEvidence) -> Result<()> {
    if region.artifact_id.is_empty()
        || region.byte_len == 0
        || region
            .absolute_byte_offset
            .checked_add(region.byte_len)
            .is_none()
        || region.sha256.len() != 64
        || !region
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        bail!("split evidence requires an observed source region/hash");
    }
    Ok(())
}

pub(crate) fn prepare_split_raw_mxfp4_receipt(
    output: &Path,
    first_shard: &Path,
    original: &[RawMxfp4ExpertEvidence],
    tables: &[EngramTableEvidence],
    quant_selector: &str,
    remote: Option<&RemoteConversionSource>,
) -> Result<(PreparedTensorConversionReceipt, Vec<SealedConversionOutput>)> {
    let snapshot = SplitSnapshot::open(first_shard)?;
    let names: BTreeSet<_> = original.iter().map(|e| e.tensor_name.as_str()).collect();
    for name in snapshot.gguf.tensor_names() {
        let info = snapshot
            .gguf
            .tensor_info(name)
            .context("split tensor disappeared")?;
        if format!("{:?}", info.ggml_type).to_ascii_lowercase() == GgmlType::MXFP4.name()
            && !names.contains(name)
        {
            bail!("split evidence omits an original MXFP4 tensor");
        }
        if name == "per_layer_token_embd.weight" && tables.is_empty() {
            bail!("split evidence omits the Engram table");
        }
    }
    for expert in original {
        validate_source_region(&expert.source_payload)?;
        validate_source_region(&expert.source_scales)?;
    }
    for table in tables {
        validate_source_region(&table.source_payload)?;
        if let Some(scales) = &table.source_scales {
            validate_source_region(scales)?;
        }
    }
    let (experts, engram) = verify_raw_evidence(
        &snapshot.gguf,
        original,
        tables,
        quant_selector,
        true,
        |name| snapshot.destination(name),
    )?;
    let seals = snapshot.seal()?;
    let receipt = SplitStoredEvidenceReceipt {
        schema_version: 1,
        kind: KIND.into(),
        scope: SCOPE.into(),
        source_identity: source_identity(remote),
        quant_selector: quant_selector.into(),
        shards: snapshot
            .members
            .iter()
            .zip(&seals)
            .map(|(member, seal)| MemberRecord {
                name: member.name.clone(),
                bytes: seal.size(),
                sha256: seal.sha256().into(),
            })
            .collect(),
        experts: experts
            .into_iter()
            .map(|expert| {
                let destination = snapshot.stored_destination(
                    &expert.original.tensor_name,
                    expert.absolute_payload_offset,
                )?;
                Ok(StoredExpert {
                    original: expert.original.into(),
                    tensor_shape_outermost_first: expert.tensor_shape_outermost_first,
                    destination,
                })
            })
            .collect::<Result<_>>()?,
        engram: engram
            .into_iter()
            .map(|table| {
                let destination = snapshot.stored_destination(
                    "per_layer_token_embd.weight",
                    table.absolute_payload_offset,
                )?;
                Ok(StoredTable {
                    original: table.original.into(),
                    destination,
                })
            })
            .collect::<Result<_>>()?,
    };
    let prepared = super::super::receipt::prepare_tensor_receipt_payload(
        output,
        &receipt,
        MAX_RAW_RECEIPT_BYTES,
    )?;
    snapshot.verify_seals(&seals)?;
    Ok((prepared, seals))
}

#[cfg(test)]
mod tests;
