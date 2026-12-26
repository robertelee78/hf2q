//! One immutable generation: an unsplit native text GGUF and two bound companions.
//! The public descriptor is the only commit point. On reuse, replay the pinned
//! source stream into hashes, not another output file or an untrusted local receipt.
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use mlx_native::gguf::{GgufFile, GgufHeaderLimits};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::backends::gguf::types::MetaValue::{String as Text, U32};
use crate::convert::cli_driver::split_transaction::{GenerationWorkspace, SealedBundleMember};
use crate::convert::source_reader::inkling2_loop::{open_checkpoint, Shard, MAIN, MTP};
use crate::core::bounded_file::StableRegularFile;
use crate::core::inkling_encoding::{asset_lock, InklingTokenizer};
use crate::core::paired_artifact::{
    KEY_PAIR_GENERATION, KEY_PAIR_SCHEMA_VERSION, PAIR_METADATA_SCHEMA_VERSION,
};
use crate::core::provenance::{KEY_MMPROJ_SHA256, KEY_PRODUCER_VERSION};
use crate::core::split_artifact::{
    is_split_document_path, resolve_split_bundle, text_set_identity, BundleFileRecord,
    ResolvedSplitBundle, SplitBundleManifest, SplitCompanionRecord, SplitCompanionRole,
    SplitTextSetRecord, INKLING_PROFILE, INKLING_RECEIPT, INKLING_TEXT, MANIFEST_KIND,
    SPLIT_MANIFEST_FILE,
};
use crate::input::hf_download::check_conversion_output_preflight;

use super::stream::{Plan, StoredTensor, STAGING_BYTES};
use super::{metadata, Catalog, Component, Metadata, VisitPlan, ENTRY, REPO, REVISION};

const PRODUCER: &str = concat!("hf2q ", env!("CARGO_PKG_VERSION"));
const RECEIPT_BOUND: u64 = 2 << 20;
const MTP_SHA: &str = "hf2q.inkling2.mtp_sha256";
const COMPATIBILITY: &str = "native inkling2-source-preserved only; requires marked NVFP4/blocked MXFP8 and Inkling companions; not a generic peer GGUF or runtime arithmetic claim";

struct Member<'a> {
    name: &'static str,
    arch: &'static str,
    plan: Plan<'a>,
    kv: Metadata,
    bytes: u64,
}

mod inspection;
pub(super) use inspection::inspect;
pub(crate) use inspection::VerifiedSet;

impl<'a> Member<'a> {
    fn new(
        root: &Path,
        catalog: &'a Catalog,
        generation: &str,
        component: Component,
    ) -> Result<Self> {
        let (name, arch) = match component {
            Component::Text => (INKLING_TEXT, ENTRY.arch),
            Component::Vision => ("mmproj.gguf", "inkling2_vision"),
            Component::Mtp => ("dspark.gguf", "inkling2_mtp"),
        };
        let mut kv = match component {
            Component::Text => {
                let mut fields = metadata(catalog, &VisitPlan::reference())?;
                fields.extend(InklingTokenizer::gguf_metadata(root)?);
                // Fixed-width bindings are replaced with the two actual digests
                // before emitting or hashing a single text byte.
                fields.extend([
                    (KEY_MMPROJ_SHA256, Text("0".repeat(64))),
                    (MTP_SHA, Text("0".repeat(64))),
                ]);
                fields
            }
            Component::Vision | Component::Mtp => vec![
                ("general.architecture", Text(arch.into())),
                ("hf2q.catalog.source_repo", Text(REPO.into())),
                ("hf2q.catalog.source_revision", Text(REVISION.into())),
                ("hf2q.inkling2.target_architecture", Text(ENTRY.arch.into())),
                ("hf2q.inkling2.target_embedding_length", U32(2304)),
                (
                    "hf2q.inkling2.source_sha256",
                    Text(
                        if component == Component::Mtp {
                            MTP.lfs_sha
                        } else {
                            MAIN.lfs_sha
                        }
                        .into(),
                    ),
                ),
            ],
        };
        kv.extend([
            (KEY_PRODUCER_VERSION, Text(PRODUCER.into())),
            (
                KEY_PAIR_SCHEMA_VERSION,
                Text(PAIR_METADATA_SCHEMA_VERSION.into()),
            ),
            (KEY_PAIR_GENERATION, Text(generation.into())),
            ("hf2q.inkling2.profile", Text(INKLING_PROFILE.into())),
            ("hf2q.inkling2.compatibility", Text(COMPATIBILITY.into())),
        ]);
        let plan = Plan::new(catalog, component)?;
        let bytes = plan.bytes(&kv)?;
        Ok(Self {
            name,
            arch,
            plan,
            kv,
            bytes,
        })
    }

    fn bind(&mut self, key: &str, record: &BundleFileRecord) -> Result<()> {
        let (_, value) = self
            .kv
            .iter_mut()
            .find(|(k, _)| *k == key)
            .context("missing companion binding")?;
        *value = Text(record.sha256.clone());
        Ok(())
    }
}

fn open_native(
    file: File,
    arch: &str,
    record: &BundleFileRecord,
    tensors: &[StoredTensor],
    plan: &Plan<'_>,
) -> Result<GgufFile> {
    let gguf = GgufFile::from_file_with_limits(
        file,
        GgufHeaderLimits {
            max_read_bytes: 32 << 20,
            max_declared_allocation_bytes: 128 << 20,
            max_metadata_entries: 128,
            max_tensors: tensors.len() as u64,
            max_string_bytes: 4 << 20,
            max_total_array_elements: 1 << 20,
            max_nesting_depth: 1,
        },
    )?;
    ensure!(
        gguf.metadata_string("general.architecture") == Some(arch)
            && gguf.shard_count() == 1
            && gguf.tensor_count() == tensors.len(),
        "{}: wrong native catalog",
        record.name
    );
    let shard = gguf.shard_info(0).context("missing GGUF member")?;
    ensure!(
        shard.file_len == record.bytes,
        "{}: wrong native file extent",
        record.name
    );
    plan.check_directory(&gguf, tensors)?;
    Ok(gguf)
}

enum Destination {
    New {
        workspace: GenerationWorkspace,
        sealed: Vec<SealedBundleMember>,
    },
    Existing(ResolvedSplitBundle),
}

impl Destination {
    fn generation(&self) -> &str {
        match self {
            Self::New { workspace, .. } => workspace.transaction_id(),
            Self::Existing(bundle) => &bundle.manifest().generation,
        }
    }

    fn create(&self, name: &str) -> Result<Option<File>> {
        match self {
            Self::New { workspace, .. } => Ok(Some(workspace.create_stream(name)?)),
            Self::Existing(_) => Ok(None),
        }
    }

    fn verify(&mut self, expected: &BundleFileRecord) -> Result<File> {
        match self {
            Self::New { workspace, sealed } => {
                let member = workspace.seal_member(&expected.name)?;
                ensure!(
                    member.record() == expected,
                    "{}: finalized bytes differ from source",
                    expected.name
                );
                sealed.push(member);
                let path = workspace.staged_path(&expected.name)?;
                Ok(StableRegularFile::open_exact(&path, expected.bytes)?
                    .context("lost staged member")?
                    .try_clone()?)
            }
            Self::Existing(bundle) => {
                let file = bundle.member(&expected.name)?;
                file.check_record(expected)?;
                let mut stable = StableRegularFile::from_open_file(
                    file.file.try_clone()?,
                    &file.path,
                    expected.bytes,
                )?
                .context("wrong existing extent")?;
                ensure!(
                    stable.sha256()?.as_deref() == Some(expected.sha256.as_str()),
                    "{}: existing bytes differ from source",
                    expected.name
                );
                file.validate()?;
                Ok(file.file.try_clone()?)
            }
        }
    }

    fn emit(
        &mut self,
        member: &Member<'_>,
        source: &Shard,
        tensors: &mut Vec<StoredTensor>,
    ) -> Result<BundleFileRecord> {
        let output = self.create(member.name)?;
        let (sha256, stored) = member.plan.stream(
            member.name,
            &member.kv,
            &source.file.try_clone()?,
            &source.offsets,
            output,
        )?;
        let record = BundleFileRecord {
            name: member.name.into(),
            bytes: member.bytes,
            sha256,
        };
        open_native(
            self.verify(&record)?,
            member.arch,
            &record,
            &stored,
            &member.plan,
        )
        .with_context(|| format!("native reader: {}", member.name))?;
        tensors.extend(stored);
        Ok(record)
    }

    fn finish(self, output: &Path, manifest: SplitBundleManifest) -> Result<()> {
        match self {
            Self::New { workspace, sealed } => {
                let prepared = workspace.prepare_manifest(manifest)?;
                let published = workspace.publish(prepared, sealed, None, true)?;
                eprintln!("published manifest={}", published.manifest_path().display());
            }
            Self::Existing(bundle) => {
                ensure!(
                    bundle.manifest() == &manifest,
                    "existing manifest differs from authenticated source"
                );
                // Neither a new generation under the public name nor a member
                // swapped during a lengthy replay may inherit this verification.
                let current = existing(output)?;
                ensure!(
                    current.manifest() == &manifest,
                    "generation changed during verification"
                );
                for record in manifest.files() {
                    let file = bundle.member(&record.name)?;
                    file.validate()?;
                    ensure!(
                        current.member(&record.name)?.identity == file.identity,
                        "member replaced during verification"
                    );
                }
                eprintln!(
                    "reused verified manifest={}",
                    bundle.manifest_path().display()
                );
            }
        }
        Ok(())
    }
}

fn existing(path: &Path) -> Result<ResolvedSplitBundle> {
    let bundle = resolve_split_bundle(path)?.context("expected Inkling descriptor")?;
    ensure!(
        bundle.manifest().profile == INKLING_PROFILE && bundle.conversion_receipt_path().is_none(),
        "wrong existing profile or receipt"
    );
    let mut expected = std::collections::HashSet::from([SPLIT_MANIFEST_FILE]);
    expected.extend(bundle.manifest().files().map(|r| r.name.as_str()));
    let generation = crate::core::split_artifact::filesystem::Directory::open_root(
        bundle.generation_dir(),
    )?;
    let present = generation.names()?;
    // macOS writes a `._NAME` companion beside anything it creates on a disk
    // without extended attributes, at any time; it is not a member.
    let companions = generation.apple_double_companions(&present)?;
    for name in &present {
        if companions.contains(name) {
            continue;
        }
        ensure!(
            expected.remove(name.as_str()),
            "unexpected generation member {name:?}"
        );
    }
    ensure!(expected.is_empty(), "missing generation member");
    Ok(bundle)
}

#[derive(Serialize)]
struct Receipt<'a> {
    schema: &'static str,
    generation: &'a str,
    profile: &'static str,
    producer: &'a str,
    compatibility: &'static str,
    source_repo: &'static str,
    source_revision: &'static str,
    inputs: std::collections::BTreeMap<&'static str, &'static serde_json::Value>,
    text: &'a SplitTextSetRecord,
    companions: &'a [SplitCompanionRecord],
    tensors: &'a [StoredTensor],
}

fn receipt(
    manifest: &SplitBundleManifest,
    tensors: &[StoredTensor],
    producer: &str,
) -> Result<Vec<u8>> {
    let inputs = [
        MAIN.name,
        MTP.name,
        "config.json",
        "model.safetensors.index.json",
        "hf_quant_config.json",
        "processor_config.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "tiktoken/tokenizer.model",
        "generation_config.json",
        "special_tokens_map.json",
    ]
    .into_iter()
    .map(|name| (name, asset_lock(name)))
    .collect();
    let bytes = serde_json::to_vec(&Receipt {
        schema: "hf2q.inkling2.tensors.v1",
        generation: &manifest.generation,
        profile: INKLING_PROFILE,
        producer,
        compatibility: COMPATIBILITY,
        source_repo: REPO,
        source_revision: REVISION,
        inputs,
        text: &manifest.text,
        companions: &manifest.companions,
        tensors,
    })?;
    ensure!(
        bytes.len() as u64 <= RECEIPT_BOUND,
        "oversized Inkling receipt"
    );
    Ok(bytes)
}

pub(crate) fn convert(
    family: &str,
    root: &Path,
    quant: &str,
    output: &Path,
    text_only: bool,
    dry_run: bool,
) -> Result<()> {
    ensure!(
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        "--experimental-family requires HF2Q_UNSAFE_EXPERIMENTS=1"
    );
    if family == ENTRY.arch && is_split_document_path(root) && quant != INKLING_PROFILE {
        ensure!(!text_only, "Inkling profiles require the complete C2 set");
        return super::profile::convert(root, quant, output, dry_run);
    }
    ensure!(
        family == ENTRY.arch && quant == INKLING_PROFILE,
        "experimental Inkling requires --quant {INKLING_PROFILE}"
    );
    ensure!(
        !text_only,
        "Inkling requires both vision and MTP; omit --text-only"
    );
    ensure!(root.is_dir(), "Inkling requires a local HF checkpoint");
    ensure!(
        is_split_document_path(output)
            && output.file_name().and_then(|n| n.to_str()) != Some(SPLIT_MANIFEST_FILE),
        "Inkling requires a .hf2q.json output descriptor"
    );
    let (catalog, mut main, mut mtp) = open_checkpoint(root)?;
    let destination = if dry_run {
        None
    } else if output.try_exists()? || fs::symlink_metadata(output).is_ok() {
        Some(Destination::Existing(existing(output)?))
    } else {
        if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        Some(Destination::New {
            workspace: GenerationWorkspace::create(output)?,
            sealed: Vec::new(),
        })
    };
    let generation = destination
        .as_ref()
        .map(Destination::generation)
        .unwrap_or("00000000-0000-0000-0000-000000000000");
    let vision = Member::new(root, &catalog, generation, Component::Vision)?;
    let draft = Member::new(root, &catalog, generation, Component::Mtp)?;
    let mut text = Member::new(root, &catalog, generation, Component::Text)?;
    let bytes = vision.bytes + draft.bytes + text.bytes;
    eprintln!("hf2q convert: profile={INKLING_PROFILE} text={} vision={} mtp={} GGUF bytes={bytes} payload-staging-bound={STAGING_BYTES}; {COMPATIBILITY}", text.bytes, vision.bytes, draft.bytes);
    let Some(mut destination) = destination else {
        eprintln!("dry-run: header plan only; payloads not verified");
        return Ok(());
    };
    if matches!(destination, Destination::New { .. }) {
        check_conversion_output_preflight(REPO, output, bytes + RECEIPT_BOUND + (1 << 20))?;
    }
    for (spec, shard) in [(MAIN, &mut main), (MTP, &mut mtp)] {
        ensure!(
            shard.file.sha256()?.as_deref() == Some(spec.lfs_sha),
            "{}: source payload SHA-256 mismatch or unstable file",
            spec.name
        );
    }
    let mut tensors = Vec::with_capacity(catalog.len());
    let projector = destination.emit(&vision, &main, &mut tensors)?;
    let drafter = destination.emit(&draft, &mtp, &mut tensors)?;
    text.bind(KEY_MMPROJ_SHA256, &projector)?;
    text.bind(MTP_SHA, &drafter)?;
    let shards = vec![destination.emit(&text, &main, &mut tensors)?];
    let identity_sha256 = text_set_identity(&shards)?;
    let companions = [
        (SplitCompanionRole::VisionProjector, vision.arch, projector),
        (SplitCompanionRole::DsparkDrafter, draft.arch, drafter),
    ]
    .into_iter()
    .map(|(role, arch, file)| SplitCompanionRecord {
        role,
        architecture: arch.into(),
        embedding_length: 2304,
        file,
        target_identity_sha256: identity_sha256.clone(),
    })
    .collect();
    let mut manifest = SplitBundleManifest {
        schema_version: 1,
        kind: MANIFEST_KIND.into(),
        generation: destination.generation().into(),
        profile: INKLING_PROFILE.into(),
        text: SplitTextSetRecord {
            architecture: ENTRY.arch.into(),
            embedding_length: 2304,
            identity_sha256,
            shards,
        },
        companions,
        evidence: Vec::new(),
    };
    let data = receipt(&manifest, &tensors, PRODUCER)?;
    let record = BundleFileRecord {
        name: INKLING_RECEIPT.into(),
        bytes: data.len() as u64,
        sha256: hex::encode(Sha256::digest(&data)),
    };
    if let Some(mut file) = destination.create(INKLING_RECEIPT)? {
        file.write_all(&data)?;
    }
    destination.verify(&record)?;
    manifest.evidence.push(record);
    ensure!(
        main.file.is_stable()? && mtp.file.is_stable()?,
        "Inkling source changed while streaming"
    );
    destination.finish(output, manifest)
}
