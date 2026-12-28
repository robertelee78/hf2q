//! Preflight an immutable catalog before any bulk transfer. Sparse files give
//! native the real per-shard EOFs (notably wire type 43), never tensor data.

use std::os::unix::fs::FileExt;

use super::super::{
    cached_pinned_file, check_artifact_disk_preflight, ensure_sparse_planning_file,
    fetch_authenticated_file_range, gguf_probe::split, missing_files, resolve_hf_cache_dir,
    AuthenticatedHubFile, DownloadError,
};
use super::{HubGgufSet, SetError, SetMember, StableRegularFile};
use crate::inference::{gguf_contract, gguf_storage, vision::beside};
use anyhow::{ensure, Result};
use mlx_native::gguf::GgufFile;
use sha2::{Digest, Sha256};

const FIRST_READ: u64 = 256 * 1024;
const HEADER_LIMIT: u64 = 64 * 1024 * 1024;

/// Keep a commitment to what was actually admitted, including when reading a
/// partial local Hub cache. L5 still authenticates every complete payload.
pub(in crate::input::hf_download) struct Prefix {
    bytes: usize,
    digest: [u8; 32],
}

impl Prefix {
    fn new(bytes: &[u8]) -> Self {
        Self {
            bytes: bytes.len(),
            digest: Sha256::digest(bytes).into(),
        }
    }

    pub(in crate::input::hf_download) fn verify(&self, retained: &StableRegularFile) -> Result<()> {
        let file = retained.try_clone()?;
        let mut digest = Sha256::new();
        let mut buffer = [0; 16 * 1024];
        let mut offset = 0;
        while offset < self.bytes {
            let count = buffer.len().min(self.bytes - offset);
            file.read_exact_at(&mut buffer[..count], offset as u64)?;
            digest.update(&buffer[..count]);
            offset += count;
        }
        ensure!(
            <[u8; 32]>::from(digest.finalize()) == self.digest && retained.is_stable()?,
            "downloaded GGUF differs from the admitted header"
        );
        Ok(())
    }
}

pub(in crate::input::hf_download) fn fetch(file: &AuthenticatedHubFile<'_>, start: u64, end: u64) -> Result<Vec<u8>> {
    // A cached file of another size is damaged.
    let cached = cached_pinned_file(file.repository, file.revision, file.filename)
        .filter(|path| path.metadata().is_ok_and(|found| found.len() == file.bytes));
    if let Some(path) = cached {
        let retained = StableRegularFile::open_operator_path_exact(&path, file.bytes)?
            .ok_or_else(|| SetError::Payload(file.filename.to_owned()))?;
        let mut bytes = vec![0; usize::try_from(end - start)?];
        retained.try_clone()?.read_exact_at(&mut bytes, start)?;
        ensure!(
            retained.is_stable()?,
            SetError::Payload(file.filename.to_owned())
        );
        Ok(bytes)
    } else {
        Ok(fetch_authenticated_file_range(file, start, end - 1)?)
    }
}

/// Read as much of one member as its header needs, and no tensor data.
fn header(file: &AuthenticatedHubFile<'_>) -> Result<Vec<u8>> {
    readable_header(file)?
        .map_err(|error| anyhow::anyhow!("invalid GGUF header in {}: {error}", file.filename))
}

/// The outer error is a failed read; the inner one is a file that is no GGUF.
fn readable_header(file: &AuthenticatedHubFile<'_>) -> Result<Result<Vec<u8>, String>> {
    let limit = file.bytes.min(HEADER_LIMIT);
    let mut end = limit.min(FIRST_READ);
    let mut bytes = fetch(file, 0, end)?;
    loop {
        match split::header_len(&bytes) {
            Ok(length) => {
                bytes.truncate(length);
                return Ok(Ok(bytes));
            }
            Err(error) if end == limit || error != super::super::gguf_probe::INCOMPLETE => {
                return Ok(Err(error));
            }
            Err(_) => {
                let next = (end * 2).min(limit);
                bytes.extend_from_slice(&fetch(file, end, next)?);
                end = next;
            }
        }
    }
}

/// Explicit retrieval of one file may fetch a model this build cannot run.
fn single(file: &AuthenticatedHubFile<'_>) -> Result<Prefix> {
    let bytes = header(file)?;
    split::architecture(&bytes).map_err(anyhow::Error::msg)?;
    Ok(Prefix::new(&bytes))
}

pub(in crate::input::hf_download) fn check_single(
    file: &AuthenticatedHubFile<'_>,
) -> Result<Prefix, DownloadError> {
    single(file).map_err(incompatible)
}

/// Whether this file is a DSpark drafter, whatever its name. The tensor count
/// rules out nearly every other file for sixteen bytes.
pub(in crate::input::hf_download) fn is_dspark(file: &AuthenticatedHubFile<'_>) -> Result<bool> {
    use crate::inference::models::deepseek4::dspark;
    if !dspark::counts_like_a_drafter(&fetch(file, 0, 16.min(file.bytes))?) {
        return Ok(false);
    }
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("drafter.gguf");
    sparse(&path, file.bytes, &header(file)?)?;
    let gguf = dspark::open_header(&path, dspark::ArtifactRole::Drafter)?;
    Ok(dspark::inspect_drafter(&gguf).is_ok())
}

/// Write the header of a file that can be a projector to `path`, for a look
/// at its tensors. Other files cost one read.
pub(in crate::input::hf_download) fn projector_header(
    file: &AuthenticatedHubFile<'_>,
    path: &std::path::Path,
) -> Result<bool> {
    let mut bytes = fetch(file, 0, FIRST_READ.min(file.bytes))?;
    if beside::declared(&bytes) == Some(false) {
        return Ok(false);
    }
    match split::header_len(&bytes) {
        Ok(length) => bytes.truncate(length),
        Err(_) => bytes = header(file)?,
    }
    std::fs::create_dir_all(path.parent().expect("a path in a directory"))?;
    sparse(path, file.bytes, &bytes)?;
    Ok(true)
}

/// What this file is instead of a language model, from its tensors.
pub(in crate::input::hf_download) fn not_a_model(
    file: &AuthenticatedHubFile<'_>,
) -> Result<Option<&'static str>> {
    let first = fetch(file, 0, FIRST_READ.min(file.bytes))?;
    ensure!(first.len() >= 16 && first[..4] == *b"GGUF", "it is not a GGUF");
    // A long header is a tokenizer, and nearly always a whole model's. With
    // hundreds of tensors behind it the file stays on offer without the other
    // megabytes; its full header is read before it is ever chosen.
    if split::header_len(&first).is_err_and(|error| error == super::super::gguf_probe::INCOMPLETE)
        && u64::from_le_bytes(first[8..16].try_into()?) >= 200
    {
        return Ok(None);
    }
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("part.gguf");
    sparse(&path, file.bytes, &header(file)?)?;
    if let Some((_, width, _)) = gguf_storage::lone_table(&path) {
        return Ok(Some(gguf_storage::only_a_table(width)));
    }
    // One shard of a set, under whatever name, does not open alone. It says
    // nothing about the set, so it stays on offer as unverified.
    Ok(gguf_contract::not_a_model(&GgufFile::open(&path)?))
}

/// Whether this build can run the set, judged like a single file, and the type
/// that its header names.
pub(super) fn probe(set: &HubGgufSet) -> Result<Admitted, DownloadError> {
    preflight(set)
        .and_then(|admitted| {
            ensure!(admitted.runnable, "hf2q does not implement this model");
            Ok(admitted)
        })
        .map_err(incompatible)
}

fn incompatible(error: anyhow::Error) -> DownloadError {
    error.downcast::<DownloadError>().unwrap_or_else(|error| {
        DownloadError::IncompatibleHostedGguf {
            reason: format!("{error:#}"),
        }
    })
}

fn source<'a>(set: &'a HubGgufSet, member: &'a SetMember) -> AuthenticatedHubFile<'a> {
    AuthenticatedHubFile {
        repository: &set.repository,
        revision: &set.revision,
        filename: &member.filename,
        bytes: member.bytes,
        sha256: &member.sha256,
        kind: "split GGUF",
    }
}

/// Judge the complete set from its headers before any bulk transfer. Only the
/// contents matter: never the publisher, revision, filename or label.
pub(super) fn preflight(set: &HubGgufSet) -> Result<Admitted> {
    set.validate()?;
    let directory = tempfile::tempdir()?;
    let mut prefixes = Vec::with_capacity(set.members.len());
    let mut file_type = None;
    let mut model = String::new();
    for (index, member) in set.members.iter().enumerate() {
        let bytes = header(&source(set, member))?;
        if index == 0 {
            let architecture = split::architecture(&bytes).map_err(anyhow::Error::msg)?;
            model = architecture.to_owned();
            if gguf_contract::runtime_contract(architecture).is_none() {
                // An explicit transfer of something hf2q does not run.
                return Ok(Admitted {
                    prefixes: vec![Prefix::new(&bytes)],
                    table: None,
                    runnable: false,
                    architecture: model,
                    file_type,
                    resident_bytes: None,
                    full_precision: false,
                });
            }
            file_type = split::file_type(&bytes).map_err(anyhow::Error::msg)?;
        }
        sparse(&directory.path().join(leaf(member)), member.bytes, &bytes)?;
        prefixes.push(Prefix::new(&bytes));
    }
    let first = directory.path().join(leaf(&set.members[0]));
    let (merged, table) = join_hosted_engram(
        gguf_storage::open(&first)?, &set.repository, &set.revision, &set.members[0].filename,
        missing_files(&set.repository, &set.revision, set.members.iter().map(SetMember::parts)),
        directory.path(),
    )?;
    gguf_contract::validate_hosted(&merged)?;
    let resident_bytes = gguf_storage::body_bytes(&merged).ok();
    let full_precision = mostly_unquantized(&merged);
    Ok(Admitted { prefixes, table, runnable: true, architecture: model, file_type, resident_bytes, full_precision })
}

/// Give a hosted model that lacks its Engram table the one its repository
/// publishes as a file of its own, chosen as the loader chooses; among those
/// equally near, one that the disk has room for beside the `missing` bytes of
/// the model. Contents decide what is a table; the size only skips files that
/// cannot hold its rows. The table's header lies in `directory`, which must
/// outlive every check of the model.
pub(in crate::input::hf_download) fn join_hosted_engram(
    gguf: GgufFile, repository: &str, revision: &str, model: &str, missing: u64,
    directory: &std::path::Path,
) -> Result<(GgufFile, Option<SetMember>)> {
    if !gguf_storage::lacks_engram(&gguf) {
        return Ok((gguf_storage::prepare(gguf)?, None));
    }
    let cache = resolve_hf_cache_dir();
    let mut damaged = None;
    let mut best: Option<((u8, bool, u8), std::path::PathBuf, SetMember)> = None;
    let least = gguf_storage::least_table_bytes(&gguf);
    for (index, candidate) in super::super::large_files(repository, revision, model, least)?.into_iter().enumerate() {
        let distance = gguf_storage::table_order(model, &candidate.filename, 0, candidate.bytes).0;
        if best.as_ref().is_some_and(|(best, ..)| best.0 < distance || (best.1, best.2) == (false, 0)) {
            break;
        }
        let file = AuthenticatedHubFile {
            repository,
            revision,
            filename: &candidate.filename,
            bytes: candidate.bytes,
            sha256: &candidate.sha256,
            kind: "GGUF",
        };
        // The tensor count rules out every model for sixteen bytes. Like the
        // loader, pass over a file that cannot be read.
        let one_tensor = fetch(&file, 0, 16).map(|head| head[8..] == 1u64.to_le_bytes());
        let bytes = match one_tensor.and_then(|one| if one { readable_header(&file) } else { Ok(Err(String::new())) }) {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(_)) => continue,
            // A damaged local copy matters only if no other file is the table.
            Err(error) if matches!(error.downcast_ref(), Some(SetError::Payload(_))) => {
                damaged.get_or_insert(error);
                continue;
            }
            Err(error) => return Err(error),
        };
        let path = directory.join(format!("table-{index}.gguf"));
        sparse(&path, candidate.bytes, &bytes)?;
        let Some(fits) = gguf_storage::fits(&gguf, &path) else { continue };
        let table = missing_files(repository, revision, [candidate.parts()]);
        // Without room for any, the transfer says what the first one needs.
        let full = table > 0 && check_artifact_disk_preflight(repository, &cache, missing + table).is_err();
        // Files come largest first, so an equal one does not replace it.
        let order = (distance, full, fits);
        if best.as_ref().is_none_or(|(least, ..)| order < *least) {
            best = Some((order, path, candidate));
        }
    }
    if let Some((_, path, table)) = best {
        let gguf = gguf.with_detached_tensor(&path, gguf_storage::ENGRAM_TENSOR)?;
        return Ok((gguf_storage::prepare(gguf)?, Some(table)));
    }
    if let Some(error) = damaged {
        return Err(error);
    }
    Ok((gguf_storage::prepare(gguf)?, None))
}

/// The separate table one hosted file needs, found before any transfer.
pub(in crate::input::hf_download) fn single_table(
    file: &AuthenticatedHubFile<'_>,
) -> Result<Option<SetMember>> {
    let bytes = header(file)?;
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("model.gguf");
    sparse(&path, file.bytes, &bytes)?;
    let missing = missing_files(file.repository, file.revision, [(file.filename, file.bytes, file.sha256)]);
    Ok(join_hosted_engram(gguf_storage::part_or_whole(&path)?, file.repository, file.revision, file.filename, missing, directory.path())?.1)
}

pub(super) struct Admitted {
    pub(super) prefixes: Vec<Prefix>,
    /// An Engram table that the repository publishes outside the set.
    pub(super) table: Option<SetMember>,
    runnable: bool,
    pub(super) architecture: String,
    pub(super) file_type: Option<u32>,
    /// What stays in memory, without a table that is read from the SSD.
    pub(super) resident_bytes: Option<u64>,
    pub(super) full_precision: bool,
}

/// Whether F32, F16 and BF16 take most of what stays in memory. The header's
/// own type is not reliable: some files name one for another layout.
fn mostly_unquantized(gguf: &GgufFile) -> bool {
    use mlx_native::GgmlType;
    let (mut full, mut total) = (0, 0);
    for name in gguf.tensor_names() {
        let Some(info) = gguf.tensor_info(name).filter(|_| !gguf.is_tensor_excluded(name)) else {
            continue;
        };
        total += info.byte_len;
        if matches!(info.ggml_type, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            full += info.byte_len;
        }
    }
    full > total / 2
}

/// The real header at the real length, without tensor data.
fn sparse(path: &std::path::Path, length: u64, bytes: &[u8]) -> Result<()> {
    let mut file = std::fs::File::create_new(path)?;
    std::io::Write::write_all(&mut file, bytes)?;
    file.set_len(length)?;
    ensure_sparse_planning_file(path, bytes.len() as u64, length)?;
    Ok(())
}

fn leaf(member: &SetMember) -> &str {
    member
        .filename
        .rsplit('/')
        .next()
        .expect("validated split name")
}
