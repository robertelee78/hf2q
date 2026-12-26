//! The existing one-time verified-file receipt convention, using C5's exact
//! serializable descriptor Identity. Observations are caches, not digest or
//! catalog authority; only a retained private publication may supply them.

use super::*;
use crate::core::split_artifact::filesystem::{Identity, OpenedFile};
use std::os::fd::AsRawFd;

pub(super) const LOCK: &str = ".verification.lock";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Observation {
    member: SetMember,
    path: PathBuf,
    file_snapshot: Identity,
    content_hash_verified: bool,
}

impl Observation {
    fn after_verification(member: &SetMember, file: &StableRegularFile) -> Result<Self> {
        let path = file
            .canonical_path_for_identity()?
            .context("verified member lost its retained source path")?;
        let file_snapshot = Identity::of(&file.try_clone()?.metadata()?);
        anyhow::ensure!(
            file.is_stable()?,
            SetError::Payload(member.filename.clone())
        );
        Ok(Self {
            member: member.clone(),
            path,
            file_snapshot,
            content_hash_verified: true,
        })
    }

    fn matches(&self, member: &SetMember, file: &StableRegularFile) -> Result<bool> {
        if !self.content_hash_verified
            || &self.member != member
            || self.file_snapshot != Identity::of(&file.try_clone()?.metadata()?)
        {
            return Ok(false);
        }
        Ok(
            file.canonical_path_for_identity()?.as_deref() == Some(self.path.as_path())
                && file.is_stable()?,
        )
    }
}

pub(super) fn from_verified(
    members: &[SetMember],
    retained: &[StableRegularFile],
) -> Result<Vec<Observation>> {
    anyhow::ensure!(
        members.len() == retained.len(),
        "verified member count changed"
    );
    members
        .iter()
        .zip(retained)
        .map(|(member, file)| Observation::after_verification(member, file))
        .collect()
}

pub(super) fn verify(
    members: &[SetMember],
    paths: &[PathBuf],
    observations: &mut Vec<Observation>,
    mut hash: impl FnMut(&mut StableRegularFile) -> std::io::Result<Option<String>>,
) -> Result<(Vec<StableRegularFile>, bool)> {
    anyhow::ensure!(
        members.len() == paths.len(),
        SetError::Incomplete("member paths".into())
    );
    anyhow::ensure!(
        observations.len() <= members.len(),
        "invalid verified-file observation count"
    );
    let mut retained = Vec::with_capacity(paths.len());
    let mut changed = false;
    for (index, (member, path)) in members.iter().zip(paths).enumerate() {
        let mut file = StableRegularFile::open_operator_path_exact(path, member.bytes)?
            .ok_or_else(|| SetError::Payload(member.filename.clone()))?;
        let unchanged = match observations.get(index) {
            Some(observation) => observation.matches(member, &file)?,
            None => false,
        };
        if !unchanged {
            anyhow::ensure!(
                hash(&mut file)?.as_deref() == Some(member.sha256.as_str()),
                SetError::Payload(member.filename.clone())
            );
            let observation = Observation::after_verification(member, &file)?;
            if index < observations.len() {
                observations[index] = observation;
            } else {
                observations.push(observation);
            }
            changed = true;
        }
        retained.push(file);
    }
    // These exact native retained-descriptor joins are required even on a
    // zero-hash reload; a valid stat receipt is never a first-shard shortcut.
    gguf_set::verify_native_members(members, paths, &retained)?;
    Ok((retained, changed))
}

/// Descriptor-relative flock using the repository's existing CacheLock
/// primitive's locking contract, without following a replaced lock pathname.
/// Closing the retained File releases flock; no lock contents are authority.
pub(super) fn lock(directory: &Directory) -> Result<OpenedFile> {
    let file = match directory.open_file(LOCK) {
        Ok(file) => file,
        Err(error) if store::absent(&error) => match directory.create_file(LOCK, &[]) {
            Ok(file) => file,
            Err(crate::core::split_artifact::SplitArtifactError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::AlreadyExists =>
            {
                directory.open_file(LOCK)?
            }
            Err(error) => return Err(error.into()),
        },
        Err(error) => return Err(error.into()),
    };
    // A lock file holds no secrets of its own and flock is what keeps two
    // processes apart, so the reported mode of a disk that keeps none is
    // accepted; where ownership is enforced the old strictness stands.
    anyhow::ensure!(
        !crate::core::mode_support::others_can_read(&file.file, file.identity.mode),
        "verification lock can be read by the other users of this Mac"
    );
    // SAFETY: the fd is owned and retained for the full protected operation.
    if unsafe { libc::flock(file.file.as_raw_fd(), libc::LOCK_EX) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    file.validate_at(directory)?;
    Ok(file)
}

pub(super) fn persist(
    entry: &store::Entry,
    original: &OpenedFile,
    binding: &Binding,
    retained: &[StableRegularFile],
) -> Result<()> {
    entry.validate_binding(binding)?;
    original.validate_at(&entry.directory)?;
    for file in retained {
        anyhow::ensure!(
            file.is_stable()?,
            "verified member changed before receipt publication"
        );
    }
    let bytes = serde_json::to_vec(binding)?;
    anyhow::ensure!(
        bytes.len() as u64 <= MAX_BINDING,
        "verified set binding exceeds its byte bound"
    );
    let name = format!(".hf2q-verify-{}.json", uuid::Uuid::new_v4());
    entry.directory.create_file(&name, &bytes)?;
    entry.validate_binding(binding)?;
    original.validate_at(&entry.directory)?;
    for file in retained {
        anyhow::ensure!(
            file.is_stable()?,
            "verified member changed during receipt publication"
        );
    }
    entry
        .directory
        .rename(&name, &entry.directory, BINDING, false)?;
    entry.directory.sync()?;
    entry.validate_binding(binding)
}
