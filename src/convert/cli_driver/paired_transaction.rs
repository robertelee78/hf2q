//! Crash-recoverable publication for one text GGUF and its projector.
//!
//! The text GGUF is always promoted last.  A durable journal plus
//! same-filesystem backups makes every earlier state recoverable. The text
//! rename becomes the commit marker only after its destination and source
//! directories have both been synchronized.

use std::cell::RefCell;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use rustix::fs as rustix_fs;

use crate::core::paired_artifact::{
    canonical_parent, file_name, journal_path, path_entry_exists, read_pair_journal,
    sync_directory, sync_path, FileIdentity, PairArtifactError, PairJournalMember, PairLock,
    PairMemberRole, PairTextLock, PairTransactionJournal, PAIR_JOURNAL_SCHEMA_VERSION,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PublishFailpoint {
    AfterJournal,
    AfterBackup(PairMemberRole),
    AfterPromoteRename(PairMemberRole),
    AfterPromote(PairMemberRole),
}

pub(super) struct PairWorkspace {
    transaction_id: String,
    parent: PathBuf,
    root: PathBuf,
    text: PathBuf,
    lock: RefCell<Option<PairLock>>,
}

impl PairWorkspace {
    pub(super) fn create(text: &Path) -> Result<Self, PairArtifactError> {
        let parent = canonical_parent(text)?;
        let text = parent.join(file_name(text)?);
        let lock = PairLock::exclusive(&text)?;
        let text_lock = PairTextLock::exclusive_if_present(&text)?;
        recover_locked(&text, &parent)?;
        drop(text_lock);
        recover_unpublished_intent(&text, &parent)?;
        let transaction_id = uuid::Uuid::new_v4().to_string();
        let root = parent.join(format!(".hf2q-pair-{transaction_id}"));
        write_workspace_intent(&text, &parent, &transaction_id)?;
        let mut root_builder = fs::DirBuilder::new();
        root_builder.mode(0o700);
        root_builder
            .create(&root)
            .map_err(|source| PairArtifactError::Io {
                path: root.clone(),
                source,
            })?;
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).map_err(|source| {
            PairArtifactError::Io {
                path: root.clone(),
                source,
            }
        })?;
        let backup = root.join("backup");
        let mut backup_builder = fs::DirBuilder::new();
        backup_builder.mode(0o700);
        backup_builder
            .create(&backup)
            .map_err(|source| PairArtifactError::Io {
                path: backup.clone(),
                source,
            })?;
        fs::set_permissions(&backup, fs::Permissions::from_mode(0o700)).map_err(|source| {
            PairArtifactError::Io {
                path: backup.clone(),
                source,
            }
        })?;
        sync_directory(&root)?;
        sync_directory(&parent)?;
        Ok(Self {
            transaction_id,
            parent,
            root,
            text,
            lock: RefCell::new(Some(lock)),
        })
    }

    pub(super) fn transaction_id(&self) -> &str {
        &self.transaction_id
    }

    pub(super) fn staged_path(&self, role: PairMemberRole) -> PathBuf {
        self.root.join(role.private_name())
    }

    pub(super) fn discard_unpublished(&self) {
        if !path_entry_exists(&journal_path(&self.text)).unwrap_or(true) {
            if let Err(error) = remove_transaction_root(&self.parent, &self.root) {
                tracing::warn!(error = %error, root = %self.root.display(), "could not remove unpublished pair workspace");
            }
            if let Err(error) = remove_workspace_intent(&self.text, &self.parent) {
                tracing::warn!(error = %error, text = %self.text.display(), "could not remove unpublished workspace intent");
            }
        }
    }

    pub(super) fn publish(
        &self,
        destinations: &[(PairMemberRole, PathBuf)],
    ) -> Result<(), PairArtifactError> {
        self.publish_inner(destinations, None, false, false)
    }

    pub(super) fn publish_no_clobber(
        &self,
        destinations: &[(PairMemberRole, PathBuf)],
    ) -> Result<(), PairArtifactError> {
        self.publish_inner(destinations, None, false, true)
    }

    fn publish_inner(
        &self,
        destinations: &[(PairMemberRole, PathBuf)],
        failpoint: Option<PublishFailpoint>,
        simulate_crash: bool,
        no_clobber: bool,
    ) -> Result<(), PairArtifactError> {
        if self.lock.borrow().is_none() {
            return Err(PairArtifactError::Invalid(
                "conversion workspace no longer owns its publication lock".into(),
            ));
        }
        let pre_recovery_text_lock = PairTextLock::exclusive_if_present(&self.text)?;
        recover_locked(&self.text, &self.parent)?;
        // Recovery may replace the final text inode (candidate -> prior) or
        // recreate it from backup. Release the pre-recovery inode only after
        // recovery, then lock whatever inode is current before starting the
        // new journal/mutation. A fallback reader that wins this handoff can
        // only make us wait; no publication mutation has begun yet.
        drop(pre_recovery_text_lock);
        let _current_text_lock = PairTextLock::exclusive_if_present(&self.text)?;
        let journal_file = journal_path(&self.text);
        if path_entry_exists(&journal_file)? {
            return Err(PairArtifactError::Invalid(
                "pair transaction journal still exists after recovery".into(),
            ));
        }
        validate_destination_order(destinations)?;

        let parent_metadata =
            fs::metadata(&self.parent).map_err(|source| PairArtifactError::Io {
                path: self.parent.clone(),
                source,
            })?;
        let mut members = Vec::with_capacity(destinations.len());
        for (role, destination) in destinations {
            if canonical_parent(destination)? != self.parent {
                return Err(PairArtifactError::Invalid(
                    "all pair destinations must share the canonical text directory".into(),
                ));
            }
            let staged = self.staged_path(*role);
            let candidate = FileIdentity::from_path(&staged)?;
            if let Some(candidate) = candidate.as_ref() {
                sync_path(&staged)?;
                let staged_metadata =
                    fs::symlink_metadata(&staged).map_err(|source| PairArtifactError::Io {
                        path: staged.clone(),
                        source,
                    })?;
                if !staged_metadata.is_file()
                    || staged_metadata.uid() != rustix::process::geteuid().as_raw()
                    || staged_metadata.nlink() != 1
                    || staged_metadata.dev() != parent_metadata.dev()
                    || &FileIdentity::from_path(&staged)?.ok_or_else(|| {
                        PairArtifactError::Invalid(format!(
                            "staged pair member disappeared: {}",
                            staged.display()
                        ))
                    })? != candidate
                {
                    return Err(PairArtifactError::Invalid(format!(
                        "staged pair member is not one stable owned same-filesystem regular file: {}",
                        staged.display()
                    )));
                }
            } else if matches!(*role, PairMemberRole::Projector | PairMemberRole::Text) {
                return Err(PairArtifactError::Invalid(format!(
                    "staged required pair member is missing: {}",
                    staged.display()
                )));
            }
            let final_path = self.parent.join(file_name(destination)?);
            let prior = FileIdentity::from_path(&final_path)?;
            if no_clobber && prior.is_some() {
                return Err(PairArtifactError::Invalid(format!(
                    "no-clobber pair destination already exists: {}",
                    final_path.display()
                )));
            }
            if let Some(prior_metadata) = fs::symlink_metadata(&final_path).ok() {
                if !prior_metadata.is_file()
                    || prior_metadata.file_type().is_symlink()
                    || prior_metadata.uid() != rustix::process::geteuid().as_raw()
                    || prior_metadata.nlink() != 1
                    || prior_metadata.dev() != parent_metadata.dev()
                {
                    return Err(PairArtifactError::Invalid(format!(
                        "existing pair destination is not one owned same-filesystem regular file: {}",
                        final_path.display()
                    )));
                }
            }
            let final_name = file_name(destination)?
                .to_str()
                .ok_or_else(|| {
                    PairArtifactError::Invalid(
                        "paired conversion destinations must have UTF-8 filenames".into(),
                    )
                })?
                .to_owned();
            members.push(PairJournalMember {
                role: *role,
                final_name,
                prior,
                candidate,
            });
        }
        let journal = PairTransactionJournal {
            schema_version: PAIR_JOURNAL_SCHEMA_VERSION,
            transaction_id: self.transaction_id.clone(),
            transaction_root: file_name(&self.root)?
                .to_str()
                .ok_or_else(|| {
                    PairArtifactError::Invalid("pair transaction root is not UTF-8".into())
                })?
                .to_owned(),
            members,
        };
        journal.validate()?;
        write_journal(&journal_file, &journal)?;
        remove_workspace_intent(&self.text, &self.parent)?;

        let mut text_commit_durable = false;
        let mut candidate_text_lock = None;
        let mutation_result = (|| {
            if failpoint == Some(PublishFailpoint::AfterJournal) {
                return Err(PairArtifactError::Invalid(
                    "injected failure after pair journal".into(),
                ));
            }
            for member in &journal.members {
                if member.prior.is_some() {
                    let final_path = journal.final_path(&self.parent, member);
                    let backup_path = journal.backup_path(&self.parent, member.role);
                    fs::rename(&final_path, &backup_path).map_err(|source| {
                        PairArtifactError::Io {
                            path: final_path,
                            source,
                        }
                    })?;
                    sync_directory(&self.root.join("backup"))?;
                    sync_directory(&self.parent)?;
                }
                if failpoint == Some(PublishFailpoint::AfterBackup(member.role)) {
                    return Err(PairArtifactError::Invalid(
                        "injected failure after pair backup".into(),
                    ));
                }
            }

            for member in &journal.members {
                if member.candidate.is_none() {
                    continue;
                }
                let staged = journal.staged_path(&self.parent, member.role);
                let final_path = journal.final_path(&self.parent, member);
                if member.role == PairMemberRole::Text {
                    // Lock the private candidate inode before rename. The
                    // lock follows that inode into its final name, leaving no
                    // visibility gap for read-only/cross-user readers.
                    candidate_text_lock = Some(PairTextLock::exclusive(&staged)?);
                }
                if no_clobber {
                    // Move the private name to the final name only when that is
                    // absent, in one step where the disk can (see the helper). A hard-link-then-unlink sequence
                    // would leave two names for one inode across a crash and
                    // make ownership-based recovery ambiguous.
                    crate::core::no_replace::rename_no_replace(
                        rustix_fs::CWD,
                        staged.as_os_str(),
                        rustix_fs::CWD,
                        final_path.as_os_str(),
                    )
                    .map_err(std::io::Error::from)
                    .map_err(|source| PairArtifactError::Io {
                        path: final_path.clone(),
                        source,
                    })?;
                } else {
                    fs::rename(&staged, &final_path).map_err(|source| PairArtifactError::Io {
                        path: final_path.clone(),
                        source,
                    })?;
                }
                if failpoint == Some(PublishFailpoint::AfterPromoteRename(member.role)) {
                    return Err(PairArtifactError::Invalid(format!(
                        "injected failure after pair {:?} rename",
                        member.role
                    )));
                }
                sync_directory(&self.parent)?;
                sync_directory(&self.root)?;
                if member.role == PairMemberRole::Text {
                    text_commit_durable = true;
                }
                if failpoint == Some(PublishFailpoint::AfterPromote(member.role)) {
                    return Err(PairArtifactError::Invalid(format!(
                        "injected failure after pair {:?} promotion",
                        member.role
                    )));
                }
            }
            Ok(())
        })();

        if let Err(error) = mutation_result {
            if simulate_crash {
                // Unit failpoints model process death; release the kernel lock
                // before the test invokes a fresh recovery owner.
                self.lock.borrow_mut().take();
            }
            if !simulate_crash {
                let recovery = if no_clobber && !text_commit_durable {
                    abort_no_clobber(&journal_file, &self.parent, &journal)
                } else if text_commit_durable {
                    cleanup_committed(&journal_file, &self.parent, &journal)
                } else {
                    rollback(&journal_file, &self.parent, &journal)
                };
                if let Err(recovery) = recovery {
                    return Err(PairArtifactError::Invalid(format!(
                        "pair publication failed ({error}); immediate recovery also failed ({recovery})"
                    )));
                }
            }
            return Err(error);
        }

        if let Err(error) = cleanup_committed(&journal_file, &self.parent, &journal) {
            tracing::warn!(
                error = %error,
                journal = %journal_file.display(),
                "pair committed; journal cleanup remains recoverable"
            );
        }
        drop(candidate_text_lock);
        Ok(())
    }
}

pub(super) fn recover_pending(text: &Path) -> Result<(), PairArtifactError> {
    let parent = canonical_parent(text)?;
    let text = parent.join(file_name(text)?);
    let _lock = PairLock::exclusive(&text)?;
    let _text_lock = PairTextLock::exclusive_if_present(&text)?;
    recover_locked(&text, &parent)?;
    recover_unpublished_intent(&text, &parent)
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkspaceIntent {
    schema_version: u32,
    transaction_id: String,
    transaction_root: String,
    text_name: String,
}

fn workspace_intent_path(text: &Path) -> PathBuf {
    let mut path = text.as_os_str().to_os_string();
    path.push(".pair.intent.json");
    PathBuf::from(path)
}

fn write_workspace_intent(
    text: &Path,
    parent: &Path,
    transaction_id: &str,
) -> Result<(), PairArtifactError> {
    let intent = WorkspaceIntent {
        schema_version: 1,
        transaction_id: transaction_id.to_owned(),
        transaction_root: format!(".hf2q-pair-{transaction_id}"),
        text_name: file_name(text)?
            .to_str()
            .ok_or_else(|| {
                PairArtifactError::Invalid("conversion output name is not UTF-8".into())
            })?
            .to_owned(),
    };
    let final_path = workspace_intent_path(text);
    if path_entry_exists(&final_path)? {
        return Err(PairArtifactError::Invalid(
            "workspace intent still exists after recovery".into(),
        ));
    }
    let temporary = parent.join(format!(".hf2q-pair-intent-{transaction_id}.partial"));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW)
        .open(&temporary)
        .map_err(|source| PairArtifactError::Io {
            path: temporary.clone(),
            source,
        })?;
    serde_json::to_writer(&mut file, &intent)?;
    file.write_all(b"\n")
        .map_err(|source| PairArtifactError::Io {
            path: temporary.clone(),
            source,
        })?;
    file.sync_all().map_err(|source| PairArtifactError::Io {
        path: temporary.clone(),
        source,
    })?;
    drop(file);
    fs::rename(&temporary, &final_path).map_err(|source| PairArtifactError::Io {
        path: final_path.clone(),
        source,
    })?;
    sync_directory(parent)
}

fn recover_unpublished_intent(text: &Path, parent: &Path) -> Result<(), PairArtifactError> {
    let path = workspace_intent_path(text);
    let mut file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(source) => return Err(PairArtifactError::Io { path, source }),
    };
    let metadata = file.metadata().map_err(|source| PairArtifactError::Io {
        path: path.clone(),
        source,
    })?;
    let parent_metadata = fs::metadata(parent).map_err(|source| PairArtifactError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    if !metadata.is_file()
        || metadata.uid() != rustix::process::geteuid().as_raw()
        || metadata.nlink() != 1
        || metadata.dev() != parent_metadata.dev()
        || metadata.len() == 0
        || metadata.len() > 4096
    {
        return Err(PairArtifactError::Invalid(
            "workspace intent is not one bounded owned regular file".into(),
        ));
    }
    // hf2q wrote this file; ask for the private mode again rather than refuse
    // it. A failure is a real fault. A disk with no permission bits, such as
    // the exFAT of many external drives, keeps none and reports the mount's
    // fixed mode; the checks above and the UUID inside still bind it.
    crate::core::mode_support::make_private(&file, 0o600).map_err(|source| {
        PairArtifactError::Io {
            path: path.clone(),
            source,
        }
    })?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.read_to_end(&mut bytes)
        .map_err(|source| PairArtifactError::Io {
            path: path.clone(),
            source,
        })?;
    let intent: WorkspaceIntent = serde_json::from_slice(&bytes)?;
    let expected_text_name = file_name(text)?
        .to_str()
        .ok_or_else(|| PairArtifactError::Invalid("conversion output name is not UTF-8".into()))?;
    if intent.schema_version != 1
        || uuid::Uuid::parse_str(&intent.transaction_id).is_err()
        || intent.transaction_root != format!(".hf2q-pair-{}", intent.transaction_id)
        || intent.text_name != expected_text_name
    {
        return Err(PairArtifactError::Invalid(
            "workspace intent is not bound to this conversion output".into(),
        ));
    }
    remove_unpublished_transaction_root(parent, &parent.join(&intent.transaction_root))?;
    remove_workspace_intent(text, parent)
}

fn remove_unpublished_transaction_root(
    parent: &Path,
    root: &Path,
) -> Result<(), PairArtifactError> {
    let metadata = match fs::symlink_metadata(root) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(PairArtifactError::Io {
                path: root.to_path_buf(),
                source,
            });
        }
    };
    let parent_metadata = fs::metadata(parent).map_err(|source| PairArtifactError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    if !metadata.is_dir()
        || metadata.uid() != rustix::process::geteuid().as_raw()
        || metadata.dev() != parent_metadata.dev()
    {
        return Err(PairArtifactError::Invalid(
            "refusing to repair an unowned pre-journal pair transaction directory".into(),
        ));
    }
    let mode = metadata.mode() & 0o7777;
    if mode != 0o700 {
        // DirBuilderExt::mode is filtered through the process umask. A crash
        // between mkdir and the normalizing chmod can therefore leave any
        // owner-controlled mode, including 0000. The durable UUID-bound
        // intent proves this exact root belongs to the interrupted operation.
        // Normalize first so an owner-unreadable directory can be inspected,
        // then accept only the empty pre-chmod state.
        fs::set_permissions(root, fs::Permissions::from_mode(0o700)).map_err(|source| {
            PairArtifactError::Io {
                path: root.to_path_buf(),
                source,
            }
        })?;
        let stored = fs::symlink_metadata(root)
            .map_err(|source| PairArtifactError::Io {
                path: root.to_path_buf(),
                source,
            })?
            .mode()
            & 0o7777
            == 0o700;
        if !stored {
            // The chmod above succeeded and the mode still is not 0700, so this
            // disk keeps no permissions and its fixed mode says nothing about
            // when the crash happened. Treat the root as the ordinary case
            // rather than demanding the empty pre-chmod state it cannot show.
            return remove_transaction_root(parent, root);
        }
        let empty = fs::read_dir(root)
            .map_err(|source| PairArtifactError::Io {
                path: root.to_path_buf(),
                source,
            })?
            .next()
            .is_none();
        if !empty {
            return Err(PairArtifactError::Invalid(
                "refusing to repair a non-private nonempty pair transaction directory".into(),
            ));
        }
    }
    remove_transaction_root(parent, root)
}

fn remove_workspace_intent(text: &Path, parent: &Path) -> Result<(), PairArtifactError> {
    let path = workspace_intent_path(text);
    match fs::remove_file(&path) {
        Ok(()) => sync_directory(parent),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(PairArtifactError::Io { path, source }),
    }
}

fn recover_locked(text: &Path, parent: &Path) -> Result<(), PairArtifactError> {
    let journal_file = journal_path(text);
    if !path_entry_exists(&journal_file)? {
        return Ok(());
    }
    let journal = read_pair_journal(&journal_file)?;
    validate_recovery_binding(text, &journal)?;
    if journal.committed(parent)? {
        cleanup_committed(&journal_file, parent, &journal)
    } else if journal.rolled_back(parent)? {
        cleanup_terminal(&journal_file, parent, &journal)
    } else {
        validate_recovery_root(parent, &journal)?;
        rollback(&journal_file, parent, &journal)
    }
}

fn validate_recovery_binding(
    text: &Path,
    journal: &PairTransactionJournal,
) -> Result<(), PairArtifactError> {
    let text_name = file_name(text)?
        .to_str()
        .ok_or_else(|| PairArtifactError::Invalid("pair text filename is not UTF-8".into()))?;
    if journal
        .members
        .iter()
        .find(|member| member.role == PairMemberRole::Text)
        .map(|member| member.final_name.as_str())
        != Some(text_name)
    {
        return Err(PairArtifactError::Invalid(
            "pair journal text member does not match its journal filename".into(),
        ));
    }
    Ok(())
}

fn validate_recovery_root(
    parent: &Path,
    journal: &PairTransactionJournal,
) -> Result<(), PairArtifactError> {
    let parent_metadata = fs::metadata(parent).map_err(|source| PairArtifactError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    for directory in [
        journal.root_path(parent),
        journal.root_path(parent).join("backup"),
    ] {
        let metadata =
            fs::symlink_metadata(&directory).map_err(|source| PairArtifactError::Io {
                path: directory.clone(),
                source,
            })?;
        if !metadata.is_dir()
            || metadata.uid() != rustix::process::geteuid().as_raw()
            || metadata.dev() != parent_metadata.dev()
        {
            return Err(PairArtifactError::Invalid(format!(
                "pair recovery directory is not an owned same-filesystem directory: {}",
                directory.display()
            )));
        }
        crate::core::mode_support::make_private_path(&directory, 0o700).map_err(|source| {
            PairArtifactError::Io {
                path: directory.clone(),
                source,
            }
        })?;
    }
    Ok(())
}

fn rollback(
    journal_file: &Path,
    parent: &Path,
    journal: &PairTransactionJournal,
) -> Result<(), PairArtifactError> {
    for member in journal.members.iter().rev() {
        let final_path = journal.final_path(parent, member);
        match FileIdentity::from_path(&final_path)? {
            Some(identity) if member.candidate.as_ref() == Some(&identity) => {
                fs::remove_file(&final_path).map_err(|source| PairArtifactError::Io {
                    path: final_path.clone(),
                    source,
                })?;
                sync_directory(parent)?;
            }
            Some(identity)
                if member
                    .prior
                    .as_ref()
                    .is_some_and(|prior| prior.is_prior(Some(&identity))) => {}
            Some(_) => {
                return Err(PairArtifactError::Invalid(format!(
                    "refusing to recover over an unknown pair member: {}",
                    final_path.display()
                )));
            }
            None => {}
        }
    }

    for member in &journal.members {
        let final_path = journal.final_path(parent, member);
        let backup_path = journal.backup_path(parent, member.role);
        match member.prior.as_ref() {
            Some(prior) => {
                if prior.is_prior(FileIdentity::from_path(&final_path)?.as_ref()) {
                    continue;
                }
                if !prior.is_prior(FileIdentity::from_path(&backup_path)?.as_ref()) {
                    return Err(PairArtifactError::Invalid(format!(
                        "pair recovery cannot find the prior {:?} member",
                        member.role
                    )));
                }
                if final_path.exists() {
                    return Err(PairArtifactError::Invalid(format!(
                        "pair recovery found an unexpected final member: {}",
                        final_path.display()
                    )));
                }
                fs::rename(&backup_path, &final_path).map_err(|source| PairArtifactError::Io {
                    path: final_path.clone(),
                    source,
                })?;
                sync_directory(parent)?;
                sync_directory(&journal.root_path(parent).join("backup"))?;
            }
            None => {
                if FileIdentity::from_path(&final_path)?.is_some()
                    || FileIdentity::from_path(&backup_path)?.is_some()
                {
                    return Err(PairArtifactError::Invalid(format!(
                        "pair recovery found a member absent from the baseline: {}",
                        final_path.display()
                    )));
                }
            }
        }
    }
    cleanup_terminal(journal_file, parent, journal)
}

fn abort_no_clobber(
    journal_file: &Path,
    parent: &Path,
    journal: &PairTransactionJournal,
) -> Result<(), PairArtifactError> {
    if journal.members.iter().any(|member| member.prior.is_some()) {
        return Err(PairArtifactError::Invalid(
            "no-clobber abort encountered a non-empty baseline".into(),
        ));
    }
    for member in journal.members.iter().rev() {
        let final_path = journal.final_path(parent, member);
        if FileIdentity::from_path(&final_path)?.as_ref() == member.candidate.as_ref() {
            fs::remove_file(&final_path).map_err(|source| PairArtifactError::Io {
                path: final_path,
                source,
            })?;
            sync_directory(parent)?;
        }
    }
    // Unknown final identities belong to a non-cooperating writer that won a
    // no-clobber race. Preserve them while removing only our private state.
    cleanup_terminal(journal_file, parent, journal)
}

fn cleanup_committed(
    journal_file: &Path,
    parent: &Path,
    journal: &PairTransactionJournal,
) -> Result<(), PairArtifactError> {
    if !journal.committed(parent)? {
        return Err(PairArtifactError::Invalid(
            "cannot clean forward an uncommitted pair transaction".into(),
        ));
    }
    cleanup_terminal(journal_file, parent, journal)
}

fn cleanup_terminal(
    journal_file: &Path,
    parent: &Path,
    journal: &PairTransactionJournal,
) -> Result<(), PairArtifactError> {
    // The journal is the recovery obligation. Remove and persist it before
    // deleting private staging/backups: a crash can then leave only a safe
    // orphan, never a journal whose required recovery state has vanished.
    remove_journal(journal_file, parent)?;
    if let Err(error) = remove_transaction_root(parent, &journal.root_path(parent)) {
        tracing::warn!(
            error = %error,
            root = %journal.root_path(parent).display(),
            "pair terminal state is durable; private transaction orphan could not be removed"
        );
    }
    Ok(())
}

fn remove_journal(path: &Path, parent: &Path) -> Result<(), PairArtifactError> {
    match fs::remove_file(path) {
        Ok(()) => sync_directory(parent),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(PairArtifactError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn remove_transaction_root(parent: &Path, root: &Path) -> Result<(), PairArtifactError> {
    if root.parent() != Some(parent)
        || !file_name(root)?
            .to_str()
            .is_some_and(|name| name.starts_with(".hf2q-pair-"))
    {
        return Err(PairArtifactError::Invalid(
            "refusing to remove a non-transaction directory".into(),
        ));
    }
    let metadata = match fs::symlink_metadata(root) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(PairArtifactError::Io {
                path: root.to_path_buf(),
                source,
            });
        }
    };
    let parent_metadata = fs::metadata(parent).map_err(|source| PairArtifactError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    if !metadata.is_dir()
        || metadata.uid() != rustix::process::geteuid().as_raw()
        || metadata.dev() != parent_metadata.dev()
    {
        return Err(PairArtifactError::Invalid(
            "refusing to remove an unowned pair transaction directory".into(),
        ));
    }
    fs::remove_dir_all(root).map_err(|source| PairArtifactError::Io {
        path: root.to_path_buf(),
        source,
    })?;
    sync_directory(parent)
}

fn write_journal(path: &Path, journal: &PairTransactionJournal) -> Result<(), PairArtifactError> {
    let parent = canonical_parent(path)?;
    let temporary = parent.join(format!(
        ".hf2q-pair-journal-{}.partial",
        journal.transaction_id
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW)
        .open(&temporary)
        .map_err(|source| PairArtifactError::Io {
            path: temporary.clone(),
            source,
        })?;
    serde_json::to_writer_pretty(&mut file, journal)?;
    file.write_all(b"\n")
        .map_err(|source| PairArtifactError::Io {
            path: temporary.clone(),
            source,
        })?;
    drop(file);
    sync_path(&temporary)?;
    fs::rename(&temporary, path).map_err(|source| PairArtifactError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    sync_directory(&parent)
}

fn validate_destination_order(
    destinations: &[(PairMemberRole, PathBuf)],
) -> Result<(), PairArtifactError> {
    if destinations.is_empty()
        || destinations.last().map(|(role, _)| *role) != Some(PairMemberRole::Text)
    {
        return Err(PairArtifactError::Invalid(
            "conversion publication requires text-last ordering".into(),
        ));
    }
    Ok(())
}
