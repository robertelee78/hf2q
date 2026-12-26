//! Retained no-follow authority for the private set store. Pathnames are
//! diagnostics, never a reason to reopen a selected generation as a new root.

use super::*;
use std::sync::Arc;

pub(super) struct Repository {
    pub(super) root: Arc<Directory>,
    store: Arc<Directory>,
    pub(super) directory: Directory,
}

pub(super) struct Entry {
    pub(super) repository: Arc<Repository>,
    pub(super) directory: Directory,
}

pub(super) enum Parent {
    Managed(Arc<Repository>),
    Operator(Directory),
}

pub(super) struct Destination {
    parent: Parent,
    pub(super) name: String,
}

fn private(directory: &Directory) -> Result<()> {
    // The mode is checked, never changed: the identity captured above would go
    // stale and later validation compares it. A disk that keeps no permissions,
    // or a mount with ownership ignored, reports a mode hf2q cannot influence,
    // and refusing there would make a cache on such a disk unusable while
    // protecting nothing. Where the disk does enforce ownership, anything
    // another user could read is still refused.
    anyhow::ensure!(
        !crate::core::mode_support::others_can_read(&directory.file, directory.identity.mode),
        "managed set directory {} can be read by the other users of this Mac",
        directory.path.display()
    );
    Ok(())
}

pub(super) fn absent(error: &crate::core::split_artifact::SplitArtifactError) -> bool {
    matches!(error, crate::core::split_artifact::SplitArtifactError::Io { source, .. }
        if source.kind() == std::io::ErrorKind::NotFound)
}

impl Repository {
    pub(super) fn ensure(root: Arc<Directory>, repository: &str) -> Result<Arc<Self>> {
        let store = Arc::new(root.ensure_child(STORE)?);
        let directory = store.ensure_child(&crate::serve::cache::slug_repo_id(repository)?)?;
        let authority = Arc::new(Self {
            root,
            store,
            directory,
        });
        authority.validate()?;
        Ok(authority)
    }

    pub(super) fn open(root: Arc<Directory>, slug: &str) -> Result<Arc<Self>> {
        let store = Arc::new(root.child(STORE)?);
        Self::in_store(root, store, slug)
    }

    pub(super) fn in_store(
        root: Arc<Directory>,
        store: Arc<Directory>,
        slug: &str,
    ) -> Result<Arc<Self>> {
        private(&store)?;
        let directory = store.child(slug)?;
        private(&directory)?;
        let authority = Arc::new(Self {
            root,
            store,
            directory,
        });
        authority.validate()?;
        Ok(authority)
    }

    pub(super) fn validate(&self) -> Result<()> {
        self.root.validate_root()?;
        self.store.validate_child(&self.root)?;
        self.directory.validate_child(&self.store)?;
        private(&self.store)?;
        private(&self.directory)
    }

    pub(super) fn entry(self: &Arc<Self>, name: &str) -> Result<Entry> {
        self.validate()?;
        let directory = self.directory.child(name)?;
        private(&directory)?;
        let entry = Entry {
            repository: Arc::clone(self),
            directory,
        };
        entry.validate()?;
        Ok(entry)
    }

    pub(super) fn destination(self: &Arc<Self>, name: String) -> Result<Destination> {
        crate::core::split_artifact::validate_name(&name)?;
        self.validate()?;
        Ok(Destination {
            parent: Parent::Managed(Arc::clone(self)),
            name,
        })
    }
}

impl Entry {
    pub(super) fn validate(&self) -> Result<()> {
        self.repository.validate()?;
        self.directory.validate_child(&self.repository.directory)?;
        private(&self.directory)
    }

    pub(super) fn validate_binding(&self, binding: &Binding) -> Result<()> {
        self.validate()?;
        anyhow::ensure!(
            self.repository
                .directory
                .path
                .file_name()
                .and_then(|name| name.to_str())
                == Some(crate::serve::cache::slug_repo_id(&binding.repository)?.as_str())
                && self
                    .directory
                    .path
                    .file_name()
                    .and_then(|name| name.to_str())
                    == Some(storage_key(binding).as_str()),
            "managed set path does not bind repository/selector/commit identity"
        );
        Ok(())
    }
}

impl Destination {
    pub(super) fn operator(path: &Path) -> Result<Self> {
        let parent = path.parent().context("set destination has no parent")?;
        fs::create_dir_all(parent)?;
        let directory = Directory::open_root(parent)?;
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .context("set destination filename must be UTF-8")?
            .to_owned();
        crate::core::split_artifact::validate_name(&name)?;
        Ok(Self {
            parent: Parent::Operator(directory),
            name,
        })
    }

    pub(super) fn parent(&self) -> &Directory {
        match &self.parent {
            Parent::Managed(repository) => &repository.directory,
            Parent::Operator(directory) => directory,
        }
    }

    pub(super) fn root(&self) -> Option<&Arc<Repository>> {
        match &self.parent {
            Parent::Managed(repository) => Some(repository),
            Parent::Operator(_) => None,
        }
    }

    pub(super) fn validate(&self) -> Result<()> {
        match &self.parent {
            Parent::Managed(repository) => repository.validate(),
            Parent::Operator(directory) => directory.validate_root().map_err(Into::into),
        }
    }

    pub(super) fn existing(&self) -> Result<Option<Directory>> {
        self.validate()?;
        match self.parent().child(&self.name) {
            Ok(directory) => Ok(Some(directory)),
            Err(error) if absent(&error) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

/// Resolve only the three private namespace components below the retained,
/// configured cache root. Never canonicalize the generation's final leaf.
pub(super) fn entry_at(root: Arc<Directory>, path: &Path) -> Result<Entry> {
    let relative = path
        .strip_prefix(&root.path)
        .context("set is outside configured private managed store")?;
    let components = relative
        .components()
        .map(|part| {
            part.as_os_str()
                .to_str()
                .context("invalid managed store path")
        })
        .collect::<Result<Vec<_>>>()?;
    anyhow::ensure!(
        components.len() == 3 && components[0] == STORE,
        "set is not an exact private managed publication"
    );
    let repository = Repository::open(root, components[1])?;
    repository.entry(components[2])
}
