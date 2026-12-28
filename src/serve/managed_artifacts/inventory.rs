use super::*;
use crate::core::split_artifact::is_private_split_directory;
use crate::serve::api::local_artifacts::{
    is_nonfirst_split_shard, is_private_split_path, split_directory_artifacts,
};
use std::ffi::OsString;
use std::os::unix::ffi::{OsStrExt, OsStringExt};

pub(super) struct ExactLooseFile {
    pub(super) path: PathBuf,
    pub(super) retained: crate::core::bounded_file::StableRegularFile,
}

pub(super) struct ScanRoot {
    path: PathBuf,
    directory: fs::File,
}

pub(super) fn find_matching_loose(
    artifact: &HubGgufArtifact,
    model_dirs: &[PathBuf],
) -> Result<Option<ExactLooseFile>> {
    for root in scan_roots(model_dirs)? {
        let mut found = None;
        visit_files(&root, |path, metadata, mut file| {
            if found.is_some()
                || metadata.len() != artifact.bytes
                || path
                    .extension()
                    .and_then(|v| v.to_str())
                    .is_none_or(|ext| !ext.eq_ignore_ascii_case("gguf"))
            {
                return Ok(());
            }
            if file
                .sha256()?
                .is_some_and(|digest| digest.eq_ignore_ascii_case(&artifact.sha256))
            {
                found = Some(ExactLooseFile {
                    path: path.to_path_buf(),
                    retained: file,
                });
            }
            Ok(())
        })?;
        if found.is_some() {
            return Ok(found);
        }
    }
    Ok(None)
}

pub(crate) fn print_inventory(model_dirs: &[PathBuf]) -> Result<()> {
    let cache_root = crate::serve::cache::default_root()?;
    let manifest_path = cache_root.join("manifest.json");
    let cache_manifest = manifest_path
        .is_file()
        .then(|| crate::serve::cache::read_manifest(&manifest_path))
        .transpose()?;
    let inventory = LocalArtifactInventory::for_serve(model_dirs)?;
    let local = inventory.discover(
        None,
        cache_manifest
            .as_ref()
            .map(|manifest| (cache_root.as_path(), manifest)),
    );
    let managed = scan_bindings(model_dirs, None)?;
    println!("REPOSITORY\tREVISION\tQUANT\tORIGIN\tLAST_USED\tMMPROJ\tPATH");
    let mut paths = BTreeSet::new();
    for entry in sets::list(&cache_root, None)? {
        println!("{}", inventory_row([
            entry.repository, short_revision(&entry.revision).to_owned(),
            entry.selector, entry.identity.domain().to_owned(), "-".into(), "no".into(),
            entry.directory.join(entry.first_filename.rsplit('/').next().expect("validated set filename")).to_string_lossy().into_owned(),
        ]));
    }
    for candidate in managed {
        if is_projector_path(&candidate.path) {
            paths.insert(candidate.path);
            continue;
        }
        paths.insert(candidate.path.clone());
        println!(
            "{}",
            inventory_row([
                candidate.repository,
                short_revision(&candidate.revision).to_owned(),
                candidate.quant.to_string(),
                candidate.origin,
                display_timestamp(candidate.last_used_at_secs),
                if candidate.projector.is_some() {
                    "yes".to_owned()
                } else {
                    "no".to_owned()
                },
                candidate.path.to_string_lossy().into_owned(),
            ])
        );
    }
    for artifact in local.artifacts {
        if let Some(bundle) = &artifact.split_bundle {
            if !paths.insert(
                crate::serve::api::local_artifacts::split_bundle_inventory_key(bundle)
                    .to_path_buf(),
            ) {
                continue;
            }
        }
        if is_projector_path(&artifact.path) {
            paths.insert(artifact.path);
            continue;
        }
        if paths.insert(artifact.path.clone()) {
            let (last_used, projector_present) = if let Some(bundle) = &artifact.split_bundle {
                (0, bundle.projector_path().is_some())
            } else {
                let last_used = cache_manifest
                    .as_ref()
                    .and_then(|manifest| manifest.models.get(&artifact.repository))
                    .and_then(|model| model.quantizations.get(&artifact.quant_hint))
                    .map_or(0, |entry| entry.last_used_at_secs);
                let cached_projector = cache_manifest
                    .as_ref()
                    .and_then(|manifest| manifest.models.get(&artifact.repository))
                    .and_then(|model| model.quantizations.get(&artifact.quant_hint))
                    .and_then(|entry| entry.mmproj_path.as_ref())
                    .and_then(|path| {
                        projector_authority_from_receipt(
                            path,
                            &artifact.repository,
                            &artifact.revision,
                        )
                        .ok()
                        .flatten()
                    });
                let receipt_projector = paired_projector_path(&artifact.path).and_then(|path| {
                    projector_authority_from_receipt(
                        &path,
                        &artifact.repository,
                        &artifact.revision,
                    )
                    .ok()
                    .flatten()
                });
                (last_used, cached_projector.or(receipt_projector).is_some())
            };
            println!(
                "{}",
                inventory_row([
                    artifact.repository,
                    short_revision(&artifact.revision).to_owned(),
                    artifact.quant_hint,
                    artifact.provenance.as_str().to_owned(),
                    display_timestamp(last_used),
                    if projector_present {
                        "yes".to_owned()
                    } else {
                        "no".to_owned()
                    },
                    artifact.path.to_string_lossy().into_owned(),
                ])
            );
        }
    }
    print_hub_cache_inventory(&mut paths)?;
    for root in scan_roots(model_dirs)? {
        let canonical_root = root.path.canonicalize()?;
        visit_files(&root, |path, _, file| {
            if crate::core::split_artifact::is_split_document_path(path) {
                if let Some(document) = file.canonical_path_for_identity()? {
                    if let Ok(Some(bundle)) =
                        crate::core::split_artifact::resolve_split_bundle(&document)
                    {
                        if bundle.manifest_path().starts_with(&canonical_root) {
                            print_split_inventory(&bundle, &mut paths);
                        }
                    }
                }
                return Ok(());
            }
            if paths.contains(path)
                || is_projector_path(path)
                || path
                    .extension()
                    .and_then(|v| v.to_str())
                    .is_none_or(|ext| !ext.eq_ignore_ascii_case("gguf"))
            {
                return Ok(());
            }
            let quant = quant_type_from_gguf_file(file.try_clone()?, path)
                .map(|quant| quant.to_string())
                .unwrap_or_else(|_| "?".into());
            println!(
                "{}",
                inventory_row([
                    "?".to_owned(),
                    "?".to_owned(),
                    quant,
                    "unbound".to_owned(),
                    "-".to_owned(),
                    "?".to_owned(),
                    path.to_string_lossy().into_owned(),
                ])
            );
            Ok(())
        })?;
    }
    for warning in local.warnings {
        eprintln!("Warning: {warning}");
    }
    Ok(())
}

fn print_hub_cache_inventory(paths: &mut BTreeSet<PathBuf>) -> Result<()> {
    use rustix::fs::{Mode, OFlags};

    let hub_root = crate::input::hf_download::hf_hub_cache_dir();
    let hub_fd = match rustix::fs::open(
        &hub_root,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(fd) => fs::File::from(fd),
        Err(_) => return Ok(()),
    };
    let mut model_dirs = directory_names(&hub_fd)?;
    model_dirs.sort();
    let mut visited = 0_usize;
    for name in model_dirs {
        if visited >= MAX_SCAN_ENTRIES {
            break;
        }
        let Some(encoded) = name.to_str().and_then(|name| name.strip_prefix("models--")) else {
            continue;
        };
        let Some((owner, model)) = encoded.split_once("--") else {
            continue;
        };
        let repository = format!("{owner}/{model}");
        let Some(model_fd) = open_directory_at(&hub_fd, &name)? else {
            continue;
        };
        let model_root = hub_root.join(&name);
        let Some(snapshots_fd) = open_directory_at(&model_fd, "snapshots")? else {
            continue;
        };
        let snapshots = model_root.join("snapshots");
        let blob_root = open_directory_at(&model_fd, "blobs")?.map(|file| HubBlobAuthority {
            path: model_root.join("blobs"),
            file,
        });
        let mut revisions = directory_names(&snapshots_fd)?;
        revisions.sort();
        for revision_name in revisions {
            let Some(revision_name) = revision_name.to_str() else {
                continue;
            };
            if revision_name.len() != 40
                || !revision_name.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                continue;
            }
            let Some(revision_fd) = open_directory_at(&snapshots_fd, revision_name)? else {
                continue;
            };
            print_hub_snapshot_inventory_from_authority(
                &snapshots.join(revision_name),
                revision_fd,
                blob_root.as_ref(),
                &repository,
                revision_name,
                paths,
                &mut visited,
                |_| {},
                |_| {},
            )?;
        }
    }
    Ok(())
}

struct HubBlobAuthority {
    path: PathBuf,
    file: fs::File,
}

fn directory_names(directory: &fs::File) -> Result<Vec<OsString>> {
    Ok(rustix::fs::Dir::read_from(directory)?
        .filter_map(std::result::Result::ok)
        .filter_map(|entry| {
            let bytes = entry.file_name().to_bytes();
            (!matches!(bytes, b"." | b"..")).then(|| OsString::from_vec(bytes.to_vec()))
        })
        .collect())
}

fn open_directory_at(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<Option<fs::File>> {
    use rustix::fs::{Mode, OFlags};

    match rustix::fs::openat(
        directory,
        name.as_ref(),
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(fd) => Ok(Some(fs::File::from(fd))),
        Err(error)
            if matches!(
                error,
                rustix::io::Errno::NOENT | rustix::io::Errno::NOTDIR | rustix::io::Errno::LOOP
            ) =>
        {
            Ok(None)
        }
        Err(error) => Err(std::io::Error::from_raw_os_error(error.raw_os_error()).into()),
    }
}

fn print_hub_snapshot_inventory_from_authority(
    revision_root: &Path,
    root_fd: fs::File,
    blob_root: Option<&HubBlobAuthority>,
    repository: &str,
    revision: &str,
    paths: &mut BTreeSet<PathBuf>,
    visited: &mut usize,
    mut before_directory: impl FnMut(&Path),
    mut after_symlink_parse: impl FnMut(&Path),
) -> Result<()> {
    use rustix::fs::{Mode, OFlags};

    let root_authority = root_fd.try_clone()?;
    let mut queue = std::collections::VecDeque::from([(
        revision_root.to_path_buf(),
        PathBuf::new(),
        root_fd,
        0_usize,
    )]);
    while let Some((directory, relative_directory, directory_fd, depth)) = queue.pop_front() {
        before_directory(&directory);
        let split = split_directory_artifacts(&directory);
        for (_, bundle) in &split.bundles {
            print_split_inventory(bundle, paths);
        }
        let mut entries = match rustix::fs::Dir::read_from(&directory_fd) {
            Ok(entries) => entries
                .filter_map(std::result::Result::ok)
                .filter_map(|entry| {
                    let bytes = entry.file_name().to_bytes();
                    (!matches!(bytes, b"." | b"..")).then(|| OsString::from_vec(bytes.to_vec()))
                })
                .collect::<Vec<_>>(),
            Err(_) => continue,
        };
        entries.sort();
        for name in entries {
            if is_private_split_directory(&name) {
                continue;
            }
            *visited += 1;
            if *visited > MAX_SCAN_ENTRIES {
                return Ok(());
            }
            let display_path = directory.join(&name);
            if split.governs(&display_path) || is_nonfirst_split_shard(&display_path) {
                continue;
            }
            let relative_path = relative_directory.join(&name);
            let gguf_name = display_path
                .extension()
                .and_then(|value| value.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"));
            if gguf_name && is_projector_path(&display_path) {
                paths.insert(display_path);
                continue;
            }
            match rustix::fs::openat(
                &directory_fd,
                &name,
                OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            ) {
                Ok(fd) => {
                    let file = fs::File::from(fd);
                    let metadata = file.metadata()?;
                    if metadata.is_dir() {
                        if depth < MAX_SCAN_DEPTH {
                            queue.push_back((display_path, relative_path, file, depth + 1));
                        }
                        continue;
                    }
                    if !gguf_name || !metadata.is_file() {
                        continue;
                    }
                    let Some(retained) =
                        crate::core::bounded_file::StableRegularFile::from_walked_file(
                            root_authority.try_clone()?,
                            revision_root.to_path_buf(),
                            relative_path,
                            &display_path,
                            file,
                            metadata.len(),
                        )?
                    else {
                        continue;
                    };
                    print_retained_hub_row(retained, display_path, repository, revision, paths)?;
                }
                Err(error) if error == rustix::io::Errno::LOOP && gguf_name => {
                    let Some(blob_root) = blob_root else {
                        continue;
                    };
                    let target = match rustix::fs::readlinkat(&directory_fd, &name, Vec::new()) {
                        Ok(target) => OsString::from_vec(target.into_bytes()),
                        Err(_) => continue,
                    };
                    let Some(blob_relative) =
                        resolve_hub_blob_target(revision, &relative_directory, Path::new(&target))
                    else {
                        continue;
                    };
                    let shared;
                    let (blob_root, blob_relative, blob_file) =
                        match open_relative_regular(&blob_root.file, &blob_relative)? {
                            Some(file) => (blob_root, blob_relative, file),
                            None => match open_shared_blob(blob_root, &blob_relative)? {
                                Some((root, relative, file)) => {
                                    shared = root;
                                    (&shared, relative, file)
                                }
                                None => continue,
                            },
                        };
                    let followed = match rustix::fs::openat(
                        &directory_fd,
                        &name,
                        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
                        Mode::empty(),
                    ) {
                        Ok(fd) => fs::File::from(fd),
                        Err(_) => continue,
                    };
                    let metadata = followed.metadata()?;
                    let blob_metadata = blob_file.metadata()?;
                    use std::os::unix::fs::MetadataExt as _;
                    if !metadata.is_file()
                        || metadata.dev() != blob_metadata.dev()
                        || metadata.ino() != blob_metadata.ino()
                    {
                        continue;
                    }
                    let canonical = blob_root.path.join(&blob_relative);
                    let Some(retained) =
                        crate::core::bounded_file::StableRegularFile::from_walked_file(
                            blob_root.file.try_clone()?,
                            blob_root.path.clone(),
                            blob_relative.clone(),
                            &canonical,
                            followed,
                            metadata.len(),
                        )?
                    else {
                        continue;
                    };
                    let original_identity = retained.identity();
                    let Ok(quant) = quant_type_from_gguf_file(retained.try_clone()?, &display_path)
                    else {
                        continue;
                    };
                    after_symlink_parse(&display_path);
                    let link_unchanged = rustix::fs::readlinkat(&directory_fd, &name, Vec::new())
                        .is_ok_and(|current| current.into_bytes() == target.as_bytes());
                    let reopened_same = rustix::fs::openat(
                        &directory_fd,
                        &name,
                        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
                        Mode::empty(),
                    )
                    .ok()
                    .and_then(|fd| {
                        crate::core::bounded_file::StableRegularFile::from_open_file(
                            fs::File::from(fd),
                            &canonical,
                            metadata.len(),
                        )
                        .ok()
                        .flatten()
                    })
                    .is_some_and(|file| file.identity().same_inode(original_identity));
                    if !link_unchanged
                        || !reopened_same
                        || !retained.is_stable()?
                        || !crate::core::bounded_file::walked_directory_is_current(
                            &root_authority,
                            revision_root,
                            &relative_directory,
                        )?
                        || !paths.insert(display_path.clone())
                    {
                        continue;
                    }
                    print_hub_row(repository, revision, quant, &display_path);
                }
                Err(_) => {}
            }
        }
    }
    Ok(())
}

fn print_retained_hub_row(
    retained: crate::core::bounded_file::StableRegularFile,
    path: PathBuf,
    repository: &str,
    revision: &str,
    paths: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let Ok(quant) = quant_type_from_gguf_file(retained.try_clone()?, &path) else {
        return Ok(());
    };
    if retained.is_stable()? && paths.insert(path.clone()) {
        print_hub_row(repository, revision, quant, &path);
    }
    Ok(())
}

fn print_hub_row(repository: &str, revision: &str, quant: QuantType, path: &Path) {
    println!(
        "{}",
        inventory_row([
            repository.to_owned(),
            short_revision(revision).to_owned(),
            quant.to_string(),
            "hf_hub_cache_unverified".to_owned(),
            "-".to_owned(),
            "?".to_owned(),
            path.to_string_lossy().into_owned(),
        ])
    );
}

fn is_projector_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(str::to_ascii_lowercase)
        .is_some_and(|name| name.starts_with("mmproj") || name.contains("-mmproj"))
}

fn resolve_hub_blob_target(
    revision: &str,
    relative_directory: &Path,
    target: &Path,
) -> Option<PathBuf> {
    use std::path::Component;

    if target.is_absolute() {
        return None;
    }
    let mut components = vec![OsString::from("snapshots"), OsString::from(revision)];
    for component in relative_directory.components() {
        let Component::Normal(name) = component else {
            return None;
        };
        components.push(name.to_os_string());
    }
    for component in target.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                components.pop()?;
            }
            Component::Normal(name) => components.push(name.to_os_string()),
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if components.first().is_none_or(|value| value != "blobs") || components.len() < 2 {
        return None;
    }
    Some(components.into_iter().skip(1).collect())
}

/// Newer `hf` versions link a repository's blob to one folder shared by the
/// whole cache: `../../blobs/<two digits>/<hash>`.
fn open_shared_blob(
    repository_blobs: &HubBlobAuthority,
    relative: &Path,
) -> Result<Option<(HubBlobAuthority, PathBuf, fs::File)>> {
    let Ok(target) = rustix::fs::readlinkat(&repository_blobs.file, relative, Vec::new()) else {
        return Ok(None);
    };
    let target = PathBuf::from(OsString::from_vec(target.into_bytes()));
    let (Ok(relative), Some(hub)) = (
        target.strip_prefix("../../blobs"),
        repository_blobs.path.ancestors().nth(2),
    ) else {
        return Ok(None);
    };
    let Some(file) = open_directory_at(&fs::File::open(hub)?, "blobs")? else {
        return Ok(None);
    };
    let Some(blob) = open_relative_regular(&file, relative)? else {
        return Ok(None);
    };
    let root = HubBlobAuthority { path: hub.join("blobs"), file };
    Ok(Some((root, relative.to_path_buf(), blob)))
}

fn open_relative_regular(root: &fs::File, relative: &Path) -> Result<Option<fs::File>> {
    use rustix::fs::{Mode, OFlags};

    let components = relative.components().collect::<Vec<_>>();
    if components.is_empty() {
        return Ok(None);
    }
    let mut directory = root.try_clone()?;
    for (index, component) in components.iter().enumerate() {
        let std::path::Component::Normal(name) = component else {
            return Ok(None);
        };
        let last = index + 1 == components.len();
        let mut flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
        if !last {
            flags |= OFlags::DIRECTORY;
        }
        let opened = match rustix::fs::openat(&directory, *name, flags, Mode::empty()) {
            Ok(fd) => fs::File::from(fd),
            Err(error)
                if matches!(
                    error,
                    rustix::io::Errno::NOENT | rustix::io::Errno::NOTDIR | rustix::io::Errno::LOOP
                ) =>
            {
                return Ok(None);
            }
            Err(error) => {
                return Err(std::io::Error::from_raw_os_error(error.raw_os_error()).into());
            }
        };
        if last {
            return Ok(opened.metadata()?.is_file().then_some(opened));
        }
        directory = opened;
    }
    Ok(None)
}

fn inventory_row<const N: usize>(fields: [String; N]) -> String {
    fields
        .iter()
        .map(|field| escape_inventory_field(field))
        .collect::<Vec<_>>()
        .join("\t")
}

fn escape_inventory_field(field: &str) -> String {
    let mut escaped = String::with_capacity(field.len());
    for character in field.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '\t' => escaped.push_str("\\t"),
            '\r' => escaped.push_str("\\r"),
            '\n' => escaped.push_str("\\n"),
            character
                if crate::serve::startup_progress::unsafe_display_char(character)
                    && (character as u32) <= 0xff =>
            {
                use std::fmt::Write as _;
                let _ = write!(escaped, "\\x{:02X}", character as u32);
            }
            character if crate::serve::startup_progress::unsafe_display_char(character) => {
                use std::fmt::Write as _;
                let _ = write!(escaped, "\\u{{{:X}}}", character as u32);
            }
            character => escaped.push(character),
        }
    }
    escaped
}

pub(super) fn scan_roots(model_dirs: &[PathBuf]) -> Result<Vec<ScanRoot>> {
    use rustix::fs::{FileType, Mode, OFlags};
    use std::os::unix::fs::MetadataExt;

    const MAX_LINKED_MODEL_ROOTS: usize = 64;

    let mut configured = vec![
        managed_model_root()?,
        std::env::current_dir()?.join("models"),
    ];
    configured.extend(model_dirs.iter().cloned());
    configured.sort();
    configured.dedup();

    let mut roots = Vec::new();
    let mut identities = BTreeSet::new();
    let mut configured_roots = Vec::new();
    for root in configured {
        if is_private_split_path(&root)
            || root
                .canonicalize()
                .ok()
                .is_some_and(|path| is_private_split_path(&path))
        {
            continue;
        }
        let Ok(directory) = rustix::fs::open(
            &root,
            OFlags::RDONLY
                | OFlags::DIRECTORY
                | OFlags::NOFOLLOW
                | OFlags::NONBLOCK
                | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map(fs::File::from) else {
            continue;
        };
        let metadata = directory.metadata()?;
        if !metadata.is_dir() || !identities.insert((metadata.dev(), metadata.ino())) {
            continue;
        }
        configured_roots.push(ScanRoot {
            path: root.clone(),
            directory: directory.try_clone()?,
        });
        roots.push(ScanRoot {
            path: root,
            directory,
        });
    }

    // Operators commonly organize large artifacts as one directory symlink
    // per model beneath ~/.local/share/hf2q/models. Enumerate each configured
    // directory through its retained descriptor, follow only direct child
    // directory links, and retain the opened target descriptor immediately.
    // Later retargeting therefore cannot redirect this scan. Final file-leaf
    // links are admitted by the retained walker below; nested directory-link
    // forests remain out of scope.
    let mut linked = 0_usize;
    for configured in configured_roots {
        let Ok(entries) = rustix::fs::Dir::read_from(&configured.directory) else {
            continue;
        };
        let mut names = entries
            .filter_map(std::result::Result::ok)
            .filter(|entry| entry.file_type() == FileType::Symlink)
            .map(|entry| OsString::from_vec(entry.file_name().to_bytes().to_vec()))
            .filter(|name| !matches!(name.as_bytes(), b"." | b".."))
            .collect::<Vec<_>>();
        names.sort();
        for name in names {
            if is_private_split_directory(&name) {
                continue;
            }
            if linked >= MAX_LINKED_MODEL_ROOTS {
                break;
            }
            let Ok(directory) = rustix::fs::openat(
                &configured.directory,
                &name,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map(fs::File::from) else {
                continue;
            };
            let metadata = directory.metadata()?;
            if !metadata.is_dir() || !identities.insert((metadata.dev(), metadata.ino())) {
                continue;
            }
            let link_path = configured.path.join(&name);
            let Ok(target) = link_path.canonicalize() else {
                continue;
            };
            if is_private_split_path(&target) {
                continue;
            }
            let Ok(target_metadata) = fs::metadata(&target) else {
                continue;
            };
            if !target_metadata.is_dir()
                || target_metadata.dev() != metadata.dev()
                || target_metadata.ino() != metadata.ino()
            {
                // The direct link was retargeted between descriptor open and
                // display-path resolution. Keep neither authority rather than
                // pairing one directory's FD with another directory's path.
                continue;
            }
            roots.push(ScanRoot {
                path: target,
                directory,
            });
            linked += 1;
        }
    }
    roots.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(roots)
}

pub(super) fn visit_files(
    root: &ScanRoot,
    visit: impl FnMut(&Path, &fs::Metadata, crate::core::bounded_file::StableRegularFile) -> Result<()>,
) -> Result<()> {
    visit_files_with_directory_hook(root, visit, |_| {})
}

fn visit_files_with_directory_hook(
    root: &ScanRoot,
    mut visit: impl FnMut(
        &Path,
        &fs::Metadata,
        crate::core::bounded_file::StableRegularFile,
    ) -> Result<()>,
    mut before_directory: impl FnMut(&Path),
) -> Result<()> {
    use rustix::fs::{Mode, OFlags};

    if is_private_split_path(&root.path) {
        return Ok(());
    }
    let root_fd = root.directory.try_clone()?;
    let root_authority = root_fd.try_clone()?;
    let root_path = root.path.clone();
    let mut queue =
        std::collections::VecDeque::from([(root_path.clone(), PathBuf::new(), root_fd, 0usize)]);
    let mut visited = 0usize;
    while let Some((directory, relative_directory, directory_fd, depth)) = queue.pop_front() {
        before_directory(&directory);
        let split = split_directory_artifacts(&directory);
        let mut entries = match rustix::fs::Dir::read_from(&directory_fd) {
            Ok(entries) => entries
                .filter_map(std::result::Result::ok)
                .filter_map(|entry| {
                    let bytes = entry.file_name().to_bytes();
                    (!matches!(bytes, b"." | b"..")).then(|| OsString::from_vec(bytes.to_vec()))
                })
                .collect::<Vec<_>>(),
            Err(_) => continue,
        };
        entries.sort();
        for name in entries {
            if is_private_split_directory(&name) {
                continue;
            }
            let display_path = directory.join(&name);
            if split.governs(&display_path) || is_nonfirst_split_shard(&display_path) {
                continue;
            }
            visited += 1;
            if visited > MAX_SCAN_ENTRIES {
                return Ok(());
            }
            let entry_fd = match rustix::fs::openat(
                &directory_fd,
                &name,
                OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            ) {
                Ok(fd) => fs::File::from(fd),
                Err(_) => {
                    let path = directory.join(&name);
                    let relative = relative_directory.join(&name);
                    let Some(stable) = crate::core::bounded_file::open_walked_operator_symlink(
                        root_authority.try_clone()?,
                        root_path.clone(),
                        relative,
                        &directory_fd,
                        &name,
                        &path,
                    )?
                    else {
                        continue;
                    };
                    let Some(target) = stable.canonical_path_for_identity()? else {
                        continue;
                    };
                    if is_private_split_path(&target)
                        || is_nonfirst_split_shard(&target)
                        || target.parent().is_some_and(|directory| {
                            split_directory_artifacts(directory).governs(&target)
                        })
                    {
                        continue;
                    }
                    let metadata = stable.try_clone()?.metadata()?;
                    visit(&path, &metadata, stable)?;
                    continue;
                }
            };
            let metadata = match entry_fd.metadata() {
                Ok(metadata) => metadata,
                Err(_) => continue,
            };
            let path = directory.join(&name);
            let relative = relative_directory.join(&name);
            if metadata.is_dir() && depth < MAX_SCAN_DEPTH {
                queue.push_back((path, relative, entry_fd, depth + 1));
            } else if metadata.is_file() {
                let Some(stable) = crate::core::bounded_file::StableRegularFile::from_walked_file(
                    root_authority.try_clone()?,
                    root_path.clone(),
                    relative,
                    &path,
                    entry_fd,
                    metadata.len(),
                )?
                else {
                    continue;
                };
                visit(&path, &metadata, stable)?;
            }
        }
    }
    Ok(())
}

fn print_split_inventory(
    bundle: &crate::core::split_artifact::ResolvedSplitBundle,
    paths: &mut BTreeSet<PathBuf>,
) {
    if !paths.insert(
        crate::serve::api::local_artifacts::split_bundle_inventory_key(bundle).to_path_buf(),
    ) {
        return;
    }
    if !paths.insert(bundle.first_shard_path().to_path_buf()) {
        return;
    }
    println!(
        "{}",
        inventory_row([
            "?".to_owned(),
            "?".to_owned(),
            bundle.manifest().profile.clone(),
            "unverified-local".to_owned(),
            "-".to_owned(),
            if bundle.projector_path().is_some() {
                "yes"
            } else {
                "no"
            }
            .to_owned(),
            bundle.first_shard_path().to_string_lossy().into_owned(),
        ])
    );
}
