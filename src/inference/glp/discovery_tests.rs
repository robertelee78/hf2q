use super::*;

fn no_discovery() -> Result<String> {
    panic!("explicit reference must not need model discovery")
}

struct MockHub {
    revision: String,
    filenames: Vec<String>,
    downloads: Vec<(String, String, String)>,
    inventories: usize,
    cached: Option<PathBuf>,
    inkling_search: bool,
    download_path: PathBuf,
}

impl MockHub {
    fn new(filenames: &[&str]) -> Self {
        Self {
            revision: "a".repeat(40),
            filenames: filenames.iter().map(|name| name.to_string()).collect(),
            downloads: Vec::new(),
            inventories: 0,
            cached: None,
            inkling_search: false,
            download_path: PathBuf::from("mock-cache/vector.gguf"),
        }
    }
}

impl GlpHub for MockHub {
    fn cached(&mut self, _: &ResolvedHfModelReference, _: &str) -> Option<PathBuf> {
        self.cached.clone()
    }

    fn search(&mut self, author: &str, search: &str, _: usize) -> Result<Vec<String>> {
        ensure!(self.inkling_search, "unexpected Hub search");
        assert_eq!(author, "msuiche");
        assert_eq!(search, "Inkling-2-Mini-abliterated-cyber-GLP-");
        Ok(vec![format!("{author}/{search}48")])
    }

    fn inventory(&mut self, _: &HfModelReference) -> Result<RepositoryInventory> {
        self.inventories += 1;
        Ok(RepositoryInventory {
            revision: self.revision.clone(),
            filenames: self.filenames.clone(),
        })
    }

    fn download(
        &mut self,
        reference: &ResolvedHfModelReference,
        filename: &str,
    ) -> Result<PathBuf> {
        self.downloads.push((
            reference.repo_id().into(),
            reference.revision().into(),
            filename.into(),
        ));
        Ok(self.download_path.clone())
    }
}

#[test]
fn explicit_repository_resolves_and_downloads_exact_inventory_commit() {
    let mut hub = MockHub::new(&["README.md", "vector.gguf"]);
    let resolved = resolve_reference(Path::new("example/vector"), no_discovery, &mut hub).unwrap();
    assert_eq!(
        hub.downloads,
        vec![(
            "example/vector".into(),
            "a".repeat(40),
            "vector.gguf".into()
        )]
    );
    assert_eq!(resolved.source_revision, Some("a".repeat(40)));
}

#[test]
fn explicit_file_url_selects_among_multiple_files_and_pins_branch() {
    let mut hub = MockHub::new(&["vectors/first.gguf", "vectors/second.gguf"]);
    let url = "https://huggingface.co/example/vector/resolve/release/vectors/second.gguf";
    resolve_reference(Path::new(url), no_discovery, &mut hub).unwrap();
    assert_eq!(
        hub.downloads,
        vec![(
            "example/vector".into(),
            "a".repeat(40),
            "vectors/second.gguf".into()
        )]
    );
}

#[test]
fn ambiguous_files_fail_before_any_download_in_any_inventory_order() {
    for names in [["first.gguf", "second.gguf"], ["second.gguf", "first.gguf"]] {
        let mut hub = MockHub::new(&names);
        let error = resolve_hub(
            HfModelReference::parse("example/vector", None).unwrap(),
            &mut hub,
        )
        .unwrap_err();
        assert!(error.to_string().contains("ambiguous GLP files"));
        assert!(hub.downloads.is_empty());
    }
}

#[test]
fn wrong_explicit_commit_is_rejected_before_download() {
    let mut hub = MockHub::new(&["vector.gguf"]);
    let url = format!(
        "https://huggingface.co/example/vector/resolve/{}/vector.gguf",
        "b".repeat(40)
    );
    assert!(resolve_hub(HfModelReference::parse(&url, None).unwrap(), &mut hub).is_err());
    assert!(hub.downloads.is_empty());
}

#[test]
fn missing_or_mutable_inventory_commit_is_rejected() {
    for revision in ["", "main", "xyz"] {
        let mut hub = MockHub::new(&["vector.gguf"]);
        hub.revision = revision.into();
        assert!(resolve_hub(
            HfModelReference::parse("example/vector", None).unwrap(),
            &mut hub
        )
        .is_err());
        assert!(hub.downloads.is_empty());
    }
}

#[test]
fn unsafe_duplicate_missing_or_non_gguf_inventory_never_downloads() {
    for files in [
        vec!["../vector.gguf"],
        vec!["vector.gguf", "vector.gguf"],
        vec!["README.md"],
        vec![],
    ] {
        let mut hub = MockHub::new(&files);
        assert!(resolve_hub(
            HfModelReference::parse("example/vector", None).unwrap(),
            &mut hub
        )
        .is_err());
        assert!(hub.downloads.is_empty());
    }
    let mut hub = MockHub::new(&["vector.gguf"]);
    let url = "https://huggingface.co/example/vector/blob/main/missing.gguf";
    assert!(resolve_hub(HfModelReference::parse(url, None).unwrap(), &mut hub).is_err());
    assert!(hub.downloads.is_empty());
}

#[test]
fn existing_local_file_uses_no_hub_operations() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut hub = MockHub::new(&[]);
    let resolved = resolve_reference(file.path(), no_discovery, &mut hub).unwrap();
    assert_eq!(resolved.path, file.path());
    assert!(resolved.source_repo.is_none());
    assert_eq!(hub.inventories, 0);
    assert!(hub.downloads.is_empty());
}

#[test]
fn missing_local_paths_and_untrusted_urls_do_not_fall_back_to_hub() {
    let mut hub = MockHub::new(&[]);
    for value in [
        "./missing.gguf",
        "/missing/vector.gguf",
        "dir/missing.gguf",
        "https://example.com/vector.gguf",
    ] {
        assert!(resolve_reference(Path::new(value), no_discovery, &mut hub).is_err());
    }
    assert_eq!(hub.inventories, 0);
    assert!(hub.downloads.is_empty());
}

#[test]
fn multiple_repositories_are_ambiguous_regardless_of_coverage_or_order() {
    let search = "Example-Model-abliterated-cyber-GLP-";
    let first = format!("msuiche/{search}1");
    let second = format!("msuiche/{search}2");
    for repos in [vec![first.clone(), second.clone()], vec![second, first]] {
        assert!(unique_discovery_repo(search, repos)
            .unwrap_err()
            .to_string()
            .contains("ambiguous GLP repositories"));
    }
}

#[test]
fn published_deepseek_repository_is_a_discovery_candidate() {
    let search = "DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-";
    let shipped = "msuiche/DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-29-L10-38-a4";
    let wrong_base = "msuiche/DeepSeek-V4-Flash-0731X-abliterated-cyber-GLP-29-L10-38-a4";
    assert_eq!(
        unique_discovery_repo(search, vec![wrong_base.into(), shipped.into()]).unwrap(),
        shipped
    );
    assert!(unique_discovery_repo(search, vec![wrong_base.into()]).is_err());
}

#[test]
fn published_repository_and_alternate_same_base_are_ambiguous() {
    let search = "DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-";
    let shipped = "msuiche/DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-29-L10-38-a4";
    let alternate = "msuiche/DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-28-L11-38-a4";
    for repos in [
        vec![shipped.into(), alternate.into()],
        vec![alternate.into(), shipped.into()],
    ] {
        assert!(unique_discovery_repo(search, repos)
            .unwrap_err()
            .to_string()
            .contains("ambiguous GLP repositories"));
    }
}

#[test]
fn published_residual_repository_is_a_candidate_without_admitting_near_matches() {
    let search = "DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-";
    let residual = "msuiche/DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-42-residual-L1-42-a1.5";
    let near_matches = [
        "other/DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-42-residual-L1-42-a1.5",
        "msuiche/DeepSeek-V4-Flash-0731X-abliterated-cyber-GLP-42-residual-L1-42-a1.5",
        "msuiche/DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-42-residualx-L1-42-a1.5",
    ];
    for near_match in near_matches {
        assert!(unique_discovery_repo(search, vec![near_match.into()]).is_err());
        assert_eq!(
            unique_discovery_repo(search, vec![near_match.into(), residual.into()]).unwrap(),
            residual
        );
    }
}

#[test]
fn published_same_checkpoint_site_variants_are_ambiguous_in_either_order() {
    let search = "DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-";
    let original = "msuiche/DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-29";
    let residual = "msuiche/DeepSeek-V4-Flash-0731-abliterated-cyber-GLP-42-residual-L1-42-a1.5";
    for repos in [
        vec![original.into(), residual.into()],
        vec![residual.into(), original.into()],
    ] {
        let error = unique_discovery_repo(search, repos)
            .unwrap_err()
            .to_string();
        assert!(error.contains("ambiguous GLP repositories"), "{error}");
        assert!(error.contains(original), "{error}");
        assert!(error.contains(residual), "{error}");
    }
}

#[test]
fn only_recognized_layer_and_dose_suffixes_are_candidates() {
    for tail in [
        "29",
        "29-L10-38-a4",
        "29-L10-38-a0.25",
        "29-L10-38-a0",
        "42-residual",
        "42-residual-L1-42-a1.5",
    ] {
        assert!(weightless_artifact_suffix(tail), "{tail}");
    }
    for tail in [
        "0",
        "29-extra",
        "29-L10-38",
        "29-L38-10-a4",
        "29-L0-28-a4",
        "29-L10-38-a-1",
        "29-L10-38-a1.2.3",
        "29-L10-38-a4-extra",
        "42-residualx-L1-42-a1.5",
        "42-xresidual-L1-42-a1.5",
        "42-residual-residual-L1-42-a1.5",
        "42-residual-L0-42-a1.5",
        "42-residual-L42-1-a1.5",
        "42-residual-L1-42-aNaN",
        "42-residual-L1-42-a1.5-extra",
    ] {
        assert!(!weightless_artifact_suffix(tail), "{tail}");
    }
}

#[test]
fn discovery_filters_author_and_full_convention_and_rejects_incomplete_search() {
    let search = "Example-Model-abliterated-cyber-GLP-";
    let target = format!("msuiche/{search}12");
    let repos = vec![
        target.clone(),
        format!("other/{search}1"),
        format!("msuiche/{search}2-extra"),
    ];
    assert_eq!(unique_discovery_repo(search, repos).unwrap(), target);
    assert!(unique_discovery_repo(search, vec![]).is_err());
    assert!(unique_discovery_repo(search, vec![target; MAX_DISCOVERY_REPOS + 1]).is_err());
}

#[test]
fn transport_failure_is_fatal_without_selecting_cached_or_other_files() {
    struct Unavailable;
    impl GlpHub for Unavailable {
        fn cached(&mut self, _: &ResolvedHfModelReference, _: &str) -> Option<PathBuf> {
            None
        }
        fn search(&mut self, _: &str, _: &str, _: usize) -> Result<Vec<String>> {
            bail!("offline")
        }
        fn inventory(&mut self, _: &HfModelReference) -> Result<RepositoryInventory> {
            bail!("offline")
        }
        fn download(&mut self, _: &ResolvedHfModelReference, _: &str) -> Result<PathBuf> {
            panic!("must not download")
        }
    }
    let error = resolve_reference(Path::new("example/vector"), no_discovery, &mut Unavailable)
        .unwrap_err();
    assert!(error.to_string().contains("offline"));
}

#[test]
fn inkling_auto_uses_the_locked_checkpoint_and_refuses_ambiguous_files() {
    let mut hub = MockHub::new(&["first.gguf", "second.gguf"]);
    hub.inkling_search = true;
    let error = load_inkling_with(Path::new("auto"), Some(0.), &mut hub).unwrap_err();
    assert!(error.to_string().contains("ambiguous GLP files"), "{error}");
    assert!(hub.downloads.is_empty());
}

#[test]
fn inkling_rechecks_local_size_even_at_zero_dose() {
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(1024 * 1024 + 1).unwrap();
    let mut hub = MockHub::new(&[]);
    let error = load_inkling_with(file.path(), Some(0.), &mut hub).unwrap_err();
    assert!(error.to_string().contains("1 MiB"), "{error}");
    assert_eq!(hub.inventories, 0);
}

#[test]
fn load_resolution_refuses_architectures_that_would_ignore_glp() {
    // A family whose engine never reads the vector must fail the load rather
    // than serve unsteered. The refusal comes before any file or Hub access.
    // (#299, 2026-10-13: gemma4 left this refused set — it joined
    // GLP_SERVING_ARCHITECTURES with the residual_stream_post_layer arm —
    // so the refused example is an architecture with no engine at all.)
    let error = resolve_glp_for_load(
        Path::new("msuiche/Example-GLP"),
        Path::new("/nonexistent/llama3.gguf"),
        "llama3",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("not supported for `llama3`"), "{error}");
    for architecture in GLP_SERVING_ARCHITECTURES {
        assert!(error.contains(architecture), "{error}");
    }
    // The dispatch matrix's gemma4 case: the gate passes gemma4 through and
    // the load then fails CLOSED on the unusable reference (never silently
    // unsteered) — the same contract the qwen35 case below proves.
    let model = tempfile::NamedTempFile::new().unwrap();
    let gemma_error =
        resolve_glp_for_load(Path::new("/missing/vector.gguf"), model.path(), "gemma4")
            .unwrap_err();
    assert!(
        format!("{gemma_error:#}").contains("/missing/vector.gguf"),
        "{gemma_error:#}"
    );
}

#[test]
fn load_resolution_fails_closed_for_a_supported_architecture() {
    // A supported family with an unusable reference fails the load with the
    // reference named, instead of loading the model unsteered.
    let model = tempfile::NamedTempFile::new().unwrap();
    let error = resolve_glp_for_load(Path::new("/missing/vector.gguf"), model.path(), "qwen35")
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("/missing/vector.gguf"),
        "{error:#}"
    );
}

// Tiny independent transport fixture; production uses FLASH1214_GLP, not these
// bytes. Exercise the same pinned resolver without networking or model loading.
const PINNED_FIXTURE: PinnedArtifact = PinnedArtifact {
    repository: "example/vector",
    revision: "0123456789abcdef0123456789abcdef01234567",
    filename: "nested/vector.gguf",
    sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    bytes: 3,
};

#[test]
fn pinned_auto_asset_is_local_first_and_consumer_rechecks_original_pin() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), b"abc").unwrap();
    let mut hub = MockHub::new(&[]);
    hub.cached = Some(file.path().into());
    let resolved = resolve_pinned_with(&PINNED_FIXTURE, &mut hub).unwrap();
    assert_eq!(resolved.path, file.path());
    assert_eq!(resolved.source_revision.as_deref(), Some("0123456789abcdef0123456789abcdef01234567"));
    assert_eq!(hub.inventories, 0);
    assert!(hub.downloads.is_empty());
    validate_resolved_policy_bytes(file.path(), b"abc").unwrap();
    // The path still exists and is the same size, but it no longer owns the
    // bytes selected by automatic policy. The final consumer must refuse.
    std::fs::write(file.path(), b"bad").unwrap();
    assert!(validate_resolved_policy_bytes(file.path(), b"bad").is_err());
}

#[test]
fn pinned_asset_download_never_searches_or_resolves_a_mutable_inventory() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), b"abc").unwrap();
    let mut hub = MockHub::new(&["unrelated.gguf"]);
    hub.download_path = file.path().into();
    let resolved = resolve_pinned_with(&PINNED_FIXTURE, &mut hub).unwrap();
    assert_eq!(hub.inventories, 0);
    assert_eq!(hub.downloads, vec![(
        "example/vector".into(),
        "0123456789abcdef0123456789abcdef01234567".into(),
        "nested/vector.gguf".into(),
    )]);
    assert_eq!(resolved.source_filename.as_deref(), Some("nested/vector.gguf"));
}

#[test]
fn corrupt_or_wrong_length_pinned_cache_is_fatal_without_replacement_download() {
    for bytes in [b"bad".as_slice(), b"too long".as_slice()] {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), bytes).unwrap();
        let mut hub = MockHub::new(&[]);
        hub.cached = Some(file.path().into());
        assert!(resolve_pinned_with(&PINNED_FIXTURE, &mut hub).is_err());
        assert_eq!(hub.inventories, 0);
        assert!(hub.downloads.is_empty());
    }
}

#[test]
fn corrupt_download_is_fatal_and_never_selects_another_artifact() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), b"bad").unwrap();
    let mut hub = MockHub::new(&["other.gguf"]);
    hub.download_path = file.path().into();
    assert!(resolve_pinned_with(&PINNED_FIXTURE, &mut hub).is_err());
    assert_eq!(hub.downloads, vec![(
        "example/vector".into(),
        "0123456789abcdef0123456789abcdef01234567".into(),
        "nested/vector.gguf".into(),
    )]);
    assert_eq!(hub.inventories, 0);
}

#[test]
fn unverified_flash_target_refuses_auto_before_artifact_resolution() {
    let model = tempfile::NamedTempFile::new().unwrap();
    let error = resolve_glp_for_load(Path::new("auto"), model.path(), "deepseek41").unwrap_err();
    assert!(matches!(error, GlpLoadError::Unusable(_)));
}
