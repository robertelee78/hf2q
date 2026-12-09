use std::fs;
use std::os::unix::fs::symlink;

use super::*;

#[test]
fn unsealed_member_open_never_follows_a_symlink_or_accepts_hardlinks() {
    for hardlink in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("model.hf2q.json");
        let workspace = GenerationWorkspace::create(&output).unwrap();
        let outside = temp.path().join("operator-file");
        fs::write(&outside, b"preserve operator data").unwrap();
        let staged = workspace.staged_path("member.gguf").unwrap();
        if hardlink {
            fs::hard_link(&outside, &staged).unwrap();
        } else {
            symlink(&outside, &staged).unwrap();
        }
        assert!(workspace.seal_member("member.gguf").is_err());
        drop(workspace);
        assert!(recover_pending(&output).is_err());
        assert_eq!(fs::read(&outside).unwrap(), b"preserve operator data");
        assert!(fs::symlink_metadata(&staged).is_ok());
    }
}

#[test]
fn crash_between_stage_creation_and_identity_recording_requires_operator_resolution() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("model.hf2q.json");
    let workspace = GenerationWorkspace::create(&output).unwrap();
    let stage = workspace.staged_dir().to_path_buf();
    {
        let mut intent = workspace.intent.borrow_mut();
        intent.value.stage_identity = None;
        intent
            .save(&workspace.transactions, &workspace.key)
            .unwrap();
    }
    drop(workspace);
    assert!(matches!(
        recover_pending(&output),
        Err(SplitPublicationError::RecoveryRefused(_))
    ));
    assert!(stage.is_dir());
    assert!(!output.exists());
}

#[test]
fn logical_parent_substitution_cannot_redirect_any_staged_output() {
    let temp = tempfile::tempdir().unwrap();
    let parent = temp.path().join("destination");
    fs::create_dir(&parent).unwrap();
    let workspace = GenerationWorkspace::create(&parent.join("model.hf2q.json")).unwrap();
    let moved = temp.path().join("retained-original");
    fs::rename(&parent, &moved).unwrap();
    fs::create_dir(&parent).unwrap();
    fs::write(parent.join("operator-file"), b"do not touch").unwrap();
    assert!(workspace.staged_path("next.gguf").is_err());
    assert_eq!(
        fs::read(parent.join("operator-file")).unwrap(),
        b"do not touch"
    );
    assert!(moved.join(SPLIT_GENERATIONS_DIR).is_dir());
}

#[test]
fn replacement_of_a_sealed_member_with_identical_bytes_is_not_adopted() {
    let temp = tempfile::tempdir().unwrap();
    let workspace = GenerationWorkspace::create(&temp.path().join("model.hf2q.json")).unwrap();
    let path = workspace.staged_path("member.gguf").unwrap();
    fs::write(&path, b"same bytes").unwrap();
    let file = fs::File::open(&path).unwrap();
    let seal = seal_conversion_output(&file, &file.metadata().unwrap()).unwrap();
    fs::rename(&path, workspace.staged_dir().join("held-original")).unwrap();
    fs::write(&path, b"same bytes").unwrap();
    assert!(workspace.adopt_sealed_member("member.gguf", seal).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"same bytes");
}
