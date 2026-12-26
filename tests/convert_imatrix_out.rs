//! `hf2q convert --imatrix-out` must not destroy another file of the convert.

use std::path::Path;
use std::process::Command;

fn convert(folder: &Path, options: &[&str]) -> (bool, String) {
    let run = Command::new(env!("CARGO_BIN_EXE_hf2q"))
        .current_dir(folder)
        .args([
            "convert",
            "./source",
            "--quant",
            "q8_0",
            "--output",
            "model.gguf",
        ])
        .args(options)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&run.stderr).into_owned();
    (run.status.success(), text)
}

/// The refusals come before the weights are read, so a config is enough.
#[test]
fn imatrix_out_refuses_the_other_files_of_the_convert() {
    let folder = tempfile::tempdir().unwrap();
    let at = |name: &str| folder.path().join(name);
    std::fs::create_dir(at("source")).unwrap();
    std::fs::write(
        at("source/config.json"),
        r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","vision_config":{}}"#,
    )
    .unwrap();
    let files = [
        "model.gguf",
        "model-mmproj.gguf",
        "in.gguf",
        "corpus.txt",
        "mine.gguf",
    ];
    for name in files {
        std::fs::write(at(name), name).unwrap();
    }
    std::os::unix::fs::symlink("model.gguf", at("link.gguf")).unwrap();
    std::fs::hard_link(at("model.gguf"), at("hard.gguf")).unwrap();
    let absolute = at("model.gguf");
    let absolute = absolute.to_str().unwrap();
    let input = ["--imatrix", "in.gguf"];
    let corpus = ["--imatrix-corpus", "user-file:corpus.txt"];
    let refused = |options: &[&str], out: &str, reason: &str| {
        let (done, text) = convert(folder.path(), &[options, &["--imatrix-out", out]].concat());
        assert!(!done, "{out} was accepted");
        assert!(text.contains(reason), "{out}: {text}");
    };
    for (matrix, out, other) in [
        (input, "model.gguf", "model.gguf"),
        (input, "source/../model.gguf", "model.gguf"),
        (input, absolute, "model.gguf"),
        (input, "link.gguf", "model.gguf"),
        (input, "hard.gguf", "model.gguf"),
        (input, "model-mmproj.gguf", "model-mmproj.gguf"),
        (input, "MODEL.gguf.receipt.json", "model.gguf.receipt.json"),
        (input, "./in.gguf", "in.gguf"),
        (corpus, "corpus.txt", "corpus.txt"),
    ] {
        refused(&matrix, out, &format!("is the same file as {other}"));
    }
    refused(
        &input,
        "source/config.json",
        "is a file of the source model",
    );
    refused(
        &input,
        "mine.gguf",
        "already exists and is not an imatrix file",
    );
    refused(
        &input,
        "missing/../model.gguf",
        "goes through a folder that does not exist",
    );
    let no_clobber = ["--imatrix", "in.gguf", "--no-clobber"];
    refused(
        &no_clobber,
        "mine.gguf",
        "already exists and this convert replaces no files",
    );
    for name in files {
        assert_eq!(std::fs::read(at(name)).unwrap(), name.as_bytes());
    }
    assert!(!at("model.gguf.conversion-operation.pair.lock").exists());
}
