//! Check an untrusted local generation against its own declared bytes. This is
//! not authentication against H: only `convert` has both pinned source files.
use super::*;
use std::os::unix::fs::FileExt;

#[derive(serde::Deserialize)]
struct Directory {
    tensors: Vec<StoredTensor>,
}

pub(crate) fn inspect(path: &Path) -> Result<String> {
    let bundle = existing(path)?;
    let manifest = bundle.manifest();
    let data = bundle
        .member(INKLING_RECEIPT)?
        .read_binding(&manifest.evidence[0], RECEIPT_BOUND)?;
    let Directory { tensors } = serde_json::from_slice(&data)?;
    ensure!(
        data == receipt(manifest, &tensors)?,
        "Inkling receipt identity mismatch"
    );
    let companion = |role| {
        manifest
            .companions
            .iter()
            .find(|c| c.role == role)
            .context("missing companion")
    };
    let vision = companion(SplitCompanionRole::VisionProjector)?;
    let mtp = companion(SplitCompanionRole::DsparkDrafter)?;
    let mut remaining = tensors.as_slice();
    let mut scratch = vec![0; 1 << 20];
    let mut bytes = 0;
    let catalog = super::super::catalog::catalog();
    for (record, arch, count, component) in [
        (
            &vision.file,
            vision.architecture.as_str(),
            422,
            Component::Vision,
        ),
        (&mtp.file, mtp.architecture.as_str(), 54, Component::Mtp),
        // 822 physical entries, minus 48 embedded scales, plus 40 direct ratios.
        (&manifest.text.shards[0], ENTRY.arch, 814, Component::Text),
    ] {
        let (entries, rest) = remaining
            .split_at_checked(count)
            .context("incomplete Inkling receipt")?;
        remaining = rest;
        let retained = bundle.member(&record.name)?;
        let plan = Plan::new(&catalog, component)?;
        let gguf = open_native(retained.file.try_clone()?, arch, record, entries, &plan)?;
        ensure!(
            gguf.metadata_string(KEY_PAIR_GENERATION) == Some(manifest.generation.as_str())
                && gguf.metadata_string("hf2q.inkling2.profile") == Some(INKLING_PROFILE)
                && gguf.metadata_string("hf2q.catalog.source_revision") == Some(REVISION),
            "{}: wrong pairing or source",
            record.name
        );
        if arch == ENTRY.arch {
            ensure!(
                gguf.metadata_string(KEY_MMPROJ_SHA256) == Some(vision.file.sha256.as_str())
                    && gguf.metadata_string(MTP_SHA) == Some(mtp.file.sha256.as_str())
                    && gguf.metadata_string(mlx_native::gguf::inkling::ENCODING_KEY)
                        == Some(mlx_native::gguf::inkling::ENCODING),
                "wrong Inkling encoding or companion binding"
            );
        }
        let mut whole = Sha256::new();
        let mut offset = 0u64;
        let mut read = |mut size: u64, mut tensor: Option<&mut Sha256>| -> Result<()> {
            while size != 0 {
                let n = size.min(scratch.len() as u64) as usize;
                retained.file.read_exact_at(&mut scratch[..n], offset)?;
                whole.update(&scratch[..n]);
                if let Some(hash) = &mut tensor {
                    hash.update(&scratch[..n]);
                }
                offset += n as u64;
                size -= n as u64;
            }
            Ok(())
        };
        let mut cursor = gguf
            .shard_info(0)
            .context("missing GGUF directory")?
            .tensor_data_offset;
        read(cursor, None)?;
        for entry in entries {
            ensure!(
                entry.member == record.name && entry.absolute_offset == cursor,
                "misplaced {}",
                entry.name
            );
            let mut hash = Sha256::new();
            read(entry.bytes, Some(&mut hash))?;
            ensure!(
                hex::encode(hash.finalize()) == entry.sha256,
                "tensor digest mismatch: {}",
                entry.name
            );
            let end = cursor + entry.bytes;
            cursor = end.next_multiple_of(32);
            read(cursor - end, None)?;
        }
        ensure!(
            cursor == record.bytes && hex::encode(whole.finalize()) == record.sha256,
            "member digest or extent mismatch: {}",
            record.name
        );
        retained.validate()?;
        bytes += record.bytes;
    }
    ensure!(remaining.is_empty(), "extra tensor receipt entries");
    Ok(format!("Family: Inkling 2 Mini (inkling2_loop)\nProfile: {INKLING_PROFILE}\nGeneration: {}\nText identity: {}\nVerified local receipt: {} GGUF tensors, {bytes} bytes including vision and bundled MTP\nNo HF source authentication or runtime admission. {COMPATIBILITY}", manifest.generation, manifest.text.identity_sha256, tensors.len()))
}
