//! Inspection verifies the local declaration. Inference additionally authenticates
//! every header and tensor against the independent C2 audit, not the declaration.
use super::*;
use std::os::unix::fs::FileExt;

mod pins;

pub(crate) struct VerifiedSet {
    pub text: GgufFile,
    pub projector: GgufFile,
    pub draft: GgufFile,
    pub identity: String,
    bundle: ResolvedSplitBundle,
}

impl VerifiedSet {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        ensure!(
            std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
            "experimental Inkling requires HF2Q_UNSAFE_EXPERIMENTS=1"
        );
        let bundle = existing(path)?;
        let ([projector, draft, text], _, _) = verify(&bundle, true)?;
        let set = Self {
            identity: bundle.manifest().text.identity_sha256.clone(),
            text,
            projector,
            draft,
            bundle,
        };
        set.validate()?;
        Ok(set)
    }

    pub(crate) fn projector_path(&self) -> &Path {
        self.bundle.projector_path().expect("verified projector")
    }

    /// Repeat after placement, before exposing any tensors to execution.
    pub(crate) fn validate(&self) -> Result<()> {
        let manifest = self.bundle.manifest();
        ensure!(
            self.identity == manifest.text.identity_sha256
                && self.projector_path() == self.bundle.member("mmproj.gguf")?.path
                && [&self.text, &self.projector, &self.draft].iter().all(|file| {
                    file.metadata_string(KEY_PAIR_GENERATION) == Some(manifest.generation.as_str())
                }),
            "mixed Inkling generation at placement"
        );
        for record in self.bundle.manifest().files() {
            self.bundle.member(&record.name)?;
        }
        Ok(())
    }
}

#[derive(serde::Deserialize)]
struct Directory {
    producer: String,
    tensors: Vec<StoredTensor>,
}

pub(crate) fn inspect(path: &Path) -> Result<String> {
    let bundle = existing(path)?;
    let (_, count, bytes) = verify(&bundle, false)?;
    let manifest = bundle.manifest();
    Ok(format!("Family: Inkling 2 Mini (inkling2_loop)\nProfile: {INKLING_PROFILE}\nGeneration: {}\nText identity: {}\nVerified local receipt: {count} GGUF tensors, {bytes} bytes including vision and bundled MTP\nNo HF source authentication or runtime admission. {COMPATIBILITY}", manifest.generation, manifest.text.identity_sha256))
}

fn verify(bundle: &ResolvedSplitBundle, authenticate: bool) -> Result<([GgufFile; 3], usize, u64)> {
    let mut members = Vec::with_capacity(3);
    let manifest = bundle.manifest();
    let data = bundle
        .member(INKLING_RECEIPT)?
        .read_binding(&manifest.evidence[0], RECEIPT_BOUND)?;
    let Directory { producer, tensors } = serde_json::from_slice(&data)?;
    ensure!(
        data == receipt(manifest, &tensors, &producer)?,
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
        if authenticate {
            pins::check(&retained.file, &gguf, component, entries)?;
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
        members.push(gguf);
    }
    ensure!(remaining.is_empty(), "extra tensor receipt entries");
    let files = members.try_into().map_err(|_| anyhow::anyhow!("incomplete Inkling set"))?;
    Ok((files, tensors.len(), bytes))
}
