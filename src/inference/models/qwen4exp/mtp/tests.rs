use super::*;
use crate::inference::models::qwen4exp::cache::{self, replay, Backend, Cache, Component, Payload};
use crate::input::hf_download::qwen4::REVISION;
use mlx_native::KernelRegistry;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, path::PathBuf};

mod captures;
mod source;

type Tensors<'a> = HashMap<String, TensorView<'a>>;

fn path(key: &str) -> Result<PathBuf> {
    Ok(std::env::var_os(key)
        .with_context(|| format!("missing {key}"))?
        .into())
}

fn checked(review: &Value, root: &Path, name: &str) -> Result<Vec<u8>> {
    let data = fs::read(root.join(name))?;
    ensure!(
        review["artifact_sha256"][name] == hex::encode(Sha256::digest(&data)),
        "unreviewed {name}"
    );
    Ok(data)
}

fn tensors(data: &[u8]) -> Result<Tensors<'_>> {
    Ok(SafeTensors::deserialize(data)?
        .tensors()
        .into_iter()
        .collect())
}

fn refused<T>(result: Result<T>, reason: Refusal) -> Result<()> {
    let err = result.err().with_context(|| format!("admitted {reason}"))?;
    ensure!(
        err.downcast_ref::<Refusal>() == Some(&reason),
        "expected {reason}, got {err:#}"
    );
    Ok(())
}

fn mismatch(source: &Source, device: &MlxDevice) -> Result<()> {
    // A zero mapping budget makes the ordering observable: a wrong identity
    // must be rejected by its own typed error before the placement gate.
    let reject = |change: fn(&mut Descriptor), reason| {
        let mut expected = source.descriptor().clone();
        change(&mut expected);
        refused(source.load(&expected, device, 0), reason)
    };
    reject(|d| d.kind = DraftKind::DFlash2, Refusal::DraftKind)?;
    reject(|d| d.revision.push('0'), Refusal::Revision)?;
    reject(|d| d.draft_payload[0] ^= 1, Refusal::Revision)?;
    reject(
        |d| d.architecture = "Qwen4ForConditionalGeneration".into(),
        Refusal::Architecture,
    )?;
    reject(|d| d.block -= 1, Refusal::Architecture)?;
    reject(|d| d.profile.push_str("-other"), Refusal::Architecture)?;
    reject(|d| d.token_map[31] ^= 1, Refusal::TokenMap)?;
    reject(|d| d.model_set[31] ^= 1, Refusal::Target)?;
    reject(|d| d.target_payload[0] ^= 1, Refusal::Target)?;
    reject(|d| d.capture_width = d.hidden, Refusal::Capture)?;
    reject(|d| d.capture = CaptureSite::PostMixer, Refusal::Capture)?;
    reject(
        |d| d.capture = CaptureSite::PreFinalMixer { after_layer: 0 },
        Refusal::Capture,
    )?;
    refused(
        source.load(source.descriptor(), device, source.placement().total() - 1),
        Refusal::Placement,
    )
}

fn stage_cache(
    device: &MlxDevice,
    draft: &NativeMtp<'_>,
    recipe: &replay::Recipe,
    media: &Tensors<'_>,
    data: &Tensors<'_>,
) -> Result<Cache> {
    let mut identity = cache::tests::identity();
    let descriptor = draft.target().descriptor();
    identity.model_set = descriptor.model_set;
    identity.profile = Sha256::digest(&descriptor.profile).into();
    identity.tokenizer = descriptor.token_map;
    identity.native_mtp = Some(draft.fingerprint()?);
    let plan = cache::tests::tiny(&identity)?;
    let (target, mtp) = replay::positions(media, recipe);
    let n = target.len();
    let planes = replay::Capture::new(data, Dtype::BF16, n, n);
    let limit = plan.bytes(n, true)?.total()?;
    let mut slot = Cache::allocate(plan, n, Backend::Metal(device), limit)?;
    let h = descriptor.capture_width;
    let post = captures::words(data, "3.post", &[1, n, h])?;
    let tap = draft
        .target()
        .capture(descriptor.capture, &post[(n - 1) * h..])?;
    let mut tx = slot.transaction(slot.ticket(), limit)?;
    tx.stage(&target, &mtp, |request| {
        Ok(Payload::Host(
            if request.plane.component == Component::PreMixer {
                bytemuck::cast_slice(tap.bits())
            } else {
                planes.span(request)
            },
        ))
    })?;
    tx.prepare(n)?.publish();
    eprintln!(
        "D1 G1 device cache {:?} anchor={} bytes",
        slot.owned(),
        slot.image_bytes()?
    );
    Ok(slot)
}

fn run(official: bool) -> Result<()> {
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let b2 = path("HF2Q_QWEN4_B2")?;
    let root = if official {
        path("HF2Q_QWEN4_SOURCE")?
    } else {
        b2.join("checkpoint")
    };
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/fixtures");
    let review: Value =
        serde_json::from_slice(&fs::read(fixtures.join("adr069-oracle-review.json"))?)?;
    let input = fs::read(fixtures.join("adr069-oracle.json"))?;
    ensure!(
        review["recipe_sha256"] == hex::encode(Sha256::digest(&input)),
        "unreviewed recipe"
    );
    let recipe: replay::Recipe = serde_json::from_slice(&input)?;
    let schedule = if official {
        "real.safetensors"
    } else {
        "bf16.prefill.safetensors"
    };
    let bytes = checked(&review, &b2, schedule)?;
    let data = tensors(&bytes)?;
    let media_bytes = if official {
        None
    } else {
        Some(checked(&review, &b2, "bf16.media.safetensors")?)
    };
    let media = media_bytes.as_deref().map(tensors).transpose()?;
    let manifest = path("HF2Q_QWEN4_MANIFEST")?;
    let source = Source::open(&manifest).context("verified C2 publication and revision")?;
    let original = Arc::downgrade(&source.set);
    let binding = source.descriptor();
    let (revision, block, width) = if official {
        (REVISION, 40, 8192)
    } else {
        ("adr069-b2", 4, 64)
    };
    ensure!(
        binding.revision == revision
            && binding.block == block
            && binding.capture_width == width
            && binding.capture
                == (CaptureSite::PreFinalMixer {
                    after_layer: block - 1
                })
            && binding.kind == DraftKind::NativeMtp
            && binding.architecture == "Qwen4MoeForConditionalGeneration",
        "wrong source binding: {binding:?}"
    );
    let mut map = Sha256::new();
    for file in [
        "tiktoken.model",
        "tokenizer_config.json",
        "generation_config.json",
    ] {
        let content = fs::read(root.join(file))?;
        map.update((content.len() as u64).to_le_bytes());
        map.update(content);
    }
    ensure!(
        hex::encode(map.finalize()) == hex::encode(binding.token_map),
        "token map differs from source"
    );
    let device = MlxDevice::new()?;
    mismatch(&source, &device).context("before placement")?;
    let placement = source.placement();
    ensure!(
        placement.total()
            <= if official {
                4usize << 30
            } else {
                32usize << 20
            },
        "excessive D1 charge {placement:?}"
    );
    let (target, draft) = source.load(binding, &device, placement.total())?;
    ensure!(
        std::ptr::eq(target.as_ref(), draft.target()),
        "target I/O duplicated"
    );
    let shared = Arc::downgrade(&target);
    eprintln!("D1 {revision} manifest={} source={} set={} target={} draft={} tokens={} fingerprint={} inputs={:?}",
        manifest.display(),root.display(),hex::encode(binding.model_set),hex::encode(binding.target_payload),hex::encode(binding.draft_payload),
        hex::encode(binding.token_map),hex::encode(draft.fingerprint()?),recipe.ids);
    let slot = media
        .as_ref()
        .map(|m| stage_cache(&device, &draft, &recipe, m, &data))
        .transpose()?;
    drop(source);
    drop(target);
    ensure!(
        original.upgrade().is_none(),
        "descriptor snapshot retained by loaded weights"
    );
    source::compare(&root, official, &draft, placement).context("post-drop catalog and values")?;
    let mut registry = KernelRegistry::new();
    let mut fusion = draft.fusion()?;
    eprintln!(
        "D1 reusable projection workspace={} bytes",
        fusion.scratch_bytes()
    );
    captures::exercise(
        &draft,
        &mut fusion,
        &mut registry,
        &recipe,
        &data,
        media.as_ref(),
        slot.as_ref(),
    )
    .with_context(|| format!("{schedule} post-drop capture"))?;
    if let Some(media) = media.as_ref() {
        for name in ["bf16.serial.safetensors", "bf16.split.safetensors"] {
            let bytes = checked(&review, &b2, name)?;
            let data = tensors(&bytes)?;
            captures::exercise(
                &draft,
                &mut fusion,
                &mut registry,
                &recipe,
                &data,
                Some(media),
                None,
            )
            .with_context(|| format!("{name} projection"))?;
        }
    }
    drop(fusion);
    drop(draft);
    ensure!(
        shared.upgrade().is_none(),
        "shared target outlived both owners"
    );
    if let Some(slot) = slot {
        let anchor = slot.snapshot(slot.image_bytes()?)?;
        let mut restored = Cache::allocate(
            slot.plan().clone(),
            slot.capacity(),
            Backend::Host,
            slot.owned().total()?,
        )?;
        drop(slot);
        restored.restore(anchor.key, &anchor.bytes)?;
        for (plane, site) in [
            (Component::PreMixer, "mtp.capture"),
            (Component::MtpHidden, "mtp.post"),
        ] {
            let reference = data[site].data();
            ensure!(
                restored.read(plane)? == &reference[reference.len() - 2 * width..],
                "{site} after final drop"
            );
        }
    }
    crate::inference::device_settle::settle(&device)
}

#[test]
#[ignore = "reserved Metal host, verified C2 B1 manifest, B1 source and reviewed B2 real captures"]
fn qwen4_mtp_official() -> Result<()> {
    run(true)
}

#[test]
#[ignore = "reserved Metal host, verified C2 B2 manifest and reviewed B2 checkpoint and captures"]
fn qwen4_mtp_b2() -> Result<()> {
    run(false)
}
