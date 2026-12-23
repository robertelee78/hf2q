//! One projector and one serial ViT worker per model. The projector is the one
//! an hf2q generation binds, or the file `--mmproj` names, judged by its header.
//! Neither the request nor the static resource plan maps weights.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use mlx_native::gguf::{GgufFile, GgufHeaderLimits};

use super::{vision::RESERVED_IMAGES, ResourcePlan};
use crate::core::bounded_file::StableRegularFile;
use crate::inference::vision::deepseek41::{mapped_as_stored, ValidatedProjector, VisionEncoder, MAX_IMAGE_TOKENS};
use crate::serve::load_info::VisionProjector;

/// The projector a load is given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProjectorPath {
    /// `--mmproj PATH`: part of the model, never left out silently.
    Named(PathBuf),
    /// Found by hf2q: used only if it fits, also in memory.
    Found(PathBuf),
    /// hf2q looked for one and has already said why there is none.
    Missing,
}

/// Which projector a load uses.
pub(super) enum Request<'a> {
    Off,
    /// One that lies next to the model.
    Beside,
    Given(&'a ProjectorPath),
}

impl<'a> Request<'a> {
    pub fn new(given: Option<&'a ProjectorPath>) -> Self {
        given.map_or(Self::Beside, Self::Given)
    }
}

/// Whether the text model kept its image routing. Without it no projector
/// can be used.
pub(in crate::serve) fn takes_images(text: &GgufFile) -> bool {
    text.tensor_info("blk.0.exp_probs_b_vl.bias").is_some()
}

/// The projector `request` leads to, and why there is none if one was
/// expected. Only one the user named is an error.
pub(super) fn select(
    request: Request<'_>, text: &GgufFile, first_shard: &Path,
) -> Result<(Option<Projector>, Option<String>)> {
    let path = match request {
        Request::Given(ProjectorPath::Named(path)) => {
            return Ok((Some(open_file(text, path)?), None));
        }
        Request::Given(ProjectorPath::Found(path)) => Ok(Some(path.to_owned())),
        Request::Beside if takes_images(text) => {
            crate::inference::vision::beside::choose(first_shard, text)
        }
        _ => return Ok((None, None)),
    };
    let found = path.and_then(|path| {
        let path = path.context("no projector (mmproj) file next to the model")?;
        let mut projector = open_file(text, &path)?;
        let bound = text.metadata_string(crate::core::provenance::KEY_MMPROJ_SHA256);
        ensure!(
            bound.is_none_or(|digest| digest.eq_ignore_ascii_case(projector.digest())),
            "{} is not the projector this model was converted with",
            path.display()
        );
        projector.found = true;
        Ok(projector)
    });
    Ok(match found {
        Ok(projector) => (Some(projector), None),
        Err(error) => (None, Some(format!("{error:#}"))),
    })
}

/// The file `--mmproj` names. The image router biases live in the text model,
/// so a text-only build cannot use any projector.
pub(super) fn open_file(text: &GgufFile, path: &Path) -> Result<Projector> {
    ensure!(
        takes_images(text),
        "this model file has no image routing weights (blk.*.exp_probs_b_vl.bias); \
         images need a build that kept them"
    );
    let bytes = std::fs::metadata(path)
        .with_context(|| format!("open mmproj {}", path.display()))?.len();
    let mut file = [StableRegularFile::open_operator_path_exact(path, bytes)?
        .context("the mmproj is not a regular file")?];
    let header = GgufFile::from_file_with_limits(file[0].try_clone()?, header_limits())
        .with_context(|| format!("read mmproj {}", path.display()))?;
    ValidatedProjector::new(&header)
        .and_then(|projector| projector.validate_text(text))
        .with_context(|| format!("mmproj {} does not fit this model", path.display()))?;
    let digest = crate::core::bounded_file::digests::sha256_members(
        &mut file,
        crate::serve::api::state::default_cache_dir().as_deref(),
        |_, _| {},
    )?
    .remove(0)
    .context("the mmproj changed while it was read")?;
    let [file] = file;
    Projector::from_verified(header, file, path, &digest)
}

/// Companion headers are small; nothing in one justifies a larger parse.
pub(super) fn header_limits() -> GgufHeaderLimits {
    GgufHeaderLimits {
        max_read_bytes: 64 * 1024 * 1024,
        max_declared_allocation_bytes: 64 * 1024 * 1024,
        max_metadata_entries: 4096,
        max_tensors: 16_384,
        max_string_bytes: 1024 * 1024,
        max_total_array_elements: 1_000_000,
        max_nesting_depth: 4,
    }
}

pub(super) struct Projector {
    header: GgufFile,
    file: StableRegularFile,
    metadata: VisionProjector,
    pub resident_bytes: u64,
    /// hf2q found it; nobody asked for it.
    pub found: bool,
}

impl Projector {
    fn from_verified(
        header: GgufFile, file: StableRegularFile, path: &Path, digest: &str,
    ) -> Result<Self> {
        let resident_bytes = resident_bytes(&header)?;
        Ok(Self {
            header,
            file,
            metadata: VisionProjector {
                mmproj_path: path.to_owned(),
                mmproj_sha256: Some(digest.to_owned()),
            },
            resident_bytes,
            found: false,
        })
    }

    pub(super) fn path(&self) -> &Path {
        &self.metadata.mmproj_path
    }

    pub(super) fn digest(&self) -> &str {
        self.metadata.mmproj_sha256.as_deref().expect("verified projector")
    }

    pub fn plan(&self, plan: &mut ResourcePlan) -> Result<()> {
        plan.resident_body_bytes = plan.resident_body_bytes.checked_add(self.resident_bytes)
            .context("DeepSeek-V4.1 projector residency overflow")?;
        let scratch = plan.prefill_scratch_bytes.as_mut().context("missing Flash-1017 scratch plan")?;
        *scratch = scratch.checked_add(scratch_bytes(plan.envelope.slots, plan.envelope.prefill_rows))
            .context("DeepSeek-V4.1 vision scratch overflow")?;
        Ok(())
    }

    pub fn load(self) -> Result<(VisionEncoder, VisionProjector)> {
        ensure!(self.file.is_stable()?, "DeepSeek-V4.1 mmproj changed before activation");
        let encoder = VisionEncoder::load(&ValidatedProjector::new(&self.header)?)
            .context("load DeepSeek-V4.1 vision encoder")?;
        ensure!(self.file.is_stable()?, "DeepSeek-V4.1 mmproj changed during activation");
        Ok((encoder, self.metadata))
    }
}

/// V2 uses `load_tensor_mapped`, not the verifier's coalesced map. Each
/// tensor registers a distinct Metal resource, even for shared file pages.
/// A tensor the encoder expands to F32 costs its expanded size instead.
fn resident_bytes(header: &GgufFile) -> Result<u64> {
    // SAFETY: sysconf has no pointer arguments or side effects.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
    let base = header.shard_info(0).context("missing projector shard")?.tensor_data_offset;
    let mut total = 0u64;
    for name in header.tensor_names() {
        let tensor = header.tensor_info(name).expect("validated projector tensor");
        if !mapped_as_stored(header, name)? {
            let elements = tensor.shape.iter().try_fold(4u64, |n, &d| n.checked_mul(d as u64));
            total = elements.and_then(|bytes| total.checked_add(bytes))
                .context("projector residency overflow")?;
            continue;
        }
        let start = base.checked_add(tensor.offset).context("projector offset overflow")?;
        let extent = (start % page).checked_add(u64::try_from(tensor.byte_len)?)
            .and_then(|bytes| bytes.checked_next_multiple_of(page))
            .context("projector mapping overflow")?;
        total = total.checked_add(extent).context("projector residency overflow")?;
    }
    Ok(total)
}

/// `rows` is the widest prompt pass; it may need the images it touches at once.
pub(super) fn scratch_bytes(slots: u32, rows: u64) -> u64 {
    const TOKENS: u64 = MAX_IMAGE_TOKENS as u64;
    const ROWS: u64 = 9 * TOKENS;
    const WIDTH: u64 = 1024;
    // One serial encoder. The largest pass (finish_block) holds input,
    // attention, out, residual, norm, down, final residual and gate/up/hidden.
    // This dominates QKV, input expansion and the lower-row 3x3 aligner.
    const BLOCK: u64 = ROWS * (7 * WIDTH + 3 * 2816) * 4;
    // One axis table plus 512 queries of partial, mass and scalar tiles,
    // including the at-most-three trailing attention keys.
    const TILES: u64 = ROWS.div_ceil(512);
    const ATTENTION: u64 = 512 * (WIDTH * (TILES + 3) + 16 * (TILES + TILES - 1 + 3)) * 4;
    const AXIS: u64 = 3 * TOKENS * 32 * 4;
    // Each lane retains its own BF16 patch inputs, token types and spans.
    // One more is in work.
    const PATCHES: u64 = (RESERVED_IMAGES as u64 + 1) * ROWS * 588 * 2;
    let images = (rows / TOKENS + 2).max(RESERVED_IMAGES as u64);
    let lane = PATCHES + images * TOKENS * (1 + 5120 * 2);
    BLOCK + ATTENTION + AXIS + u64::from(slots) * lane
}
