use super::*;
use crate::arch::entries::inkling2_loop::REVISION;
use crate::convert::arch::inkling2_loop::catalog::{catalog, Component};
use crate::convert::source_reader::inkling2_loop::MTP;
use crate::core::inkling_encoding::{asset_lock, TOKENS};
use crate::core::split_artifact::INKLING_PROFILE;
use mlx_native::gguf::MetadataValue as V;
use std::collections::HashSet;

const MODE: &str = "dspark-b8-r256/f64-f32-bf16/f32-matrix/bf16-kv/rope1e6/l1024-g-l1024/v1";

#[derive(serde::Serialize)]
pub(super) struct Binding {
    pub identity: String,
    target: String,
    companion: String,
    source: String,
    tokenizer: String,
    profile: &'static str,
    head: &'static str,
    arithmetic: &'static str,
    draft_mode: &'static str,
    taps: [u32; 4],
    // Logical visit inputs, not depth combinations. The fourth tap has
    // no physical layer: it is the normalized terminal stream.
    input_physical_pass_slot: [[u32; 3]; 3],
}

fn coordinate(logical: u32) -> [u32; 3] {
    let v = VisitPlan::reference().0[logical as usize];
    [v.physical, v.pass, v.cache_slot]
}

pub(super) fn check_capture(taps: &[u32], visits: &[[u32; 3]; 3]) -> Result<()> {
    ensure!(
        taps == [5, 23, 41, 48] && taps == TAPS && *visits == [[5, 0, 5], [11, 2, 29], [17, 3, 47]],
        "DSpark requires logical visit-input taps and terminal norm"
    );
    Ok(())
}

pub(super) fn check_pair(target: &str, draft: &str, tokenizer: &str, profile: &str) -> Result<()> {
    ensure!(
        target == REVISION && draft == REVISION,
        "DSpark revision mismatch"
    );
    ensure!(profile == INKLING_PROFILE, "DSpark value mode mismatch");
    ensure!(
        asset_lock("tiktoken/tokenizer.model")["sha256"] == tokenizer && TOKENS as usize == VOCAB,
        "DSpark tokenizer mismatch"
    );
    Ok(())
}

pub(super) fn check_shared(dtype: DType, shape: &[usize]) -> Result<()> {
    ensure!(
        dtype == DType::BF16 && shape == [PADDED, WIDTH],
        "wrong shared DSpark head/embedding precision or extent"
    );
    Ok(())
}

impl Binding {
    fn read(set: &VerifiedSet) -> Result<Self> {
        // VerifiedSet authenticates both serialized directories (including
        // tokenizer, head encoding, visit map and pair generation) and all
        // payloads. Bind the selected arithmetic and capture kind as well.
        let text = &set.text;
        let draft = &set.draft;
        let field = |key| {
            text.metadata_string(key)
                .with_context(|| format!("missing {key}"))
        };
        let tokenizer = hex::encode(Sha256::digest(
            field("tokenizer.inkling2.ranks")?.as_bytes(),
        ));
        check_pair(
            field("hf2q.catalog.source_revision")?,
            draft
                .metadata_string("hf2q.catalog.source_revision")
                .context("missing MTP revision")?,
            &tokenizer,
            field("hf2q.inkling2.profile")?,
        )?;
        ensure!(
            draft.metadata_string("hf2q.inkling2.source_sha256") == Some(MTP.lfs_sha)
                && draft.metadata_string("hf2q.inkling2.profile") == Some(INKLING_PROFILE)
                && draft.metadata_string("general.architecture") == Some("inkling2_mtp")
                && field("inkling2_loop.mtp.schema")? == "dspark_markov_rnn_hidden"
                && matches!(
                    text.metadata("inkling2_loop.unpadded_vocab_size"),
                    Some(V::Uint32(TOKENS))
                ),
            "wrong DSpark companion or vocabulary"
        );
        let Some(V::Array(values)) = text.metadata("inkling2_loop.mtp.target_taps") else {
            anyhow::bail!("missing DSpark capture map")
        };
        let taps = values
            .iter()
            .map(|x| match x {
                V::Uint32(v) => Ok(*v),
                _ => anyhow::bail!("invalid DSpark capture map"),
            })
            .collect::<Result<Vec<_>>>()?;
        let visits = [TAPS[0], TAPS[1], TAPS[2]].map(coordinate);
        check_capture(&taps, &visits)?;
        let mut result = Self {
            identity: String::new(),
            target: set.identity.clone(),
            companion: field("hf2q.inkling2.mtp_sha256")?.into(),
            source: REVISION.into(),
            tokenizer,
            profile: INKLING_PROFILE,
            head: "shared-bf16/target-f32/draft-bf16-after-correction-cap30",
            arithmetic: Target::ARITHMETIC,
            draft_mode: MODE,
            taps: TAPS,
            input_physical_pass_slot: visits,
        };
        result.identity = hex::encode(Sha256::digest(serde_json::to_vec(&result)?));
        Ok(result)
    }
}

pub(super) fn inventory<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let mut actual = HashSet::new();
    for name in names {
        ensure!(actual.insert(name), "repeated DSpark tensor {name}");
    }
    for item in catalog()
        .into_values()
        .filter(|x| x.component == Component::Mtp)
    {
        ensure!(
            actual.remove(item.destination.as_str()),
            "missing {}",
            item.destination
        );
    }
    ensure!(actual.is_empty(), "unclaimed DSpark tensors: {actual:?}");
    Ok(())
}

pub(super) struct Loader<'a> {
    pub device: &'a MlxDevice,
    weights: Weights,
}

impl Loader<'_> {
    pub fn take(&mut self, name: &str, shape: &[usize]) -> Result<MlxBuffer> {
        let x = self
            .weights
            .dense
            .remove(name)
            .with_context(|| format!("missing or already claimed {name}"))?;
        ensure!(
            x.dtype() == DType::BF16 && x.shape() == shape,
            "wrong DSpark tensor: {name}"
        );
        Ok(x)
    }

    pub fn vector(&mut self, name: &str, size: usize) -> Result<Vec<f32>> {
        floats(&self.take(name, &[size])?)
    }

    fn matrix(&mut self, name: &str, n: usize, k: usize) -> Result<MlxBuffer> {
        let src = self.take(name, &[n, k])?;
        let mut dst = alloc(self.device, DType::F32, &[n, k])?;
        widen(src.as_slice()?, dst.as_mut_slice()?);
        Ok(dst)
    }

    fn layer(&mut self, i: usize) -> Result<decoder::Layer> {
        let name = |key: &str| format!("mtp.blk.{i}.{key}.weight");
        Ok(decoder::Layer {
            dflare: self.vector(&name("dflare_norm"), WIDTH)?,
            input: self.vector(&name("input_layernorm"), WIDTH)?,
            post: self.vector(&name("post_attention_layernorm"), WIDTH)?,
            gate: self.matrix(&name("mlp.gate_proj"), 4 * WIDTH, WIDTH)?,
            up: self.matrix(&name("mlp.up_proj"), 4 * WIDTH, WIDTH)?,
            down: self.matrix(&name("mlp.down_proj"), WIDTH, 4 * WIDTH)?,
            q_norm: self.vector(&name("self_attn.q_norm"), DIM)?,
            k_norm: self.vector(&name("self_attn.k_norm"), DIM)?,
            context_norm: self.vector(&name("self_attn.k_norm_ctx"), DIM)?,
            q: self.matrix(&name("self_attn.q_proj"), QUERY, WIDTH)?,
            k: self.matrix(&name("self_attn.k_proj"), KV, WIDTH)?,
            v: self.matrix(&name("self_attn.v_proj"), KV, WIDTH)?,
            context_k: self.matrix(&name("self_attn.k_proj_ctx"), KV, WIDTH)?,
            context_v: self.matrix(&name("self_attn.v_proj_ctx"), KV, WIDTH)?,
            out: self.matrix(&name("self_attn.o_proj"), WIDTH, QUERY)?,
        })
    }
}

pub(super) fn widen(src: &[bf16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    for (v, x) in dst.iter_mut().zip(src) {
        *v = x.to_f32();
    }
}

impl Model {
    pub(in super::super) fn load(
        d: &MlxDevice,
        set: &VerifiedSet,
        shared: &Weights,
    ) -> Result<Self> {
        let binding = Binding::read(set)?;
        inventory(set.draft.tensor_names())?;
        for name in ["token_embd.weight", "output.weight"] {
            let matrix = shared.get(name)?;
            check_shared(matrix.dtype(), matrix.shape()).with_context(|| name)?;
        }
        let mut w = Loader {
            device: d,
            weights: Weights::read(d, &set.draft, None, WIDTH, None)?,
        };
        let mut alpha: [f32; 16] = floats(&w.take("mtp.fuse_weight", &[4, 4])?)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("wrong DSpark fuse matrix"))?;
        for row in alpha.chunks_exact_mut(4) {
            decoder::softmax(row);
            for a in row {
                *a = bf(*a);
            }
        }
        let result = Self {
            binding,
            alpha,
            mask: w.vector("mtp.mask_embed", WIDTH)?,
            norm: w.vector("mtp.norm.weight", WIDTH)?,
            layers: [w.layer(0)?, w.layer(1)?, w.layer(2)?],
            markov: markov::Head::load(&mut w, shared.get("output.weight")?)?,
        };
        ensure!(w.weights.dense.is_empty(), "unconsumed DSpark tensors");
        set.validate()?;
        Ok(result)
    }
}
