//! Tensor contracts and placement of the model-native three-layer draft block.
use super::*;
use mlx_native::gguf::MetadataValue;

fn shape(file: &GgufFile, name: &str, expected: &[usize]) -> Result<()> {
    let info = file
        .tensor_info(name)
        .with_context(|| format!("missing drafter tensor {name}"))?;
    ensure!(
        info.shape == expected,
        "{name}: shape {:?}, expected {expected:?}",
        info.shape
    );
    Ok(())
}

fn validate(file: &GgufFile) -> Result<()> {
    for (key, expected) in [
        ("dflash.block_count", LAYERS),
        ("dflash.embedding_length", WIDTH),
        ("dflash.block_size", BLOCK),
        ("dflash.attention.head_count", 24),
        ("dflash.attention.head_count_kv", 8),
        ("dflash.attention.key_length", DIM),
        ("dflash.attention.value_length", DIM),
    ] {
        if let Some(value) = file.metadata_u32(key) {
            ensure!(
                value as usize == expected,
                "{key}: {value}, expected {expected}"
            );
        }
    }
    for layer in 0..LAYERS {
        for (name, expected) in [
            ("ctx_mix", vec![4]),
            ("ctx_norm", vec![WIDTH]),
            ("attn_norm", vec![WIDTH]),
            ("ffn_norm", vec![WIDTH]),
            ("attn_q_norm", vec![DIM]),
            ("attn_k_norm", vec![DIM]),
            ("attn_k_ctx_norm", vec![DIM]),
        ] {
            shape(file, &format!("blk.{layer}.{name}.weight"), &expected)?;
        }
        for (name, rows, columns) in [
            ("attn_q", QUERY, WIDTH),
            ("attn_k", KV, WIDTH),
            ("attn_v", KV, WIDTH),
            ("attn_k_ctx", KV, WIDTH),
            ("attn_v_ctx", KV, WIDTH),
            ("attn_output", WIDTH, QUERY),
            ("ffn_gate", INNER, WIDTH),
            ("ffn_up", INNER, WIDTH),
            ("ffn_down", WIDTH, INNER),
        ] {
            Matrix::validate(file, &format!("blk.{layer}.{name}.weight"), rows, columns)?;
        }
    }
    for (name, expected) in [
        ("output_norm.weight", vec![WIDTH]),
        ("markov_ctx_mix.weight", vec![4]),
        ("markov_ctx_norm.weight", vec![WIDTH]),
        ("joint_proj.bias", vec![3 * RANK]),
        ("markov_w2.bias", vec![VOCAB]),
        ("mask_embd.weight", vec![PROPOSALS, WIDTH]),
        ("markov_w1.weight", vec![VOCAB, RANK]),
    ] {
        shape(file, name, &expected)?;
    }
    Matrix::validate(file, "joint_proj.weight", 3 * RANK, 2 * (RANK + WIDTH))?;
    Matrix::validate(file, "markov_w2.weight", VOCAB, RANK)?;
    if let Some(MetadataValue::Array(taps)) = file.metadata("dflash.target_layers") {
        ensure!(
            taps.len() == TAPS.len()
                && taps
                    .iter()
                    .zip(TAPS)
                    .all(|(a, b)| matches!(a.clone(), MetadataValue::Uint32(n) if n == b)),
            "drafter requires different target capture positions"
        );
    }
    Ok(())
}

pub(crate) fn matches(file: &GgufFile) -> bool {
    validate(file).is_ok()
}

/// A companion is bound by the graph and its index space, never publisher receipts.
pub(crate) fn compatible(target: &GgufFile, file: &GgufFile) -> Result<()> {
    validate(file)?;
    ensure!(
        target.metadata_string("general.architecture") == Some("inkling2_loop"),
        "target architecture is not inkling2_loop"
    );
    for name in ["output.weight", "token_embd.weight"] {
        let info = target
            .tensor_info(name)
            .with_context(|| format!("missing target {name}"))?;
        ensure!(
            info.shape.len() == 2 && info.shape[0] >= VOCAB && info.shape[1] == WIDTH,
            "target {name} does not fit drafter vocabulary/embedding"
        );
    }
    for key in [
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.unknown_token_id",
    ] {
        if let Some(id) = file.metadata_u32(key) {
            ensure!(
                (id as usize) < VOCAB,
                "drafter {key}={id} is outside the target vocabulary"
            );
            if let Some(target_id) = target.metadata_u32(key) {
                ensure!(
                    id == target_id,
                    "drafter {key}={id} differs from target {target_id}"
                );
            }
        }
    }
    // Mask positions use the learned vector, not tokenizer.ggml.mask_token_id.
    Ok(())
}

impl Drafter {
    pub(super) fn load(
        d: &MlxDevice,
        r: &mut KernelRegistry,
        file: &GgufFile,
        lanes: usize,
        columns: usize,
        prompt_rows: usize,
    ) -> Result<Self> {
        validate(file)?;
        let mapped = file.map_tensor_data(d)?;
        let vector = |name: &str, n: usize| -> Result<MlxBuffer> {
            let x = file.read_tensor_f32_host(name)?;
            ensure!(
                x.len() == n && x.iter().all(|v| v.is_finite()),
                "{name}: wrong size or damaged values"
            );
            upload(d, DType::F32, &[n], &x)
        };
        let matrix = |name: &str, rows: usize, columns: usize| -> Result<Matrix> {
            Matrix::load(file, &mapped, name).and_then(|matrix| {
                ensure!(matrix.shape() == (rows, columns), "{name}: wrong shape");
                Ok(matrix)
            })
        };
        let layers = (0..LAYERS)
            .map(|i| {
                let name = |x: &str| format!("blk.{i}.{x}.weight");
                Ok(Layer {
                    blend: vector(&name("ctx_mix"), 4)?,
                    context_norm: vector(&name("ctx_norm"), WIDTH)?,
                    input_norm: vector(&name("attn_norm"), WIDTH)?,
                    inner_norm: vector(&name("ffn_norm"), WIDTH)?,
                    q_norm: vector(&name("attn_q_norm"), DIM)?,
                    k_norm: vector(&name("attn_k_norm"), DIM)?,
                    context_k_norm: vector(&name("attn_k_ctx_norm"), DIM)?,
                    q: matrix(&name("attn_q"), QUERY, WIDTH)?,
                    k: matrix(&name("attn_k"), KV, WIDTH)?,
                    v: matrix(&name("attn_v"), KV, WIDTH)?,
                    context_k: matrix(&name("attn_k_ctx"), KV, WIDTH)?,
                    context_v: matrix(&name("attn_v_ctx"), KV, WIDTH)?,
                    output: matrix(&name("attn_output"), WIDTH, QUERY)?,
                    gate: matrix(&name("ffn_gate"), INNER, WIDTH)?,
                    up: matrix(&name("ffn_up"), INNER, WIDTH)?,
                    down: matrix(&name("ffn_down"), WIDTH, INNER)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let masks = file.read_tensor_f32_host("mask_embd.weight")?;
        ensure!(
            masks.len() == PROPOSALS * WIDTH && masks.iter().all(|x| x.is_finite()),
            "mask_embd.weight: wrong shape or damaged values"
        );
        let lanes = lanes.min(graph::LANES);
        let mut blocks = alloc(d, DType::F32, &[lanes * BLOCK, WIDTH])?;
        for block in blocks.as_mut_slice::<f32>()?.chunks_mut(BLOCK * WIDTH) {
            block[WIDTH..].copy_from_slice(&masks);
        }
        let lookup = file.read_tensor_f32_host("markov_w1.weight")?;
        ensure!(
            lookup.len() == VOCAB * RANK && lookup.iter().all(|x| x.is_finite()),
            "markov_w1.weight: wrong shape or damaged values"
        );
        let frequency: Vec<_> = (0..DIM / 2)
            .map(|i| (1e6f64.powf(-(i as f64) / 64.)) as f32)
            .collect();
        r.try_register_source("offset_copy_f32", mlx_native::ops::copy::COPY_SHADER_SOURCE)?;
        let kernels = KERNELS
            .iter()
            .map(|&(name, threads)| {
                r.try_register_source(name, SHADER)?;
                let kernel = r.get_pipeline(name, d.metal_device())?;
                ensure!(
                    kernel.thread_execution_width() == 32
                        && kernel.max_total_threads_per_threadgroup() >= threads,
                    "{name} does not fit this GPU"
                );
                Ok(kernel.clone())
            })
            .collect::<Result<_>>()?;
        let f = |shape: &[usize]| alloc(d, DType::F32, shape);
        let b = |shape: &[usize]| alloc(d, DType::BF16, shape);
        // The three layers remember a writing window at once.
        let context_rows = prompt_rows.max(LAYERS * graph::ROWS).max(lanes * BLOCK);
        let rows = lanes * BLOCK;
        Ok(Self {
            kernels,
            layers,
            output_norm: vector("output_norm.weight", WIDTH)?,
            feature_blend: vector("markov_ctx_mix.weight", 4)?,
            feature_norm: vector("markov_ctx_norm.weight", WIDTH)?,
            joint: matrix("joint_proj.weight", 3 * RANK, 2 * (RANK + WIDTH))?,
            joint_bias: vector("joint_proj.bias", 3 * RANK)?,
            lookup: upload(d, DType::BF16, &[VOCAB, RANK], &lookup)?,
            delta: matrix("markov_w2.weight", VOCAB, RANK)?,
            delta_bias: vector("markov_w2.bias", VOCAB)?,
            frequency: upload(d, DType::F32, &[DIM / 2], &frequency)?,
            blocks,
            context: f(&[context_rows, WIDTH])?,
            planes: [
                f(&[rows, WIDTH])?,
                f(&[rows, WIDTH])?,
                f(&[rows, WIDTH])?,
            ],
            q: f(&[rows, QUERY])?,
            k: f(&[context_rows, KV])?,
            v: f(&[context_rows, KV])?,
            query: b(&[rows, QUERY])?,
            key: b(&[rows, KV])?,
            value: b(&[rows, KV])?,
            mixed: f(&[rows, QUERY])?,
            gate: f(&[rows, INNER])?,
            up: f(&[rows, INNER])?,
            base: f(&[PROPOSALS.max(graph::ROWS), columns])?,
            joined: f(&[lanes, 2 * (RANK + WIDTH)])?,
            raw: f(&[lanes, 3 * RANK])?,
            state: f(&[lanes, RANK])?,
            latent: f(&[lanes, RANK])?,
            correction: f(&[lanes, VOCAB])?,
            best: f(&[lanes, VOCAB.div_ceil(1024), 4])?,
            tokens: (0..lanes)
                .map(|_| alloc(d, DType::U32, &[PROPOSALS]))
                .collect::<Result<_>>()?,
            chances: (0..lanes).map(|_| f(&[PROPOSALS])).collect::<Result<_>>()?,
            scratch: (lanes > 1)
                .then(|| f(&[(lanes - 1) * BLOCK, 24, PARTS, 130]))
                .transpose()?,
        })
    }
}
