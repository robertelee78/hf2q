//! The GPU is idle from the end of a written token until the host has read it
//! and sent the next step. Layer zero needs neither the table nor the host, so
//! it runs for the most likely next token while the host still reads the
//! scores. It is used only if the sampler takes that token; otherwise it is
//! undone. The text never depends on it. The host prepares layer one as well
//! and sends it with the table's rows for that token before it samples: the
//! GPU starts a command only some 0.2 ms after the host has sent it.
use super::*;
use crate::inference::models::deepseek4::cache::flash1017::arena::Cursor;
use mlx_native::ops::argmax::dispatch_argmax_f32;

/// One-row buffers for a token and for the one after it.
pub(super) struct Turns {
    pub(super) arenas: [ForwardArena; 2],
    /// Which of them the next token uses.
    pub(super) turn: usize,
    pub(super) spare: Option<EmbeddingArena>,
}

impl Turns {
    pub(super) fn new(device: &MlxDevice, cfg: &Deepseek4Config, context: usize) -> Result<Self> {
        let arena = || ForwardArena::allocate(device, cfg, 1, context);
        Ok(Self {
            arenas: [arena()?, arena()?],
            turn: 0,
            spare: None,
        })
    }
}

/// Never outlives the memory that the GPU reads and writes.
#[derive(Default)]
pub(super) struct Running(Option<mlx_native::CommandEncoder>);

impl Running {
    fn finish(&mut self) -> Result<()> {
        drain_prefix(self.0.take())
    }

    pub(super) fn into_command(mut self) -> Option<mlx_native::CommandEncoder> {
        self.0.take()
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// Layer one of the next token: complete except for the table's rows.
pub(super) struct Prepared {
    pub(super) state: MlxBuffer,
    rows: MlxBuffer,
    commands: Option<mlx_native::CommandEncoder>,
    sent: Running,
}

impl Prepared {
    pub(super) fn sent(&self) -> bool {
        self.sent.0.is_some()
    }

    pub(super) fn send(&mut self, rows: &[half::bf16], width: usize) -> Result<()> {
        // The commands stay here if the rows cannot be copied.
        gather::upload(&mut self.rows, rows, 0, width)?;
        let mut commands = self.commands.take().context("layer one was sent before")?;
        commands.commit();
        self.sent = Running(Some(commands));
        Ok(())
    }

    pub(super) fn into_sent(self) -> Result<(MlxBuffer, mlx_native::CommandEncoder)> {
        let command = self.sent.into_command().context("layer one was not sent")?;
        Ok((self.state, command))
    }
}

/// The one row of a layer's window that a step overwrites.
struct Overwritten {
    /// A view of that row alone: the GPU may still write other rows.
    row: MlxBuffer,
    old: Vec<u16>,
}

impl Overwritten {
    fn save(storage: &Storage, layer: usize, start: usize) -> Result<Self> {
        let buffers = storage.layer(layer, start + 1)?;
        let window = buffers.attention_kv;
        let at = (buffers.window_offset + start % ced::WINDOW) * attention::DIM;
        let row = window.slice_view((at * window.dtype().size_of()) as u64, attention::DIM);
        let old = row.as_slice::<u16>()?.to_vec();
        Ok(Self { row, old })
    }

    fn restore(mut self) -> Result<()> {
        self.row.as_mut_slice::<u16>()?.copy_from_slice(&self.old);
        Ok(())
    }
}

pub(super) struct Ahead {
    slot: usize,
    start: usize,
    pub(super) command: Running,
    pub(super) embedding: EmbeddingArena,
    pub(super) next: Prepared,
    pub(super) rotary: Rotary,
    pub(super) invalid: MlxBuffer,
    pub(super) cursor: Cursor,
    windows: [Overwritten; 2],
}

impl Ahead {
    pub(super) fn of(self, slot: usize) -> Self {
        Self { slot, ..self }
    }

    /// The token that the early layers are for, once the scores are ready.
    pub(super) fn token(&self) -> Result<u32> {
        Ok(self.embedding.ids.as_slice::<u32>()?[0])
    }

    /// The step that would follow with `token`. The host has read the scores,
    /// so the GPU has also written the likely token.
    pub(super) fn fits(&self, slot: usize, start: usize, token: u32) -> bool {
        (self.slot, self.start) == (slot, start)
            && self
                .embedding
                .ids
                .as_slice::<u32>()
                .is_ok_and(|ids| ids[0] == token)
    }

    pub(super) fn undo(mut self) -> Result<()> {
        self.command.finish()?;
        self.next.sent.finish()?;
        for window in self.windows {
            window.restore()?;
        }
        Ok(())
    }
}

impl Encode<'_, '_> {
    /// Send the current step, which goes to `commands`, and start the likely
    /// next token. Nothing is left to submit afterwards.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn look_ahead(
        &mut self,
        logits: &MlxBuffer,
        turns: (&mut ForwardArena, &mut Option<EmbeddingArena>),
        storage: &Storage,
        pool: &mut MlxBufferPool,
        width: usize,
        flash: bool,
        glp: Option<steering::Hook<'_>>,
        commands: &mut Vec<mlx_native::CommandEncoder>,
    ) -> Result<Ahead> {
        let start = self.start + 1;
        let vocab = u32::try_from(self.cfg.vocab_size)?;
        let hidden = self.shape.hidden_dim();
        let (arena, spare) = turns;
        let embedding = match spare.take() {
            Some(arena) => arena,
            None => EmbeddingArena {
                ids: alloc_persistent(self.device, DType::U32, vec![1], "likely token")?,
                gathered: alloc_persistent(
                    self.device,
                    DType::F32,
                    vec![1, 1, hidden],
                    "embedding",
                )?,
                state: alloc_persistent(self.device, DType::F32, vec![1, 4, hidden], "embedding")?,
            },
        };
        let row = logits
            .slice_view(0, vocab as usize)
            .with_shape(vec![vocab as usize])?;
        let peak = alloc_persistent(self.device, DType::F32, vec![1], "likely score")?;
        let count = self.device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut words = count.clone();
        words.as_mut_slice::<u32>()?[0] = vocab;
        self.session
            .barrier_between(&[&row, &count], &[&embedding.ids, &peak]);
        dispatch_argmax_f32(
            self.session.encoder_mut(),
            self.registry,
            self.device.metal_device(),
            &row,
            &embedding.ids,
            &peak,
            &count,
            vocab,
        )?;
        commands.extend(self.submit_layer_prefix()?);

        // The current step writes another row of these windows.
        let windows = [
            Overwritten::save(storage, 0, start)?,
            Overwritten::save(storage, 1, start)?,
        ];
        let rotary = Rotary::for_forward(self.device, self.cfg, start, 1, true)?;
        let invalid = self.device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut pass = arena.begin_forward(start, 1)?;
        let mut graph = Encode {
            session: &mut *self.session,
            registry: &mut *self.registry,
            device: self.device,
            cfg: self.cfg,
            weights: self.weights,
            tables: None,
            served: self.served,
            split_router: false,
            joint: false,
            floor: None,
            shape: self.shape,
            start,
            rows: 1,
            invalid: &invalid,
            rotary: &rotary,
        };
        graph.prepare_phases(&rotary, start)?;
        let table = graph.weights.raw_matrix_ref("token_embd.weight")?;
        Deepseek4Model::encode_embedding_hyper_state(
            graph.session,
            graph.registry,
            graph.device,
            table.buffer,
            table.ggml_type,
            table.shape,
            &embedding,
            1,
            graph.cfg.vocab_size as usize,
            hidden,
            4,
        )?;
        let state = embedding
            .state
            .slice_view(0, embedding.state.element_count())
            .with_shape(embedding.state.shape().to_vec())?;
        let fuse = graph.fuse_singleton_hc();
        let state = graph.layer(
            0,
            pool,
            storage,
            &mut pass,
            state,
            LayerRows::Ready(&[]),
            width,
            flash,
            glp,
            None,
            None,
            fuse,
        )?;
        let command = Running(graph.submit_layer_prefix()?);
        let rows = gather::allocate(graph.device, 1, width)?;
        let state = graph.layer(
            1,
            pool,
            storage,
            &mut pass,
            state,
            LayerRows::Retained(&rows),
            width,
            flash,
            glp,
            None,
            None,
            fuse,
        )?;
        let empty = crate::inference::native_observation::encoder(graph.device.command_encoder()?);
        let commands = std::mem::replace(graph.session.encoder_mut(), empty);
        let cursor = pass.park()?;
        Ok(Ahead {
            slot: 0,
            start,
            command,
            embedding,
            next: Prepared {
                state,
                rows,
                commands: Some(commands),
                sent: Running::default(),
            },
            rotary,
            invalid,
            cursor,
            windows,
        })
    }
}

impl Flash1017 {
    /// Before anything but the expected token looks at a conversation.
    pub(super) fn settle_ahead(&mut self) {
        let Some(ahead) = self.ahead.take() else {
            return;
        };
        let slot = ahead.slot;
        if let Err(error) = ahead.undo() {
            tracing::error!(%error, slot, "undoing a token started early failed");
            if let Ok(cache) = self.cache_at(slot) {
                cache.poison();
            }
        }
    }
}
