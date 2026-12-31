//! Immutable banks are model-owned; coefficient scratch is encode-owned.
use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use mlx_native::ops::glp_projection::{
    dispatch_glp_projection, dispatch_glp_projection_keep_norm, dispatch_glp_projection_lifted,
};
use mlx_native::{DType, GraphSession, KernelRegistry, MlxBuffer, MlxDevice};

use super::AdmittedStandard;
use crate::inference::glp::standard::{Clamp, Coordinate, Mode, Row, Stream};

pub(crate) struct LayerBank {
    pub directions: MlxBuffer,
    pub probes: Option<MlxBuffer>,
    pub biases: MlxBuffer,
    pub strengths: MlxBuffer,
    identity: bool,
}

pub(crate) struct BoundStandard {
    banks: BTreeMap<u32, LayerBank>,
    rank: u32,
    width: u32,
    pub relu: bool,
    joined: bool,
    keep_norm: bool,
}

fn upload(device: &MlxDevice, values: &[f32]) -> Result<MlxBuffer> {
    let mut buffer = device.alloc_buffer(
        std::mem::size_of_val(values),
        DType::F32,
        vec![values.len()],
    )?;
    buffer
        .as_logical_mut_slice::<f32>()?
        .copy_from_slice(values);
    Ok(buffer)
}

fn upload_bank(device: &MlxDevice, rows: &[Row], rank: usize, width: usize) -> Result<MlxBuffer> {
    let elements = rank
        .checked_mul(width)
        .context("GLP device bank size overflow")?;
    let mut buffer = device.alloc_buffer(
        elements
            .checked_mul(4)
            .context("GLP device bank bytes overflow")?,
        DType::F32,
        vec![rank, width],
    )?;
    let output = buffer.as_logical_mut_slice::<f32>()?;
    for (source, destination) in rows.iter().zip(output.chunks_exact_mut(width)) {
        destination.copy_from_slice(&source.values);
    }
    Ok(buffer)
}

impl BoundStandard {
    pub(crate) fn bind(admitted: &AdmittedStandard, device: &MlxDevice) -> Result<Self> {
        let standard = &admitted.standard;
        let rank = standard.rank as usize;
        // The kernel subtracts dose * (h . probe - bias) * direction. With a
        // zero probe, a bias of -1 and the dose negated it adds the direction.
        let add = standard.mode == Mode::Add;
        let mut banks = BTreeMap::new();
        for (index, rows) in standard.directions.chunks_exact(rank).enumerate() {
            let layer = rows[0].coordinate.layer;
            let directions = upload_bank(device, rows, rank, standard.width)?;
            let probes = if add {
                Some(upload(device, &vec![0.0; rank * standard.width])?)
            } else if standard.probes.is_empty() {
                None
            } else {
                Some(upload_bank(
                    device,
                    &standard.probes[index * rank..(index + 1) * rank],
                    rank,
                    standard.width,
                )?)
            };
            let bias_values = (0..standard.rank)
                .map(|direction| {
                    if add {
                        return -1.0;
                    }
                    standard
                        .layer_biases
                        .get(&Coordinate { layer, direction })
                        .copied()
                        .unwrap_or(0.0)
                })
                .collect::<Vec<_>>();
            let sign = if add { -1.0 } else { 1.0 };
            let values: Vec<f32> = admitted.strengths[&layer].iter().map(|v| sign * v).collect();
            banks.insert(
                layer,
                LayerBank {
                    directions,
                    probes,
                    biases: upload(device, &bias_values)?,
                    strengths: upload(device, &values)?,
                    identity: values.iter().all(|value| *value == 0.0),
                },
            );
        }
        Ok(Self {
            banks,
            rank: standard.rank,
            width: u32::try_from(standard.width)?,
            relu: standard.clamp == Clamp::Relu,
            joined: standard.stream_convention == Some(Stream::Concat),
            keep_norm: standard.keep_norm,
        })
    }

    pub(crate) fn rank(&self, layer: u32) -> Option<usize> {
        self.banks
            .contains_key(&layer)
            .then_some(self.rank as usize)
    }

    /// What to apply at a layer; nothing where the dose is zero.
    pub(crate) fn bank(&self, layer: u32) -> Option<&LayerBank> {
        self.banks.get(&layer).filter(|bank| !bank.identity)
    }

    /// Host-known exact zero is safe to skip, but only after full admission.
    pub(crate) fn is_identity(&self, layer: u32) -> bool {
        self.banks.get(&layer).is_none_or(|bank| bank.identity)
    }

    /// Taking a coefficient times one direction is all there is to do, so that
    /// a kernel can do it when it reads the state.
    pub(crate) fn single(&self) -> bool {
        self.rank == 1 && !self.keep_norm
    }

    /// The directions span the four streams of a row instead of their mean.
    pub(crate) fn joined(&self) -> bool {
        self.joined
    }

    /// Every changed token gets its old length back. The kernels that steer in
    /// one step with other work do not do that.
    pub(crate) fn keep_norm(&self) -> bool {
        self.keep_norm
    }

    /// All coefficients read the same unmodified arithmetic four-copy mean, or
    /// the four copies as one row when the directions span them.
    /// Scratch belongs to this encode/group and must survive submission.
    pub(crate) fn apply_fold(
        &self,
        session: &mut GraphSession<'_>,
        registry: &mut KernelRegistry,
        state: &MlxBuffer,
        coefficients: &MlxBuffer,
        layer: u32,
        rows: u32,
        width: u32,
    ) -> Result<()> {
        let (width, streams) = if self.joined {
            (4 * width, 1)
        } else {
            (width, 4)
        };
        self.apply(
            session,
            registry,
            state,
            coefficients,
            layer,
            rows,
            width,
            streams,
            self.keep_norm,
        )
    }

    /// Steer what an attention output added to the four streams of `state`:
    /// `post[s] * output` in stream `s`. For directions that span the streams.
    /// This never restores a length: the author's engines show that rule for the
    /// fold only, and restoring one here made no answer better (ADR-066 R9).
    pub(crate) fn apply_lifted_writer(
        &self,
        session: &mut GraphSession<'_>,
        registry: &mut KernelRegistry,
        state: &MlxBuffer,
        output: &MlxBuffer,
        post: &MlxBuffer,
        coefficients: &MlxBuffer,
        layer: u32,
        rows: u32,
        width: u32,
    ) -> Result<()> {
        ensure!(
            self.joined && layer < 40 && 4 * width == self.width,
            "Flash-1214 GLP over four streams: layer/width differs from admitted geometry"
        );
        let Some(bank) = self.bank(layer) else {
            return Ok(());
        };
        let device = session.device().clone();
        dispatch_glp_projection_lifted(
            session,
            registry,
            &device,
            state,
            output,
            post,
            &bank.directions,
            bank.probes.as_ref().unwrap_or(&bank.directions),
            &bank.biases,
            &bank.strengths,
            coefficients,
            rows,
            width,
            self.rank,
            self.relu,
        )
        .context("Flash-1214 GLP projection of the attention output")
    }

    /// Recompute coefficients from the completed attention output-B, before
    /// attention HC expansion. Never reuse the fold's coefficients as input.
    /// Restores no length, as `apply_lifted_writer`.
    pub(crate) fn apply_writer(
        &self,
        session: &mut GraphSession<'_>,
        registry: &mut KernelRegistry,
        state: &MlxBuffer,
        coefficients: &MlxBuffer,
        layer: u32,
        rows: u32,
        width: u32,
    ) -> Result<()> {
        self.apply(
            session,
            registry,
            state,
            coefficients,
            layer,
            rows,
            width,
            1,
            false,
        )
    }

    fn apply(
        &self,
        session: &mut GraphSession<'_>,
        registry: &mut KernelRegistry,
        state: &MlxBuffer,
        coefficients: &MlxBuffer,
        layer: u32,
        rows: u32,
        width: u32,
        streams: u32,
        keep_norm: bool,
    ) -> Result<()> {
        ensure!(
            layer < 40 && width == self.width,
            "Flash-1214 standard GLP layer/width differs from admitted geometry"
        );
        let Some(bank) = self.banks.get(&layer) else {
            return Ok(());
        };
        if bank.identity {
            return Ok(());
        }
        let device = session.device().clone();
        let dispatch = if keep_norm {
            dispatch_glp_projection_keep_norm
        } else {
            dispatch_glp_projection
        };
        dispatch(
            session,
            registry,
            &device,
            state,
            &bank.directions,
            bank.probes.as_ref().unwrap_or(&bank.directions),
            &bank.biases,
            &bank.strengths,
            coefficients,
            rows,
            width,
            streams,
            self.rank,
            self.relu,
        )
        .context("Flash-1214 standard GLP projection")
    }
}
