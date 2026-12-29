//! Exact resident copies for the served MXFP8 projections. Dense GGUF F32
//! is authoritative: do not infer representability from a tensor's name.
use super::*;
use mlx_native::KernelRegistry;

impl Deepseek4Weights {
    pub(in super::super) fn compact_served(
        &mut self,
        layers: usize,
        stored_dense: bool,
    ) -> Result<(), WeightResidencyError> {
        let mut registry = KernelRegistry::new();
        let mut decode_count = 0;
        let mut candidates = layers * 8;
        for layer in 0..layers {
            let prefix = format!("blk.{layer}");
            for suffix in [
                "attn_q_a",
                "attn_q_b",
                "attn_kv",
                "attn_output_b",
                "indexer.attn_q_b",
                "engram_kv",
            ] {
                let name = format!("{prefix}.{suffix}.weight");
                if suffix == "engram_kv" && self.tensors.contains_key(&name) {
                    candidates += 1;
                }
                if matches!(
                    suffix,
                    "attn_q_a" | "attn_kv" | "attn_q_b" | "attn_output_b" | "engram_kv"
                ) && self.compact_decode(&mut registry, [name.as_str()])?
                {
                    decode_count += 1;
                } else {
                    self.compact_group(&[name])?;
                }
            }
            let name = format!("{prefix}.attn_output_a.weight");
            // A host that keeps matrices as stored has no room for this one either.
            if !stored_dense && self.compact_grouped(&mut registry, &name)? {
                decode_count += 1;
            }
            // The fused expert dispatch uses one shared-weight specialization.
            let group = ["gate", "up", "down"].map(|op| format!("{prefix}.ffn_{op}_shexp.weight"));
            if self.compact_decode(&mut registry, group.each_ref().map(String::as_str))? {
                decode_count += group.len();
            } else {
                for name in group {
                    self.compact_group(&[name])?;
                }
            }
        }
        tracing::info!(
            decode_count,
            candidates,
            "V4.1 exact MXFP8 decode matrices"
        );
        Ok(())
    }

    fn compact_grouped(
        &mut self,
        registry: &mut KernelRegistry,
        name: &str,
    ) -> Result<bool, WeightResidencyError> {
        let Some(t) = self.tensors.get_mut(name) else {
            return Ok(false);
        };
        if t.decode.is_some() {
            return Ok(true);
        }
        // Only F32 files paid for both planes. The loader already rounded
        // this projection to BF16, so compare against those exact values.
        if t.encoded_type != GgmlType::F32
            || t.ggml_type != GgmlType::BF16
            || !matches!(t.buffer.shape(), [8192, 4096] | [8, 1024, 4096])
        {
            return Ok(false);
        }
        let packed = DeepSeek41DecodeWeights::try_pack_grouped(registry, &self._device, &t.buffer)
            .map_err(|source| WeightResidencyError::Load {
                name: name.to_owned(),
                source,
            })?;
        let Some(decode) = packed else {
            return Ok(false);
        };
        self.resident_bytes += decode.byte_len() as u64;
        self.anonymous_bytes += decode.byte_len() as u64;
        t.decode = Some(decode);
        Ok(true)
    }

    // Publish none of the companions until all the shared matrices pass.
    // The fused kernel takes a single storage format for the whole triplet.
    fn compact_decode<const N: usize>(
        &mut self,
        registry: &mut KernelRegistry,
        names: [&str; N],
    ) -> Result<bool, WeightResidencyError> {
        let mut pending = [const { None }; N];
        for (name, slot) in names.into_iter().zip(&mut pending) {
            let Some(t) = self.tensors.get(name) else {
                return Ok(false);
            };
            if t.ggml_type != GgmlType::F32
                || !matches!(
                    t.buffer.shape(),
                    [32768, 1280] | [5120, 8192 | 2304] | [1280 | 512 | 2304, 5120] | [25600, 6144]
                )
            {
                return Ok(false);
            }
            *slot = DeepSeek41DecodeWeights::try_pack(registry, &self._device, &t.buffer).map_err(
                |source| WeightResidencyError::Load {
                    name: name.to_owned(),
                    source,
                },
            )?;
            if slot.is_none() {
                return Ok(false);
            }
        }
        for (name, pair) in names.into_iter().zip(pending) {
            let (wide, decode) = pair.expect("validated decode group");
            self.install_compact(name, wide, Some(decode));
        }
        Ok(true)
    }

    fn compact_group(&mut self, names: &[String]) -> Result<(), WeightResidencyError> {
        for name in names {
            let Some(entry) = self.tensors.get(name) else {
                return Ok(());
            };
            if entry.ggml_type != GgmlType::F32
                || !exact(entry.buffer.as_slice::<f32>().map_err(|source| {
                    WeightResidencyError::Load {
                        name: name.clone(),
                        source,
                    }
                })?)
            {
                return Ok(());
            }
        }
        for name in names {
            let t = self.tensors.get_mut(name).expect("validated group");
            let packed =
                pack(&self._device, &t.buffer).map_err(|source| WeightResidencyError::Load {
                    name: name.clone(),
                    source,
                })?;
            self.install_compact(name, packed, None);
        }
        Ok(())
    }

    fn install_compact(
        &mut self,
        name: &str,
        packed: MlxBuffer,
        decode: Option<DeepSeek41DecodeWeights>,
    ) {
        let t = self.tensors.get_mut(name).expect("validated matrix");
        let bytes = t.buffer.data_byte_len() as u64;
        // The pre-map plan charges the original F32 bytes. Both planes
        // together use 97 bytes per 32 values, below the planned 128.
        let resident = packed.data_byte_len() + decode.as_ref().map_or(0, |w| w.byte_len());
        let saved = bytes - resident as u64;
        self.resident_bytes -= saved;
        if t.buffer.is_file_backed() {
            self.file_backed_bytes -= bytes;
            self.anonymous_bytes += resident as u64;
        } else {
            self.anonymous_bytes -= saved;
        }
        t.buffer = packed;
        t.ggml_type = GgmlType::BF16;
        t.decode = decode;
    }
}

pub(super) fn exact(values: &[f32]) -> bool {
    values.iter().fold(0u32, |mask, x| mask | x.to_bits()) & 0xffff == 0
}

fn pack(device: &MlxDevice, w: &MlxBuffer) -> Result<MlxBuffer, MlxError> {
    let mut out = device.alloc_buffer(w.element_count() * 2, DType::BF16, w.shape().to_vec())?;
    for (dst, x) in out
        .as_mut_slice::<u16>()?
        .iter_mut()
        .zip(w.as_slice::<f32>()?)
    {
        *dst = (x.to_bits() >> 16) as u16;
    }
    Ok(out)
}
