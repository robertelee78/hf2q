//! Exact resident copies for the served MXFP8 projections. Dense GGUF F32
//! is authoritative: do not infer representability from a tensor's name.
use super::*;

impl Deepseek4Weights {
    pub(in super::super) fn compact_served(
        &mut self,
        layers: usize,
    ) -> Result<(), WeightResidencyError> {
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
                self.compact_group(&[format!("{prefix}.{suffix}.weight")])?;
            }
            // The fused expert dispatch uses one shared-weight specialization.
            let group = ["gate", "up", "down"].map(|op| format!("{prefix}.ffn_{op}_shexp.weight"));
            self.compact_group(&group)?;
        }
        Ok(())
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
            let bytes = t.buffer.data_byte_len() as u64;
            let saved = bytes - packed.data_byte_len() as u64;
            self.resident_bytes -= saved;
            if t.buffer.is_file_backed() {
                self.file_backed_bytes -= bytes;
                self.anonymous_bytes += bytes - saved;
            } else {
                self.anonymous_bytes -= saved;
            }
            t.buffer = packed;
            t.ggml_type = GgmlType::BF16;
        }
        Ok(())
    }
}

fn exact(values: &[f32]) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_bits_and_group_fallback() {
        let device = MlxDevice::new().unwrap();
        let values = [0., -0., f32::from_bits(0x0001_0000), -1.5];
        let mut weights = Deepseek4Weights {
            tensors: HashMap::new(),
            resident_bytes: 32,
            file_backed_bytes: 0,
            anonymous_bytes: 32,
            mapped_segment_count: 0,
            matvec: MatvecKernels::Stock,
            _device: device.clone(),
        };
        let names = ["gate".to_string(), "up".to_string()];
        for name in &names {
            let mut buffer = device.alloc_buffer(16, DType::F32, vec![1, 4]).unwrap();
            buffer
                .as_mut_slice::<f32>()
                .unwrap()
                .copy_from_slice(&values);
            weights.tensors.insert(
                name.clone(),
                ResidentTensor {
                    role: TensorRole::RawMatrix,
                    ggml_type: GgmlType::F32,
                    projection_type: GgmlType::F32,
                    shape: vec![1, 4],
                    buffer,
                },
            );
        }
        weights
            .tensors
            .get_mut("up")
            .unwrap()
            .buffer
            .as_mut_slice::<f32>()
            .unwrap()[2] = f32::from_bits(1);
        weights.compact_group(&names).unwrap();
        assert_eq!(weights.resident_bytes(), 32);
        for name in &names {
            assert_eq!(weights.raw_matrix(name).unwrap().dtype(), DType::F32);
        }
        weights.compact_group(&names[..1]).unwrap();
        let (w, source) = weights.projection_ref("gate").unwrap();
        assert_eq!(source, GgmlType::F32);
        assert_eq!(w.ggml_type, GgmlType::BF16);
        assert_eq!(w.buffer.as_slice::<u16>().unwrap(), &[0, 0x8000, 1, 0xbfc0]);
        assert_eq!(weights.resident_bytes(), 24);
        assert_eq!(weights.anonymous_bytes(), 24);
    }
}
