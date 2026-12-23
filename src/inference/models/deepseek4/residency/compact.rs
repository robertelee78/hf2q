//! Exact resident copies for the served MXFP8 projections. Dense GGUF F32
//! is authoritative: do not infer representability from a tensor's name.
use super::*;
use mlx_native::KernelRegistry;

impl Deepseek4Weights {
    pub(in super::super) fn compact_served(
        &mut self,
        layers: usize,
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
            if self.compact_grouped(&mut registry, &name)? {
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
                    encoded_type: GgmlType::F32,
                    ggml_type: GgmlType::F32,
                    projection_type: GgmlType::F32,
                    shape: vec![1, 4],
                    buffer,
                    decode: None,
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

    #[test]
    fn one_inexact_matrix_rejects_all_shared_decode_companions() {
        let device = MlxDevice::new().unwrap();
        let mut registry = KernelRegistry::new();
        let mut weights = Deepseek4Weights {
            tensors: HashMap::new(),
            resident_bytes: 0,
            file_backed_bytes: 0,
            anonymous_bytes: 0,
            mapped_segment_count: 0,
            matvec: MatvecKernels::Stock,
            _device: device.clone(),
        };
        let names = ["gate", "up", "down"];
        let bytes = 5120 * 2304 * 4;
        for name in names {
            let shape = if name == "down" {
                vec![5120, 2304]
            } else {
                vec![2304, 5120]
            };
            let mut buffer = device
                .alloc_buffer(bytes, DType::F32, shape.clone())
                .unwrap();
            let data = buffer.as_mut_slice::<f32>().unwrap();
            data.fill(1.0);
            // BF16-exact, but outside the E4M3 range of its block of ones.
            if name == "down" {
                data[1] = 2f32.powi(-22);
            }
            weights.tensors.insert(
                name.into(),
                ResidentTensor {
                    role: TensorRole::RawMatrix,
                    encoded_type: GgmlType::F32,
                    ggml_type: GgmlType::F32,
                    projection_type: GgmlType::F32,
                    shape,
                    buffer,
                    decode: None,
                },
            );
            weights.resident_bytes += bytes as u64;
            weights.anonymous_bytes += bytes as u64;
        }
        assert!(!weights.compact_decode(&mut registry, names).unwrap());
        assert_eq!(weights.resident_bytes(), 3 * bytes as u64);
        for name in names {
            assert!(weights.decode_weights(name).is_none());
            assert_eq!(weights.raw_matrix(name).unwrap().dtype(), DType::F32);
        }
        weights.compact_group(&names.map(String::from)).unwrap();
        assert_eq!(weights.anonymous_bytes(), 3 * bytes as u64 / 2);
        let down = weights.raw_matrix("down").unwrap();
        assert_eq!(
            down.as_slice::<u16>().unwrap()[1],
            (2f32.powi(-22).to_bits() >> 16) as u16
        );
    }
}
