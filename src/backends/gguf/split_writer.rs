//! Whole-tensor split GGUF storage. Payload slices are forwarded without copying.
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use super::types::MetaValue;
use super::writer::{GgufWriter, WriterError};
use crate::quantize::ggml_quants::GgmlType;

pub const MAX_NON_ENGRAM_BYTES: u64 = 50_000_000_000;

/// Exact, immutable physical member layout, constructed before output I/O.
#[derive(Debug, Clone)]
pub struct SplitMemberPlan {
    pub(crate) name: String,
    pub(crate) ordinal: usize,
    pub(crate) expected_bytes: u64,
    pub(crate) tensor_indices: Vec<usize>,
    pub(crate) is_engram: bool,
}

impl SplitMemberPlan {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }
    pub fn expected_bytes(&self) -> u64 {
        self.expected_bytes
    }
    pub fn tensor_indices(&self) -> &[usize] {
        &self.tensor_indices
    }
    pub fn is_engram(&self) -> bool {
        self.is_engram
    }
}

pub(crate) fn split_metadata(
    ordinal: usize,
    count: usize,
    tensors: u64,
) -> [(String, MetaValue); 3] {
    [
        ("split.no".into(), MetaValue::U16(ordinal as u16)),
        ("split.count".into(), MetaValue::U16(count as u16)),
        // The peer reads this key as GGUF_TYPE_INT32, not a generic integer.
        // Split planning caps the complete catalog at 100,000 tensors.
        ("split.tensors.count".into(), MetaValue::I32(tensors as i32)),
    ]
}

pub(crate) struct SplitGgufWriter {
    directory: PathBuf,
    members: Vec<SplitMemberPlan>,
    routes: Vec<(usize, usize)>,
    writers: Vec<Option<GgufWriter<File>>>,
    completed: Vec<bool>,
    offsets: Vec<Option<u64>>,
    active: Option<usize>,
}

impl SplitGgufWriter {
    pub(crate) fn new(
        directory: &Path,
        members: Vec<SplitMemberPlan>,
        metadata: &[(String, MetaValue)],
        tensor_count: usize,
    ) -> Result<Self, WriterError> {
        let mut routes = vec![(0, 0); tensor_count];
        for member in &members {
            for (local, &global) in member.tensor_indices.iter().enumerate() {
                routes[global] = (member.ordinal, local);
            }
        }
        let mut first = Self::create(directory, &members[0])?;
        first.write_header(0, (metadata.len() + 3) as u64)?;
        for (key, value) in metadata {
            first.write_metadata_kv(key, value)?;
        }
        for (key, value) in split_metadata(0, members.len(), tensor_count as u64) {
            first.write_metadata_kv(&key, &value)?;
        }
        first.pad_to_alignment()?;
        Self::finish_member(first, &members[0])?;
        let count = members.len();
        let mut completed = vec![false; count];
        completed[0] = true;
        Ok(Self {
            directory: directory.into(),
            members,
            routes,
            writers: (0..count).map(|_| None).collect(),
            completed,
            offsets: vec![None; tensor_count],
            active: None,
        })
    }

    fn create(directory: &Path, member: &SplitMemberPlan) -> Result<GgufWriter<File>, WriterError> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(&member.name))?;
        Ok(GgufWriter::new(file))
    }

    fn finish_member(
        mut writer: GgufWriter<File>,
        plan: &SplitMemberPlan,
    ) -> Result<(), WriterError> {
        writer.finalize()?;
        let file = writer.into_inner();
        let actual = file.metadata()?.len();
        if actual != plan.expected_bytes {
            return Err(WriterError::MemberSizeMismatch {
                ordinal: plan.ordinal,
                expected: plan.expected_bytes,
                actual,
            });
        }
        file.sync_all()?;
        Ok(())
    }

    pub(crate) fn begin_tensor_payload<'a>(
        &mut self,
        tensor_idx: usize,
        tensor: impl Fn(usize) -> (&'a str, &'a [u64], GgmlType),
    ) -> Result<(), WriterError> {
        if let Some(active_tensor_idx) = self.active {
            return Err(WriterError::PayloadAlreadyActive {
                active_tensor_idx,
                requested_tensor_idx: tensor_idx,
            });
        }
        let &(member, local) =
            self.routes
                .get(tensor_idx)
                .ok_or(WriterError::UnknownTensorIndex {
                    tensor_idx,
                    reserved: self.routes.len(),
                })?;
        if self.offsets[tensor_idx].is_some() {
            return Err(WriterError::DuplicateTensorPayload { tensor_idx });
        }
        if self.writers[member].is_none() {
            let plan = &self.members[member];
            let mut writer = Self::create(&self.directory, plan)?;
            writer.write_header(plan.tensor_indices.len() as u64, 3)?;
            for (key, value) in split_metadata(member, self.members.len(), self.routes.len() as u64)
            {
                writer.write_metadata_kv(&key, &value)?;
            }
            for &global in &plan.tensor_indices {
                let (name, dims, ty) = tensor(global);
                writer.reserve_tensor_info(name, dims, ty)?;
            }
            writer.pad_to_alignment()?;
            self.writers[member] = Some(writer);
        }
        self.writers[member]
            .as_mut()
            .expect("opened member")
            .begin_tensor_payload(local)?;
        self.active = Some(tensor_idx);
        Ok(())
    }

    fn active_route(&self, tensor_idx: usize) -> Result<(usize, usize), WriterError> {
        match self.active {
            None => Err(WriterError::NoActivePayload { tensor_idx }),
            Some(active_tensor_idx) if active_tensor_idx != tensor_idx => {
                Err(WriterError::WrongActivePayload {
                    active_tensor_idx,
                    requested_tensor_idx: tensor_idx,
                })
            }
            Some(_) => Ok(self.routes[tensor_idx]),
        }
    }

    pub(crate) fn write_tensor_payload_chunk(
        &mut self,
        tensor_idx: usize,
        bytes: &[u8],
    ) -> Result<(), WriterError> {
        let (member, local) = self.active_route(tensor_idx)?;
        self.writers[member]
            .as_mut()
            .expect("active member")
            .write_tensor_payload_chunk(local, bytes)
    }

    pub(crate) fn finish_tensor_payload(&mut self, tensor_idx: usize) -> Result<(), WriterError> {
        let (member, local) = self.active_route(tensor_idx)?;
        let writer = self.writers[member].as_mut().expect("active member");
        writer.finish_tensor_payload(local)?;
        self.offsets[tensor_idx] = writer.tensor_payload_offset(local);
        self.active = None;
        if local + 1 == self.members[member].tensor_indices.len() {
            Self::finish_member(
                self.writers[member].take().expect("active member"),
                &self.members[member],
            )?;
            self.completed[member] = true;
        }
        Ok(())
    }

    pub(crate) fn tensor_payload_offset(&self, tensor_idx: usize) -> Option<u64> {
        self.offsets.get(tensor_idx).copied().flatten()
    }

    pub(crate) fn finalize(&mut self) -> Result<(), WriterError> {
        let streamed = self
            .offsets
            .iter()
            .filter(|offset| offset.is_some())
            .count();
        if self.active.is_some()
            || streamed != self.routes.len()
            || self.completed.iter().any(|done| !done)
        {
            return Err(WriterError::MissingTensorPayloads {
                reserved: self.routes.len(),
                streamed,
            });
        }
        Ok(())
    }
}
