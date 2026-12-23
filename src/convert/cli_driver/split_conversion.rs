//! V4.1 complete-set conversion: one public descriptor, immutable payloads.
use std::fs::OpenOptions;

use super::split_transaction::{GenerationWorkspace, SealedBundleMember};
use super::*;
use crate::core::split_artifact::{
    is_split_document_path, text_set_identity, SplitBundleManifest, SplitCompanionRecord,
    SplitCompanionRole, SplitTextSetRecord, MANIFEST_KIND, SPLIT_CONVERSION_RECEIPT_FILE,
    SPLIT_MANIFEST_FILE,
};

pub(super) const PROJECTOR: &str = "mmproj.gguf";
pub(super) const STORED_EVIDENCE: &str = "conversion.tensor-receipt.json";
const MAX_MEMBER_BYTES: u64 = 50_000_000_000;

fn error(detail: impl std::fmt::Display) -> ConvertError {
    ConvertError::Pair {
        detail: format!("V4.1 split conversion: {detail}"),
    }
}

pub(super) struct SplitContext {
    workspace: Option<GenerationWorkspace>,
    generation: String,
    projector: Option<SealedBundleMember>,
    projector_digest: Option<String>,
    projector_bytes: u64,
    projector_peak: Option<PeakChunkBoundReceipt>,
    drafter: Option<(HfModelSource, dspark::DrafterPlan)>,
    drafter_bytes: u64,
    /// Why the source yields no drafter. The model converts without one.
    no_drafter: Option<String>,
}

/// Every `mtp.*` problem ends here, before anything is written.
fn open_drafter(args: &ConvertArgs) -> Result<(HfModelSource, dspark::DrafterPlan), ConvertError> {
    let source = HfModelSource::open_dspark(&args.hf_dir, &args.selector)?;
    let plan = dspark::DrafterPlan::new(&source, args)?;
    if !args.dry_run {
        dspark::text_only_biases(&source)?;
    }
    Ok((source, plan))
}

fn report_no_drafter(reason: &str) {
    eprintln!("hf2q convert: no DSpark drafter, so replies will be slower: {reason}");
}

impl SplitContext {
    pub(super) fn prepare(
        args: &ConvertArgs,
        source: &HfModelSource,
        planning_binding: PairBinding<'_>,
    ) -> Result<Self, ConvertError> {
        if !is_split_document_path(&args.output) {
            return Err(error(
                "text/default output must end in .hf2q.json; --mmproj remains a single GGUF",
            ));
        }
        let paired = match &args.mode {
            ConvertMode::TextOnly => false,
            ConvertMode::Paired {
                projector_output: None,
            } => true,
            ConvertMode::Paired {
                projector_output: Some(_),
            } => {
                return Err(error("--mmproj-output is incompatible with immutable split generations; the paired projector is generation/mmproj.gguf"));
            }
            ConvertMode::ProjectorOnly => {
                return Err(error(
                    "projector-only conversion must use its native projector writer",
                ))
            }
        };
        if paired
            && (source.config.get("vision_config").is_none()
                || source.excluded_vision_tensor_count() == 0)
        {
            return Err(error("default conversion requires real vision_config and projector tensors; use --text-only only for intentional omission"));
        }
        let projector_source = paired
            .then(|| HfModelSource::open_projector(&args.hf_dir, &args.selector))
            .transpose()?;
        let projector_plan = projector_source
            .as_ref()
            .map(deepseek41_projector::ProjectorPlan::new)
            .transpose()?;
        let source_sha = args
            .remote_source
            .as_ref()
            .map(RemoteConversionSource::source_sha256);
        let planned_generation = "00000000-0000-0000-0000-000000000000";
        let (drafter, no_drafter) = if source.excluded_mtp_tensor_count() == 0 {
            (None, Some("the source has no mtp.* tensors".to_owned()))
        } else {
            match open_drafter(args) {
                Ok(drafter) => (Some(drafter), None),
                Err(error) => (None, Some(error.to_string())),
            }
        };
        let drafter_bytes = drafter.as_ref()
            .map(|(_, plan)| plan.planned_bytes(planned_generation)).transpose()?.unwrap_or(0);
        let projector_bytes = projector_plan
            .as_ref()
            .map(|plan| plan.planned_output_bytes(source_sha, Some(planned_generation)))
            .transpose()?
            .unwrap_or(0);
        if args.dry_run {
            return Ok(Self {
                workspace: None,
                generation: planned_generation.into(),
                projector: None,
                projector_digest: paired
                    .then(|| "0".repeat(64))
                    .or_else(|| planning_binding.projector_sha256.map(str::to_owned)),
                projector_bytes,
                projector_peak: None,
                drafter,
                drafter_bytes,
                no_drafter,
            });
        }
        if args.no_clobber && std::fs::symlink_metadata(&args.output).is_ok() {
            return Err(error(format!(
                "no-clobber destination exists: {}",
                args.output.display()
            )));
        }
        ensure_output_parent(&args.output)?;
        // Clears an earlier unfinished run first, so its space counts as free.
        let workspace = GenerationWorkspace::create(&args.output).map_err(error)?;
        crate::input::hf_download::check_conversion_output_preflight(
            "DeepSeek-V4.1 split projector",
            &args.output,
            projector_bytes,
        )
        .map_err(ConvertError::HfDownload)?;
        let generation = workspace.transaction_id().to_owned();
        let (projector, projector_peak) = if let (Some(source), Some(plan)) =
            (projector_source, projector_plan)
        {
            let path = workspace.staged_path(PROJECTOR).map_err(error)?;
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)?;
            let peak = plan.write(&source, file.try_clone()?, source_sha, Some(&generation))?;
            file.sync_all()?;
            if file.metadata()?.len() != projector_bytes {
                return Err(error("projector size differs from the exact plan"));
            }
            let gguf = mlx_native::gguf::GgufFile::from_file(file).map_err(error)?;
            crate::inference::vision::deepseek41::ValidatedProjector::new(&gguf).map_err(error)?;
            let member = workspace.seal_member(PROJECTOR).map_err(error)?;
            (Some(member), Some(peak))
        } else {
            (None, None)
        };
        let projector_digest = projector
            .as_ref()
            .map(|member| member.record().sha256.clone());
        Ok(Self {
            workspace: Some(workspace),
            generation,
            projector,
            projector_digest,
            projector_bytes,
            projector_peak,
            drafter,
            drafter_bytes,
            no_drafter,
        })
    }

    pub(super) fn binding(&self) -> PairBinding<'_> {
        PairBinding {
            projector_sha256: self.projector_digest.as_deref(),
            generation: Some(&self.generation),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        self,
        args: &ConvertArgs,
        orchestrator: ConvertOrchestrator,
        source: &HfModelSource,
        plan: &ConvertPlan,
        synthesized: &[HfTensor],
        excluded_dspark_count: usize,
        excluded_vision_count: usize,
        emit_summary: bool,
        conversion_source: Option<&SourceReceipt>,
        imatrix_receipt: Option<&crate::quantize::imatrix::third_party::ImatrixInputReceipt>,
    ) -> Result<ConvertRunOutcome, ConvertError> {
        if let Some(reason) = self.no_drafter.as_deref().filter(|_| emit_summary) {
            report_no_drafter(reason);
        }
        let prepared = orchestrator.prepare_split_write("model", MAX_MEMBER_BYTES)?;
        let planned_output_bytes = prepared
            .total_output_bytes()
            .checked_add(self.projector_bytes)
            .and_then(|bytes| bytes.checked_add(self.drafter_bytes))
            .ok_or_else(|| error("complete-set output size overflow"))?;
        let workspace = match self.workspace {
            Some(workspace) => workspace,
            None => {
                if emit_summary {
                    eprintln!("hf2q convert dry-run: selector={} split-members={} paired-projector={} output={} bytes (descriptor .hf2q.json)",
                        args.selector.receipt_name(), prepared.members().len(), self.projector_digest.is_some(), planned_output_bytes);
                }
                return Ok(ConvertRunOutcome {
                    verified_conversion: None,
                    planned_output_bytes,
                });
            }
        };
        crate::input::hf_download::check_conversion_output_preflight(
            "DeepSeek-V4.1 complete split set",
            &args.output,
            prepared.total_output_bytes().checked_add(self.drafter_bytes)
                .ok_or_else(|| error("complete-set storage bound overflow"))?,
        )
        .map_err(ConvertError::HfDownload)?;
        let member_names: Vec<_> = prepared
            .members()
            .iter()
            .map(|member| member.name().to_owned())
            .collect();
        let expected_bytes: Vec<_> = prepared
            .members()
            .iter()
            .map(|member| member.expected_bytes())
            .collect();
        let first_shard = workspace.staged_path(&member_names[0]).map_err(error)?;
        let mut writer = prepared.begin_write(workspace.staged_dir())?;
        let streaming::StreamedTensors {
            mut peak_chunk_bound,
            raw_mxfp4_evidence,
            engram_evidence,
            ..
        } = streaming::stream_plan(&mut writer, source, plan, synthesized, None, None)?;
        writer.finalize()?;
        // The text stream and projector execute sequentially, so the maximum,
        // not the sum, bounds live conversion scratch across both phases.
        if let Some(peak) = self.projector_peak {
            peak_chunk_bound.max_chunk_elements = peak_chunk_bound
                .max_chunk_elements
                .max(peak.max_chunk_elements);
            peak_chunk_bound.max_input_f32_bytes = peak_chunk_bound
                .max_input_f32_bytes
                .max(peak.max_input_f32_bytes);
            peak_chunk_bound.max_f16_roundtrip_f32_bytes = peak_chunk_bound
                .max_f16_roundtrip_f32_bytes
                .max(peak.max_f16_roundtrip_f32_bytes);
            peak_chunk_bound.max_quantized_payload_bytes = peak_chunk_bound
                .max_quantized_payload_bytes
                .max(peak.max_quantized_payload_bytes);
            peak_chunk_bound.max_working_vec_bytes = peak_chunk_bound
                .max_working_vec_bytes
                .max(peak.max_working_vec_bytes);
        }
        let native = mlx_native::gguf::GgufFile::open(&first_shard).map_err(error)?;
        if native.shard_count() != member_names.len()
            || native.metadata_string("general.architecture") != Some("deepseek41")
            || native.metadata_string(KEY_PAIR_GENERATION) != Some(self.generation.as_str())
        {
            return Err(error(
                "native complete set architecture, generation or member count mismatch",
            ));
        }
        if matches!(args.selector, QuantSelector::Deepseek41(_)) {
            use crate::inference::models::deepseek4::{weights, Deepseek4Model};
            let config = Deepseek4Model::load_config_only(&native).map_err(error)?;
            let specs = weights::validate_tensor_catalog(&native, &config).map_err(error)?;
            weights::validate_profile_storage(&native, &config, &specs).map_err(error)?;
        }
        let embedding_length = native
            .metadata_u32("deepseek41.embedding_length")
            .filter(|value| *value > 0)
            .ok_or_else(|| error("native text embedding length missing"))?
            as u64;
        if let Some(projector) = &self.projector {
            let gguf =
                mlx_native::gguf::GgufFile::open(&workspace.staged_path(PROJECTOR).map_err(error)?)
                    .map_err(error)?;
            crate::inference::vision::deepseek41::validate_text_pair(&native, &gguf)
                .map_err(error)?;
            if gguf.metadata_string(KEY_PAIR_GENERATION) != Some(self.generation.as_str())
                || native.metadata_string(KEY_MMPROJ_SHA256)
                    != Some(projector.record().sha256.as_str())
            {
                return Err(error(
                    "projector generation or embedded actual digest mismatch",
                ));
            }
        }
        let (stored_receipt, seals) = if raw_mxfp4_evidence.is_empty() && engram_evidence.is_empty()
        {
            (None, Vec::new())
        } else {
            let (receipt, seals) = crate::convert::tensor_lineage::prepare_split_raw_mxfp4_receipt(
                &workspace.staged_path("conversion").map_err(error)?,
                &first_shard,
                &raw_mxfp4_evidence,
                &engram_evidence,
                &args.selector.receipt_name(),
                args.remote_source.as_ref(),
            )
            .map_err(error)?;
            (Some(receipt), seals)
        };
        let mut members = Vec::with_capacity(member_names.len() + 2);
        if seals.is_empty() {
            for name in &member_names {
                members.push(workspace.seal_member(name).map_err(error)?);
            }
        } else {
            if seals.len() != member_names.len() {
                return Err(error("stored evidence omitted split member seals"));
            }
            for (name, seal) in member_names.iter().zip(seals) {
                members.push(workspace.adopt_sealed_member(name, seal).map_err(error)?);
            }
        }
        for (member, expected) in members.iter().zip(expected_bytes) {
            if member.record().bytes != expected {
                return Err(error("stored shard length differs from exact plan"));
            }
        }
        let shards: Vec<_> = members
            .iter()
            .map(|member| member.record().clone())
            .collect();
        let identity_sha256 = text_set_identity(&shards).map_err(error)?;
        let mut companions: Vec<_> = self
            .projector
            .as_ref()
            .map(|member| SplitCompanionRecord {
                role: SplitCompanionRole::VisionProjector,
                architecture: "deepseek41v".into(),
                embedding_length,
                file: member.record().clone(),
                target_identity_sha256: identity_sha256.clone(),
            })
            .into_iter()
            .collect();
        if let Some(projector) = self.projector {
            members.push(projector);
        }
        let mut drafter_lineage = None;
        let mut written = None;
        if let Some((source, plan)) = &self.drafter {
            let path = workspace.staged_path(dspark::DRAFTER).map_err(error)?;
            match plan.write(source, &path, &self.generation, args) {
                Ok(drafter) => written = Some(drafter),
                Err(failure) if dspark::unusable(&failure) => {
                    std::fs::remove_file(&path)?;
                    report_no_drafter(&failure.to_string());
                }
                Err(failure) => return Err(failure),
            }
        }
        if let Some((mut lineage, raw_receipt)) = written {
            let member = workspace.seal_member(dspark::DRAFTER).map_err(error)?;
            if member.record().bytes != self.drafter_bytes || member.record().sha256 != lineage.drafter_sha256 {
                return Err(error("drafter exact size/sealed identity differs"));
            }
            lineage.target_text_identity_sha256 = identity_sha256.clone();
            companions.push(SplitCompanionRecord {
                role: SplitCompanionRole::DsparkDrafter,
                architecture: "dflash".into(), embedding_length,
                file: member.record().clone(), target_identity_sha256: identity_sha256.clone(),
            });
            members.push(member);
            stage_tensor_conversion_receipt(raw_receipt,
                &workspace.staged_path(dspark::RAW_RECEIPT).map_err(error)?).map_err(error)?;
            let raw_member = workspace.seal_member(dspark::RAW_RECEIPT).map_err(error)?;
            lineage.expert_receipt_sha256 = raw_member.record().sha256.clone();
            drafter_lineage = Some((lineage, raw_member));
        }
        let mut evidence = Vec::new();
        if let Some((lineage, raw_member)) = drafter_lineage {
            peak_chunk_bound.max_chunk_elements = peak_chunk_bound.max_chunk_elements.max(lineage.peak_chunk_bound.max_chunk_elements);
            peak_chunk_bound.max_input_f32_bytes = peak_chunk_bound.max_input_f32_bytes.max(lineage.peak_chunk_bound.max_input_f32_bytes);
            peak_chunk_bound.max_quantized_payload_bytes = peak_chunk_bound.max_quantized_payload_bytes.max(lineage.peak_chunk_bound.max_quantized_payload_bytes);
            peak_chunk_bound.max_working_vec_bytes = peak_chunk_bound.max_working_vec_bytes.max(lineage.peak_chunk_bound.max_working_vec_bytes);
            let path = workspace.staged_path(dspark::LINEAGE).map_err(error)?;
            let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
            serde_json::to_writer_pretty(&mut file, &lineage).map_err(error)?;
            file.sync_all()?;
            let member = workspace.seal_member(dspark::LINEAGE).map_err(error)?;
            evidence.push(raw_member.record().clone());
            evidence.push(member.record().clone());
            members.push(raw_member);
            members.push(member);
        }
        if let Some(receipt) = stored_receipt {
            stage_tensor_conversion_receipt(
                receipt,
                &workspace.staged_path(STORED_EVIDENCE).map_err(error)?,
            )
            .map_err(error)?;
            let member = workspace.seal_member(STORED_EVIDENCE).map_err(error)?;
            evidence.push(member.record().clone());
            members.push(member);
        }
        conversion_source.map(|source| source.verify_local_directory(&args.hf_dir)).transpose()?;
        let manifest = workspace
            .prepare_manifest(SplitBundleManifest {
                schema_version: 1,
                kind: MANIFEST_KIND.into(),
                generation: self.generation,
                profile: args.selector.receipt_name(),
                text: SplitTextSetRecord {
                    architecture: "deepseek41".into(),
                    embedding_length,
                    identity_sha256,
                    shards,
                },
                companions,
                evidence,
            })
            .map_err(error)?;
        let conversion_receipt = conversion_source
            .map(|source| -> Result<_, ConvertError> {
                let stage_manifest = workspace.staged_path(SPLIT_MANIFEST_FILE).map_err(error)?;
                let final_manifest = workspace.final_path(SPLIT_MANIFEST_FILE).map_err(error)?;
                let stage_receipt = workspace
                    .staged_path(SPLIT_CONVERSION_RECEIPT_FILE)
                    .map_err(error)?;
                let prepared = crate::convert::receipt::prepare_success_receipt_with_source_at(
                    &stage_manifest, &final_manifest, &stage_receipt, source.clone(),
                    &require_converter_git_commit()?, &args.selector.receipt_name(),
                    excluded_dspark_count, excluded_vision_count, peak_chunk_bound,
                    Some(manifest.sealed_output()), imatrix_receipt.cloned(),
                )?;
                stage_success_receipt(prepared, &stage_receipt)?;
                workspace
                    .seal_member(SPLIT_CONVERSION_RECEIPT_FILE)
                    .map_err(error)
            })
            .transpose()?;
        let published = workspace
            .publish(manifest, members, conversion_receipt, args.no_clobber)
            .map_err(error)?;
        tracing::info!(target: "convert", output = %published.descriptor_path().display(),
            manifest = %published.manifest_path().display(), text_identity = published.text_set_identity(),
            first_shard = %published.first_shard_path().display(),
            projector = ?published.projector_path(), receipt = ?published.conversion_receipt_path(),
            generation = %published.generation_dir().display(),
            "published complete immutable V4.1 split generation (unverified-local discovery; no serving admission)");
        Ok(ConvertRunOutcome {
            verified_conversion: None,
            planned_output_bytes,
        })
    }
}
