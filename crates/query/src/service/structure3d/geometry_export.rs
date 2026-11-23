//! Local `NeRF` 3D Geometry Measurement & Atomistic `PDB` Export (`pvault_query::service::structure3d::geometry_export`).

use super::super::VaultService;
use super::super::dto::{
    Geometry3dQuery, Geometry3dReportDto, MAX_CONTACT_PAIRS, ResidueContactQuery,
};
use super::resolve::ChimericResolutionPolicy;
use crate::reader::conservation::VaultConservationExt;
use pvault_3d::ConstellationEvalFrame;
use pvault_3d::export::{ExportTempFactorTrack, PdbExportSpec, format_pdb_with_provenance};
use pvault_core::types::{
    CentroidCol, DatasetProvenance, FrameProjection, ModelAtom, ModelAtomIdx0, RefSegmentTarget,
    Residue, SeqId, StructureSource, VaultEntityKind,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, AfdbModelSelector, EnsembleResolutionSource, GeometryCoordError,
    GeometryReportEvalInput, P3dChainSelector, evaluate_3d_geometry_report_rebased,
};

impl<S: VaultStorage> VaultService<S> {
    fn project_column_entropies_for_seq(
        &self,
        seq_id: SeqId,
        active_residues: &[Residue],
    ) -> Option<Vec<f32>> {
        let max_entropy_bits = 20.0f32.log2();
        let cid = self.reader.index_view().cluster_id_for_seq(seq_id)?;
        let prof = self
            .reader
            .compute_filtered_column_profile(cid, None)
            .ok()?;
        let centroid_prof = self.reader.unpack_centroid_profile(cid).ok()?;
        let proj = FrameProjection::<ModelAtom, CentroidCol>::build(
            active_residues,
            &centroid_prof.residues,
        );
        Some(
            (0..active_residues.len())
                .map(|a_idx| {
                    ModelAtomIdx0::try_from_usize(a_idx)
                        .and_then(|a0| proj.project_0based(a0))
                        .and_then(|c0| prof.columns.get(c0.as_usize()))
                        .map_or(max_entropy_bits, |c| c.shannon_entropy_bits)
                })
                .collect(),
        )
    }

    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, conformational hinge RMSD, and 3D spatial conservation pooling (`RM-44`,
    /// `INV-GEOM-COORD-PROJECTION-1`).
    pub fn measure_3d_geometry(
        &self,
        query: &Geometry3dQuery,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let seq_residues = self.reader.decode_sequence(query.seq_id)?;
        let explicit_domain = self.explicit_canonical_domain_for_seq(query.seq_id);
        let preserve_chimera = (self.reader.entity_kind() == VaultEntityKind::FullLengthProtein
            || self.is_coindexed_p3d())
            && explicit_domain.is_none();
        let policy = if preserve_chimera {
            ChimericResolutionPolicy::PreserveMultiSegmentChimera
        } else {
            ChimericResolutionPolicy::LinearSingleSegment
        };
        let resolved_3d = self.resolve_sequence_ensemble_3d_with_policy(
            query.seq_id,
            &seq_residues,
            &query.contact_pairs,
            policy,
        )?;
        let accession = self
            .reader
            .metadata()
            .get_accession(query.seq_id)
            .unwrap_or_else(|_| format!("seq_{}", query.seq_id.get()));

        let active_residues: &[Residue] =
            if resolved_3d.chain_residues.len() == resolved_3d.ensemble.state0.len() {
                &resolved_3d.chain_residues
            } else {
                &seq_residues
            };
        let col_entropies = self.project_column_entropies_for_seq(query.seq_id, active_residues);

        let origin_0based = resolved_3d.span.map_or(0, |s| s.start().get());
        let EnsembleResolutionSource::LinkedStructureVault { chain_id } = resolved_3d.source;
        let ref_segments = if preserve_chimera
            && let Some(p3d) = self.structure_vault.as_deref()
            && p3d
                .index_view()
                .chain_entry(chain_id)
                .is_some_and(|e| usize::from(e.span_len) == active_residues.len())
        {
            p3d.chain_ref_segments(chain_id)
        } else {
            &[]
        };
        let bare_acc = AccessionDomainQuery::parse(&accession).bare_accession;
        let ref_segment_target = RefSegmentTarget::AccessionOrPrimary(bare_acc);
        let mut report = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
            seq_id: query.seq_id.get(),
            accession: accession.clone(),
            origin_0based,
            seq_residues: active_residues,
            ensemble: &resolved_3d.ensemble,
            precomputed_3di: resolved_3d.states_3di.as_deref(),
            contact_pairs: &query.contact_pairs,
            col_entropies: col_entropies.as_deref(),
            bound_cofactors: &resolved_3d.bound_cofactors,
            raw_cofactor_contacts_0based: &resolved_3d.cofactor_contact_positions,
            ref_segments,
            ref_segment_target,
        })?;
        if let Some(ref spec) = query.constellation {
            let eval_frame = if ref_segments.is_empty() {
                ConstellationEvalFrame::Linear { origin_0based }
            } else {
                ConstellationEvalFrame::RefSegments {
                    ref_segments,
                    target: ref_segment_target,
                }
            };
            let ranked = if spec.matches_stage1_in_frame(
                active_residues,
                eval_frame,
                &report.polymer_gap_runs,
            ) {
                spec.evaluate_stage2_frame_ranked_in_frame(
                    active_residues,
                    &resolved_3d.ensemble.state0,
                    0,
                    eval_frame,
                    col_entropies.as_deref(),
                    pvault_3d::MAX_RANKED_CONSTELLATION_TOP_K,
                )?
            } else {
                Vec::new()
            };
            report.set_constellation_evaluation(ranked);
        }
        Ok(report)
    }

    /// Reconstructs and exports an explicit atomistic `PDB` string (`N, CA, C, O, CB` + `REMARK 800`
    /// provenance) for `seq_id` and `state_idx`.
    pub fn export_sequence_pdb(&self, seq_id: SeqId, state_idx: u16) -> anyhow::Result<String> {
        let seq_residues = self.reader.decode_sequence(seq_id)?;
        let (accession, description) = self
            .reader
            .metadata()
            .get_header(seq_id)
            .unwrap_or_else(|_| (format!("seq_{}", seq_id.get()), String::new()));
        let resolved_3d = self.resolve_sequence_ensemble_3d(seq_id, &seq_residues)?;
        let active_residues: &[Residue] =
            if resolved_3d.chain_residues.len() == resolved_3d.ensemble.state0.len() {
                &resolved_3d.chain_residues
            } else {
                &seq_residues
            };
        let frame = resolved_3d.ensemble.materialize_frame(state_idx)?;
        let prov = if let Some(ref p3d) = self.structure_vault {
            let hdr_prov = p3d.provenance();
            if let Some(src) = resolved_3d.structure_source {
                let lic = resolved_3d
                    .license
                    .unwrap_or_else(|| src.default_license_kind());
                DatasetProvenance::from_structure_source(src, lic, Some(&hdr_prov))
            } else {
                hdr_prov
            }
        } else {
            self.reader.provenance()
        };
        let span_start_1based = resolved_3d
            .span
            .map_or(1, pvault_core::types::Span0::start_1based);
        let is_exp = resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental);
        let temp_factors = ExportTempFactorTrack::from_frame_and_scalars(
            &frame,
            is_exp,
            resolved_3d.mean_plddt,
            resolved_3d.mean_b_factor,
        );
        format_pdb_with_provenance(&PdbExportSpec {
            accession: &accession,
            description: &description,
            residues: active_residues,
            frame: &frame,
            span_start_1based,
            temp_factors,
            provenance: Some(&prov),
        })
    }

    fn measure_canonical_p3d_chain_geometry(
        &self,
        selector: &str,
        contact_pairs: &[ResidueContactQuery],
        constellation: Option<&pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let resolved = self.resolve_and_load_p3d_chain_canonical(selector, false)?;
        let origin_0based = resolved.span.start().get();
        let ref_segment_target = match P3dChainSelector::parse(selector) {
            Some(P3dChainSelector::ByAccession(raw)) => RefSegmentTarget::AccessionOrPrimary(
                AccessionDomainQuery::parse(raw).bare_accession,
            ),
            _ => RefSegmentTarget::PrimaryAccession,
        };
        let (bound_cofactors, cofactor_contact_positions) =
            super::resolve::filter_biological_cofactors(
                resolved.bound_cofactors,
                resolved.cofactor_contact_positions,
            );
        let mut report = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
            seq_id: resolved.chain_id.get(),
            accession: resolved.accession,
            origin_0based,
            seq_residues: &resolved.residues,
            ensemble: &resolved.ensemble,
            precomputed_3di: Some(&resolved.states_3di),
            contact_pairs,
            col_entropies: None,
            bound_cofactors: &bound_cofactors,
            raw_cofactor_contacts_0based: &cofactor_contact_positions,
            ref_segments: &resolved.ref_segments,
            ref_segment_target,
        })?;
        if let Some(spec) = constellation {
            let eval_frame = if resolved.ref_segments.is_empty() {
                ConstellationEvalFrame::Linear { origin_0based }
            } else {
                ConstellationEvalFrame::RefSegments {
                    ref_segments: &resolved.ref_segments,
                    target: ref_segment_target,
                }
            };
            let ranked = if spec.matches_stage1_in_frame(
                &resolved.residues,
                eval_frame,
                &report.polymer_gap_runs,
            ) {
                let atoms = resolved
                    .ensemble
                    .state0
                    .reconstruct_full(&resolved.residues)?;
                spec.evaluate_stage2_match_ranked_in_frame(
                    &resolved.residues,
                    &atoms,
                    eval_frame,
                    &report.polymer_gap_runs,
                    None,
                    pvault_3d::MAX_RANKED_CONSTELLATION_TOP_K,
                )
            } else {
                Vec::new()
            };
            report.set_constellation_evaluation(ranked);
        }
        Ok(report)
    }

    /// Evaluates 3D geometry by accession or domain slice (`"Q14118"`, `"DAG1_HUMAN/493-596"`),
    /// resolving against `.pvault` first or directly against the attached `.p3d` vault.
    pub fn measure_3d_by_accession(
        &self,
        accession: &str,
        contact_pairs: Vec<ResidueContactQuery>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        self.measure_3d_by_accession_with_constellation(accession, contact_pairs, None)
    }

    /// Evaluates 3D geometry and an optional [`pvault_3d::ConstellationSpec`] by accession or domain slice
    /// (`INV-GEOM-COORD-PROJECTION-1`).
    pub fn measure_3d_by_accession_with_constellation(
        &self,
        accession: &str,
        contact_pairs: Vec<ResidueContactQuery>,
        constellation: Option<pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let trimmed = accession.trim();
        if trimmed.is_empty() {
            return Err(GeometryCoordError::InvalidSelectorSyntax(accession.to_owned()).into());
        }
        if let Some(seq_id) = self.resolve_primary_pvault_seq_before_p3d(trimmed)? {
            let mut query = Geometry3dQuery::new(seq_id, contact_pairs);
            query.constellation = constellation;
            return self.measure_3d_geometry(&query);
        }
        if AfdbModelSelector::parse(trimmed).is_some() {
            return self.measure_canonical_p3d_chain_geometry(
                trimmed,
                &contact_pairs,
                constellation.as_ref(),
            );
        }
        if self.structure_vault.is_some() {
            match self.measure_canonical_p3d_chain_geometry(
                trimmed,
                &contact_pairs,
                constellation.as_ref(),
            ) {
                Ok(report) => return Ok(report),
                Err(e) if e.downcast_ref::<GeometryCoordError>().is_some() => return Err(e),
                Err(_) => {}
            }
        }
        if let Some(seq_id) = self.lookup_first_masked_pvault_seq(trimmed, true) {
            let mut query = Geometry3dQuery::new(seq_id, contact_pairs);
            query.constellation = constellation;
            return self.measure_3d_geometry(&query);
        }
        anyhow::bail!("No sequence or .p3d chain found matching accession '{trimmed}'")
    }

    /// Exports an explicit atomistic `PDB` string by accession or domain slice (`INV-GEOM-COORD-PROJECTION-1`).
    pub fn export_pdb_by_accession(
        &self,
        accession: &str,
        state_idx: u16,
    ) -> anyhow::Result<String> {
        let trimmed = accession.trim();
        if let Some(seq_id) = self.resolve_primary_pvault_seq_before_p3d(trimmed)? {
            return self.export_sequence_pdb(seq_id, state_idx);
        }
        if AfdbModelSelector::parse(trimmed).is_some()
            && let Some(ref p3d) = self.structure_vault
        {
            let resolved = self.resolve_and_load_p3d_chain_canonical(trimmed, false)?;
            return format_loaded_p3d_chain_pdb(p3d, &resolved, state_idx);
        }
        if let Some(ref p3d) = self.structure_vault
            && let Ok(resolved) = self.resolve_and_load_p3d_chain_canonical(trimmed, false)
        {
            return format_loaded_p3d_chain_pdb(p3d, &resolved, state_idx);
        }
        if let Some(seq_id) = self.lookup_first_masked_pvault_seq(trimmed, true) {
            return self.export_sequence_pdb(seq_id, state_idx);
        }
        anyhow::bail!("No sequence or .p3d chain found matching accession '{trimmed}'")
    }

    /// Parses a comma-separated list of `r1:r2` `1-based` residue contact pairs (e.g. `"2:10,5:32"`,
    /// `INV-GEOM-PAIRS-1BASED-1`).
    pub fn parse_residue_contact_pairs(raw: &str) -> anyhow::Result<Vec<ResidueContactQuery>> {
        let mut pairs = Vec::new();
        for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let Some((lhs, rhs)) = token.split_once(':') else {
                anyhow::bail!("Invalid residue contact pair '{token}'; expected 'r1:r2'");
            };
            let r1: u16 = lhs
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid r1 residue index in '{token}'"))?;
            let r2: u16 = rhs
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid r2 residue index in '{token}'"))?;
            let pair = ResidueContactQuery::from_1based(r1, r2).ok_or_else(|| {
                anyhow::anyhow!(
                    "Residue contact indices are 1-based (>= 1); got '{token}' (0 is invalid)"
                )
            })?;
            pairs.push(pair);
            if pairs.len() >= MAX_CONTACT_PAIRS {
                break;
            }
        }
        Ok(pairs)
    }
}

fn format_loaded_p3d_chain_pdb<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<S>,
    resolved: &pvault_storage::p3d::ResolvedP3dChain,
    state_idx: u16,
) -> anyhow::Result<String> {
    let frame = resolved.ensemble.materialize_frame(state_idx)?;
    let container_prov = p3d.provenance();
    let chain_prov = DatasetProvenance::from_structure_source(
        resolved.source,
        resolved.license,
        Some(&container_prov),
    );
    format_pdb_with_provenance(&PdbExportSpec {
        accession: &resolved.accession,
        description: &resolved.description,
        residues: &resolved.residues,
        frame: &frame,
        span_start_1based: resolved.span.start_1based(),
        temp_factors: resolved.export_temp_factors(&frame),
        provenance: Some(&chain_prov),
    })
}
