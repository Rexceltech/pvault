//! Local `NeRF` 3D Geometry Measurement & Atomistic `PDB` Export (`pvault_query::service::structure3d::geometry_export`).

use super::super::VaultService;
use super::super::dto::{
    Geometry3dQuery, Geometry3dReportDto, MAX_CONTACT_PAIRS, PartnerGeometrySpec,
    PartnerSelectorKind, ResidueContactQuery,
};
use super::interchain::{
    SelfInterchainContext, attach_p3d_interchain_geometry, attach_staged_interchain_geometry,
};
use super::resolve::ChimericResolutionPolicy;
use super::staged::{StagedChainEntry, StagedStructureBundle};
use crate::reader::conservation::VaultConservationExt;
use pvault_3d::ConstellationEvalFrame;
use pvault_3d::export::{ExportTempFactorTrack, PdbExportSpec, format_pdb_with_provenance};
use pvault_core::biophysics::SignalPeptideOverride;
use pvault_core::types::{
    CentroidCol1, DatasetProvenance, ProvenancePreset, RefSegmentTarget, Residue, SeqId,
    StructureSource, VaultEntityKind, extract_canonical_uniprot_base_ac_norm,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, AfdbModelSelector, EnsembleResolutionSource, GeometryCoordError,
    GeometryCoordinateFrame, GeometryReportEvalInput, P3dChainSelector,
    evaluate_3d_geometry_report_rebased,
};

#[derive(Copy, Clone)]
struct GeometryConstellationEvalCtx<'a> {
    seq_id: SeqId,
    seq_residues: &'a [Residue],
    active_residues: &'a [Residue],
    state0: &'a pvault_3d::nerf::AnchoredTorsionFrame,
    origin_0based: u16,
    ref_segments: &'a [pvault_core::types::RawRefSeqSegment],
    ref_segment_target: RefSegmentTarget<'a>,
    spec: &'a pvault_3d::ConstellationSpec,
}

#[derive(Copy, Clone)]
struct QueryGeometryExtCtx<'a> {
    query: &'a Geometry3dQuery,
    accession: &'a str,
    seq_residues: &'a [Residue],
    active_residues: &'a [Residue],
    resolved_3d: &'a pvault_storage::p3d::ResolvedSequenceEnsemble3D,
    origin_0based: u16,
    ref_segments: &'a [pvault_core::types::RawRefSeqSegment],
    ref_segment_target: RefSegmentTarget<'a>,
}

fn collect_porphyrin_direct_metal_contacts(
    ligand_contacts: &[pvault_core::types::P3dLigandContactInput],
) -> Vec<u16> {
    let mut out: Vec<u16> = ligand_contacts
        .iter()
        .filter(|lig| lig.code.is_porphyrin_heme())
        .flat_map(|lig| lig.direct_metal_contact_positions.iter().copied())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

impl<S: VaultStorage> VaultService<S> {
    fn project_column_entropies_and_cols_for_seq(
        &self,
        seq_id: SeqId,
        member_residues: &[Residue],
        active_residues: &[Residue],
    ) -> Option<(Vec<f32>, Vec<Option<CentroidCol1>>)> {
        let cid = self.reader.index_view().cluster_id_for_seq(seq_id)?;
        let prof = self
            .reader
            .compute_filtered_column_profile(cid, None)
            .ok()?;
        self.project_cluster_entropies_and_cols(
            cid,
            seq_id,
            member_residues,
            active_residues,
            &prof,
        )
    }

    fn resolve_active_chimera_ref_segments<'a>(
        &'a self,
        resolved_3d: &'a pvault_storage::p3d::ResolvedSequenceEnsemble3D,
        preserve_chimera: bool,
        active_len: usize,
    ) -> &'a [pvault_core::types::RawRefSeqSegment] {
        match resolved_3d.source {
            EnsembleResolutionSource::LinkedStructureVault { chain_id }
                if preserve_chimera
                    && self.structure_vault.as_deref().is_some_and(|p3d| {
                        p3d.index_view()
                            .chain_entry(chain_id)
                            .is_some_and(|e| usize::from(e.span_len) == active_len)
                    }) =>
            {
                self.structure_vault
                    .as_deref()
                    .map_or(&[][..], |p3d| p3d.chain_ref_segments(chain_id))
            }
            EnsembleResolutionSource::InlineStructure if preserve_chimera => {
                resolved_3d.ref_segments.as_slice()
            }
            _ => &[],
        }
    }

    fn resolve_measure_3d_coordinate_frame(
        &self,
        accession: &str,
        resolved_3d: &pvault_storage::p3d::ResolvedSequenceEnsemble3D,
        ref_segments: &[pvault_core::types::RawRefSeqSegment],
        has_explicit_domain: bool,
    ) -> GeometryCoordinateFrame {
        if !ref_segments.is_empty()
            || has_explicit_domain
            || resolved_3d.secondary_accession.is_some()
            || matches!(
                resolved_3d.structure_source,
                Some(StructureSource::AfdbSwissProt | StructureSource::AfdbProteome)
            )
            || (!self.is_coindexed_p3d()
                && self.reader.entity_kind() == VaultEntityKind::FullLengthProtein
                && !matches!(
                    resolved_3d.source,
                    EnsembleResolutionSource::InlineStructure
                )
                && (matches!(
                    self.reader.provenance().preset,
                    ProvenancePreset::UniProtSwissProt
                        | ProvenancePreset::UniRef30
                        | ProvenancePreset::AlphaFoldDbV4
                        | ProvenancePreset::AlphaFoldDbV6
                ) || extract_canonical_uniprot_base_ac_norm(accession).is_some()))
        {
            GeometryCoordinateFrame::CanonicalUniprot
        } else {
            GeometryCoordinateFrame::Chain1Based
        }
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
        let is_specific_partner = query
            .partner
            .as_ref()
            .is_some_and(|p| matches!(p.selector_kind(), PartnerSelectorKind::SpecificChain(_)));
        let self_coverage_pairs = Self::query_self_coverage_pairs(query, is_specific_partner);
        let resolved_3d = self.resolve_sequence_ensemble_3d_with_policy(
            query.seq_id,
            &seq_residues,
            &self_coverage_pairs,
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
        let origin_0based = resolved_3d.span.map_or(0, |s| s.start().get());
        let ref_segments = self.resolve_active_chimera_ref_segments(
            &resolved_3d,
            preserve_chimera,
            active_residues.len(),
        );
        let ref_segment_target = RefSegmentTarget::AccessionOrPrimary(
            AccessionDomainQuery::parse(&accession).bare_accession,
        );
        let porphyrin_direct_metal_contacts_0based =
            collect_porphyrin_direct_metal_contacts(&resolved_3d.ligand_contacts);
        let mut report = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
            seq_id: query.seq_id.get(),
            accession: accession.clone(),
            coordinate_frame: self.resolve_measure_3d_coordinate_frame(
                &accession,
                &resolved_3d,
                ref_segments,
                explicit_domain.is_some(),
            ),
            origin_0based,
            full_seq_len: Some(seq_residues.len()),
            seq_residues: active_residues,
            ensemble: &resolved_3d.ensemble,
            precomputed_3di: resolved_3d.states_3di.as_deref(),
            contact_pairs: if is_specific_partner {
                &[]
            } else {
                &query.contact_pairs
            },
            col_entropies: None,
            atom_to_centroid_col: None,
            is_experimental: resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental),
            termini: resolved_3d.termini,
            signal_peptide_override: self.resolve_signal_peptide_override_for_seq(
                query.seq_id,
                origin_0based,
                ref_segments.is_empty(),
                seq_residues.len(),
                active_residues.len(),
            ),
            bound_cofactors: &resolved_3d.bound_cofactors,
            raw_cofactor_contacts_0based: &resolved_3d.cofactor_contact_positions,
            porphyrin_direct_metal_contacts_0based: &porphyrin_direct_metal_contacts_0based,
            authoritative_disulfide_pairs: &resolved_3d.disulfide_pairs,
            authoritative_interchain_disulfide_positions: &resolved_3d
                .interchain_disulfide_positions,
            ref_segments,
            ref_segment_target,
        })?;
        self.attach_query_optional_extensions(
            QueryGeometryExtCtx {
                query,
                accession: &accession,
                seq_residues: &seq_residues,
                active_residues,
                resolved_3d: &resolved_3d,
                origin_0based,
                ref_segments,
                ref_segment_target,
            },
            &mut report,
        )?;
        Ok(report)
    }

    fn query_self_coverage_pairs(
        query: &Geometry3dQuery,
        is_specific_partner: bool,
    ) -> Vec<ResidueContactQuery> {
        if is_specific_partner {
            query
                .contact_pairs
                .iter()
                .map(|p| ResidueContactQuery::new(p.r1, p.r1))
                .collect()
        } else {
            query.contact_pairs.clone()
        }
    }

    fn attach_query_optional_extensions(
        &self,
        ctx: QueryGeometryExtCtx<'_>,
        report: &mut Geometry3dReportDto,
    ) -> anyhow::Result<()> {
        if let Some(ref spec) = ctx.query.constellation {
            self.evaluate_constellation_on_geometry_report(
                GeometryConstellationEvalCtx {
                    seq_id: ctx.query.seq_id,
                    seq_residues: ctx.seq_residues,
                    active_residues: ctx.active_residues,
                    state0: &ctx.resolved_3d.ensemble.state0,
                    origin_0based: ctx.origin_0based,
                    ref_segments: ctx.ref_segments,
                    ref_segment_target: ctx.ref_segment_target,
                    spec,
                },
                report,
            )?;
        }
        if let Some(ref partner_spec) = ctx.query.partner {
            let self_cid = match ctx.resolved_3d.source {
                EnsembleResolutionSource::LinkedStructureVault { chain_id } => Some(chain_id),
                EnsembleResolutionSource::InlineStructure => None,
            };
            self.attach_query_partner_geometry(
                &SelfInterchainContext {
                    accession: ctx.accession,
                    p3d_chain_id: self_cid,
                    residues: ctx.active_residues,
                    frame: &ctx.resolved_3d.ensemble.state0,
                    is_experimental: ctx
                        .resolved_3d
                        .structure_source
                        .is_some_and(StructureSource::is_experimental),
                    origin_0based: ctx.origin_0based,
                    ref_segments: ctx.ref_segments,
                    ref_segment_target: ctx.ref_segment_target,
                },
                partner_spec,
                &ctx.query.contact_pairs,
                report,
            )?;
        }
        Ok(())
    }

    fn attach_query_partner_geometry(
        &self,
        self_ctx: &SelfInterchainContext<'_>,
        partner_spec: &PartnerGeometrySpec,
        contact_pairs: &[ResidueContactQuery],
        report: &mut Geometry3dReportDto,
    ) -> anyhow::Result<()> {
        let join_idx = self.p3d_join_bitmaps();
        attach_p3d_interchain_geometry(
            self.structure_vault.as_deref(),
            self_ctx,
            partner_spec,
            contact_pairs,
            report,
            |raw| match join_idx {
                Some(j) => self.canonicalize_loaded_p3d_chain(j, raw),
                None => raw,
            },
        )
    }

    fn evaluate_constellation_on_geometry_report(
        &self,
        ctx: GeometryConstellationEvalCtx<'_>,
        report: &mut Geometry3dReportDto,
    ) -> anyhow::Result<()> {
        let eval_frame = if ctx.ref_segments.is_empty() {
            ConstellationEvalFrame::Linear {
                origin_0based: ctx.origin_0based,
            }
        } else {
            ConstellationEvalFrame::RefSegments {
                ref_segments: ctx.ref_segments,
                target: ctx.ref_segment_target,
            }
        };
        let ranked = if ctx.spec.matches_stage1_in_frame(
            ctx.active_residues,
            eval_frame,
            &report.polymer_gap_runs,
        ) {
            // Lazily project cluster column entropies strictly for Stage-2 triad ranking
            // (`INV-3D-CONSTELLATION-RANKED-SINGLE-1`) without leaking evolutionary
            // conservation onto `measure_3d_geometry`'s pure-3D wire output (`INV-E-GEOM-NO-CONSERVATION-3`).
            let projected_cluster = self.project_column_entropies_and_cols_for_seq(
                ctx.seq_id,
                ctx.seq_residues,
                ctx.active_residues,
            );
            let col_entropies = projected_cluster.as_ref().map(|(h, _)| h.as_slice());
            ctx.spec.evaluate_stage2_frame_ranked_in_frame(
                ctx.active_residues,
                ctx.state0,
                0,
                eval_frame,
                col_entropies,
                pvault_3d::MAX_RANKED_CONSTELLATION_TOP_K,
            )?
        } else {
            Vec::new()
        };
        report.set_constellation_evaluation(ranked);
        Ok(())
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
        partner: Option<&PartnerGeometrySpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let mut resolved = self.resolve_and_load_p3d_chain_canonical(selector, false)?;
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
        resolved.bound_cofactors = bound_cofactors;
        resolved.cofactor_contact_positions = cofactor_contact_positions;

        let is_specific_partner = partner
            .is_some_and(|p| matches!(p.selector_kind(), PartnerSelectorKind::SpecificChain(_)));
        let intrachain_pairs: &[ResidueContactQuery] = if is_specific_partner {
            &[]
        } else {
            contact_pairs
        };
        let self_ctx_owned = partner.map(|_| OwnedSelfInterchain::from_resolved(&resolved));
        let mut report = pvault_storage::p3d::StructureVaultReader::<
            pvault_storage::p3d::LocalP3dMmapStorage,
        >::measure_resolved_chain_geometry(
            resolved,
            ref_segment_target,
            intrachain_pairs,
            constellation,
        )?;
        if let (Some(partner_spec), Some(owned)) = (partner, self_ctx_owned) {
            let join_idx = self.p3d_join_bitmaps();
            attach_p3d_interchain_geometry(
                self.structure_vault.as_deref(),
                &owned.as_ctx(ref_segment_target),
                partner_spec,
                contact_pairs,
                &mut report,
                |raw| match join_idx {
                    Some(j) => self.canonicalize_loaded_p3d_chain(j, raw),
                    None => raw,
                },
            )?;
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
        self.measure_3d_by_accession_with_options(accession, contact_pairs, None, None)
    }

    /// Evaluates 3D geometry and an optional [`pvault_3d::ConstellationSpec`] by accession or domain slice
    /// (`INV-GEOM-COORD-PROJECTION-1`).
    pub fn measure_3d_by_accession_with_constellation(
        &self,
        accession: &str,
        contact_pairs: Vec<ResidueContactQuery>,
        constellation: Option<pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        self.measure_3d_by_accession_with_options(accession, contact_pairs, constellation, None)
    }

    /// Evaluates 3D geometry, optional [`pvault_3d::ConstellationSpec`], and optional inter-chain
    /// [`PartnerGeometrySpec`] by accession or domain slice (`INV-GEOM-INTERCHAIN-HEAVY-ATOM-1`).
    pub fn measure_3d_by_accession_with_options(
        &self,
        accession: &str,
        contact_pairs: Vec<ResidueContactQuery>,
        constellation: Option<pvault_3d::ConstellationSpec>,
        partner: Option<PartnerGeometrySpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let trimmed = accession.trim();
        if trimmed.is_empty() {
            return Err(GeometryCoordError::InvalidSelectorSyntax(accession.to_owned()).into());
        }
        if let Some(seq_id) = self.resolve_primary_pvault_seq_before_p3d(trimmed)? {
            let mut query = Geometry3dQuery::new(seq_id, contact_pairs);
            query.constellation = constellation;
            query.partner = partner;
            return self.measure_3d_geometry(&query);
        }
        if AfdbModelSelector::parse(trimmed).is_some() {
            return self.measure_canonical_p3d_chain_geometry(
                trimmed,
                &contact_pairs,
                constellation.as_ref(),
                partner.as_ref(),
            );
        }
        if self.structure_vault.is_some() {
            match self.measure_canonical_p3d_chain_geometry(
                trimmed,
                &contact_pairs,
                constellation.as_ref(),
                partner.as_ref(),
            ) {
                Ok(report) => return Ok(report),
                Err(e) if e.downcast_ref::<GeometryCoordError>().is_some() => return Err(e),
                Err(_) => {}
            }
        }
        if let Some(seq_id) = self.lookup_first_masked_pvault_seq(trimmed, true) {
            let mut query = Geometry3dQuery::new(seq_id, contact_pairs);
            query.constellation = constellation;
            query.partner = partner;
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
            return p3d.format_resolved_chain_pdb(&resolved, state_idx);
        }
        if let Some(ref p3d) = self.structure_vault
            && let Ok(resolved) = self.resolve_and_load_p3d_chain_canonical(trimmed, false)
        {
            return p3d.format_resolved_chain_pdb(&resolved, state_idx);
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

struct OwnedSelfInterchain {
    accession: String,
    chain_id: pvault_core::types::P3dChainId,
    residues: Vec<Residue>,
    frame: pvault_3d::nerf::AnchoredTorsionFrame,
    is_experimental: bool,
    origin_0based: u16,
    ref_segments: Vec<pvault_core::types::RawRefSeqSegment>,
}

impl OwnedSelfInterchain {
    fn from_resolved(resolved: &pvault_storage::p3d::ResolvedP3dChain) -> Self {
        Self {
            accession: resolved.accession.clone(),
            chain_id: resolved.chain_id,
            residues: resolved.residues.clone(),
            frame: resolved.ensemble.state0.clone(),
            is_experimental: resolved.source.is_experimental(),
            origin_0based: resolved.span.start().get(),
            ref_segments: resolved.ref_segments.clone(),
        }
    }

    fn as_ctx<'a>(&'a self, ref_segment_target: RefSegmentTarget<'a>) -> SelfInterchainContext<'a> {
        SelfInterchainContext {
            accession: &self.accession,
            p3d_chain_id: Some(self.chain_id),
            residues: &self.residues,
            frame: &self.frame,
            is_experimental: self.is_experimental,
            origin_0based: self.origin_0based,
            ref_segments: &self.ref_segments,
            ref_segment_target,
        }
    }
}

/// Evaluates 3D geometry, optional constellation, and optional inter-chain heavy-atom partner
/// geometry directly on a standalone `.p3d` [`pvault_storage::p3d::StructureVaultReader`]
/// (symmetric raw `.p3d` coordinates on both self and partner; used by REST `fallback_p3d` so no
/// endpoint silently drops `partner` or `interface_cutoff_a`).
pub fn measure_p3d_chain_geometry_with_options(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    selector: &str,
    contact_pairs: &[ResidueContactQuery],
    constellation: Option<&pvault_3d::ConstellationSpec>,
    partner: Option<&PartnerGeometrySpec>,
) -> anyhow::Result<Geometry3dReportDto> {
    let parsed = P3dChainSelector::parse(selector)
        .ok_or_else(|| GeometryCoordError::InvalidSelectorSyntax(selector.to_owned()))?;
    let mut resolved = p3d.resolve_and_load_chain_by_p3d_selector(parsed)?;
    let ref_segment_target = match parsed {
        P3dChainSelector::ByChainId(_) => RefSegmentTarget::PrimaryAccession,
        P3dChainSelector::ByAccession(raw) => {
            RefSegmentTarget::AccessionOrPrimary(AccessionDomainQuery::parse(raw).bare_accession)
        }
    };
    let (bound_cofactors, cofactor_contact_positions) = super::resolve::filter_biological_cofactors(
        resolved.bound_cofactors,
        resolved.cofactor_contact_positions,
    );
    resolved.bound_cofactors = bound_cofactors;
    resolved.cofactor_contact_positions = cofactor_contact_positions;

    let is_specific_partner =
        partner.is_some_and(|p| matches!(p.selector_kind(), PartnerSelectorKind::SpecificChain(_)));
    let intrachain_pairs: &[ResidueContactQuery] = if is_specific_partner {
        &[]
    } else {
        contact_pairs
    };
    let self_ctx_owned = partner.map(|_| OwnedSelfInterchain::from_resolved(&resolved));
    let mut report = pvault_storage::p3d::StructureVaultReader::<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >::measure_resolved_chain_geometry(
        resolved,
        ref_segment_target,
        intrachain_pairs,
        constellation,
    )?;
    if let (Some(partner_spec), Some(owned)) = (partner, self_ctx_owned) {
        attach_p3d_interchain_geometry(
            Some(p3d),
            &owned.as_ctx(ref_segment_target),
            partner_spec,
            contact_pairs,
            &mut report,
            |raw| raw,
        )?;
    }
    Ok(report)
}

/// Evaluates 3D geometry, surface geometry, biological cofactor filtering, and an optional
/// 3D [`pvault_3d::ConstellationSpec`] directly on a tenant-scoped staged structure chain
/// (`@s_<16-hex>[#<chain>]`, `INV-STAGED-GEOM-ZERO-RECONSTRUCT-4`).
pub fn measure_staged_chain_geometry(
    chain: &StagedChainEntry,
    contact_pairs: &[ResidueContactQuery],
    constellation: Option<&pvault_3d::ConstellationSpec>,
) -> anyhow::Result<Geometry3dReportDto> {
    measure_staged_chain_geometry_inner(chain, contact_pairs, constellation)
}

/// Evaluates 3D geometry, optional constellation, and optional same-frame inter-chain heavy-atom
/// contacts on a tenant-scoped staged complex bundle (`@s_<16-hex>[#<chain>]`,
/// `INV-GEOM-INTERCHAIN-SE3-2`).
pub fn measure_staged_chain_geometry_with_partner(
    self_handle: Option<&str>,
    bundle: &StagedStructureBundle,
    chain: &StagedChainEntry,
    contact_pairs: &[ResidueContactQuery],
    constellation: Option<&pvault_3d::ConstellationSpec>,
    partner: Option<&PartnerGeometrySpec>,
) -> anyhow::Result<Geometry3dReportDto> {
    let is_specific_partner =
        partner.is_some_and(|p| matches!(p.selector_kind(), PartnerSelectorKind::SpecificChain(_)));
    let intrachain_pairs: &[ResidueContactQuery] = if is_specific_partner {
        &[]
    } else {
        contact_pairs
    };
    let mut report = measure_staged_chain_geometry_inner(chain, intrachain_pairs, constellation)?;
    if let Some(partner_spec) = partner {
        attach_staged_interchain_geometry(
            self_handle,
            bundle,
            chain,
            partner_spec,
            contact_pairs,
            &mut report,
        )?;
    }
    Ok(report)
}

fn measure_staged_chain_geometry_inner(
    chain: &StagedChainEntry,
    contact_pairs: &[ResidueContactQuery],
    constellation: Option<&pvault_3d::ConstellationSpec>,
) -> anyhow::Result<Geometry3dReportDto> {
    let resolved_3d = &chain.precomputed_3d.resolved_3d;
    let active_residues = chain.precomputed_3d.active_3d_residues();
    let origin_0based = resolved_3d.span.map_or(0, |s| s.start().get());
    let ref_segments = resolved_3d.ref_segments.as_slice();
    let coordinate_frame = if !ref_segments.is_empty()
        || resolved_3d.secondary_accession.is_some()
        || matches!(
            chain.source,
            StructureSource::AfdbSwissProt | StructureSource::AfdbProteome
        ) {
        GeometryCoordinateFrame::CanonicalUniprot
    } else {
        GeometryCoordinateFrame::Chain1Based
    };
    let (bound_cofactors, cofactor_contact_positions) = super::resolve::filter_biological_cofactors(
        resolved_3d.bound_cofactors.clone(),
        resolved_3d.cofactor_contact_positions.clone(),
    );
    let porphyrin_direct_metal_contacts_0based =
        collect_porphyrin_direct_metal_contacts(&resolved_3d.ligand_contacts);
    let mut report = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
        seq_id: 0,
        accession: chain.accession.clone(),
        coordinate_frame,
        origin_0based,
        full_seq_len: resolved_3d.full_chain_len.map(usize::from),
        seq_residues: active_residues,
        ensemble: &resolved_3d.ensemble,
        precomputed_3di: Some(&chain.states_3di),
        contact_pairs,
        col_entropies: None,
        atom_to_centroid_col: None,
        is_experimental: chain.source.is_experimental(),
        termini: resolved_3d.termini,
        signal_peptide_override: SignalPeptideOverride::Predicted,
        bound_cofactors: &bound_cofactors,
        raw_cofactor_contacts_0based: &cofactor_contact_positions,
        porphyrin_direct_metal_contacts_0based: &porphyrin_direct_metal_contacts_0based,
        authoritative_disulfide_pairs: &resolved_3d.disulfide_pairs,
        authoritative_interchain_disulfide_positions: &resolved_3d.interchain_disulfide_positions,
        ref_segments,
        ref_segment_target: RefSegmentTarget::PrimaryAccession,
    })?;
    if let Some(spec) = constellation {
        let eval_frame = if ref_segments.is_empty() {
            ConstellationEvalFrame::Linear { origin_0based }
        } else {
            ConstellationEvalFrame::RefSegments {
                ref_segments,
                target: RefSegmentTarget::PrimaryAccession,
            }
        };
        let ranked = if spec.matches_stage1_in_frame(
            active_residues,
            eval_frame,
            &report.polymer_gap_runs,
        ) {
            let reconstructed;
            let atoms: &[pvault_3d::nerf::BackboneResidueAtoms] =
                if chain.precomputed_3d.atoms0.len() == active_residues.len() {
                    &chain.precomputed_3d.atoms0
                } else {
                    reconstructed = resolved_3d
                        .ensemble
                        .state0
                        .reconstruct_full(active_residues)?;
                    &reconstructed
                };
            spec.evaluate_stage2_match_ranked_in_frame(
                active_residues,
                atoms,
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
