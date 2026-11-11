//! Single-Chain Biophysical, Motif, Evolutionary, & 3D Audit Evaluation
//! (`pvault_query::service::audit::chain_eval`).

use super::super::colabfold::{
    ChainClusterHitCsr, hit_raw_accession_source, split_colabfold_template_and_chain,
};
use super::super::discovery::PrecomputedCluster3d;
use super::super::{ConstructRescueReportDto, VaultService};
use super::diagnostics::{ChainDiagnosticsInput, build_single_chain_diagnostics};
use super::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditQuery, ConstructColumnViolationDto,
    ConstructDefectKind, ConstructDiagnosticItemDto, OrthologBackupDto,
};
use super::linkers_orthologs::ChainVaultAnnotations;
use super::projection::AtomConstructProjection;
use super::surface_and_rescue::{
    Chain3dSurfaceAndContacts, PrecomputedChainSpineCore, RescueEval3dContext,
    evaluate_standalone_3d_rescue_without_cluster,
};
use super::variants::{VariantSynthesisContext, synthesize_variant_panel_with_context};
use crate::colabfold::{ParsedFastaChain, SynthesizedMsaBundle};
use crate::reader::search::TransitiveClusterHit;
use crate::reader::{
    CladeConservationProfile, ColumnEpistasisReport, ConstructBatchRankEntry,
    ConstructFitnessSummary, ConstructViolationEvalSpec, EpistasisGatingMode,
    HoistedClusterEpistasisTable, HoistedConstructSuiteRequest, MAX_DMS_WINDOW_COLS,
    VaultViewportExt, WindowedDmsReport, evaluate_construct_domain_violations,
};
#[cfg(test)]
use pvault_core::biophysics::compute_soluble_core_crop;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ChemicalDegradationSiteDto, CleavageMatureProfileDto,
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    InterDomainLinkerAuditDto, IsoelectricBufferAuditDto, ProtectedCoreAnchor, SolubleCoreCropDto,
    TerminalBoundaryCapAuditDto, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop_with_anchors, evaluate_cleavage_and_mature_profile,
    evaluate_isoelectric_buffer_audit, evaluate_terminal_boundary_caps,
    scan_coil_gated_chemical_liabilities_with_3d, signal_peptide_cleavage_pos,
};
use pvault_core::types::{CentroidPos, ClusterId, ConstructDefect, Residue, SeqId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;

struct ChainEvolutionaryAnd3dExtras {
    violations: Vec<ConstructColumnViolationDto>,
    construct_fitness: Option<ConstructFitnessSummary>,
    surface_audit: Option<ChainSurfaceAuditDto>,
    construct_rescue: Option<ConstructRescueReportDto>,
    exposed_3d_mask: Option<Vec<bool>>,
    structured_3d_core_mask: Option<Vec<bool>>,
    hse_up_per_residue: Option<Vec<u8>>,
    clade_neff: Option<f32>,
    clade_profile: Option<CladeConservationProfile>,
    aligned_query_cols: Option<Vec<Option<CentroidPos>>>,
}

impl ChainEvolutionaryAnd3dExtras {
    fn from_surface_only(
        surf_ctx: Chain3dSurfaceAndContacts,
        construct_rescue: Option<ConstructRescueReportDto>,
    ) -> Self {
        Self {
            violations: Vec::new(),
            construct_fitness: None,
            surface_audit: surf_ctx.surface_audit,
            construct_rescue,
            exposed_3d_mask: surf_ctx.exposed_3d_mask,
            structured_3d_core_mask: surf_ctx.structured_3d_core_mask,
            hse_up_per_residue: surf_ctx.hse_up_per_residue,
            clade_neff: None,
            clade_profile: None,
            aligned_query_cols: None,
        }
    }
}

pub(super) struct PrecomputedChainSpine {
    pub(super) matched_motifs: Vec<crate::prosite::MatchedCatalogMotifDto>,
    pub(super) pre_resolved_3d: Option<PrecomputedCluster3d>,
    pub(super) core: PrecomputedChainSpineCore,
    pub(super) quaternary_interface_mask: Vec<bool>,
}

pub(super) struct SingleChainAuditInput<'a> {
    pub(super) idx: usize,
    pub(super) chain: &'a ParsedFastaChain,
    pub(super) cluster_hits: &'a [TransitiveClusterHit],
    pub(super) bundle_opt: Option<&'a SynthesizedMsaBundle>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) forced_cid: Option<ClusterId>,
    pub(super) spine: &'a PrecomputedChainSpine,
}

pub(super) struct PartitionedChainMotifs {
    pub(super) liability_motifs: Vec<String>,
    pub(super) cofactor_hints: Vec<String>,
    pub(super) nglyc_spans: Vec<[u16; 2]>,
}

struct ChainViabilityBuildParts<'a> {
    input: &'a SingleChainAuditInput<'a>,
    bio: &'a BiophysicsSummaryDto,
    annotations: ChainVaultAnnotations,
    neff: f32,
    homolog_count: usize,
    liability_motifs: Vec<String>,
    cofactor_hints: Vec<String>,
    backup_orthologs: Vec<OrthologBackupDto>,
    cleavage_profile: CleavageMatureProfileDto,
    buffer_audit: IsoelectricBufferAuditDto,
    boundary_cap_audit: TerminalBoundaryCapAuditDto,
    soluble_core_crop: SolubleCoreCropDto,
    chemical_liabilities: Vec<ChemicalDegradationSiteDto>,
    inter_domain_linkers: Vec<InterDomainLinkerAuditDto>,
    evo_3d: ChainEvolutionaryAnd3dExtras,
}

pub(super) struct ContextualMotifContext<'a> {
    pub(super) residues: &'a [Residue],
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) has_signal_peptide: bool,
    pub(super) tm_helices: u8,
    pub(super) topology_spans: &'a [TopologySpanDto],
    pub(super) atoms0: Option<&'a [pvault_3d::nerf::BackboneResidueAtoms]>,
    pub(super) states_3di: Option<&'a [pvault_core::types::State3Di]>,
    pub(super) refuted_3d_metal_spans: &'a [(&'static str, [u16; 2])],
    pub(super) verified_3d_hx3h_spans: &'a [[u16; 2]],
}

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn precompute_chain_spines(
        &self,
        parsed_chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
        per_chain_hits: &[Vec<P3dStructuralSearchHitDto>],
        explicit_cid: Option<ClusterId>,
    ) -> Vec<PrecomputedChainSpine> {
        let mut spines = Vec::with_capacity(parsed_chains.len());
        for (idx, chain) in parsed_chains.iter().enumerate() {
            let forced_cid = (idx == 0).then_some(explicit_cid).flatten();
            let target_cid = forced_cid.or_else(|| {
                primary_clusters
                    .hits_for_chain(idx)
                    .first()
                    .map(|h| h.cluster_id)
            });
            let pre_resolved_3d =
                self.resolve_chain_precomputed_3d(&chain.header, &chain.residues, target_cid);
            let states_3di_slice = pre_resolved_3d
                .as_ref()
                .filter(|p3d| p3d.atoms0.len() == chain.residues.len())
                .and_then(|p3d| p3d.resolved_3d.states_3di.as_deref())
                .filter(|s| s.len() == chain.residues.len());
            let matched_motifs =
                crate::prosite::scan_sequence_motifs(&chain.residues, states_3di_slice, false);
            let core = PrecomputedChainSpineCore::build(&chain.residues, pre_resolved_3d.as_ref());
            let mut quaternary_interface_mask = vec![false; chain.residues.len()];
            core.soluble_core_crop
                .mark_canonical_coiled_coil_heptad_mask(
                    &chain.residues,
                    &mut quaternary_interface_mask,
                );
            spines.push(PrecomputedChainSpine {
                matched_motifs,
                pre_resolved_3d,
                core,
                quaternary_interface_mask,
            });
        }
        mark_pairwise_interchain_3d_interfaces(&mut spines);
        self.mark_shared_template_interchain_3d_interfaces(
            parsed_chains,
            per_chain_hits,
            &mut spines,
        );
        spines
    }

    pub(super) fn evaluate_single_chain_audit(
        &self,
        input: &SingleChainAuditInput<'_>,
    ) -> (
        ChainViabilityDto,
        Vec<ConstructDiagnosticItemDto>,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let chain = input.chain;
        let query = input.query;
        let mut bio = BiophysicsSummaryDto::from_residues(&chain.residues);
        let top_hit = input.cluster_hits.first();
        let mut raw_cofactor_hints = Vec::new();
        let annotations = self.resolve_chain_vault_annotations(
            chain,
            top_hit,
            input.forced_cid,
            &mut raw_cofactor_hints,
        );
        let target_cid = input
            .forced_cid
            .or_else(|| annotations.cluster_id.and_then(ClusterId::new));
        let spine = input.spine;
        let (mut evo_3d, hoisted_tuple) =
            self.evaluate_chain_evolutionary_and_3d(chain, target_cid, query, spine);
        let (homolog_count, neff) = self.compute_chain_homolog_count_and_neff(
            input.cluster_hits,
            input.bundle_opt,
            target_cid,
            evo_3d.clade_neff,
            query.candidate_seqs,
        );
        let (soluble_core_crop, has_clade_cys_cluster) = self
            .refine_chain_crop_and_tm_with_clade_and_homologs(
                &chain.residues,
                query.intent,
                top_hit,
                spine,
                &mut bio,
                &mut evo_3d,
            );
        let (cleavage_profile, buffer_audit, boundary_cap_audit) =
            evaluate_mature_buffer_and_boundary_caps_with_crop(
                &chain.residues,
                query.intent,
                evo_3d
                    .surface_audit
                    .as_ref()
                    .and_then(|s| s.isoelectric_point_3d),
                &soluble_core_crop,
            );
        bio.longest_idr = soluble_core_crop.max_idr_span_len_q();

        let mut motifs = partition_spine_chain_motifs(
            spine,
            &chain.residues,
            query.intent,
            bio.has_signal_peptide,
            bio.tm_helices,
            &soluble_core_crop.topology_spans,
        );
        merge_extra_cofactor_hints(
            &mut motifs.cofactor_hints,
            raw_cofactor_hints,
            evo_3d.surface_audit.as_ref(),
            has_clade_cys_cluster,
        );
        let chemical_liabilities = scan_coil_gated_chemical_liabilities_with_3d(
            &chain.residues,
            evo_3d.exposed_3d_mask.as_deref(),
            evo_3d.structured_3d_core_mask.as_deref(),
            evo_3d.hse_up_per_residue.as_deref(),
        );
        let backup_orthologs = top_hit
            .map(|h| self.collect_cluster_backup_orthologs(h, &chain.residues))
            .unwrap_or_default();
        let inter_domain_linkers = self.evaluate_chain_inter_domain_linkers(
            chain,
            annotations.matched_seq_id,
            annotations.matched_accession.as_deref(),
            spine.pre_resolved_3d.as_ref(),
        );
        let (chain_dto, chain_diags) = assemble_and_finalize_chain_viability(
            ChainViabilityBuildParts {
                input,
                bio: &bio,
                annotations,
                neff,
                homolog_count,
                liability_motifs: std::mem::take(&mut motifs.liability_motifs),
                cofactor_hints: std::mem::take(&mut motifs.cofactor_hints),
                backup_orthologs,
                cleavage_profile,
                buffer_audit,
                boundary_cap_audit,
                soluble_core_crop,
                chemical_liabilities,
                inter_domain_linkers,
                evo_3d,
            },
            &motifs.nglyc_spans,
        );
        (chain_dto, chain_diags, hoisted_tuple)
    }

    fn evaluate_chain_evolutionary_and_3d(
        &self,
        chain: &ParsedFastaChain,
        target_cid: Option<ClusterId>,
        query: &ConstructAuditQuery<'_>,
        spine: &PrecomputedChainSpine,
    ) -> (
        ChainEvolutionaryAnd3dExtras,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let pre_resolved_3d = spine.pre_resolved_3d.as_ref();
        let quaternary_interface_mask = &spine.quaternary_interface_mask;
        let surf_ctx = Self::compute_chain_3d_surface_and_contacts_with_spine(
            pre_resolved_3d,
            &chain.residues,
            query.intent,
            &spine.core,
            quaternary_interface_mask,
        );
        let Some(cid) = target_cid else {
            return (
                build_surface_only_evo_3d(
                    &chain.residues,
                    pre_resolved_3d,
                    surf_ctx,
                    quaternary_interface_mask,
                    query.include_rescue,
                ),
                None,
            );
        };

        let max_active_cols = query.max_active_cols.clamp(2, 64);
        let top_k = query.top_k.clamp(1, 32);
        let Ok((clade_profile, hoisted)) = self
            .build_hoisted_epistasis_table_with_clade_and_given_3d(
                cid,
                query.candidate_seqs,
                max_active_cols,
                top_k,
                pre_resolved_3d,
            )
        else {
            return (
                build_surface_only_evo_3d(
                    &chain.residues,
                    pre_resolved_3d,
                    surf_ctx,
                    quaternary_interface_mask,
                    query.include_rescue,
                ),
                None,
            );
        };

        let construct_fitness = hoisted.evaluate_construct_residues(&chain.residues);
        let is_exact_vault_member =
            self.reader
                .is_exact_cluster_member(cid, &hoisted.centroid_residues, &chain.residues);
        let has_explicit_reference_parent = query.cluster_selector.is_some()
            || query.batch_construct_seqs.is_some()
            || query.dms_span_1idx.is_some();
        let (violations, aligned_query_cols) = Self::collect_chain_column_violations(
            &hoisted.centroid_residues,
            &chain.residues,
            &clade_profile,
            &surf_ctx.contact_positions,
            is_exact_vault_member,
            has_explicit_reference_parent,
        );
        let construct_rescue = query.include_rescue.then(|| {
            Self::evaluate_construct_rescue_report_with_3d(
                &chain.residues,
                &clade_profile,
                &hoisted,
                &RescueEval3dContext {
                    precomputed_3d: pre_resolved_3d,
                    cached_active_hse: surf_ctx.cached_active_hse.as_deref(),
                    projection: surf_ctx.projection.as_ref(),
                    quaternary_interface_mask: Some(quaternary_interface_mask),
                    construct_topology_exclude_mask: Some(&surf_ctx.construct_topo_mask),
                    atom_topology_exclude_mask: Some(&surf_ctx.atom_topo_mask),
                    metal_coordinated_construct_positions: surf_ctx
                        .surface_audit
                        .as_ref()
                        .map(|s| s.metal_coordinated_residues.as_slice()),
                    intent: query.intent,
                },
                (8, 4),
            )
        });
        let gating = hoisted.gating_mode;
        let ep_rep = hoisted.epistasis_report.clone();
        let clade_neff = Some(clade_profile.neff);
        (
            ChainEvolutionaryAnd3dExtras {
                violations,
                construct_fitness: Some(construct_fitness),
                surface_audit: surf_ctx.surface_audit,
                construct_rescue,
                exposed_3d_mask: surf_ctx.exposed_3d_mask,
                structured_3d_core_mask: surf_ctx.structured_3d_core_mask,
                hse_up_per_residue: surf_ctx.hse_up_per_residue,
                clade_neff,
                clade_profile: Some(clade_profile),
                aligned_query_cols,
            },
            Some((gating, ep_rep, hoisted)),
        )
    }

    fn collect_chain_column_violations(
        centroid_res: &[Residue],
        construct_res: &[Residue],
        clade_profile: &CladeConservationProfile,
        contact_positions: &[u16],
        is_exact_vault_member: bool,
        has_explicit_reference_parent: bool,
    ) -> (
        Vec<ConstructColumnViolationDto>,
        Option<Vec<Option<CentroidPos>>>,
    ) {
        let Some(eval) = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
            query: construct_res,
            centroid: centroid_res,
            clade_profile: Some(clade_profile),
            contact_positions,
            is_exact_vault_member,
            has_explicit_reference_parent,
        }) else {
            return (Vec::new(), None);
        };
        let dtos = eval
            .violations
            .into_iter()
            .take(16)
            .map(|v| {
                let (defect_kind, query_pos_1based, actual_residue) = match v.defect {
                    ConstructDefect::Deleted { junction_query_pos } => (
                        ConstructDefectKind::Deleted,
                        (junction_query_pos.0 != u16::MAX)
                            .then(|| junction_query_pos.0.saturating_add(1)),
                        None,
                    ),
                    ConstructDefect::Substituted { query_pos, actual } => (
                        ConstructDefectKind::Substituted,
                        Some(query_pos.0.saturating_add(1)),
                        Some(char::from(actual.to_ascii_upper()).to_string()),
                    ),
                };
                ConstructColumnViolationDto {
                    centroid_col: v.centroid_col.0,
                    centroid_col_1based: v.centroid_col.0.saturating_add(1),
                    conserved_residue: char::from(v.conserved_residue.to_ascii_upper()).to_string(),
                    shannon_entropy_bits: v.shannon_entropy_bits,
                    clade_occupancy: v.clade_occupancy,
                    in_cofactor_contact: contact_positions.contains(&v.centroid_col.0),
                    defect_kind,
                    query_pos_1based,
                    actual_residue,
                    severity_tier: v.severity_tier,
                }
            })
            .collect();
        (dtos, Some(eval.query_to_centroid_col))
    }

    pub(super) fn evaluate_optional_batch_and_dms(
        base_residues: Option<&[Residue]>,
        hoisted: Option<&HoistedClusterEpistasisTable>,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<(
        Option<Vec<ConstructBatchRankEntry>>,
        Option<WindowedDmsReport>,
    )> {
        if query.batch_construct_seqs.is_none() && query.dms_span_1idx.is_none() {
            return Ok((None, None));
        }
        let Some(h_table) = hoisted.filter(|h| h.sampled_rows > 0) else {
            anyhow::bail!(
                "No homologous cluster or non-empty candidate clade available for batch/DMS construct evaluation"
            );
        };
        let dms_top_k = query
            .dms_top_k
            .unwrap_or(query.top_k)
            .clamp(1, usize::from(MAX_DMS_WINDOW_COLS) * 19);
        let suite = h_table.evaluate_suite(&HoistedConstructSuiteRequest {
            base_residues,
            include_single_fitness: false,
            batch_construct_seqs: query.batch_construct_seqs,
            dms_span_1idx: query.dms_span_1idx,
            dms_top_k,
        })?;
        Ok((suite.batch_leaderboard, suite.dms_window))
    }

    fn mark_shared_template_interchain_3d_interfaces(
        &self,
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &[Vec<P3dStructuralSearchHitDto>],
        spines: &mut [PrecomputedChainSpine],
    ) {
        if parsed_chains.len() < 2 || per_chain_hits.len() < 2 {
            return;
        }
        let mut by_stem: std::collections::BTreeMap<
            String,
            Vec<(usize, String, pvault_core::types::P3dChainId)>,
        > = std::collections::BTreeMap::new();
        for (c_idx, hits) in per_chain_hits.iter().enumerate().take(parsed_chains.len()) {
            for hit in hits.iter().take(6) {
                let (stem, pdb_chain) =
                    split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
                if stem.len() != 4 {
                    continue;
                }
                let list = by_stem.entry(stem).or_default();
                if !list.iter().any(|(ci, _, _)| *ci == c_idx)
                    && let Some(p3d_cid) = pvault_core::types::P3dChainId::new(hit.chain_id)
                {
                    list.push((c_idx, pdb_chain, p3d_cid));
                }
            }
        }
        let mut applied_stems = 0usize;
        for entries in by_stem.values() {
            if entries.len() < 2 {
                continue;
            }
            let has_distinct = entries.iter().any(|(_, c, _)| c != &entries[0].1);
            if !has_distinct {
                continue;
            }
            self.apply_shared_template_stem_interfaces(parsed_chains, entries, spines);
            applied_stems += 1;
            if applied_stems >= 2 {
                break;
            }
        }
    }

    fn apply_shared_template_stem_interfaces(
        &self,
        parsed_chains: &[ParsedFastaChain],
        entries: &[(usize, String, pvault_core::types::P3dChainId)],
        spines: &mut [PrecomputedChainSpine],
    ) {
        let mut loaded: Vec<(usize, &str, PrecomputedCluster3d, AtomConstructProjection)> =
            Vec::with_capacity(entries.len());
        for (c_idx, pdb_chain, p3d_cid) in entries {
            if let Some(p3d_ctx) = self.load_p3d_chain_as_precomputed(*p3d_cid) {
                let proj =
                    AtomConstructProjection::build(&p3d_ctx, &parsed_chains[*c_idx].residues);
                loaded.push((*c_idx, pdb_chain.as_str(), p3d_ctx, proj));
            }
        }
        for a in 0..loaded.len() {
            for b in (a + 1)..loaded.len() {
                let (ci, chain_i, ref p3d_i, ref proj_i) = loaded[a];
                let (cj, chain_j, ref p3d_j, ref proj_j) = loaded[b];
                if ci == cj || chain_i == chain_j || ci >= spines.len() || cj >= spines.len() {
                    continue;
                }
                let mut atom_mask_i = vec![false; p3d_i.atoms0.len()];
                let mut atom_mask_j = vec![false; p3d_j.atoms0.len()];
                pvault_3d::mark_interchain_3d_interface_pair(
                    &p3d_i.atoms0,
                    &mut atom_mask_i,
                    &p3d_j.atoms0,
                    &mut atom_mask_j,
                );
                proj_i.project_atom_mask_to_construct(
                    &atom_mask_i,
                    &mut spines[ci].quaternary_interface_mask,
                );
                proj_j.project_atom_mask_to_construct(
                    &atom_mask_j,
                    &mut spines[cj].quaternary_interface_mask,
                );
            }
        }
    }

    fn refine_chain_crop_and_tm_with_clade_and_homologs(
        &self,
        residues: &[Residue],
        intent: ConstructCompartmentIntent,
        top_hit: Option<&TransitiveClusterHit>,
        spine: &PrecomputedChainSpine,
        bio: &mut BiophysicsSummaryDto,
        evo_3d: &mut ChainEvolutionaryAnd3dExtras,
    ) -> (SolubleCoreCropDto, bool) {
        let mut crop = spine.core.soluble_core_crop.clone();
        let clade_cys_positions = detect_clade_conserved_cys_cluster(
            residues,
            intent,
            bio.has_signal_peptide,
            evo_3d.clade_profile.as_ref(),
            evo_3d.aligned_query_cols.as_deref(),
            evo_3d.surface_audit.as_ref(),
        );
        let has_clade_cys = !clade_cys_positions.is_empty();
        if let (Some(&first_c), Some(&last_c)) =
            (clade_cys_positions.first(), clade_cys_positions.last())
        {
            let seq_len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX);
            let mut anchors: Vec<ProtectedCoreAnchor> =
                pvault_core::prosite::extract_curated_structural_metal_clusters(residues)
                    .iter()
                    .map(|s| {
                        ProtectedCoreAnchor::metal_cluster(s.start_pos, s.end_pos, seq_len_u16)
                    })
                    .collect();
            anchors.push(ProtectedCoreAnchor::metal_cluster(
                first_c,
                last_c,
                seq_len_u16,
            ));
            crop = compute_soluble_core_crop_with_anchors(residues, &anchors);
            if let Some(ref mut surf) = evo_3d.surface_audit {
                promote_conserved_cys_to_metal_coordinated(surf, &clade_cys_positions);
            }
        }

        let tm_spans: Vec<[u16; 2]> = crop
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .map(|s| [s.start_pos, s.end_pos])
            .collect();
        bio.tm_helices = u8::try_from(tm_spans.len()).unwrap_or(u8::MAX);
        if tm_spans.len() == 1
            && !bio.has_signal_peptide
            && bio.max_hydro_19 < 2.20
            && self.is_single_internal_tm_refuted(residues, tm_spans[0], top_hit, spine)
        {
            strip_refuted_tm_from_soluble_crop(residues.len(), &mut crop);
            bio.tm_helices = 0;
        }
        (crop, has_clade_cys)
    }

    fn is_single_internal_tm_refuted(
        &self,
        residues: &[Residue],
        tm_span_1based: [u16; 2],
        top_hit: Option<&TransitiveClusterHit>,
        spine: &PrecomputedChainSpine,
    ) -> bool {
        let [tm_s, tm_e] = tm_span_1based;
        if tm_s <= 35 || usize::from(tm_e).saturating_add(15) >= residues.len() {
            return false;
        }
        if is_tm_span_buried_in_globular_3d(tm_span_1based, spine) {
            return true;
        }
        let Some(hit) = top_hit.filter(|h| h.pct_id_aligned >= 35 && h.cov_query >= 70) else {
            return false;
        };
        let range = self
            .reader
            .index_view()
            .cluster_seq_id_range(hit.cluster_id);
        let mut cluster_cache = None;
        let mut scratch = Vec::new();
        let mut decoded = 0usize;
        let mut zero_tm = 0usize;
        for raw_sid in range.take(24) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if self
                .reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                .is_err()
                || scratch == residues
            {
                continue;
            }
            decoded += 1;
            if BiophysicsSummaryDto::from_residues(&scratch).tm_helices == 0 {
                zero_tm += 1;
            }
            if decoded >= 8 {
                break;
            }
        }
        decoded >= 3 && zero_tm * 4 >= decoded * 3
    }
}

fn detect_clade_conserved_cys_cluster(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    has_signal_peptide: bool,
    clade_profile: Option<&CladeConservationProfile>,
    aligned_query_cols: Option<&[Option<CentroidPos>]>,
    surface_audit: Option<&ChainSurfaceAuditDto>,
) -> Vec<u16> {
    if intent == ConstructCompartmentIntent::Secreted
        || has_signal_peptide
        || surface_audit.is_some_and(|s| {
            s.disulfide_pairs
                .iter()
                .any(|p| p.res_j_1based.abs_diff(p.res_i_1based) >= 7)
        })
    {
        return Vec::new();
    }
    let (Some(prof), Some(cols)) = (clade_profile, aligned_query_cols) else {
        return Vec::new();
    };
    let mut conserved_cys: Vec<u16> = Vec::new();
    for (idx0, &res) in residues.iter().enumerate() {
        if res != Residue::C {
            continue;
        }
        let Some(Some(c_pos)) = cols.get(idx0) else {
            continue;
        };
        let Some(st) = prof.columns.get(usize::from(c_pos.0)) else {
            continue;
        };
        if st.non_gap_count >= 5
            && st.aa_frequencies[Residue::C.as_usize()] >= 0.70
            && let Ok(pos_1b) = u16::try_from(idx0 + 1)
        {
            conserved_cys.push(pos_1b);
        }
    }
    if conserved_cys.len() < 3 {
        return Vec::new();
    }
    let mut in_cluster = vec![false; conserved_cys.len()];
    for i in 0..conserved_cys.len() {
        let mut j = i;
        while j + 1 < conserved_cys.len() && conserved_cys[j + 1] - conserved_cys[i] <= 45 {
            j += 1;
        }
        if j - i + 1 >= 3 {
            in_cluster[i..=j].fill(true);
        }
    }
    conserved_cys
        .into_iter()
        .zip(in_cluster)
        .filter_map(|(pos, keep)| keep.then_some(pos))
        .collect()
}

fn insert_metal_cys_position(surf: &mut ChainSurfaceAuditDto, pos: u16) {
    if surf.metal_coordinated_residues.binary_search(&pos).is_err() {
        surf.metal_coordinated_residues.push(pos);
        surf.metal_coordinated_residues.sort_unstable();
        surf.metal_coordinated_cysteines_count =
            surf.metal_coordinated_cysteines_count.saturating_add(1);
    }
    if let Some(rm_idx) = surf
        .exposed_free_cysteines
        .iter()
        .position(|c| c.residue_1based == pos)
    {
        surf.exposed_free_cysteines.remove(rm_idx);
        surf.exposed_free_cysteines_total_count =
            surf.exposed_free_cysteines_total_count.saturating_sub(1);
    }
}

#[cfg_attr(not(test), inline)]
pub(super) fn promote_conserved_cys_to_metal_coordinated(
    surf: &mut ChainSurfaceAuditDto,
    positions_1based: &[u16],
) {
    let mut extra_knuckle_cys = Vec::new();
    surf.disulfide_pairs.retain(|p| {
        let is_local_conserved_knuckle = p.res_j_1based.abs_diff(p.res_i_1based) <= 6
            && (positions_1based.contains(&p.res_i_1based)
                || positions_1based.contains(&p.res_j_1based));
        if is_local_conserved_knuckle {
            extra_knuckle_cys.push(p.res_i_1based);
            extra_knuckle_cys.push(p.res_j_1based);
            false
        } else {
            true
        }
    });
    for &pos in positions_1based.iter().chain(extra_knuckle_cys.iter()) {
        insert_metal_cys_position(surf, pos);
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "19-aa TM span atom count fits exactly in f32 mantissa"
)]
fn is_tm_span_buried_in_globular_3d(
    tm_span_1based: [u16; 2],
    spine: &PrecomputedChainSpine,
) -> bool {
    let (Some(p3d), Some(proj)) = (
        spine.pre_resolved_3d.as_ref(),
        spine.core.projection.as_ref(),
    ) else {
        return false;
    };
    let atoms = &p3d.atoms0;
    if atoms.len() < 40 {
        return false;
    }
    let [tm_s, tm_e] = tm_span_1based;
    let span_len = usize::from(tm_e.saturating_sub(tm_s)) + 1;
    let mut mapped_atoms = Vec::with_capacity(span_len);
    for pos_1b in tm_s..=tm_e {
        if let Some(a_idx) = proj
            .construct_to_atom
            .get(usize::from(pos_1b.saturating_sub(1)))
            .copied()
            .flatten()
            && a_idx < atoms.len()
        {
            mapped_atoms.push(a_idx);
        }
    }
    if mapped_atoms.len() * 10 < span_len * 7 {
        return false;
    }
    let mut total_neighbors = 0usize;
    for &a_i in &mapped_atoms {
        let ca_i = atoms[a_i].ca;
        for (a_j, atom_j) in atoms.iter().enumerate() {
            if a_i.abs_diff(a_j) <= 2 {
                continue;
            }
            let dx = atom_j.ca[0] - ca_i[0];
            let dy = atom_j.ca[1] - ca_i[1];
            let dz = atom_j.ca[2] - ca_i[2];
            if dx * dx + dy * dy + dz * dz <= 100.0 {
                total_neighbors += 1;
            }
        }
    }
    (total_neighbors as f32) / (mapped_atoms.len() as f32) >= 14.0
}

fn strip_refuted_tm_from_soluble_crop(seq_len: usize, crop: &mut SolubleCoreCropDto) {
    crop.topology_spans
        .retain(|s| s.kind != TopologySpanKind::TransmembraneHelix);
    let end_u16 = u16::try_from(seq_len).unwrap_or(u16::MAX).max(1);
    let mut start = 1u16;
    let mut end = end_u16;
    for sp in &crop.topology_spans {
        if sp.kind == TopologySpanKind::SignalPeptide && sp.start_pos == 1 {
            start = start.max(sp.end_pos.saturating_add(1).min(end_u16));
        }
    }
    for sp in &crop.topology_spans {
        if sp.kind == TopologySpanKind::LowComplexityIdr {
            let len = sp.end_pos.saturating_sub(sp.start_pos) + 1;
            if len >= 25 && sp.start_pos <= start {
                start = sp.end_pos.saturating_add(1).min(end_u16);
            } else if len >= 25 && sp.end_pos >= end && sp.start_pos > start {
                end = sp.start_pos.saturating_sub(1).max(start);
            }
        }
    }
    crop.recommended_start_pos = start;
    crop.recommended_end_pos = end;
    crop.trimmed_n_term_residues = start.saturating_sub(1);
    crop.trimmed_c_term_residues = end_u16.saturating_sub(end);
    crop.crop_applied = start > 1 || end < end_u16;
}

fn mark_pairwise_interchain_3d_interfaces(spines: &mut [PrecomputedChainSpine]) {
    for i in 0..spines.len() {
        for j in (i + 1)..spines.len() {
            let (left, right) = spines.split_at_mut(j);
            let sp_i = &mut left[i];
            let sp_j = &mut right[0];
            let (Some(p3d_i), Some(p3d_j), Some(proj_i), Some(proj_j)) = (
                sp_i.pre_resolved_3d.as_ref(),
                sp_j.pre_resolved_3d.as_ref(),
                sp_i.core.projection.as_ref(),
                sp_j.core.projection.as_ref(),
            ) else {
                continue;
            };
            let (Some((stem_i, chain_i)), Some((stem_j, chain_j))) = (
                p3d_i.pdb_entry_and_chain_id(),
                p3d_j.pdb_entry_and_chain_id(),
            ) else {
                continue;
            };
            if stem_i != stem_j || chain_i == chain_j {
                continue;
            }
            if proj_i.is_identity && proj_j.is_identity {
                pvault_3d::mark_interchain_3d_interface_pair(
                    &p3d_i.atoms0,
                    &mut sp_i.quaternary_interface_mask,
                    &p3d_j.atoms0,
                    &mut sp_j.quaternary_interface_mask,
                );
            } else {
                let mut atom_mask_i = vec![false; p3d_i.atoms0.len()];
                let mut atom_mask_j = vec![false; p3d_j.atoms0.len()];
                pvault_3d::mark_interchain_3d_interface_pair(
                    &p3d_i.atoms0,
                    &mut atom_mask_i,
                    &p3d_j.atoms0,
                    &mut atom_mask_j,
                );
                proj_i.project_atom_mask_to_construct(
                    &atom_mask_i,
                    &mut sp_i.quaternary_interface_mask,
                );
                proj_j.project_atom_mask_to_construct(
                    &atom_mask_j,
                    &mut sp_j.quaternary_interface_mask,
                );
            }
        }
    }
}

fn merge_extra_cofactor_hints(
    cofactor_hints: &mut Vec<String>,
    raw_cofactor_hints: Vec<String>,
    surface_audit: Option<&ChainSurfaceAuditDto>,
    has_clade_cys_cluster: bool,
) {
    for hint in raw_cofactor_hints {
        if !cofactor_hints.contains(&hint) {
            cofactor_hints.push(hint);
        }
    }
    let has_specific_metal_or_fes = cofactor_hints.iter().any(|h| {
        let l = h.to_ascii_lowercase();
        l.contains("fe") || l.contains("zn") || l.contains("zinc") || l.contains("iron")
    });
    if has_clade_cys_cluster && !has_specific_metal_or_fes {
        let cys_hint = "Fe-S / Zn2+ conserved Cys cluster".to_owned();
        if !cofactor_hints.contains(&cys_hint) {
            cofactor_hints.push(cys_hint);
        }
    } else if surface_audit.is_some_and(|s| s.metal_coordinated_cysteines_count > 0)
        && !has_specific_metal_or_fes
    {
        let zn_hint = "Zn2+ / structural metal".to_owned();
        if !cofactor_hints.contains(&zn_hint) {
            cofactor_hints.push(zn_hint);
        }
    }
}

fn assemble_and_finalize_chain_viability(
    parts: ChainViabilityBuildParts<'_>,
    nglyc_spans: &[[u16; 2]],
) -> (ChainViabilityDto, Vec<ConstructDiagnosticItemDto>) {
    let input = parts.input;
    let chain = input.chain;
    let bio = parts.bio;
    let annotations = parts.annotations;
    let evo_3d = parts.evo_3d;
    let fallback_cid = u16::try_from(input.idx + 1).unwrap_or(1);
    let mut dto = ChainViabilityDto {
        chain_index: input.idx,
        chain_id: u32::from(chain.chain_id.max(fallback_cid)),
        header: chain.header.clone(),
        seq_len: chain.residues.len(),
        matched_accession: annotations.matched_accession,
        matched_seq_id: annotations.matched_seq_id,
        cluster_id: annotations.cluster_id,
        family_name: annotations.family_name,
        neff: parts.neff,
        homolog_count: parts.homolog_count,
        has_signal_peptide: bio.has_signal_peptide,
        signal_peptide_cleavage_pos: signal_peptide_cleavage_pos(&chain.residues),
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: bio.longest_idr,
        max_hydro_19: bio.max_hydro_19,
        gravy: bio.gravy,
        cys_count: bio.cys_count,
        aliphatic_index: bio.aliphatic_index,
        net_charge_ph74: bio.net_charge_ph74,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: parts.liability_motifs,
        compartment_hints: annotations.compartment_hints,
        cofactor_hints: parts.cofactor_hints,
        backup_orthologs: parts.backup_orthologs,
        cleavage_profile: parts.cleavage_profile,
        buffer_audit: parts.buffer_audit,
        chemical_liabilities: parts.chemical_liabilities,
        boundary_cap_audit: parts.boundary_cap_audit,
        soluble_core_crop: parts.soluble_core_crop,
        inter_domain_linkers: parts.inter_domain_linkers,
        recommended_variants: Vec::new(),
        violations: evo_3d.violations,
        construct_fitness: evo_3d.construct_fitness,
        surface_audit: evo_3d.surface_audit,
        construct_rescue: evo_3d.construct_rescue,
    };
    let diags = attach_variants_and_finalize_diagnostics(
        &mut dto,
        &chain.residues,
        input.query,
        evo_3d.clade_profile.as_ref(),
        evo_3d.aligned_query_cols.as_deref(),
        nglyc_spans,
        input.spine,
    );
    (dto, diags)
}

#[cfg(test)]
pub(super) fn scan_and_partition_chain_motifs(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    has_signal_peptide: bool,
    tm_helices: u8,
    topology_spans: &[TopologySpanDto],
    pre_resolved_3d: Option<&PrecomputedCluster3d>,
) -> PartitionedChainMotifs {
    let aligned_3d = pre_resolved_3d.filter(|p3d| p3d.atoms0.len() == residues.len());
    let states_3di_slice = aligned_3d
        .and_then(|p3d| p3d.resolved_3d.states_3di.as_deref())
        .filter(|s| s.len() == residues.len());
    let atoms0_slice = aligned_3d.map(|p3d| p3d.atoms0.as_slice());
    let matched_motifs = crate::prosite::scan_sequence_motifs(residues, states_3di_slice, false);
    let spine_core = PrecomputedChainSpineCore::build(residues, pre_resolved_3d);
    let ctx = ContextualMotifContext {
        residues,
        intent,
        has_signal_peptide,
        tm_helices,
        topology_spans,
        atoms0: atoms0_slice,
        states_3di: states_3di_slice,
        refuted_3d_metal_spans: &spine_core.refuted_3d_metal_spans,
        verified_3d_hx3h_spans: &spine_core.verified_3d_hx3h_spans,
    };
    let mut out = partition_chain_motifs(&matched_motifs, &ctx);
    if let Some(p3d) = pre_resolved_3d {
        for cf in &p3d.resolved_3d.bound_cofactors {
            let cf_str = cf.as_str().to_owned();
            if !out.cofactor_hints.contains(&cf_str) {
                out.cofactor_hints.push(cf_str);
            }
        }
    }
    out
}

fn partition_spine_chain_motifs(
    spine: &PrecomputedChainSpine,
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    has_signal_peptide: bool,
    tm_helices: u8,
    topology_spans: &[TopologySpanDto],
) -> PartitionedChainMotifs {
    let pre_resolved_3d = spine.pre_resolved_3d.as_ref();
    let aligned_3d = pre_resolved_3d.filter(|p3d| p3d.atoms0.len() == residues.len());
    let states_3di_slice = aligned_3d
        .and_then(|p3d| p3d.resolved_3d.states_3di.as_deref())
        .filter(|s| s.len() == residues.len());
    let atoms0_slice = aligned_3d.map(|p3d| p3d.atoms0.as_slice());
    let ctx = ContextualMotifContext {
        residues,
        intent,
        has_signal_peptide,
        tm_helices,
        topology_spans,
        atoms0: atoms0_slice,
        states_3di: states_3di_slice,
        refuted_3d_metal_spans: &spine.core.refuted_3d_metal_spans,
        verified_3d_hx3h_spans: &spine.core.verified_3d_hx3h_spans,
    };
    let mut out = partition_chain_motifs(&spine.matched_motifs, &ctx);
    if let Some(p3d) = pre_resolved_3d {
        for cf in &p3d.resolved_3d.bound_cofactors {
            let cf_str = cf.as_str().to_owned();
            if !out.cofactor_hints.contains(&cf_str) {
                out.cofactor_hints.push(cf_str);
            }
        }
    }
    out
}

#[inline]
fn is_multi_knuckle_structural_metal_motif_id(id: &str) -> bool {
    matches!(
        id,
        "gata_zinc_finger"
            | "zinc_finger_c2h2"
            | "ring_finger_c3hc4"
            | "phd_zinc_finger"
            | "nuclear_receptor_c4"
            | "fe2s2_ferredoxin"
            | "fe4s4_ferredoxin"
            | "rieske_2fe2s"
            | "rubredoxin_fe_c4"
            | "radical_sam_cxxxcyyc"
    )
}

#[inline]
fn is_nucleotide_ploop_motif(m: &crate::prosite::MatchedCatalogMotifDto) -> bool {
    let id = m.id.as_str();
    let handle = m.handle.as_str();
    id.contains("walker_a")
        || id.contains("kinase_gly")
        || id.contains("protein_kinase_atp")
        || id.contains("p_loop")
        || id.contains("rossmann")
        || handle.contains("walker_a")
        || handle.contains("kinase_gly")
        || handle.contains("protein_kinase_atp")
        || handle.contains("rossmann")
        || matches!(m.secondary_id.as_deref(), Some("PS00017" | "PS00107"))
}

fn scan_unconditional_nglyc_spans(
    residues: &[Residue],
    topology_spans: &[TopologySpanDto],
) -> Vec<[u16; 2]> {
    let mut spans = Vec::new();
    for (i, w) in residues.windows(4).enumerate() {
        if w[0] == Residue::N
            && w[1] != Residue::P
            && matches!(w[2], Residue::S | Residue::T)
            && w[3] != Residue::P
        {
            let Ok(start_1based) = u16::try_from(i + 1) else {
                continue;
            };
            let end_1based = start_1based.saturating_add(3);
            let in_sp_or_tm = topology_spans.iter().any(|sp| {
                matches!(
                    sp.kind,
                    TopologySpanKind::SignalPeptide | TopologySpanKind::TransmembraneHelix
                ) && sp.start_pos <= end_1based
                    && sp.end_pos >= start_1based
            });
            if !in_sp_or_tm {
                spans.push([start_1based, end_1based]);
            }
        }
    }
    spans
}

pub(super) fn partition_chain_motifs(
    matched_motifs: &[crate::prosite::MatchedCatalogMotifDto],
    ctx: &ContextualMotifContext<'_>,
) -> PartitionedChainMotifs {
    let _ = ctx.states_3di;
    let mut liability_motifs = Vec::new();
    let mut cofactor_hints = Vec::new();
    let nglyc_spans = scan_unconditional_nglyc_spans(ctx.residues, ctx.topology_spans);
    let mut ploop_spans: Vec<[u16; 2]> = Vec::new();

    for m in matched_motifs {
        if is_nucleotide_ploop_motif(m) {
            for sp in &m.spans {
                ploop_spans.push([sp.start_pos, sp.end_pos]);
            }
        }
        if matches!(
            m.category,
            crate::prosite::MotifCategory::ConstructLiability
                | crate::prosite::MotifCategory::ProteaseCleavage
        ) {
            if ctx.intent == ConstructCompartmentIntent::Cytosolic
                && matches!(m.id.as_str(), "furin_dibasic" | "dibasic_kr")
            {
                continue;
            }
            let span_suffix = m
                .spans
                .first()
                .map(|sp| format!(" [{}..={}]", sp.start_pos, sp.end_pos))
                .unwrap_or_default();
            let handle_tag = m.handle.strip_prefix('@').unwrap_or(m.handle.as_str());
            liability_motifs.push(format!("@{handle_tag} ({}{span_suffix})", m.name));
        } else if matches!(m.category, crate::prosite::MotifCategory::CofactorMetal) {
            if m.id == "his_metal_hx3h" || m.handle == "@his_metal_hx3h" {
                if !m.spans.iter().any(|sp| {
                    ctx.verified_3d_hx3h_spans
                        .contains(&[sp.start_pos, sp.end_pos])
                }) {
                    continue;
                }
            } else if is_multi_knuckle_structural_metal_motif_id(&m.id)
                && !m.spans.is_empty()
                && m.spans.iter().all(|sp| {
                    ctx.refuted_3d_metal_spans
                        .contains(&(m.id.as_str(), [sp.start_pos, sp.end_pos]))
                })
            {
                continue;
            }
            if !cofactor_hints.contains(&m.name) {
                cofactor_hints.push(m.name.clone());
            }
        }
    }

    for span in pvault_core::prosite::extract_curated_structural_metal_clusters(ctx.residues) {
        if span.motif_id == "nifq_mofes"
            && !ctx
                .refuted_3d_metal_spans
                .contains(&("nifq_mofes", [span.start_pos, span.end_pos]))
        {
            let nifq_label = "NifQ [Mo-3Fe-4S] Cofactor Cluster".to_owned();
            if !cofactor_hints.contains(&nifq_label) {
                cofactor_hints.push(nifq_label);
            }
        }
    }

    append_sea_autoproteolysis_if_eligible(ctx, &ploop_spans, &mut liability_motifs);
    PartitionedChainMotifs {
        liability_motifs,
        cofactor_hints,
        nglyc_spans,
    }
}

fn append_sea_autoproteolysis_if_eligible(
    ctx: &ContextualMotifContext<'_>,
    ploop_spans: &[[u16; 2]],
    liability_motifs: &mut Vec<String>,
) {
    let sea_compartment_eligible = ctx.intent == ConstructCompartmentIntent::Secreted
        || ctx.has_signal_peptide
        || ctx.tm_helices > 0;
    if !sea_compartment_eligible {
        return;
    }
    for (i, w) in ctx.residues.windows(5).enumerate() {
        let is_canonical_sea = w[0] == Residue::G
            && w[1] == Residue::S
            && matches!(w[2], Residue::I | Residue::V | Residue::L)
            && matches!(w[3], Residue::I | Residue::V | Residue::L)
            && matches!(w[4], Residue::I | Residue::V | Residue::L | Residue::A);
        if !is_canonical_sea {
            continue;
        }
        let start_1based = u16::try_from(i + 1).unwrap_or(u16::MAX);
        let end_1based = start_1based.saturating_add(4);
        let overlaps_ploop = ploop_spans
            .iter()
            .any(|&[ps, pe]| ps <= end_1based && pe >= start_1based);
        let helical_cleavage_site = ctx
            .atoms0
            .is_some_and(|atoms| pvault_3d::is_residue_in_alpha_helix_3d(atoms, i + 1));
        if !overlaps_ploop && !helical_cleavage_site {
            liability_motifs.push(format!(
                "@sea_autoproteolysis (SEA-domain Gly|Ser autoproteolysis consensus [{start_1based}..={end_1based}])"
            ));
            break;
        }
    }
}

#[cfg(test)]
pub(super) fn evaluate_mature_buffer_and_boundary_caps(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    pi_3d: Option<f32>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
    SolubleCoreCropDto,
) {
    let soluble_core_crop = compute_soluble_core_crop(residues);
    let (cleavage_profile, buffer_audit, boundary_cap_audit) =
        evaluate_mature_buffer_and_boundary_caps_with_crop(
            residues,
            intent,
            pi_3d,
            &soluble_core_crop,
        );
    (
        cleavage_profile,
        buffer_audit,
        boundary_cap_audit,
        soluble_core_crop,
    )
}

fn evaluate_mature_buffer_and_boundary_caps_with_crop(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    pi_3d: Option<f32>,
    soluble_core_crop: &SolubleCoreCropDto,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
) {
    let cleavage_profile = evaluate_cleavage_and_mature_profile(residues, intent);
    let mature_start_idx =
        usize::from(cleavage_profile.mature_start_1based.saturating_sub(1)).min(residues.len());
    let mature_end_idx = usize::from(cleavage_profile.mature_end_1based)
        .min(residues.len())
        .max(mature_start_idx);
    let mature_slice = residues
        .get(mature_start_idx..mature_end_idx)
        .filter(|s| !s.is_empty())
        .unwrap_or(residues);
    let mut buffer_audit = evaluate_isoelectric_buffer_audit(mature_slice);
    buffer_audit.attach_3d_pi(pi_3d);
    let end_1based = u16::try_from(residues.len()).unwrap_or(u16::MAX).max(1);
    let mut boundary_cap_audit = evaluate_terminal_boundary_caps(
        residues,
        cleavage_profile.mature_start_1based.max(1),
        cleavage_profile.mature_end_1based.clamp(1, end_1based),
    );
    if boundary_cap_audit.has_cap_defect()
        && soluble_core_crop.crop_applied
        && !soluble_core_crop.contains_transmembrane_helix()
    {
        boundary_cap_audit.retarget_snap_bounds(
            soluble_core_crop.recommended_start_pos,
            soluble_core_crop.recommended_end_pos,
        );
    }
    (cleavage_profile, buffer_audit, boundary_cap_audit)
}

fn build_surface_only_evo_3d(
    residues: &[Residue],
    pre_resolved_3d: Option<&PrecomputedCluster3d>,
    surf_ctx: Chain3dSurfaceAndContacts,
    quaternary_interface_mask: &[bool],
    include_rescue: bool,
) -> ChainEvolutionaryAnd3dExtras {
    let construct_rescue = include_rescue.then(|| {
        evaluate_standalone_3d_rescue_without_cluster(
            residues,
            pre_resolved_3d,
            &surf_ctx,
            quaternary_interface_mask,
        )
    });
    ChainEvolutionaryAnd3dExtras::from_surface_only(surf_ctx, construct_rescue)
}

fn attach_variants_and_finalize_diagnostics(
    chain_dto: &mut ChainViabilityDto,
    raw_residues: &[Residue],
    query: &ConstructAuditQuery<'_>,
    clade_profile: Option<&CladeConservationProfile>,
    aligned_query_cols: Option<&[Option<CentroidPos>]>,
    nglyc_spans: &[[u16; 2]],
    spine: &PrecomputedChainSpine,
) -> Vec<ConstructDiagnosticItemDto> {
    let quaternary_interface_mask = &spine.quaternary_interface_mask;
    chain_dto.recommended_variants =
        synthesize_variant_panel_with_context(&VariantSynthesisContext {
            header: &chain_dto.header,
            raw_residues,
            soluble_core_crop: &chain_dto.soluble_core_crop,
            surface_audit: chain_dto.surface_audit.as_ref(),
            construct_rescue: chain_dto.construct_rescue.as_ref(),
            clade_profile,
            aligned_query_cols,
            quaternary_interface_mask,
            include_mutagenic_rescue: query.include_rescue,
        });
    let chain_diags = build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: chain_dto,
        intent: query.intent,
        include_rescue: query.include_rescue,
        nglyc_spans,
        quaternary_interface_mask,
    });
    let c_err = chain_diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Error)
        .count();
    let c_warn = chain_diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Warning)
        .count();
    chain_dto.status = ConstructPreFlightStatus::from_counts(c_err, c_warn);
    chain_diags
}
