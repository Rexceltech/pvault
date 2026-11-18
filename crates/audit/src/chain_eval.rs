//! Single-Chain Biophysical, Motif, Evolutionary, & 3D Audit Evaluation
//! (`pvault_query::service::audit::chain_eval`).

use super::diagnostics::{
    ChainDiagnosticsInput, build_single_chain_diagnostics, reconcile_two_slice_chain_diagnostics,
};
use super::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditQuery, ConstructColumnViolationDto,
    ConstructDefectKind, ConstructDiagnosticItemDto, ConstructDomainSpanDto,
    ConstructTemplateMutationDto, OrthologBackupDto,
};
use super::linkers_orthologs::{ChainVaultAnnotations, DomainEvalChainContext};
use super::projection::AtomConstructProjection;
use super::surface_and_rescue::{
    Chain3dSurfaceAndContacts, PrecomputedChainSpineCore, RescueEval3dContext,
    evaluate_standalone_3d_rescue_without_cluster, single_non_signal_tm_span,
};
use super::variants::{VariantSynthesisContext, synthesize_variant_panel_with_context};
#[cfg(test)]
use pvault_core::biophysics::compute_soluble_core_crop;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ChemicalDegradationSiteDto, CleavageMatureProfileDto,
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    InterDomainLinkerAuditDto, IsoelectricBufferAuditDto, SolubleCoreCropDto,
    TerminalBoundaryCapAuditDto, TopologySpanDto, TopologySpanKind,
    evaluate_cleavage_and_mature_profile, evaluate_isoelectric_buffer_audit,
    evaluate_target_core_boundary_caps_with_reference,
    scan_coil_gated_chemical_liabilities_with_3d,
};
use pvault_core::epistasis::MutationalEffectClass;
use pvault_core::types::{
    CentroidCol0, ClusterId, ConstructDefect, ConstructPos1, ConstructSpan1, PolypeptideSlice,
    Residue, SeqId,
};
use pvault_query::colabfold::{ParsedFastaChain, SynthesizedMsaBundle};
use pvault_query::reader::search::{TransitiveClusterHit, spans1_overlap};
use pvault_query::reader::{
    CladeConservationProfile, ColumnEpistasisReport, ConstructBatchRankEntry,
    ConstructFitnessSummary, ConstructViolationEvalSpec, EpistasisGatingMode,
    HoistedClusterEpistasisTable, HoistedConstructSuiteRequest, MAX_DMS_WINDOW_COLS,
    VaultViewportExt, WindowedDmsReport, evaluate_construct_domain_violations,
    project_model_atom_contacts_to_centroid_cols,
};
use pvault_query::service::ConstructRescueReportDto;
use pvault_query::service::colabfold::{
    ChainClusterHitCsr, hit_raw_accession_source, split_colabfold_template_and_chain,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;

const MIN_PARENT_FITNESS_IDENTITY_PCT: f32 = 90.0;

#[derive(Default)]
struct ChainEvolutionaryAnd3dExtras {
    violations: Vec<ConstructColumnViolationDto>,
    construct_fitness: Option<ConstructFitnessSummary>,
    fitness_abstained_pct_id: Option<f32>,
    surface_audit: Option<ChainSurfaceAuditDto>,
    cropped_pi_3d: Option<f32>,
    raw_tail_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    raw_tail_buried_free_cysteines_count: u16,
    construct_rescue: Option<ConstructRescueReportDto>,
    exposed_3d_mask: Option<Vec<bool>>,
    structured_3d_core_mask: Option<Vec<bool>>,
    hse_up_per_residue: Option<Vec<u8>>,
    clade_neff: Option<f32>,
    clade_profile: Option<CladeConservationProfile>,
    aligned_query_cols: Option<Vec<Option<CentroidCol0>>>,
}

pub(super) struct PrecomputedChainSpine {
    pub(super) matched_motifs: Vec<pvault_query::prosite::MatchedCatalogMotifDto>,
    pub(super) pre_resolved_3d: Option<PrecomputedCluster3d>,
    pub(super) core: PrecomputedChainSpineCore,
    pub(super) quaternary_interface_mask: Vec<bool>,
    pub(super) interchain_3d_mask: Vec<bool>,
}

pub(super) struct SingleChainAuditInput<'a> {
    pub(super) idx: usize,
    pub(super) is_multimer: bool,
    pub(super) chain: &'a ParsedFastaChain,
    pub(super) cluster_hits: &'a [TransitiveClusterHit],
    pub(super) bundle_opt: Option<&'a SynthesizedMsaBundle>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) forced_cid: Option<ClusterId>,
    pub(super) seeded_unique_member_sid: Option<SeqId>,
    pub(super) spine: &'a PrecomputedChainSpine,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StructuredLiabilityMotif {
    pub(super) display: String,
    pub(super) span: Option<ConstructSpan1>,
    pub(super) is_endogenous_protease: bool,
}

impl StructuredLiabilityMotif {
    fn from_parts(handle_tag: &str, name: &str, span: Option<ConstructSpan1>) -> Self {
        let display = match span {
            Some(sp) => format!(
                "@{handle_tag} ({name} [{}..={}])",
                sp.start_1based(),
                sp.end_1based()
            ),
            None => format!("@{handle_tag} ({name})"),
        };
        let is_endogenous_protease = matches!(
            handle_tag,
            "furin_dibasic" | "dibasic_kr" | "dibasic_proteolysis" | "sea_autoproteolysis"
        );
        Self {
            display,
            span,
            is_endogenous_protease,
        }
    }
}

pub(super) struct PartitionedChainMotifs {
    pub(super) liability_motifs: Vec<StructuredLiabilityMotif>,
    pub(super) cofactor_hints: Vec<String>,
    pub(super) nglyc_spans: Vec<ConstructSpan1>,
}

struct ChainViabilityBuildParts<'a> {
    input: &'a SingleChainAuditInput<'a>,
    bio: &'a BiophysicsSummaryDto,
    annotations: ChainVaultAnnotations,
    neff: f32,
    homolog_count: usize,
    liability_motifs: Vec<StructuredLiabilityMotif>,
    cofactor_hints: Vec<String>,
    backup_orthologs: Vec<OrthologBackupDto>,
    cleavage_profile: CleavageMatureProfileDto,
    buffer_audit: IsoelectricBufferAuditDto,
    cropped_buffer_audit: Option<IsoelectricBufferAuditDto>,
    boundary_cap_audit: TerminalBoundaryCapAuditDto,
    soluble_core_crop: SolubleCoreCropDto,
    crop_abstention_reason: Option<&'static str>,
    centroid_residues: Option<&'a [Residue]>,
    chemical_liabilities: Vec<ChemicalDegradationSiteDto>,
    domains: Vec<ConstructDomainSpanDto>,
    template_mutations: Vec<ConstructTemplateMutationDto>,
    inter_domain_linkers: Vec<InterDomainLinkerAuditDto>,
    evo_3d: ChainEvolutionaryAnd3dExtras,
    epistasis_gating_mode: Option<EpistasisGatingMode>,
    epistasis: Option<ColumnEpistasisReport>,
}

const MAX_AUDITED_DOMAIN_HITS: usize = 8;

pub(super) struct ContextualMotifContext<'a> {
    pub(super) construct_slice: PolypeptideSlice<'a>,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) has_signal_peptide: bool,
    pub(super) sp_cleavage_pos: Option<ConstructPos1>,
    pub(super) tm_helices: u8,
    pub(super) target_core_bounds: Option<ConstructSpan1>,
    pub(super) mature_span: Option<ConstructSpan1>,
    pub(super) topology_spans: &'a [TopologySpanDto],
    pub(super) atoms0: Option<&'a [pvault_3d::nerf::BackboneResidueAtoms]>,
    pub(super) gap_runs: &'a [pvault_3d::PolymerGapRun],
    pub(super) projection: Option<&'a AtomConstructProjection>,
    pub(super) states_3di: Option<&'a [pvault_core::types::State3Di]>,
    pub(super) refuted_3d_metal_spans: &'a [(&'static str, [u16; 2])],
    pub(super) verified_3d_hx3h_spans: &'a [[u16; 2]],
}

fn select_non_overlapping_domain_cover(
    cluster_hits: &[TransitiveClusterHit],
) -> Vec<&TransitiveClusterHit> {
    let Some(first) = cluster_hits.first() else {
        return Vec::new();
    };
    let mut cover = Vec::with_capacity(cluster_hits.len().min(MAX_AUDITED_DOMAIN_HITS));
    cover.push(first);
    for hit in &cluster_hits[1..] {
        if cover.len() >= MAX_AUDITED_DOMAIN_HITS {
            break;
        }
        if hit.query_span.len() < 15 {
            continue;
        }
        let cand_span = hit.query_span;
        if !cover
            .iter()
            .any(|c| spans1_overlap(c.query_span, cand_span, 10))
        {
            cover.push(hit);
        }
    }
    cover
}

const MAX_DOMAIN_WINDOW_FLANK_SLACK: usize = 4;

pub(super) fn compute_domain_cover_windows(
    cover: &[&TransitiveClusterHit],
    seq_len: usize,
) -> Vec<(usize, usize)> {
    if cover.is_empty() {
        return Vec::new();
    }
    let mut indexed: Vec<(usize, usize, usize, usize, usize)> = cover
        .iter()
        .enumerate()
        .map(|(idx, h)| {
            let s0 = usize::from(h.query_span.start_1based() - 1).min(seq_len);
            let e0 = usize::from(h.query_span.end_1based()).min(seq_len).max(s0);
            let left_slack =
                usize::from(h.centroid_span.start_1based() - 1).min(MAX_DOMAIN_WINDOW_FLANK_SLACK);
            let right_slack =
                usize::from(h.centroid_len.saturating_sub(h.centroid_span.end_1based()))
                    .min(MAX_DOMAIN_WINDOW_FLANK_SLACK);
            (idx, s0, e0, left_slack, right_slack)
        })
        .collect();
    indexed.sort_unstable_by_key(|&(_, s0, e0, _, _)| (s0, e0));

    let n = indexed.len();
    let mut cuts = vec![0usize; n + 1];
    cuts[n] = seq_len;
    for i in 1..n {
        let (_, prev_s0, prev_e0, _, _) = indexed[i - 1];
        let (_, next_s0, next_e0, _, _) = indexed[i];
        let lo = prev_s0.min(next_e0);
        let hi = prev_e0.max(next_s0).max(lo);
        let mid = usize::midpoint(prev_e0, next_s0);
        cuts[i] = mid.clamp(lo, hi).max(cuts[i - 1]).min(seq_len);
    }

    let mut windows = vec![(0usize, seq_len); n];
    for i in 0..n {
        let (orig_idx, s0, e0, left_slack, right_slack) = indexed[i];
        let left_bound = cuts[i];
        let right_bound = cuts[i + 1];
        let win_s0 = s0.saturating_sub(left_slack).clamp(left_bound, right_bound);
        let win_e0 = e0.saturating_add(right_slack).clamp(win_s0, right_bound);
        windows[orig_idx] = (win_s0, win_e0);
    }
    windows
}

fn merge_window_violations(
    acc: &mut Vec<ConstructColumnViolationDto>,
    incoming: Vec<ConstructColumnViolationDto>,
) {
    for v in incoming {
        if let Some(qpos) = v.query_pos_1based
            && let Some(existing) = acc
                .iter_mut()
                .find(|ex| ex.query_pos_1based == Some(qpos) && ex.defect_kind == v.defect_kind)
        {
            if v.severity_tier < existing.severity_tier {
                *existing = v;
            }
            continue;
        }
        acc.push(v);
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub(super) struct MultiDomainFitnessAccumulator {
    pub(super) summary: ConstructFitnessSummary,
    worst_mutated_tier: Option<MutationalEffectClass>,
}

impl MultiDomainFitnessAccumulator {
    pub(super) fn push(&mut self, win_fit: ConstructFitnessSummary) {
        self.summary.mutated_positions = self
            .summary
            .mutated_positions
            .saturating_add(win_fit.mutated_positions);
        self.summary.delta_e_indep += win_fit.delta_e_indep;
        self.summary.delta_e_epistatic += win_fit.delta_e_epistatic;
        self.summary.delta_e_total += win_fit.delta_e_total;
        if win_fit.mutated_positions > 0
            || win_fit.effect_class == MutationalEffectClass::Destabilizing
        {
            self.worst_mutated_tier = Some(
                self.worst_mutated_tier
                    .map_or(win_fit.effect_class, |prev| prev.min(win_fit.effect_class)),
            );
        }
        let global_tier = MutationalEffectClass::from_delta_e(self.summary.delta_e_total);
        self.summary.effect_class = self
            .worst_mutated_tier
            .map_or(global_tier, |worst| global_tier.min(worst));
    }
}

struct WindowViolationEvalArgs<'a> {
    centroid_res: &'a [Residue],
    window_res: &'a [Residue],
    win_s0: usize,
    full_seq_len: usize,
    clade_profile: &'a CladeConservationProfile,
    contact_positions: &'a [CentroidCol0],
    is_exact_vault_member: bool,
    has_explicit_reference_parent: bool,
}

struct PrimaryDomainEvoBundle {
    clade_profile: CladeConservationProfile,
    aligned_query_cols: Option<Vec<Option<CentroidCol0>>>,
    gating_mode: EpistasisGatingMode,
    epistasis_report: ColumnEpistasisReport,
    hoisted: HoistedClusterEpistasisTable,
}

fn expand_window_cols_to_construct(
    win_cols_opt: Option<Vec<Option<CentroidCol0>>>,
    win_s0: usize,
    full_seq_len: usize,
) -> Option<Vec<Option<CentroidCol0>>> {
    win_cols_opt.map(|local_cols| {
        let mut full = vec![None; full_seq_len];
        for (rel_i, col_opt) in local_cols.into_iter().enumerate() {
            if let Some(slot) = full.get_mut(win_s0 + rel_i) {
                *slot = col_opt;
            }
        }
        full
    })
}

fn compute_window_aligned_identity_counts(
    window_res: &[Residue],
    centroid_res: &[Residue],
    cols_opt: Option<&[Option<CentroidCol0>]>,
) -> (usize, usize) {
    let min_seq_len = window_res.len().min(centroid_res.len());
    let Some(cols) = cols_opt else {
        if window_res == centroid_res && !window_res.is_empty() {
            return (window_res.len(), window_res.len());
        }
        return (0, min_seq_len.max(1));
    };
    let mut aligned = 0usize;
    let mut exact = 0usize;
    for (q_idx, &opt_col) in cols.iter().enumerate() {
        if let Some(col) = opt_col {
            aligned += 1;
            if window_res.get(q_idx) == centroid_res.get(col.as_usize()) {
                exact += 1;
            }
        }
    }
    let denom = aligned.max(min_seq_len.div_ceil(2)).max(1);
    (exact, denom)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "summed construct window lengths fit in f32 mantissa"
)]
fn aligned_identity_pct_from_counts(exact: usize, denom: usize) -> f32 {
    if denom == 0 {
        0.0
    } else {
        (exact as f32) * 100.0 / (denom as f32)
    }
}

fn finalize_multidomain_evo_extras(
    any_evaluated: bool,
    mut merged_violations: Vec<ConstructColumnViolationDto>,
    (construct_fitness, fitness_abstained_pct_id): (Option<ConstructFitnessSummary>, Option<f32>),
    primary_bundle: Option<PrimaryDomainEvoBundle>,
) -> (
    ChainEvolutionaryAnd3dExtras,
    Option<(
        EpistasisGatingMode,
        ColumnEpistasisReport,
        HoistedClusterEpistasisTable,
    )>,
) {
    if !any_evaluated {
        return (ChainEvolutionaryAnd3dExtras::default(), None);
    }
    merged_violations.sort_by_key(|v| {
        (
            v.severity_tier,
            !v.in_cofactor_contact,
            v.query_pos_1based.map_or(u16::MAX, ConstructPos1::get),
            v.centroid_col_1based,
        )
    });
    merged_violations.truncate(16);
    if let Some(primary) = primary_bundle {
        let clade_neff = Some(primary.clade_profile.neff);
        (
            ChainEvolutionaryAnd3dExtras {
                violations: merged_violations,
                construct_fitness,
                fitness_abstained_pct_id,
                clade_neff,
                clade_profile: Some(primary.clade_profile),
                aligned_query_cols: primary.aligned_query_cols,
                ..ChainEvolutionaryAnd3dExtras::default()
            },
            Some((
                primary.gating_mode,
                primary.epistasis_report,
                primary.hoisted,
            )),
        )
    } else {
        (
            ChainEvolutionaryAnd3dExtras {
                violations: merged_violations,
                construct_fitness,
                fitness_abstained_pct_id,
                ..ChainEvolutionaryAnd3dExtras::default()
            },
            None,
        )
    }
}

pub(super) fn scan_sequence_motifs_with_projected_3di(
    construct_slice: PolypeptideSlice<'_>,
    pre_resolved_3d: Option<&PrecomputedCluster3d>,
    proj: Option<&AtomConstructProjection>,
) -> Vec<pvault_query::prosite::MatchedCatalogMotifDto> {
    let states_3di_slice = pre_resolved_3d.and_then(|p3d| {
        p3d.resolved_3d
            .states_3di
            .as_deref()
            .filter(|s| s.len() == p3d.atoms0.len())
    });
    let mut hits =
        pvault_query::prosite::scan_sequence_motifs(construct_slice, states_3di_slice, false);
    if let Some(p) = proj
        && !p.is_identity
        && states_3di_slice.is_some()
    {
        let mut any_rebased = false;
        hits.retain_mut(|m| {
            if !m.is_3di {
                return true;
            }
            any_rebased = true;
            m.spans = m
                .spans
                .iter()
                .filter_map(|sp| {
                    let s_atom = usize::from(sp.start_1based() - 1);
                    let e_atom = usize::from(sp.end_1based() - 1);
                    let q_start0 = (*p.atom_to_construct.get(s_atom)?)?;
                    let q_end0 = (*p.atom_to_construct.get(e_atom)?)?;
                    if q_end0 < q_start0 {
                        return None;
                    }
                    let start_pos = u16::try_from(q_start0 + 1).ok()?;
                    let end_pos = u16::try_from(q_end0 + 1).ok()?;
                    ConstructSpan1::from_raw_1based(start_pos, end_pos)
                })
                .collect();
            !m.spans.is_empty()
        });
        if any_rebased {
            hits.sort_by(|a, b| {
                a.high_frequency
                    .cmp(&b.high_frequency)
                    .then_with(|| (a.source as u8).cmp(&(b.source as u8)))
                    .then_with(|| {
                        let a_start = a
                            .spans
                            .first()
                            .map_or(u16::MAX, ConstructSpan1::start_1based);
                        let b_start = b
                            .spans
                            .first()
                            .map_or(u16::MAX, ConstructSpan1::start_1based);
                        a_start.cmp(&b_start)
                    })
                    .then_with(|| a.id.cmp(&b.id))
            });
        }
    }
    hits
}

pub(super) type HoistedEpistasisTuple = (
    EpistasisGatingMode,
    ColumnEpistasisReport,
    HoistedClusterEpistasisTable,
);

struct EvaluatedChainEvoCrop3d {
    evo_3d: ChainEvolutionaryAnd3dExtras,
    hoisted_tuple: Option<HoistedEpistasisTuple>,
    soluble_core_crop: SolubleCoreCropDto,
    crop_abstention_reason: Option<&'static str>,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(super) fn precompute_chain_spines(
        self,
        parsed_chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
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
            let chain_slice = chain.as_polypeptide_slice();
            let core = PrecomputedChainSpineCore::build(chain_slice, pre_resolved_3d.as_ref());
            let matched_motifs = scan_sequence_motifs_with_projected_3di(
                chain_slice,
                pre_resolved_3d.as_ref(),
                core.projection.as_ref(),
            );
            let quaternary_interface_mask = vec![false; chain.residues.len()];
            spines.push(PrecomputedChainSpine {
                matched_motifs,
                pre_resolved_3d,
                core,
                quaternary_interface_mask,
                interchain_3d_mask: Vec::new(),
            });
        }
        mark_pairwise_interchain_3d_interfaces(&mut spines);
        self.mark_shared_template_interchain_3d_interfaces(
            parsed_chains,
            per_chain_hits,
            &mut spines,
        );
        for (sp, chain) in spines.iter_mut().zip(parsed_chains) {
            sp.interchain_3d_mask
                .clone_from(&sp.quaternary_interface_mask);
            sp.core
                .soluble_core_crop
                .mark_canonical_coiled_coil_heptad_mask(
                    &chain.residues,
                    &mut sp.quaternary_interface_mask,
                );
        }
        spines
    }

    pub(super) fn evaluate_single_chain_audit(
        self,
        input: &SingleChainAuditInput<'_>,
    ) -> (
        ChainViabilityDto,
        Vec<ConstructDiagnosticItemDto>,
        Option<HoistedEpistasisTuple>,
    ) {
        let chain = input.chain;
        let chain_slice = chain.as_polypeptide_slice();
        let query = input.query;
        let mut bio = BiophysicsSummaryDto::from_polypeptide(chain_slice);
        let (domain_cover, annotations, raw_cofactor_hints) =
            self.resolve_chain_cover_and_annotations(input);
        let target_cid = input
            .forced_cid
            .or_else(|| annotations.cluster_id.and_then(ClusterId::new));
        let top_hit = input.cluster_hits.first();
        let spine = input.spine;
        let (base_crop, _tm_refuted) =
            self.resolve_initial_crop_and_tm_refutation(chain_slice, top_hit, spine, &mut bio);
        let EvaluatedChainEvoCrop3d {
            evo_3d,
            hoisted_tuple,
            soluble_core_crop,
            crop_abstention_reason,
        } = self.evaluate_chain_evolutionary_crop_and_3d(
            input,
            &domain_cover,
            target_cid,
            base_crop,
        );
        let (homolog_count, neff) = self.compute_chain_homolog_count_and_neff(
            input.cluster_hits,
            input.bundle_opt,
            target_cid,
            evo_3d.clade_neff,
            query.candidate_seqs,
        );
        let centroid_residues = hoisted_tuple
            .as_ref()
            .map(|(_, _, h)| h.centroid_residues.as_slice());
        let (cleavage_profile, buffer_audit, boundary_cap_audit, cropped_buffer_audit) =
            evaluate_chain_mature_and_cropped_buffers(
                chain_slice,
                query.intent,
                &evo_3d,
                &soluble_core_crop,
                centroid_residues,
            );
        bio.longest_idr = soluble_core_crop.max_idr_span_len_q();

        let target_core_bounds = cleavage_profile.target_core_span;
        let mut motifs = partition_and_merge_chain_motifs(
            input,
            &bio,
            (&soluble_core_crop, &cleavage_profile),
            raw_cofactor_hints,
            &evo_3d,
        );
        let chemical_liabilities =
            scan_target_core_chemical_liabilities(&chain.residues, &evo_3d, target_core_bounds);
        let backup_orthologs = top_hit.map_or_else(Vec::new, |h| {
            self.collect_cluster_backup_orthologs(h, chain_slice)
        });
        let domains_and_linkers = self.evaluate_chain_domains_and_linkers(
            chain,
            DomainEvalChainContext::from_audit(input, &annotations),
            spine,
            target_core_bounds,
        );
        let (epistasis_gating_mode, epistasis) =
            hoisted_tuple.as_ref().map_or((None, None), |(g, r, _)| {
                (Some(*g), query.include_epistasis.then(|| r.clone()))
            });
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
                cropped_buffer_audit,
                boundary_cap_audit,
                soluble_core_crop,
                crop_abstention_reason,
                centroid_residues,
                chemical_liabilities,
                domains: domains_and_linkers.domains,
                template_mutations: domains_and_linkers.template_mutations,
                inter_domain_linkers: domains_and_linkers.inter_domain_linkers,
                evo_3d,
                epistasis_gating_mode,
                epistasis,
            },
            &motifs.nglyc_spans,
        );
        (chain_dto, chain_diags, hoisted_tuple)
    }

    fn resolve_chain_cover_and_annotations<'a>(
        self,
        input: &SingleChainAuditInput<'a>,
    ) -> (
        Vec<&'a TransitiveClusterHit>,
        ChainVaultAnnotations,
        Vec<String>,
    ) {
        let domain_cover = if input.forced_cid.is_some() {
            Vec::new()
        } else {
            select_non_overlapping_domain_cover(input.cluster_hits)
        };
        let mut raw_cofactor_hints = Vec::new();
        let annotations = self.resolve_chain_vault_annotations(
            input.chain,
            input.cluster_hits.first(),
            input.forced_cid,
            input.seeded_unique_member_sid,
            &mut raw_cofactor_hints,
        );
        for &sec_hit in domain_cover.iter().skip(1) {
            let _ = self.resolve_chain_vault_annotations(
                input.chain,
                Some(sec_hit),
                None,
                None,
                &mut raw_cofactor_hints,
            );
        }
        (domain_cover, annotations, raw_cofactor_hints)
    }

    fn evaluate_chain_evolutionary_crop_and_3d(
        self,
        input: &SingleChainAuditInput<'_>,
        domain_cover: &[&TransitiveClusterHit],
        target_cid: Option<ClusterId>,
        base_crop: SolubleCoreCropDto,
    ) -> EvaluatedChainEvoCrop3d {
        let chain = input.chain;
        let query = input.query;
        let spine = input.spine;
        let is_seeded_unique_member = input.seeded_unique_member_sid.is_some();
        let pre_resolved_3d = spine.pre_resolved_3d.as_ref();
        let raw_contacts = pre_resolved_3d.map_or(&[][..], |p| {
            p.resolved_3d.cofactor_contact_positions.as_slice()
        });
        let (mut evo_3d, hoisted_tuple) =
            if domain_cover.len() > 1 && query.cluster_selector.is_none() {
                self.resolve_multidomain_clade_and_epistasis(
                    chain,
                    domain_cover,
                    query,
                    is_seeded_unique_member,
                    pre_resolved_3d,
                    raw_contacts,
                )
            } else {
                self.resolve_chain_clade_and_epistasis(
                    chain,
                    target_cid,
                    query,
                    is_seeded_unique_member,
                    pre_resolved_3d,
                    raw_contacts,
                )
            };
        let chain_slice = chain.as_polypeptide_slice();
        let (soluble_core_crop, crop_abstention_reason) =
            super::crop_3d::resolve_4layer_3d_soluble_core_crop(
                &super::crop_3d::FourLayerCropInput {
                    construct_slice: chain_slice,
                    intent: query.intent,
                    base_crop,
                    spine,
                    clade_profile: evo_3d.clade_profile.as_ref(),
                    aligned_query_cols: evo_3d.aligned_query_cols.as_deref(),
                },
            );
        let surf_ctx = Self::compute_chain_3d_surface_and_contacts_with_spine_and_crop(
            pre_resolved_3d,
            chain_slice,
            query.intent,
            &spine.core,
            &soluble_core_crop,
            &spine.quaternary_interface_mask,
        );
        finalize_chain_evo_3d_surface_and_rescue::<S>(
            &mut evo_3d,
            surf_ctx,
            hoisted_tuple.as_ref().map(|(_, _, h)| h),
            chain_slice,
            query,
            spine,
        );
        EvaluatedChainEvoCrop3d {
            evo_3d,
            hoisted_tuple,
            soluble_core_crop,
            crop_abstention_reason,
        }
    }

    fn resolve_multidomain_clade_and_epistasis(
        self,
        chain: &ParsedFastaChain,
        domain_cover: &[&TransitiveClusterHit],
        query: &ConstructAuditQuery<'_>,
        is_seeded_unique_member: bool,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
        contact_positions: &[u16],
    ) -> (
        ChainEvolutionaryAnd3dExtras,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let has_explicit_reference_parent = query.cluster_selector.is_some()
            || query.batch_construct_seqs.is_some()
            || (query.dms_span.is_some() && !is_seeded_unique_member);
        let windows = compute_domain_cover_windows(domain_cover, chain.residues.len());
        let mut table_cache: Vec<(
            ClusterId,
            CladeConservationProfile,
            HoistedClusterEpistasisTable,
        )> = Vec::with_capacity(domain_cover.len());
        let mut merged_violations: Vec<ConstructColumnViolationDto> = Vec::new();
        let mut acc_fitness = MultiDomainFitnessAccumulator::default();
        let mut total_exact = 0usize;
        let mut total_denom = 0usize;
        let mut any_evaluated = false;
        let mut primary_bundle: Option<PrimaryDomainEvoBundle> = None;

        for (k, (&hit, &(win_s0, win_e0))) in domain_cover.iter().zip(windows.iter()).enumerate() {
            if win_e0 <= win_s0 {
                continue;
            }
            let win_slice = &chain.residues[win_s0..win_e0];
            let p3d_opt = (k == 0).then_some(pre_resolved_3d).flatten();
            let Some(idx_in_cache) =
                self.ensure_domain_table_cached(&mut table_cache, hit.cluster_id, query, p3d_opt)
            else {
                continue;
            };
            let (_, ref clade_profile, ref hoisted) = table_cache[idx_in_cache];
            acc_fitness.push(hoisted.evaluate_construct_residues(win_slice));
            any_evaluated = true;

            let is_exact_member = self.reader().is_exact_cluster_member(
                hit.cluster_id,
                &hoisted.centroid_residues,
                win_slice,
            );
            let projected_contacts = p3d_opt.map_or_else(Vec::new, |p3d| {
                project_model_atom_contacts_to_centroid_cols(
                    p3d.active_3d_residues(),
                    &hoisted.centroid_residues,
                    contact_positions,
                )
            });
            let (win_viols, win_cols_opt) =
                Self::collect_window_column_violations(&WindowViolationEvalArgs {
                    centroid_res: &hoisted.centroid_residues,
                    window_res: win_slice,
                    win_s0,
                    full_seq_len: chain.residues.len(),
                    clade_profile,
                    contact_positions: &projected_contacts,
                    is_exact_vault_member: is_exact_member,
                    has_explicit_reference_parent,
                });
            let (w_exact, w_denom) = compute_window_aligned_identity_counts(
                win_slice,
                &hoisted.centroid_residues,
                win_cols_opt.as_deref(),
            );
            total_exact += w_exact;
            total_denom += w_denom;
            merge_window_violations(&mut merged_violations, win_viols);
            if k == 0 {
                primary_bundle = Some(PrimaryDomainEvoBundle {
                    clade_profile: clade_profile.clone(),
                    aligned_query_cols: expand_window_cols_to_construct(
                        win_cols_opt,
                        win_s0,
                        chain.residues.len(),
                    ),
                    gating_mode: hoisted.gating_mode,
                    epistasis_report: hoisted.epistasis_report.clone(),
                    hoisted: hoisted.clone(),
                });
            }
        }

        let aligned_pct_id = aligned_identity_pct_from_counts(total_exact, total_denom);
        let fitness_pair =
            if has_explicit_reference_parent || aligned_pct_id >= MIN_PARENT_FITNESS_IDENTITY_PCT {
                (Some(acc_fitness.summary), None)
            } else {
                (None, any_evaluated.then_some(aligned_pct_id))
            };
        finalize_multidomain_evo_extras(
            any_evaluated,
            merged_violations,
            fitness_pair,
            primary_bundle,
        )
    }

    fn ensure_domain_table_cached(
        self,
        table_cache: &mut Vec<(
            ClusterId,
            CladeConservationProfile,
            HoistedClusterEpistasisTable,
        )>,
        cluster_id: ClusterId,
        query: &ConstructAuditQuery<'_>,
        p3d_opt: Option<&PrecomputedCluster3d>,
    ) -> Option<usize> {
        if let Some(pos) = table_cache
            .iter()
            .position(|(cid, _, _)| *cid == cluster_id)
        {
            return Some(pos);
        }
        let (prof, h) = self
            .build_hoisted_epistasis_table_with_clade_and_given_3d(
                cluster_id,
                query.candidate_seqs,
                query.max_active_cols.clamp(2, 64),
                query.top_k.clamp(1, 32),
                p3d_opt,
            )
            .ok()?;
        table_cache.push((cluster_id, prof, h));
        Some(table_cache.len() - 1)
    }

    fn resolve_chain_clade_and_epistasis(
        self,
        chain: &ParsedFastaChain,
        target_cid: Option<ClusterId>,
        query: &ConstructAuditQuery<'_>,
        is_seeded_unique_member: bool,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
        contact_positions: &[u16],
    ) -> (
        ChainEvolutionaryAnd3dExtras,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let Some(cid) = target_cid else {
            return (ChainEvolutionaryAnd3dExtras::default(), None);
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
            return (ChainEvolutionaryAnd3dExtras::default(), None);
        };
        let is_exact_vault_member =
            self.reader()
                .is_exact_cluster_member(cid, &hoisted.centroid_residues, &chain.residues);
        let has_explicit_reference_parent = query.cluster_selector.is_some()
            || query.batch_construct_seqs.is_some()
            || (query.dms_span.is_some() && !is_seeded_unique_member);
        let projected_contacts: Vec<CentroidCol0> = pre_resolved_3d.map_or_else(Vec::new, |p3d| {
            project_model_atom_contacts_to_centroid_cols(
                p3d.active_3d_residues(),
                &hoisted.centroid_residues,
                contact_positions,
            )
        });
        let (violations, aligned_query_cols) = Self::collect_chain_column_violations(
            &hoisted.centroid_residues,
            &chain.residues,
            &clade_profile,
            &projected_contacts,
            is_exact_vault_member,
            has_explicit_reference_parent,
        );
        let (exact_cnt, denom_cnt) = compute_window_aligned_identity_counts(
            &chain.residues,
            &hoisted.centroid_residues,
            aligned_query_cols.as_deref(),
        );
        let aligned_pct_id = aligned_identity_pct_from_counts(exact_cnt, denom_cnt);
        let (construct_fitness, fitness_abstained_pct_id) =
            if has_explicit_reference_parent || aligned_pct_id >= MIN_PARENT_FITNESS_IDENTITY_PCT {
                (
                    Some(hoisted.evaluate_construct_residues(&chain.residues)),
                    None,
                )
            } else {
                (None, Some(aligned_pct_id))
            };
        let gating = hoisted.gating_mode;
        let ep_rep = hoisted.epistasis_report.clone();
        let clade_neff = Some(clade_profile.neff);
        (
            ChainEvolutionaryAnd3dExtras {
                violations,
                construct_fitness,
                fitness_abstained_pct_id,
                clade_neff,
                clade_profile: Some(clade_profile),
                aligned_query_cols,
                ..ChainEvolutionaryAnd3dExtras::default()
            },
            Some((gating, ep_rep, hoisted)),
        )
    }

    fn collect_chain_column_violations(
        centroid_res: &[Residue],
        construct_res: &[Residue],
        clade_profile: &CladeConservationProfile,
        contact_positions: &[CentroidCol0],
        is_exact_vault_member: bool,
        has_explicit_reference_parent: bool,
    ) -> (
        Vec<ConstructColumnViolationDto>,
        Option<Vec<Option<CentroidCol0>>>,
    ) {
        Self::collect_window_column_violations(&WindowViolationEvalArgs {
            centroid_res,
            window_res: construct_res,
            win_s0: 0,
            full_seq_len: construct_res.len(),
            clade_profile,
            contact_positions,
            is_exact_vault_member,
            has_explicit_reference_parent,
        })
    }

    fn collect_window_column_violations(
        args: &WindowViolationEvalArgs<'_>,
    ) -> (
        Vec<ConstructColumnViolationDto>,
        Option<Vec<Option<CentroidCol0>>>,
    ) {
        let Some(eval) = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
            query: args.window_res,
            centroid: args.centroid_res,
            clade_profile: Some(args.clade_profile),
            contact_positions: args.contact_positions,
            is_exact_vault_member: args.is_exact_vault_member,
            has_explicit_reference_parent: args.has_explicit_reference_parent,
        }) else {
            return (Vec::new(), None);
        };
        let off_u16 = u16::try_from(args.win_s0).unwrap_or(u16::MAX);
        let boundary_anchor = (args.win_s0 > 0 && args.full_seq_len > 0)
            .then(|| ConstructPos1::try_from_usize((args.win_s0 + 1).min(args.full_seq_len)))
            .flatten();
        let dtos = eval
            .violations
            .into_iter()
            .take(16)
            .map(|v| {
                let (defect_kind, query_pos_1based, actual_residue) = match v.defect {
                    ConstructDefect::Deleted { junction_query_pos } => (
                        ConstructDefectKind::Deleted,
                        junction_query_pos
                            .and_then(|qp| {
                                ConstructPos1::new(qp.to_1based().get().saturating_add(off_u16))
                            })
                            .or(boundary_anchor),
                        None,
                    ),
                    ConstructDefect::Substituted { query_pos, actual } => (
                        ConstructDefectKind::Substituted,
                        ConstructPos1::new(query_pos.to_1based().get().saturating_add(off_u16)),
                        Some(char::from(actual.to_ascii_upper()).to_string()),
                    ),
                };
                ConstructColumnViolationDto {
                    centroid_col: v.centroid_col,
                    centroid_col_1based: v.centroid_col.to_1based(),
                    conserved_residue: char::from(v.conserved_residue.to_ascii_upper()).to_string(),
                    shannon_entropy_bits: v.shannon_entropy_bits,
                    clade_occupancy: v.clade_occupancy,
                    in_cofactor_contact: args.contact_positions.contains(&v.centroid_col),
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
        if query.batch_construct_seqs.is_none() && query.dms_span.is_none() {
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
            dms_span: query.dms_span,
            dms_top_k,
        })?;
        Ok((suite.batch_leaderboard, suite.dms_window))
    }

    fn mark_shared_template_interchain_3d_interfaces(
        self,
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        spines: &mut [PrecomputedChainSpine],
    ) {
        if parsed_chains.len() < 2 || per_chain_hits.num_chains() < 2 {
            return;
        }
        let mut by_stem: std::collections::BTreeMap<
            String,
            Vec<(usize, String, pvault_core::types::P3dChainId)>,
        > = std::collections::BTreeMap::new();
        for c_idx in 0..parsed_chains.len().min(per_chain_hits.num_chains()) {
            for hit in per_chain_hits.hits_for_chain(c_idx).iter().take(6) {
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
        self,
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

    fn resolve_initial_crop_and_tm_refutation(
        self,
        construct_slice: PolypeptideSlice<'_>,
        top_hit: Option<&TransitiveClusterHit>,
        spine: &PrecomputedChainSpine,
        bio: &mut BiophysicsSummaryDto,
    ) -> (SolubleCoreCropDto, bool) {
        let mut crop = spine.core.soluble_core_crop.clone();
        if crop.signal_peptide_cleavage_pos.is_some() {
            bio.has_signal_peptide = true;
        }
        if spine.core.tm_refuted {
            bio.tm_helices = 0;
            return (crop, true);
        }
        let tm_count = crop
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .count();
        bio.tm_helices = u8::try_from(tm_count).unwrap_or(u8::MAX);
        if let Some(tm_span) = single_non_signal_tm_span(&crop)
            && !bio.has_signal_peptide
            && bio.max_hydro_19 < 2.20
            && self.is_single_internal_tm_refuted_by_homologs(
                construct_slice.residues(),
                tm_span,
                top_hit,
            )
        {
            crop = pvault_core::biophysics::compute_soluble_core_crop_ignoring_tm(
                construct_slice,
                &spine.core.anchors,
            );
            bio.tm_helices = 0;
            return (crop, true);
        }
        (crop, false)
    }

    fn is_single_internal_tm_refuted_by_homologs(
        self,
        residues: &[Residue],
        tm_span_1based: [u16; 2],
        top_hit: Option<&TransitiveClusterHit>,
    ) -> bool {
        let [tm_s, tm_e] = tm_span_1based;
        if tm_s <= 35 || usize::from(tm_e).saturating_add(15) >= residues.len() {
            return false;
        }
        let Some(hit) = top_hit.filter(|h| h.pct_id_aligned >= 35 && h.cov_query >= 70) else {
            return false;
        };
        let range = self
            .reader()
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
                .reader()
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                .is_err()
                || scratch == residues
            {
                continue;
            }
            decoded += 1;
            let termini = self.reader().seq_termini_at(sid);
            if BiophysicsSummaryDto::from_polypeptide(
                pvault_core::types::PolypeptideSlice::with_termini(&scratch, termini),
            )
            .tm_helices
                == 0
            {
                zero_tm += 1;
            }
            if decoded >= 8 {
                break;
            }
        }
        decoded >= 3 && zero_tm * 4 >= decoded * 3
    }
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
    if surface_audit.is_some_and(|s| s.metal_coordinated_cysteines_count > 0)
        && !has_specific_metal_or_fes
    {
        let zn_hint = "Zn2+ / structural metal".to_owned();
        if !cofactor_hints.contains(&zn_hint) {
            cofactor_hints.push(zn_hint);
        }
    }
}

struct ChainEvoFinalizeMeta<'a> {
    is_multimer: bool,
    crop_abstention_reason: Option<&'a str>,
    centroid_residues: Option<&'a [Residue]>,
    clade_profile: Option<&'a CladeConservationProfile>,
    aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    fitness_abstained_pct_id: Option<f32>,
    exposed_3d_mask: Option<&'a [bool]>,
    structured_3d_core_mask: Option<&'a [bool]>,
    hse_up_per_residue: Option<&'a [u8]>,
    raw_tail_exposed_free_cysteines: &'a [pvault_3d::ExposedFreeCysDto],
    raw_tail_buried_free_cysteines_count: u16,
    liability_motifs: &'a [StructuredLiabilityMotif],
}

fn assemble_and_finalize_chain_viability(
    parts: ChainViabilityBuildParts<'_>,
    nglyc_spans: &[ConstructSpan1],
) -> (ChainViabilityDto, Vec<ConstructDiagnosticItemDto>) {
    let input = parts.input;
    let chain = input.chain;
    let bio = parts.bio;
    let annotations = parts.annotations;
    let evo_3d = parts.evo_3d;
    let liability_motifs_structured = parts.liability_motifs;
    let liability_motif_strings = liability_motifs_structured
        .iter()
        .map(|m| m.display.clone())
        .collect();
    let mut dto = ChainViabilityDto {
        chain_id: u32::try_from(input.idx + 1).unwrap_or(1),
        header: chain.header.clone(),
        seq_len: chain.residues.len(),
        matched_accession: annotations.matched_accession,
        matched_seq_id: annotations.matched_seq_id,
        cluster_id: annotations.cluster_id,
        family_name: annotations.family_name,
        neff: parts.neff,
        homolog_count: parts.homolog_count,
        has_signal_peptide: bio.has_signal_peptide,
        signal_peptide_cleavage_pos: parts.soluble_core_crop.signal_peptide_cleavage_pos,
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: bio.longest_idr,
        max_hydro_19: bio.max_hydro_19,
        gravy: bio.gravy,
        cys_count: bio.cys_count,
        aliphatic_index: bio.aliphatic_index,
        net_charge_ph74: bio.net_charge_ph74,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: liability_motif_strings,
        compartment_hints: annotations.compartment_hints,
        cofactor_hints: parts.cofactor_hints,
        backup_orthologs: parts.backup_orthologs,
        cleavage_profile: parts.cleavage_profile,
        buffer_audit: parts.buffer_audit,
        cropped_buffer_audit: parts.cropped_buffer_audit,
        chemical_liabilities: parts.chemical_liabilities,
        boundary_cap_audit: parts.boundary_cap_audit,
        soluble_core_crop: parts.soluble_core_crop,
        domains: parts.domains,
        template_mutations: parts.template_mutations,
        putative_nglyc_positions: nglyc_spans.iter().map(|s| s.start()).collect(),
        inter_domain_linkers: parts.inter_domain_linkers,
        recommended_variants: Vec::new(),
        violations: evo_3d.violations,
        construct_fitness: evo_3d.construct_fitness,
        surface_audit: evo_3d.surface_audit,
        construct_rescue: evo_3d.construct_rescue,
        epistasis_gating_mode: parts.epistasis_gating_mode,
        epistasis: parts.epistasis,
    };
    let diags = attach_variants_and_finalize_diagnostics(
        &mut dto,
        chain.as_polypeptide_slice(),
        input.query,
        &ChainEvoFinalizeMeta {
            is_multimer: input.is_multimer,
            crop_abstention_reason: parts.crop_abstention_reason,
            centroid_residues: parts.centroid_residues,
            clade_profile: evo_3d.clade_profile.as_ref(),
            aligned_query_cols: evo_3d.aligned_query_cols.as_deref(),
            fitness_abstained_pct_id: evo_3d.fitness_abstained_pct_id,
            exposed_3d_mask: evo_3d.exposed_3d_mask.as_deref(),
            structured_3d_core_mask: evo_3d.structured_3d_core_mask.as_deref(),
            hse_up_per_residue: evo_3d.hse_up_per_residue.as_deref(),
            raw_tail_exposed_free_cysteines: &evo_3d.raw_tail_exposed_free_cysteines,
            raw_tail_buried_free_cysteines_count: evo_3d.raw_tail_buried_free_cysteines_count,
            liability_motifs: &liability_motifs_structured,
        },
        (nglyc_spans, input.spine),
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
    let full_slice = PolypeptideSlice::full_length(residues);
    let spine_core = PrecomputedChainSpineCore::build(full_slice, pre_resolved_3d);
    let matched_motifs = scan_sequence_motifs_with_projected_3di(
        full_slice,
        pre_resolved_3d,
        spine_core.projection.as_ref(),
    );
    let atoms0_slice = pre_resolved_3d.map(|p3d| p3d.atoms0.as_slice());
    let states_3di_slice = pre_resolved_3d
        .and_then(|p3d| p3d.resolved_3d.states_3di.as_deref())
        .filter(|s| pre_resolved_3d.is_some_and(|p3d| s.len() == p3d.atoms0.len()));
    let cp = evaluate_cleavage_and_mature_profile(full_slice, intent);
    let sp_cleavage_pos = spine_core.soluble_core_crop.signal_peptide_cleavage_pos;
    let ctx = ContextualMotifContext {
        construct_slice: full_slice,
        intent,
        has_signal_peptide,
        sp_cleavage_pos,
        tm_helices,
        target_core_bounds: cp.target_core_span,
        mature_span: cp.mature_span,
        topology_spans,
        atoms0: atoms0_slice,
        gap_runs: pre_resolved_3d.map_or(&[], |p3d| {
            p3d.resolved_3d.ensemble.state0.gap_runs.as_slice()
        }),
        projection: spine_core.projection.as_ref(),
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

struct SpineMotifPartitionSpec<'a> {
    spine: &'a PrecomputedChainSpine,
    construct_slice: PolypeptideSlice<'a>,
    intent: ConstructCompartmentIntent,
    has_signal_peptide: bool,
    sp_cleavage_pos: Option<ConstructPos1>,
    tm_helices: u8,
    target_core_bounds: Option<ConstructSpan1>,
    mature_span: Option<ConstructSpan1>,
    topology_spans: &'a [TopologySpanDto],
}

fn partition_spine_chain_motifs(spec: &SpineMotifPartitionSpec<'_>) -> PartitionedChainMotifs {
    let pre_resolved_3d = spec.spine.pre_resolved_3d.as_ref();
    let atoms0_slice = pre_resolved_3d.map(|p3d| p3d.atoms0.as_slice());
    let states_3di_slice = pre_resolved_3d
        .and_then(|p3d| p3d.resolved_3d.states_3di.as_deref())
        .filter(|s| pre_resolved_3d.is_some_and(|p3d| s.len() == p3d.atoms0.len()));
    let ctx = ContextualMotifContext {
        construct_slice: spec.construct_slice,
        intent: spec.intent,
        has_signal_peptide: spec.has_signal_peptide,
        sp_cleavage_pos: spec.sp_cleavage_pos,
        tm_helices: spec.tm_helices,
        target_core_bounds: spec.target_core_bounds,
        mature_span: spec.mature_span,
        topology_spans: spec.topology_spans,
        atoms0: atoms0_slice,
        gap_runs: pre_resolved_3d.map_or(&[], |p3d| {
            p3d.resolved_3d.ensemble.state0.gap_runs.as_slice()
        }),
        projection: spec.spine.core.projection.as_ref(),
        states_3di: states_3di_slice,
        refuted_3d_metal_spans: &spec.spine.core.refuted_3d_metal_spans,
        verified_3d_hx3h_spans: &spec.spine.core.verified_3d_hx3h_spans,
    };
    let mut out = partition_chain_motifs(&spec.spine.matched_motifs, &ctx);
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

fn partition_and_merge_chain_motifs(
    input: &SingleChainAuditInput<'_>,
    bio: &BiophysicsSummaryDto,
    (soluble_core_crop, cleavage_profile): (&SolubleCoreCropDto, &CleavageMatureProfileDto),
    raw_cofactor_hints: Vec<String>,
    evo_3d: &ChainEvolutionaryAnd3dExtras,
) -> PartitionedChainMotifs {
    let sp_cleavage_pos = soluble_core_crop.signal_peptide_cleavage_pos;
    let mut motifs = partition_spine_chain_motifs(&SpineMotifPartitionSpec {
        spine: input.spine,
        construct_slice: input.chain.as_polypeptide_slice(),
        intent: input.query.intent,
        has_signal_peptide: bio.has_signal_peptide,
        sp_cleavage_pos,
        tm_helices: bio.tm_helices,
        target_core_bounds: cleavage_profile.target_core_span,
        mature_span: cleavage_profile.mature_span,
        topology_spans: &soluble_core_crop.topology_spans,
    });
    merge_extra_cofactor_hints(
        &mut motifs.cofactor_hints,
        raw_cofactor_hints,
        evo_3d.surface_audit.as_ref(),
    );
    motifs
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
            | "nifq_mofes"
    )
}

#[inline]
fn is_nucleotide_ploop_motif(m: &pvault_query::prosite::MatchedCatalogMotifDto) -> bool {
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

fn resolve_mature_post_sp_slice_bounds(
    seq_len: usize,
    sp_cleavage_pos: Option<ConstructPos1>,
    mature_span: Option<ConstructSpan1>,
) -> (usize, usize) {
    let sp_end0 = sp_cleavage_pos
        .map_or(0, |p| usize::from(p.get()))
        .min(seq_len);
    let mat_s0 = mature_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(seq_len);
    let mat_e0 = mature_span.map_or(seq_len, |s| usize::from(s.end_1based()).min(seq_len));
    let s0 = sp_end0.max(mat_s0).min(seq_len);
    let e0 = mat_e0.max(s0).min(seq_len);
    (s0, e0)
}

fn scan_unconditional_nglyc_spans(
    residues: &[Residue],
    topology_spans: &[TopologySpanDto],
    sp_cleavage_pos: Option<ConstructPos1>,
    mature_span: Option<ConstructSpan1>,
) -> Vec<ConstructSpan1> {
    let (mature_s0, mature_e0) =
        resolve_mature_post_sp_slice_bounds(residues.len(), sp_cleavage_pos, mature_span);
    let mut spans = Vec::new();
    for (rel_i, w) in residues[mature_s0..mature_e0].windows(4).enumerate() {
        if w[0] == Residue::N
            && w[1] != Residue::P
            && matches!(w[2], Residue::S | Residue::T)
            && w[3] != Residue::P
        {
            let Ok(start_1based) = u16::try_from(mature_s0 + rel_i + 1) else {
                continue;
            };
            let end_1based = start_1based.saturating_add(3);
            let Some(cand_span) = ConstructSpan1::from_raw_1based(start_1based, end_1based) else {
                continue;
            };
            let in_sp_or_tm = topology_spans.iter().any(|sp| {
                matches!(
                    sp.kind,
                    TopologySpanKind::SignalPeptide | TopologySpanKind::TransmembraneHelix
                ) && sp.span.overlaps(cand_span)
            });
            if !in_sp_or_tm {
                spans.push(cand_span);
            }
        }
    }
    spans
}

#[inline]
fn is_span_refuted_in_3d(
    refuted_3d_metal_spans: &[(&'static str, [u16; 2])],
    motif_id: &str,
    start_pos: u16,
    end_pos: u16,
) -> bool {
    refuted_3d_metal_spans
        .iter()
        .any(|&(rid, [rs, re])| rid == motif_id && rs <= start_pos && end_pos <= re)
}

fn append_curated_liability_motifs(
    ctx: &ContextualMotifContext<'_>,
    active_metal_spans: &[pvault_core::prosite::StructuralMetalMotifSpan],
    liability_motifs: &mut Vec<StructuredLiabilityMotif>,
) {
    let purely_cytosolic = ctx.intent == ConstructCompartmentIntent::Cytosolic
        && !ctx.has_signal_peptide
        && ctx.tm_helices == 0;

    for hit in pvault_core::prosite::scan_curated_construct_liability_motifs(ctx.construct_slice) {
        if purely_cytosolic && hit.motif_id.is_secretory_compartment_only() {
            continue;
        }
        let prefix = format!("@{} (", hit.motif_id.as_str());
        if liability_motifs
            .iter()
            .any(|m| m.display.starts_with(&prefix))
        {
            continue;
        }
        let chosen_span = hit.spans.iter().find(|sp| {
            if let Some(core) = ctx.target_core_bounds
                && (sp.start_1based() < core.start_1based() || sp.end_1based() > core.end_1based())
            {
                return false;
            }
            if hit.motif_id == pvault_core::prosite::CuratedLiabilityMotifId::FreeDithiolCx2c {
                let overlaps_metal = active_metal_spans.iter().any(|ms| {
                    ms.all_ligands()
                        .any(|p| p >= sp.start_1based() && p <= sp.end_1based())
                });
                if overlaps_metal {
                    return false;
                }
            }
            true
        });
        if let Some(&sp) = chosen_span {
            liability_motifs.push(StructuredLiabilityMotif::from_parts(
                hit.motif_id.as_str(),
                hit.name,
                Some(sp),
            ));
        }
    }
}

pub(super) fn partition_chain_motifs(
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    ctx: &ContextualMotifContext<'_>,
) -> PartitionedChainMotifs {
    let _ = ctx.states_3di;
    let mut liability_motifs = Vec::new();
    let mut cofactor_hints = Vec::new();
    let residues = ctx.construct_slice.residues();
    let nglyc_spans = scan_unconditional_nglyc_spans(
        residues,
        ctx.topology_spans,
        ctx.sp_cleavage_pos,
        ctx.mature_span,
    );
    let mut ploop_spans: Vec<[u16; 2]> = Vec::new();

    for m in matched_motifs {
        collect_matched_catalog_motif(
            m,
            ctx,
            &mut ploop_spans,
            &mut liability_motifs,
            &mut cofactor_hints,
        );
    }

    let active_metal_spans: Vec<pvault_core::prosite::StructuralMetalMotifSpan> =
        pvault_core::prosite::extract_curated_structural_metal_clusters(residues)
            .into_iter()
            .filter(|span| {
                !is_span_refuted_in_3d(
                    ctx.refuted_3d_metal_spans,
                    span.motif_id,
                    span.start_pos,
                    span.end_pos,
                )
            })
            .collect();
    for span in &active_metal_spans {
        if span.motif_id == "nifq_mofes" {
            let nifq_label = "NifQ [Mo-3Fe-4S] Cofactor Cluster".to_owned();
            if !cofactor_hints.contains(&nifq_label) {
                cofactor_hints.push(nifq_label);
            }
        }
    }

    append_curated_liability_motifs(ctx, &active_metal_spans, &mut liability_motifs);
    append_sea_autoproteolysis_if_eligible(ctx, &ploop_spans, &mut liability_motifs);
    PartitionedChainMotifs {
        liability_motifs,
        cofactor_hints,
        nglyc_spans,
    }
}

fn collect_matched_catalog_motif(
    m: &pvault_query::prosite::MatchedCatalogMotifDto,
    ctx: &ContextualMotifContext<'_>,
    ploop_spans: &mut Vec<[u16; 2]>,
    liability_motifs: &mut Vec<StructuredLiabilityMotif>,
    cofactor_hints: &mut Vec<String>,
) {
    if is_nucleotide_ploop_motif(m) {
        for sp in &m.spans {
            ploop_spans.push([sp.start_1based(), sp.end_1based()]);
        }
    }
    if matches!(
        m.category,
        pvault_query::prosite::MotifCategory::ConstructLiability
            | pvault_query::prosite::MotifCategory::ProteaseCleavage
    ) {
        if ctx.intent == ConstructCompartmentIntent::Cytosolic
            && !ctx.has_signal_peptide
            && ctx.tm_helices == 0
            && matches!(
                m.id.as_str(),
                "furin_dibasic" | "dibasic_kr" | "dibasic_proteolysis"
            )
        {
            return;
        }
        let first_core_span = if let Some(core) = ctx.target_core_bounds
            && !m.spans.is_empty()
        {
            let Some(sp) = m.spans.iter().find(|sp| {
                sp.start_1based() >= core.start_1based() && sp.end_1based() <= core.end_1based()
            }) else {
                return;
            };
            Some(*sp)
        } else {
            m.spans.first().copied()
        };
        let handle_tag = m.handle.strip_prefix('@').unwrap_or(m.handle.as_str());
        liability_motifs.push(StructuredLiabilityMotif::from_parts(
            handle_tag,
            &m.name,
            first_core_span,
        ));
    } else if matches!(
        m.category,
        pvault_query::prosite::MotifCategory::CofactorMetal
    ) {
        if m.id == "his_metal_hx3h" || m.handle == "@his_metal_hx3h" {
            if !m.spans.iter().any(|sp| {
                ctx.verified_3d_hx3h_spans
                    .contains(&[sp.start_1based(), sp.end_1based()])
            }) {
                return;
            }
        } else if is_multi_knuckle_structural_metal_motif_id(&m.id)
            && !m.spans.is_empty()
            && m.spans.iter().all(|sp| {
                is_span_refuted_in_3d(
                    ctx.refuted_3d_metal_spans,
                    m.id.as_str(),
                    sp.start_1based(),
                    sp.end_1based(),
                )
            })
        {
            return;
        }
        if !cofactor_hints.contains(&m.name) {
            cofactor_hints.push(m.name.clone());
        }
    }
}

fn append_sea_autoproteolysis_if_eligible(
    ctx: &ContextualMotifContext<'_>,
    ploop_spans: &[[u16; 2]],
    liability_motifs: &mut Vec<StructuredLiabilityMotif>,
) {
    let sea_compartment_eligible = ctx.intent == ConstructCompartmentIntent::Secreted
        || ctx.has_signal_peptide
        || ctx.tm_helices > 0;
    if !sea_compartment_eligible {
        return;
    }
    let residues = ctx.construct_slice.residues();
    for (i, w) in residues.windows(5).enumerate() {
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
        if let Some(core) = ctx.target_core_bounds
            && (start_1based < core.start_1based() || end_1based > core.end_1based())
        {
            continue;
        }
        let overlaps_ploop = ploop_spans
            .iter()
            .any(|&[ps, pe]| ps <= end_1based && pe >= start_1based);
        let helical_cleavage_site = ctx.atoms0.is_some_and(|atoms| {
            let atom_idx_opt = if let Some(proj) = ctx.projection {
                proj.construct_to_atom.get(i + 1).copied().flatten()
            } else {
                (atoms.len() == residues.len()).then_some(i + 1)
            };
            atom_idx_opt.is_some_and(|atom_idx| {
                pvault_3d::is_residue_in_alpha_helix_3d_with_gaps(atoms, atom_idx, ctx.gap_runs)
            })
        });
        if !overlaps_ploop
            && !helical_cleavage_site
            && let Some(sp) = ConstructSpan1::from_raw_1based(start_1based, end_1based)
        {
            liability_motifs.push(StructuredLiabilityMotif::from_parts(
                "sea_autoproteolysis",
                "SEA-domain Gly|Ser autoproteolysis consensus",
                Some(sp),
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
    let full_slice = PolypeptideSlice::full_length(residues);
    let soluble_core_crop = compute_soluble_core_crop(full_slice);
    let (cleavage_profile, buffer_audit, boundary_cap_audit) =
        evaluate_mature_buffer_and_boundary_caps_with_crop(
            full_slice,
            intent,
            pi_3d,
            &soluble_core_crop,
            None,
        );
    (
        cleavage_profile,
        buffer_audit,
        boundary_cap_audit,
        soluble_core_crop,
    )
}

fn evaluate_mature_buffer_and_boundary_caps_with_crop(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    pi_3d: Option<f32>,
    _soluble_core_crop: &SolubleCoreCropDto,
    reference_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
) {
    let (cleavage_profile, buffer_audit) =
        evaluate_slice_post_cleavage_buffer_audit(construct_slice, intent, pi_3d);
    let boundary_cap_audit = evaluate_target_core_boundary_caps_with_reference(
        construct_slice,
        &cleavage_profile,
        reference_residues,
    );
    (cleavage_profile, buffer_audit, boundary_cap_audit)
}

fn evaluate_slice_post_cleavage_buffer_audit(
    slice_poly: pvault_core::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    pi_3d: Option<f32>,
) -> (CleavageMatureProfileDto, IsoelectricBufferAuditDto) {
    let slice_residues = slice_poly.residues();
    let cleavage_profile = evaluate_cleavage_and_mature_profile(slice_poly, intent);
    let mature_slice = match cleavage_profile.mature_span {
        None => &[][..],
        Some(_) if cleavage_profile.mature_len == 0 => &[][..],
        Some(m_span) => {
            let mature_start_idx = usize::from(m_span.start_1based() - 1).min(slice_residues.len());
            let mature_end_idx = usize::from(m_span.end_1based())
                .min(slice_residues.len())
                .max(mature_start_idx);
            slice_residues
                .get(mature_start_idx..mature_end_idx)
                .filter(|s| !s.is_empty())
                .unwrap_or(slice_residues)
        }
    };
    let mut buffer_audit = evaluate_isoelectric_buffer_audit(mature_slice);
    buffer_audit.attach_3d_pi_for_residues(mature_slice, pi_3d);
    (cleavage_profile, buffer_audit)
}

fn evaluate_chain_mature_and_cropped_buffers(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    evo_3d: &ChainEvolutionaryAnd3dExtras,
    soluble_core_crop: &SolubleCoreCropDto,
    centroid_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
    Option<IsoelectricBufferAuditDto>,
) {
    let (cleavage_profile, buffer_audit, boundary_cap_audit) =
        evaluate_mature_buffer_and_boundary_caps_with_crop(
            construct_slice,
            intent,
            evo_3d
                .surface_audit
                .as_ref()
                .and_then(|s| s.isoelectric_point_3d),
            soluble_core_crop,
            centroid_residues,
        );
    let cropped_buffer_audit = evaluate_cropped_core_buffer_audit(
        construct_slice,
        intent,
        soluble_core_crop,
        evo_3d.cropped_pi_3d,
    );
    (
        cleavage_profile,
        buffer_audit,
        boundary_cap_audit,
        cropped_buffer_audit,
    )
}

fn evaluate_cropped_core_buffer_audit(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    soluble_core_crop: &SolubleCoreCropDto,
    cropped_pi_3d: Option<f32>,
) -> Option<IsoelectricBufferAuditDto> {
    if !soluble_core_crop.crop_applied {
        return None;
    }
    let rec_span = soluble_core_crop.recommended_span?;
    let residues = construct_slice.residues();
    let s0 = usize::from(rec_span.start_1based() - 1).min(residues.len());
    let e0 = usize::from(rec_span.end_1based())
        .min(residues.len())
        .max(s0);
    let (_, buf) = evaluate_slice_post_cleavage_buffer_audit(
        construct_slice.subslice(s0..e0)?,
        intent,
        cropped_pi_3d,
    );
    Some(buf)
}

fn finalize_chain_evo_3d_surface_and_rescue<S: VaultStorage>(
    evo_3d: &mut ChainEvolutionaryAnd3dExtras,
    surf_ctx: Chain3dSurfaceAndContacts,
    hoisted_opt: Option<&HoistedClusterEpistasisTable>,
    construct_slice: PolypeptideSlice<'_>,
    query: &ConstructAuditQuery<'_>,
    spine: &PrecomputedChainSpine,
) {
    let residues = construct_slice.residues();
    let pre_resolved_3d = spine.pre_resolved_3d.as_ref();
    let quaternary_interface_mask = &spine.quaternary_interface_mask;
    evo_3d.construct_rescue = query.include_rescue.then(|| {
        if let (Some(clade_profile), Some(hoisted)) = (evo_3d.clade_profile.as_ref(), hoisted_opt) {
            crate::AuditSvc::<S>::evaluate_construct_rescue_report_with_3d(
                construct_slice,
                clade_profile,
                hoisted,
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
        } else {
            evaluate_standalone_3d_rescue_without_cluster(
                residues,
                query.intent,
                pre_resolved_3d,
                &surf_ctx,
                quaternary_interface_mask,
            )
        }
    });
    evo_3d.surface_audit = surf_ctx.surface_audit;
    evo_3d.cropped_pi_3d = surf_ctx.cropped_pi_3d;
    evo_3d.raw_tail_exposed_free_cysteines = surf_ctx.raw_tail_exposed_free_cysteines;
    evo_3d.raw_tail_buried_free_cysteines_count = surf_ctx.raw_tail_buried_free_cysteines_count;
    evo_3d.exposed_3d_mask = surf_ctx.exposed_3d_mask;
    evo_3d.structured_3d_core_mask = surf_ctx.structured_3d_core_mask;
    evo_3d.hse_up_per_residue = surf_ctx.hse_up_per_residue;
}

fn attach_variants_and_finalize_diagnostics(
    chain_dto: &mut ChainViabilityDto,
    raw_slice: PolypeptideSlice<'_>,
    query: &ConstructAuditQuery<'_>,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    (nglyc_spans, spine): (&[ConstructSpan1], &PrecomputedChainSpine),
) -> Vec<ConstructDiagnosticItemDto> {
    let raw_residues = raw_slice.residues();
    let quaternary_interface_mask = &spine.quaternary_interface_mask;
    chain_dto.recommended_variants =
        synthesize_variant_panel_with_context(&VariantSynthesisContext {
            header: &chain_dto.header,
            raw_residues,
            raw_termini: raw_slice.termini(),
            soluble_core_crop: &chain_dto.soluble_core_crop,
            surface_audit: chain_dto.surface_audit.as_ref(),
            construct_rescue: chain_dto.construct_rescue.as_ref(),
            clade_profile: evo_meta.clade_profile,
            aligned_query_cols: evo_meta.aligned_query_cols,
            quaternary_interface_mask,
            include_mutagenic_rescue: query.include_rescue,
        });

    let raw_diags = build_mature_raw_chain_diagnostics(
        chain_dto,
        raw_residues,
        query,
        evo_meta,
        nglyc_spans,
        quaternary_interface_mask,
    );
    let cropped_diags_opt =
        build_cropped_core_chain_diagnostics(chain_dto, raw_slice, query, evo_meta, nglyc_spans);
    let chain_diags = reconcile_two_slice_chain_diagnostics(raw_diags, cropped_diags_opt);

    let c_err = chain_diags
        .iter()
        .filter(|d| d.is_active_in_raw_rollup() && d.severity == ConstructDiagnosticSeverity::Error)
        .count();
    let c_warn = chain_diags
        .iter()
        .filter(|d| {
            d.is_active_in_raw_rollup() && d.severity == ConstructDiagnosticSeverity::Warning
        })
        .count();
    chain_dto.status = ConstructPreFlightStatus::from_counts(c_err, c_warn);
    chain_diags
}

fn build_mature_raw_chain_diagnostics(
    chain_dto: &mut ChainViabilityDto,
    raw_residues: &[Residue],
    query: &ConstructAuditQuery<'_>,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<ConstructDiagnosticItemDto> {
    let (mature_s0, mature_e0) = resolve_mature_post_sp_slice_bounds(
        raw_residues.len(),
        chain_dto.signal_peptide_cleavage_pos,
        chain_dto.cleavage_profile.mature_span,
    );
    let post_sp_cys_count = u16::try_from(
        raw_residues[mature_s0..mature_e0]
            .iter()
            .filter(|&&r| r == Residue::C)
            .count(),
    )
    .unwrap_or(u16::MAX);

    let saved_surface = if (!evo_meta.raw_tail_exposed_free_cysteines.is_empty()
        || evo_meta.raw_tail_buried_free_cysteines_count > 0)
        && let Some(ref core_surf) = chain_dto.surface_audit
    {
        let mut merged_surf = core_surf.clone();
        merged_surf
            .exposed_free_cysteines
            .extend_from_slice(evo_meta.raw_tail_exposed_free_cysteines);
        merged_surf
            .exposed_free_cysteines
            .sort_unstable_by_key(|c| c.residue_1based);
        let tail_exp_u16 =
            u16::try_from(evo_meta.raw_tail_exposed_free_cysteines.len()).unwrap_or(u16::MAX);
        merged_surf.exposed_free_cysteines_total_count = merged_surf
            .exposed_free_cysteines_total_count
            .max(u16::try_from(core_surf.exposed_free_cysteines.len()).unwrap_or(u16::MAX))
            .saturating_add(tail_exp_u16);
        merged_surf.exposed_free_cysteines.truncate(16);
        merged_surf.buried_free_cysteines_count = merged_surf
            .buried_free_cysteines_count
            .saturating_add(evo_meta.raw_tail_buried_free_cysteines_count);
        chain_dto.surface_audit.replace(merged_surf)
    } else {
        None
    };

    let raw_diags = build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: chain_dto,
        intent: query.intent,
        is_multimer: evo_meta.is_multimer,
        include_rescue: query.include_rescue,
        liability_motifs: evo_meta.liability_motifs,
        nglyc_spans,
        quaternary_interface_mask,
        post_sp_cys_count,
        fitness_abstained_pct_id: evo_meta.fitness_abstained_pct_id,
        crop_abstention_reason: evo_meta.crop_abstention_reason,
        is_cropped_slice: false,
    });

    if let Some(restored) = saved_surface {
        chain_dto.surface_audit = Some(restored);
    }
    raw_diags
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "crop_s0 <= raw_residues.len() <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn build_cropped_core_chain_diagnostics(
    chain_dto: &ChainViabilityDto,
    raw_slice: PolypeptideSlice<'_>,
    query: &ConstructAuditQuery<'_>,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    nglyc_spans: &[ConstructSpan1],
) -> Option<Vec<ConstructDiagnosticItemDto>> {
    let raw_residues = raw_slice.residues();
    let crop = &chain_dto.soluble_core_crop;
    let cropped_buf = chain_dto.cropped_buffer_audit?;
    if !crop.crop_applied {
        return None;
    }
    let rec_span = crop.recommended_span?;
    let crop_s0 = usize::from(rec_span.start_1based() - 1).min(raw_residues.len());
    let crop_e0 = usize::from(rec_span.end_1based())
        .min(raw_residues.len())
        .max(crop_s0);
    if crop_e0 <= crop_s0 {
        return None;
    }
    let cropped_poly = raw_slice.subslice(crop_s0..crop_e0)?;
    let cropped_slice = cropped_poly.residues();
    let crop_offset = crop_s0 as u16;
    let cropped_bio = BiophysicsSummaryDto::from_polypeptide(cropped_poly);
    let mut cropped_cp = evaluate_cleavage_and_mature_profile(cropped_poly, query.intent);
    let mut cropped_cap = evaluate_target_core_boundary_caps_with_reference(
        cropped_poly,
        &cropped_cp,
        evo_meta.centroid_residues,
    );
    rebase_cropped_cleavage_and_cap(&mut cropped_cp, &mut cropped_cap, crop_offset);

    let cropped_core_bounds = cropped_cp.target_core_span;
    let cropped_chem = scan_target_core_chemical_liabilities_from_tracks(
        raw_residues,
        evo_meta.exposed_3d_mask,
        evo_meta.structured_3d_core_mask,
        evo_meta.hse_up_per_residue,
        cropped_core_bounds,
    );
    let cropped_nglyc: Vec<ConstructSpan1> = nglyc_spans
        .iter()
        .copied()
        .filter(|sp| {
            cropped_cp.mature_span.is_some_and(|ms| {
                sp.start_1based() >= ms.start_1based() && sp.end_1based() <= ms.end_1based()
            })
        })
        .collect();
    let cropped_motifs =
        filter_liability_motifs_to_bounds(evo_meta.liability_motifs, cropped_core_bounds);
    let cropped_view = build_cropped_chain_viability_view(
        chain_dto,
        CroppedChainViewArgs {
            len: cropped_slice.len(),
            bio: &cropped_bio,
            cleavage: cropped_cp,
            buffer: cropped_buf,
            boundary_cap: cropped_cap,
            chem: cropped_chem,
            motifs: &cropped_motifs,
        },
    );
    let post_sp_cys = count_cropped_post_sp_cysteines(raw_residues, &cropped_view);

    Some(build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: &cropped_view,
        intent: query.intent,
        is_multimer: evo_meta.is_multimer,
        include_rescue: query.include_rescue,
        liability_motifs: &cropped_motifs,
        nglyc_spans: &cropped_nglyc,
        quaternary_interface_mask: &[],
        post_sp_cys_count: post_sp_cys,
        fitness_abstained_pct_id: evo_meta.fitness_abstained_pct_id,
        crop_abstention_reason: None,
        is_cropped_slice: true,
    }))
}

fn rebase_cropped_cleavage_and_cap(
    cp: &mut CleavageMatureProfileDto,
    cap: &mut TerminalBoundaryCapAuditDto,
    offset: u16,
) {
    if offset == 0 {
        return;
    }
    let shift_span = |opt: Option<ConstructSpan1>| -> Option<ConstructSpan1> {
        opt.and_then(|s| {
            ConstructSpan1::from_raw_1based(
                s.start_1based().saturating_add(offset),
                s.end_1based().saturating_add(offset),
            )
        })
    };
    let shift_pos = |opt: Option<ConstructPos1>| -> Option<ConstructPos1> {
        opt.and_then(|p| ConstructPos1::new(p.get().saturating_add(offset)))
    };
    cp.cleavage_pos = shift_pos(cp.cleavage_pos);
    cp.c_cleavage_pos = shift_pos(cp.c_cleavage_pos);
    cp.mature_span = shift_span(cp.mature_span);
    cp.target_core_span = shift_span(cp.target_core_span);
    cap.snapped_span = shift_span(cap.snapped_span);
}

pub(super) fn filter_liability_motifs_to_bounds(
    motifs: &[StructuredLiabilityMotif],
    bounds: Option<ConstructSpan1>,
) -> Vec<StructuredLiabilityMotif> {
    let Some(core) = bounds else {
        return motifs.to_vec();
    };
    let lo = core.start_1based();
    let hi = core.end_1based();
    motifs
        .iter()
        .filter(|m| {
            m.span
                .is_none_or(|sp| sp.start_1based() >= lo && sp.end_1based() <= hi)
        })
        .cloned()
        .collect()
}

struct CroppedChainViewArgs<'a> {
    len: usize,
    bio: &'a BiophysicsSummaryDto,
    cleavage: CleavageMatureProfileDto,
    buffer: IsoelectricBufferAuditDto,
    boundary_cap: TerminalBoundaryCapAuditDto,
    chem: Vec<ChemicalDegradationSiteDto>,
    motifs: &'a [StructuredLiabilityMotif],
}

fn build_cropped_chain_viability_view(
    base: &ChainViabilityDto,
    args: CroppedChainViewArgs<'_>,
) -> ChainViabilityDto {
    let CroppedChainViewArgs {
        len: cropped_len,
        bio: cropped_bio,
        cleavage: cropped_cp,
        buffer: cropped_buf,
        boundary_cap: cropped_cap,
        chem: cropped_chem,
        motifs: cropped_motifs,
    } = args;
    let crop = &base.soluble_core_crop;
    let rec_span = crop.recommended_span;
    let (cs, ce) = rec_span.map_or((1, u16::MAX), |s| (s.start_1based(), s.end_1based()));
    let cropped_spans: Vec<TopologySpanDto> = crop
        .topology_spans
        .iter()
        .filter_map(|sp| {
            let s = sp.span.start_1based().max(cs);
            let e = sp.span.end_1based().min(ce);
            let clamped = ConstructSpan1::from_raw_1based(s, e)?;
            Some(TopologySpanDto {
                kind: sp.kind,
                span: clamped,
                peak_score: sp.peak_score,
                heptad_stutters: sp.heptad_stutters,
                oligomer_state: sp.oligomer_state,
            })
        })
        .collect();
    let cropped_sp = base
        .signal_peptide_cleavage_pos
        .filter(|&sp| cs == 1 && sp.get() <= ce);
    let tm_cnt = cropped_spans
        .iter()
        .filter(|sp| sp.kind == TopologySpanKind::TransmembraneHelix && sp.span.len_u16() >= 15)
        .count();
    let cropped_crop_dto = SolubleCoreCropDto {
        recommended_span: rec_span,
        crop_applied: false,
        trimmed_n_term_residues: 0,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: cropped_sp,
        isoelectric_risk: crop.isoelectric_risk,
        topology_spans: cropped_spans,
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    };
    let cropped_longest_idr = cropped_crop_dto.max_idr_span_len_q();
    let mut view = base.clone();
    view.seq_len = cropped_len;
    view.has_signal_peptide = cropped_sp.is_some();
    view.signal_peptide_cleavage_pos = cropped_sp;
    view.tm_helices = u8::try_from(tm_cnt).unwrap_or(u8::MAX);
    view.coiled_coils = cropped_bio.coiled_coils;
    view.longest_idr = cropped_longest_idr;
    view.max_hydro_19 = cropped_bio.max_hydro_19;
    view.gravy = cropped_bio.gravy;
    view.cys_count = cropped_bio.cys_count;
    view.aliphatic_index = cropped_bio.aliphatic_index;
    view.net_charge_ph74 = cropped_bio.net_charge_ph74;
    view.liability_motifs = cropped_motifs.iter().map(|m| m.display.clone()).collect();
    view.cleavage_profile = cropped_cp;
    view.buffer_audit = cropped_buf;
    view.chemical_liabilities = cropped_chem;
    view.boundary_cap_audit = cropped_cap;
    view.soluble_core_crop = cropped_crop_dto;
    view.domains
        .retain(|dom| dom.span.start_1based() >= cs && dom.span.end_1based() <= ce);
    view.template_mutations
        .retain(|m| m.pos_1based.get() >= cs && m.pos_1based.get() <= ce);
    view.putative_nglyc_positions
        .retain(|&p| p.get() >= cs && p.get() <= ce);
    view.inter_domain_linkers
        .retain(|lnk| lnk.span.start_1based() >= cs && lnk.span.end_1based() <= ce);
    view.violations.retain(|v| {
        v.query_pos_1based
            .is_none_or(|p| p.get() >= cs && p.get() <= ce)
    });
    view
}

fn count_cropped_post_sp_cysteines(
    raw_residues: &[Residue],
    cropped_view: &ChainViabilityDto,
) -> u16 {
    let mat_s0 = cropped_view
        .cleavage_profile
        .mature_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(raw_residues.len());
    let mat_e0 = cropped_view
        .cleavage_profile
        .mature_span
        .map_or(0, |s| usize::from(s.end_1based()))
        .min(raw_residues.len())
        .max(mat_s0);
    let sp_end0 = cropped_view
        .signal_peptide_cleavage_pos
        .map_or(0, |p| usize::from(p.get()))
        .min(raw_residues.len());
    let s0 = mat_s0.max(sp_end0).min(mat_e0);
    u16::try_from(
        raw_residues[s0..mat_e0]
            .iter()
            .filter(|&&r| r == Residue::C)
            .count(),
    )
    .unwrap_or(u16::MAX)
}

fn subslice_3d_track<T>(opt: Option<&[T]>, s0: usize, e0: usize) -> Option<&[T]> {
    opt.map(|m| m.get(s0..e0.min(m.len())).unwrap_or(&[]))
}

fn scan_target_core_chemical_liabilities(
    residues: &[Residue],
    evo_3d: &ChainEvolutionaryAnd3dExtras,
    target_core_bounds: Option<ConstructSpan1>,
) -> Vec<ChemicalDegradationSiteDto> {
    scan_target_core_chemical_liabilities_from_tracks(
        residues,
        evo_3d.exposed_3d_mask.as_deref(),
        evo_3d.structured_3d_core_mask.as_deref(),
        evo_3d.hse_up_per_residue.as_deref(),
        target_core_bounds,
    )
}

fn scan_target_core_chemical_liabilities_from_tracks(
    residues: &[Residue],
    exposed_3d_mask: Option<&[bool]>,
    structured_3d_core_mask: Option<&[bool]>,
    hse_up_per_residue: Option<&[u8]>,
    target_core_bounds: Option<ConstructSpan1>,
) -> Vec<ChemicalDegradationSiteDto> {
    if let Some(core) = target_core_bounds {
        let core_s0 = core.start().to_0based().as_usize().min(residues.len());
        let core_e0 = usize::from(core.end_1based())
            .min(residues.len())
            .max(core_s0);
        let offset = u16::try_from(core_s0).unwrap_or(u16::MAX);
        let mut sites = scan_coil_gated_chemical_liabilities_with_3d(
            &residues[core_s0..core_e0],
            subslice_3d_track(exposed_3d_mask, core_s0, core_e0),
            subslice_3d_track(structured_3d_core_mask, core_s0, core_e0),
            subslice_3d_track(hse_up_per_residue, core_s0, core_e0),
        );
        for site in &mut sites {
            if let Some(shifted) = ConstructPos1::new(site.pos_1based.get().saturating_add(offset))
            {
                site.pos_1based = shifted;
            }
        }
        return sites;
    }
    scan_coil_gated_chemical_liabilities_with_3d(
        residues,
        exposed_3d_mask,
        structured_3d_core_mask,
        hse_up_per_residue,
    )
}
