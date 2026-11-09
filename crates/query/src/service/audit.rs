//! Unified Pre-Flight Construct Audit & Wet-Lab Developability Engine (`pvault_query::service::audit`).
//!
//! Consolidates 1D biophysical profiling, pre-/post-cleavage mature tag stripping, N-degron
//! half-life stability, pH 7.4 isoelectric buffer crash detection, coil/3D-gated chemical
//! degradation motifs, terminal boundary cap checks, 3D surface (`HSE-up` / `SAP-8Å` / `Cys`
//! redox) auditing, `PROSS`/`SERp` rescue, multimer species/operon pairing, and PDB novelty
//! into a single fast pre-flight pass (`INV-AUDIT-NO-A3M-1`, `INV-AUDIT-DEVELOPABILITY-2`, `INV-AUDIT-PARITY-3`).

use super::colabfold::{
    ChainClusterHitCsr, boost_shared_quaternary_template_hits, extract_bracket_tag,
    hit_raw_accession_source, normalize_colabfold_template_id,
};
use super::{ConstructRescueReportDto, VaultService};
use crate::colabfold::{
    MAX_COLABFOLD_CHAINS, MAX_COLABFOLD_MSA_ROWS, MAX_COLABFOLD_QUERY_RESIDUES,
    ParalogPairingStrategy, ParsedFastaChain, SynthesizedMsaBundle, SynthesizedPairedMsa,
    count_paired_species_and_operons_from_hits,
};
use crate::reader::search::TransitiveClusterHit;
use crate::reader::{
    CladeConservationProfile, ClusterSelector, ColumnEpistasisReport, ConstructBatchRankEntry,
    ConstructFitnessSummary, EpistasisGatingMode, HoistedClusterEpistasisTable,
    HoistedConstructSuiteRequest, MAX_DMS_WINDOW_COLS, VaultSearchExt, WindowedDmsReport,
};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ChemicalDegradationSiteDto, CleavageMatureProfileDto,
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, IsoelectricBufferAuditDto, SolubleCoreCropDto,
    TerminalBoundaryCapAuditDto, compute_soluble_core_crop, evaluate_cleavage_and_mature_profile,
    evaluate_isoelectric_buffer_audit, evaluate_terminal_boundary_caps,
    scan_coil_gated_chemical_liabilities, signal_peptide_cleavage_pos,
};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    CentroidPos, ClusterId, ConstructDefect, EcNumber, QueryPos, Residue, SeqId,
    SubcellularLocation,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Soluble, zero-TM backup ortholog candidate from the same sequence cluster for one-click construct rescue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrthologBackupDto {
    pub seq_id: u32,
    pub accession: String,
    pub taxon_label: String,
    pub seq_len: usize,
    pub pct_id_to_centroid: u8,
    pub tm_helices: u8,
    pub gravy: f32,
    pub cys_count: u16,
    pub aliphatic_index: f32,
    pub sequence: String,
}

/// 3D surface aggregation (`SAP-8Å`) and cysteine redox (`Disulfide` vs. `ExposedFreeThiol`) summary for a construct chain.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChainSurfaceAuditDto {
    pub max_sap_8a: f32,
    pub surface_aggregation_patches: Vec<pvault_3d::SurfaceAggregationPatchDto>,
    pub disulfide_pairs: Vec<pvault_3d::DisulfideCysPairDto>,
    pub exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    pub buried_free_cysteines_count: u16,
}

/// Conserved MSA or cofactor-contact column defect detected on a construct chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstructColumnViolationDto {
    pub centroid_col: u16,
    pub centroid_col_1based: u16,
    pub conserved_residue: String,
    pub shannon_entropy_bits: f32,
    pub clade_occupancy: f32,
    pub in_cofactor_contact: bool,
    pub defect_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_pos_1based: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_residue: Option<String>,
}

/// Per-chain biophysics, wet-lab developability, topology, 3D surface, evolutionary fitness, and ortholog-rescue assessment.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChainViabilityDto {
    pub chain_index: usize,
    pub chain_id: u32,
    pub header: String,
    pub seq_len: usize,
    pub matched_accession: Option<String>,
    pub matched_seq_id: Option<u32>,
    pub cluster_id: Option<u32>,
    pub family_name: Option<String>,
    pub neff: f32,
    pub homolog_count: usize,
    pub has_signal_peptide: bool,
    pub signal_peptide_cleavage_pos: Option<u8>,
    pub tm_helices: u8,
    pub coiled_coils: u8,
    pub longest_idr: u8,
    pub max_hydro_19: f32,
    pub gravy: f32,
    pub cys_count: u16,
    pub aliphatic_index: f32,
    pub net_charge_ph74: f32,
    pub status: ConstructPreFlightStatus,
    pub liability_motifs: Vec<String>,
    pub compartment_hints: Vec<String>,
    pub cofactor_hints: Vec<String>,
    pub backup_orthologs: Vec<OrthologBackupDto>,
    pub cleavage_profile: CleavageMatureProfileDto,
    pub buffer_audit: IsoelectricBufferAuditDto,
    pub chemical_liabilities: Vec<ChemicalDegradationSiteDto>,
    pub boundary_cap_audit: TerminalBoundaryCapAuditDto,
    pub soluble_core_crop: SolubleCoreCropDto,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub violations: Vec<ConstructColumnViolationDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_fitness: Option<ConstructFitnessSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_audit: Option<ChainSurfaceAuditDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_rescue: Option<ConstructRescueReportDto>,
}

/// Experimental PDB assembly shared across query chains (co-complex novelty check).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedPdbAssemblyDto {
    pub pdb_id: String,
    pub matched_chains: Vec<usize>,
    pub template_accessions: Vec<String>,
    pub max_pct_id_1d: u8,
    pub max_tm_score: f32,
}

/// Structured table row emitted in [`ConstructAuditReportDto::diagnostics`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstructDiagnosticItemDto {
    pub severity: ConstructDiagnosticSeverity,
    pub category: ConstructDiagnosticCategory,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_header: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span_1based: Option<[u16; 2]>,
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remediation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_payload: Option<String>,
}

/// Unified Pre-Flight Construct Audit report returned across REST, CLI, MCP, Python SDK, and Web Workbench.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ConstructAuditReportDto {
    pub status: ConstructPreFlightStatus,
    pub error_count: usize,
    pub warning_count: usize,
    pub info_count: usize,
    pub pass_count: usize,
    pub intent: ConstructCompartmentIntent,
    pub novelty_status: String,
    pub paired_species_count: usize,
    pub operon_pair_count: usize,
    pub compartment_conflict: bool,
    pub compartment_summary: String,
    pub cofactor_summary: Vec<String>,
    pub shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    pub diagnostics: Vec<ConstructDiagnosticItemDto>,
    pub chains: Vec<ChainViabilityDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistasis_gating_mode: Option<EpistasisGatingMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistasis: Option<ColumnEpistasisReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_leaderboard: Option<Vec<ConstructBatchRankEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dms_window: Option<WindowedDmsReport>,
}

/// Alias preserving type-name ergonomics inside [`super::ColabFoldArchiveBundle`].
pub type ComplexViabilityReportDto = ConstructAuditReportDto;

/// Cohesive domain query specification for [`VaultService::audit_construct`].
#[derive(Clone, Debug)]
pub struct ConstructAuditQuery<'a> {
    pub fasta_or_seq: &'a str,
    pub cluster_selector: Option<ClusterSelector<'a>>,
    pub candidate_seqs: Option<&'a RoaringBitmap>,
    pub intent: ConstructCompartmentIntent,
    pub pairing_strategy: ParalogPairingStrategy,
    pub pass_mode: HomologSearchPassMode,
    pub top_k: usize,
    pub include_epistasis: bool,
    pub include_rescue: bool,
    pub batch_construct_seqs: Option<&'a [String]>,
    pub dms_span_1idx: Option<[u16; 2]>,
}

impl<'a> ConstructAuditQuery<'a> {
    /// Constructs a default fast pre-flight [`ConstructAuditQuery`] for `fasta_or_seq`.
    #[must_use]
    pub const fn new(fasta_or_seq: &'a str) -> Self {
        Self {
            fasta_or_seq,
            cluster_selector: None,
            candidate_seqs: None,
            intent: ConstructCompartmentIntent::Cytosolic,
            pairing_strategy: ParalogPairingStrategy::BestIdentity,
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            top_k: 16,
            include_epistasis: false,
            include_rescue: true,
            batch_construct_seqs: None,
            dms_span_1idx: None,
        }
    }
}

struct ChainVaultAnnotations {
    matched_accession: Option<String>,
    matched_seq_id: Option<u32>,
    cluster_id: Option<u32>,
    family_name: Option<String>,
    compartment_hints: Vec<String>,
}

struct ChainEvolutionaryAnd3dExtras {
    violations: Vec<ConstructColumnViolationDto>,
    construct_fitness: Option<ConstructFitnessSummary>,
    surface_audit: Option<ChainSurfaceAuditDto>,
    construct_rescue: Option<ConstructRescueReportDto>,
    exposed_3d_mask: Option<Vec<bool>>,
}

#[derive(Default)]
struct Chain3dSurfaceAndContacts {
    contact_positions: Vec<u16>,
    surface_audit: Option<ChainSurfaceAuditDto>,
    exposed_3d_mask: Option<Vec<bool>>,
    cached_active_hse: Option<Vec<pvault_3d::ResidueSpatialHotspot>>,
}

#[derive(Copy, Clone)]
pub(super) struct AuditCoreInput<'a> {
    pub(super) parsed_chains: &'a [ParsedFastaChain],
    pub(super) primary_clusters: &'a ChainClusterHitCsr,
    pub(super) primary_bundles: &'a [SynthesizedMsaBundle],
    pub(super) per_chain_hits: &'a [Vec<P3dStructuralSearchHitDto>],
    pub(super) paired_msa: Option<&'a SynthesizedPairedMsa>,
    pub(super) precomputed_paired_counts: Option<(usize, usize)>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) explicit_cid: Option<ClusterId>,
}

struct TolerantParsedChains {
    chains: Vec<ParsedFastaChain>,
    diagnostics: Vec<ConstructDiagnosticItemDto>,
}

impl<S: VaultStorage> VaultService<S> {
    /// Executes the unified fast pre-flight Construct Audit (`INV-AUDIT-NO-A3M-1`) without
    /// synthesizing `.a3m` member strings, environmental MSA expansions, `.cif` coordinates, or `.tar.gz` archives.
    pub fn audit_construct(
        &self,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        let mut parsed = parse_audit_chains_tolerant(query.fasta_or_seq);
        let explicit_cid = match query.cluster_selector {
            Some(sel) => Some(self.reader.resolve_cluster(sel)?),
            None => None,
        };

        if parsed.chains.is_empty()
            && let Some(cid) = explicit_cid
            && let Ok(profile) = self.reader.unpack_centroid_profile(cid)
            && !profile.residues.is_empty()
        {
            parsed.diagnostics.clear();
            parsed.chains.push(ParsedFastaChain {
                chain_id: 0,
                header: format!("cluster_{}_centroid", cid.get()),
                residues: profile.residues,
            });
        }

        if parsed.chains.is_empty() {
            return Ok(finalize_empty_audit_report(
                query.intent,
                parsed.diagnostics,
            ));
        }

        let primary_clusters = self.search_audit_chain_clusters(
            &parsed.chains,
            explicit_cid,
            query.pass_mode,
            query.candidate_seqs,
        )?;

        let mut per_chain_hits: Vec<Vec<P3dStructuralSearchHitDto>> =
            Vec::with_capacity(parsed.chains.len());
        if let Some(ref p3d) = self.structure_vault {
            let is_multimer = parsed.chains.len() >= 2;
            for (idx, chain) in parsed.chains.iter().enumerate() {
                let q_id = chain
                    .header
                    .split_ascii_whitespace()
                    .next()
                    .unwrap_or("query");
                per_chain_hits.push(self.resolve_audit_p3d_novelty_hits(
                    p3d,
                    q_id,
                    &chain.residues,
                    primary_clusters.hits_for_chain(idx),
                    is_multimer,
                ));
            }
            if is_multimer {
                boost_shared_quaternary_template_hits(&mut per_chain_hits);
            }
        }

        let paired_counts = if parsed.chains.len() >= 2 {
            let hit_slices: Vec<&[TransitiveClusterHit]> = (0..parsed.chains.len())
                .map(|idx| primary_clusters.hits_for_chain(idx))
                .collect();
            Some(count_paired_species_and_operons_from_hits(
                &self.reader,
                &hit_slices,
                query.pairing_strategy,
            ))
        } else {
            None
        };

        let mut report = self.build_construct_audit_report_core(AuditCoreInput {
            parsed_chains: &parsed.chains,
            primary_clusters: &primary_clusters,
            primary_bundles: &[],
            per_chain_hits: &per_chain_hits,
            paired_msa: None,
            precomputed_paired_counts: paired_counts,
            query,
            explicit_cid,
        })?;
        if !parsed.diagnostics.is_empty() {
            report.diagnostics.extend(parsed.diagnostics);
            recompute_report_counts_and_sort(&mut report);
        }

        Ok(report)
    }

    fn search_audit_chain_clusters(
        &self,
        parsed_chains: &[ParsedFastaChain],
        explicit_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ChainClusterHitCsr> {
        let mut clusters = ChainClusterHitCsr::with_chain_capacity(parsed_chains.len());
        let is_monomer = parsed_chains.len() == 1;
        for (idx, chain) in parsed_chains.iter().enumerate() {
            if chain.residues.is_empty() {
                anyhow::bail!("Query sequence cannot be empty");
            }
            if chain.residues.len() > MAX_COLABFOLD_QUERY_RESIDUES {
                anyhow::bail!(
                    "Query length ({}) exceeds maximum ({MAX_COLABFOLD_QUERY_RESIDUES})",
                    chain.residues.len()
                );
            }
            let mut forced_cid = (idx == 0 && is_monomer).then_some(explicit_cid).flatten();
            if forced_cid.is_none()
                && let Some(q_id) = chain.header.split_whitespace().next()
                && !q_id.is_empty()
                && let Some(sid) = self.reader.metadata().lookup_accession(q_id)
            {
                forced_cid = self.reader.index_view().cluster_id_for_seq(sid);
            }
            let mut matched = self.reader.search_audit_homologous_clusters(
                &chain.residues,
                forced_cid,
                pass_mode,
                candidate_seqs,
            );
            matched.truncate(512);
            clusters.push_chain_hits(matched);
        }
        Ok(clusters)
    }

    pub(super) fn build_construct_audit_report_core(
        &self,
        input: AuditCoreInput<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        let mut diagnostics = Vec::new();
        let mut chains = Vec::with_capacity(input.parsed_chains.len());
        let mut primary_hoisted: Option<HoistedClusterEpistasisTable> = None;
        let mut epistasis_gating_mode = None;
        let mut epistasis = None;

        for (idx, chain) in input.parsed_chains.iter().enumerate() {
            let forced_cid = (idx == 0).then_some(input.explicit_cid).flatten();
            let (chain_dto, chain_diags, hoisted_opt) = self.evaluate_single_chain_audit(
                idx,
                chain,
                input.primary_clusters.hits_for_chain(idx),
                input.primary_bundles.get(idx),
                input.query,
                forced_cid,
            );
            if idx == 0
                && let Some((gating, ep_rep, h_table)) = hoisted_opt
            {
                epistasis_gating_mode = Some(gating);
                if input.query.include_epistasis {
                    epistasis = Some(ep_rep);
                }
                primary_hoisted = Some(h_table);
            }
            diagnostics.extend(chain_diags);
            chains.push(chain_dto);
        }

        let (compartment_conflict, compartment_summary, paired_species_count, operon_pair_count) =
            self.evaluate_complex_pairing_and_compartments(
                &chains,
                input.paired_msa,
                input.precomputed_paired_counts,
                &mut diagnostics,
            );
        let cofactor_summary = Self::collect_complex_cofactors(&chains, &mut diagnostics);
        let (novelty_status, novelty_note, shared_pdb_assemblies) =
            Self::evaluate_stage5_pdb_novelty(input.parsed_chains.len(), input.per_chain_hits);
        append_novelty_diagnostics(
            &novelty_status,
            &novelty_note,
            &shared_pdb_assemblies,
            &mut diagnostics,
        );

        let (batch_leaderboard, dms_window) = Self::evaluate_optional_batch_and_dms(
            input.parsed_chains.first().map(|c| c.residues.as_slice()),
            primary_hoisted.as_ref(),
            input.query,
        )?;

        let mut report = ConstructAuditReportDto {
            status: ConstructPreFlightStatus::Pass,
            error_count: 0,
            warning_count: 0,
            info_count: 0,
            pass_count: 0,
            intent: input.query.intent,
            novelty_status,
            paired_species_count,
            operon_pair_count,
            compartment_conflict,
            compartment_summary,
            cofactor_summary,
            shared_pdb_assemblies,
            diagnostics,
            chains,
            epistasis_gating_mode,
            epistasis,
            batch_leaderboard,
            dms_window,
        };
        recompute_report_counts_and_sort(&mut report);
        Ok(report)
    }

    fn evaluate_single_chain_audit(
        &self,
        idx: usize,
        chain: &ParsedFastaChain,
        cluster_hits: &[TransitiveClusterHit],
        bundle_opt: Option<&SynthesizedMsaBundle>,
        query: &ConstructAuditQuery<'_>,
        forced_cid: Option<ClusterId>,
    ) -> (
        ChainViabilityDto,
        Vec<ConstructDiagnosticItemDto>,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let bio = BiophysicsSummaryDto::from_residues(&chain.residues);
        let matched_motifs = crate::prosite::scan_sequence_motifs(&chain.residues, None, false);
        let (liability_motifs, mut cofactor_hints, nglyc_spans) =
            partition_chain_motifs(&matched_motifs);

        let top_hit = cluster_hits.first();
        let mut annotations =
            self.resolve_chain_vault_annotations(chain, top_hit, &mut cofactor_hints);
        if let Some(cid) = forced_cid
            && annotations.cluster_id.is_none()
        {
            annotations.cluster_id = Some(cid.get());
            annotations.family_name = self
                .reader
                .family_for_cluster(cid)
                .map(|(_, name)| name.into_owned());
        }

        let (homolog_count, neff) = compute_chain_homolog_count_and_neff(cluster_hits, bundle_opt);
        let sp_cleavage_pos = signal_peptide_cleavage_pos(&chain.residues);
        let cleavage_profile = evaluate_cleavage_and_mature_profile(&chain.residues, query.intent);
        let mature_start_idx = usize::from(cleavage_profile.mature_start_1based.saturating_sub(1))
            .min(chain.residues.len());
        let mature_end_idx = usize::from(cleavage_profile.mature_end_1based)
            .min(chain.residues.len())
            .max(mature_start_idx);
        let mature_slice = chain
            .residues
            .get(mature_start_idx..mature_end_idx)
            .filter(|s| !s.is_empty())
            .unwrap_or(&chain.residues);
        let buffer_audit = evaluate_isoelectric_buffer_audit(mature_slice);
        let end_1based = u16::try_from(chain.residues.len())
            .unwrap_or(u16::MAX)
            .max(1);
        let boundary_cap_audit = evaluate_terminal_boundary_caps(
            &chain.residues,
            cleavage_profile.mature_start_1based.max(1),
            cleavage_profile.mature_end_1based.clamp(1, end_1based),
        );
        let soluble_core_crop = compute_soluble_core_crop(&chain.residues);

        let target_cid = forced_cid.or_else(|| annotations.cluster_id.and_then(ClusterId::new));
        let (evo_3d, hoisted_tuple) =
            self.evaluate_chain_evolutionary_and_3d(chain, target_cid, query);

        let chemical_liabilities = scan_coil_gated_chemical_liabilities(
            &chain.residues,
            evo_3d.exposed_3d_mask.as_deref(),
        );
        let backup_orthologs = top_hit
            .map(|h| self.collect_cluster_backup_orthologs(h, &chain.residues))
            .unwrap_or_default();

        let mut chain_dto = ChainViabilityDto {
            chain_index: idx,
            chain_id: u32::from(chain.chain_id.max(u16::try_from(idx + 1).unwrap_or(1))),
            header: chain.header.clone(),
            seq_len: chain.residues.len(),
            matched_accession: annotations.matched_accession,
            matched_seq_id: annotations.matched_seq_id,
            cluster_id: annotations.cluster_id,
            family_name: annotations.family_name,
            neff,
            homolog_count,
            has_signal_peptide: bio.has_signal_peptide,
            signal_peptide_cleavage_pos: sp_cleavage_pos,
            tm_helices: bio.tm_helices,
            coiled_coils: bio.coiled_coils,
            longest_idr: bio.longest_idr,
            max_hydro_19: bio.max_hydro_19,
            gravy: bio.gravy,
            cys_count: bio.cys_count,
            aliphatic_index: bio.aliphatic_index,
            net_charge_ph74: bio.net_charge_ph74,
            status: ConstructPreFlightStatus::Pass,
            liability_motifs,
            compartment_hints: annotations.compartment_hints,
            cofactor_hints,
            backup_orthologs,
            cleavage_profile,
            buffer_audit,
            chemical_liabilities,
            boundary_cap_audit,
            soluble_core_crop,
            violations: evo_3d.violations,
            construct_fitness: evo_3d.construct_fitness,
            surface_audit: evo_3d.surface_audit,
            construct_rescue: evo_3d.construct_rescue,
        };

        let chain_diags = build_single_chain_diagnostics(&chain_dto, query.intent, &nglyc_spans);
        let c_err = chain_diags
            .iter()
            .filter(|d| d.severity == ConstructDiagnosticSeverity::Error)
            .count();
        let c_warn = chain_diags
            .iter()
            .filter(|d| d.severity == ConstructDiagnosticSeverity::Warning)
            .count();
        chain_dto.status = ConstructPreFlightStatus::from_counts(c_err, c_warn);

        (chain_dto, chain_diags, hoisted_tuple)
    }

    fn evaluate_chain_evolutionary_and_3d(
        &self,
        chain: &ParsedFastaChain,
        target_cid: Option<ClusterId>,
        query: &ConstructAuditQuery<'_>,
    ) -> (
        ChainEvolutionaryAnd3dExtras,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let Some(cid) = target_cid else {
            return (
                ChainEvolutionaryAnd3dExtras {
                    violations: Vec::new(),
                    construct_fitness: None,
                    surface_audit: None,
                    construct_rescue: Some(ConstructRescueReportDto {
                        n_degron_audit: pvault_core::biophysics::evaluate_n_degron_audit(
                            &chain.residues,
                        ),
                        pross_rescue_mutations: Vec::new(),
                        serp_patches: Vec::new(),
                        rescue_note: Some(
                            "No matched homologous cluster in active vault; 3D PROSS/SERp rescue omitted."
                                .to_owned(),
                        ),
                    }),
                    exposed_3d_mask: None,
                },
                None,
            );
        };

        let top_k = query.top_k.clamp(1, 32);
        let Ok((clade_profile, hoisted, precomputed_3d)) = self
            .build_hoisted_epistasis_table_with_clade_and_3d(
                ClusterSelector::ById(cid),
                query.candidate_seqs,
                48,
                top_k,
            )
        else {
            return (
                ChainEvolutionaryAnd3dExtras {
                    violations: Vec::new(),
                    construct_fitness: None,
                    surface_audit: None,
                    construct_rescue: None,
                    exposed_3d_mask: None,
                },
                None,
            );
        };

        let construct_fitness = hoisted.evaluate_construct_residues(&chain.residues);
        let surf_ctx =
            Self::compute_chain_3d_surface_and_contacts(precomputed_3d.as_ref(), &chain.residues);
        let violations = Self::collect_chain_column_violations(
            &hoisted.centroid_residues,
            &chain.residues,
            &clade_profile,
            &surf_ctx.contact_positions,
        );
        let construct_rescue = query.include_rescue.then(|| {
            Self::evaluate_construct_rescue_report_with_3d(
                &chain.residues,
                &clade_profile,
                &hoisted,
                precomputed_3d.as_ref(),
                surf_ctx.cached_active_hse.as_deref(),
                (8, 4),
            )
        });
        let gating = hoisted.gating_mode;
        let ep_rep = hoisted.epistasis_report.clone();
        (
            ChainEvolutionaryAnd3dExtras {
                violations,
                construct_fitness: Some(construct_fitness),
                surface_audit: surf_ctx.surface_audit,
                construct_rescue,
                exposed_3d_mask: surf_ctx.exposed_3d_mask,
            },
            Some((gating, ep_rep, hoisted)),
        )
    }

    fn compute_chain_3d_surface_and_contacts(
        precomputed_3d: Option<&super::discovery::PrecomputedCluster3d>,
        construct_residues: &[Residue],
    ) -> Chain3dSurfaceAndContacts {
        let Some(p3d_ctx) = precomputed_3d else {
            return Chain3dSurfaceAndContacts::default();
        };
        let active_seq = p3d_ctx.active_3d_residues();
        let atoms0 = &p3d_ctx.atoms0;
        let use_construct_seq = construct_residues.len() == atoms0.len();
        let seq_for_audit = if use_construct_seq {
            construct_residues
        } else {
            active_seq
        };
        let (per_res, s) =
            pvault_3d::compute_spatial_conservation_hse_and_sap(atoms0, Some(seq_for_audit), None);
        let exposed_mask = (per_res.len() == construct_residues.len()).then(|| {
            per_res
                .iter()
                .map(|r| r.hse_up <= pvault_3d::SURFACE_LIABILITY_HSE_UP_MAX)
                .collect()
        });
        let surf = ChainSurfaceAuditDto {
            max_sap_8a: s.max_sap_8a,
            surface_aggregation_patches: s.surface_aggregation_patches,
            disulfide_pairs: s.disulfide_pairs,
            exposed_free_cysteines: s.exposed_free_cysteines,
            buried_free_cysteines_count: s.buried_free_cysteines_count,
        };
        Chain3dSurfaceAndContacts {
            contact_positions: p3d_ctx.resolved_3d.cofactor_contact_positions.clone(),
            surface_audit: Some(surf),
            exposed_3d_mask: exposed_mask,
            cached_active_hse: Some(per_res),
        }
    }

    fn collect_chain_column_violations(
        centroid_res: &[Residue],
        construct_res: &[Residue],
        clade_profile: &CladeConservationProfile,
        contact_positions: &[u16],
    ) -> Vec<ConstructColumnViolationDto> {
        let Some((aligned_cols, span_meta, mut all_violations)) =
            crate::reader::viewport::evaluate_pinned_query_violations(
                centroid_res,
                construct_res,
                clade_profile,
            )
        else {
            return Vec::new();
        };
        let start_q_0 = span_meta.map_or(0u16, |s| s.aligned_start_1based.get().saturating_sub(1));
        for &c_idx in contact_positions {
            if all_violations.iter().any(|v| v.centroid_col.0 == c_idx) {
                continue;
            }
            let (Some(col_stat), Some(&aligned_b)) = (
                clade_profile.columns.get(c_idx as usize),
                aligned_cols.get(c_idx as usize),
            ) else {
                continue;
            };
            let defect = if aligned_b == b'-' {
                Some(ConstructDefect::Deleted)
            } else if let Some(actual) = Residue::from_ascii(aligned_b)
                && actual != col_stat.dominant_residue
            {
                let non_gaps_before = aligned_cols[..c_idx as usize]
                    .iter()
                    .filter(|&&b| b != b'-')
                    .count();
                let q_pos =
                    start_q_0.saturating_add(u16::try_from(non_gaps_before).unwrap_or(u16::MAX));
                Some(ConstructDefect::Substituted {
                    query_pos: QueryPos(q_pos),
                    actual,
                })
            } else {
                None
            };
            if let Some(defect) = defect {
                all_violations.push(crate::reader::ConstructViolation {
                    centroid_col: CentroidPos(c_idx),
                    conserved_residue: col_stat.dominant_residue,
                    defect,
                    shannon_entropy_bits: col_stat.shannon_entropy_bits,
                    clade_occupancy: col_stat.occupancy,
                });
            }
        }
        all_violations.sort_by_key(|v| {
            (
                contact_positions.binary_search(&v.centroid_col.0).is_err(),
                v.centroid_col.0,
            )
        });
        all_violations
            .into_iter()
            .take(16)
            .map(|v| {
                let (defect_kind, query_pos_1based, actual_residue) = match v.defect {
                    ConstructDefect::Deleted => ("deleted".to_owned(), None, None),
                    ConstructDefect::Substituted { query_pos, actual } => (
                        "substituted".to_owned(),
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
                    in_cofactor_contact: contact_positions.binary_search(&v.centroid_col.0).is_ok(),
                    defect_kind,
                    query_pos_1based,
                    actual_residue,
                }
            })
            .collect()
    }

    fn evaluate_optional_batch_and_dms(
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
        let Some(h_table) = hoisted else {
            return Ok((None, None));
        };
        let dms_top_k = query
            .top_k
            .max(1)
            .min(usize::from(MAX_DMS_WINDOW_COLS) * 19);
        let suite = h_table.evaluate_suite(&HoistedConstructSuiteRequest {
            base_residues,
            include_single_fitness: false,
            batch_construct_seqs: query.batch_construct_seqs,
            dms_span_1idx: query.dms_span_1idx,
            dms_top_k,
        })?;
        Ok((suite.batch_leaderboard, suite.dms_window))
    }

    fn resolve_chain_vault_annotations(
        &self,
        chain: &ParsedFastaChain,
        top_hit: Option<&TransitiveClusterHit>,
        cofactor_hints: &mut Vec<String>,
    ) -> ChainVaultAnnotations {
        let meta = self.reader.metadata();
        let mut matched_accession = None;
        let mut matched_seq_id = None;
        let mut cluster_id = None;
        let mut family_name = None;
        let mut compartment_hints = Vec::new();
        if let Some(sub) = extract_bracket_tag(&chain.header, "SUBCELL=") {
            compartment_hints.push(sub);
        }
        if let Some(ec) = EcNumber::extract_from_description(&chain.header) {
            let ec_tag = format!("EC {}", ec.as_str());
            if !cofactor_hints.contains(&ec_tag) {
                cofactor_hints.push(ec_tag);
            }
        }
        if let Some(cf) = extract_bracket_tag(&chain.header, "COFACTOR=")
            && !cofactor_hints.contains(&cf)
        {
            cofactor_hints.push(cf);
        }

        if let Some(hit) = top_hit {
            let sid = hit.centroid_seq_id;
            matched_seq_id = Some(sid.get());
            cluster_id = Some(hit.cluster_id.get());
            family_name = self
                .reader
                .family_for_cluster(hit.cluster_id)
                .map(|(_, name)| name.into_owned());
            if let Ok((acc, desc)) = meta.get_header(sid) {
                matched_accession = Some(acc);
                if compartment_hints.is_empty() {
                    for loc in SubcellularLocation::ALL {
                        if meta.bitmap_for_location(loc).contains(sid.get()) {
                            compartment_hints.push(loc.as_str().to_owned());
                        }
                    }
                    if compartment_hints.is_empty()
                        && let Some(sub) = extract_bracket_tag(&desc, "SUBCELL=")
                    {
                        compartment_hints.push(sub);
                    }
                }
                if let Some(ec) = EcNumber::extract_from_description(&desc)
                    .map(|e| e.as_str().to_owned())
                    .or_else(|| extract_bracket_tag(&desc, "EC="))
                {
                    let ec_tag = format!("EC {ec}");
                    if !cofactor_hints.contains(&ec_tag) {
                        cofactor_hints.push(ec_tag);
                    }
                }
                if let Some(cf) = extract_bracket_tag(&desc, "COFACTOR=")
                    && !cofactor_hints.contains(&cf)
                {
                    cofactor_hints.push(cf);
                }
            }
        }
        ChainVaultAnnotations {
            matched_accession,
            matched_seq_id,
            cluster_id,
            family_name,
            compartment_hints,
        }
    }

    fn collect_cluster_backup_orthologs(
        &self,
        top_hit: &TransitiveClusterHit,
        query_residues: &[Residue],
    ) -> Vec<OrthologBackupDto> {
        let view = self.reader.index_view();
        let meta = self.reader.metadata();
        let range = view.cluster_seq_id_range(top_hit.cluster_id);
        if range.is_empty() {
            return Vec::new();
        }
        let mut cluster_cache = None;
        let mut seq_scratch = Vec::new();
        let mut raw_candidates = Vec::new();
        for raw_sid in range.take(24) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if self
                .reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut seq_scratch)
                .is_err()
                || seq_scratch == query_residues
            {
                continue;
            }
            let bio = BiophysicsSummaryDto::from_residues(&seq_scratch);
            if bio.tm_helices > 0 || bio.gravy > 0.15 {
                continue;
            }
            let pct_id_to_centroid = view.seq_entry(sid).map_or(100, |e| e.pct_id_to_centroid);
            let sequence: String = seq_scratch
                .iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect();
            raw_candidates.push((sid, pct_id_to_centroid, bio, sequence));
        }
        raw_candidates.sort_by(|a, b| {
            a.2.tm_helices
                .cmp(&b.2.tm_helices)
                .then_with(|| a.2.cys_count.cmp(&b.2.cys_count))
                .then_with(|| a.2.gravy.total_cmp(&b.2.gravy))
                .then_with(|| b.1.cmp(&a.1))
        });
        raw_candidates
            .into_iter()
            .take(3)
            .map(|(sid, pct_id_to_centroid, bio, sequence)| {
                let raw_sid = sid.get();
                let (accession, desc) = meta
                    .get_header(sid)
                    .unwrap_or_else(|_| (format!("seq_{raw_sid}"), String::new()));
                let taxon_label = meta
                    .seq_tax_id(sid)
                    .map(|tid| meta.taxon_display_label(tid))
                    .or_else(|| extract_bracket_tag(&desc, "OS="))
                    .unwrap_or_else(|| "Homolog".to_owned());
                OrthologBackupDto {
                    seq_id: raw_sid,
                    accession,
                    taxon_label,
                    seq_len: sequence.len(),
                    pct_id_to_centroid,
                    tm_helices: bio.tm_helices,
                    gravy: bio.gravy,
                    cys_count: bio.cys_count,
                    aliphatic_index: bio.aliphatic_index,
                    sequence,
                }
            })
            .collect()
    }

    fn evaluate_complex_pairing_and_compartments(
        &self,
        chains: &[ChainViabilityDto],
        paired_msa: Option<&SynthesizedPairedMsa>,
        precomputed_paired_counts: Option<(usize, usize)>,
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) -> (bool, String, usize, usize) {
        if chains.len() <= 1 {
            return (
                false,
                "Monomer target (inter-chain pairing and compartment cross-check not applicable)."
                    .to_owned(),
                0,
                0,
            );
        }
        let (paired_species_count, operon_pair_count) = precomputed_paired_counts
            .unwrap_or_else(|| self.count_paired_and_operon_rows(paired_msa));

        let has_intracellular = chains.iter().any(|c| {
            c.compartment_hints.iter().any(|loc| {
                let l = loc.to_ascii_lowercase();
                l.contains("cytoplasm") || l.contains("cytosol") || l.contains("nucleus")
            })
        });
        let has_extracellular = chains.iter().any(|c| {
            c.compartment_hints.iter().any(|loc| {
                let l = loc.to_ascii_lowercase();
                l.contains("secreted") || l.contains("extracellular") || l.contains("periplasm")
            })
        });

        if has_intracellular && has_extracellular {
            let msg = "Compartment mismatch across chains (intracellular cytoplasm/nucleus vs. secreted/extracellular); verify biological co-localization.".to_owned();
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Error,
                category: ConstructDiagnosticCategory::MultimerCoEvolution,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "MULTIMER_COMPARTMENT_CONFLICT".to_owned(),
                message: msg.clone(),
                remediation: Some(
                    "Verify that all chains co-localize in the same subcellular compartment or crop extracellular chains to interacting cytosolic domains.".to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            });
            return (true, msg, paired_species_count, operon_pair_count);
        }

        if paired_species_count == 0 {
            let msg = "0 shared species found across chains in taxonomic pairing index; chains may not co-evolve in the same organism.".to_owned();
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: ConstructDiagnosticCategory::MultimerCoEvolution,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "MULTIMER_ZERO_PAIRED_SPECIES".to_owned(),
                message: msg.clone(),
                remediation: Some(
                    "Verify that chains form a biological complex in a shared taxon or audit against a wider taxonomic vault (e.g., UniRef30).".to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            });
            (false, msg, 0, 0)
        } else {
            let msg = format!(
                "{paired_species_count} species-paired ortholog rows ({operon_pair_count} operon-proximal pairs, rank delta <= 10)."
            );
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Info,
                category: ConstructDiagnosticCategory::MultimerCoEvolution,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "MULTIMER_SPECIES_PAIRING".to_owned(),
                message: msg.clone(),
                remediation: None,
                action_kind: None,
                action_payload: None,
            });
            (false, msg, paired_species_count, operon_pair_count)
        }
    }

    fn count_paired_and_operon_rows(
        &self,
        paired_msa: Option<&SynthesizedPairedMsa>,
    ) -> (usize, usize) {
        let Some(p) = paired_msa else {
            return (0, 0);
        };
        let meta = self.reader.metadata();
        let operon_cnt = p
            .rows
            .iter()
            .filter(|row| {
                row.member_seq_ids.len() >= 2
                    && row.member_seq_ids.windows(2).all(|w| {
                        let ra = meta.accession_rank(w[0]).unwrap_or_else(|| w[0].get());
                        let rb = meta.accession_rank(w[1]).unwrap_or_else(|| w[1].get());
                        ra.abs_diff(rb) <= 10 || w[0].get().abs_diff(w[1].get()) <= 10
                    })
            })
            .count();
        (p.rows.len(), operon_cnt)
    }

    fn collect_complex_cofactors(
        chains: &[ChainViabilityDto],
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) -> Vec<String> {
        let mut all_cofactors = Vec::new();
        for c in chains {
            for cf in &c.cofactor_hints {
                if !all_cofactors.contains(cf) {
                    all_cofactors.push(cf.clone());
                }
            }
        }
        if !all_cofactors.is_empty() {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Info,
                category: ConstructDiagnosticCategory::ChemicalLiability,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "COFACTOR_SUPPLEMENTATION_HINT".to_owned(),
                message: format!(
                    "Annotated cofactor / catalytic hints: {}.",
                    all_cofactors.join(", ")
                ),
                remediation: Some(
                    "Supplement expression media and lysis/purification buffers with required metal ions or prosthetic cofactors.".to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            });
        }
        all_cofactors
    }

    pub(super) fn evaluate_stage5_pdb_novelty(
        num_chains: usize,
        per_chain_hits: &[Vec<P3dStructuralSearchHitDto>],
    ) -> (String, String, Vec<SharedPdbAssemblyDto>) {
        if num_chains <= 1 {
            return Self::evaluate_monomer_pdb_novelty(
                per_chain_hits.first().map_or(&[], Vec::as_slice),
            );
        }
        let mut by_stem: BTreeMap<String, SharedPdbAssemblyDto> = BTreeMap::new();
        for (chain_idx, hits) in per_chain_hits.iter().enumerate() {
            for hit in hits {
                let stem =
                    normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id);
                if stem.len() != 4 {
                    continue;
                }
                let entry = by_stem
                    .entry(stem.to_ascii_uppercase())
                    .or_insert_with_key(|pdb_id| SharedPdbAssemblyDto {
                        pdb_id: pdb_id.clone(),
                        matched_chains: Vec::new(),
                        template_accessions: Vec::new(),
                        max_pct_id_1d: 0,
                        max_tm_score: 0.0,
                    });
                if !entry.matched_chains.contains(&chain_idx) {
                    entry.matched_chains.push(chain_idx);
                }
                if !entry.template_accessions.contains(&hit.accession) {
                    entry.template_accessions.push(hit.accession.clone());
                }
                entry.max_pct_id_1d = entry.max_pct_id_1d.max(hit.pct_id_1d);
                entry.max_tm_score = entry.max_tm_score.max(hit.tm_score);
            }
        }
        let mut shared: Vec<SharedPdbAssemblyDto> = by_stem
            .into_values()
            .filter(|a| a.matched_chains.len() >= 2)
            .collect();
        shared.sort_by(|a, b| {
            b.matched_chains
                .len()
                .cmp(&a.matched_chains.len())
                .then_with(|| b.max_pct_id_1d.cmp(&a.max_pct_id_1d))
                .then_with(|| b.max_tm_score.total_cmp(&a.max_tm_score))
        });
        shared.truncate(8);

        if let Some(top) = shared.first() {
            if top.matched_chains.len() == num_chains && top.max_pct_id_1d >= 70 {
                (
                    "already_solved".to_owned(),
                    format!(
                        "Experimental PDB co-complex {} already spans all {} chains at {}% max sequence identity.",
                        top.pdb_id, num_chains, top.max_pct_id_1d
                    ),
                    shared,
                )
            } else {
                (
                    "homolog_complex_known".to_owned(),
                    format!(
                        "{} homologous multi-chain PDB complex(es) found (top: {} spanning {}/{} chains at {}% max identity).",
                        shared.len(),
                        top.pdb_id,
                        top.matched_chains.len(),
                        num_chains,
                        top.max_pct_id_1d
                    ),
                    shared,
                )
            }
        } else {
            (
                "novel_complex".to_owned(),
                "No shared experimental PDB assembly spans multiple query chains (novel quaternary interface candidate).".to_owned(),
                shared,
            )
        }
    }

    fn evaluate_monomer_pdb_novelty(
        hits: &[P3dStructuralSearchHitDto],
    ) -> (String, String, Vec<SharedPdbAssemblyDto>) {
        let mut assemblies = Vec::new();
        for hit in hits {
            let stem = normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() != 4 {
                continue;
            }
            let pdb_id = stem.to_ascii_uppercase();
            if assemblies
                .iter()
                .any(|a: &SharedPdbAssemblyDto| a.pdb_id == pdb_id)
            {
                continue;
            }
            assemblies.push(SharedPdbAssemblyDto {
                pdb_id,
                matched_chains: vec![0],
                template_accessions: vec![hit.accession.clone()],
                max_pct_id_1d: hit.pct_id_1d,
                max_tm_score: hit.tm_score,
            });
            if assemblies.len() >= 3 {
                break;
            }
        }
        if let Some(top) = assemblies.first() {
            if top.max_pct_id_1d >= 85 {
                (
                    "already_solved".to_owned(),
                    format!(
                        "Experimental PDB structure {} already covers monomer at {}% sequence identity.",
                        top.pdb_id, top.max_pct_id_1d
                    ),
                    assemblies,
                )
            } else {
                (
                    "homolog_complex_known".to_owned(),
                    format!(
                        "Homologous experimental PDB template {} available ({}% sequence identity).",
                        top.pdb_id, top.max_pct_id_1d
                    ),
                    assemblies,
                )
            }
        } else {
            (
                "novel_monomer".to_owned(),
                "No close experimental PDB template found in .p3d structure vault.".to_owned(),
                assemblies,
            )
        }
    }
}

fn partition_chain_motifs(
    matched_motifs: &[crate::prosite::MatchedCatalogMotifDto],
) -> (Vec<String>, Vec<String>, Vec<[u16; 2]>) {
    let mut liability_motifs = Vec::new();
    let mut cofactor_hints = Vec::new();
    let mut nglyc_spans = Vec::new();
    for m in matched_motifs {
        if m.handle == "ASN_GLYCOSYLATION" {
            for sp in &m.spans {
                nglyc_spans.push([sp.start_pos, sp.end_pos]);
            }
        }
        if matches!(
            m.category,
            crate::prosite::MotifCategory::ConstructLiability
                | crate::prosite::MotifCategory::ProteaseCleavage
        ) {
            liability_motifs.push(format!("@{} ({})", m.handle, m.name));
        } else if matches!(m.category, crate::prosite::MotifCategory::CofactorMetal)
            && !cofactor_hints.contains(&m.name)
        {
            cofactor_hints.push(m.name.clone());
        }
    }
    (liability_motifs, cofactor_hints, nglyc_spans)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "MSA cluster and row counts are bounded by 16_384, well within f32 exact mantissa"
)]
fn compute_chain_homolog_count_and_neff(
    cluster_hits: &[TransitiveClusterHit],
    bundle_opt: Option<&SynthesizedMsaBundle>,
) -> (usize, f32) {
    if let Some(b) = bundle_opt {
        let count = b.member_rows.len();
        let raw = 1.0 + (b.matched_clusters.len() as f32) + (count as f32) * 0.35;
        return (count, (raw * 10.0).round() / 10.0);
    }
    if cluster_hits.is_empty() {
        return (0, 1.0);
    }
    let total_members = cluster_hits
        .iter()
        .map(|h| h.member_count as usize)
        .sum::<usize>()
        .min(MAX_COLABFOLD_MSA_ROWS as usize);
    let raw = 1.0 + (cluster_hits.len() as f32) + (total_members.min(1_024) as f32) * 0.35;
    (total_members, (raw * 10.0).round() / 10.0)
}

fn build_single_chain_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    nglyc_spans: &[[u16; 2]],
) -> Vec<ConstructDiagnosticItemDto> {
    let mut out = Vec::new();
    append_chain_cleavage_tag_diagnostics(chain, &mut out);
    append_chain_nterm_and_cap_diagnostics(chain, intent, &mut out);
    append_chain_signal_and_tm_diagnostics(chain, intent, &mut out);
    append_chain_disorder_and_gravy_diagnostics(chain, intent, &mut out);
    append_chain_buffer_and_chemical_diagnostics(chain, intent, nglyc_spans, &mut out);
    append_chain_surface_and_cys_diagnostics(chain, intent, &mut out);
    append_chain_evolutionary_diagnostics(chain, &mut out);
    out
}

fn append_chain_cleavage_tag_diagnostics(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cp = &chain.cleavage_profile;
    if !cp.detected_tags.is_empty() || cp.protease_site.is_some() {
        let mut parts = cp.detected_tags.clone();
        if let Some(ref ps) = cp.protease_site {
            parts.push(format!("{ps} cleavage"));
        }
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([cp.mature_start_1based, cp.mature_end_1based]),
            code: "CLEAVABLE_TAG_DETECTED".to_owned(),
            message: format!(
                "Detected {} (expressed {} aa, {:.1} kDa, pI {:.2} -> mature {}..={} [{} aa], {:.1} kDa, pI {:.2}, A280 = {} M^-1 cm^-1).",
                parts.join(" + "),
                cp.expressed_len,
                cp.expressed_mw_da / 1000.0,
                cp.expressed_pi,
                cp.mature_start_1based,
                cp.mature_end_1based,
                cp.mature_len,
                cp.mature_mw_da / 1000.0,
                cp.mature_pi,
                cp.mature_a280_molar,
            ),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
    if cp.nt_pyroglutamate_risk {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([cp.mature_start_1based, cp.mature_start_1based]),
            code: "NEO_NTERM_PYROGLUTAMATE".to_owned(),
            message: format!(
                "Post-cleavage neo-N-terminus is '{}' (residue {}); spontaneous cyclization to pyroglutamate causes -17/-18 Da mass and charge heterogeneity.",
                cp.neo_n_terminus, cp.mature_start_1based
            ),
            remediation: Some(
                "Insert a Gly-Ser spacer after the protease site or mutate the neo-N-terminal Gln/Glu."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
}

fn append_chain_nterm_and_cap_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cp = &chain.cleavage_profile;
    let missing_met = intent == ConstructCompartmentIntent::Cytosolic
        && cp.detected_tags.is_empty()
        && !chain.has_signal_peptide
        && cp.mature_n_degron.first_residue != 'M'
        && cp.mature_n_degron.first_residue != '-';
    if missing_met {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([1, 1]),
            code: "MISSING_INITIATOR_MET".to_owned(),
            message: format!(
                "Un-tagged cytosolic construct begins with '{}' instead of initiator Met1.",
                cp.mature_n_degron.first_residue
            ),
            remediation: Some(
                "Prepend initiator Met1 (or an N-terminal His6-TEV / His6-SUMO tag) for direct cytosolic translation."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    let nd = &cp.mature_n_degron;
    let degron_risk =
        nd.ecoli_direct.tier.is_destabilizing() || nd.eukaryotic_direct.tier.is_destabilizing();
    if degron_risk {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([
                cp.mature_start_1based,
                cp.mature_start_1based.saturating_add(1).min(cp.mature_end_1based),
            ]),
            code: "N_DEGRON_HALF_LIFE_RISK".to_owned(),
            message: format!(
                "Exposed N-terminus ('{}{}') triggers N-degron proteolysis (E. coli t1/2: {}, Eukaryotic t1/2: {}).",
                nd.first_residue,
                nd.penultimate_residue,
                nd.ecoli_direct.estimated_half_life,
                nd.eukaryotic_direct.estimated_half_life,
            ),
            remediation: Some(nd.recommendation.clone()),
            action_kind: None,
            action_payload: None,
        });
    } else if !missing_met && !cp.nt_pyroglutamate_risk {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Pass,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([
                cp.mature_start_1based,
                cp.mature_start_1based.saturating_add(1).min(cp.mature_end_1based),
            ]),
            code: "N_TERM_HALF_LIFE_PASS".to_owned(),
            message: format!(
                "Stabilizing N-terminus ('{}{}'): E. coli t1/2 {}, Eukaryotic t1/2 {} (no pyroglutamate cyclization risk).",
                nd.first_residue,
                nd.penultimate_residue,
                nd.ecoli_direct.estimated_half_life,
                nd.eukaryotic_direct.estimated_half_life,
            ),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
    append_chain_boundary_cap_diagnostic(chain, out);
}

fn append_chain_boundary_cap_diagnostic(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cap = &chain.boundary_cap_audit;
    if cap.has_cap_defect() {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([cap.snapped_start_1based, cap.snapped_end_1based]),
            code: "TERMINAL_BOUNDARY_CAP".to_owned(),
            message: cap.boundary_note.clone().unwrap_or_else(|| {
                "Terminal boundary cuts inside structured/hydrophobic segment.".to_owned()
            }),
            remediation: Some(format!(
                "Snap construct boundaries to loop-capped range {}..={}.",
                cap.snapped_start_1based, cap.snapped_end_1based
            )),
            action_kind: Some("crop_core".to_owned()),
            action_payload: Some(format!(
                "{}:{}",
                cap.snapped_start_1based, cap.snapped_end_1based
            )),
        });
    } else {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Pass,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([cap.snapped_start_1based, cap.snapped_end_1based]),
            code: "TERMINAL_BOUNDARY_CAP_PASS".to_owned(),
            message: format!(
                "N/C-terminal boundaries ({}..={}) are cleanly loop-capped without hydrophobic overhang.",
                cap.snapped_start_1based, cap.snapped_end_1based
            ),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
}

fn append_chain_signal_and_tm_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    append_chain_signal_diagnostics(chain, intent, out);
    append_chain_tm_diagnostics(chain, intent, out);
}

fn append_chain_signal_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(sp_end) = chain.signal_peptide_cleavage_pos {
        let next_start = u16::from(sp_end).saturating_add(1);
        let end_pos = u16::try_from(chain.seq_len).unwrap_or(u16::MAX);
        match intent {
            ConstructCompartmentIntent::Cytosolic => {
                out.push(ConstructDiagnosticItemDto {
                    severity: ConstructDiagnosticSeverity::Warning,
                    category: ConstructDiagnosticCategory::TopologyAndIntent,
                    chain_index: Some(chain.chain_index),
                    chain_header: Some(chain.header.clone()),
                    span_1based: Some([1, u16::from(sp_end)]),
                    code: "SIGNAL_PEPTIDE_IN_CYTOSOLIC".to_owned(),
                    message: format!(
                        "Cleavable N-terminal signal peptide (1..{sp_end}) retained under Cytosolic intent; uncleaved hydrophobic leader drives inclusion-body aggregation."
                    ),
                    remediation: Some(format!(
                        "Strip N-terminal signal peptide (crop to {next_start}..={end_pos}) or switch compartment intent to Secreted."
                    )),
                    action_kind: Some("strip_signal".to_owned()),
                    action_payload: Some(format!("{next_start}:{end_pos}")),
                });
            }
            ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane => {
                out.push(ConstructDiagnosticItemDto {
                    severity: ConstructDiagnosticSeverity::Info,
                    category: ConstructDiagnosticCategory::TopologyAndIntent,
                    chain_index: Some(chain.chain_index),
                    chain_header: Some(chain.header.clone()),
                    span_1based: Some([1, u16::from(sp_end)]),
                    code: "SIGNAL_PEPTIDE_DETECTED".to_owned(),
                    message: format!(
                        "Cleavable N-terminal secretory signal peptide detected (1..{sp_end}); mature polypeptide begins at residue {next_start}."
                    ),
                    remediation: None,
                    action_kind: None,
                    action_payload: None,
                });
            }
        }
    }
}

fn make_chain_pass_diagnostic(
    chain: &ChainViabilityDto,
    category: ConstructDiagnosticCategory,
    span_1based: Option<[u16; 2]>,
    code: &str,
    message: String,
) -> ConstructDiagnosticItemDto {
    let resolved_span = span_1based.or_else(|| {
        let cp = &chain.cleavage_profile;
        (cp.mature_end_1based >= cp.mature_start_1based && cp.mature_end_1based >= 1)
            .then_some([cp.mature_start_1based, cp.mature_end_1based])
    });
    ConstructDiagnosticItemDto {
        severity: ConstructDiagnosticSeverity::Pass,
        category,
        chain_index: Some(chain.chain_index),
        chain_header: Some(chain.header.clone()),
        span_1based: resolved_span,
        code: code.to_owned(),
        message,
        remediation: None,
        action_kind: None,
        action_payload: None,
    }
}

fn append_chain_tm_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let crop = &chain.soluble_core_crop;
    let crop_payload = crop.crop_applied.then(|| {
        format!(
            "{}:{}",
            crop.recommended_start_pos, crop.recommended_end_pos
        )
    });
    let span = Some([crop.recommended_start_pos, crop.recommended_end_pos]);
    let cat = ConstructDiagnosticCategory::TopologyAndIntent;
    match (intent, chain.tm_helices) {
        (ConstructCompartmentIntent::Cytosolic, tm) if tm >= 1 => {
            let rem = if crop.crop_applied {
                format!(
                    "Crop to soluble ectodomain/cytosolic core ({}..={}) or switch compartment intent to Membrane.",
                    crop.recommended_start_pos, crop.recommended_end_pos
                )
            } else {
                "Switch compartment intent to Membrane (detergent/nanodisc) or swap to a soluble backup ortholog."
                    .to_owned()
            };
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Error,
                category: cat,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: span,
                code: "TM_IN_CYTOSOLIC".to_owned(),
                message: format!(
                    "{tm} transmembrane helix/helices detected (19-aa Kyte-Doolittle >= 1.60) under Cytosolic expression intent."
                ),
                remediation: Some(rem),
                action_kind: crop.crop_applied.then(|| "crop_core".to_owned()),
                action_payload: crop_payload,
            });
        }
        (ConstructCompartmentIntent::Secreted, tm) if tm >= 1 => {
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: cat,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: span,
                code: "TM_ANCHOR_IN_SECRETED".to_owned(),
                message: format!(
                    "{tm} mature-chain transmembrane anchor(s) detected under Secreted intent; construct will remain membrane-tethered."
                ),
                remediation: Some(format!(
                    "Truncate transmembrane anchor to soluble ectodomain ({}..={}) for secreted expression.",
                    crop.recommended_start_pos, crop.recommended_end_pos
                )),
                action_kind: crop.crop_applied.then(|| "crop_core".to_owned()),
                action_payload: crop_payload,
            });
        }
        (ConstructCompartmentIntent::Membrane, 0) => {
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: cat,
                chain_index: Some(chain.chain_index),
                chain_header: Some(chain.header.clone()),
                span_1based: None,
                code: "NO_TM_IN_MEMBRANE_INTENT".to_owned(),
                message: "0 transmembrane helices detected under Membrane intent; sequence has a soluble globular hydropathy profile.".to_owned(),
                remediation: Some("Switch compartment intent to Cytosolic or Secreted.".to_owned()),
                action_kind: Some("switch_intent".to_owned()),
                action_payload: Some("cytosolic".to_owned()),
            });
        }
        (ConstructCompartmentIntent::Membrane, tm) => out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            None,
            "TM_TOPOLOGY_CONFIRMED",
            format!("{tm} transmembrane helix/helices confirmed for Membrane expression intent (max 19-aa hydropathy = {:+.2}).", chain.max_hydro_19),
        )),
        (ConstructCompartmentIntent::Cytosolic, 0) if !chain.has_signal_peptide => out.push(
            make_chain_pass_diagnostic(
                chain,
                cat,
                None,
                "CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS",
                format!("0 transmembrane helices (max 19-aa hydropathy = {:+.2} < 1.60) and no secretory leader under Cytosolic intent.", chain.max_hydro_19),
            ),
        ),
        (ConstructCompartmentIntent::Secreted, 0) => out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            None,
            "SECRETED_ECTODOMAIN_TOPOLOGY_PASS",
            format!("0 mature transmembrane anchors (max 19-aa hydropathy = {:+.2} < 1.60) under Secreted intent.", chain.max_hydro_19),
        )),
        _ => {}
    }
}

fn append_chain_disorder_and_gravy_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let crop = &chain.soluble_core_crop;
    if chain.longest_idr >= 50 {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::TopologyAndIntent,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([crop.recommended_start_pos, crop.recommended_end_pos]),
            code: "LONG_DISORDERED_SEGMENT".to_owned(),
            message: format!(
                "Long low-complexity/disordered region detected (longest IDR = {} aa >= 50 aa); elevated proteolysis and crystallization risk.",
                chain.longest_idr
            ),
            remediation: Some(format!(
                "Crop disordered terminal tail(s) to structured core ({}..={}).",
                crop.recommended_start_pos, crop.recommended_end_pos
            )),
            action_kind: crop.crop_applied.then(|| "crop_core".to_owned()),
            action_payload: crop
                .crop_applied
                .then(|| format!("{}:{}", crop.recommended_start_pos, crop.recommended_end_pos)),
        });
    }

    if chain.gravy > 0.0 && intent != ConstructCompartmentIntent::Membrane {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::TopologyAndIntent,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "POSITIVE_GRAVY_HYDROPHOBIC".to_owned(),
            message: format!(
                "Positive GRAVY ({:+.2}) indicates net hydrophobic sequence; elevated inclusion-body risk.",
                chain.gravy
            ),
            remediation: Some(
                "Use a solubility fusion tag (His6-SUMO / His6-MBP) or apply PROSS surface solubilization."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else if chain.longest_idr < 50 {
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::TopologyAndIntent,
            None,
            "GLOBULAR_ORDER_AND_HYDROPATHY_PASS",
            format!(
                "Globular disorder/hydropathy within target range (longest IDR = {} aa < 50 aa, GRAVY = {:+.2}, aliphatic index = {:.1}).",
                chain.longest_idr, chain.gravy, chain.aliphatic_index
            ),
        ));
    }
}

fn append_chain_buffer_and_chemical_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    nglyc_spans: &[[u16; 2]],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let buf = &chain.buffer_audit;
    if buf.in_precipitation_zone {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::BufferAndIsoelectric,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "ISOELECTRIC_CRASH_PH74".to_owned(),
            message: format!(
                "Isoelectric precipitation zone at pH 7.4: active pI = {:.2}, net charge Z(pH 7.4) = {:+.1} (|Z| < 2.0 risks aggregation during IMAC/lysis).",
                buf.active_pi, buf.net_charge_ph74
            ),
            remediation: Some(format!(
                "Shift buffer pH away from pI: {} (Z = {:+.1}) or {} (Z = {:+.1}) with >= 150 mM NaCl.",
                buf.recommended_acidic_buffer,
                buf.charge_mes_ph60,
                buf.recommended_basic_buffer,
                buf.charge_bicine_ph85
            )),
            action_kind: None,
            action_payload: None,
        });
    } else {
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            None,
            "BUFFER_SOLUBILITY_PH74_PASS",
            format!(
                "Safe pH 7.4 solubility buffer window: active pI = {:.2}, net charge Z(pH 7.4) = {:+.1} (|Z| >= 2.0).",
                buf.active_pi, buf.net_charge_ph74
            ),
        ));
    }

    if let Some(first) = chain.chemical_liabilities.first() {
        let preview: Vec<String> = chain
            .chemical_liabilities
            .iter()
            .take(4)
            .map(|s| {
                format!(
                    "{}{} ({})",
                    s.motif,
                    s.pos_1based,
                    s.mechanism.replace('_', " ")
                )
            })
            .collect();
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::ChemicalLiability,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first.pos_1based, first.pos_1based.saturating_add(1)]),
            code: "COIL_CHEMICAL_DEGRADATION".to_owned(),
            message: format!(
                "{} coil/surface-exposed chemical degradation site(s) detected: {}.",
                chain.chemical_liabilities.len(),
                preview.join(", ")
            ),
            remediation: Some(
                "Consider conservative substitution (e.g., Asn->Gln or Asp->Glu) at flexible loop hotspots for long-term storage stability."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else {
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::ChemicalLiability,
            None,
            "NO_COIL_CHEMICAL_LIABILITIES_PASS",
            "0 coil/surface-exposed deamidation (NG/NS), Asp isomerization (DG/DS), or acid-cleavage (DP) hotspots detected.".to_owned(),
        ));
    }

    if intent == ConstructCompartmentIntent::Secreted && !nglyc_spans.is_empty() {
        let first_span = nglyc_spans[0];
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::ChemicalLiability,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some(first_span),
            code: "SECRETED_N_GLYCOSYLATION".to_owned(),
            message: format!(
                "{} N-linked glycosylation sequon(s) (N-{{P}}-[ST]-{{P}}) active under Secreted expression intent (first at {}..={}).",
                nglyc_spans.len(),
                first_span[0],
                first_span[1]
            ),
            remediation: Some(
                "Treat with EndoH/PNGaseF or mutate Asn->Gln if glycan heterogeneity impedes crystallization."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
}

fn append_chain_surface_and_cys_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(ref surf) = chain.surface_audit {
        append_chain_3d_surface_diagnostics(chain, surf, intent, out);
    } else if chain.cys_count >= 8 && intent == ConstructCompartmentIntent::Cytosolic {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "CYSTEINE_REDOX_RISK".to_owned(),
            message: format!(
                "High cysteine count ({} Cys) under reducing Cytosolic intent; disulfide scrambling risk.",
                chain.cys_count
            ),
            remediation: Some(
                "Express in disulfide-isomerase chaperone strain (SHuffle / Origami) or switch to Secreted pathway if disulfides are native."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else if chain.cys_count % 2 == 1 && intent == ConstructCompartmentIntent::Secreted {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "ODD_CYSTEINE_COUNT_SECRETED".to_owned(),
            message: format!(
                "Odd cysteine count ({} Cys) under oxidizing Secreted intent leaves at least 1 unpaired thiol.",
                chain.cys_count
            ),
            remediation: Some(
                "Identify and mutate the unpaired free cysteine to Ser/Ala to prevent intermolecular dimerization."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    } else {
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            "CYSTEINE_1D_COUNT_PASS",
            format!(
                "1D cysteine count ({} Cys) is compatible with {} expression intent.",
                chain.cys_count,
                intent.as_str()
            ),
        ));
    }
}

fn append_chain_3d_surface_diagnostics(
    chain: &ChainViabilityDto,
    surf: &ChainSurfaceAuditDto,
    intent: ConstructCompartmentIntent,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cys_warn = !surf.exposed_free_cysteines.is_empty()
        && matches!(
            intent,
            ConstructCompartmentIntent::Cytosolic | ConstructCompartmentIntent::Secreted
        );
    if cys_warn {
        let first_cys = surf.exposed_free_cysteines[0].residue_1based;
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first_cys, first_cys]),
            code: "EXPOSED_FREE_CYSTEINE_3D".to_owned(),
            message: format!(
                "{} unpaired solvent-exposed free-thiol cysteine(s) detected in 3D structure (HSE-up <= 12; {} disulfide pair(s), {} buried free Cys).",
                surf.exposed_free_cysteines.len(),
                surf.disulfide_pairs.len(),
                surf.buried_free_cysteines_count
            ),
            remediation: Some(
                "Mutate exposed free Cys to Ser/Ala or maintain 1-5 mM TCEP/DTT in purification buffers."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    let sap_warn = !surf.surface_aggregation_patches.is_empty();
    if sap_warn {
        let first_patch = surf.surface_aggregation_patches[0].residue_1based;
        let pross_payload = format_pross_rescue_payload(chain.construct_rescue.as_ref());
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::SurfaceAndDisulfide,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([first_patch, first_patch]),
            code: "SURFACE_HYDROPHOBIC_PATCH_SAP".to_owned(),
            message: format!(
                "{} solvent-exposed hydrophobic patch residue(s) with SAP-8Å >= 1.25 (max SAP-8Å = {:.2}).",
                surf.surface_aggregation_patches.len(),
                surf.max_sap_8a
            ),
            remediation: Some(if let Some(ref muts) = pross_payload {
                format!("Apply evolutionarily tolerated PROSS surface solubilizing mutation(s): {muts}.")
            } else {
                "Consider surface solubilizing point mutations on high-SAP hydrophobic residues.".to_owned()
            }),
            action_kind: pross_payload.as_ref().map(|_| "apply_pross".to_owned()),
            action_payload: pross_payload,
        });
    }
    if !cys_warn && !sap_warn {
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            "SURFACE_3D_AND_CYS_PASS",
            format!(
                "3D surface and cysteine redox check passed (max SAP-8Å = {:.2} < 1.25, 0 exposed free Cys, {} disulfide pair(s)).",
                surf.max_sap_8a,
                surf.disulfide_pairs.len()
            ),
        ));
    }
}

fn format_pross_rescue_payload(rescue: Option<&ConstructRescueReportDto>) -> Option<String> {
    rescue
        .filter(|r| !r.pross_rescue_mutations.is_empty())
        .map(|r| {
            r.pross_rescue_mutations
                .iter()
                .map(|m| format!("{}{}{}", m.wt_aa, m.position_1based, m.target_aa))
                .collect::<Vec<_>>()
                .join(",")
        })
}

fn append_chain_evolutionary_diagnostics(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    if let Some(first_v) = chain.violations.first() {
        let has_critical = chain
            .violations
            .iter()
            .any(|v| v.in_cofactor_contact || v.shannon_entropy_bits <= 0.15);
        let span_pos = first_v
            .query_pos_1based
            .unwrap_or(first_v.centroid_col_1based);
        let (sev, code) = if has_critical {
            (
                ConstructDiagnosticSeverity::Error,
                "ULTRACONSERVED_VIOLATION",
            )
        } else {
            (
                ConstructDiagnosticSeverity::Warning,
                "CONSERVED_COLUMN_VIOLATION",
            )
        };
        let cofactor_tag = if first_v.in_cofactor_contact {
            ", cofactor contact"
        } else {
            ""
        };
        out.push(ConstructDiagnosticItemDto {
            severity: sev,
            category: cat,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: Some([span_pos, span_pos]),
            code: code.to_owned(),
            message: format!(
                "{} conserved clade column violation(s) detected (top: column {} expects '{}', H = {:.2} bits{cofactor_tag}).",
                chain.violations.len(),
                first_v.centroid_col_1based,
                first_v.conserved_residue,
                first_v.shannon_entropy_bits,
            ),
            remediation: Some("Restore wild-type clade consensus residue(s) at ultraconserved / cofactor-contact positions.".to_owned()),
            action_kind: None,
            action_payload: None,
        });
    } else if chain.homolog_count > 0 {
        let delta_str = chain
            .construct_fitness
            .as_ref()
            .map(|f| format!(", ΔE = {:+.2}", f.delta_e_total))
            .unwrap_or_default();
        out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            None,
            "CLADE_CONSERVATION_PASS",
            format!("0 conserved clade or cofactor-contact column violations across {} homologs (Neff = {:.1}{delta_str}).", chain.homolog_count, chain.neff),
        ));
    } else {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: cat,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "NO_HOMOLOG_CLUSTER_HIT".to_owned(),
            message: "No homologous cluster matched in the active vault (Neff = 1.0); 1D biophysical and CMC audit completed standalone.".to_owned(),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
    append_backup_ortholog_diagnostic(chain, out);
}

fn append_backup_ortholog_diagnostic(
    chain: &ChainViabilityDto,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let Some(top_orth) = chain.backup_orthologs.first() {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::EvolutionaryEpistasis,
            chain_index: Some(chain.chain_index),
            chain_header: Some(chain.header.clone()),
            span_1based: None,
            code: "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE".to_owned(),
            message: format!(
                "{} soluble 0-TM backup ortholog(s) available in cluster (top: {} [{}], {} aa, GRAVY {:+.2}, {} Cys).",
                chain.backup_orthologs.len(),
                top_orth.accession,
                top_orth.taxon_label,
                top_orth.seq_len,
                top_orth.gravy,
                top_orth.cys_count
            ),
            remediation: Some(format!(
                "Swap construct to soluble ortholog {} if wild-type expression fails.",
                top_orth.accession
            )),
            action_kind: Some("swap_ortholog".to_owned()),
            action_payload: Some(top_orth.accession.clone()),
        });
    }
}

fn append_novelty_diagnostics(
    novelty_status: &str,
    novelty_note: &str,
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let top_pdb = shared_pdb_assemblies.first().map(|a| a.pdb_id.clone());
    match novelty_status {
        "already_solved" => {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: ConstructDiagnosticCategory::StructuralNovelty,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "PDB_ALREADY_SOLVED".to_owned(),
                message: novelty_note.to_owned(),
                remediation: top_pdb.as_ref().map(|id| {
                    format!(
                        "Inspect existing experimental PDB structure {id} before de novo folding."
                    )
                }),
                action_kind: top_pdb.as_ref().map(|_| "open_pdb".to_owned()),
                action_payload: top_pdb,
            });
        }
        "homolog_complex_known" => {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Info,
                category: ConstructDiagnosticCategory::StructuralNovelty,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "PDB_HOMOLOG_TEMPLATE_AVAILABLE".to_owned(),
                message: novelty_note.to_owned(),
                remediation: None,
                action_kind: top_pdb.as_ref().map(|_| "open_pdb".to_owned()),
                action_payload: top_pdb,
            });
        }
        "novel_monomer" | "novel_complex" => {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Pass,
                category: ConstructDiagnosticCategory::StructuralNovelty,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "PDB_NOVEL_TARGET_PASS".to_owned(),
                message: novelty_note.to_owned(),
                remediation: None,
                action_kind: None,
                action_payload: None,
            });
        }
        _ => {}
    }
}

fn parse_audit_chains_tolerant(raw_q: &str) -> TolerantParsedChains {
    let trimmed = raw_q.trim();
    if trimmed.is_empty() {
        return TolerantParsedChains {
            chains: Vec::new(),
            diagnostics: vec![ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Error,
                category: ConstructDiagnosticCategory::InputValidation,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "EMPTY_SEQUENCE".to_owned(),
                message: "No amino acid sequence provided for construct audit.".to_owned(),
                remediation: Some(
                    "Paste one or more protein sequences in FASTA or raw amino acid format."
                        .to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            }],
        };
    }

    let raw_records = extract_raw_audit_records(trimmed);
    let mut chains = Vec::new();
    let mut diagnostics = Vec::new();
    let mut total_residues = 0usize;

    for (idx, (hdr, raw_seq)) in raw_records
        .into_iter()
        .take(MAX_COLABFOLD_CHAINS)
        .enumerate()
    {
        let Some(mut residues) =
            parse_single_audit_chain_record(idx, &hdr, &raw_seq, &mut diagnostics)
        else {
            continue;
        };
        let rem = MAX_COLABFOLD_QUERY_RESIDUES.saturating_sub(total_residues);
        if rem == 0 {
            break;
        }
        if residues.len() > rem {
            residues.truncate(rem);
        }
        total_residues += residues.len();
        chains.push(ParsedFastaChain {
            chain_id: u16::try_from(chains.len()).unwrap_or(0),
            header: hdr,
            residues,
        });
    }

    TolerantParsedChains {
        chains,
        diagnostics,
    }
}

fn extract_raw_audit_records(trimmed: &str) -> Vec<(String, String)> {
    let normalized: std::borrow::Cow<'_, str> =
        if trimmed.contains("\\n") || trimmed.contains("\\r") {
            std::borrow::Cow::Owned(trimmed.replace("\\r\\n", "\n").replace("\\n", "\n"))
        } else {
            std::borrow::Cow::Borrowed(trimmed)
        };

    let mut raw_records: Vec<(String, String)> = Vec::new();
    if normalized.trim_start().starts_with('>') {
        let mut cur_hdr: Option<String> = None;
        let mut cur_seq = String::new();
        for line in normalized.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(hdr) = line.strip_prefix('>') {
                if let Some(prev) = cur_hdr.take() {
                    raw_records.push((prev, std::mem::take(&mut cur_seq)));
                }
                let clean = hdr.split_whitespace().next().unwrap_or("101").to_owned();
                cur_hdr = Some(clean);
            } else {
                cur_seq.push_str(line);
            }
        }
        if let Some(last) = cur_hdr.take() {
            raw_records.push((last, cur_seq));
        }
    } else {
        for (idx, part) in normalized.split(':').enumerate() {
            raw_records.push((format!("{}", 101 + idx), part.to_owned()));
        }
    }
    raw_records
}

fn parse_single_audit_chain_record(
    idx: usize,
    hdr: &str,
    raw_seq: &str,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> Option<Vec<Residue>> {
    let mut residues = Vec::with_capacity(raw_seq.len());
    let mut invalid_chars = 0usize;
    let mut acgtu_count = 0usize;
    for b in raw_seq.bytes() {
        if b.is_ascii_whitespace() || b == b'-' || b == b'.' || b == b'*' {
            continue;
        }
        if matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'G' | b'T' | b'U') {
            acgtu_count += 1;
        }
        if let Some(res) = Residue::from_ascii(b) {
            residues.push(res);
        } else {
            invalid_chars += 1;
        }
    }
    if invalid_chars > 0 {
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::InputValidation,
            chain_index: Some(idx),
            chain_header: Some(hdr.to_owned()),
            span_1based: None,
            code: "NON_IUPAC_CHARACTERS_STRIPPED".to_owned(),
            message: format!(
                "Ignored {invalid_chars} non-canonical character(s) in chain '{hdr}'."
            ),
            remediation: Some(
                "Remove digits, ambiguous symbols ('X', 'B', 'Z'), or formatting artifacts."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    if residues.is_empty() {
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Error,
            category: ConstructDiagnosticCategory::InputValidation,
            chain_index: Some(idx),
            chain_header: Some(hdr.to_owned()),
            span_1based: None,
            code: "EMPTY_SEQUENCE".to_owned(),
            message: format!(
                "Chain {} contains zero canonical amino acid residues.",
                idx + 1
            ),
            remediation: Some("Provide at least one valid amino acid residue.".to_owned()),
            action_kind: None,
            action_payload: None,
        });
        return None;
    }
    if residues.len() >= 20 && acgtu_count * 100 >= residues.len() * 85 {
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Error,
            category: ConstructDiagnosticCategory::InputValidation,
            chain_index: Some(idx),
            chain_header: Some(hdr.to_owned()),
            span_1based: Some([1, u16::try_from(residues.len()).unwrap_or(u16::MAX)]),
            code: "NUCLEOTIDE_LIKE_SEQUENCE".to_owned(),
            message: format!(
                "Chain '{hdr}' is >= 85% A/C/G/T ({acgtu_count}/{} residues) and appears to be an untranslated DNA/RNA sequence.",
                residues.len()
            ),
            remediation: Some(
                "Translate the nucleotide coding sequence (CDS) into protein amino acids before auditing."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    Some(residues)
}

fn finalize_empty_audit_report(
    intent: ConstructCompartmentIntent,
    diagnostics: Vec<ConstructDiagnosticItemDto>,
) -> ConstructAuditReportDto {
    let mut rep = ConstructAuditReportDto {
        status: ConstructPreFlightStatus::Error,
        error_count: 0,
        warning_count: 0,
        info_count: 0,
        pass_count: 0,
        intent,
        novelty_status: "none".to_owned(),
        paired_species_count: 0,
        operon_pair_count: 0,
        compartment_conflict: false,
        compartment_summary: String::new(),
        cofactor_summary: Vec::new(),
        shared_pdb_assemblies: Vec::new(),
        diagnostics,
        chains: Vec::new(),
        epistasis_gating_mode: None,
        epistasis: None,
        batch_leaderboard: None,
        dms_window: None,
    };
    recompute_report_counts_and_sort(&mut rep);
    rep
}

fn recompute_report_counts_and_sort(report: &mut ConstructAuditReportDto) {
    report.diagnostics.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.chain_index.cmp(&b.chain_index))
            .then_with(|| (a.category as u8).cmp(&(b.category as u8)))
    });
    report.error_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Error)
        .count();
    report.warning_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Warning)
        .count();
    report.info_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Info)
        .count();
    report.pass_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Pass)
        .count();
    report.status = ConstructPreFlightStatus::from_counts(report.error_count, report.warning_count);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_audit_chains_tolerant_flags_empty_and_nucleotide_input() {
        let empty_rep = parse_audit_chains_tolerant("   ");
        assert!(empty_rep.chains.is_empty());
        assert_eq!(empty_rep.diagnostics.len(), 1);
        assert_eq!(empty_rep.diagnostics[0].code, "EMPTY_SEQUENCE");
        assert_eq!(
            empty_rep.diagnostics[0].severity,
            ConstructDiagnosticSeverity::Error
        );

        let dna_rep =
            parse_audit_chains_tolerant(">cds_seq\nATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG");
        assert_eq!(dna_rep.chains.len(), 1);
        assert!(
            dna_rep
                .diagnostics
                .iter()
                .any(|d| d.code == "NUCLEOTIDE_LIKE_SEQUENCE"
                    && d.severity == ConstructDiagnosticSeverity::Error)
        );
    }

    #[test]
    fn preflight_status_rolls_up_error_warning_pass() {
        assert_eq!(
            ConstructPreFlightStatus::from_counts(0, 0),
            ConstructPreFlightStatus::Pass
        );
        assert_eq!(
            ConstructPreFlightStatus::from_counts(0, 2),
            ConstructPreFlightStatus::Warning
        );
        assert_eq!(
            ConstructPreFlightStatus::from_counts(1, 3),
            ConstructPreFlightStatus::Error
        );
    }
}
