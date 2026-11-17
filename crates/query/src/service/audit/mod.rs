//! Unified Pre-Flight Construct Audit & Wet-Lab Developability Engine
//! (`pvault_query::service::audit`).
//!
//! Consolidates 1D biophysical profiling, pre-/post-cleavage mature tag stripping, N-degron
//! half-life stability, pH 7.4 isoelectric buffer crash detection, coil/3D-gated chemical
//! degradation motifs, terminal boundary cap checks, 3D surface (`HSE-up` / `SAP-8Å` / `Cys`
//! redox) auditing, `PROSS`/`SERp` rescue, multimer species/operon pairing, and PDB novelty
//! into a single fast pre-flight pass (`INV-AUDIT-NO-A3M-1`, `INV-AUDIT-DEVELOPABILITY-2`,
//! `INV-AUDIT-PARITY-3`).

mod chain_eval;
mod crop_3d;
mod diagnostics;
mod domak_3d;
mod dto;
mod fasta_input;
mod linkers_orthologs;
mod multimer_novelty;
mod projection;
mod surface_and_rescue;
mod variants;

#[cfg(test)]
mod proptest_metamorphic;
#[cfg(test)]
mod tests;

pub use dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, ComplexViabilityReportDto, ConstructAuditQuery,
    ConstructAuditReportDto, ConstructColumnViolationDto, ConstructDefectKind,
    ConstructDiagnosticItemDto, ConstructDiagnosticState, ConstructDomainSource,
    ConstructDomainSpanDto, ConstructNoveltyStatus, ConstructTemplateMutationDto,
    DEFAULT_MAX_ACTIVE_COLS, DiagnosticActionKind, OrthologBackupDto, PdbSubunitMappingDto,
    SharedPdbAssemblyDto, SynthesizedConstructVariantDto,
};
pub use fasta_input::{
    MAX_AUDIT_CHAINS, MAX_AUDIT_RESIDUES, TolerantParsedChains, parse_audit_chains_tolerant,
};
pub use surface_and_rescue::{
    Cluster3dConstructEvalRequest, ClusterRescueEvalSpec, PreparedCluster3dConstructAudit,
};
pub use variants::{
    VariantSynthesisContext, synthesize_variant_panel_from_components,
    synthesize_variant_panel_with_context,
};

use super::VaultService;
use super::colabfold::{ChainClusterHitCsr, boost_shared_quaternary_template_hits};
use crate::colabfold::{
    MultimerChainTaxInput, MultimerPairingSummary, ParsedFastaChain, SynthesizedMsaBundle,
    SynthesizedPairedMsa, count_paired_species_and_operons_from_hits,
    lookup_header_accession_seq_id,
};
use crate::reader::{
    HoistedClusterEpistasisTable, MAX_CONSTRUCT_BATCH_SIZE, MAX_DMS_WINDOW_COLS, VaultSearchExt,
    parse_labeled_construct_sequence,
};
use chain_eval::SingleChainAuditInput;
use diagnostics::append_novelty_diagnostics;
use fasta_input::{finalize_empty_audit_report, recompute_report_counts_and_sort};
use multimer_novelty::MultimerPairingContext;
use pvault_core::biophysics::ConstructPreFlightStatus;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{ClusterId, Residue, SeqId};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;

#[derive(Copy, Clone)]
pub(super) struct AuditCoreInput<'a> {
    pub(super) parsed_chains: &'a [ParsedFastaChain],
    pub(super) primary_clusters: &'a ChainClusterHitCsr,
    pub(super) primary_bundles: &'a [SynthesizedMsaBundle],
    pub(super) per_chain_hits: &'a super::colabfold::ChainStructuralHitCsr,
    pub(super) paired_msa: Option<&'a SynthesizedPairedMsa>,
    pub(super) precomputed_paired_counts: Option<MultimerPairingSummary>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) explicit_cid: Option<ClusterId>,
    pub(super) seeded_unique_member_sid: Option<SeqId>,
}

#[derive(Copy, Clone)]
struct EmptyChainSeedSpec<'a> {
    query: &'a ConstructAuditQuery<'a>,
    raw_is_empty: bool,
    first_batch_seed: Option<&'a [Residue]>,
}

fn validate_batch_and_dms_request(
    query: &ConstructAuditQuery<'_>,
) -> anyhow::Result<Option<Vec<Residue>>> {
    let mut first_batch_seed: Option<Vec<Residue>> = None;
    if let Some(seqs) = query.batch_construct_seqs {
        if seqs.is_empty() {
            anyhow::bail!("construct_seqs cannot be empty");
        }
        if seqs.len() > MAX_CONSTRUCT_BATCH_SIZE {
            anyhow::bail!(
                "construct_seqs batch size {} exceeds maximum allowed ({MAX_CONSTRUCT_BATCH_SIZE})",
                seqs.len()
            );
        }
        for (idx, raw) in seqs.iter().enumerate() {
            let (_, res) = parse_labeled_construct_sequence(raw.as_ref(), idx)?;
            if idx == 0 {
                first_batch_seed = Some(res);
            }
        }
    }
    if let Some([col_start, col_end]) = query.dms_span_1idx {
        if col_start == 0 {
            anyhow::bail!("scan_mutagenesis_span start column must be >= 1 (1-indexed)");
        }
        if col_end < col_start {
            anyhow::bail!(
                "scan_mutagenesis_span end column ({col_end}) must be >= start column ({col_start})"
            );
        }
        let width = col_end - col_start + 1;
        if width > MAX_DMS_WINDOW_COLS {
            anyhow::bail!(
                "scan_mutagenesis_span width {width} exceeds maximum allowed ({MAX_DMS_WINDOW_COLS} columns)"
            );
        }
    }
    Ok(first_batch_seed)
}

impl<S: VaultStorage> VaultService<S> {
    /// Executes the unified fast pre-flight Construct Audit (`INV-AUDIT-NO-A3M-1`) without
    /// synthesizing `.a3m` member strings, environmental MSA expansions, `.cif` coordinates, or `.tar.gz` archives.
    pub fn audit_construct(
        &self,
        query: &ConstructAuditQuery<'_>,
    ) -> anyhow::Result<ConstructAuditReportDto> {
        let first_batch_seed = validate_batch_and_dms_request(query)?;
        let raw_is_empty = query.fasta_or_seq.trim().is_empty();
        let mut parsed = parse_audit_chains_tolerant(query.fasta_or_seq);
        let mut explicit_cid = match query.cluster_selector {
            Some(sel) => Some(self.reader.resolve_cluster(sel)?),
            None => None,
        };
        let mut seeded_unique_member_sid: Option<SeqId> = None;

        if let Some(mut empty_report) = self.seed_or_bail_on_empty_chains(
            EmptyChainSeedSpec {
                query,
                raw_is_empty,
                first_batch_seed: first_batch_seed.as_deref(),
            },
            &mut explicit_cid,
            &mut seeded_unique_member_sid,
            &mut parsed,
        )? {
            empty_report.vault = query.vault_name.map(str::to_owned);
            return Ok(empty_report);
        }
        if parsed.chains.len() >= 2
            && (query.batch_construct_seqs.is_some() || query.dms_span_1idx.is_some())
        {
            anyhow::bail!(
                "Batch construct ranking and windowed DMS scanning require a single-chain target (got {} chains)",
                parsed.chains.len()
            );
        }

        let mut effective_query = query.clone();
        if seeded_unique_member_sid.is_some() {
            effective_query.candidate_seqs = self.universe_mask();
        }

        let primary_clusters = self.search_audit_chain_clusters(
            &parsed.chains,
            explicit_cid,
            seeded_unique_member_sid,
            effective_query.pass_mode,
            effective_query.candidate_seqs,
        )?;
        let per_chain_hits = self.collect_audit_p3d_novelty_hits(&parsed.chains, &primary_clusters);
        let paired_counts = self.compute_audit_multimer_paired_counts(
            &parsed.chains,
            &primary_clusters,
            effective_query.pairing_strategy,
        );

        let mut report = self.build_construct_audit_report_core(AuditCoreInput {
            parsed_chains: &parsed.chains,
            primary_clusters: &primary_clusters,
            primary_bundles: &[],
            per_chain_hits: &per_chain_hits,
            paired_msa: None,
            precomputed_paired_counts: paired_counts,
            query: &effective_query,
            explicit_cid,
            seeded_unique_member_sid,
        })?;
        if !parsed.diagnostics.is_empty() {
            report.diagnostics.extend(parsed.diagnostics);
            recompute_report_counts_and_sort(&mut report);
        }
        Ok(report)
    }

    fn seed_or_bail_on_empty_chains(
        &self,
        spec: EmptyChainSeedSpec<'_>,
        explicit_cid: &mut Option<ClusterId>,
        seeded_unique_member_sid: &mut Option<SeqId>,
        parsed: &mut TolerantParsedChains,
    ) -> anyhow::Result<Option<ConstructAuditReportDto>> {
        let query = spec.query;
        if !parsed.chains.is_empty() {
            return Ok(None);
        }
        let has_suite_req = query.batch_construct_seqs.is_some() || query.dms_span_1idx.is_some();
        if !spec.raw_is_empty {
            if has_suite_req {
                anyhow::bail!(
                    "construct_seq/fasta_query must contain at least one canonical amino acid"
                );
            }
            return Ok(Some(finalize_empty_audit_report(
                query.intent,
                std::mem::take(&mut parsed.diagnostics),
            )));
        }

        if explicit_cid.is_none()
            && let Some(seed_res) = spec.first_batch_seed
        {
            let hits = self.reader.search_audit_homologous_clusters(
                seed_res,
                None,
                query.pass_mode,
                query.candidate_seqs,
            );
            let Some(top) = hits.first() else {
                anyhow::bail!(
                    "No homologous cluster found for batch construct_seqs[0] in the active vault/filter"
                );
            };
            *explicit_cid = Some(top.cluster_id);
        }

        if spec.first_batch_seed.is_none()
            && let Some(cand_bm) = query.candidate_seqs
            && let Some(done) = self.try_seed_from_candidate_bitmap(
                cand_bm,
                explicit_cid,
                seeded_unique_member_sid,
                parsed,
            )?
            && done
        {
            return Ok(None);
        }

        if let Some(cid) = *explicit_cid {
            let profile = self.reader.unpack_centroid_profile(cid)?;
            if !profile.residues.is_empty() {
                parsed.diagnostics.clear();
                let centroid_hdr = format!("cluster_{}_centroid", cid.get());
                let termini = self.reader.cluster_centroid_termini(cid);
                parsed.chains.push(ParsedFastaChain {
                    chain_id: 0,
                    header: centroid_hdr.clone(),
                    raw_header: centroid_hdr,
                    residues: profile.residues,
                    termini,
                });
                return Ok(None);
            }
        }

        if has_suite_req {
            anyhow::bail!(
                "scan_mutagenesis_span / construct_seqs requires a resolved cluster_id/family or homologous construct sequence"
            );
        }
        Ok(Some(finalize_empty_audit_report(
            query.intent,
            std::mem::take(&mut parsed.diagnostics),
        )))
    }

    fn try_seed_from_candidate_bitmap(
        &self,
        cand_bm: &RoaringBitmap,
        explicit_cid: &mut Option<ClusterId>,
        seeded_unique_member_sid: &mut Option<SeqId>,
        parsed: &mut TolerantParsedChains,
    ) -> anyhow::Result<Option<bool>> {
        if cand_bm.is_empty() {
            anyhow::bail!("candidate_seqs / WHERE filter matched 0 sequences");
        }
        if cand_bm.len() == 1 {
            let raw_sid = cand_bm
                .min()
                .ok_or_else(|| anyhow::anyhow!("Empty singleton candidate bitmap"))?;
            let sid =
                SeqId::new(raw_sid).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_sid}"))?;
            if self.reader.seq_entry(sid).is_none()
                || self.universe_mask().is_some_and(|u| !u.contains(raw_sid))
            {
                anyhow::bail!("Unique candidate sequence (seq_id={raw_sid}) is out of bounds");
            }
            let member_cid = self.reader.index_view().cluster_id_for_seq(sid);
            if let Some(exp_cid) = *explicit_cid
                && member_cid != Some(exp_cid)
            {
                anyhow::bail!(
                    "Unique candidate sequence (seq_id={raw_sid}) belongs to cluster {:?}, which does not match requested cluster_id {}",
                    member_cid.map(ClusterId::get),
                    exp_cid.get()
                );
            }
            let residues = self.reader.decode_sequence(sid)?;
            if residues.is_empty() {
                anyhow::bail!("Unique candidate sequence (seq_id={raw_sid}) has empty sequence");
            }
            let (acc, desc) = self
                .reader
                .metadata()
                .get_header(sid)
                .unwrap_or_else(|_| (format!("seq_{raw_sid}"), String::new()));
            let raw_header = if desc.is_empty() {
                acc.clone()
            } else {
                format!("{acc} {desc}")
            };
            let termini = self.reader.seq_termini_at(sid);
            parsed.diagnostics.clear();
            parsed.chains.push(ParsedFastaChain {
                chain_id: 0,
                header: acc,
                raw_header,
                residues,
                termini,
            });
            *seeded_unique_member_sid = Some(sid);
            return Ok(Some(true));
        }

        if let Some(exp_cid) = *explicit_cid {
            let meta = self
                .reader
                .cluster_meta(exp_cid)
                .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", exp_cid.get()))?;
            if cand_bm.range_cardinality(meta.seq_id_range()) == 0 {
                anyhow::bail!(
                    "candidate_seqs / WHERE filter matched 0 sequences inside cluster_id {}",
                    exp_cid.get()
                );
            }
            return Ok(Some(false));
        }

        let mut inferred_cid: Option<ClusterId> = None;
        let view = self.reader.index_view();
        for raw_sid in cand_bm {
            let sid =
                SeqId::new(raw_sid).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_sid}"))?;
            let cid = view
                .cluster_id_for_seq(sid)
                .ok_or_else(|| anyhow::anyhow!("SeqId {raw_sid} out of bounds"))?;
            match inferred_cid {
                None => inferred_cid = Some(cid),
                Some(prev) if prev == cid => {}
                Some(prev) => {
                    anyhow::bail!(
                        "Multi-sequence WHERE filter spans multiple clusters ({} and {}); narrow to a single cluster or single sequence, or provide construct_seq",
                        prev.get(),
                        cid.get()
                    );
                }
            }
        }
        *explicit_cid = inferred_cid;
        Ok(Some(false))
    }

    fn collect_audit_p3d_novelty_hits(
        &self,
        chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
    ) -> super::colabfold::ChainStructuralHitCsr {
        let Some(ref p3d) = self.structure_vault else {
            return super::colabfold::ChainStructuralHitCsr::default();
        };
        let is_multimer = chains.len() >= 2;
        let mut per_chain_hits =
            super::colabfold::ChainStructuralHitCsr::with_chain_capacity(chains.len());
        for (idx, chain) in chains.iter().enumerate() {
            let q_id = chain
                .header
                .split_ascii_whitespace()
                .next()
                .unwrap_or("query");
            per_chain_hits.push_chain_hits(self.resolve_audit_p3d_novelty_hits(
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
        per_chain_hits
    }

    fn compute_audit_multimer_paired_counts(
        &self,
        chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
        pairing_strategy: crate::colabfold::ParalogPairingStrategy,
    ) -> Option<MultimerPairingSummary> {
        if chains.len() < 2 {
            return None;
        }
        let tax_inputs: Vec<MultimerChainTaxInput<'_>> = chains
            .iter()
            .enumerate()
            .map(|(idx, c)| MultimerChainTaxInput {
                header: if c.raw_header.is_empty() {
                    &c.header
                } else {
                    &c.raw_header
                },
                query_len: u16::try_from(c.residues.len()).unwrap_or(u16::MAX),
                hits: primary_clusters.hits_for_chain(idx),
            })
            .collect();
        Some(count_paired_species_and_operons_from_hits(
            &self.reader,
            &tax_inputs,
            pairing_strategy,
        ))
    }

    fn search_audit_chain_clusters(
        &self,
        parsed_chains: &[ParsedFastaChain],
        explicit_cid: Option<ClusterId>,
        seeded_unique_member_sid: Option<SeqId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ChainClusterHitCsr> {
        let mut clusters = ChainClusterHitCsr::with_chain_capacity(parsed_chains.len());
        let is_monomer = parsed_chains.len() == 1;
        for (idx, chain) in parsed_chains.iter().enumerate() {
            if chain.residues.is_empty() {
                anyhow::bail!("Query sequence cannot be empty");
            }
            if chain.residues.len() > MAX_AUDIT_RESIDUES {
                anyhow::bail!(
                    "Query length ({}) exceeds maximum ({MAX_AUDIT_RESIDUES})",
                    chain.residues.len()
                );
            }
            let is_unanchored_unique_seed = idx == 0
                && is_monomer
                && explicit_cid.is_none()
                && seeded_unique_member_sid.is_some();
            let mut header_cid = (idx == 0 && is_monomer).then_some(explicit_cid).flatten();
            if header_cid.is_none()
                && !is_unanchored_unique_seed
                && let Some(sid) =
                    lookup_header_accession_seq_id(self.reader.metadata(), &chain.header)
            {
                header_cid = self.reader.index_view().cluster_id_for_seq(sid);
            }
            let search_forced_cid = if is_monomer { header_cid } else { None };
            let mut matched = self.reader.search_audit_homologous_clusters(
                &chain.residues,
                search_forced_cid,
                pass_mode,
                candidate_seqs,
            );
            if matched.is_empty()
                && is_unanchored_unique_seed
                && let Some(sid) = seeded_unique_member_sid
                && let Some(fallback_cid) = self.reader.index_view().cluster_id_for_seq(sid)
            {
                matched = self.reader.search_audit_homologous_clusters(
                    &chain.residues,
                    Some(fallback_cid),
                    pass_mode,
                    candidate_seqs,
                );
            }
            if !is_monomer && let Some(h_cid) = header_cid {
                if let Some(pos) = matched.iter().position(|h| h.cluster_id == h_cid) {
                    if pos > 0 {
                        let exact_hit = matched.remove(pos);
                        matched.insert(0, exact_hit);
                    }
                } else if let Some(exact_hit) = self
                    .reader
                    .search_audit_homologous_clusters(
                        &chain.residues,
                        Some(h_cid),
                        pass_mode,
                        candidate_seqs,
                    )
                    .into_iter()
                    .next()
                {
                    matched.insert(0, exact_hit);
                }
            }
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

        let chain_spines = self.precompute_chain_spines(
            input.parsed_chains,
            input.primary_clusters,
            input.per_chain_hits,
            input.explicit_cid,
        );
        self.evaluate_all_audit_chains(
            &input,
            &chain_spines,
            &mut chains,
            &mut diagnostics,
            &mut primary_hoisted,
        );

        Self::evaluate_complex_colysis_ph_diagnostics(
            input.parsed_chains,
            &chains,
            &mut diagnostics,
        );
        let novelty_eval = Self::evaluate_stage5_pdb_novelty(
            input.parsed_chains,
            input.per_chain_hits,
            self.structure_vault.as_deref(),
        );
        let has_paralog_competition = !novelty_eval.paralog_competition_diagnostics.is_empty();
        let pairing_ctx = MultimerPairingContext {
            vault_name: input.query.vault_name,
            is_uniref_vault: self.is_uniref_or_metagenomic_vault(input.query.vault_name),
            has_paralog_competition,
        };
        let pairing_eval = self.evaluate_complex_pairing_and_compartments(
            &chains,
            input.paired_msa,
            input.precomputed_paired_counts,
            pairing_ctx,
            &mut diagnostics,
        );
        let any_verified_3d_cofactor = has_any_verified_3d_cofactor(&chain_spines, &chains);
        let cofactor_summary =
            Self::collect_complex_cofactors(&chains, any_verified_3d_cofactor, &mut diagnostics);
        diagnostics.extend(novelty_eval.paralog_competition_diagnostics);
        append_novelty_diagnostics(
            novelty_eval.novelty_status,
            &novelty_eval.novelty_note,
            &novelty_eval.shared_pdb_assemblies,
            &mut diagnostics,
        );

        let explicit_primary_residues = (!input.query.fasta_or_seq.trim().is_empty()
            || input.seeded_unique_member_sid.is_some())
        .then(|| input.parsed_chains.first().map(|c| c.residues.as_slice()))
        .flatten();
        let (batch_leaderboard, dms_window) = Self::evaluate_optional_batch_and_dms(
            explicit_primary_residues,
            primary_hoisted.as_ref(),
            input.query,
        )?;

        let mut report = ConstructAuditReportDto {
            vault: input.query.vault_name.map(str::to_owned),
            status: ConstructPreFlightStatus::Pass,
            error_count: 0,
            warning_count: 0,
            info_count: 0,
            skipped_count: 0,
            pass_count: 0,
            intent: input.query.intent,
            novelty_status: novelty_eval.novelty_status,
            paired_species_count: pairing_eval.paired_species_count,
            operon_pair_count: pairing_eval.operon_pair_count,
            compartment_conflict: pairing_eval.compartment_conflict,
            compartment_summary: pairing_eval.compartment_summary,
            cofactor_summary,
            shared_pdb_assemblies: novelty_eval.shared_pdb_assemblies,
            diagnostics,
            chains,
            batch_leaderboard,
            dms_window,
        };
        recompute_report_counts_and_sort(&mut report);
        Ok(report)
    }

    fn evaluate_all_audit_chains(
        &self,
        input: &AuditCoreInput<'_>,
        chain_spines: &[chain_eval::PrecomputedChainSpine],
        chains: &mut Vec<ChainViabilityDto>,
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
        primary_hoisted: &mut Option<HoistedClusterEpistasisTable>,
    ) {
        let is_multimer = input.parsed_chains.len() >= 2;
        for ((idx, chain), spine) in input
            .parsed_chains
            .iter()
            .enumerate()
            .zip(chain_spines.iter())
        {
            let forced_cid = (idx == 0).then_some(input.explicit_cid).flatten();
            let seeded_sid = (idx == 0)
                .then_some(input.seeded_unique_member_sid)
                .flatten();
            let chain_input = SingleChainAuditInput {
                idx,
                is_multimer,
                chain,
                cluster_hits: input.primary_clusters.hits_for_chain(idx),
                bundle_opt: input.primary_bundles.get(idx),
                query: input.query,
                forced_cid,
                seeded_unique_member_sid: seeded_sid,
                spine,
            };
            let (chain_dto, chain_diags, hoisted_opt) =
                self.evaluate_single_chain_audit(&chain_input);
            if idx == 0
                && let Some((_, _, h_table)) = hoisted_opt
            {
                *primary_hoisted = Some(h_table);
            }
            diagnostics.extend(chain_diags);
            chains.push(chain_dto);
        }
    }
}

fn has_any_verified_3d_cofactor(
    chain_spines: &[chain_eval::PrecomputedChainSpine],
    chains: &[ChainViabilityDto],
) -> bool {
    chain_spines.iter().any(|sp| {
        sp.pre_resolved_3d
            .as_ref()
            .is_some_and(|c| !c.resolved_3d.bound_cofactors.is_empty())
    }) || chains.iter().any(|c| {
        c.surface_audit
            .as_ref()
            .is_some_and(|s| s.metal_coordinated_cysteines_count > 0)
    })
}
