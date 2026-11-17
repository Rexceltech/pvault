//! 3D Structural Resolution & Local `NeRF` Geometry Evaluation (`pvault_query::service::structure3d`).

use super::VaultService;
use super::dto::{
    ConstellationBatchReportDto, ConstellationChainHitDto, Geometry3dQuery, Geometry3dReportDto,
    MAX_CONTACT_PAIRS, ResidueContactQuery,
};
pub(super) use super::p3d_join_builder::P3dSortedProbeSweepConfig;
use super::p3d_join_cache::P3dJoinEntry;
use crate::reader::StructureVaultSearchExt;
use crate::reader::conservation::VaultConservationExt;
use core::num::NonZeroU32;
use pvault_3d::export::{ExportTempFactorTrack, PdbExportSpec, format_pdb_with_provenance};
use pvault_core::types::{
    CentroidCol, DatasetProvenance, ExperimentalResolution, FrameProjection, ModelAtom,
    ModelAtomIdx0, P3dChainId, Residue, SeqHash64, SeqId, StructureSource,
    decode_modality_scalar_quality,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, AfdbModelSelector, ChainHomologyMatchInput, ChainLookupQuery,
    CrossTableJoinKey, EnsembleResolutionSource, GeometryCoordError, GeometryReportEvalInput,
    P3dChainSelector, P3dStructuralQueryInput, P3dStructuralSearchHitDto,
    ResolvedSequenceEnsemble3D, certify_homologous_chain_window,
    evaluate_3d_geometry_report_rebased, has_structure_file_extension,
    slice_chain_by_canonical_range,
};
pub use pvault_storage::p3d::{
    evaluate_3d_geometry_report, evaluate_3d_geometry_report_with_entropy,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawChainWindowInput<'a> {
    pub chain_id: P3dChainId,
    pub full_len: u16,
    pub raw_span_start: u16,
    pub is_experimental: bool,
    pub chain_gap_runs: &'a [pvault_core::types::PolymerGapRun],
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CanonicalChainWindow {
    pub atom_start_0based: u16,
    pub atom_len: u16,
    pub canonical_origin_0based: u16,
}

impl CanonicalChainWindow {
    #[inline]
    #[must_use]
    pub(crate) const fn atom_range(self) -> core::ops::Range<usize> {
        let s = self.atom_start_0based as usize;
        s..(s + self.atom_len as usize)
    }
}

struct DomainChainEnvelopeAcc {
    min_c_start: usize,
    max_c_end: usize,
    min_expected_canon0: usize,
    anchor_expected_canon0: usize,
    anchor_poly_start: usize,
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct AccessionServiceRankKey {
    unjoined_fallback: bool,
    kind_mismatch: bool,
    match_tier: u8,
}

type SharedP3dReader = std::sync::Arc<
    pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
>;

/// Orders borrowed `&VaultService` handles for accession-based 3D/3Di resolution so
/// `FullLengthProtein` vaults precede `DomainSlice` vaults whenever `acc` carries no explicit
/// `/s1-e1` domain range, while prioritizing vaults with an active 1D or `.p3djoin` match ahead of
/// unjoined raw `.p3d` fallbacks (`INV-3DI-QUERY-CERTIFIED-FIRST-1`).
#[must_use]
pub fn order_service_refs_for_accession<'a, S: VaultStorage>(
    targets: &[&'a VaultService<S>],
    acc: &str,
) -> Vec<&'a VaultService<S>> {
    if targets.len() <= 1 {
        return targets.to_vec();
    }
    let trimmed = acc.trim();
    let prefer_full_length = AccessionDomainQuery::parse(trimmed)
        .domain_range_1based
        .is_none();
    let mut cached_p3d_cid: Option<(&SharedP3dReader, Option<P3dChainId>)> = None;
    let mut keyed = Vec::with_capacity(targets.len());
    for &svc in targets {
        let is_full =
            svc.reader().entity_kind() == pvault_core::types::VaultEntityKind::FullLengthProtein;
        let tier = if svc.has_primary_1d_accession_match(trimmed) {
            0u8
        } else {
            let cid_opt = svc.structure_vault().and_then(|p3d| {
                if let Some((prev_p3d, prev_cid)) = cached_p3d_cid
                    && std::sync::Arc::ptr_eq(prev_p3d, p3d)
                {
                    return prev_cid;
                }
                let resolved_cid = p3d.resolve_primary_chain_id_for_selector(trimmed);
                cached_p3d_cid = Some((p3d, resolved_cid));
                resolved_cid
            });
            if cid_opt.is_some_and(|cid| {
                svc.p3d_join_bitmaps()
                    .is_some_and(|j| j.primary_entry_for_chain(cid).is_some())
            }) {
                1u8
            } else {
                2u8
            }
        };
        keyed.push((
            AccessionServiceRankKey {
                unjoined_fallback: tier == 2,
                kind_mismatch: is_full != prefer_full_length,
                match_tier: tier,
            },
            svc,
        ));
    }
    keyed.sort_by_key(|&(k, _)| k);
    keyed.into_iter().map(|(_, svc)| svc).collect()
}

/// Orders multi-vault `(name, VaultService)` targets for accession-based 3D geometry and PDB export
/// so `FullLengthProtein` vaults precede `DomainSlice` vaults whenever `acc` carries no explicit
/// `/s1-e1` domain range, while prioritizing vaults with an active 1D or `.p3djoin` match ahead of
/// unjoined raw `.p3d` fallbacks.
#[must_use]
pub fn order_services_for_accession<'a, S: VaultStorage>(
    targets: &'a [(String, VaultService<S>)],
    acc: &str,
) -> Vec<&'a VaultService<S>> {
    let refs: Vec<&'a VaultService<S>> = targets.iter().map(|(_, s)| s).collect();
    order_service_refs_for_accession(&refs, acc)
}

impl<S: VaultStorage> VaultService<S> {
    #[inline]
    fn into_resolved_sequence_ensemble_3d(
        resolved: pvault_storage::p3d::ResolvedP3dChain,
    ) -> ResolvedSequenceEnsemble3D {
        let resolution_angstroms = resolved.resolution.map(ExperimentalResolution::angstroms);
        ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault {
                chain_id: resolved.chain_id,
            },
            chain_residues: resolved.residues,
            ensemble: resolved.ensemble,
            states_3di: Some(resolved.states_3di),
            span: Some(resolved.span),
            full_chain_len: Some(resolved.full_chain_len),
            mean_plddt: resolved.mean_plddt,
            mean_b_factor: resolved.mean_b_factor,
            resolution_angstroms,
            primary_accession: Some(resolved.accession),
            secondary_accession: resolved.secondary_accession,
            structure_source: Some(resolved.source),
            license: Some(resolved.license),
            bound_cofactors: resolved.bound_cofactors,
            cofactor_contact_positions: resolved.cofactor_contact_positions,
        }
    }

    /// Resolves `chain_id` to its primary `.pvault` [`SeqId`] in $O(1)$ (`~2 ns`) via co-indexed identity
    /// or `.p3djoin`'s `chain_to_seq_id` reverse map (`INV-P3DJOIN-BIDIRECTIONAL`).
    #[inline]
    #[must_use]
    pub fn seq_id_for_p3d_chain(&self, chain_id: P3dChainId) -> Option<SeqId> {
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            return join_idx.seq_id_for_chain(chain_id);
        }
        if self.is_coindexed_p3d() {
            let sid = SeqId::new(chain_id.get())?;
            return self.reader.seq_entry(sid).map(|_| sid);
        }
        None
    }

    /// Resolves `seq_id` to its highest-priority [`P3dJoinEntry`] via $O(\log K)$ binary search (`~20 ns`)
    /// over `.p3djoin`'s sorted `(pvault_seq_id, chain_id)` table (`INV-P3DJOIN-POINT-RESOLVE`).
    #[inline]
    #[must_use]
    pub fn resolve_p3d_chain_for_seq(&self, seq_id: SeqId) -> Option<P3dJoinEntry> {
        let p3d = self.structure_vault.as_ref()?;
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let raw_id = seq_id.get();
            let start = join_idx.seq_to_chain.partition_point_seq_id(raw_id);
            let first = join_idx.seq_to_chain.entry_at(start)?;
            if first.pvault_seq_id != raw_id {
                return None;
            }
            let second = join_idx.seq_to_chain.entry_at(start + 1);
            if second.is_none_or(|e| e.pvault_seq_id != raw_id) {
                return Some(first);
            }
            let target_len = self.reader.seq_entry(seq_id).map(|e| e.seq_len);
            let p3d_view = p3d.index_view();
            let mut best = first;
            let mut best_key = (
                u8::from(!first.is_exact_1d_equiv()),
                p3d_view.chain_priority_key(first.chain_id, target_len),
            );
            let mut idx = start + 1;
            while let Some(cand) = join_idx.seq_to_chain.entry_at(idx) {
                if cand.pvault_seq_id != raw_id {
                    break;
                }
                let key = (
                    u8::from(!cand.is_exact_1d_equiv()),
                    p3d_view.chain_priority_key(cand.chain_id, target_len),
                );
                if key < best_key {
                    best = cand;
                    best_key = key;
                }
                idx += 1;
            }
            return Some(best);
        }
        if self.is_coindexed_p3d() {
            let cid = P3dChainId::new(seq_id.get())?;
            let entry = p3d.index_view().chain_entry(cid)?;
            if entry.span_len == 0 {
                return None;
            }
            return Some(P3dJoinEntry::anchored(seq_id.get(), cid, 0, entry.span_len));
        }
        None
    }

    #[inline]
    fn explicit_canonical_domain_for_seq(
        &self,
        seq_id: SeqId,
    ) -> Option<(core::num::NonZeroU16, core::num::NonZeroU16)> {
        let acc = self.reader.metadata().get_accession(seq_id).ok()?;
        AccessionDomainQuery::parse(&acc).domain_range_1based
    }

    fn try_slice_join_entry_chain(
        entry: P3dJoinEntry,
        mut resolved: pvault_storage::p3d::ResolvedP3dChain,
        explicit_domain: Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
    ) -> Option<ResolvedSequenceEnsemble3D> {
        let full_len = resolved.span.len();
        let s0 = usize::from(entry.chain_start_0based);
        let e0 = s0.saturating_add(usize::from(entry.chain_atom_len));
        if entry.chain_atom_len == 0 || e0 > full_len {
            return None;
        }
        if (s0..e0) != (0..full_len) && !resolved.slice_to_range(s0..e0) {
            return None;
        }
        if let Some((s1, _)) = explicit_domain {
            if !resolved.set_canonical_origin_0based(entry.canonical_origin_0based(s1.get() - 1)) {
                return None;
            }
        } else if (resolved.source.is_experimental() || entry.seq_start_0based > 0)
            && !resolved.set_canonical_origin_0based(entry.seq_start_0based)
        {
            return None;
        }
        Some(Self::into_resolved_sequence_ensemble_3d(resolved))
    }

    /// Resolves the 3D conformational ensemble and precomputed `3Di` state sequence for `seq_id`
    /// exclusively from the attached `.p3d` Structural Vault (`INV-AUTHENTIC-3D-ONLY`, `INV-P3DJOIN-POINT-RESOLVE`).
    pub fn resolve_sequence_ensemble_3d(
        &self,
        seq_id: SeqId,
        seq_residues: &[Residue],
    ) -> anyhow::Result<ResolvedSequenceEnsemble3D> {
        self.resolve_sequence_ensemble_3d_for_contacts(seq_id, seq_residues, &[])
    }

    fn resolve_sequence_ensemble_3d_for_contacts(
        &self,
        seq_id: SeqId,
        seq_residues: &[Residue],
        contact_pairs: &[ResidueContactQuery],
    ) -> anyhow::Result<ResolvedSequenceEnsemble3D> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "No orthogonal .p3d structure vault is attached to resolve 3D structure for seq_id {}",
                seq_id.get()
            )
        })?;
        if self.requires_p3d_join_sidecar() {
            if let Some(join_idx) = self.p3d_join_bitmaps() {
                let mut run_entries = Vec::new();
                join_idx.collect_entries_for_seq(seq_id, &mut run_entries);
                if !run_entries.is_empty() {
                    let explicit_domain = self.explicit_canonical_domain_for_seq(seq_id);
                    let explicit_dom_s0 = explicit_domain.map_or(0, |(s1, _)| s1.get() - 1);
                    let target_len = u16::try_from(seq_residues.len()).ok();
                    if run_entries.len() > 1 {
                        let p3d_view = p3d.index_view();
                        let soa_3d = p3d_view.soa_3d();
                        run_entries.sort_by_key(|&e| {
                            let covers_pairs = join_entry_covers_contact_pairs(
                                e,
                                explicit_dom_s0,
                                soa_3d.chain_gap_runs(e.chain_id.get() as usize),
                                contact_pairs,
                            );
                            (
                                u8::from(!covers_pairs),
                                u8::from(!e.is_exact_1d_equiv()),
                                p3d_view.chain_priority_key(e.chain_id, target_len),
                            )
                        });
                    }
                    for entry in run_entries {
                        let Ok(resolved) = p3d.load_chain(entry.chain_id) else {
                            continue;
                        };
                        if let Some(ens) =
                            Self::try_slice_join_entry_chain(entry, resolved, explicit_domain)
                        {
                            return Ok(ens);
                        }
                    }
                }
            }
            let acc = self.reader.metadata().get_accession(seq_id).ok();
            anyhow::bail!(
                "No 3D structure found in .p3d vault for sequence '{}' (seq_id {})",
                acc.as_deref().unwrap_or("<unknown>"),
                seq_id.get()
            );
        }
        if self.is_coindexed_p3d()
            && let Some(chain_id) = P3dChainId::new(seq_id.get())
            && let Ok(resolved) = p3d.load_chain(chain_id)
        {
            return Ok(Self::into_resolved_sequence_ensemble_3d(resolved));
        }
        let seq_hash = SeqHash64::compute(seq_residues);
        let acc = self.reader.metadata().get_accession(seq_id).ok();
        if let Some(resolved) = p3d.resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash,
            accession: acc.as_deref(),
            target_residues: seq_residues,
        })? {
            return Ok(Self::into_resolved_sequence_ensemble_3d(resolved));
        }

        anyhow::bail!(
            "No 3D structure found in .p3d vault for sequence '{}' (seq_id {})",
            acc.as_deref().unwrap_or("<unknown>"),
            seq_id.get()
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
        let resolved_3d = self.resolve_sequence_ensemble_3d_for_contacts(
            query.seq_id,
            &seq_residues,
            &query.contact_pairs,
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

        let max_entropy_bits = 20.0f32.log2();
        let col_entropies: Option<Vec<f32>> = self
            .reader
            .index_view()
            .cluster_id_for_seq(query.seq_id)
            .and_then(|cid| {
                let prof = self
                    .reader
                    .compute_filtered_column_profile(cid, None)
                    .ok()?;
                let centroid_prof = self.reader.unpack_centroid_profile(cid).ok()?;
                let proj = FrameProjection::<ModelAtom, CentroidCol>::build(
                    active_residues,
                    &centroid_prof.residues,
                );
                let projected: Vec<f32> = (0..active_residues.len())
                    .map(|a_idx| {
                        ModelAtomIdx0::try_from_usize(a_idx)
                            .and_then(|a0| proj.project_0based(a0))
                            .and_then(|c0| prof.columns.get(c0.as_usize()))
                            .map_or(max_entropy_bits, |c| c.shannon_entropy_bits)
                    })
                    .collect();
                Some(projected)
            });

        let origin_0based = resolved_3d.span.map_or(0, |s| s.start().get());
        let mut report = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
            seq_id: query.seq_id.get(),
            accession,
            origin_0based,
            seq_residues: active_residues,
            ensemble: &resolved_3d.ensemble,
            precomputed_3di: resolved_3d.states_3di.as_deref(),
            contact_pairs: &query.contact_pairs,
            col_entropies: col_entropies.as_deref(),
            bound_cofactors: &resolved_3d.bound_cofactors,
            raw_cofactor_contacts_0based: &resolved_3d.cofactor_contact_positions,
        })?;
        if let Some(ref spec) = query.constellation
            && spec.matches_stage1_residues_with_gaps(
                active_residues,
                origin_0based,
                &report.polymer_gap_runs,
            )
        {
            report.constellation_matches = spec
                .evaluate_stage2_frame(
                    active_residues,
                    &resolved_3d.ensemble.state0,
                    0,
                    origin_0based,
                )?
                .unwrap_or_default();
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

    pub(crate) fn lookup_first_masked_pvault_seq(
        &self,
        trimmed: &str,
        allow_ranged_on_unranged_query: bool,
    ) -> Option<SeqId> {
        let parsed = AccessionDomainQuery::parse(trimmed);
        let req_range = parsed.domain_range_1based;
        let stem_cap = if req_range.is_some() {
            NonZeroU32::new(64).unwrap_or(NonZeroU32::MIN)
        } else {
            NonZeroU32::MIN
        };
        let meta = self.reader.metadata();
        let umask = self.universe_mask();

        let mut cands: Vec<(SeqId, String)> = if let Some(sid) = meta.lookup_accession(trimmed) {
            vec![(sid, trimmed.to_owned())]
        } else {
            meta.lookup_accession_stem_fast(trimmed, stem_cap)
        };
        cands.retain(|(sid, acc)| {
            umask.is_none_or(|m| m.contains(sid.get()))
                && self.candidate_matches_domain_bounds(
                    *sid,
                    acc,
                    req_range,
                    allow_ranged_on_unranged_query,
                )
        });

        let bridged_stems = if cands.is_empty() {
            let bridged = self.collect_fast_bridged_protein_stems(trimmed);
            for alt in &bridged {
                for (sid, acc) in meta.lookup_accession_stem_fast(alt, stem_cap) {
                    if umask.is_none_or(|m| m.contains(sid.get()))
                        && self.candidate_matches_domain_bounds(
                            sid,
                            &acc,
                            req_range,
                            allow_ranged_on_unranged_query,
                        )
                        && !cands.iter().any(|(existing, _)| *existing == sid)
                    {
                        cands.push((sid, acc));
                    }
                }
            }
            bridged
        } else {
            Vec::new()
        };

        if cands.is_empty() {
            self.collect_fast_pdom_csr_seq_candidates(
                trimmed,
                &bridged_stems,
                allow_ranged_on_unranged_query,
                &mut cands,
            );
        }
        cands
            .iter()
            .find(|(sid, _)| self.has_3d_for_seq(*sid))
            .or_else(|| cands.first())
            .map(|(sid, _)| *sid)
    }

    fn candidate_matches_domain_bounds(
        &self,
        sid: SeqId,
        acc: &str,
        req_range: Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
        allow_fuzzy_or_ranged: bool,
    ) -> bool {
        let cand_bounds = self
            .reader
            .domain_sidecar()
            .and_then(|d| d.domain_bounds_for_seq(sid))
            .or_else(|| AccessionDomainQuery::parse(acc).domain_range_1based);
        match req_range {
            Some((q_s1, q_e1)) => {
                let Some((c_s1, c_e1)) = cand_bounds else {
                    return false;
                };
                if !allow_fuzzy_or_ranged {
                    return (c_s1, c_e1) == (q_s1, q_e1);
                }
                spans_have_reciprocal_half_overlap(
                    (c_s1.get(), c_e1.get()),
                    (q_s1.get(), q_e1.get()),
                )
            }
            None => allow_fuzzy_or_ranged || cand_bounds.is_none(),
        }
    }

    fn collect_fast_bridged_protein_stems(&self, raw_probe: &str) -> Vec<String> {
        let base = pvault_storage::pdom::extract_uniprot_protein_stem(raw_probe);
        if base.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        let mut push_alt = |cand: &str| {
            let s = pvault_storage::pdom::extract_uniprot_protein_stem(cand);
            if !s.is_empty()
                && !s.eq_ignore_ascii_case(base)
                && !out.iter().any(|ex| ex.eq_ignore_ascii_case(s))
            {
                out.push(s.to_owned());
            }
        };
        if let Some(rt) = pvault_storage::metadata::global_uniprot_reference()
            && let Some(rec) = rt.lookup_member(base, "")
        {
            push_alt(rec.primary_acc.as_str());
            push_alt(rec.entry_name.as_str());
        }
        if let Some(ref p3d) = self.structure_vault {
            let p3d_view = p3d.index_view();
            let soa = p3d_view.soa_3d();
            for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(base)) {
                if soa
                    .source(cid.get() as usize)
                    .is_some_and(pvault_core::types::StructureSource::is_experimental)
                {
                    continue;
                }
                if let Some(sec) = p3d.secondary_accession(cid) {
                    push_alt(sec);
                }
                if let Some(sid) = SeqId::new(cid.get())
                    && let Ok(prim) = p3d.metadata().get_accession(sid)
                {
                    let stripped = prim
                        .rsplit_once("-F")
                        .filter(|(_, f)| !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()))
                        .map_or(prim.as_str(), |(p, _)| p);
                    push_alt(stripped);
                }
            }
        }
        out
    }

    fn collect_fast_pdom_csr_seq_candidates(
        &self,
        raw_probe: &str,
        bridged_stems: &[String],
        allow_fuzzy_or_ranged: bool,
        out: &mut Vec<(SeqId, String)>,
    ) {
        let Some(dom) = self.reader.domain_sidecar() else {
            return;
        };
        if !dom.has_protein_csr() {
            return;
        }
        let parsed = AccessionDomainQuery::parse(raw_probe);
        if parsed.domain_range_1based.is_none() && !allow_fuzzy_or_ranged {
            return;
        }
        let stem = pvault_storage::pdom::extract_uniprot_protein_stem(raw_probe);
        if stem.is_empty() {
            return;
        }
        let seed_sid = crate::reader::lookup::resolve_unmasked_protein_seed_seq_id_fast(
            self.reader.as_ref(),
            stem,
        )
        .or_else(|| {
            bridged_stems.iter().find_map(|alt| {
                crate::reader::lookup::resolve_unmasked_protein_seed_seq_id_fast(
                    self.reader.as_ref(),
                    alt,
                )
            })
        });
        let Some(seed) = seed_sid else {
            return;
        };
        let Some(pid) = dom.protein_id_for_seq(seed) else {
            return;
        };
        let requested_span = parsed.domain_range_1based.and_then(|(s, e)| {
            pvault_core::types::CanonicalSpan1::from_raw_1based(s.get(), e.get())
        });
        let umask = self.universe_mask();
        let all_loci = dom.loci();
        for locus_idx in dom.protein_locus_range(pid) {
            let Some(locus) = all_loci.get(locus_idx) else {
                continue;
            };
            let Some((sid, locus_span)) =
                dom.resolve_active_locus_for_mask(locus_idx, locus, umask)
            else {
                continue;
            };
            if let Some(req_sp) = requested_span {
                let Some(ls) = locus_span else {
                    continue;
                };
                let matches = if allow_fuzzy_or_ranged {
                    spans_have_reciprocal_half_overlap(
                        (ls.start_1based(), ls.end_1based()),
                        (req_sp.start_1based(), req_sp.end_1based()),
                    )
                } else {
                    (ls.start_1based(), ls.end_1based())
                        == (req_sp.start_1based(), req_sp.end_1based())
                };
                if !matches {
                    continue;
                }
            }
            if let Ok(acc) = self.reader.metadata().get_accession(sid) {
                out.push((sid, acc));
                if out.len() >= 8 {
                    return;
                }
            }
        }
    }

    #[inline]
    pub(crate) fn has_primary_1d_accession_match(&self, trimmed: &str) -> bool {
        if let Some(seq_id) = self.reader.metadata().lookup_accession(trimmed)
            && self
                .universe_mask()
                .is_none_or(|u| u.contains(seq_id.get()))
        {
            return true;
        }
        let prefer_pvault_stem = self.reader.entity_kind()
            == pvault_core::types::VaultEntityKind::FullLengthProtein
            || AccessionDomainQuery::parse(trimmed)
                .domain_range_1based
                .is_some();
        prefer_pvault_stem
            && self
                .lookup_first_masked_pvault_seq(trimmed, false)
                .is_some()
    }

    pub(crate) fn resolve_canonical_p3d_chain_window(
        &self,
        join_idx: &super::P3dJoinIndex,
        input: RawChainWindowInput<'_>,
    ) -> Option<CanonicalChainWindow> {
        let e = join_idx.primary_entry_for_chain(input.chain_id)?;
        let full_len = usize::from(input.full_len);
        let s0 = usize::from(e.chain_start_0based);
        let e0 = s0.saturating_add(usize::from(e.chain_atom_len));
        if e.chain_atom_len == 0 || e0 > full_len {
            return None;
        }
        let primary_sid = SeqId::new(e.pvault_seq_id)?;
        let explicit_dom = self.explicit_canonical_domain_for_seq(primary_sid);
        let is_domain_join = explicit_dom.is_some()
            || self.reader.entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice;
        if is_domain_join {
            return self.resolve_domain_slice_canonical_window(
                join_idx,
                input,
                primary_sid,
                (e, explicit_dom),
            );
        }
        let canonical_origin_0based = if input.is_experimental || e.seq_start_0based > 0 {
            e.seq_start_0based
        } else if s0 == 0 && e.chain_atom_len == input.full_len {
            input.raw_span_start
        } else {
            e.seq_start_0based
        };
        pvault_core::types::CanonicalSpan0::from_raw(canonical_origin_0based, e.chain_atom_len)?;
        Some(CanonicalChainWindow {
            atom_start_0based: e.chain_start_0based,
            atom_len: e.chain_atom_len,
            canonical_origin_0based,
        })
    }

    fn resolve_domain_slice_canonical_window(
        &self,
        join_idx: &super::P3dJoinIndex,
        input: RawChainWindowInput<'_>,
        primary_sid: SeqId,
        (e, explicit_dom): (
            P3dJoinEntry,
            Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
        ),
    ) -> Option<CanonicalChainWindow> {
        let dom_s0 = explicit_dom.map_or(0usize, |(s1, _)| usize::from(s1.get() - 1));
        let expected_canon0 = dom_s0.saturating_add(usize::from(e.seq_start_0based));
        let poly_c_start = pvault_core::types::polymer_offset_0based_slice(
            input.chain_gap_runs,
            usize::from(e.chain_start_0based),
        );
        let stored_canon0 = usize::from(input.raw_span_start).saturating_add(poly_c_start);
        if stored_canon0 == expected_canon0 {
            return Some(CanonicalChainWindow {
                atom_start_0based: 0,
                atom_len: input.full_len,
                canonical_origin_0based: input.raw_span_start,
            });
        }
        let mut env = DomainChainEnvelopeAcc {
            min_c_start: usize::from(e.chain_start_0based),
            max_c_end: usize::from(e.chain_start_0based)
                .saturating_add(usize::from(e.chain_atom_len)),
            min_expected_canon0: expected_canon0,
            anchor_expected_canon0: expected_canon0,
            anchor_poly_start: poly_c_start,
        };
        self.expand_sibling_domain_chain_envelope(join_idx, input, primary_sid, &mut env);
        let atom_start_0based = u16::try_from(env.min_c_start).ok()?;
        let atom_len = u16::try_from(env.max_c_end.checked_sub(env.min_c_start)?).ok()?;
        let canonical_origin_0based = u16::try_from(env.min_expected_canon0).ok()?;
        pvault_core::types::CanonicalSpan0::from_raw(canonical_origin_0based, atom_len)?;
        Some(CanonicalChainWindow {
            atom_start_0based,
            atom_len,
            canonical_origin_0based,
        })
    }

    fn expand_sibling_domain_chain_envelope(
        &self,
        join_idx: &super::P3dJoinIndex,
        input: RawChainWindowInput<'_>,
        primary_sid: SeqId,
        env: &mut DomainChainEnvelopeAcc,
    ) {
        let mut visit = |sib_sid: SeqId| {
            if sib_sid == primary_sid
                || self
                    .universe_mask()
                    .is_some_and(|u| !u.contains(sib_sid.get()))
            {
                return;
            }
            let Some(sib_e) = join_idx.entry_for_seq_and_chain(sib_sid, input.chain_id) else {
                return;
            };
            let sib_s0 = usize::from(sib_e.chain_start_0based);
            let sib_e0 = sib_s0.saturating_add(usize::from(sib_e.chain_atom_len));
            if sib_e.chain_atom_len == 0 || sib_e0 > usize::from(input.full_len) {
                return;
            }
            let sib_dom_s0 = self
                .explicit_canonical_domain_for_seq(sib_sid)
                .map_or(0usize, |(s1, _)| usize::from(s1.get() - 1));
            let sib_expected = sib_dom_s0.saturating_add(usize::from(sib_e.seq_start_0based));
            let sib_poly =
                pvault_core::types::polymer_offset_0based_slice(input.chain_gap_runs, sib_s0);
            if sib_expected.checked_add(env.anchor_poly_start)
                != env.anchor_expected_canon0.checked_add(sib_poly)
            {
                return;
            }
            if sib_s0 < env.min_c_start {
                env.min_c_start = sib_s0;
                env.min_expected_canon0 = sib_expected;
            }
            if sib_e0 > env.max_c_end {
                env.max_c_end = sib_e0;
            }
        };

        if let Some(dom) = self.reader.domain_sidecar()
            && let Some(pid) = dom.protein_id_for_seq(primary_sid)
        {
            let locus_range = dom.protein_locus_range(pid);
            for (locus_idx, locus) in locus_range.zip(dom.protein_loci(pid)) {
                if let Some(rep_sid) = SeqId::new(locus.rep_seq_id) {
                    visit(rep_sid);
                }
                if let Ok(lid_u32) = u32::try_from(locus_idx)
                    && let Some(lid) = pvault_core::types::DomainLocusId::new(lid_u32)
                {
                    for &raw_sid in dom.locus_seq_ids(lid) {
                        if let Some(sib_sid) = SeqId::new(raw_sid) {
                            visit(sib_sid);
                        }
                    }
                }
            }
            return;
        }
        if let Ok(primary_acc) = self.reader.metadata().get_accession(primary_sid) {
            let stem = AccessionDomainQuery::parse(&primary_acc).stem_without_range;
            if !stem.is_empty()
                && let Some(limit) = NonZeroU32::new(64)
            {
                for (cand_sid, cand_acc) in self
                    .reader
                    .metadata()
                    .lookup_accession_stem_fast(stem, limit)
                {
                    if AccessionDomainQuery::parse(&cand_acc)
                        .stem_without_range
                        .eq_ignore_ascii_case(stem)
                    {
                        visit(cand_sid);
                    }
                }
            }
        }
    }

    fn canonicalize_loaded_p3d_chain(
        &self,
        join_idx: &super::P3dJoinIndex,
        mut resolved: pvault_storage::p3d::ResolvedP3dChain,
    ) -> pvault_storage::p3d::ResolvedP3dChain {
        let Some(win) = self.resolve_canonical_p3d_chain_window(
            join_idx,
            RawChainWindowInput {
                chain_id: resolved.chain_id,
                full_len: resolved.span.len_u16(),
                raw_span_start: resolved.span.start().get(),
                is_experimental: resolved.source.is_experimental(),
                chain_gap_runs: &resolved.ensemble.state0.gap_runs,
            },
        ) else {
            return resolved;
        };
        let full_len = resolved.span.len();
        let range = win.atom_range();
        if (range == (0..full_len) || resolved.slice_to_range(range))
            && resolved.span.start().get() != win.canonical_origin_0based
        {
            let _ = resolved.set_canonical_origin_0based(win.canonical_origin_0based);
        }
        resolved
    }

    /// Resolves and loads a `.p3d` chain against this service's attached `.p3d` vault, applying
    /// reverse `.p3djoin` v8 expression-tag stripping, `AfdbModelSelector` modality probing,
    /// lazy SIFTS homology gating, and canonical origin rebasing (`"6S9Z_A"`, `"1M17_A"`)
    /// whenever `!force_full_chain` (`INV-GEOM-COORD-PROJECTION-1`, `INV-3DI-QUERY-CERTIFIED-FIRST-1`).
    pub fn resolve_and_load_p3d_chain_canonical(
        &self,
        selector: &str,
        force_full_chain: bool,
    ) -> anyhow::Result<pvault_storage::p3d::ResolvedP3dChain> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        let parsed = P3dChainSelector::parse(selector)
            .ok_or_else(|| GeometryCoordError::InvalidSelectorSyntax(selector.to_owned()))?;
        if force_full_chain {
            return p3d.resolve_and_load_chain_by_p3d_selector(parsed);
        }
        let join_idx = self.p3d_join_bitmaps();
        match parsed {
            P3dChainSelector::ByChainId(cid) => {
                let raw =
                    p3d.resolve_and_load_chain_by_p3d_selector(P3dChainSelector::ByChainId(cid))?;
                Ok(match join_idx {
                    Some(j) => self.canonicalize_loaded_p3d_chain(j, raw),
                    None => raw,
                })
            }
            P3dChainSelector::ByAccession(trimmed) => {
                let fallback_1d = self.resolve_full_length_1d_fallback_for_p3d(trimmed);
                p3d.try_resolve_accession_candidates_with(
                    trimmed,
                    fallback_1d.as_deref(),
                    |chain, sifts_rebased, dom_range| {
                        let mut canon = if !sifts_rebased && let Some(j) = join_idx {
                            self.canonicalize_loaded_p3d_chain(j, chain)
                        } else {
                            chain
                        };
                        if let Some((s1, e1)) = dom_range {
                            slice_chain_by_canonical_range(&mut canon, s1, e1).then_some(canon)
                        } else {
                            Some(canon)
                        }
                    },
                )
            }
        }
    }

    fn resolve_full_length_1d_fallback_for_p3d(&self, trimmed: &str) -> Option<Vec<Residue>> {
        if self.reader.entity_kind() != pvault_core::types::VaultEntityKind::FullLengthProtein
            || AfdbModelSelector::parse(trimmed).is_some()
        {
            return None;
        }
        let pa = AccessionDomainQuery::parse(trimmed);
        for probe in [pa.stem_without_range, pa.bare_accession, pa.raw_query] {
            if !probe.is_empty()
                && let Some(sid) = self.lookup_first_masked_pvault_seq(probe, false)
                && let Ok(seq) = self.reader.decode_sequence(sid)
                && !seq.is_empty()
            {
                return Some(seq);
            }
        }
        None
    }

    fn measure_canonical_p3d_chain_geometry(
        &self,
        selector: &str,
        contact_pairs: &[ResidueContactQuery],
        constellation: Option<&pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let resolved = self.resolve_and_load_p3d_chain_canonical(selector, false)?;
        let origin_0based = resolved.span.start().get();
        let mut report = evaluate_3d_geometry_report_rebased(GeometryReportEvalInput {
            seq_id: resolved.chain_id.get(),
            accession: resolved.accession,
            origin_0based,
            seq_residues: &resolved.residues,
            ensemble: &resolved.ensemble,
            precomputed_3di: Some(&resolved.states_3di),
            contact_pairs,
            col_entropies: None,
            bound_cofactors: &resolved.bound_cofactors,
            raw_cofactor_contacts_0based: &resolved.cofactor_contact_positions,
        })?;
        if let Some(spec) = constellation
            && spec.matches_stage1_residues_with_gaps(
                &resolved.residues,
                origin_0based,
                &report.polymer_gap_runs,
            )
        {
            let atoms = resolved
                .ensemble
                .state0
                .reconstruct_full(&resolved.residues)?;
            report.constellation_matches = spec
                .evaluate_stage2_match_with_gaps(
                    &resolved.residues,
                    &atoms,
                    origin_0based,
                    &report.polymer_gap_runs,
                )
                .unwrap_or_default();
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
        if let Some(seq_id) = self.reader.metadata().lookup_accession(trimmed)
            && self
                .universe_mask()
                .is_none_or(|u| u.contains(seq_id.get()))
        {
            let mut query = Geometry3dQuery::new(seq_id, contact_pairs);
            query.constellation = constellation;
            return self.measure_3d_geometry(&query);
        }
        if AfdbModelSelector::parse(trimmed).is_some() {
            if self.structure_vault.is_some() {
                return self.measure_canonical_p3d_chain_geometry(
                    trimmed,
                    &contact_pairs,
                    constellation.as_ref(),
                );
            }
            anyhow::bail!(
                "No .p3d structure vault attached to resolve AlphaFold selector '{trimmed}'"
            );
        }
        let prefer_pvault_stem = self.reader.entity_kind()
            == pvault_core::types::VaultEntityKind::FullLengthProtein
            || AccessionDomainQuery::parse(trimmed)
                .domain_range_1based
                .is_some();
        if prefer_pvault_stem
            && let Some(seq_id) = self.lookup_first_masked_pvault_seq(trimmed, false)
        {
            let mut query = Geometry3dQuery::new(seq_id, contact_pairs);
            query.constellation = constellation;
            return self.measure_3d_geometry(&query);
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
        if let Some(seq_id) = self.reader.metadata().lookup_accession(trimmed)
            && self
                .universe_mask()
                .is_none_or(|u| u.contains(seq_id.get()))
        {
            return self.export_sequence_pdb(seq_id, state_idx);
        }
        if AfdbModelSelector::parse(trimmed).is_some() {
            let p3d = self.structure_vault.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "No .p3d structure vault attached to resolve AlphaFold selector '{trimmed}'"
                )
            })?;
            let resolved = self.resolve_and_load_p3d_chain_canonical(trimmed, false)?;
            return format_loaded_p3d_chain_pdb(p3d, &resolved, state_idx);
        }
        let prefer_pvault_stem = self.reader.entity_kind()
            == pvault_core::types::VaultEntityKind::FullLengthProtein
            || AccessionDomainQuery::parse(trimmed)
                .domain_range_1based
                .is_some();
        if prefer_pvault_stem
            && let Some(seq_id) = self.lookup_first_masked_pvault_seq(trimmed, false)
        {
            return self.export_sequence_pdb(seq_id, state_idx);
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

    /// Executes structural `State3Di` homology search against the attached `.p3d` vault.
    pub fn search_3di_homologs(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        p3d.search_3di_homologs(input, min_pct_id_3di, limit)
    }

    /// Resolves a flexible query string (inline `.pdb`/`.cif` coordinates, `.p3d` chain selector,
    /// `.pvault` accession, or raw 1D amino acid sequence) and executes structural `State3Di`
    /// homology search against the attached `.p3d` vault (`RM-45`, `INV-INLINE-3DI-QUERY-ENCODE`).
    pub fn search_3di_by_query_str(
        &self,
        query: &str,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let params =
            crate::reader::Structural3DiSearchParams::from_min_3di_and_limit(min_pct_id_3di, limit);
        self.search_3di_with_params(query, &params, &super::MetadataFilterSpec::default())
    }

    /// Executes structural `State3Di` homology search with full [`crate::reader::Structural3DiSearchParams`]
    /// and a 66-field chain-space [`super::MetadataFilterSpec`] (`INV-3DI-CHAIN-FILTER-PARITY-1`).
    pub fn search_3di_with_params(
        &self,
        query: &str,
        params: &crate::reader::Structural3DiSearchParams,
        filter: &super::MetadataFilterSpec,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        execute_3di_search_with_services(
            p3d,
            Structural3DiQueryServices {
                filter_services: &[self],
                query_resolution_services: &[self],
            },
            query,
            params,
            filter,
        )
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

/// Strictly separated `filter_services` vs. `query_resolution_services` slices for
/// [`execute_3di_search_with_services`] (`INV-3DI-QUERY-CERTIFIED-FIRST-1`).
pub struct Structural3DiQueryServices<'a, S: VaultStorage> {
    /// Target vault service(s) explicitly requested by the caller; ONLY these services evaluate
    /// vault-local relational predicates (`seq_id`, `cluster_id`, `family_id`, `tier`, `@handle`).
    pub filter_services: &'a [&'a VaultService<S>],
    /// All registered sibling services sharing the same `Arc<StructureVaultReader>`, used solely
    /// for query accession/selector resolution and `dedup_by_protein` canonical stem lookup.
    pub query_resolution_services: &'a [&'a VaultService<S>],
}

impl<S: VaultStorage> Copy for Structural3DiQueryServices<'_, S> {}

impl<S: VaultStorage> Clone for Structural3DiQueryServices<'_, S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Copy, Clone)]
enum ExplicitChain3DiKind<'a> {
    ChainId(P3dChainId),
    AfdbModel(AfdbModelSelector<'a>),
    ExperimentalPdbChain(&'a str),
}

#[derive(Copy, Clone)]
enum Query3DiClassification<'a> {
    InlineStructureText(&'a str),
    ExplicitP3dChainSelector(ExplicitChain3DiKind<'a>),
    ProteinOrDomainAccession(&'a str),
    RawSequenceOrFasta(&'a str),
}

fn classify_3di_query_string<'a, S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<S>,
    trimmed: &'a str,
) -> Query3DiClassification<'a> {
    if pvault_3d::pdb_ingest::looks_like_inline_structure_text(trimmed) {
        return Query3DiClassification::InlineStructureText(trimmed);
    }
    if trimmed.starts_with('>') || trimmed.contains('\n') {
        return Query3DiClassification::RawSequenceOrFasta(trimmed);
    }
    if trimmed.contains('\\') || has_structure_file_extension(trimmed) {
        return Query3DiClassification::RawSequenceOrFasta(trimmed);
    }
    if let Some(P3dChainSelector::ByChainId(cid)) = P3dChainSelector::parse(trimmed) {
        return Query3DiClassification::ExplicitP3dChainSelector(ExplicitChain3DiKind::ChainId(
            cid,
        ));
    }
    if let Some(af) = AfdbModelSelector::parse(trimmed) {
        return Query3DiClassification::ExplicitP3dChainSelector(ExplicitChain3DiKind::AfdbModel(
            af,
        ));
    }
    if trimmed.len() <= 128 {
        let before_slash = match trimmed.rsplit_once('/') {
            Some((prefix, range_str))
                if !prefix.contains('/')
                    && range_str.split_once('-').is_some_and(|(s, e)| {
                        s.parse::<u16>().is_ok_and(|v| v > 0)
                            && e.parse::<u16>().is_ok_and(|v| v > 0)
                    }) =>
            {
                prefix
            }
            _ => trimmed,
        };
        if !before_slash.contains('/') && p3d.has_experimental_primary_accession(before_slash) {
            return Query3DiClassification::ExplicitP3dChainSelector(
                ExplicitChain3DiKind::ExperimentalPdbChain(trimmed),
            );
        }
        return Query3DiClassification::ProteinOrDomainAccession(trimmed);
    }
    Query3DiClassification::RawSequenceOrFasta(trimmed)
}

/// Canonical single-source `3Di` structural homology query router shared across `VaultService`,
/// `VaultGroup` / federated search, CLI, MCP, `/api/v1/search?mode=3di`, and
/// `/api/v1/p3d/search?mode=3di` (`INV-3DI-QUERY-CERTIFIED-FIRST-1`,
/// `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
pub fn execute_3di_search_with_services<S: VaultStorage>(
    p3d: &std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
    services: Structural3DiQueryServices<'_, S>,
    query: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter: &super::MetadataFilterSpec,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    params.validate()?;
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let candidate_chains_opt = if filter.expr.is_all() {
        None
    } else {
        let bm = super::p3d_chain_filter::eval_p3d_chain_filter_expr(
            p3d,
            services.filter_services,
            &filter.expr,
        )?;
        if bm.is_empty() {
            return Ok(Vec::new());
        }
        Some(bm)
    };
    let ordered_resolution_services =
        order_service_refs_for_accession(services.query_resolution_services, trimmed);
    let stem_resolver = |cid: P3dChainId| -> Option<String> {
        super::p3d_chain_filter::resolve_joined_accession_for_chain(
            &ordered_resolution_services,
            cid,
        )
    };
    let filter_ctx = crate::reader::P3dSearchFilterCtx {
        source_filter: pvault_storage::p3d::P3dSourceFilter::AllSources,
        candidate_chains: candidate_chains_opt.as_ref(),
        p3djoin_stem_resolver: params.dedup_by_protein.then_some(&stem_resolver),
    };
    dispatch_classified_3di_query(
        p3d,
        &ordered_resolution_services,
        trimmed,
        params,
        filter_ctx,
    )
}

fn dispatch_classified_3di_query<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    ordered_resolution_services: &[&VaultService<S>],
    trimmed: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    match classify_3di_query_string(p3d, trimmed) {
        Query3DiClassification::InlineStructureText(inline_text) => {
            let inline = pvault_3d::pdb_ingest::encode_inline_structure_query(inline_text)?;
            p3d.search_3di_homologs_with_params(
                P3dStructuralQueryInput::BySequenceAnd3Di {
                    residues: &inline.residues,
                    states_3di: &inline.states_3di,
                    query_frame: Some(&inline.frame),
                },
                params,
                filter_ctx,
            )
        }
        Query3DiClassification::ExplicitP3dChainSelector(kind) => execute_explicit_chain_3di_query(
            p3d,
            ordered_resolution_services,
            trimmed,
            kind,
            params,
            filter_ctx,
        ),
        Query3DiClassification::ProteinOrDomainAccession(acc_query) => {
            execute_accession_or_fallback_3di_query(
                p3d,
                ordered_resolution_services,
                acc_query,
                params,
                filter_ctx,
            )
        }
        Query3DiClassification::RawSequenceOrFasta(raw_seq) => {
            execute_raw_sequence_or_fasta_3di_query(p3d, raw_seq, params, filter_ctx)
        }
    }
}

fn execute_explicit_chain_3di_query<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    ordered_resolution_services: &[&VaultService<S>],
    trimmed: &str,
    kind: ExplicitChain3DiKind<'_>,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    match kind {
        ExplicitChain3DiKind::ChainId(cid) => {
            let resolved =
                p3d.resolve_and_load_chain_by_p3d_selector(P3dChainSelector::ByChainId(cid))?;
            p3d.search_3di_homologs_with_params(
                P3dStructuralQueryInput::BySequenceAnd3Di {
                    residues: &resolved.residues,
                    states_3di: &resolved.states_3di,
                    query_frame: Some(&resolved.ensemble.state0),
                },
                params,
                filter_ctx,
            )
        }
        ExplicitChain3DiKind::ExperimentalPdbChain(raw_sel) => {
            let resolved =
                p3d.resolve_and_load_chain_by_p3d_selector(P3dChainSelector::ByAccession(raw_sel))?;
            p3d.search_3di_homologs_with_params(
                P3dStructuralQueryInput::BySequenceAnd3Di {
                    residues: &resolved.residues,
                    states_3di: &resolved.states_3di,
                    query_frame: Some(&resolved.ensemble.state0),
                },
                params,
                filter_ctx,
            )
        }
        ExplicitChain3DiKind::AfdbModel(af) => {
            if let Ok(resolved) =
                p3d.resolve_and_load_chain_by_p3d_selector(P3dChainSelector::ByAccession(trimmed))
            {
                return p3d.search_3di_homologs_with_params(
                    P3dStructuralQueryInput::BySequenceAnd3Di {
                        residues: &resolved.residues,
                        states_3di: &resolved.states_3di,
                        query_frame: Some(&resolved.ensemble.state0),
                    },
                    params,
                    filter_ctx,
                );
            }
            if p3d.has_non_experimental_afdb_chain_for_ac(af.ac) {
                anyhow::bail!(
                    "AlphaFold selector '{trimmed}' did not match any modeled fragment or canonical span for '{}' in .p3d",
                    af.ac
                );
            }
            for &svc in ordered_resolution_services {
                if let Some(seq_id) = svc.lookup_first_masked_pvault_seq(af.ac, false) {
                    let full_res = svc.reader.decode_sequence(seq_id)?;
                    let slice = slice_1d_residues_for_afdb_range(&full_res, af, trimmed)?;
                    return p3d.search_3di_homologs_with_params(
                        P3dStructuralQueryInput::BySequenceOnly { residues: slice },
                        params,
                        filter_ctx,
                    );
                }
            }
            anyhow::bail!(
                "AlphaFold selector '{trimmed}' did not match any .p3d chain or .pvault sequence"
            )
        }
    }
}

#[inline]
fn spans_have_reciprocal_half_overlap(cand_1b: (u16, u16), req_1b: (u16, u16)) -> bool {
    let s = cand_1b.0.max(req_1b.0);
    let e = cand_1b.1.min(req_1b.1);
    if e < s {
        return false;
    }
    let cand_len = cand_1b.1.saturating_sub(cand_1b.0).saturating_add(1);
    let req_len = req_1b.1.saturating_sub(req_1b.0).saturating_add(1);
    (u32::from(e - s) + 1) * 2 >= u32::from(cand_len.max(req_len))
}

fn slice_1d_residues_for_afdb_range<'a>(
    full_res: &'a [Residue],
    af: AfdbModelSelector<'_>,
    trimmed: &str,
) -> anyhow::Result<&'a [Residue]> {
    const AFDB_FRAGMENT_WINDOW_AA: usize = 1400;
    const AFDB_FRAGMENT_STRIDE_AA: usize = 200;

    if full_res.is_empty() {
        anyhow::bail!("Empty sequence for AlphaFold selector '{trimmed}'");
    }
    let (frag_start_0, frag_end_0) = if af.fragment_num == 1 {
        (0usize, full_res.len().min(AFDB_FRAGMENT_WINDOW_AA))
    } else {
        let prev_end = AFDB_FRAGMENT_STRIDE_AA
            .saturating_mul(usize::from(af.fragment_num - 2))
            .saturating_add(AFDB_FRAGMENT_WINDOW_AA);
        if full_res.len() <= AFDB_FRAGMENT_WINDOW_AA || prev_end >= full_res.len() {
            anyhow::bail!(
                "AlphaFold fragment F{} in '{trimmed}' does not exist for sequence length {}",
                af.fragment_num,
                full_res.len()
            );
        }
        let start_0 = AFDB_FRAGMENT_STRIDE_AA.saturating_mul(usize::from(af.fragment_num - 1));
        (
            start_0,
            full_res
                .len()
                .min(start_0.saturating_add(AFDB_FRAGMENT_WINDOW_AA)),
        )
    };
    let Some((s1, e1)) = af.domain_range_1based else {
        return Ok(&full_res[frag_start_0..frag_end_0]);
    };
    let s0 = usize::from(s1.get() - 1);
    let e0 = usize::from(e1.get());
    if s0 < frag_start_0 || e0 > frag_end_0 {
        anyhow::bail!(
            "Domain range {}-{} on '{trimmed}' lies outside AlphaFold fragment F{} bounds ({}..={})",
            s1.get(),
            e1.get(),
            af.fragment_num,
            frag_start_0 + 1,
            frag_end_0
        );
    }
    Ok(&full_res[s0..e0])
}

fn execute_accession_or_fallback_3di_query<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    ordered_resolution_services: &[&VaultService<S>],
    trimmed: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    // Tier 3a: Certified non-ranged/matched `.pvault` + `P3DJOIN2` v8 ensemble
    let mut cached_1d_hit: Option<(&VaultService<S>, SeqId)> = None;
    for &svc in ordered_resolution_services {
        if let Some(seq_id) = svc.lookup_first_masked_pvault_seq(trimmed, false) {
            if cached_1d_hit.is_none() {
                cached_1d_hit = Some((svc, seq_id));
            }
            let residues = svc.reader.decode_sequence(seq_id)?;
            if let Ok(resolved_3d) = svc.resolve_sequence_ensemble_3d(seq_id, &residues)
                && let Some(states_3di) = resolved_3d.states_3di
            {
                let active_residues = if resolved_3d.chain_residues.len() == states_3di.len() {
                    &resolved_3d.chain_residues
                } else {
                    &residues
                };
                return p3d.search_3di_homologs_with_params(
                    P3dStructuralQueryInput::BySequenceAnd3Di {
                        residues: active_residues,
                        states_3di: &states_3di,
                        query_frame: Some(&resolved_3d.ensemble.state0),
                    },
                    params,
                    filter_ctx,
                );
            }
        }
    }

    // Tier 3b: Homology-gated `.p3d` accession resolution
    if let Some(sel) = P3dChainSelector::parse(trimmed)
        && let Ok(resolved) = p3d.resolve_and_load_chain_by_p3d_selector(sel)
    {
        return p3d.search_3di_homologs_with_params(
            P3dStructuralQueryInput::BySequenceAnd3Di {
                residues: &resolved.residues,
                states_3di: &resolved.states_3di,
                query_frame: Some(&resolved.ensemble.state0),
            },
            params,
            filter_ctx,
        );
    }

    // Tier 3c: `.pvault` fallback (`allow_ranged_on_unranged_query = true` or `BySequenceOnly`)
    if let Some((svc, seq_id)) = cached_1d_hit {
        let residues = svc.reader.decode_sequence(seq_id)?;
        return p3d.search_3di_homologs_with_params(
            P3dStructuralQueryInput::BySequenceOnly {
                residues: &residues,
            },
            params,
            filter_ctx,
        );
    }
    for &svc in ordered_resolution_services {
        if let Some(seq_id) = svc.lookup_first_masked_pvault_seq(trimmed, true) {
            let residues = svc.reader.decode_sequence(seq_id)?;
            if let Ok(resolved_3d) = svc.resolve_sequence_ensemble_3d(seq_id, &residues)
                && let Some(states_3di) = resolved_3d.states_3di
            {
                let active_residues = if resolved_3d.chain_residues.len() == states_3di.len() {
                    &resolved_3d.chain_residues
                } else {
                    &residues
                };
                return p3d.search_3di_homologs_with_params(
                    P3dStructuralQueryInput::BySequenceAnd3Di {
                        residues: active_residues,
                        states_3di: &states_3di,
                        query_frame: Some(&resolved_3d.ensemble.state0),
                    },
                    params,
                    filter_ctx,
                );
            }
            return p3d.search_3di_homologs_with_params(
                P3dStructuralQueryInput::BySequenceOnly {
                    residues: &residues,
                },
                params,
                filter_ctx,
            );
        }
    }
    if let Some(res) = try_tier3c_ranged_full_length_1d_slice(
        p3d,
        ordered_resolution_services,
        trimmed,
        params,
        filter_ctx,
    )? {
        return Ok(res);
    }

    execute_raw_sequence_or_fasta_3di_query(p3d, trimmed, params, filter_ctx)
}

fn try_tier3c_ranged_full_length_1d_slice<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    ordered_resolution_services: &[&VaultService<S>],
    trimmed: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Option<Vec<P3dStructuralSearchHitDto>>> {
    let parsed = AccessionDomainQuery::parse(trimmed);
    let Some((s1, e1)) = parsed.domain_range_1based else {
        return Ok(None);
    };
    if parsed.stem_without_range.is_empty() {
        return Ok(None);
    }
    if p3d
        .resolve_primary_chain_id_for_selector(parsed.stem_without_range)
        .is_some()
    {
        anyhow::bail!(
            "Domain range {}-{} on '{trimmed}' lies outside the modeled canonical span in .p3d",
            s1.get(),
            e1.get()
        );
    }
    let s0 = usize::from(s1.get() - 1);
    let e0 = usize::from(e1.get());
    for &svc in ordered_resolution_services {
        if svc.reader.entity_kind() != pvault_core::types::VaultEntityKind::FullLengthProtein {
            continue;
        }
        if let Some(seq_id) = svc.lookup_first_masked_pvault_seq(parsed.stem_without_range, false) {
            let full_res = svc.reader.decode_sequence(seq_id)?;
            let slice = full_res.get(s0..e0).ok_or_else(|| {
                anyhow::anyhow!(
                    "Domain range {}-{} on '{trimmed}' exceeds sequence length {}",
                    s1.get(),
                    e1.get(),
                    full_res.len()
                )
            })?;
            let hits = p3d.search_3di_homologs_with_params(
                P3dStructuralQueryInput::BySequenceOnly { residues: slice },
                params,
                filter_ctx,
            )?;
            return Ok(Some(hits));
        }
    }
    Ok(None)
}

fn execute_raw_sequence_or_fasta_3di_query(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    trimmed: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    if !trimmed.starts_with('>')
        && !trimmed.contains('\n')
        && (trimmed.contains('/')
            || trimmed.contains('\\')
            || has_structure_file_extension(trimmed))
    {
        anyhow::bail!(
            "Query '{trimmed}' did not match any .p3d chain or .pvault accession (server-side file path loading is disabled; pass inline PDB/mmCIF coordinates or read the file on the client)"
        );
    }

    if !trimmed.starts_with('>') {
        if let Some(bad_byte) = trimmed
            .bytes()
            .find(|&b| !b.is_ascii_whitespace() && Residue::from_ascii(b).is_none())
        {
            anyhow::bail!(
                "Query '{trimmed}' did not match any .p3d chain or .pvault accession and contains invalid headerless sequence character '{}'",
                char::from(bad_byte)
            );
        }
        let residues: Vec<Residue> = trimmed.bytes().filter_map(Residue::from_ascii).collect();
        if residues.is_empty() {
            anyhow::bail!(
                "Query '{trimmed}' did not match any .p3d chain or .pvault accession and contained no valid amino acid residues"
            );
        }
        return p3d.search_3di_homologs_with_params(
            P3dStructuralQueryInput::BySequenceOnly {
                residues: &residues,
            },
            params,
            filter_ctx,
        );
    }

    let mut residues = Vec::new();
    for line in trimmed.lines() {
        if !line.trim_start().starts_with('>') {
            residues.extend(line.bytes().filter_map(Residue::from_ascii));
        }
    }
    if residues.is_empty() {
        anyhow::bail!(
            "Query '{trimmed}' did not match any .p3d chain or .pvault accession and contained no valid amino acid residues"
        );
    }
    p3d.search_3di_homologs_with_params(
        P3dStructuralQueryInput::BySequenceOnly {
            residues: &residues,
        },
        params,
        filter_ctx,
    )
}

impl<S: VaultStorage> VaultService<S> {
    /// Evaluates one or more Tier 3B 3D [`pvault_3d::ConstellationSpec`] predicates (`RM-46`,
    /// `INV-P3D-CONSTELLATION-TRIAD`, `INV-SCOPED-3D-CONSTELLATION`) over `candidates`:
    /// - Enforces `candidates.len() <= MAX_3D_CONSTELLATION_CANDIDATES` (`4,096`).
    /// - Executes coupled Stage 1 5-bit residue multiplicity/position filtering (`~50 ns`/chain)
    ///   across all `preds` before decoding `AnchoredTorsionFrame` or reconstructing `NeRF` coordinates.
    pub(crate) fn eval_p3d_constellation_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        preds: &[(&pvault_3d::ConstellationSpec, crate::dsl::PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        let owned_cands;
        let base: &RoaringBitmap = if let Some(c) = candidates {
            c
        } else {
            owned_cands =
                self.eval_has_3d_filter(None, crate::service::ConformationFilter::With3dEnsemble);
            &owned_cands
        };
        if base.is_empty() || preds.is_empty() {
            return Ok(base.clone());
        }
        let cand_count = base.len();
        if cand_count > pvault_3d::MAX_3D_CONSTELLATION_CANDIDATES as u64 {
            anyhow::bail!(
                "3D constellation filter requires at most {} candidate sequences (got {}); narrow the search first with a family, taxonomy, motif, or @handle pre-filter",
                pvault_3d::MAX_3D_CONSTELLATION_CANDIDATES,
                cand_count
            );
        }
        let Some(p3d) = self.structure_vault.as_ref() else {
            return Ok(RoaringBitmap::new());
        };
        let raw_ids: Vec<u32> = base.iter().collect();
        let matched_ids: Vec<u32> = if raw_ids.len() >= 16 {
            let chunk_len = raw_ids
                .len()
                .div_ceil(rayon::current_num_threads().max(1) * 2)
                .max(8);
            raw_ids
                .par_chunks(chunk_len)
                .map(|chunk| -> anyhow::Result<Vec<u32>> {
                    let mut run_entries = Vec::new();
                    let mut scratch_res = Vec::new();
                    let mut local = Vec::new();
                    for &raw_id in chunk {
                        let Some(seq_id) = SeqId::new(raw_id) else {
                            continue;
                        };
                        if self.seq_matches_constellation_preds(
                            p3d,
                            seq_id,
                            preds,
                            &mut run_entries,
                            &mut scratch_res,
                        )? {
                            local.push(raw_id);
                        }
                    }
                    Ok(local)
                })
                .collect::<anyhow::Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect()
        } else {
            let mut run_entries = Vec::new();
            let mut scratch_res = Vec::new();
            let mut local = Vec::new();
            for &raw_id in &raw_ids {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                if self.seq_matches_constellation_preds(
                    p3d,
                    seq_id,
                    preds,
                    &mut run_entries,
                    &mut scratch_res,
                )? {
                    local.push(raw_id);
                }
            }
            local
        };
        Ok(RoaringBitmap::from_sorted_iter(matched_ids).unwrap_or_default())
    }

    /// Evaluates a 2-stage 3D [`pvault_3d::ConstellationSpec`] across candidate sequences matching
    /// an optional `WHERE` clause (or `All` when `None`) and returns up to `limit` witness records.
    pub fn measure_3d_constellation_batch(
        &self,
        raw_spec: &str,
        where_clause: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<super::SearchResultWithBitmap<ConstellationBatchReportDto>> {
        let spec = pvault_3d::ConstellationSpec::parse(raw_spec)?;
        let expr = crate::dsl::FilterExpr::parse_opt(where_clause)?;
        self.measure_3d_constellation_batch_expr(&spec, raw_spec, &expr, limit)
    }

    /// Evaluates a 2-stage 3D [`pvault_3d::ConstellationSpec`] across candidate sequences matching
    /// `prefilter`, enforcing `candidate_seq_count <= MAX_3D_CONSTELLATION_CANDIDATES` (`4,096`)
    /// and returning both the matched `RoaringBitmap` and a [`ConstellationBatchReportDto`].
    pub fn measure_3d_constellation_batch_expr(
        &self,
        spec: &pvault_3d::ConstellationSpec,
        raw_spec: &str,
        prefilter: &crate::dsl::FilterExpr,
        limit: usize,
    ) -> anyhow::Result<super::SearchResultWithBitmap<ConstellationBatchReportDto>> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        let cands = if matches!(prefilter, crate::dsl::FilterExpr::All) {
            self.eval_has_3d_filter(None, crate::service::ConformationFilter::With3dEnsemble)
        } else {
            let pre_bm = self.evaluate_filter_expr(prefilter)?;
            self.eval_has_3d_filter(
                Some(&pre_bm),
                crate::service::ConformationFilter::With3dEnsemble,
            )
        };
        let candidate_seq_count = cands.len();
        if candidate_seq_count > pvault_3d::MAX_3D_CONSTELLATION_CANDIDATES as u64 {
            anyhow::bail!(
                "3D constellation filter requires at most {} candidate sequences (got {}); narrow the search first with a family, taxonomy, motif, or @handle pre-filter",
                pvault_3d::MAX_3D_CONSTELLATION_CANDIDATES,
                candidate_seq_count
            );
        }
        let raw_ids: Vec<u32> = cands.iter().collect();
        let eval_outcomes = self.eval_constellation_candidate_batch(p3d, &raw_ids, spec)?;

        let mut stage1_passed_count = 0u64;
        let mut matched_ids = Vec::new();
        for (raw_id, s1, s2) in eval_outcomes {
            if s1 {
                stage1_passed_count += 1;
            }
            if s2 {
                matched_ids.push(raw_id);
            }
        }
        let matched_seq_count = matched_ids.len() as u64;
        let bitmap =
            RoaringBitmap::from_sorted_iter(matched_ids.iter().copied()).unwrap_or_default();

        let take_hits = limit.min(matched_ids.len());
        let mut hits = Vec::with_capacity(take_hits);
        let mut run_entries = Vec::new();
        let mut scratch_res = Vec::new();
        for &raw_id in matched_ids.iter().take(take_hits) {
            if let Some(seq_id) = SeqId::new(raw_id)
                && let Some(hit) = self.materialize_constellation_chain_hit(
                    p3d,
                    seq_id,
                    spec,
                    &mut run_entries,
                    &mut scratch_res,
                )?
            {
                hits.push(hit);
            }
        }

        Ok(super::SearchResultWithBitmap {
            dto: ConstellationBatchReportDto {
                constellation: raw_spec.trim().to_owned(),
                candidate_seq_count,
                stage1_passed_count,
                matched_seq_count,
                hits,
            },
            matched_bitmap: bitmap,
        })
    }

    fn eval_constellation_candidate_batch(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        raw_ids: &[u32],
        spec: &pvault_3d::ConstellationSpec,
    ) -> anyhow::Result<Vec<(u32, bool, bool)>> {
        if raw_ids.len() >= 16 {
            let chunk_len = raw_ids
                .len()
                .div_ceil(rayon::current_num_threads().max(1) * 2)
                .max(8);
            raw_ids
                .par_chunks(chunk_len)
                .map(|chunk| -> anyhow::Result<Vec<(u32, bool, bool)>> {
                    let mut run_entries = Vec::new();
                    let mut scratch_res = Vec::new();
                    let mut local = Vec::with_capacity(chunk.len());
                    for &raw_id in chunk {
                        let Some(seq_id) = SeqId::new(raw_id) else {
                            continue;
                        };
                        let (s1, s2) = self.eval_seq_constellation_stages(
                            p3d,
                            seq_id,
                            spec,
                            &mut run_entries,
                            &mut scratch_res,
                        )?;
                        local.push((raw_id, s1, s2));
                    }
                    Ok(local)
                })
                .collect::<anyhow::Result<Vec<_>>>()
                .map(|chunks| chunks.into_iter().flatten().collect())
        } else {
            let mut run_entries = Vec::new();
            let mut scratch_res = Vec::new();
            let mut local = Vec::with_capacity(raw_ids.len());
            for &raw_id in raw_ids {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                let (s1, s2) = self.eval_seq_constellation_stages(
                    p3d,
                    seq_id,
                    spec,
                    &mut run_entries,
                    &mut scratch_res,
                )?;
                local.push((raw_id, s1, s2));
            }
            Ok(local)
        }
    }

    pub(crate) fn certify_exempt_p3d_entries_for_seq(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_seq: &mut Vec<Residue>,
        scratch_chain: &mut Vec<Residue>,
    ) {
        run_entries.clear();
        let Some(seq_entry) = self.reader.seq_entry(seq_id) else {
            return;
        };
        let Ok(decoded) = self.reader.decode_sequence(seq_id) else {
            return;
        };
        *scratch_seq = decoded;
        if scratch_seq.is_empty() {
            return;
        }
        let acc = self.reader.metadata().get_accession(seq_id).ok();
        let explicit_domain = acc
            .as_deref()
            .and_then(|a| AccessionDomainQuery::parse(a).domain_range_1based);
        let mut candidates = Vec::new();
        let mut acc_cids = Vec::new();
        if let Some(ref a) = acc {
            for cid in p3d.resolve_matching_chain_ids_for_accession(a, seq_entry.seq_len) {
                if !acc_cids.contains(&cid) {
                    acc_cids.push(cid);
                }
                if !candidates.contains(&cid) {
                    candidates.push(cid);
                }
            }
        }
        for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
            scratch_seq,
        ))) {
            if !candidates.contains(&cid) {
                candidates.push(cid);
            }
        }
        if candidates.is_empty() {
            return;
        }
        let view = p3d.index_view();
        let soa = view.soa_3d();
        let packed_table = p3d.packed_residue_table();
        for cid in candidates {
            let Some(chain_entry) = view.chain_entry(cid) else {
                continue;
            };
            let is_hash_only = acc.is_some() && !acc_cids.contains(&cid);
            let c_idx = cid.get() as usize;
            let unpacked = packed_table
                .as_ref()
                .and_then(|tbl| {
                    tbl.resolve_residue_slice(cid, 0, chain_entry.span_len)
                        .map(|sl| sl.unpack_into(scratch_chain))
                })
                .unwrap_or(false);
            let win_opt = if unpacked {
                certify_homologous_chain_window(ChainHomologyMatchInput {
                    target_seq: scratch_seq,
                    explicit_domain_1based: explicit_domain,
                    chain_residues: scratch_chain,
                    chain_span_start_0based: chain_entry.span_start,
                    chain_gap_runs: soa.chain_gap_runs(c_idx),
                    is_experimental: soa
                        .source(c_idx)
                        .is_some_and(StructureSource::is_experimental),
                })
            } else if let Ok(loaded) = p3d.load_chain(cid) {
                certify_homologous_chain_window(ChainHomologyMatchInput {
                    target_seq: scratch_seq,
                    explicit_domain_1based: explicit_domain,
                    chain_residues: &loaded.residues,
                    chain_span_start_0based: chain_entry.span_start,
                    chain_gap_runs: &loaded.ensemble.state0.gap_runs,
                    is_experimental: loaded.source.is_experimental(),
                })
            } else {
                None
            };
            if let Some(win) = win_opt
                && !(is_hash_only && win.flags.is_partial_seq_subspan())
            {
                run_entries.push(P3dJoinEntry::from_certified(seq_id.get(), cid, win));
            }
        }
    }

    fn collect_candidate_p3d_entries_for_seq(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
    ) {
        run_entries.clear();
        if self.requires_p3d_join_sidecar() {
            if let Some(join_idx) = self.p3d_join_bitmaps() {
                join_idx.collect_entries_for_seq(seq_id, run_entries);
            }
            return;
        }
        if self.is_coindexed_p3d()
            && let Some(cid) = P3dChainId::new(seq_id.get())
            && let Some(entry) = p3d.index_view().chain_entry(cid)
            && entry.span_len > 0
        {
            let explicit_dom = self.explicit_canonical_domain_for_seq(seq_id);
            let seq_start = if explicit_dom.is_some() {
                0
            } else {
                entry.span_start
            };
            let flags = if seq_start == 0 {
                super::P3dJoinFlags::EXACT_1D_EQUIV
            } else {
                super::P3dJoinFlags::PARTIAL_SEQ_SUBSPAN
            };
            run_entries.push(P3dJoinEntry::from_certified(
                seq_id.get(),
                cid,
                super::CertifiedChainJoinWindow {
                    seq_start_0based: seq_start,
                    chain_start_0based: 0,
                    chain_atom_len: entry.span_len,
                    flags,
                },
            ));
            return;
        }
        let mut scratch_chain = Vec::new();
        self.certify_exempt_p3d_entries_for_seq(
            p3d,
            seq_id,
            run_entries,
            scratch_res,
            &mut scratch_chain,
        );
    }

    fn unpack_join_entry_residues(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        entry: P3dJoinEntry,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<Option<(u16, u16)>> {
        let start_0based = entry.chain_start_0based;
        let eff_len = entry.chain_atom_len;
        if eff_len == 0 {
            return Ok(None);
        }
        if p3d.unpack_chain_residues_window(entry.chain_id, start_0based, eff_len, scratch_res)? {
            return Ok(Some((start_0based, eff_len)));
        }
        if entry.is_exact_1d_equiv() {
            let decoded = self.reader.decode_sequence(seq_id)?;
            if decoded.len() == usize::from(eff_len) {
                *scratch_res = decoded;
                return Ok(Some((start_0based, eff_len)));
            }
        }
        Ok(None)
    }

    fn seq_matches_constellation_preds(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        preds: &[(&pvault_3d::ConstellationSpec, crate::dsl::PredicatePolarity)],
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<bool> {
        self.collect_candidate_p3d_entries_for_seq(p3d, seq_id, run_entries, scratch_res);
        if run_entries.is_empty() {
            return Ok(false);
        }
        let explicit_dom_s0 = self
            .explicit_canonical_domain_for_seq(seq_id)
            .map_or(0, |(s1, _)| s1.get() - 1);
        let view = p3d.index_view();
        let soa_3d = view.soa_3d();
        let mut slice_gaps = Vec::new();
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let Some((start_0based, eff_len)) =
                self.unpack_join_entry_residues(p3d, seq_id, entry, scratch_res)?
            else {
                continue;
            };
            let chain_gaps = soa_3d.chain_gap_runs(entry.chain_id.get() as usize);
            let (span_start_0based, eff_gaps) = resolve_join_entry_span_and_slice_gaps(
                entry,
                explicit_dom_s0,
                chain_entry,
                chain_gaps,
                start_0based,
                eff_len,
                &mut slice_gaps,
            );

            // Coupled Stage 1 (~50 ns/chain): evaluate all predicates on unpacked 5-bit residues first.
            let mut chain_rejected_stage1 = false;
            let mut needs_stage2 = false;
            for &(spec, polarity) in preds {
                let s1 = spec.matches_stage1_residues_with_gaps(
                    scratch_res,
                    span_start_0based,
                    eff_gaps,
                );
                match (s1, polarity) {
                    (false, crate::dsl::PredicatePolarity::Positive) => {
                        chain_rejected_stage1 = true;
                        break;
                    }
                    (false, crate::dsl::PredicatePolarity::Negated) => {
                        // Already satisfied (`!false == true`) without needing NeRF reconstruction.
                    }
                    (true, _) => {
                        needs_stage2 = true;
                    }
                }
            }
            if chain_rejected_stage1 {
                continue;
            }
            if !needs_stage2 {
                return Ok(true);
            }

            // Stage 2: decode State 0 frame and reconstruct only active 25-residue NeRF anchor blocks.
            let Ok((state0, _, _)) = p3d.load_state0_frame(entry.chain_id) else {
                continue;
            };
            let s0 = usize::from(start_0based);
            let mut all_pass = true;
            for &(spec, polarity) in preds {
                let s1 = spec.matches_stage1_residues_with_gaps(
                    scratch_res,
                    span_start_0based,
                    eff_gaps,
                );
                if !s1 {
                    if !polarity.apply(false) {
                        all_pass = false;
                        break;
                    }
                    continue;
                }
                let s2 = spec.matches_stage2_frame(scratch_res, &state0, s0, span_start_0based)?;
                if !polarity.apply(s2) {
                    all_pass = false;
                    break;
                }
            }
            if all_pass {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn eval_seq_constellation_stages(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        spec: &pvault_3d::ConstellationSpec,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<(bool, bool)> {
        self.collect_candidate_p3d_entries_for_seq(p3d, seq_id, run_entries, scratch_res);
        if run_entries.is_empty() {
            return Ok((false, false));
        }
        let explicit_dom_s0 = self
            .explicit_canonical_domain_for_seq(seq_id)
            .map_or(0, |(s1, _)| s1.get() - 1);
        let view = p3d.index_view();
        let soa_3d = view.soa_3d();
        let mut slice_gaps = Vec::new();
        let mut any_stage1 = false;
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let Some((start_0based, eff_len)) =
                self.unpack_join_entry_residues(p3d, seq_id, entry, scratch_res)?
            else {
                continue;
            };
            let chain_gaps = soa_3d.chain_gap_runs(entry.chain_id.get() as usize);
            let (span_start_0based, eff_gaps) = resolve_join_entry_span_and_slice_gaps(
                entry,
                explicit_dom_s0,
                chain_entry,
                chain_gaps,
                start_0based,
                eff_len,
                &mut slice_gaps,
            );
            if !spec.matches_stage1_residues_with_gaps(scratch_res, span_start_0based, eff_gaps) {
                continue;
            }
            any_stage1 = true;
            let Ok((state0, _, _)) = p3d.load_state0_frame(entry.chain_id) else {
                continue;
            };
            let s0 = usize::from(start_0based);
            if spec.matches_stage2_frame(scratch_res, &state0, s0, span_start_0based)? {
                return Ok((true, true));
            }
        }
        Ok((any_stage1, false))
    }

    fn materialize_constellation_chain_hit(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        spec: &pvault_3d::ConstellationSpec,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<Option<ConstellationChainHitDto>> {
        self.collect_candidate_p3d_entries_for_seq(p3d, seq_id, run_entries, scratch_res);
        let explicit_dom_s0 = self
            .explicit_canonical_domain_for_seq(seq_id)
            .map_or(0, |(s1, _)| s1.get() - 1);
        let view = p3d.index_view();
        let soa_3d = view.soa_3d();
        let mut slice_gaps = Vec::new();
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let Some((start_0based, eff_len)) =
                self.unpack_join_entry_residues(p3d, seq_id, entry, scratch_res)?
            else {
                continue;
            };
            let chain_gaps = soa_3d.chain_gap_runs(entry.chain_id.get() as usize);
            let (span_start_0based, eff_gaps) = resolve_join_entry_span_and_slice_gaps(
                entry,
                explicit_dom_s0,
                chain_entry,
                chain_gaps,
                start_0based,
                eff_len,
                &mut slice_gaps,
            );
            if !spec.matches_stage1_residues_with_gaps(scratch_res, span_start_0based, eff_gaps) {
                continue;
            }
            let Ok((state0, mean_quality_q, src)) = p3d.load_state0_frame(entry.chain_id) else {
                continue;
            };
            let s0 = usize::from(start_0based);
            if let Some(constellation_matches) =
                spec.evaluate_stage2_frame(scratch_res, &state0, s0, span_start_0based)?
            {
                let (mean_plddt, mean_b_factor) =
                    decode_modality_scalar_quality(src, mean_quality_q);
                let accession = self
                    .reader
                    .metadata()
                    .get_accession(seq_id)
                    .unwrap_or_else(|_| format!("seq_{}", seq_id.get()));
                return Ok(Some(ConstellationChainHitDto {
                    seq_id: seq_id.get(),
                    chain_id: entry.chain_id.get(),
                    accession,
                    seq_len: eff_len,
                    mean_plddt,
                    mean_b_factor,
                    source: src.as_str().to_owned(),
                    constellation_matches,
                }));
            }
        }
        Ok(None)
    }
}

fn join_entry_covers_contact_pairs(
    entry: P3dJoinEntry,
    explicit_dom_s0: u16,
    chain_gaps: &[pvault_core::types::PolymerGapRun],
    contact_pairs: &[ResidueContactQuery],
) -> bool {
    if contact_pairs.is_empty() {
        return true;
    }
    let atom_len = usize::from(entry.chain_atom_len);
    if atom_len == 0 {
        return false;
    }
    let origin_0based = entry.canonical_origin_0based(explicit_dom_s0);
    let s0 = usize::from(entry.chain_start_0based);
    let e0 = s0.saturating_add(atom_len);
    let mut slice_gaps = Vec::new();
    for g in chain_gaps {
        let a = usize::from(g.atom_idx);
        if a > s0
            && a < e0
            && let Ok(rel) = u16::try_from(a - s0)
        {
            slice_gaps.push(pvault_core::types::PolymerGapRun {
                atom_idx: rel,
                missing_residues: g.missing_residues,
            });
        }
    }
    let pos_at = |r: usize| -> u16 {
        let rel = u16::try_from(pvault_core::types::polymer_offset_0based_slice(
            &slice_gaps,
            r,
        ))
        .unwrap_or(u16::MAX);
        origin_0based.saturating_add(rel).saturating_add(1)
    };
    let is_modeled = |req1: u16| -> bool {
        let mut lo = 0usize;
        let mut hi = atom_len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pos_at(mid) < req1 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo < atom_len && pos_at(lo) == req1
    };
    contact_pairs
        .iter()
        .all(|p| is_modeled(p.r1.get()) && is_modeled(p.r2.get()))
}

#[inline]
fn resolve_join_entry_span_and_slice_gaps<'a>(
    entry: P3dJoinEntry,
    explicit_dom_s0: u16,
    chain_entry: &pvault_core::types::RawP3dChainEntry,
    chain_gaps: &'a [pvault_core::types::PolymerGapRun],
    start_0based: u16,
    eff_len: u16,
    owned_slice_gaps: &'a mut Vec<pvault_core::types::PolymerGapRun>,
) -> (u16, &'a [pvault_core::types::PolymerGapRun]) {
    let span_start_0based = entry.canonical_origin_0based(explicit_dom_s0);
    if chain_gaps.is_empty() {
        return (span_start_0based, &[]);
    }
    let s0 = usize::from(start_0based);
    if s0 == 0 && eff_len == chain_entry.span_len {
        return (span_start_0based, chain_gaps);
    }
    owned_slice_gaps.clear();
    let end = s0.saturating_add(usize::from(eff_len));
    for g in chain_gaps {
        let a = usize::from(g.atom_idx);
        if a > s0
            && a < end
            && let Ok(rel) = u16::try_from(a - s0)
        {
            owned_slice_gaps.push(pvault_core::types::PolymerGapRun {
                atom_idx: rel,
                missing_residues: g.missing_residues,
            });
        }
    }
    (span_start_0based, owned_slice_gaps.as_slice())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId, TopologyMode};
    use pvault_storage::p3d::format::P3dChainInput;
    use pvault_storage::p3d::reader::StructureVaultReader;
    use pvault_storage::p3d::writer::StructureVaultWriter;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::sync::Arc;

    #[test]
    fn partial_length_experimental_pdb_construct_admitted_in_p3djoin_and_evaluated() {
        let dir = tempfile::tempdir().unwrap();
        let pvault_path = dir.path().join("uniprot_test.pvault");
        let p3d_path = dir.path().join("pdb_test.p3d");

        // Full-length 60-aa sequence in .pvault (`sp|P04637|P53_HUMAN`), while the experimental PDB
        // chain (`1TUP_A`) only covers residues 11..=40 (30 aa, `0 < span_len < seq_len`).
        let full_seq_bytes = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let full_residues: Vec<Residue> = full_seq_bytes
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let construct_residues = full_residues[10..40].to_vec();

        let mut v_writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(dir.path());
        v_writer
            .add_cluster(IngestCluster {
                family_accession: "sp|P04637|P53_HUMAN".to_owned(),
                family_id_name: String::new(),
                centroid: full_residues.clone(),
                col_entropy_bins: Vec::new(),
                members: vec![IngestMember::centroid(
                    "sp|P04637|P53_HUMAN".to_owned(),
                    "Cellular tumor antigen p53 OS=Homo sapiens OX=9606 GN=TP53 PE=1 SV=4"
                        .to_owned(),
                    TaxId::new(9606),
                    u16::try_from(full_residues.len()).unwrap(),
                )],
            })
            .unwrap();
        v_writer.finish(&pvault_path).unwrap();

        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); construct_residues.len()];
        let atoms = synthesize_ideal_backbone(&construct_residues, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame =
            AnchoredTorsionFrame::from_cartesian(&construct_residues, &atoms, None).unwrap();

        let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir.path());
        p3d_writer
            .add_chain(P3dChainInput {
                accession: "1TUP_A".to_owned(),
                secondary_accession: Some("P04637".to_owned()),
                description: "TUMOR SUPPRESSOR P53 COMPLEXED WITH DNA".to_owned(),
                tax_id: TaxId::new(9606),
                span: CanonicalSpan0::from_raw(
                    10,
                    u16::try_from(construct_residues.len()).unwrap(),
                )
                .unwrap(),
                resolution: None,
                source: StructureSource::WwPdb,
                col0_quality_q: 40,
                col1_worst_quality_q: 48,
                residues: construct_residues.clone(),
                states_3di,
                state0_frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .unwrap();
        p3d_writer.finish(&p3d_path).unwrap();

        let v_reader = Arc::new(
            VaultReader::open(
                pvault_storage::backend::LocalMmapStorage::open(&pvault_path).unwrap(),
            )
            .unwrap(),
        );
        let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
        let svc = VaultService::new(v_reader).with_structure_vault(p3d_reader);

        // 1. `.p3djoin` must admit SeqId(0) -> P3dChainId(0) even though span_len (30) < seq_len (60).
        let resolved_chain = svc.resolve_p3d_chain_for_seq(SeqId::new(0).unwrap());
        assert_eq!(resolved_chain.map(|e| e.chain_id), P3dChainId::new(0));

        // 2. `measure_3d_by_accession` must succeed over the 30-aa construct without a 60 vs 30 length error.
        let geom = svc.measure_3d_by_accession("P04637", Vec::new()).unwrap();
        assert_eq!(geom.seq_len, 30);

        // 3. `export_sequence_pdb` must succeed and emit ATOM lines for the 30-aa construct.
        let pdb_text = svc.export_sequence_pdb(SeqId::new(0).unwrap(), 0).unwrap();
        assert!(pdb_text.contains("ATOM      1  N   "));
    }

    fn make_synthetic_p3d_chain(
        acc: &str,
        sec: &str,
        seq: &[Residue],
        src: StructureSource,
        res_ang: Option<f32>,
        plddt: u8,
    ) -> P3dChainInput {
        use pvault_core::types::ExperimentalResolution;
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); seq.len()];
        let atoms = synthesize_ideal_backbone(seq, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).unwrap();
        let col0_q = if src.is_experimental() { 40 } else { plddt };
        P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: Some(sec.to_owned()),
            description: format!("Chain {acc}"),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).unwrap()).unwrap(),
            resolution: res_ang.and_then(ExperimentalResolution::from_angstroms),
            source: src,
            col0_quality_q: col0_q,
            col1_worst_quality_q: col0_q,
            residues: seq.to_vec(),
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    }

    #[test]
    fn coverage_tier_priority_ranks_full_length_and_folded_domains_ahead_of_high_res_peptide_fragments()
     {
        use pvault_storage::p3d::ChainCoverageTier;

        assert_eq!(
            ChainCoverageTier::from_lengths(393, Some(393)),
            ChainCoverageTier::FullOrNearFull
        );
        assert_eq!(
            ChainCoverageTier::from_lengths(197, Some(393)),
            ChainCoverageTier::FoldedDomain
        );
        assert_eq!(
            ChainCoverageTier::from_lengths(14, Some(393)),
            ChainCoverageTier::PeptideFragment
        );

        let dir = tempfile::tempdir().unwrap();
        let p3d_path = dir.path().join("p53_tier.p3d");
        let full_residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .cycle()
            .take(100)
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();

        let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir.path());
        p3d_writer
            .add_chain(make_synthetic_p3d_chain(
                "9C5S_A",
                "P04637",
                &full_residues[0..14],
                StructureSource::WwPdb,
                Some(1.10),
                85,
            ))
            .unwrap();
        p3d_writer
            .add_chain(make_synthetic_p3d_chain(
                "8RBC_A",
                "P04637",
                &full_residues[20..70],
                StructureSource::WwPdb,
                Some(2.10),
                80,
            ))
            .unwrap();
        p3d_writer
            .add_chain(make_synthetic_p3d_chain(
                "P04637",
                "P53_HUMAN",
                &full_residues,
                StructureSource::AfdbSwissProt,
                None,
                75,
            ))
            .unwrap();
        p3d_writer.finish(&p3d_path).unwrap();

        let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
        let top_resolved = p3d_reader
            .resolve_and_load_chain_by_selector("sp|P04637|P53_HUMAN")
            .unwrap();
        assert_eq!(top_resolved.accession, "P04637");
        assert_eq!(top_resolved.residues.len(), 100);

        let linked_from_primary =
            p3d_reader.resolve_linked_chains(&top_resolved, Some("sp|P04637|P53_HUMAN"));
        assert_eq!(
            linked_from_primary
                .iter()
                .map(|h| h.accession.as_str())
                .collect::<Vec<_>>(),
            vec!["P04637", "8RBC_A", "9C5S_A"]
        );
        assert_eq!(linked_from_primary[0].chain_id, top_resolved.chain_id.get());

        let domain_cid_sel = format!("chain_{}", linked_from_primary[1].chain_id);
        let switched_domain = p3d_reader
            .resolve_and_load_chain_by_selector(&domain_cid_sel)
            .unwrap();
        assert_eq!(switched_domain.accession, "8RBC_A");
        let linked_from_sibling =
            p3d_reader.resolve_linked_chains(&switched_domain, Some(&domain_cid_sel));
        assert_eq!(
            linked_from_sibling
                .iter()
                .map(|h| h.accession.as_str())
                .collect::<Vec<_>>(),
            vec!["P04637", "8RBC_A", "9C5S_A"]
        );
    }

    fn write_gapped_pfam_and_p3d_fixture(
        pvault_path: &std::path::Path,
        p3d_path: &std::path::Path,
        spool_dir: &std::path::Path,
    ) -> (Vec<Residue>, Vec<Residue>) {
        use pvault_3d::state3di::extract_3di_sequence_with_gaps;
        use pvault_core::types::PolymerGapRun;

        let canonical_120: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .cycle()
            .take(120)
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut modeled_82 = canonical_120[24..80].to_vec();
        modeled_82.extend_from_slice(&canonical_120[94..120]);
        let dom_post_26 = canonical_120[94..120].to_vec();
        let dom_straddle_96 = canonical_120[24..120].to_vec();

        let mut v_writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(spool_dir);
        for (fam_acc, fam_name, centroid, member_acc, seq_len) in [
            (
                "PF99991.1",
                "PostGapDom",
                &dom_post_26,
                "GAP1_HUMAN/95-120",
                26u16,
            ),
            (
                "PF99992.1",
                "StraddleDom",
                &dom_straddle_96,
                "GAP1_HUMAN/25-120",
                96u16,
            ),
            (
                "PF99993.1",
                "CrossGapSub",
                &modeled_82[50..62].to_vec(),
                "GAP1_HUMAN",
                12u16,
            ),
        ] {
            v_writer
                .add_cluster(IngestCluster {
                    family_accession: fam_acc.to_owned(),
                    family_id_name: fam_name.to_owned(),
                    centroid: centroid.clone(),
                    col_entropy_bins: Vec::new(),
                    members: vec![IngestMember::centroid(
                        member_acc.to_owned(),
                        fam_name.to_owned(),
                        TaxId::new(9606),
                        seq_len,
                    )],
                })
                .unwrap();
        }
        v_writer.finish(pvault_path).unwrap();

        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); 82];
        let mut atoms = synthesize_ideal_backbone(&modeled_82[..56], &angles[..56]);
        let mut seg_b = synthesize_ideal_backbone(&modeled_82[56..], &angles[56..]);
        let shift = [
            atoms[55].c[0] + 18.0 - seg_b[0].n[0],
            atoms[55].c[1] - seg_b[0].n[1],
            atoms[55].c[2] - seg_b[0].n[2],
        ];
        for a in &mut seg_b {
            for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o] {
                for (coord, delta) in p.iter_mut().zip(shift) {
                    *coord += delta;
                }
            }
        }
        atoms.extend(seg_b);
        let gap_runs = [PolymerGapRun {
            atom_idx: 56,
            missing_residues: 14,
        }];
        let states_3di = extract_3di_sequence_with_gaps(&atoms, &gap_runs);
        let state0_frame =
            AnchoredTorsionFrame::from_cartesian_with_gaps(&modeled_82, &atoms, None, &gap_runs)
                .unwrap();
        let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(spool_dir);
        p3d_writer
            .add_chain(P3dChainInput {
                accession: "1GAP_A".to_owned(),
                secondary_accession: Some("GAP1_HUMAN".to_owned()),
                description: "Gapped experimental crystal chain".to_owned(),
                tax_id: TaxId::new(9606),
                span: CanonicalSpan0::from_raw(24, 82).unwrap(),
                resolution: None,
                source: StructureSource::WwPdb,
                col0_quality_q: 40,
                col1_worst_quality_q: 48,
                residues: modeled_82,
                states_3di,
                state0_frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .unwrap();
        p3d_writer.finish(p3d_path).unwrap();
        (dom_post_26, dom_straddle_96)
    }

    #[test]
    fn p3djoin_v7_resolves_post_gap_and_straddling_pfam_domains() {
        let dir = tempfile::tempdir().unwrap();
        let pvault_path = dir.path().join("pfam_gap_test.pvault");
        let p3d_path = dir.path().join("pdb_gap_test.p3d");
        let (dom_post_26, dom_straddle_96) =
            write_gapped_pfam_and_p3d_fixture(&pvault_path, &p3d_path, dir.path());

        let v_reader = Arc::new(
            VaultReader::open(
                pvault_storage::backend::LocalMmapStorage::open(&pvault_path).unwrap(),
            )
            .unwrap(),
        );
        let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
        let svc = VaultService::new(v_reader).with_structure_vault(p3d_reader);

        // SeqId(0) (`GAP1_HUMAN/95-120`) must be certified exact 1D-equiv at `s0 = 56, chain_atom_len = 26`!
        let j0 = svc
            .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
            .unwrap();
        assert!(j0.is_exact_1d_equiv());
        assert_eq!(j0.chain_start_0based, 56);
        assert_eq!(j0.chain_atom_len, 26);
        let ens0 = svc
            .resolve_sequence_ensemble_3d(SeqId::new(0).unwrap(), &dom_post_26)
            .unwrap();
        assert_eq!(ens0.span.unwrap().start_1based(), 95);
        assert_eq!(ens0.chain_residues, dom_post_26);
        let geo0 = svc
            .measure_3d_geometry(&Geometry3dQuery::new(SeqId::new(0).unwrap(), Vec::new()))
            .unwrap();
        assert!(
            geo0.polymer_gap_runs.is_empty(),
            "contiguous post-gap domain slice must have empty polymer_gap_runs"
        );

        // SeqId(1) (`GAP1_HUMAN/25-120`) straddles the 14-aa missing loop: must be admitted with
        // `HAS_INTERNAL_GAPS` (`!is_exact_1d_equiv()`, `chain_atom_len == 82`) and resolve the 82 modeled residues cleanly!
        let j1 = svc
            .resolve_p3d_chain_for_seq(SeqId::new(1).unwrap())
            .unwrap();
        assert!(!j1.is_exact_1d_equiv());
        assert!(j1.flags.has_internal_gaps());
        assert_eq!(j1.chain_atom_len, 82);
        let ens1 = svc
            .resolve_sequence_ensemble_3d(SeqId::new(1).unwrap(), &dom_straddle_96)
            .unwrap();
        assert_eq!(ens1.span.unwrap().start_1based(), 25);
        assert_eq!(ens1.chain_residues.len(), 82);
        let geo1 = svc
            .measure_3d_geometry(&Geometry3dQuery::new(SeqId::new(1).unwrap(), Vec::new()))
            .unwrap();
        assert_eq!(
            geo1.polymer_gap_runs,
            vec![pvault_core::types::PolymerGapRun::new(56, 14)],
            "Geometry3dReportDto must expose canonicalized polymer_gap_runs for CLI/MCP/SDK/REST parity"
        );

        // SeqId(2) (`GAP1_HUMAN`, 12-aa unranged substring matching `modeled_82[50..62]` across
        // `atom_idx = 56`) must NOT be joined or sliced across the internal missing-density loop!
        let cross_gap_12: Vec<Residue> = b"KLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"[..12]
            .iter()
            .enumerate()
            .map(|(k, _)| {
                let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
                let idx = if 50 + k < 56 {
                    24 + 50 + k
                } else {
                    38 + 50 + k
                };
                Residue::from_ascii(alphabet[(idx * 7 + (idx / 20) * 3) % 20]).unwrap()
            })
            .collect();
        assert!(
            svc.resolve_p3d_chain_for_seq(SeqId::new(2).unwrap())
                .is_none(),
            "cross-gap 12-aa non-homologous fragment must be rejected by .p3djoin v8"
        );
        assert!(
            svc.resolve_sequence_ensemble_3d(SeqId::new(2).unwrap(), &cross_gap_12)
                .is_err(),
            "cross-gap 12-aa fragment must not resolve any 3D ensemble"
        );
    }

    #[test]
    fn pv3dgap1_retains_zero_missing_physical_breaks_and_resolves_explicit_nicked_domain() {
        use pvault_3d::state3di::extract_3di_sequence_with_gaps;
        use pvault_core::types::PolymerGapRun;

        let dir = tempfile::tempdir().unwrap();
        let pvault_path = dir.path().join("nick_pfam.pvault");
        let p3d_path = dir.path().join("nick_pdb.p3d");
        let seq20: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .map(|&b| Residue::from_ascii(b).unwrap())
            .collect();

        let mut v_writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(dir.path());
        v_writer
            .add_cluster(IngestCluster {
                family_accession: "PF99994.1".to_owned(),
                family_id_name: "NickedDom".to_owned(),
                centroid: seq20.clone(),
                col_entropy_bins: Vec::new(),
                members: vec![IngestMember::centroid(
                    "NICK_HUMAN/1-20".to_owned(),
                    "NickedDom".to_owned(),
                    TaxId::new(9606),
                    20,
                )],
            })
            .unwrap();
        v_writer.finish(&pvault_path).unwrap();

        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); 20];
        let mut atoms = synthesize_ideal_backbone(&seq20[..10], &angles[..10]);
        let mut seg_b = synthesize_ideal_backbone(&seq20[10..], &angles[10..]);
        let shift = [
            atoms[9].c[0] + 12.0 - seg_b[0].n[0],
            atoms[9].c[1] - seg_b[0].n[1],
            atoms[9].c[2] - seg_b[0].n[2],
        ];
        for a in &mut seg_b {
            for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o] {
                for (coord, delta) in p.iter_mut().zip(shift) {
                    *coord += delta;
                }
            }
        }
        atoms.extend(seg_b);
        let state0_frame = AnchoredTorsionFrame::from_cartesian(&seq20, &atoms, None).unwrap();
        assert_eq!(state0_frame.gap_runs, vec![PolymerGapRun::new(10, 0)]);
        let states_3di = extract_3di_sequence_with_gaps(&atoms, &state0_frame.gap_runs);

        let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir.path());
        p3d_writer
            .add_chain(P3dChainInput {
                accession: "1NCK_A".to_owned(),
                secondary_accession: Some("NICK_HUMAN".to_owned()),
                description: "Nicked crystal chain with 0 missing polymer residues".to_owned(),
                tax_id: TaxId::new(9606),
                span: CanonicalSpan0::from_raw(0, 20).unwrap(),
                resolution: None,
                source: StructureSource::WwPdb,
                col0_quality_q: 36,
                col1_worst_quality_q: 44,
                residues: seq20.clone(),
                states_3di,
                state0_frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .unwrap();
        p3d_writer.finish(&p3d_path).unwrap();

        let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
        assert_eq!(
            p3d_reader.index_view().soa_3d().chain_gap_runs(0),
            &[PolymerGapRun::new(10, 0)],
            "PV3DGAP1 must retain missing_residues == 0 physical peptide breaks"
        );

        let v_reader = Arc::new(
            VaultReader::open(
                pvault_storage::backend::LocalMmapStorage::open(&pvault_path).unwrap(),
            )
            .unwrap(),
        );
        let svc = VaultService::new(v_reader).with_structure_vault(p3d_reader);
        let j0 = svc
            .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
            .unwrap();
        assert!(
            !j0.is_exact_1d_equiv() && j0.flags.has_internal_gaps(),
            "nicked chain with physical break must carry HAS_INTERNAL_GAPS and not EXACT_1D_EQUIV"
        );
        let ens = svc
            .resolve_sequence_ensemble_3d(SeqId::new(0).unwrap(), &seq20)
            .unwrap();
        assert_eq!(ens.chain_residues, seq20);
        assert_eq!(
            ens.ensemble.state0.gap_runs,
            vec![PolymerGapRun::new(10, 0)]
        );
    }
}
