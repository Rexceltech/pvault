//! 3D Structural Resolution & Local `NeRF` Geometry Evaluation (`pvault_query::service::structure3d`).

use super::VaultService;
use super::dto::{
    ConstellationBatchReportDto, ConstellationChainHitDto, Geometry3dQuery, Geometry3dReportDto,
    MAX_CONTACT_PAIRS, ResidueContactQuery,
};
pub(super) use super::p3d_join_builder::{P3dSortedProbeSweepConfig, UniRefAnchoringPolicy};
use super::p3d_join_cache::P3dJoinEntry;
use crate::reader::conservation::VaultConservationExt;
use crate::reader::{StructureVaultSearchExt, VaultLookupExt};
use core::num::NonZeroU32;
use pvault_3d::export::{ExportTempFactorTrack, PdbExportSpec, format_pdb_with_provenance};
use pvault_core::types::{
    CentroidCol, DatasetProvenance, ExperimentalResolution, FrameProjection, ModelAtom,
    ModelAtomIdx0, P3dChainId, Residue, SeqHash64, SeqId, StructureSource,
    decode_modality_scalar_quality,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, ChainLookupQuery, CrossTableJoinKey, EnsembleResolutionSource,
    P3dCanonicalSpan, P3dChainSelector, P3dStructuralQueryInput, P3dStructuralSearchHitDto,
    ResolvedSequenceEnsemble3D,
};
pub use pvault_storage::p3d::{
    evaluate_3d_geometry_report, evaluate_3d_geometry_report_with_entropy,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

#[inline]
fn has_structure_file_extension(s: &str) -> bool {
    let p = std::path::Path::new(s);
    let Some(ext) = p.extension().and_then(std::ffi::OsStr::to_str) else {
        return false;
    };
    if ext.eq_ignore_ascii_case("pdb")
        || ext.eq_ignore_ascii_case("cif")
        || ext.eq_ignore_ascii_case("mmcif")
        || ext.eq_ignore_ascii_case("ent")
    {
        return true;
    }
    if ext.eq_ignore_ascii_case("gz")
        && let Some(stem_ext) = p
            .file_stem()
            .and_then(|st| std::path::Path::new(st).extension())
            .and_then(std::ffi::OsStr::to_str)
    {
        return stem_ext.eq_ignore_ascii_case("pdb")
            || stem_ext.eq_ignore_ascii_case("cif")
            || stem_ext.eq_ignore_ascii_case("mmcif")
            || stem_ext.eq_ignore_ascii_case("ent");
    }
    false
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
                u8::from(!first.is_anchored()),
                p3d_view.chain_priority_key(first.chain_id, target_len),
            );
            let mut idx = start + 1;
            while let Some(cand) = join_idx.seq_to_chain.entry_at(idx) {
                if cand.pvault_seq_id != raw_id {
                    break;
                }
                let key = (
                    u8::from(!cand.is_anchored()),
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
        seq_residues: &[Residue],
        explicit_domain: Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
    ) -> Option<ResolvedSequenceEnsemble3D> {
        let full_len = resolved.span.len();
        if entry.is_anchored() {
            let s0 = usize::from(entry.chain_start_0based);
            let e0 = s0.saturating_add(usize::from(entry.slice_len));
            if s0 == 0 && e0 == full_len {
                return Some(Self::into_resolved_sequence_ensemble_3d(resolved));
            }
            if e0 <= full_len && resolved.slice_to_range(s0..e0) {
                return Some(Self::into_resolved_sequence_ensemble_3d(resolved));
            }
            return None;
        }
        if let Some((s1, e1)) = explicit_domain {
            let span = P3dCanonicalSpan::from(resolved.span);
            let gap_runs = resolved.ensemble.state0.gap_runs.as_slice();
            let local_range =
                if let Some(exact) = span.translate_1based_inclusive_with_gaps(gap_runs, s1, e1) {
                    if exact.len() != seq_residues.len() {
                        return None;
                    }
                    exact
                } else {
                    let sub = span.translate_1based_modeled_subspan_with_gaps(gap_runs, s1, e1)?;
                    if sub.is_empty() || sub.len() > seq_residues.len() {
                        return None;
                    }
                    sub
                };
            if local_range.start == 0 && local_range.end == full_len {
                return Some(Self::into_resolved_sequence_ensemble_3d(resolved));
            }
            if resolved.slice_to_range(local_range) {
                return Some(Self::into_resolved_sequence_ensemble_3d(resolved));
            }
            return None;
        }
        let seq_len = seq_residues.len();
        if seq_len == full_len {
            return Some(Self::into_resolved_sequence_ensemble_3d(resolved));
        }
        if seq_len > 0
            && seq_len < full_len
            && let Some(start) =
                resolved
                    .residues
                    .windows(seq_len)
                    .enumerate()
                    .find_map(|(start, w)| {
                        (w == seq_residues
                            && !resolved.ensemble.state0.gap_runs.iter().any(|g| {
                                let idx = usize::from(g.atom_idx);
                                idx > start && idx < start + seq_len
                            }))
                        .then_some(start)
                    })
            && resolved.slice_to_range(start..start + seq_len)
        {
            return Some(Self::into_resolved_sequence_ensemble_3d(resolved));
        }
        if full_len > 0 && full_len < seq_len {
            return Some(Self::into_resolved_sequence_ensemble_3d(resolved));
        }
        None
    }

    /// Resolves the 3D conformational ensemble and precomputed `3Di` state sequence for `seq_id`
    /// exclusively from the attached `.p3d` Structural Vault (`INV-AUTHENTIC-3D-ONLY`, `INV-P3DJOIN-POINT-RESOLVE`).
    pub fn resolve_sequence_ensemble_3d(
        &self,
        seq_id: SeqId,
        seq_residues: &[Residue],
    ) -> anyhow::Result<ResolvedSequenceEnsemble3D> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "No orthogonal .p3d structure vault is attached to resolve 3D structure for seq_id {}",
                seq_id.get()
            )
        })?;
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let mut run_entries = Vec::new();
            join_idx.collect_entries_for_seq(seq_id, &mut run_entries);
            if !run_entries.is_empty() {
                let target_len = u16::try_from(seq_residues.len()).ok();
                if run_entries.len() > 1 {
                    let p3d_view = p3d.index_view();
                    run_entries.sort_by_key(|&e| {
                        (
                            u8::from(!e.is_anchored()),
                            p3d_view.chain_priority_key(e.chain_id, target_len),
                        )
                    });
                }
                let mut explicit_domain: Option<
                    Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
                > = None;
                for entry in run_entries {
                    let Ok(resolved) = p3d.load_chain(entry.chain_id) else {
                        continue;
                    };
                    let dom = if entry.is_anchored() {
                        None
                    } else {
                        *explicit_domain
                            .get_or_insert_with(|| self.explicit_canonical_domain_for_seq(seq_id))
                    };
                    if let Some(ens) =
                        Self::try_slice_join_entry_chain(entry, resolved, seq_residues, dom)
                    {
                        return Ok(ens);
                    }
                }
            }
        } else if self.is_coindexed_p3d()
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
    /// state prefixes, conformational hinge RMSD, and 3D spatial conservation pooling (`RM-44`).
    pub fn measure_3d_geometry(
        &self,
        query: &Geometry3dQuery,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let seq_residues = self.reader.decode_sequence(query.seq_id)?;
        let resolved_3d = self.resolve_sequence_ensemble_3d(query.seq_id, &seq_residues)?;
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

        let mut report = evaluate_3d_geometry_report_with_entropy(
            query.seq_id.get(),
            accession,
            active_residues,
            &resolved_3d.ensemble,
            resolved_3d.states_3di.as_deref(),
            &query.contact_pairs,
            col_entropies.as_deref(),
        )?;
        report.bound_cofactors = resolved_3d
            .bound_cofactors
            .iter()
            .map(|c| c.as_str().to_owned())
            .collect();
        report.cofactor_contact_positions = resolved_3d.cofactor_contact_positions;
        if let Some(ref spec) = query.constellation {
            let span_start_0based = resolved_3d.span.map_or(0, |s| s.start().get());
            if spec.matches_stage1_residues_with_gaps(
                active_residues,
                span_start_0based,
                &resolved_3d.ensemble.state0.gap_runs,
            ) {
                report.constellation_matches = spec
                    .evaluate_stage2_frame(
                        active_residues,
                        &resolved_3d.ensemble.state0,
                        0,
                        span_start_0based,
                    )?
                    .unwrap_or_default();
            }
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

    /// Evaluates 3D geometry by accession or domain slice (`"Q14118"`, `"DAG1_HUMAN/493-596"`),
    /// resolving against `.pvault` first or directly against the attached `.p3d` vault.
    pub fn measure_3d_by_accession(
        &self,
        accession: &str,
        contact_pairs: Vec<ResidueContactQuery>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        self.measure_3d_by_accession_with_constellation(accession, contact_pairs, None)
    }

    /// Evaluates 3D geometry and an optional [`pvault_3d::ConstellationSpec`] by accession or domain slice.
    pub fn measure_3d_by_accession_with_constellation(
        &self,
        accession: &str,
        contact_pairs: Vec<ResidueContactQuery>,
        constellation: Option<pvault_3d::ConstellationSpec>,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let trimmed = accession.trim();
        // If there is an exact `.pvault` accession match (e.g. `DAG1_HUMAN/493-596`), use `measure_3d_geometry`.
        if let Some(seq_id) = self.reader.metadata().lookup_accession(trimmed) {
            let mut query = Geometry3dQuery::new(seq_id, contact_pairs);
            query.constellation = constellation;
            return self.measure_3d_geometry(&query);
        }
        // Otherwise, if a `.p3d` vault is attached and has this chain/slice (e.g. full-length `Q14118` or `DAG1_HUMAN`), evaluate on `.p3d`.
        if let Some(ref p3d) = self.structure_vault
            && let Ok(report) = p3d.measure_chain_geometry_with_constellation(
                trimmed,
                &contact_pairs,
                constellation.as_ref(),
            )
        {
            return Ok(report);
        }
        // Fallback to `.pvault` stem lookup
        let recs = self
            .reader
            .lookup_sequences(crate::reader::LookupQuery::ExactAccession(trimmed))?;
        if let Some(first) = recs.first() {
            let mut query = Geometry3dQuery::new(first.seq_id, contact_pairs);
            query.constellation = constellation;
            return self.measure_3d_geometry(&query);
        }
        anyhow::bail!("No sequence or .p3d chain found matching accession '{trimmed}'")
    }

    /// Exports an explicit atomistic `PDB` string by accession or domain slice.
    pub fn export_pdb_by_accession(
        &self,
        accession: &str,
        state_idx: u16,
    ) -> anyhow::Result<String> {
        let trimmed = accession.trim();
        if let Some(seq_id) = self.reader.metadata().lookup_accession(trimmed) {
            return self.export_sequence_pdb(seq_id, state_idx);
        }
        if let Some(ref p3d) = self.structure_vault
            && let Ok(pdb) = p3d.export_chain_pdb(trimmed, state_idx)
        {
            return Ok(pdb);
        }
        let recs = self
            .reader
            .lookup_sequences(crate::reader::LookupQuery::ExactAccession(trimmed))?;
        if let Some(first) = recs.first() {
            return self.export_sequence_pdb(first.seq_id, state_idx);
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
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        // 0. On-the-fly inline .pdb / .cif coordinate text encoding (RM-45, INV-INLINE-3DI-QUERY-ENCODE).
        // Pure in-memory parser: never opens filesystem paths on the server.
        if pvault_3d::pdb_ingest::looks_like_inline_structure_text(trimmed) {
            let inline = pvault_3d::pdb_ingest::encode_inline_structure_query(trimmed)?;
            return p3d.search_3di_homologs(
                P3dStructuralQueryInput::BySequenceAnd3Di {
                    residues: &inline.residues,
                    states_3di: &inline.states_3di,
                    query_frame: Some(&inline.frame),
                },
                min_pct_id_3di,
                limit,
            );
        }

        // 1. Try direct .p3d chain selector (e.g., "P0A6F5", "DAG1_HUMAN/493-596", "chain_0")
        if let Some(sel) = P3dChainSelector::parse(trimmed)
            && p3d.resolve_and_load_chain_by_p3d_selector(sel).is_ok()
        {
            return p3d.search_3di_homologs(
                P3dStructuralQueryInput::ByChainSelector(sel),
                min_pct_id_3di,
                limit,
            );
        }

        // 2. Try .pvault sequence accession (e.g., "CH60_ECOLI/19-524")
        if let Some(seq_id) = self
            .reader
            .metadata()
            .lookup_accession(trimmed)
            .or_else(|| {
                self.reader
                    .lookup_sequences(crate::reader::LookupQuery::ExactAccession(trimmed))
                    .ok()
                    .and_then(|v| v.first().map(|r| r.seq_id))
            })
        {
            let residues = self.reader.decode_sequence(seq_id)?;
            if let Ok(resolved_3d) = self.resolve_sequence_ensemble_3d(seq_id, &residues)
                && let Some(states_3di) = resolved_3d.states_3di
            {
                let active_residues = if resolved_3d.chain_residues.len() == states_3di.len() {
                    &resolved_3d.chain_residues
                } else {
                    &residues
                };
                return p3d.search_3di_homologs(
                    P3dStructuralQueryInput::BySequenceAnd3Di {
                        residues: active_residues,
                        states_3di: &states_3di,
                        query_frame: Some(&resolved_3d.ensemble.state0),
                    },
                    min_pct_id_3di,
                    limit,
                );
            }
            return p3d.search_3di_homologs(
                P3dStructuralQueryInput::BySequenceOnly {
                    residues: &residues,
                },
                min_pct_id_3di,
                limit,
            );
        }

        // Guard against unfound file paths or domain selectors falling through to 1D residue letters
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

        // 3. Parse as raw 1D amino acid sequence string (stripping any FASTA header lines)
        let seq_body = if trimmed.starts_with('>') {
            trimmed
                .lines()
                .filter(|l| !l.trim_start().starts_with('>'))
                .collect::<Vec<_>>()
                .join("")
        } else {
            trimmed.to_owned()
        };
        let residues: Vec<Residue> = seq_body.bytes().filter_map(Residue::from_ascii).collect();
        if residues.is_empty() {
            anyhow::bail!(
                "Query '{trimmed}' did not match any .p3d chain or .pvault accession and contained no valid amino acid residues"
            );
        }
        p3d.search_3di_homologs(
            P3dStructuralQueryInput::BySequenceOnly {
                residues: &residues,
            },
            min_pct_id_3di,
            limit,
        )
    }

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

    fn collect_candidate_p3d_entries_for_seq(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
    ) {
        run_entries.clear();
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            join_idx.collect_entries_for_seq(seq_id, run_entries);
            if !run_entries.is_empty() {
                return;
            }
        }
        if self.is_coindexed_p3d()
            && let Some(cid) = P3dChainId::new(seq_id.get())
            && let Some(entry) = p3d.index_view().chain_entry(cid)
        {
            run_entries.push(P3dJoinEntry::anchored(seq_id.get(), cid, 0, entry.span_len));
            return;
        }
        let Some(seq_entry) = self.reader.seq_entry(seq_id) else {
            return;
        };
        if let Ok(acc) = self.reader.metadata().get_accession(seq_id) {
            for cid in p3d.resolve_matching_chain_ids_for_accession(&acc, seq_entry.seq_len) {
                run_entries.push(P3dJoinEntry::unanchored(seq_id.get(), cid));
            }
        }
        if run_entries.is_empty()
            && let Ok(res) = self.reader.decode_sequence(seq_id)
        {
            *scratch_res = res;
            for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                scratch_res,
            ))) {
                run_entries.push(P3dJoinEntry::unanchored(seq_id.get(), cid));
            }
        }
    }

    fn unpack_join_entry_residues(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        entry: P3dJoinEntry,
        chain_entry: &pvault_core::types::RawP3dChainEntry,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<Option<(u16, u16)>> {
        let (start_0based, eff_len) = if entry.is_anchored() {
            (entry.chain_start_0based, entry.slice_len)
        } else if let Some((s1, e1)) = self.explicit_canonical_domain_for_seq(seq_id) {
            let Some(chain_span) =
                P3dCanonicalSpan::from_raw(chain_entry.span_start, chain_entry.span_len)
            else {
                return Ok(None);
            };
            let chain_gaps = p3d
                .index_view()
                .soa_3d()
                .chain_gap_runs(entry.chain_id.get() as usize);
            let Some(se) = self.reader.seq_entry(seq_id) else {
                return Ok(None);
            };
            let local_range = if let Some(exact) =
                chain_span.translate_1based_inclusive_with_gaps(chain_gaps, s1, e1)
            {
                if usize::from(se.seq_len) != exact.len() {
                    return Ok(None);
                }
                exact
            } else if let Some(sub) =
                chain_span.translate_1based_modeled_subspan_with_gaps(chain_gaps, s1, e1)
                && !sub.is_empty()
                && sub.len() <= usize::from(se.seq_len)
            {
                sub
            } else {
                return Ok(None);
            };
            let (Ok(s0), Ok(len_u16)) = (
                u16::try_from(local_range.start),
                u16::try_from(local_range.len()),
            ) else {
                return Ok(None);
            };
            (s0, len_u16)
        } else {
            (0, chain_entry.span_len)
        };
        if eff_len == 0 {
            return Ok(None);
        }
        if p3d.unpack_chain_residues_window(entry.chain_id, start_0based, eff_len, scratch_res)? {
            return Ok(Some((start_0based, eff_len)));
        }
        let decoded = self.reader.decode_sequence(seq_id)?;
        if decoded.len() == usize::from(eff_len) {
            *scratch_res = decoded;
            return Ok(Some((start_0based, eff_len)));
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
        let view = p3d.index_view();
        let soa_3d = view.soa_3d();
        let mut slice_gaps = Vec::new();
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let Some((start_0based, eff_len)) =
                self.unpack_join_entry_residues(p3d, seq_id, entry, chain_entry, scratch_res)?
            else {
                continue;
            };
            let chain_gaps = soa_3d.chain_gap_runs(entry.chain_id.get() as usize);
            let (span_start_0based, eff_gaps) = resolve_join_entry_span_and_slice_gaps(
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
        let view = p3d.index_view();
        let soa_3d = view.soa_3d();
        let mut slice_gaps = Vec::new();
        let mut any_stage1 = false;
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let Some((start_0based, eff_len)) =
                self.unpack_join_entry_residues(p3d, seq_id, entry, chain_entry, scratch_res)?
            else {
                continue;
            };
            let chain_gaps = soa_3d.chain_gap_runs(entry.chain_id.get() as usize);
            let (span_start_0based, eff_gaps) = resolve_join_entry_span_and_slice_gaps(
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
        let view = p3d.index_view();
        let soa_3d = view.soa_3d();
        let mut slice_gaps = Vec::new();
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let Some((start_0based, eff_len)) =
                self.unpack_join_entry_residues(p3d, seq_id, entry, chain_entry, scratch_res)?
            else {
                continue;
            };
            let chain_gaps = soa_3d.chain_gap_runs(entry.chain_id.get() as usize);
            let (span_start_0based, eff_gaps) = resolve_join_entry_span_and_slice_gaps(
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

#[inline]
fn resolve_join_entry_span_and_slice_gaps<'a>(
    chain_entry: &pvault_core::types::RawP3dChainEntry,
    chain_gaps: &'a [pvault_core::types::PolymerGapRun],
    start_0based: u16,
    eff_len: u16,
    owned_slice_gaps: &'a mut Vec<pvault_core::types::PolymerGapRun>,
) -> (u16, &'a [pvault_core::types::PolymerGapRun]) {
    if chain_gaps.is_empty() {
        return (chain_entry.span_start.saturating_add(start_0based), &[]);
    }
    let s0 = usize::from(start_0based);
    let poly_off = pvault_core::types::polymer_offset_0based_slice(chain_gaps, s0);
    let span_start_0based =
        u16::try_from(usize::from(chain_entry.span_start).saturating_add(poly_off))
            .unwrap_or(u16::MAX);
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

        // SeqId(0) (`GAP1_HUMAN/95-120`) must be anchored at `s0 = 56, slice_len = 26`!
        let j0 = svc
            .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
            .unwrap();
        assert!(j0.is_anchored());
        assert_eq!(j0.chain_start_0based, 56);
        assert_eq!(j0.slice_len, 26);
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

        // SeqId(1) (`GAP1_HUMAN/25-120`) straddles the 14-aa missing loop: must be admitted as
        // unanchored (`slice_len == 0`) and resolve the 82 modeled residues cleanly!
        let j1 = svc
            .resolve_p3d_chain_for_seq(SeqId::new(1).unwrap())
            .unwrap();
        assert!(!j1.is_anchored());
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
        // `atom_idx = 56`) must NOT be anchored or sliced across the internal missing-density loop!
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
        let j2 = svc
            .resolve_p3d_chain_for_seq(SeqId::new(2).unwrap())
            .unwrap();
        assert!(!j2.is_anchored());
        assert!(
            svc.resolve_sequence_ensemble_3d(SeqId::new(2).unwrap(), &cross_gap_12)
                .is_err(),
            "unranged .windows(seq_len) must reject substrings straddling a PolymerGapRun"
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
            !j0.is_anchored(),
            "nicked chain with physical break must not be marked contiguous anchored"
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
