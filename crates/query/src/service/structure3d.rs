//! 3D Structural Resolution & Local `NeRF` Geometry Evaluation (`pvault_query::service::structure3d`).

use super::VaultService;
use super::dto::{
    ConstellationBatchReportDto, ConstellationChainHitDto, Geometry3dQuery, Geometry3dReportDto,
    MAX_CONTACT_PAIRS, ResidueContactQuery,
};
use super::p3d_join_cache::P3dJoinEntry;
use crate::reader::conservation::VaultConservationExt;
use crate::reader::{StructureVaultSearchExt, VaultLookupExt};
use core::num::{NonZeroU16, NonZeroU32};
use pvault_3d::export::{PdbExportSpec, format_pdb_with_provenance};
use pvault_core::types::{DatasetProvenance, MemberPos, P3dChainId, Residue, SeqHash64, SeqId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    ChainLookupQuery, CrossTableJoinKey, EnsembleResolutionSource, P3dChainSelector,
    P3dStructuralQueryInput, P3dStructuralSearchHitDto, ResolvedSequenceEnsemble3D,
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
        ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault {
                chain_id: resolved.chain_id,
            },
            chain_residues: resolved.residues,
            ensemble: resolved.ensemble,
            states_3di: Some(resolved.states_3di),
            span: Some(resolved.span),
            full_chain_len: Some(resolved.full_chain_len),
            mean_plddt: Some(resolved.mean_plddt),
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
                for entry in run_entries {
                    let Ok(mut resolved) = p3d.load_chain(entry.chain_id) else {
                        continue;
                    };
                    let full_len = usize::from(resolved.span.len.get());
                    if entry.is_anchored() {
                        let s0 = usize::from(entry.chain_start_0based);
                        let e0 = s0.saturating_add(usize::from(entry.slice_len));
                        if s0 == 0 && e0 == full_len {
                            return Ok(Self::into_resolved_sequence_ensemble_3d(resolved));
                        }
                        if e0 <= full_len && resolved.slice_to_range(s0..e0) {
                            return Ok(Self::into_resolved_sequence_ensemble_3d(resolved));
                        }
                    } else {
                        let seq_len = seq_residues.len();
                        if seq_len == full_len {
                            return Ok(Self::into_resolved_sequence_ensemble_3d(resolved));
                        }
                        if seq_len > 0
                            && seq_len < full_len
                            && let Some(start) = resolved
                                .residues
                                .windows(seq_len)
                                .position(|w| w == seq_residues)
                            && resolved.slice_to_range(start..start + seq_len)
                        {
                            return Ok(Self::into_resolved_sequence_ensemble_3d(resolved));
                        }
                        if full_len > 0 && full_len < seq_len {
                            return Ok(Self::into_resolved_sequence_ensemble_3d(resolved));
                        }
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

        let col_entropies: Option<Vec<f32>> = self
            .reader
            .index_view()
            .cluster_id_for_seq(query.seq_id)
            .and_then(|cid| self.reader.compute_filtered_column_profile(cid, None).ok())
            .filter(|prof| prof.columns.len() == active_residues.len())
            .map(|prof| {
                prof.columns
                    .iter()
                    .map(|c| c.shannon_entropy_bits)
                    .collect()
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
            let span_start_0based = resolved_3d.span.map_or(0, |s| s.start.0);
            if spec.matches_stage1_residues(active_residues, span_start_0based) {
                let atoms = resolved_3d
                    .ensemble
                    .state0
                    .reconstruct_full(active_residues)?;
                report.constellation_matches = spec
                    .evaluate_stage2_match(active_residues, &atoms, span_start_0based)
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
        let span_start_1based = resolved_3d.span.map_or(1, |s| s.start.0.saturating_add(1));
        let mean_plddt = resolved_3d.mean_plddt.unwrap_or(90);
        format_pdb_with_provenance(&PdbExportSpec {
            accession: &accession,
            description: &description,
            residues: active_residues,
            frame: &frame,
            span_start_1based,
            mean_plddt,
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

    /// Parses a comma-separated list of `r1:r2` 0-based residue contact pairs (e.g. `"2:10,5:32"`).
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
            pairs.push(ResidueContactQuery::new(MemberPos(r1), MemberPos(r2)));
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
        span_len: u16,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<Option<(u16, u16)>> {
        let (start_0based, eff_len) = if entry.is_anchored() {
            (entry.chain_start_0based, entry.slice_len)
        } else {
            (0, span_len)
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
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let Some((start_0based, eff_len)) = self.unpack_join_entry_residues(
                p3d,
                seq_id,
                entry,
                chain_entry.span_len,
                scratch_res,
            )?
            else {
                continue;
            };
            let span_start_0based = chain_entry.span_start.saturating_add(start_0based);

            // Coupled Stage 1 (~50 ns/chain): evaluate all predicates on unpacked 5-bit residues first.
            let mut chain_rejected_stage1 = false;
            let mut needs_stage2 = false;
            for &(spec, polarity) in preds {
                let s1 = spec.matches_stage1_residues(scratch_res, span_start_0based);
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

            // Stage 2 (~2.2-15 µs/chain): decode State 0 frame and reconstruct NeRF coordinates once.
            let Ok((state0, _, _)) = p3d.load_state0_frame(entry.chain_id) else {
                continue;
            };
            let s0 = usize::from(start_0based);
            let e0 = s0.saturating_add(usize::from(eff_len));
            let atoms = if s0 == 0 && usize::from(eff_len) == state0.len() {
                state0.reconstruct_full(scratch_res)?
            } else {
                let full_res = p3d.unpack_chain_residues(entry.chain_id)?;
                state0.reconstruct_segment(&full_res, s0..e0)?
            };
            let all_pass = preds.iter().all(|&(spec, polarity)| {
                let s1 = spec.matches_stage1_residues(scratch_res, span_start_0based);
                if !s1 {
                    return polarity.apply(false);
                }
                let s2 = spec.matches_stage2_atoms(scratch_res, &atoms, span_start_0based);
                polarity.apply(s2)
            });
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
        let mut any_stage1 = false;
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let Some((start_0based, eff_len)) = self.unpack_join_entry_residues(
                p3d,
                seq_id,
                entry,
                chain_entry.span_len,
                scratch_res,
            )?
            else {
                continue;
            };
            let span_start_0based = chain_entry.span_start.saturating_add(start_0based);
            if !spec.matches_stage1_residues(scratch_res, span_start_0based) {
                continue;
            }
            any_stage1 = true;
            let Ok((state0, _, _)) = p3d.load_state0_frame(entry.chain_id) else {
                continue;
            };
            let s0 = usize::from(start_0based);
            let e0 = s0.saturating_add(usize::from(eff_len));
            let atoms = if s0 == 0 && usize::from(eff_len) == state0.len() {
                state0.reconstruct_full(scratch_res)?
            } else {
                let full_res = p3d.unpack_chain_residues(entry.chain_id)?;
                state0.reconstruct_segment(&full_res, s0..e0)?
            };
            if spec.matches_stage2_atoms(scratch_res, &atoms, span_start_0based) {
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
        for &entry in &*run_entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let Some((start_0based, eff_len)) = self.unpack_join_entry_residues(
                p3d,
                seq_id,
                entry,
                chain_entry.span_len,
                scratch_res,
            )?
            else {
                continue;
            };
            let span_start_0based = chain_entry.span_start.saturating_add(start_0based);
            if !spec.matches_stage1_residues(scratch_res, span_start_0based) {
                continue;
            }
            let Ok((state0, mean_plddt, src)) = p3d.load_state0_frame(entry.chain_id) else {
                continue;
            };
            let s0 = usize::from(start_0based);
            let e0 = s0.saturating_add(usize::from(eff_len));
            let atoms = if s0 == 0 && usize::from(eff_len) == state0.len() {
                state0.reconstruct_full(scratch_res)?
            } else {
                let full_res = p3d.unpack_chain_residues(entry.chain_id)?;
                state0.reconstruct_segment(&full_res, s0..e0)?
            };
            if let Some(constellation_matches) =
                spec.evaluate_stage2_match(scratch_res, &atoms, span_start_0based)
            {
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
                    source: src.as_str().to_owned(),
                    constellation_matches,
                }));
            }
        }
        Ok(None)
    }

    fn collect_pvault_matches_for_stem(
        &self,
        cursor: &mut pvault_storage::metadata::SortedStemJoinCursor<'_>,
        stem: &str,
        span_len: u16,
        chain_id: P3dChainId,
        limit: NonZeroU32,
        out: &mut Vec<P3dJoinEntry>,
    ) {
        self.collect_pvault_matches_for_stem_with_target(
            cursor,
            stem,
            P3dChainJoinProbe {
                target_acc: stem,
                span_len,
                chain_id,
                limit,
            },
            out,
        );
    }

    fn collect_pvault_matches_for_stem_with_target(
        &self,
        cursor: &mut pvault_storage::metadata::SortedStemJoinCursor<'_>,
        probe_prefix: &str,
        probe: P3dChainJoinProbe<'_>,
        out: &mut Vec<P3dJoinEntry>,
    ) {
        cursor.scan_stem_matches(probe_prefix, probe.limit, |stem_entry| {
            let pvault_seq_id = stem_entry.seq_id;
            let Some(entry) = self.reader.seq_entry(pvault_seq_id) else {
                return;
            };
            if entry.seq_len == 0 || probe.span_len == 0 {
                return;
            }
            let pa = stem_entry.to_domain_query();
            if pa.stem_without_range != probe.target_acc && pa.bare_accession != probe.target_acc {
                return;
            }
            if let Some((s1, e1)) = pa.domain_range_1based {
                let dom_len = e1.get().saturating_sub(s1.get()).saturating_add(1);
                if entry.seq_len > probe.span_len
                    || e1.get() > probe.span_len
                    || dom_len != entry.seq_len
                {
                    return;
                }
                let start_0based = s1.get().saturating_sub(1);
                out.push(P3dJoinEntry::anchored(
                    pvault_seq_id.get(),
                    probe.chain_id,
                    start_0based,
                    entry.seq_len,
                ));
            } else if entry.seq_len == probe.span_len {
                out.push(P3dJoinEntry::anchored(
                    pvault_seq_id.get(),
                    probe.chain_id,
                    0,
                    entry.seq_len,
                ));
            } else {
                out.push(P3dJoinEntry::unanchored(
                    pvault_seq_id.get(),
                    probe.chain_id,
                ));
            }
        });
    }

    pub(super) fn sweep_target_bucket_sorted_p3d_probes(
        &self,
        cfg: P3dSortedProbeSweepConfig<'_>,
    ) -> Vec<P3dJoinEntry> {
        const PROBES_PER_SWEEP_TASK: usize = 16_384;

        let p3d_buckets = cfg.p3d_meta.bucket_count();
        let mut primary_records = PrimaryP3dAccArena {
            spans: Vec::with_capacity(cfg.chains.len()),
            arena: String::with_capacity(cfg.chains.len().saturating_mul(10)),
        };
        for b_idx in 0..p3d_buckets {
            cfg.p3d_meta
                .for_each_accession_in_bucket(b_idx, |p3d_seq_id, acc| {
                    let idx = p3d_seq_id.get() as usize;
                    if idx < cfg.chains.len()
                        && let Some(chain_id) = P3dChainId::new(p3d_seq_id.get())
                        && let Some(span_len) = NonZeroU16::new(cfg.chains[idx].span_len)
                        && let Ok(acc_u16) = u16::try_from(acc.len())
                        && let Some(acc_len) = NonZeroU16::new(acc_u16)
                        && let Ok(acc_start) = u32::try_from(primary_records.arena.len())
                    {
                        primary_records.arena.push_str(acc);
                        primary_records.spans.push(PrimaryP3dChainAccSpan {
                            chain_id,
                            span_len,
                            acc_start,
                            acc_len,
                        });
                    }
                });
        }
        let primary_only_len = primary_records.spans.len();
        let order_len = cfg.p3d_meta.family_name_order_len();
        for order_pos in 0..order_len {
            let Some((chain_idx_u32, sec)) = cfg.p3d_meta.sorted_family_name_at(order_pos) else {
                continue;
            };
            let idx = chain_idx_u32 as usize;
            if idx < cfg.chains.len()
                && !sec.is_empty()
                && !sec.contains('_')
                && let Some(chain_id) = P3dChainId::new(chain_idx_u32)
                && let Some(span_len) = NonZeroU16::new(cfg.chains[idx].span_len)
                && let Ok(acc_u16) = u16::try_from(sec.len())
                && let Some(acc_len) = NonZeroU16::new(acc_u16)
                && let Ok(acc_start) = u32::try_from(primary_records.arena.len())
            {
                primary_records.arena.push_str(sec);
                primary_records.spans.push(PrimaryP3dChainAccSpan {
                    chain_id,
                    span_len,
                    acc_start,
                    acc_len,
                });
            }
        }
        if primary_records.spans.len() > primary_only_len {
            let PrimaryP3dAccArena { spans, arena } = &mut primary_records;
            let arena_ref = arena.as_str();
            spans.par_sort_unstable_by(|a, b| {
                let sa = &arena_ref
                    [a.acc_start as usize..(a.acc_start as usize) + usize::from(a.acc_len.get())];
                let sb = &arena_ref
                    [b.acc_start as usize..(b.acc_start as usize) + usize::from(b.acc_len.get())];
                sa.cmp(sb).then_with(|| a.chain_id.cmp(&b.chain_id))
            });
        }

        let mut probes = Self::collect_sorted_p3d_bucket_probes(cfg, &primary_records);
        probes.par_sort_unstable_by_key(|p| (p.target_bucket_idx, p.role, p.p3d_item_idx));

        probes
            .par_chunks(PROBES_PER_SWEEP_TASK)
            .flat_map_iter(|chunk| {
                let mut cursors = PrimaryJoinBucketCursors::new(cfg);
                let mut local = Vec::new();
                for probe in chunk {
                    self.execute_sorted_p3d_bucket_probe(
                        *probe,
                        cfg,
                        &primary_records,
                        &mut cursors,
                        &mut local,
                    );
                }
                local
            })
            .collect()
    }

    fn collect_sorted_p3d_bucket_probes(
        cfg: P3dSortedProbeSweepConfig<'_>,
        primary_records: &PrimaryP3dAccArena,
    ) -> Vec<P3dBucketProbe> {
        const PRIMARY_BUCKETS_PER_TASK: usize = 64;

        let mut probes: Vec<P3dBucketProbe> = primary_records
            .spans
            .par_chunks(PRIMARY_BUCKETS_PER_TASK * 128)
            .enumerate()
            .flat_map_iter(|(chunk_idx, chunk)| {
                let base_idx = chunk_idx * (PRIMARY_BUCKETS_PER_TASK * 128);
                let mut local = Vec::with_capacity(chunk.len() * 2);
                let mut uniref_buf = String::with_capacity(32);
                let mut pipe_buf = String::with_capacity(32);
                for (offset, span) in chunk.iter().enumerate() {
                    let Ok(p3d_item_idx) = u32::try_from(base_idx + offset) else {
                        continue;
                    };
                    let acc = primary_records.acc_str(*span);
                    if cfg.probe_uniref {
                        uniref_buf.clear();
                        uniref_buf.push_str("UniRef100_");
                        uniref_buf.push_str(acc);
                        let b = u32::try_from(cfg.pvault_meta.find_candidate_bucket(&uniref_buf))
                            .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::UniRef100Exact,
                        });
                    }
                    if cfg.pipe_presence.has_sp_pipe {
                        pipe_buf.clear();
                        pipe_buf.push_str("sp|");
                        pipe_buf.push_str(acc);
                        let b =
                            u32::try_from(cfg.pvault_meta.find_candidate_bucket_by_stem(&pipe_buf))
                                .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::SpPipeStem,
                        });
                    }
                    if cfg.pipe_presence.has_tr_pipe {
                        pipe_buf.clear();
                        pipe_buf.push_str("tr|");
                        pipe_buf.push_str(acc);
                        let b =
                            u32::try_from(cfg.pvault_meta.find_candidate_bucket_by_stem(&pipe_buf))
                                .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::TrPipeStem,
                        });
                    }
                    if cfg.probe_bare_stems {
                        let b = u32::try_from(cfg.pvault_meta.find_candidate_bucket_by_stem(acc))
                            .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::BareStem,
                        });
                    }
                }
                local
            })
            .collect();

        if !cfg.exclusively_uniref100 {
            Self::append_secondary_p3d_bucket_probes(cfg, &mut probes);
        }
        probes
    }

    fn append_secondary_p3d_bucket_probes(
        cfg: P3dSortedProbeSweepConfig<'_>,
        probes: &mut Vec<P3dBucketProbe>,
    ) {
        const SECONDARY_ORDER_PER_TASK: usize = 8192;
        let species_presence = cfg.pvault_meta.species_namespace_presence();
        let order_len = cfg.p3d_meta.family_name_order_len();
        if order_len == 0
            || (matches!(
                species_presence,
                pvault_storage::metadata::SpeciesNamespacePresence::Absent
            ) && cfg.chains.len() > 256)
        {
            return;
        }
        let sec_tasks = order_len.div_ceil(SECONDARY_ORDER_PER_TASK);
        let mut sec_probes: Vec<P3dBucketProbe> = (0..sec_tasks)
            .into_par_iter()
            .flat_map_iter(|task_idx| {
                let o_start = task_idx * SECONDARY_ORDER_PER_TASK;
                let o_end = (o_start + SECONDARY_ORDER_PER_TASK).min(order_len);
                let mut local = Vec::new();
                for order_pos in o_start..o_end {
                    let Some((chain_idx_u32, sec)) = cfg.p3d_meta.sorted_family_name_at(order_pos)
                    else {
                        continue;
                    };
                    let idx = chain_idx_u32 as usize;
                    if idx >= cfg.chains.len()
                        || sec.is_empty()
                        || (matches!(
                            species_presence,
                            pvault_storage::metadata::SpeciesNamespacePresence::Absent
                        ) && sec.contains('_'))
                    {
                        continue;
                    }
                    let Ok(p3d_item_idx) = u32::try_from(order_pos) else {
                        continue;
                    };
                    let b = u32::try_from(cfg.pvault_meta.find_candidate_bucket_by_stem(sec))
                        .unwrap_or(0);
                    local.push(P3dBucketProbe {
                        target_bucket_idx: b,
                        p3d_item_idx,
                        role: P3dProbeRole::SecondaryStem,
                    });
                }
                local
            })
            .collect();
        probes.append(&mut sec_probes);
    }

    fn execute_sorted_p3d_bucket_probe(
        &self,
        probe: P3dBucketProbe,
        cfg: P3dSortedProbeSweepConfig<'_>,
        primary_records: &PrimaryP3dAccArena,
        cursors: &mut PrimaryJoinBucketCursors<'_>,
        out: &mut Vec<P3dJoinEntry>,
    ) {
        if matches!(probe.role, P3dProbeRole::SecondaryStem) {
            let Some((chain_idx_u32, sec)) = cfg
                .p3d_meta
                .sorted_family_name_at(probe.p3d_item_idx as usize)
            else {
                return;
            };
            let idx = chain_idx_u32 as usize;
            let Some(chain_id) = P3dChainId::new(chain_idx_u32) else {
                return;
            };
            if idx < cfg.chains.len()
                && let Some(secc) = cursors.sec_cursor.as_mut()
            {
                self.collect_pvault_matches_for_stem(
                    secc,
                    sec,
                    cfg.chains[idx].span_len,
                    chain_id,
                    cfg.limit,
                    out,
                );
            }
            return;
        }

        let Some(&span) = primary_records.spans.get(probe.p3d_item_idx as usize) else {
            return;
        };
        let acc = primary_records.acc_str(span);
        let join_probe = P3dChainJoinProbe {
            target_acc: acc,
            span_len: span.span_len.get(),
            chain_id: span.chain_id,
            limit: cfg.limit,
        };
        match probe.role {
            P3dProbeRole::UniRef100Exact => {
                if let Some(uc) = cursors.uniref_cursor.as_mut() {
                    cursors.uniref_probe.clear();
                    cursors.uniref_probe.push_str("UniRef100_");
                    cursors.uniref_probe.push_str(acc);
                    if let Some(sid) = uc.lookup_exact_monotonic(&cursors.uniref_probe) {
                        self.push_uniref_join_match(
                            sid,
                            span.chain_id,
                            span.span_len.get(),
                            matches!(cursors.anchoring, UniRefAnchoringPolicy::Deferred),
                            out,
                        );
                    }
                }
            }
            P3dProbeRole::SpPipeStem => {
                if let Some(spc) = cursors.sp_cursor.as_mut() {
                    cursors.pipe_probe.clear();
                    cursors.pipe_probe.push_str("sp|");
                    cursors.pipe_probe.push_str(acc);
                    self.collect_pvault_matches_for_stem_with_target(
                        spc,
                        &cursors.pipe_probe,
                        join_probe,
                        out,
                    );
                }
            }
            P3dProbeRole::TrPipeStem => {
                if let Some(trc) = cursors.tr_cursor.as_mut() {
                    cursors.pipe_probe.clear();
                    cursors.pipe_probe.push_str("tr|");
                    cursors.pipe_probe.push_str(acc);
                    self.collect_pvault_matches_for_stem_with_target(
                        trc,
                        &cursors.pipe_probe,
                        join_probe,
                        out,
                    );
                }
            }
            P3dProbeRole::BareStem => {
                if let Some(sc) = cursors.stem_cursor.as_mut() {
                    self.collect_pvault_matches_for_stem_with_target(sc, acc, join_probe, out);
                }
            }
            P3dProbeRole::SecondaryStem => {}
        }
    }

    fn push_uniref_join_match(
        &self,
        sid: SeqId,
        chain_id: P3dChainId,
        span_len: u16,
        defer_anchoring: bool,
        out: &mut Vec<P3dJoinEntry>,
    ) {
        if span_len == 0 {
            return;
        }
        if defer_anchoring {
            out.push(P3dJoinEntry::unanchored(sid.get(), chain_id));
        } else if let Some(e) = self.reader.seq_entry(sid).filter(|e| e.seq_len > 0) {
            let slen = if e.seq_len == span_len { e.seq_len } else { 0 };
            out.push(P3dJoinEntry::anchored(sid.get(), chain_id, 0, slen));
        }
    }

    pub(super) fn anchor_p3d_join_entries(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        chains: &[pvault_core::types::RawP3dChainEntry],
        matched_pairs: &mut Vec<P3dJoinEntry>,
    ) {
        const CHUNK_SIZE: usize = 4_096;

        if matched_pairs.iter().all(P3dJoinEntry::is_anchored) {
            return;
        }
        let _seq_guard = (matched_pairs.len() > 16_384)
            .then(|| pvault_storage::ScopedSequentialGuard::member_deltas(self.reader.storage()));
        let p3d_table = p3d.packed_residue_table();
        if matched_pairs.len() > CHUNK_SIZE {
            *matched_pairs = matched_pairs
                .par_chunks(CHUNK_SIZE)
                .flat_map_iter(|chunk| {
                    self.anchor_p3d_join_chunk(chunk, chains, p3d_table.as_ref())
                })
                .collect();
        } else {
            *matched_pairs = self.anchor_p3d_join_chunk(matched_pairs, chains, p3d_table.as_ref());
        }
    }

    fn anchor_p3d_join_chunk(
        &self,
        chunk: &[P3dJoinEntry],
        chains: &[pvault_core::types::RawP3dChainEntry],
        p3d_table: Option<&pvault_storage::p3d::P3dPackedResidueTable<'_>>,
    ) -> Vec<P3dJoinEntry> {
        let mut out = Vec::with_capacity(chunk.len());
        let mut cluster_cache: Option<(
            pvault_core::types::ClusterId,
            crate::reader::CentroidProfile,
            bytes::Bytes,
        )> = None;
        let mut decoded_seq_id: Option<u32> = None;
        let mut seq_scratch: Vec<Residue> = Vec::with_capacity(512);
        let mut chain_scratch: Vec<Residue> = Vec::with_capacity(512);

        for &raw_entry in chunk {
            let mut e = raw_entry;
            if e.is_anchored() {
                out.push(e);
                continue;
            }
            let (Some(seq_id), Some(chain)) = (
                SeqId::new(e.pvault_seq_id),
                chains.get(e.chain_id.get() as usize),
            ) else {
                continue;
            };
            let Some(pv_entry) = self.reader.seq_entry(seq_id) else {
                continue;
            };
            if pv_entry.seq_len == 0 || chain.span_len == 0 {
                continue;
            }
            if pv_entry.seq_len > chain.span_len {
                out.push(e);
                continue;
            }
            if pv_entry.seq_len == chain.span_len {
                e.chain_start_0based = 0;
                e.slice_len = pv_entry.seq_len;
                out.push(e);
                continue;
            }
            if let Some(table) = p3d_table {
                let seq_ok = if decoded_seq_id == Some(e.pvault_seq_id) {
                    true
                } else if self
                    .reader
                    .decode_sequence_with_cluster_cache(
                        seq_id,
                        &mut cluster_cache,
                        &mut seq_scratch,
                    )
                    .is_ok()
                {
                    decoded_seq_id = Some(e.pvault_seq_id);
                    true
                } else {
                    false
                };
                if seq_ok
                    && seq_scratch.len() == usize::from(pv_entry.seq_len)
                    && let Some(slice) = table.resolve_residue_slice(e.chain_id, 0, chain.span_len)
                    && slice.unpack_into(&mut chain_scratch)
                    && chain_scratch.len() >= seq_scratch.len()
                    && let Some(pos) = chain_scratch
                        .windows(seq_scratch.len())
                        .position(|w| w == seq_scratch.as_slice())
                    && let Ok(start_0based) = u16::try_from(pos)
                {
                    e.chain_start_0based = start_0based;
                    e.slice_len = pv_entry.seq_len;
                }
            }
            out.push(e);
        }
        out
    }
}

#[derive(Copy, Clone, Debug)]
struct PrimaryP3dChainAccSpan {
    chain_id: P3dChainId,
    span_len: NonZeroU16,
    acc_start: u32,
    acc_len: NonZeroU16,
}

const _: () = assert!(core::mem::size_of::<Option<PrimaryP3dChainAccSpan>>() == 12);

struct PrimaryP3dAccArena {
    spans: Vec<PrimaryP3dChainAccSpan>,
    arena: String,
}

impl PrimaryP3dAccArena {
    #[inline]
    fn acc_str(&self, span: PrimaryP3dChainAccSpan) -> &str {
        let s = span.acc_start as usize;
        let e = s + usize::from(span.acc_len.get());
        &self.arena[s..e]
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum UniRefAnchoringPolicy {
    Immediate,
    Deferred,
}

#[derive(Copy, Clone)]
pub(super) struct P3dSortedProbeSweepConfig<'a> {
    pub(super) p3d_meta: &'a pvault_storage::metadata::MetadataIndex,
    pub(super) pvault_meta: &'a pvault_storage::metadata::MetadataIndex,
    pub(super) chains: &'a [pvault_core::types::RawP3dChainEntry],
    pub(super) probe_uniref: bool,
    pub(super) pipe_presence: pvault_storage::metadata::UniProtPipePrefixPresence,
    pub(super) probe_bare_stems: bool,
    pub(super) exclusively_uniref100: bool,
    pub(super) anchoring: UniRefAnchoringPolicy,
    pub(super) limit: NonZeroU32,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum P3dProbeRole {
    UniRef100Exact = 1,
    SpPipeStem = 2,
    TrPipeStem = 3,
    BareStem = 4,
    SecondaryStem = 5,
}

const _: () = assert!(core::mem::size_of::<Option<P3dProbeRole>>() == 1);

#[derive(Copy, Clone, Debug)]
struct P3dBucketProbe {
    target_bucket_idx: u32,
    p3d_item_idx: u32,
    role: P3dProbeRole,
}

#[derive(Copy, Clone)]
struct P3dChainJoinProbe<'a> {
    target_acc: &'a str,
    span_len: u16,
    chain_id: P3dChainId,
    limit: NonZeroU32,
}

struct PrimaryJoinBucketCursors<'a> {
    uniref_cursor: Option<pvault_storage::metadata::SortedStemJoinCursor<'a>>,
    sp_cursor: Option<pvault_storage::metadata::SortedStemJoinCursor<'a>>,
    tr_cursor: Option<pvault_storage::metadata::SortedStemJoinCursor<'a>>,
    stem_cursor: Option<pvault_storage::metadata::SortedStemJoinCursor<'a>>,
    sec_cursor: Option<pvault_storage::metadata::SortedStemJoinCursor<'a>>,
    uniref_probe: String,
    pipe_probe: String,
    anchoring: UniRefAnchoringPolicy,
}

impl<'a> PrimaryJoinBucketCursors<'a> {
    fn new(cfg: P3dSortedProbeSweepConfig<'a>) -> Self {
        Self {
            uniref_cursor: cfg
                .probe_uniref
                .then(|| pvault_storage::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            sp_cursor: cfg
                .pipe_presence
                .has_sp_pipe
                .then(|| pvault_storage::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            tr_cursor: cfg
                .pipe_presence
                .has_tr_pipe
                .then(|| pvault_storage::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            stem_cursor: cfg
                .probe_bare_stems
                .then(|| pvault_storage::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            sec_cursor: (!cfg.exclusively_uniref100)
                .then(|| pvault_storage::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            uniref_probe: String::new(),
            pipe_probe: String::new(),
            anchoring: cfg.anchoring,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::num::NonZeroU16;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        MemberPos, Residue, ResidueSpan, StructureSource, TaxId, TopologyMode,
    };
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
                span: ResidueSpan {
                    start: MemberPos(10),
                    len: NonZeroU16::new(u16::try_from(construct_residues.len()).unwrap()).unwrap(),
                },
                resolution: None,
                source: StructureSource::WwPdb,
                mean_plddt: 95,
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
        P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: Some(sec.to_owned()),
            description: format!("Chain {acc}"),
            tax_id: TaxId::new(9606),
            span: ResidueSpan {
                start: MemberPos(0),
                len: NonZeroU16::new(u16::try_from(seq.len()).unwrap()).unwrap(),
            },
            resolution: res_ang.and_then(ExperimentalResolution::from_angstroms),
            source: src,
            mean_plddt: plddt,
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
}
