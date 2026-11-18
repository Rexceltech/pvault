//! Coupled Two-Stage 3D Structural Constellation Filtering & Batch Witness Evaluation (`pvault_query::service::structure3d::constellation`).

use super::super::dto::{ConstellationBatchReportDto, ConstellationChainHitDto};
use super::super::{
    CertifiedChainJoinWindow, P3dJoinEntry, P3dJoinFlags, SearchResultWithBitmap, VaultService,
};
use super::resolve::resolve_join_entry_span_and_slice_gaps;
use pvault_core::types::{
    P3dChainId, Residue, SeqHash64, SeqId, StructureSource, decode_modality_scalar_quality,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, ChainHomologyMatchInput, CrossTableJoinKey,
    certify_homologous_chain_window,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

fn eval_raw_ids_chunked<T: Send>(
    raw_ids: &[u32],
    eval_chunk: &(impl Fn(&[u32]) -> anyhow::Result<Vec<T>> + Sync),
) -> anyhow::Result<Vec<T>> {
    if raw_ids.len() >= 16 {
        let chunk_len = raw_ids
            .len()
            .div_ceil(rayon::current_num_threads().max(1) * 2)
            .max(8);
        raw_ids
            .par_chunks(chunk_len)
            .map(eval_chunk)
            .collect::<anyhow::Result<Vec<_>>>()
            .map(|chunks| chunks.into_iter().flatten().collect())
    } else {
        eval_chunk(raw_ids)
    }
}

struct PreparedJoinEntry<'a> {
    entry: P3dJoinEntry,
    start_0based: u16,
    eff_len: u16,
    span_start_0based: u16,
    eff_gaps: &'a [pvault_core::types::PolymerGapRun],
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
        let matched_ids = eval_raw_ids_chunked(&raw_ids, &|chunk| {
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
        })?;
        Ok(RoaringBitmap::from_sorted_iter(matched_ids).unwrap_or_default())
    }

    /// Evaluates a 2-stage 3D [`pvault_3d::ConstellationSpec`] across candidate sequences matching
    /// an optional `WHERE` clause (or `All` when `None`) and returns up to `limit` witness records.
    pub fn measure_3d_constellation_batch(
        &self,
        raw_spec: &str,
        where_clause: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<SearchResultWithBitmap<ConstellationBatchReportDto>> {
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
    ) -> anyhow::Result<SearchResultWithBitmap<ConstellationBatchReportDto>> {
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

        Ok(SearchResultWithBitmap {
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
        eval_raw_ids_chunked(raw_ids, &|chunk| {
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
                P3dJoinFlags::EXACT_1D_EQUIV
            } else {
                P3dJoinFlags::PARTIAL_SEQ_SUBSPAN
            };
            run_entries.push(P3dJoinEntry::from_certified(
                seq_id.get(),
                cid,
                CertifiedChainJoinWindow {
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

    fn visit_prepared_join_entries<R>(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
        mut visitor: impl FnMut(&[Residue], &PreparedJoinEntry<'_>) -> anyhow::Result<Option<R>>,
    ) -> anyhow::Result<Option<R>> {
        self.collect_candidate_p3d_entries_for_seq(p3d, seq_id, run_entries, scratch_res);
        if run_entries.is_empty() {
            return Ok(None);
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
            let prep = PreparedJoinEntry {
                entry,
                start_0based,
                eff_len,
                span_start_0based,
                eff_gaps,
            };
            if let Some(res) = visitor(scratch_res, &prep)? {
                return Ok(Some(res));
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
        let hit = self.visit_prepared_join_entries(
            p3d,
            seq_id,
            run_entries,
            scratch_res,
            |residues, prep| {
                // Coupled Stage 1 (~50 ns/chain): evaluate all predicates on unpacked 5-bit residues first.
                let mut chain_rejected_stage1 = false;
                let mut needs_stage2 = false;
                for &(spec, polarity) in preds {
                    let s1 = spec.matches_stage1_residues_with_gaps(
                        residues,
                        prep.span_start_0based,
                        prep.eff_gaps,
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
                    return Ok(None);
                }
                if !needs_stage2 {
                    return Ok(Some(()));
                }

                // Stage 2: decode State 0 frame and reconstruct only active 25-residue NeRF anchor blocks.
                let Ok((state0, _, _)) = p3d.load_state0_frame(prep.entry.chain_id) else {
                    return Ok(None);
                };
                let s0 = usize::from(prep.start_0based);
                let mut all_pass = true;
                for &(spec, polarity) in preds {
                    let s1 = spec.matches_stage1_residues_with_gaps(
                        residues,
                        prep.span_start_0based,
                        prep.eff_gaps,
                    );
                    if !s1 {
                        if !polarity.apply(false) {
                            all_pass = false;
                            break;
                        }
                        continue;
                    }
                    let s2 =
                        spec.matches_stage2_frame(residues, &state0, s0, prep.span_start_0based)?;
                    if !polarity.apply(s2) {
                        all_pass = false;
                        break;
                    }
                }
                Ok(all_pass.then_some(()))
            },
        )?;
        Ok(hit.is_some())
    }

    fn eval_seq_constellation_stages(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        spec: &pvault_3d::ConstellationSpec,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<(bool, bool)> {
        let mut any_stage1 = false;
        let stage2 = self
            .visit_prepared_join_entries(
                p3d,
                seq_id,
                run_entries,
                scratch_res,
                |residues, prep| {
                    if !spec.matches_stage1_residues_with_gaps(
                        residues,
                        prep.span_start_0based,
                        prep.eff_gaps,
                    ) {
                        return Ok(None);
                    }
                    any_stage1 = true;
                    let Ok((state0, _, _)) = p3d.load_state0_frame(prep.entry.chain_id) else {
                        return Ok(None);
                    };
                    let s0 = usize::from(prep.start_0based);
                    Ok(spec
                        .matches_stage2_frame(residues, &state0, s0, prep.span_start_0based)?
                        .then_some(()))
                },
            )?
            .is_some();
        Ok((any_stage1, stage2))
    }

    fn materialize_constellation_chain_hit(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        seq_id: SeqId,
        spec: &pvault_3d::ConstellationSpec,
        run_entries: &mut Vec<P3dJoinEntry>,
        scratch_res: &mut Vec<Residue>,
    ) -> anyhow::Result<Option<ConstellationChainHitDto>> {
        self.visit_prepared_join_entries(p3d, seq_id, run_entries, scratch_res, |residues, prep| {
            if !spec.matches_stage1_residues_with_gaps(
                residues,
                prep.span_start_0based,
                prep.eff_gaps,
            ) {
                return Ok(None);
            }
            let Ok((state0, mean_quality_q, src)) = p3d.load_state0_frame(prep.entry.chain_id)
            else {
                return Ok(None);
            };
            let s0 = usize::from(prep.start_0based);
            let Some(constellation_matches) =
                spec.evaluate_stage2_frame(residues, &state0, s0, prep.span_start_0based)?
            else {
                return Ok(None);
            };
            let (mean_plddt, mean_b_factor) = decode_modality_scalar_quality(src, mean_quality_q);
            let accession = self
                .reader
                .metadata()
                .get_accession(seq_id)
                .unwrap_or_else(|_| format!("seq_{}", seq_id.get()));
            Ok(Some(ConstellationChainHitDto {
                seq_id: seq_id.get(),
                chain_id: prep.entry.chain_id.get(),
                accession,
                seq_len: prep.eff_len,
                mean_plddt,
                mean_b_factor,
                source: src.as_str().to_owned(),
                constellation_matches,
            }))
        })
    }
}
