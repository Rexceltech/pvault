//! Cross-Table Biological Identity Join, AFDB Tile Stitching & Selector Resolution
//! (`pvault_storage::p3d::reader::join`).

use super::{
    P3dPackedResidueTable, StructureVaultReader, for_each_unique_nonempty_probe,
    format_pipe_prefix_stack,
};
use crate::backend::VaultStorage;
use crate::p3d::format;
use crate::p3d::format::{
    AccessionDomainQuery, AfdbModelSelector, ChainHomologyMatchInput, ChainLookupQuery,
    CrossTableJoinKey, P3dCanonicalSpan, P3dChainSelector, P3dPinnedIndexView, ResolvedP3dChain,
    certify_homologous_chain_window_with_segments,
};
use core::num::NonZeroU32;
use pvault_core::packed::unpack_residues_5bit_into;
use pvault_core::types::{
    CanonicalBaseAc, P3dChainId, RawRefSeqSegment, RefSegmentTarget, Residue, SeqId,
    SoaStructure3dView, StructureSource, extract_canonical_uniprot_base_ac_norm,
    translate_canonical_1based_exact_with_segments,
    translate_canonical_1based_modeled_subspan_with_segments,
};
use std::num::NonZeroU16;

/// Resolved single-entity canonical parent sequence unpacked from `.p3d`
/// (`INV-W1-NO-CHIMERA-ALIAS-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedP3dParent {
    pub chain_id: P3dChainId,
    pub accession: String,
    pub residues: Vec<Residue>,
}

impl<S: VaultStorage> StructureVaultReader<S> {
    /// Ranks candidate `P3dChainId`s in $O(1)$ zero-copy time per candidate using [`P3dPinnedIndexView::chain_priority_key`]
    /// (`INV-P3D-COVERAGE-TIER-PRIORITY`, `INV-P3D-VALIDATED-VIEW-O1`, `INV-3DI-QUERY-CERTIFIED-FIRST-1`).
    ///
    /// When `target_seq_len` is `None`, derives `effective_target_len` in $O(M)$ metadata time from
    /// canonical `!source.is_experimental()` reference chains (`max(span_start + span_len)` across
    /// `<AC>` + `<AC>-F2..FN` sibling tiles), falling back to `max(span_len)` across `candidates`
    /// only when no non-experimental canonical reference chain exists.
    pub(super) fn sort_p3d_candidates_by_priority(
        &self,
        candidates: &mut [P3dChainId],
        target_seq_len: Option<u16>,
    ) {
        self.sort_p3d_candidates_by_priority_for_target(
            candidates,
            target_seq_len,
            RefSegmentTarget::PrimaryAccession,
        );
    }

    pub(super) fn sort_p3d_candidates_by_priority_for_target(
        &self,
        candidates: &mut [P3dChainId],
        target_seq_len: Option<u16>,
        target: RefSegmentTarget<'_>,
    ) {
        if candidates.len() <= 1 {
            return;
        }
        let view = self.index_view();
        let effective_target_len = target_seq_len
            .or_else(|| self.derive_canonical_non_exp_target_len(&view, candidates))
            .or_else(|| {
                candidates
                    .iter()
                    .map(|&cid| view.effective_target_atom_len(cid, target))
                    .max()
            });
        candidates.sort_by_key(|&cid| {
            view.chain_priority_key_for_target(cid, effective_target_len, target)
        });
    }

    fn derive_canonical_non_exp_target_len(
        &self,
        view: &P3dPinnedIndexView<'_>,
        candidates: &[P3dChainId],
    ) -> Option<u16> {
        let chains = view.chains();
        let soa = view.soa_3d();
        let mut tiles = Vec::new();
        for &cid in candidates {
            let c_idx = cid.get() as usize;
            if soa
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            if !tiles.contains(&cid) {
                tiles.push(cid);
            }
            if let Some(sid) = SeqId::new(cid.get())
                && let Ok(prim) = self.metadata().get_accession(sid)
            {
                let base_ac = extract_canonical_tile_base_ac(&prim);
                if !base_ac.is_empty() {
                    self.collect_non_exp_tiles_for_base_ac(view, base_ac, &mut tiles);
                }
            }
        }
        tiles
            .into_iter()
            .filter_map(|cid| {
                chains
                    .get(cid.get() as usize)
                    .map(|e| e.span_start.saturating_add(e.span_len))
            })
            .max()
    }

    fn collect_non_exp_tiles_for_base_ac(
        &self,
        view: &P3dPinnedIndexView<'_>,
        base_ac: &str,
        out: &mut Vec<P3dChainId>,
    ) {
        if base_ac.is_empty() || base_ac.len() > 24 || !base_ac.is_ascii() {
            return;
        }
        let soa = view.soa_3d();
        let mut push_non_exp = |raw_id: u32| {
            if !soa
                .source(raw_id as usize)
                .is_some_and(StructureSource::is_experimental)
                && let Some(cid) = P3dChainId::new(raw_id)
                && !out.contains(&cid)
            {
                out.push(cid);
            }
        };

        let mut ac_buf = [0u8; 32];
        for (dst, src) in ac_buf[..base_ac.len()].iter_mut().zip(base_ac.bytes()) {
            *dst = src.to_ascii_uppercase();
        }
        if let Ok(ac_up) = core::str::from_utf8(&ac_buf[..base_ac.len()]) {
            self.metadata()
                .for_each_exact_accession_seq_id(ac_up, |sid| push_non_exp(sid.get()));
            let mut pipe_hits = Vec::new();
            self.append_pipe_prefixed_accession_matches(ac_up, &mut pipe_hits);
            for cid in pipe_hits {
                push_non_exp(cid.get());
            }
        }

        let cap = NonZeroU32::new(64).unwrap_or(NonZeroU32::MIN);
        if base_ac.len() + 2 <= ac_buf.len() {
            ac_buf[base_ac.len()] = b'-';
            ac_buf[base_ac.len() + 1] = b'F';
            if let Ok(tile_prefix) = core::str::from_utf8(&ac_buf[..base_ac.len() + 2]) {
                self.scan_non_af_tile_prefix(tile_prefix, base_ac, cap, &mut push_non_exp);
                let pipe = self.pipe_presence();
                let mut pipe_buf = [0u8; 64];
                for (enabled, tag) in [(pipe.has_sp_pipe, b"sp"), (pipe.has_tr_pipe, b"tr")] {
                    if enabled
                        && let Some(pipe_prefix) =
                            format_pipe_prefix_stack(&mut pipe_buf, *tag, tile_prefix, false)
                    {
                        self.scan_non_af_tile_prefix(pipe_prefix, base_ac, cap, &mut push_non_exp);
                    }
                }
            }
        }

        let mut af_buf = [0u8; 32];
        if 3 + base_ac.len() + 2 <= af_buf.len() {
            af_buf[0] = b'A';
            af_buf[1] = b'F';
            af_buf[2] = b'-';
            for (dst, src) in af_buf[3..3 + base_ac.len()].iter_mut().zip(base_ac.bytes()) {
                *dst = src.to_ascii_uppercase();
            }
            af_buf[3 + base_ac.len()] = b'-';
            af_buf[4 + base_ac.len()] = b'F';
            if let Ok(af_prefix) = core::str::from_utf8(&af_buf[..5 + base_ac.len()]) {
                self.metadata()
                    .for_each_accession_prefix_seq_id(af_prefix, cap, |sid| {
                        if let Ok(acc) = self.metadata().get_accession(sid)
                            && AfdbModelSelector::parse(&acc)
                                .is_some_and(|af| af.ac.eq_ignore_ascii_case(base_ac))
                        {
                            push_non_exp(sid.get());
                        }
                    });
            }
        }

        let chains = view.chains();
        out.sort_by_key(|&cid| {
            let start = chains
                .get(cid.get() as usize)
                .map_or(u16::MAX, |e| e.span_start);
            (start, cid.get())
        });
    }

    fn scan_non_af_tile_prefix(
        &self,
        prefix: &str,
        base_ac: &str,
        cap: NonZeroU32,
        mut on_hit: impl FnMut(u32),
    ) {
        self.metadata()
            .for_each_accession_prefix_seq_id(prefix, cap, |sid| {
                if let Ok(acc) = self.metadata().get_accession(sid)
                    && is_matching_non_af_tile_accession(&acc, base_ac)
                {
                    on_hit(sid.get());
                }
            });
    }

    fn resolve_canonical_non_exp_tiles_for_query(
        &self,
        view: &P3dPinnedIndexView<'_>,
        query_or_ac: &str,
        raw_candidates: &[P3dChainId],
    ) -> Vec<P3dChainId> {
        let soa = view.soa_3d();
        let mut tiles = Vec::new();
        for &cid in raw_candidates {
            if soa
                .source(cid.get() as usize)
                .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            if !tiles.contains(&cid) {
                tiles.push(cid);
            }
            if let Some(sid) = SeqId::new(cid.get())
                && let Ok(prim) = self.metadata().get_accession(sid)
            {
                let base_ac = extract_canonical_tile_base_ac(&prim);
                self.collect_non_exp_tiles_for_base_ac(view, base_ac, &mut tiles);
            }
        }
        if tiles.is_empty() {
            let base = extract_canonical_tile_base_ac(query_or_ac);
            self.collect_non_exp_tiles_for_base_ac(view, base, &mut tiles);
        }
        tiles
    }

    fn stitch_canonical_tiles(&self, tile_cids: &[P3dChainId]) -> Option<Vec<Residue>> {
        if tile_cids.is_empty() {
            return None;
        }
        let view = self.index_view();
        let chains = view.chains();
        let packed_table = self.packed_residue_table();
        let mut sorted_tiles = tile_cids.to_vec();
        sorted_tiles.sort_by_key(|&cid| {
            let start = chains
                .get(cid.get() as usize)
                .map_or(u16::MAX, |e| e.span_start);
            (start, cid.get())
        });
        sorted_tiles.dedup();

        let first_entry = chains.get(sorted_tiles[0].get() as usize)?;
        if first_entry.span_start != 0 || first_entry.span_len == 0 {
            return None;
        }
        let total_cap = sorted_tiles
            .iter()
            .filter_map(|&cid| {
                chains
                    .get(cid.get() as usize)
                    .map(|e| usize::from(e.span_start) + usize::from(e.span_len))
            })
            .max()?;
        let mut stitched = Vec::with_capacity(total_cap);
        let mut tile_scratch = Vec::new();

        for cid in sorted_tiles {
            let entry = chains.get(cid.get() as usize)?;
            if entry.span_len == 0 {
                continue;
            }
            let unpacked = packed_table
                .as_ref()
                .and_then(|tbl| {
                    let (packed, len) = tbl.chain_residues_packed(cid).ok()?;
                    unpack_residues_5bit_into(packed, len as usize, &mut tile_scratch).then_some(())
                })
                .is_some();
            if !unpacked {
                tile_scratch = self.unpack_chain_residues(cid).ok()?;
            }
            if tile_scratch.len() != usize::from(entry.span_len) {
                return None;
            }
            let tile_start = usize::from(entry.span_start);
            if tile_start > stitched.len() {
                return None;
            }
            let overlap = stitched.len() - tile_start;
            let cmp_len = overlap.min(tile_scratch.len());
            if stitched[tile_start..tile_start + cmp_len] != tile_scratch[..cmp_len] {
                return None;
            }
            if tile_scratch.len() > overlap {
                stitched.extend_from_slice(&tile_scratch[overlap..]);
            }
        }
        (!stitched.is_empty()).then_some(stitched)
    }

    /// Stitches the full-length (`origin = 0`) canonical `<AC> + <AC>-F2..FN` 5-bit reference
    /// amino-acid sequence for `query_or_ac` from [`P3dPackedResidueTable`] with zero `.p3d.pack`
    /// I/O (`INV-3DI-QUERY-CERTIFIED-FIRST-1`, `INV-AUDIT-CROSS-VAULT-PDOM-6`).
    #[must_use]
    pub fn stitch_canonical_reference_residues(&self, query_or_ac: &str) -> Option<Vec<Residue>> {
        self.stitch_canonical_reference_with_lead_chain(query_or_ac)
            .map(|(_, residues)| residues)
    }

    fn stitch_canonical_reference_with_lead_chain(
        &self,
        query_or_ac: &str,
    ) -> Option<(P3dChainId, Vec<Residue>)> {
        let trimmed = query_or_ac.trim();
        if trimmed.is_empty() {
            return None;
        }
        let view = self.index_view();
        let pa = AccessionDomainQuery::parse(trimmed);
        let mut raw_cands = Vec::new();
        for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                if !raw_cands.contains(&cid) {
                    raw_cands.push(cid);
                }
            }
        });
        if raw_cands.is_empty()
            && pa
                .stem_without_range
                .bytes()
                .any(|b| b.is_ascii_lowercase())
        {
            let upper = pa.stem_without_range.to_ascii_uppercase();
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(&upper)) {
                if !raw_cands.contains(&cid) {
                    raw_cands.push(cid);
                }
            }
        }
        let tiles = self.resolve_canonical_non_exp_tiles_for_query(&view, trimmed, &raw_cands);
        let lead_cid = *tiles.first()?;
        let stitched = self.stitch_canonical_tiles(&tiles)?;
        Some((lead_cid, stitched))
    }

    /// Returns `true` iff zero-copy `PV3DREF1` `chain_ref_segments(chain_id)` spans `>= 2`
    /// distinct non-empty biological reference entities (`INV-W1-NO-CHIMERA-ALIAS-2`).
    #[must_use]
    pub fn is_multi_entity_chimeric_chain(&self, chain_id: P3dChainId) -> bool {
        let segs = self.chain_ref_segments(chain_id);
        if segs.len() < 2 {
            return false;
        }
        let mut first_base: Option<CanonicalBaseAc> = None;
        let mut first_raw: Option<&str> = None;
        for seg in segs {
            let raw = seg.ref_accession_str().trim();
            if raw.is_empty() {
                continue;
            }
            if let Some(base) = extract_canonical_uniprot_base_ac_norm(raw) {
                match first_base {
                    None if first_raw.is_none() => first_base = Some(base),
                    Some(prev) if prev == base => {}
                    _ => return true,
                }
            } else {
                match first_raw {
                    None if first_base.is_none() => first_raw = Some(raw),
                    Some(prev) if prev.eq_ignore_ascii_case(raw) => {}
                    _ => return true,
                }
            }
        }
        false
    }

    /// Returns `true` iff `chain_id` is entity-pure for accession query `pa` (allowing explicit
    /// direct primary PDB/AFDB chain selectors while rejecting multi-entity chimeras, cross-entity
    /// `secondary_accession` mismatches, and `< 80%` unmapped-partner chimeras;
    /// `INV-W1-NO-CHIMERA-ALIAS-2`).
    #[must_use]
    pub fn chain_matches_single_entity_query(
        &self,
        chain_id: P3dChainId,
        pa: &AccessionDomainQuery<'_>,
    ) -> bool {
        if self.is_direct_primary_accession_match(chain_id, pa) {
            return true;
        }
        if self.is_multi_entity_chimeric_chain(chain_id) {
            return false;
        }
        let query_base = extract_canonical_uniprot_base_ac_norm(pa.bare_accession)
            .or_else(|| extract_canonical_uniprot_base_ac_norm(pa.stem_without_range));
        if let Some(q_ac) = query_base
            && let Some(sec) = self.secondary_accession(chain_id)
            && let Some(sec_ac) = extract_canonical_uniprot_base_ac_norm(sec)
            && sec_ac != q_ac
        {
            return false;
        }
        let ref_segs = self.chain_ref_segments(chain_id);
        if !ref_segs.is_empty() {
            let mut mapped_atoms = 0usize;
            for seg in ref_segs {
                if let Some(q_ac) = query_base
                    && extract_canonical_uniprot_base_ac_norm(seg.ref_accession_str()) != Some(q_ac)
                {
                    return false;
                }
                mapped_atoms = mapped_atoms.saturating_add(usize::from(
                    seg.chain_atom_end.saturating_sub(seg.chain_atom_start),
                ));
            }
            if let Some(entry) = self.index_view().chain_entry(chain_id)
                && entry.span_len > 0
                && mapped_atoms.saturating_mul(5) < usize::from(entry.span_len).saturating_mul(4)
            {
                return false;
            }
        }
        true
    }

    fn resolve_non_chimeric_experimental_parent_chain(
        &self,
        pa: &AccessionDomainQuery<'_>,
    ) -> Option<P3dChainId> {
        let (candidates, _) = self.collect_sorted_candidates_for_accession_query(pa, None);
        let view = self.index_view();
        let mut best_fallback: Option<P3dChainId> = None;
        for cid in candidates {
            if !self.chain_matches_single_entity_query(cid, pa) {
                continue;
            }
            let Some(entry) = view.chain_entry(cid) else {
                continue;
            };
            if let Some((s1, e1)) = pa.domain_range_1based {
                let ref_segs = view.soa_3d().chain_ref_segments(cid.get() as usize);
                let raw_gaps = view.soa_3d().chain_gap_runs(cid.get() as usize);
                let ref_target = RefSegmentTarget::AccessionOrPrimary(pa.bare_accession);
                if !raw_span_covers_1based_range_with_segments(
                    entry.span_start,
                    entry.span_len,
                    raw_gaps,
                    ref_segs,
                    ref_target,
                    s1,
                    e1,
                ) {
                    continue;
                }
                return Some(cid);
            }
            if entry.span_start == 0 {
                return Some(cid);
            }
            if best_fallback.is_none() {
                best_fallback = Some(cid);
            }
        }
        best_fallback
    }

    fn unpack_resolved_p3d_parent(
        &self,
        chain_id: P3dChainId,
        fallback_accession: &str,
    ) -> anyhow::Result<ResolvedP3dParent> {
        let accession = SeqId::new(chain_id.get())
            .and_then(|sid| self.metadata().get_accession(sid).ok())
            .unwrap_or_else(|| fallback_accession.to_owned());
        let residues = self.unpack_chain_residues(chain_id)?;
        Ok(ResolvedP3dParent {
            chain_id,
            accession,
            residues,
        })
    }

    /// Resolves a single-entity canonical parent sequence for `token` from `.p3d`:
    /// 1. Direct `chain_<id>`, `AfdbModelSelector`, or experimental primary accession selectors
    ///    resolve that explicit chain directly.
    /// 2. Canonical `UniProt` / mnemonic selectors (with or without explicit `/start-end`) prefer
    ///    full-length `origin = 0` canonical non-experimental tiles via `stitch_canonical_tiles`
    ///    (slicing `[start1 - 1..end1]` cleanly when `/start-end` is requested).
    /// 3. When no canonical tiles exist, falls back strictly to entity-pure non-chimeric
    ///    experimental chains (`chain_matches_single_entity_query`, preferring `span_start == 0`),
    ///    never unpacking uncropped multi-entity fusion chimeras (`INV-W1-NO-CHIMERA-ALIAS-2`).
    pub fn resolve_canonical_parent_for_token(
        &self,
        token: &str,
    ) -> anyhow::Result<Option<ResolvedP3dParent>> {
        let Some(sel) = P3dChainSelector::parse(token) else {
            return Ok(None);
        };
        match sel {
            P3dChainSelector::ByChainId(cid) => {
                if self.index_view().chain_entry(cid).is_none() {
                    return Ok(None);
                }
                self.unpack_resolved_p3d_parent(cid, token).map(Some)
            }
            P3dChainSelector::ByAccession(trimmed) => {
                let pa = AccessionDomainQuery::parse(trimmed);
                if AfdbModelSelector::parse(trimmed).is_some()
                    || self.has_experimental_primary_accession(pa.stem_without_range)
                {
                    let Some(cid) = self.resolve_primary_chain_id_for_selector(trimmed) else {
                        return Ok(None);
                    };
                    return self.unpack_resolved_p3d_parent(cid, token).map(Some);
                }

                // Prefer full-length origin=0 canonical non-experimental tiles first.
                if let Some((lead_cid, full_residues)) =
                    self.stitch_canonical_reference_with_lead_chain(trimmed)
                {
                    let residues = if let Some((s1, e1)) = pa.domain_range_1based {
                        let start0 = usize::from(s1.get().saturating_sub(1));
                        let end0 = usize::from(e1.get());
                        if start0 >= end0 || end0 > full_residues.len() {
                            return Ok(None);
                        }
                        full_residues[start0..end0].to_vec()
                    } else {
                        full_residues
                    };
                    let accession = SeqId::new(lead_cid.get())
                        .and_then(|sid| self.metadata().get_accession(sid).ok())
                        .unwrap_or_else(|| pa.stem_without_range.to_owned());
                    return Ok(Some(ResolvedP3dParent {
                        chain_id: lead_cid,
                        accession,
                        residues,
                    }));
                }

                // Experimental fallback strictly filtered to entity-pure non-chimeric chains.
                let Some(cid) = self.resolve_non_chimeric_experimental_parent_chain(&pa) else {
                    return Ok(None);
                };
                self.unpack_resolved_p3d_parent(cid, token).map(Some)
            }
        }
    }

    /// Returns `true` iff `.p3d` contains an experimental (`source.is_experimental()`) chain whose
    /// **primary accession** equals `stem_without_range` (case-insensitive, zero heap allocation;
    /// `INV-3DI-QUERY-CERTIFIED-FIRST-1`).
    #[must_use]
    pub fn has_experimental_primary_accession(&self, stem_without_range: &str) -> bool {
        let trimmed = stem_without_range.trim();
        if trimmed.is_empty() || trimmed.len() > 64 || !trimmed.is_ascii() {
            return false;
        }
        let view = self.index_view();
        let soa = view.soa_3d();
        let mut found = false;
        self.metadata()
            .for_each_exact_accession_seq_id(trimmed, |sid| {
                if soa
                    .source(sid.get() as usize)
                    .is_some_and(StructureSource::is_experimental)
                {
                    found = true;
                }
            });
        if found {
            return true;
        }
        if trimmed.bytes().any(|b| b.is_ascii_lowercase()) {
            let mut up_buf = [0u8; 64];
            for (dst, src) in up_buf[..trimmed.len()].iter_mut().zip(trimmed.bytes()) {
                *dst = src.to_ascii_uppercase();
            }
            if let Ok(up_str) = core::str::from_utf8(&up_buf[..trimmed.len()]) {
                self.metadata()
                    .for_each_exact_accession_seq_id(up_str, |sid| {
                        if soa
                            .source(sid.get() as usize)
                            .is_some_and(StructureSource::is_experimental)
                        {
                            found = true;
                        }
                    });
            }
        }
        found
    }

    /// Returns `true` iff `.p3d` contains at least one non-experimental (`!source.is_experimental()`)
    /// `AlphaFold` or canonical reference chain for `ac` (`<AC>`, `<AC>-F<N>`, or `AF-<AC>-F<N>`,
    /// zero `.p3d.pack` I/O; `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
    #[must_use]
    pub fn has_non_experimental_afdb_chain_for_ac(&self, ac: &str) -> bool {
        let trimmed = ac.trim();
        if trimmed.is_empty() {
            return false;
        }
        let view = self.index_view();
        let base_ac = extract_canonical_tile_base_ac(trimmed);
        let mut tiles = Vec::new();
        self.collect_non_exp_tiles_for_base_ac(&view, base_ac, &mut tiles);
        !tiles.is_empty()
    }

    fn collect_non_exp_exact_and_pipe_cids(
        &self,
        soa: &SoaStructure3dView<'_>,
        key: &str,
        include_pipe_prefixes: bool,
        exclude: &[P3dChainId],
    ) -> Vec<P3dChainId> {
        let mut tier = Vec::new();
        let mut push_non_exp = |raw_id: u32| {
            if !soa
                .source(raw_id as usize)
                .is_some_and(StructureSource::is_experimental)
                && let Some(cid) = P3dChainId::new(raw_id)
                && !exclude.contains(&cid)
                && !tier.contains(&cid)
            {
                tier.push(cid);
            }
        };
        self.metadata()
            .for_each_exact_accession_seq_id(key, |sid| push_non_exp(sid.get()));
        if include_pipe_prefixes {
            let mut pipe_cids = Vec::new();
            self.append_pipe_prefixed_accession_matches(key, &mut pipe_cids);
            for cid in pipe_cids {
                push_non_exp(cid.get());
            }
        }
        tier
    }

    fn collect_afdb_model_candidates(&self, af: AfdbModelSelector<'_>) -> Vec<P3dChainId> {
        let view = self.index_view();
        let soa = view.soa_3d();
        let target_dom_len = af
            .domain_range_1based
            .map(|(s1, e1)| e1.get().saturating_sub(s1.get()).saturating_add(1));
        let mut out = Vec::new();
        let mut buf = [0u8; 32];

        // Modality tier 1: literal "AF-<AC>-F<N>" primary accession
        if let Some(lit_key) = af.format_literal_afdb_key(&mut buf) {
            let mut tier1 = self.collect_non_exp_exact_and_pipe_cids(&soa, lit_key, false, &out);
            tier1.sort_by_key(|&cid| view.chain_priority_key(cid, target_dom_len));
            out.extend(tier1);
        }

        // Modality tier 2: bare or pipe-prefixed tile key "<AC>-F<N>" / "sp|<AC>-F<N>|*" primary accession
        if let Some(tile_key) = af.format_bare_afdb_key(&mut buf) {
            let mut tier2 = self.collect_non_exp_exact_and_pipe_cids(&soa, tile_key, true, &out);
            tier2.sort_by_key(|&cid| view.chain_priority_key(cid, target_dom_len));
            out.extend(tier2);
        }

        // Modality tier 3: canonical "<AC>" or "sp|<AC>|*" / "tr|<AC>|*" when N == 1, strictly non-experimental
        if af.fragment_num == 1
            && let Some(canon_ac) = af.format_canonical_ac(&mut buf)
        {
            let mut tier3 = self.collect_non_exp_exact_and_pipe_cids(&soa, canon_ac, true, &out);
            tier3.sort_by_key(|&cid| view.chain_priority_key(cid, target_dom_len));
            out.extend(tier3);
        }

        out
    }

    fn is_direct_primary_accession_match(
        &self,
        cid: P3dChainId,
        pa: &AccessionDomainQuery<'_>,
    ) -> bool {
        let Some(sid) = SeqId::new(cid.get()) else {
            return false;
        };
        let Ok(prim_acc) = self.metadata().get_accession(sid) else {
            return false;
        };
        let prim_pa = AccessionDomainQuery::parse(&prim_acc);
        pa.stem_without_range.eq_ignore_ascii_case(&prim_acc)
            || pa
                .stem_without_range
                .eq_ignore_ascii_case(prim_pa.stem_without_range)
            || (!pa.bare_accession.is_empty() && pa.bare_accession.eq_ignore_ascii_case(&prim_acc))
    }

    #[inline]
    fn apply_certified_window_to_chain(
        mut resolved: ResolvedP3dChain,
        win: format::CertifiedChainJoinWindow,
        dom_start0: u16,
    ) -> Option<ResolvedP3dChain> {
        let full_len = resolved.span.len();
        let c_start = usize::from(win.chain_start_0based);
        let c_end = c_start + usize::from(win.chain_atom_len);
        if (c_start..c_end) != (0..full_len) && !resolved.slice_to_range(c_start..c_end) {
            return None;
        }
        if (dom_start0 > 0 || resolved.source.is_experimental() || win.seq_start_0based > 0)
            && !resolved.set_canonical_origin_0based(win.canonical_origin_0based(dom_start0))
        {
            return None;
        }
        Some(resolved)
    }

    fn certify_candidate_chain_window(
        &self,
        chain_id: P3dChainId,
        view: &P3dPinnedIndexView<'_>,
        packed_table: Option<&P3dPackedResidueTable<'_>>,
        query: (&[Residue], Option<(NonZeroU16, NonZeroU16)>, Option<&str>),
        chain_res_scratch: &mut Vec<Residue>,
    ) -> anyhow::Result<Option<format::CertifiedChainJoinWindow>> {
        let Some(entry) = view.chain_entry(chain_id) else {
            return Ok(None);
        };
        let (target_seq, explicit_domain, target_bare_acc) = query;
        let soa = view.soa_3d();
        let c_idx = chain_id.get() as usize;
        let ref_segs = soa.chain_ref_segments(c_idx);
        if let Some(tbl) = packed_table
            && let Ok((packed_5bit, chain_len)) = tbl.chain_residues_packed(chain_id)
            && unpack_residues_5bit_into(packed_5bit, chain_len as usize, chain_res_scratch)
        {
            return Ok(certify_homologous_chain_window_with_segments(
                ChainHomologyMatchInput {
                    target_seq,
                    explicit_domain_1based: explicit_domain,
                    chain_residues: chain_res_scratch,
                    chain_span_start_0based: entry.span_start,
                    chain_gap_runs: soa.chain_gap_runs(c_idx),
                    is_experimental: soa
                        .source(c_idx)
                        .is_some_and(StructureSource::is_experimental),
                },
                ref_segs,
                target_bare_acc,
            ));
        }
        let resolved = self.load_chain(chain_id)?;
        Ok(certify_homologous_chain_window_with_segments(
            ChainHomologyMatchInput {
                target_seq,
                explicit_domain_1based: explicit_domain,
                chain_residues: &resolved.residues,
                chain_span_start_0based: entry.span_start,
                chain_gap_runs: &resolved.ensemble.state0.gap_runs,
                is_experimental: resolved.source.is_experimental(),
            },
            &resolved.ref_segments,
            target_bare_acc,
        ))
    }

    /// Resolves a [`ChainLookupQuery`] (`seq_hash`, optional `.pvault` `accession`, and `target_residues`)
    /// to its homology-certified, expression-tag-trimmed, canonical-origin-rebased [`ResolvedP3dChain`]
    /// (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`, `INV-GEOM-COORD-PROJECTION-1`).
    pub fn resolve_and_load_matching_chain(
        &self,
        query: ChainLookupQuery<'_>,
    ) -> anyhow::Result<Option<ResolvedP3dChain>> {
        let seq_len = query.target_residues.len();
        if seq_len == 0 {
            return Ok(None);
        }

        let mut candidates = self.resolve_join(CrossTableJoinKey::BySeqHash(query.seq_hash));
        let mut acc_cids = Vec::new();
        let parsed_acc = query.accession.map(AccessionDomainQuery::parse);

        if let Some(ref pa) = parsed_acc {
            for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if !acc_cids.contains(&cid) {
                        acc_cids.push(cid);
                    }
                    if !candidates.contains(&cid) {
                        candidates.push(cid);
                    }
                }
            });
        }
        if candidates.is_empty() {
            return Ok(None);
        }

        let ref_target = parsed_acc.map_or(RefSegmentTarget::PrimaryAccession, |pa| {
            RefSegmentTarget::AccessionOrPrimary(pa.bare_accession)
        });
        self.sort_p3d_candidates_by_priority_for_target(
            &mut candidates,
            u16::try_from(seq_len).ok(),
            ref_target,
        );
        let view = self.index_view();
        let explicit_domain = parsed_acc.and_then(|pa| pa.domain_range_1based);
        let target_bare_acc = parsed_acc.map(|pa| pa.bare_accession);
        let dom_start0 = explicit_domain.map_or(0, |(s1, _)| s1.get() - 1);
        let packed_table = self.packed_residue_table();
        let mut chain_res_scratch = Vec::new();
        let mut fallback_partial: Option<(P3dChainId, format::CertifiedChainJoinWindow)> = None;

        for chain_id in candidates {
            let is_hash_only = query.accession.is_some() && !acc_cids.contains(&chain_id);
            let Some(win) = self.certify_candidate_chain_window(
                chain_id,
                &view,
                packed_table.as_ref(),
                (query.target_residues, explicit_domain, target_bare_acc),
                &mut chain_res_scratch,
            )?
            else {
                continue;
            };
            if is_hash_only && win.flags.is_partial_seq_subspan() {
                continue;
            }
            if !win.flags.is_partial_seq_subspan() {
                let resolved = self.load_chain(chain_id)?;
                if let Some(out) = Self::apply_certified_window_to_chain(resolved, win, dom_start0)
                {
                    return Ok(Some(out));
                }
                continue;
            }
            if fallback_partial.is_none() {
                fallback_partial = Some((chain_id, win));
            }
        }
        if let Some((chain_id, win)) = fallback_partial {
            let resolved = self.load_chain(chain_id)?;
            return Ok(Self::apply_certified_window_to_chain(
                resolved, win, dom_start0,
            ));
        }
        Ok(None)
    }

    /// Returns the secondary `UniProt` entry name (e.g. `"DAG1_HUMAN"`, `"CH60_ECOLI"`) indexed via
    /// `ExplicitFamilyNames` for `chain_id`, if present.
    #[inline]
    #[must_use]
    pub fn secondary_accession(&self, chain_id: P3dChainId) -> Option<&str> {
        self.metadata()
            .family_name_by_index(chain_id.get() as usize)
            .filter(|s| !s.is_empty())
    }

    fn collect_initial_accession_probe_candidates(
        &self,
        pa: &AccessionDomainQuery<'_>,
    ) -> Vec<P3dChainId> {
        let mut candidates = Vec::new();
        for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                if !candidates.contains(&cid) {
                    candidates.push(cid);
                }
            }
        });
        if candidates.is_empty()
            && pa
                .stem_without_range
                .bytes()
                .any(|b| b.is_ascii_lowercase())
        {
            let upper = pa.stem_without_range.to_ascii_uppercase();
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(&upper)) {
                if !candidates.contains(&cid) {
                    candidates.push(cid);
                }
            }
        }
        if candidates.is_empty() && !pa.stem_without_range.is_empty() {
            self.metadata().for_each_accession_prefix_seq_id(
                pa.stem_without_range,
                NonZeroU32::MIN,
                |sid| {
                    if let Some(cid) = P3dChainId::new(sid.get())
                        && !candidates.contains(&cid)
                    {
                        candidates.push(cid);
                    }
                },
            );
        }
        candidates
    }

    fn collect_sorted_candidates_for_accession_query(
        &self,
        pa: &AccessionDomainQuery<'_>,
        fallback_canon_len: Option<u16>,
    ) -> (Vec<P3dChainId>, Vec<P3dChainId>) {
        let mut candidates = self.collect_initial_accession_probe_candidates(pa);
        let view = self.index_view();
        let soa = view.soa_3d();
        let tiles =
            self.resolve_canonical_non_exp_tiles_for_query(&view, pa.raw_query, &candidates);
        if let Some(&first_tile) = tiles.first()
            && let Some(sid) = SeqId::new(first_tile.get())
            && let Ok(prim) = self.metadata().get_accession(sid)
        {
            let base_ac = extract_canonical_tile_base_ac(&prim);
            if crate::pdom::is_canonical_uniprot_accession(base_ac) {
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(base_ac)) {
                    if !candidates.contains(&cid) {
                        candidates.push(cid);
                    }
                }
            }
        }
        let has_non_exp_candidate = candidates.iter().any(|&cid| {
            !soa.source(cid.get() as usize)
                .is_some_and(StructureSource::is_experimental)
        });
        if pa.domain_range_1based.is_some() || !has_non_exp_candidate {
            for &tile_cid in &tiles {
                if !candidates.contains(&tile_cid) {
                    candidates.push(tile_cid);
                }
            }
        }
        let chains = view.chains();
        let target_dom_len = pa
            .domain_range_1based
            .map(|(s1, e1)| e1.get().saturating_sub(s1.get()).saturating_add(1));
        let canonical_tile_len = tiles
            .iter()
            .filter_map(|&cid| {
                chains
                    .get(cid.get() as usize)
                    .map(|e| e.span_start.saturating_add(e.span_len))
            })
            .max();
        let ref_target = RefSegmentTarget::AccessionOrPrimary(pa.bare_accession);
        let effective_target_len = target_dom_len
            .or(canonical_tile_len)
            .or(fallback_canon_len)
            .or_else(|| {
                candidates
                    .iter()
                    .map(|&cid| view.effective_target_atom_len(cid, ref_target))
                    .max()
            });
        candidates.sort_by_key(|&cid| {
            view.chain_priority_key_for_target(cid, effective_target_len, ref_target)
        });
        (candidates, tiles)
    }

    /// Resolves the highest-priority homology-certified [`P3dChainId`] for a selector (`"chain_0"`,
    /// `"6S9Z_A"`, `"AF-P04637-F1-model_v4"`, `"1M17_A/21-50"`, `"P00533"`) with zero `.p3d.pack` I/O
    /// (`INV-3DI-QUERY-CERTIFIED-FIRST-1`, `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
    #[must_use]
    pub fn resolve_primary_chain_id_for_selector(&self, selector: &str) -> Option<P3dChainId> {
        match P3dChainSelector::parse(selector)? {
            P3dChainSelector::ByChainId(cid) => self.index_view().chain_entry(cid).map(|_| cid),
            P3dChainSelector::ByAccession(trimmed) => {
                if let Some(af) = AfdbModelSelector::parse(trimmed) {
                    let candidates = self.collect_afdb_model_candidates(af);
                    let Some((s1, e1)) = af.domain_range_1based else {
                        return candidates.into_iter().next();
                    };
                    let view = self.index_view();
                    return candidates.into_iter().find(|&cid| {
                        view.chain_entry(cid).is_some_and(|entry| {
                            raw_span_covers_1based_range(
                                entry.span_start,
                                entry.span_len,
                                view.soa_3d().chain_gap_runs(cid.get() as usize),
                                s1,
                                e1,
                            )
                        })
                    });
                }
                let pa = AccessionDomainQuery::parse(trimmed);
                let ref_target = RefSegmentTarget::AccessionOrPrimary(pa.bare_accession);
                let (candidates, tiles) =
                    self.collect_sorted_candidates_for_accession_query(&pa, None);
                let view = self.index_view();
                let soa = view.soa_3d();
                let packed_table = self.packed_residue_table();
                let mut lazy_canon_ref: Option<Option<Vec<Residue>>> = None;
                let mut chain_res_scratch = Vec::new();

                for cid in candidates {
                    let Some(entry) = view.chain_entry(cid) else {
                        continue;
                    };
                    let c_idx = cid.get() as usize;
                    let is_exp = soa
                        .source(c_idx)
                        .is_some_and(StructureSource::is_experimental);
                    let ref_segs = soa.chain_ref_segments(c_idx);
                    let mut eff_start = entry.span_start;
                    let mut eff_len = entry.span_len;
                    let raw_gaps = soa.chain_gap_runs(c_idx);
                    let mut sliced_gaps = Vec::new();
                    let mut eff_gaps = raw_gaps;

                    if is_exp && !self.is_direct_primary_accession_match(cid, &pa) {
                        let canon_opt = lazy_canon_ref
                            .get_or_insert_with(|| self.stitch_canonical_tiles(&tiles));
                        if let Some(target_seq) = canon_opt.as_deref() {
                            let Ok(Some(win)) = self.certify_candidate_chain_window(
                                cid,
                                &view,
                                packed_table.as_ref(),
                                (target_seq, None, Some(pa.bare_accession)),
                                &mut chain_res_scratch,
                            ) else {
                                continue;
                            };
                            if ref_segs.is_empty() {
                                eff_start = win.seq_start_0based;
                                eff_len = win.chain_atom_len;
                                if (win.chain_start_0based, win.chain_atom_len)
                                    != (0, entry.span_len)
                                {
                                    slice_gap_runs_into(
                                        raw_gaps,
                                        win.chain_start_0based,
                                        win.chain_atom_len,
                                        &mut sliced_gaps,
                                    );
                                    eff_gaps = &sliced_gaps;
                                }
                            }
                        }
                    }

                    if let Some((s1, e1)) = pa.domain_range_1based
                        && !raw_span_covers_1based_range_with_segments(
                            eff_start, eff_len, eff_gaps, ref_segs, ref_target, s1, e1,
                        )
                    {
                        continue;
                    }
                    return Some(cid);
                }
                None
            }
        }
    }

    /// Walks priority-ordered `.p3d` accession candidates with `AfdbModelSelector` modality probing
    /// and lazy SIFTS homology certification + `CertifiedChainJoinWindow` tag-trimming/rebasing,
    /// returning the first candidate accepted by `accept(chain, sifts_rebased, domain_range_1based)`
    /// (`INV-3DI-QUERY-CERTIFIED-FIRST-1`, `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
    pub fn try_resolve_accession_candidates_with<F>(
        &self,
        trimmed: &str,
        fallback_canon_ref: Option<&[Residue]>,
        mut accept: F,
    ) -> anyhow::Result<ResolvedP3dChain>
    where
        F: FnMut(
            ResolvedP3dChain,
            bool,
            Option<(NonZeroU16, NonZeroU16)>,
        ) -> Option<ResolvedP3dChain>,
    {
        if let Some(af) = AfdbModelSelector::parse(trimmed) {
            let candidates = self.collect_afdb_model_candidates(af);
            for cid in candidates {
                let Ok(raw) = self.load_chain(cid) else {
                    continue;
                };
                if let Some(accepted) = accept(raw, false, af.domain_range_1based) {
                    return Ok(accepted);
                }
            }
            anyhow::bail!("No .p3d AlphaFold chain found matching selector '{trimmed}'");
        }

        let pa = AccessionDomainQuery::parse(trimmed);
        let fallback_canon_len = fallback_canon_ref.and_then(|s| u16::try_from(s.len()).ok());
        let (candidates, tiles) =
            self.collect_sorted_candidates_for_accession_query(&pa, fallback_canon_len);
        let view = self.index_view();
        let soa = view.soa_3d();
        let packed_table = self.packed_residue_table();
        let mut lazy_stitched_ref: Option<Option<Vec<Residue>>> = None;
        let mut chain_res_scratch = Vec::new();

        for cid in candidates {
            let c_idx = cid.get() as usize;
            let is_exp = soa
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental);
            let is_sifts_secondary = is_exp && !self.is_direct_primary_accession_match(cid, &pa);

            if is_sifts_secondary {
                let stitched_opt =
                    lazy_stitched_ref.get_or_insert_with(|| self.stitch_canonical_tiles(&tiles));
                if let Some(target_seq) = stitched_opt.as_deref().or(fallback_canon_ref) {
                    let Some(win) = self.certify_candidate_chain_window(
                        cid,
                        &view,
                        packed_table.as_ref(),
                        (target_seq, None, Some(pa.bare_accession)),
                        &mut chain_res_scratch,
                    )?
                    else {
                        continue;
                    };
                    let Ok(raw) = self.load_chain(cid) else {
                        continue;
                    };
                    let candidate_chain = if raw.ref_segments.is_empty() {
                        let Some(rebased) = Self::apply_certified_window_to_chain(raw, win, 0)
                        else {
                            continue;
                        };
                        rebased
                    } else {
                        raw
                    };
                    if let Some(accepted) = accept(candidate_chain, true, pa.domain_range_1based) {
                        return Ok(accepted);
                    }
                    continue;
                }
            }

            let Ok(raw) = self.load_chain(cid) else {
                continue;
            };
            if let Some(accepted) = accept(raw, false, pa.domain_range_1based) {
                return Ok(accepted);
            }
        }

        anyhow::bail!("No .p3d chain found matching selector '{trimmed}'")
    }

    /// Resolves and loads a `.p3d` chain from a strongly-typed [`P3dChainSelector`].
    pub fn resolve_and_load_chain_by_p3d_selector(
        &self,
        selector: P3dChainSelector<'_>,
    ) -> anyhow::Result<ResolvedP3dChain> {
        match selector {
            P3dChainSelector::ByChainId(cid) => {
                if self.index_view().chain_entry(cid).is_some() {
                    return self.load_chain(cid);
                }
                anyhow::bail!("No .p3d chain found for chain_id {}", cid.get());
            }
            P3dChainSelector::ByAccession(trimmed) => {
                let target = RefSegmentTarget::AccessionOrPrimary(
                    AccessionDomainQuery::parse(trimmed).bare_accession,
                );
                self.try_resolve_accession_candidates_with(
                    trimmed,
                    None,
                    |mut chain, _sifts_rebased, dom_range| {
                        if let Some((s1, e1)) = dom_range {
                            slice_chain_by_canonical_range_for_target(&mut chain, s1, e1, target)
                                .then_some(chain)
                        } else {
                            Some(chain)
                        }
                    },
                )
            }
        }
    }

    /// Resolves and loads a `.p3d` chain by numeric `P3dChainId` (`"0"`, `"chain_0"`), primary/secondary
    /// accession (`"Q14118"`, `"DAG1_HUMAN"`), `AlphaFold` model ID (`"AF-P04637-F1-model_v4"`),
    /// or Pfam domain slice (`"DAG1_HUMAN/493-596"`, `"Q14118/493-596"`).
    pub fn resolve_and_load_chain_by_selector(
        &self,
        selector: &str,
    ) -> anyhow::Result<ResolvedP3dChain> {
        let parsed = P3dChainSelector::parse(selector)
            .ok_or_else(|| anyhow::anyhow!("Invalid or empty .p3d chain selector '{selector}'"))?;
        self.resolve_and_load_chain_by_p3d_selector(parsed)
    }

    /// Resolves a [`CrossTableJoinKey`] to all matching `P3dChainId` ordinals in $O(\log N_{\text{chains}})$ time
    /// with zero heap allocation on the binary search path.
    #[inline]
    #[must_use]
    pub fn resolve_join(&self, key: CrossTableJoinKey<'_>) -> Vec<P3dChainId> {
        let view = self.index_view();
        let chains = view.chains();
        match key {
            CrossTableJoinKey::BySeqHash(hash) => {
                let raw_hash = hash.get();
                let start = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                let mut out = Vec::new();
                for (offset, entry) in chains[start..].iter().enumerate() {
                    if entry.seq_hash64 != raw_hash {
                        break;
                    }
                    if let Ok(idx_u32) = u32::try_from(start + offset)
                        && let Some(cid) = P3dChainId::new(idx_u32)
                    {
                        out.push(cid);
                    }
                }
                out
            }
            CrossTableJoinKey::BySeqHashAndSpan { hash, span } => {
                let raw_hash = hash.get();
                let start = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                let mut out = Vec::new();
                for (offset, entry) in chains[start..].iter().enumerate() {
                    if entry.seq_hash64 != raw_hash {
                        break;
                    }
                    if let Some(entry_span) = entry.residue_span()
                        && entry_span.overlaps(span)
                        && let Ok(idx_u32) = u32::try_from(start + offset)
                        && let Some(cid) = P3dChainId::new(idx_u32)
                    {
                        out.push(cid);
                    }
                }
                out
            }
            CrossTableJoinKey::ByAccession(acc) => {
                let mut out = Vec::new();
                self.metadata()
                    .for_each_exact_accession_seq_id(acc, |seq_id| {
                        if let Some(cid) = P3dChainId::new(seq_id.get())
                            && !out.contains(&cid)
                        {
                            out.push(cid);
                        }
                    });
                self.append_pipe_prefixed_accession_matches(acc, &mut out);
                let direct_len = out.len();
                // Also check all secondary UniProt entry codes (`CH60_ECOLI`) indexed via `ExplicitFamilyNames` (`O(log N)`)
                let fam_ids = self.metadata().resolve_all_family_names(acc);
                append_deduped_family_matches(&mut out, direct_len, fam_ids);
                for raw_cid in view.chain_ids_for_ref_accession(acc) {
                    if let Some(cid) = P3dChainId::new(raw_cid)
                        && !out.contains(&cid)
                    {
                        out.push(cid);
                    }
                }
                out
            }
        }
    }

    /// Fast boolean check (`O(log N)`) testing whether `seq_hash` or `accession` has a linked 3D chain in `.p3d`.
    #[inline]
    #[must_use]
    pub fn contains_join(&self, key: CrossTableJoinKey<'_>) -> bool {
        let view = self.index_view();
        let chains = view.chains();
        match key {
            CrossTableJoinKey::BySeqHash(hash) => {
                let raw_hash = hash.get();
                let idx = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                chains.get(idx).is_some_and(|c| c.seq_hash64 == raw_hash)
            }
            CrossTableJoinKey::BySeqHashAndSpan { hash, span } => {
                let raw_hash = hash.get();
                let start = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                for entry in &chains[start..] {
                    if entry.seq_hash64 != raw_hash {
                        break;
                    }
                    if entry.residue_span().is_some_and(|s| s.overlaps(span)) {
                        return true;
                    }
                }
                false
            }
            CrossTableJoinKey::ByAccession(acc) => {
                self.metadata().lookup_accession(acc).is_some()
                    || self.metadata().resolve_family_name(acc).is_some()
                    || self.has_pipe_prefixed_accession_match(acc)
                    || view.contains_ref_accession(acc)
            }
        }
    }

    #[inline]
    pub(super) const fn pipe_presence(&self) -> crate::metadata::UniProtPipePrefixPresence {
        self.pipe_presence
    }

    fn append_pipe_prefixed_accession_matches(&self, acc: &str, out: &mut Vec<P3dChainId>) {
        if rejects_pipe_prefix_probe(acc) {
            return;
        }
        let pipe = self.pipe_presence();
        if !pipe.has_sp_pipe && !pipe.has_tr_pipe {
            return;
        }
        let cap = NonZeroU32::new(64).unwrap_or(NonZeroU32::MIN);
        let mut prefix_buf = [0u8; 64];
        for (enabled, tag) in [(pipe.has_sp_pipe, b"sp"), (pipe.has_tr_pipe, b"tr")] {
            if !enabled {
                continue;
            }
            let Some(prefix) = format_pipe_prefix_stack(&mut prefix_buf, *tag, acc, true) else {
                continue;
            };
            self.metadata()
                .for_each_accession_prefix_seq_id(prefix, cap, |seq_id| {
                    if let Some(cid) = P3dChainId::new(seq_id.get())
                        && !out.contains(&cid)
                    {
                        out.push(cid);
                    }
                });
        }
    }

    fn has_pipe_prefixed_accession_match(&self, acc: &str) -> bool {
        if rejects_pipe_prefix_probe(acc) {
            return false;
        }
        let pipe = self.pipe_presence();
        if !pipe.has_sp_pipe && !pipe.has_tr_pipe {
            return false;
        }
        let mut prefix_buf = [0u8; 64];
        for (enabled, tag) in [(pipe.has_sp_pipe, b"sp"), (pipe.has_tr_pipe, b"tr")] {
            if !enabled {
                continue;
            }
            if let Some(prefix) = format_pipe_prefix_stack(&mut prefix_buf, *tag, acc, true)
                && self.metadata().has_accession_prefix(prefix)
            {
                return true;
            }
        }
        false
    }

    /// Resolves all `.p3d` `P3dChainId`s matching a `.pvault` accession (exact accession,
    /// `UniProt` entry code `CH60_ECOLI`, bare accession `P0A6F5`, or Pfam domain slice `CH60_ECOLI/19-524`)
    /// verified against `seq_len` in $O(\log N)$ time without decoding the 1D sequence.
    #[inline]
    #[must_use]
    pub fn resolve_matching_chain_ids_for_accession(
        &self,
        pvault_acc: &str,
        seq_len: u16,
    ) -> Vec<P3dChainId> {
        let pa = AccessionDomainQuery::parse(pvault_acc);
        let view = self.index_view();
        let mut out = Vec::new();
        for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                if out.contains(&cid) {
                    continue;
                }
                let Some(entry) = view.chain_entry(cid) else {
                    continue;
                };
                let Some(chain_span) = P3dCanonicalSpan::from_raw(entry.span_start, entry.span_len)
                else {
                    continue;
                };
                if let Some((s1, e1)) = pa.domain_range_1based {
                    let c_idx = cid.get() as usize;
                    let gap_runs = view.soa_3d().chain_gap_runs(c_idx);
                    let ref_segs = view.soa_3d().chain_ref_segments(c_idx);
                    let ref_target = RefSegmentTarget::AccessionOrPrimary(pa.bare_accession);
                    let req_len = usize::from(seq_len);
                    let valid_domain = if ref_segs.is_empty() {
                        chain_span
                            .translate_1based_inclusive_with_gaps(gap_runs, s1, e1)
                            .is_some_and(|r| r.len() == req_len)
                            || chain_span
                                .translate_1based_modeled_subspan_with_gaps(gap_runs, s1, e1)
                                .is_some_and(|r| !r.is_empty() && r.len() <= req_len)
                    } else {
                        translate_canonical_1based_exact_with_segments(
                            entry.span_start,
                            usize::from(entry.span_len),
                            gap_runs,
                            ref_segs,
                            ref_target,
                            usize::from(s1.get()),
                            usize::from(e1.get()),
                        )
                        .is_some_and(|r| r.len() == req_len)
                            || translate_canonical_1based_modeled_subspan_with_segments(
                                entry.span_start,
                                usize::from(entry.span_len),
                                gap_runs,
                                ref_segs,
                                ref_target,
                                usize::from(s1.get()),
                                usize::from(e1.get()),
                            )
                            .is_some_and(|r| !r.is_empty() && r.len() <= req_len)
                    };
                    if !valid_domain {
                        continue;
                    }
                }
                out.push(cid);
            }
        });
        out
    }
}

/// Returns `true` when `acc` cannot match a `UniProt` primary accession slot inside
/// `sp|<AC>|...` / `tr|<AC>|...` (`INV-LOOKUP-FASTPATH-1`).
///
/// Primary `UniProt` accessions (`P04637`, `A0A024RBG1`, `P04637-2`, `P04637-F1`) never contain
/// `'|'`, `'/'`, or `'_'`, whereas entry names (`P53_HUMAN`) and experimental PDB chain keys
/// (`1M17_A`) always contain `'_'`.
#[inline]
pub(super) fn rejects_pipe_prefix_probe(acc: &str) -> bool {
    acc.is_empty() || acc.len() > 56 || acc.bytes().any(|b| matches!(b, b'|' | b'/' | b'_'))
}

/// Appends already-sorted, deduplicated `fam_ids` from `MetadataIndex::resolve_all_family_names`
/// into `out`, deduplicating strictly against the `direct_len` exact/pipe matches already present
/// (`O(F)` for `direct_len <= 16`, `O((D + F) log D)` otherwise; `INV-LOOKUP-FASTPATH-1`).
fn append_deduped_family_matches(
    out: &mut Vec<P3dChainId>,
    direct_len: usize,
    fam_ids: Vec<pvault_core::types::FamilyId>,
) {
    if fam_ids.is_empty() {
        return;
    }
    out.reserve(fam_ids.len());
    if direct_len == 0 {
        for fam_id in fam_ids {
            if let Some(cid) = P3dChainId::new(fam_id.get()) {
                out.push(cid);
            }
        }
    } else if direct_len <= 16 {
        for fam_id in fam_ids {
            if let Some(cid) = P3dChainId::new(fam_id.get())
                && !out[..direct_len].contains(&cid)
            {
                out.push(cid);
            }
        }
    } else {
        let mut direct_sorted = out[..direct_len].to_vec();
        direct_sorted.sort_unstable();
        for fam_id in fam_ids {
            if let Some(cid) = P3dChainId::new(fam_id.get())
                && direct_sorted.binary_search(&cid).is_err()
            {
                out.push(cid);
            }
        }
    }
}

/// Slices `chain` to the 1-based inclusive canonical span `s1..=e1` using `chain.span`,
/// `chain.ensemble.state0.gap_runs`, and `chain.ref_segments` (targeting primary accession on
/// chimeric chains), returning `true` on success.
#[inline]
pub fn slice_chain_by_canonical_range(
    chain: &mut ResolvedP3dChain,
    s1: NonZeroU16,
    e1: NonZeroU16,
) -> bool {
    slice_chain_by_canonical_range_for_target(chain, s1, e1, RefSegmentTarget::PrimaryAccession)
}

/// Target-accession-aware sibling of [`slice_chain_by_canonical_range`] for chimeric `PV3DREF1` chains.
#[inline]
pub fn slice_chain_by_canonical_range_for_target(
    chain: &mut ResolvedP3dChain,
    s1: NonZeroU16,
    e1: NonZeroU16,
    target: RefSegmentTarget<'_>,
) -> bool {
    let full_len = chain.span.len();
    let gap_runs = chain.ensemble.state0.gap_runs.as_slice();
    let local_range = if chain.ref_segments.is_empty() {
        let span = P3dCanonicalSpan::from(chain.span);
        span.translate_1based_inclusive_with_gaps(gap_runs, s1, e1)
            .or_else(|| span.translate_1based_modeled_subspan_with_gaps(gap_runs, s1, e1))
    } else {
        let origin0 = chain.span.start().get();
        let s1_usize = usize::from(s1.get());
        let e1_usize = usize::from(e1.get());
        translate_canonical_1based_exact_with_segments(
            origin0,
            full_len,
            gap_runs,
            &chain.ref_segments,
            target,
            s1_usize,
            e1_usize,
        )
        .or_else(|| {
            translate_canonical_1based_modeled_subspan_with_segments(
                origin0,
                full_len,
                gap_runs,
                &chain.ref_segments,
                target,
                s1_usize,
                e1_usize,
            )
        })
    };
    let Some(local_range) = local_range else {
        return false;
    };
    local_range == (0..full_len) || chain.slice_to_range(local_range)
}

#[inline]
fn raw_span_covers_1based_range(
    span_start: u16,
    span_len: u16,
    gap_runs: &[pvault_core::types::PolymerGapRun],
    s1: NonZeroU16,
    e1: NonZeroU16,
) -> bool {
    P3dCanonicalSpan::from_raw(span_start, span_len).is_some_and(|cs| {
        cs.translate_1based_inclusive_with_gaps(gap_runs, s1, e1)
            .is_some()
            || cs
                .translate_1based_modeled_subspan_with_gaps(gap_runs, s1, e1)
                .is_some()
    })
}

#[inline]
fn raw_span_covers_1based_range_with_segments(
    span_start: u16,
    span_len: u16,
    gap_runs: &[pvault_core::types::PolymerGapRun],
    ref_segments: &[RawRefSeqSegment],
    target: RefSegmentTarget<'_>,
    s1: NonZeroU16,
    e1: NonZeroU16,
) -> bool {
    if ref_segments.is_empty() {
        return raw_span_covers_1based_range(span_start, span_len, gap_runs, s1, e1);
    }
    let modeled_len = usize::from(span_len);
    let s1_usize = usize::from(s1.get());
    let e1_usize = usize::from(e1.get());
    translate_canonical_1based_exact_with_segments(
        span_start,
        modeled_len,
        gap_runs,
        ref_segments,
        target,
        s1_usize,
        e1_usize,
    )
    .is_some()
        || translate_canonical_1based_modeled_subspan_with_segments(
            span_start,
            modeled_len,
            gap_runs,
            ref_segments,
            target,
            s1_usize,
            e1_usize,
        )
        .is_some()
}

fn slice_gap_runs_into(
    raw_gaps: &[pvault_core::types::PolymerGapRun],
    start_0based: u16,
    atom_len: u16,
    out: &mut Vec<pvault_core::types::PolymerGapRun>,
) {
    out.clear();
    let s0 = usize::from(start_0based);
    let e0 = s0.saturating_add(usize::from(atom_len));
    for g in raw_gaps {
        let a = usize::from(g.atom_idx);
        if a > s0
            && a < e0
            && let Ok(rel) = u16::try_from(a - s0)
        {
            out.push(pvault_core::types::PolymerGapRun {
                atom_idx: rel,
                missing_residues: g.missing_residues,
            });
        }
    }
}

#[inline]
fn extract_canonical_tile_base_ac(raw_acc: &str) -> &str {
    if let Some(af) = AfdbModelSelector::parse(raw_acc) {
        return af.ac;
    }
    let trimmed = raw_acc.trim();
    let before_slash = trimmed.split('/').next().unwrap_or(trimmed);
    let parsed_bare = AccessionDomainQuery::parse(before_slash).bare_accession;
    let core = if parsed_bare.is_empty() {
        before_slash
    } else {
        parsed_bare
    };
    if let Some((lhs, rhs)) = core.rsplit_once('-')
        && !lhs.is_empty()
        && rhs.len() >= 2
        && matches!(rhs.as_bytes()[0], b'F' | b'f')
        && rhs.as_bytes()[1..].iter().all(u8::is_ascii_digit)
    {
        return lhs;
    }
    core
}

#[inline]
fn is_matching_non_af_tile_accession(acc: &str, base_ac: &str) -> bool {
    let trimmed = acc.trim();
    let before_slash = trimmed.split('/').next().unwrap_or(trimmed);
    let parsed_bare = AccessionDomainQuery::parse(before_slash).bare_accession;
    let core = if parsed_bare.is_empty() {
        before_slash
    } else {
        parsed_bare
    };
    let without_model = match core.rsplit_once('-') {
        Some((lhs, rhs))
            if rhs.len() > 7
                && rhs.as_bytes()[..7].eq_ignore_ascii_case(b"model_v")
                && rhs.as_bytes()[7..].iter().all(u8::is_ascii_digit) =>
        {
            lhs
        }
        _ => core,
    };
    let Some((lhs, rhs)) = without_model.rsplit_once('-') else {
        return false;
    };
    lhs.eq_ignore_ascii_case(base_ac)
        && rhs.len() >= 2
        && matches!(rhs.as_bytes()[0], b'F' | b'f')
        && rhs.as_bytes()[1..].iter().all(u8::is_ascii_digit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p3d::format::P3dChainInput;
    use crate::p3d::writer::StructureVaultWriter;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_core::types::{
        CanonicalSpan0, FamilyId, P3dChainId, Residue, State3Di, StructureSource,
    };

    fn make_synthetic_frame(residues: &[Residue]) -> AnchoredTorsionFrame {
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(residues, &angles);
        AnchoredTorsionFrame::from_cartesian(residues, &atoms, None)
            .expect("encode synthetic frame")
    }

    fn make_chain_input(
        accession: &str,
        secondary_accession: Option<&str>,
        description: &str,
        source: StructureSource,
        residues: &[Residue],
        frame: &AnchoredTorsionFrame,
    ) -> P3dChainInput {
        let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).unwrap()).unwrap();
        P3dChainInput {
            accession: accession.to_owned(),
            secondary_accession: secondary_accession.map(str::to_owned),
            description: description.to_owned(),
            tax_id: None,
            residues: residues.to_vec(),
            span,
            resolution: None,
            source,
            col0_quality_q: 90,
            col1_worst_quality_q: 85,
            states_3di: vec![State3Di::S0; residues.len()],
            state0_frame: frame.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    }

    #[test]
    fn test_rejects_pipe_prefix_probe_and_dedup_family_matches() {
        assert!(!rejects_pipe_prefix_probe("P04637"));
        assert!(!rejects_pipe_prefix_probe("A0A024RBG1"));
        assert!(!rejects_pipe_prefix_probe("P04637-2"));
        assert!(!rejects_pipe_prefix_probe("P04637-F1"));

        assert!(rejects_pipe_prefix_probe(""));
        assert!(rejects_pipe_prefix_probe("P53_HUMAN"));
        assert!(rejects_pipe_prefix_probe("1M17_A"));
        assert!(rejects_pipe_prefix_probe("sp|P04637|P53_HUMAN"));
        assert!(rejects_pipe_prefix_probe("P04637/10-50"));
        assert!(rejects_pipe_prefix_probe(&"A".repeat(57)));

        // Small direct_len (<= 16) preserves order & eliminates duplicates
        let mut out_small = vec![P3dChainId::new(3).unwrap(), P3dChainId::new(1).unwrap()];
        let fams_small = vec![
            FamilyId::new(0).unwrap(),
            FamilyId::new(1).unwrap(),
            FamilyId::new(3).unwrap(),
            FamilyId::new(5).unwrap(),
        ];
        append_deduped_family_matches(&mut out_small, 2, fams_small);
        assert_eq!(
            out_small,
            vec![
                P3dChainId::new(3).unwrap(),
                P3dChainId::new(1).unwrap(),
                P3dChainId::new(0).unwrap(),
                P3dChainId::new(5).unwrap(),
            ]
        );

        // Large direct_len (> 16) exercises sorted binary_search branch with exact uniqueness
        let mut out_large: Vec<P3dChainId> = (0..20u32)
            .rev()
            .map(|i| P3dChainId::new(i * 2).unwrap())
            .collect();
        let direct_len = out_large.len();
        let fams_large: Vec<FamilyId> = (0..40u32).map(|i| FamilyId::new(i).unwrap()).collect();
        append_deduped_family_matches(&mut out_large, direct_len, fams_large);
        assert_eq!(out_large.len(), 40);
        assert_eq!(out_large[0], P3dChainId::new(38).unwrap());
        assert_eq!(out_large[direct_len], P3dChainId::new(1).unwrap());
    }

    #[test]
    fn test_eager_pipe_presence_and_primary_vs_underscore_resolve_join() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let p3d_path = tmp.path().join("pipe_lookup.p3d");
        let seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let frame = make_synthetic_frame(&seq);

        let mut writer = StructureVaultWriter::new();
        writer.add_chain(make_chain_input(
            "sp|P04637|P53_HUMAN",
            Some("P53_HUMAN"),
            "Cellular tumor antigen p53",
            StructureSource::AfdbSwissProt,
            &seq,
            &frame,
        ))?;
        writer.add_chain(make_chain_input(
            "tr|A0A024RBG1|NUD4B_HUMAN",
            Some("NUD4B_HUMAN"),
            "NUDT4B",
            StructureSource::AfdbProteome,
            &seq,
            &frame,
        ))?;
        writer.add_chain(make_chain_input(
            "sp|P04637-2|P53_HUMAN",
            Some("P53_HUMAN"),
            "p53 isoform 2",
            StructureSource::AfdbSwissProt,
            &seq,
            &frame,
        ))?;
        writer.add_chain(make_chain_input(
            "1M17_A",
            Some("P00533"),
            "EGFR kinase domain",
            StructureSource::WwPdb,
            &seq,
            &frame,
        ))?;
        writer.finish(&p3d_path)?;

        let reader = StructureVaultReader::open_path(&p3d_path)?;
        assert!(reader.pipe_presence().has_sp_pipe);
        assert!(reader.pipe_presence().has_tr_pipe);

        // Primary accessions resolve sp| and tr| entries with 100% recall
        assert_eq!(
            reader
                .resolve_join(CrossTableJoinKey::ByAccession("P04637"))
                .len(),
            1
        );
        assert!(reader.contains_join(CrossTableJoinKey::ByAccession("P04637")));
        assert_eq!(
            reader
                .resolve_join(CrossTableJoinKey::ByAccession("A0A024RBG1"))
                .len(),
            1
        );
        assert_eq!(
            reader
                .resolve_join(CrossTableJoinKey::ByAccession("P04637-2"))
                .len(),
            1
        );

        // Underscore entry codes & PDB keys bypass pipe probes yet resolve 100% via exact/secondary indices
        assert_eq!(
            reader
                .resolve_join(CrossTableJoinKey::ByAccession("P53_HUMAN"))
                .len(),
            2
        );
        assert!(reader.contains_join(CrossTableJoinKey::ByAccession("P53_HUMAN")));
        assert_eq!(
            reader
                .resolve_join(CrossTableJoinKey::ByAccession("1M17_A"))
                .len(),
            1
        );
        assert!(reader.contains_join(CrossTableJoinKey::ByAccession("1M17_A")));
        Ok(())
    }
}
