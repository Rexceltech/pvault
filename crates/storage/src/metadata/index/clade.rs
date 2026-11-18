//! Taxonomic Clade Evaluation & Planar `seq_tax` Scanning (`pvault_storage::metadata::index::clade`).

use super::{BitmapCacheKey, BoundedBitmapCache, MetadataIndex};
use core::ops::Range;
use pvault_core::types::TaxId;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::sync::Arc;

impl MetadataIndex {
    /// Evaluates a taxonomic clade selector (`clade = 'Mammalia'`, `clade_id = 40674`) into a
    /// cached `Arc<RoaringBitmap>` of matching `SeqId`s (`RM-89`, `INV-RM89-CLADE-EVAL-2`).
    ///
    /// # Errors
    /// Returns an actionable error if no companion `tax.pvtax` side-table is attached to this vault.
    pub fn eval_clade_bitmap(
        &self,
        selector: &crate::taxonomy::CladeSelector,
    ) -> anyhow::Result<Arc<RoaringBitmap>> {
        self.eval_clade_bitmap_with_fallback(selector, None)
    }

    /// Evaluates a taxonomic clade selector using either this index's attached `tax.pvtax` or an
    /// explicit `fallback_pvtax` (e.g. propagated from a parent `.pvault` to `.p3d.p1d`).
    ///
    /// # Errors
    /// Returns an actionable error if neither this index nor `fallback_pvtax` provides `tax.pvtax`.
    pub fn eval_clade_bitmap_with_fallback(
        &self,
        selector: &crate::taxonomy::CladeSelector,
        fallback_pvtax: Option<&crate::taxonomy::TaxPvtaxView>,
    ) -> anyhow::Result<Arc<RoaringBitmap>> {
        let Some(pvtax) = self.data.taxonomy.as_deref().or(fallback_pvtax) else {
            anyhow::bail!(
                "Cannot evaluate clade filter {selector:?}: no companion tax.pvtax taxonomy side-table is loaded for this vault. Run `pvault ingest-taxonomy` to build data/tax.pvtax."
            );
        };
        let Some((clade_tax_id, euler, _sci_name)) = pvtax.resolve_clade(selector) else {
            return Ok(Arc::new(RoaringBitmap::new()));
        };
        for (sk_id, sk_bm) in self.superkingdom_bitmaps() {
            if *sk_id == clade_tax_id {
                return Ok(Arc::clone(sk_bm));
            }
        }
        let cache_key = BitmapCacheKey::for_clade(clade_tax_id);
        if let Some(cached) = self.hot_bitmaps.get(cache_key) {
            return Ok(cached);
        }

        let (plan, rank_bitset) = self.build_clade_eval_plan(pvtax, euler);
        let bm = self.execute_clade_eval_plan(plan, &rank_bitset);
        let arc = Arc::new(bm);
        if arc.serialized_size() <= BoundedBitmapCache::MAX_CACHEABLE_CLADE_SERIALIZED_BYTES {
            self.hot_bitmaps.insert(cache_key, Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Filters a candidate `RoaringBitmap` against a single [`crate::taxonomy::CladeSelector`] without
    /// cloning multi-megabyte cached clade bitmaps or triggering a full-vault clade union when `candidates`
    /// is already selective (`<= 65,536` sequences) and `seq_tax` + `DFS` rank ordering are available.
    ///
    /// # Errors
    /// Returns an actionable error if no companion `tax.pvtax` side-table is attached to this vault.
    pub fn try_filter_candidates_by_clade(
        &self,
        candidates: &RoaringBitmap,
        selector: &crate::taxonomy::CladeSelector,
        invert: bool,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        const SMALL_CANDIDATE_CLADE_PROBE_CAP: u64 = 65_536;

        let Some(pvtax) = self.data.taxonomy.as_ref() else {
            anyhow::bail!(
                "Cannot evaluate clade filter {selector:?}: no companion tax.pvtax taxonomy side-table is loaded for this vault. Run `pvault ingest-taxonomy` to build data/tax.pvtax."
            );
        };
        if candidates.is_empty() {
            return Ok(Some(RoaringBitmap::new()));
        }
        let Some((clade_tax_id, euler, _)) = pvtax.resolve_clade(selector) else {
            return Ok(Some(if invert {
                candidates.clone()
            } else {
                RoaringBitmap::new()
            }));
        };
        if let Some(sks) = self.superkingdom_bitmaps.get()
            && let Some((_, sk_bm)) = sks.iter().find(|(id, _)| *id == clade_tax_id)
        {
            return Ok(Some(if invert {
                candidates - sk_bm.as_ref()
            } else {
                candidates & sk_bm.as_ref()
            }));
        }
        if let Some(cached) = self
            .hot_bitmaps
            .get(BitmapCacheKey::for_clade(clade_tax_id))
        {
            return Ok(Some(if invert {
                candidates - cached.as_ref()
            } else {
                candidates & cached.as_ref()
            }));
        }
        if self.has_dfs_rank_ordered_tax()
            && self.has_seq_tax_sidecar()
            && candidates.len() <= SMALL_CANDIDATE_CLADE_PROBE_CAP
            && let Some(rank_range) = self.tax_dir_rank_range(euler.start.get(), euler.end.get())
        {
            return Ok(Some(self.filter_candidates_by_tax_rank_range(
                candidates, rank_range, invert,
            )));
        }
        Ok(None)
    }

    fn filter_candidates_by_tax_rank_range(
        &self,
        candidates: &RoaringBitmap,
        rank_range: Range<usize>,
        invert: bool,
    ) -> RoaringBitmap {
        if rank_range.is_empty() {
            return if invert {
                candidates.clone()
            } else {
                RoaringBitmap::new()
            };
        }
        let mut run_bm = crate::metadata::builder::MonotonicRunBitmap::new();
        for seq_raw in candidates {
            let in_clade = self
                .seq_tax_rank_idx(seq_raw)
                .is_some_and(|rank_idx| rank_range.contains(&rank_idx));
            if in_clade != invert {
                run_bm.push_monotonic(seq_raw);
            }
        }
        run_bm.into_bitmap()
    }

    fn build_clade_eval_plan(
        &self,
        pvtax: &crate::taxonomy::TaxPvtaxView,
        euler: crate::taxonomy::EulerInterval,
    ) -> (crate::taxonomy::CladeEvalPlan, Vec<u64>) {
        let planar_bytes = if !self.data.tax.seq_tax_u16.is_empty() {
            (self.data.tax.seq_tax_u16.len() as u64).saturating_mul(2)
        } else if !self.data.tax.seq_tax_u32.is_empty() {
            (self.data.tax.seq_tax_u32.len() as u64).saturating_mul(4)
        } else {
            0
        };
        if let Some(rank_range) = self.tax_dir_rank_range(euler.start.get(), euler.end.get()) {
            let match_count = rank_range.len();
            if match_count == 0 {
                return (crate::taxonomy::CladeEvalPlan::Empty, Vec::new());
            }
            if match_count == 1 {
                return (
                    crate::taxonomy::CladeEvalPlan::SingleTaxon(rank_range.start),
                    Vec::new(),
                );
            }
            let mut total_bitmap_bytes = 0u64;
            for rank_idx in rank_range.clone() {
                if let Some(entry) = self.tax_dir_entry(rank_idx) {
                    total_bitmap_bytes =
                        total_bitmap_bytes.saturating_add(u64::from(entry.byte_len));
                }
            }
            if match_count > 512
                && planar_bytes > 0
                && total_bitmap_bytes.saturating_mul(8) >= planar_bytes
            {
                return (
                    crate::taxonomy::CladeEvalPlan::DensePlanarScan(euler),
                    Vec::new(),
                );
            }
            return (
                crate::taxonomy::CladeEvalPlan::SparseMultiUnion(rank_range.collect()),
                Vec::new(),
            );
        }

        let max_real_tax_id = pvtax.max_tax_id();
        let n_tax = self.tax_dir_count();
        let mut matching_ranks = Vec::new();
        let mut total_bitmap_bytes = 0u64;
        for rank_idx in 0..n_tax {
            let Some(entry) = self.tax_dir_entry(rank_idx) else {
                break;
            };
            if entry.key_id > max_real_tax_id {
                continue;
            }
            if let Some(tid) = TaxId::new(entry.key_id)
                && let Some(dfs) = pvtax.dfs_rank(tid)
                && euler.contains(dfs)
            {
                matching_ranks.push(rank_idx);
                total_bitmap_bytes = total_bitmap_bytes.saturating_add(u64::from(entry.byte_len));
            }
        }
        let use_dense_scan = matching_ranks.len() > 512
            && planar_bytes > 0
            && total_bitmap_bytes.saturating_mul(8) >= planar_bytes;
        let bits = if use_dense_scan {
            let mut bits = vec![0u64; (n_tax + 1).div_ceil(64)];
            for &rank_idx in &matching_ranks {
                let r1 = rank_idx + 1;
                bits[r1 >> 6] |= 1u64 << (r1 & 63);
            }
            bits
        } else {
            Vec::new()
        };
        let plan = if matching_ranks.is_empty() {
            crate::taxonomy::CladeEvalPlan::Empty
        } else if matching_ranks.len() == 1 {
            crate::taxonomy::CladeEvalPlan::SingleTaxon(matching_ranks[0])
        } else if use_dense_scan {
            crate::taxonomy::CladeEvalPlan::DensePlanarScan(euler)
        } else {
            crate::taxonomy::CladeEvalPlan::SparseMultiUnion(matching_ranks)
        };
        (plan, bits)
    }

    fn scan_clade_planar_range(&self, rank_range: Range<usize>) -> RoaringBitmap {
        let Ok(r1_lo) = u32::try_from(rank_range.start + 1) else {
            return RoaringBitmap::new();
        };
        let Ok(r1_hi) = u32::try_from(rank_range.end) else {
            return RoaringBitmap::new();
        };
        let mut run_bm = crate::metadata::builder::MonotonicRunBitmap::new();
        if let Some(slice) = self.data.tax.seq_tax_u16.raw_bytes(&self.data.raw_bytes) {
            let lo_u16 = u16::try_from(r1_lo).unwrap_or(u16::MAX);
            let hi_u16 = u16::try_from(r1_hi).unwrap_or(u16::MAX);
            for (seq_idx, chunk) in slice.as_chunks::<2>().0.iter().enumerate() {
                let r1 = u16::from_le_bytes(*chunk);
                if r1 >= lo_u16 && r1 <= hi_u16 {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "seq_idx < num_seqs <= u32::MAX"
                    )]
                    run_bm.push_monotonic(seq_idx as u32);
                }
            }
        } else if let Some(slice) = self.data.tax.seq_tax_u32.raw_bytes(&self.data.raw_bytes) {
            for (seq_idx, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                let r1 = u32::from_le_bytes(*chunk);
                if r1 >= r1_lo && r1 <= r1_hi {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "seq_idx < num_seqs <= u32::MAX"
                    )]
                    run_bm.push_monotonic(seq_idx as u32);
                }
            }
        }
        run_bm.into_bitmap()
    }

    fn execute_clade_eval_plan(
        &self,
        plan: crate::taxonomy::CladeEvalPlan,
        rank_bitset: &[u64],
    ) -> RoaringBitmap {
        match plan {
            crate::taxonomy::CladeEvalPlan::Empty => RoaringBitmap::new(),
            crate::taxonomy::CladeEvalPlan::SingleTaxon(rank_idx) => {
                self.bitmap_for_tax_rank(rank_idx).unwrap_or_default()
            }
            crate::taxonomy::CladeEvalPlan::SparseMultiUnion(ranks) => {
                use roaring::MultiOps;
                if ranks.len() >= 256 {
                    ranks
                        .par_chunks(64)
                        .filter_map(|chunk| {
                            let mut bms: Vec<RoaringBitmap> = chunk
                                .iter()
                                .filter_map(|&r| self.bitmap_for_tax_rank(r))
                                .collect();
                            match bms.len() {
                                0 => None,
                                1 => bms.pop(),
                                _ => Some(bms.union()),
                            }
                        })
                        .reduce(RoaringBitmap::new, |mut acc, bm| {
                            acc |= bm;
                            acc
                        })
                } else {
                    let mut bitmaps: Vec<RoaringBitmap> = ranks
                        .into_iter()
                        .filter_map(|r| self.bitmap_for_tax_rank(r))
                        .collect();
                    match bitmaps.len() {
                        0 => RoaringBitmap::new(),
                        1 => bitmaps.pop().unwrap_or_default(),
                        _ => bitmaps.union(),
                    }
                }
            }
            crate::taxonomy::CladeEvalPlan::DensePlanarScan(interval) => {
                if let Some(rank_range) =
                    self.tax_dir_rank_range(interval.start.get(), interval.end.get())
                {
                    return self.scan_clade_planar_range(rank_range);
                }
                let mut run_bm = crate::metadata::builder::MonotonicRunBitmap::new();
                if let Some(slice) = self.data.tax.seq_tax_u16.raw_bytes(&self.data.raw_bytes) {
                    for (seq_idx, chunk) in slice.as_chunks::<2>().0.iter().enumerate() {
                        let r1 = usize::from(u16::from_le_bytes(*chunk));
                        if r1 > 0 && (rank_bitset[r1 >> 6] & (1u64 << (r1 & 63))) != 0 {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "seq_idx < num_seqs <= u32::MAX"
                            )]
                            run_bm.push_monotonic(seq_idx as u32);
                        }
                    }
                } else if let Some(slice) =
                    self.data.tax.seq_tax_u32.raw_bytes(&self.data.raw_bytes)
                {
                    for (seq_idx, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                        let r1 = u32::from_le_bytes(*chunk) as usize;
                        if r1 > 0 && (rank_bitset[r1 >> 6] & (1u64 << (r1 & 63))) != 0 {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "seq_idx < num_seqs <= u32::MAX"
                            )]
                            run_bm.push_monotonic(seq_idx as u32);
                        }
                    }
                }
                run_bm.into_bitmap()
            }
        }
    }
}
