//! Taxon & Family Facet Bitmap Spooler (`pvault_storage::metadata::facet_builder`).

use crate::metadata::builder::{CsrStringSpool, ExternalRunBudget};
use crate::metadata::io::{
    write_byte_slice_u64_io, write_pod_slice_io, write_u32_io, write_u64_io,
};
use crate::metadata::merge::{
    ExternalKWayMerger, FamilySeqInterval, GeneSeqInterval, TaxSeqPair,
    compute_merge_run_buf_capacity,
};
use crate::metadata::{
    BitmapIndexEntryV2, FamilyMappingMode, META_FLAG_DFS_RANK_ORDERED_TAX,
    META_FLAG_TAX_SPECIES_LUT,
};
use crate::spool::BufTempFile;
use pvault_core::types::{EcNumber, FamilyId, GeneSymbol, TaxId};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const SPILL_ARENA_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

/// Bounded-RAM byte sink that buffers up to `4 MiB` in memory (`0` temp-file syscalls for small/medium
/// sections) and automatically spills to a transient `O_TMPFILE` [`BufTempFile`] if the payload exceeds `4 MiB`.
pub(crate) struct SpillByteSink {
    mem: Vec<u8>,
    spool: Option<BufTempFile>,
    spool_dir: Option<PathBuf>,
    total_bytes: u64,
}

impl SpillByteSink {
    #[inline]
    pub(crate) fn new(spool_dir: Option<&Path>, init_cap: usize) -> Self {
        Self {
            mem: Vec::with_capacity(init_cap.min(SPILL_ARENA_THRESHOLD_BYTES)),
            spool: None,
            spool_dir: spool_dir.map(Path::to_path_buf),
            total_bytes: 0,
        }
    }

    #[inline]
    pub(crate) const fn byte_len(&self) -> u64 {
        self.total_bytes
    }

    pub(crate) fn copy_raw_into<W: Write>(self, out: &mut W) -> std::io::Result<()> {
        if let Some(spool) = self.spool {
            let mut reader = spool.into_reader()?;
            std::io::copy(&mut reader, out)?;
            Ok(())
        } else {
            out.write_all(&self.mem)
        }
    }

    pub(crate) fn write_u64_prefixed_into<W: Write>(self, out: &mut W) -> std::io::Result<()> {
        if let Some(spool) = self.spool {
            let mut reader = spool.into_reader()?;
            write_u64_io(out, self.total_bytes)?;
            std::io::copy(&mut reader, out)?;
            Ok(())
        } else {
            write_byte_slice_u64_io(out, &self.mem)
        }
    }

    #[inline]
    pub(crate) fn write_two_slices(&mut self, a: &[u8], b: &[u8]) -> std::io::Result<()> {
        let total = a.len() + b.len();
        if self.spool.is_none() && self.mem.len() + total <= SPILL_ARENA_THRESHOLD_BYTES {
            self.total_bytes += total as u64;
            self.mem.extend_from_slice(a);
            self.mem.extend_from_slice(b);
            return Ok(());
        }
        self.write_all_slow(a)?;
        self.write_all_slow(b)
    }

    #[cold]
    #[inline(never)]
    fn write_all_slow(&mut self, buf: &[u8]) -> std::io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        self.total_bytes = self
            .total_bytes
            .checked_add(buf.len() as u64)
            .ok_or_else(|| std::io::Error::other("SpillByteSink byte length overflow"))?;
        if let Some(spool) = &mut self.spool {
            return spool.writer.write_all(buf);
        }
        if self.mem.len() + buf.len() <= SPILL_ARENA_THRESHOLD_BYTES || self.spool_dir.is_none() {
            self.mem.extend_from_slice(buf);
            return Ok(());
        }
        if let Some(dir) = &self.spool_dir {
            let mut spool = BufTempFile::create(dir)?;
            if !self.mem.is_empty() {
                spool.writer.write_all(&self.mem)?;
                self.mem = Vec::new();
            }
            spool.writer.write_all(buf)?;
            self.spool = Some(spool);
        }
        Ok(())
    }
}

impl Write for SpillByteSink {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.write_all(buf)?;
        Ok(buf.len())
    }

    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        if self.spool.is_none() && self.mem.len() + buf.len() <= SPILL_ARENA_THRESHOLD_BYTES {
            self.total_bytes += buf.len() as u64;
            self.mem.extend_from_slice(buf);
            return Ok(());
        }
        self.write_all_slow(buf)
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        if let Some(spool) = &mut self.spool {
            spool.writer.flush()
        } else {
            Ok(())
        }
    }
}

struct TaxRankLookup {
    dense_min: u32,
    dense_max: u32,
    dense_lut: Vec<u32>,
    sparse_sorted_ranks: Vec<(u32, u32)>,
}

impl TaxRankLookup {
    fn new(tax_keys: &[u32]) -> Self {
        let mut min_k = u32::MAX;
        let mut max_k = 0u32;
        let mut dense_count = 0usize;
        for &k in tax_keys {
            if k < 4_000_000 {
                min_k = min_k.min(k);
                max_k = max_k.max(k);
                dense_count += 1;
            }
        }
        if dense_count > 0 {
            let span = (max_k - min_k + 1) as usize;
            if span <= 65_536 || span <= dense_count.saturating_mul(16) {
                let mut dense_lut = vec![0u32; span];
                let mut sparse_sorted_ranks =
                    Vec::with_capacity(tax_keys.len().saturating_sub(dense_count));
                for (idx, &k) in tax_keys.iter().enumerate() {
                    let Ok(rank) = u32::try_from(idx + 1) else {
                        continue;
                    };
                    if k < 4_000_000 {
                        dense_lut[(k - min_k) as usize] = rank;
                    } else {
                        sparse_sorted_ranks.push((k, rank));
                    }
                }
                sparse_sorted_ranks.sort_unstable_by_key(|&(k, _)| k);
                return Self {
                    dense_min: min_k,
                    dense_max: max_k,
                    dense_lut,
                    sparse_sorted_ranks,
                };
            }
        }
        let mut sparse_sorted_ranks: Vec<(u32, u32)> = tax_keys
            .iter()
            .enumerate()
            .filter_map(|(idx, &k)| u32::try_from(idx + 1).ok().map(|r| (k, r)))
            .collect();
        sparse_sorted_ranks.sort_unstable_by_key(|&(k, _)| k);
        Self {
            dense_min: 1,
            dense_max: 0,
            dense_lut: Vec::new(),
            sparse_sorted_ranks,
        }
    }

    #[inline]
    fn rank_u32(&self, raw_tax: u32) -> u32 {
        if raw_tax == 0 {
            return 0;
        }
        if raw_tax >= self.dense_min && raw_tax <= self.dense_max {
            return self.dense_lut[(raw_tax - self.dense_min) as usize];
        }
        self.sparse_sorted_ranks
            .binary_search_by_key(&raw_tax, |&(k, _)| k)
            .map_or(0, |pos| self.sparse_sorted_ranks[pos].1)
    }

    #[inline]
    fn rank_u16(&self, raw_tax: u32) -> u16 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rank_u16 is only called when tax_keys.len() < u16::MAX"
        )]
        {
            self.rank_u32(raw_tax) as u16
        }
    }
}

/// External-merge builder for `seq_tax_u16`/`seq_tax_u32`, `tax_dir`, `family_dir`,
/// and the normalized `TaxId -> OrganismName` CSR dictionary.
pub struct FacetSpooler {
    tax_keys_bitmap: RoaringBitmap,
    last_inserted_tax: u32,
    leading_zero_tax_count: u64,
    pub(crate) tax_organisms: crate::metadata::accession::TaxOrganismMap,
    pub(crate) taxonomy_fallback: Option<std::sync::Arc<crate::taxonomy::TaxPvtaxView>>,
    raw_tax_mem: Vec<u32>,
    tax_seq_spool: Option<BufTempFile>,
    tax_pairs_buf: Vec<TaxSeqPair>,
    pub(crate) tax_runs: Vec<File>,
    family_intervals_buf: Vec<FamilySeqInterval>,
    pub(crate) family_runs: Vec<File>,
    gene_intervals_buf: Vec<GeneSeqInterval>,
    pub(crate) gene_runs: Vec<File>,
    ec_intervals_buf: Vec<GeneSeqInterval>,
    pub(crate) ec_runs: Vec<File>,
}

impl Default for FacetSpooler {
    fn default() -> Self {
        Self::new()
    }
}

impl FacetSpooler {
    #[must_use]
    pub fn new() -> Self {
        Self {
            tax_keys_bitmap: RoaringBitmap::new(),
            last_inserted_tax: 0,
            leading_zero_tax_count: 0,
            tax_organisms: crate::metadata::accession::TaxOrganismMap::default(),
            taxonomy_fallback: None,
            raw_tax_mem: Vec::new(),
            tax_seq_spool: None,
            tax_pairs_buf: Vec::new(),
            tax_runs: Vec::new(),
            family_intervals_buf: Vec::new(),
            family_runs: Vec::new(),
            gene_intervals_buf: Vec::new(),
            gene_runs: Vec::new(),
            ec_intervals_buf: Vec::new(),
            ec_runs: Vec::new(),
        }
    }

    pub fn push_sequence_facets(
        &mut self,
        seq_id_u32: u32,
        tax_id: Option<TaxId>,
        family_id: Option<FamilyId>,
        gene_symbol: Option<GeneSymbol>,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
    ) -> anyhow::Result<()> {
        self.push_sequence_tax_and_gene_facets(
            seq_id_u32,
            tax_id,
            gene_symbol,
            spool_dir,
            run_budget,
        )?;
        self.push_family_interval(family_id, seq_id_u32, 1, spool_dir, run_budget)
    }

    #[inline]
    pub fn push_sequence_ec_facet(
        &mut self,
        seq_id_u32: u32,
        ec: Option<EcNumber>,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
    ) -> anyhow::Result<()> {
        if let Some(ec_num) = ec {
            let mut ec_bytes = [0u8; 16];
            let eb = ec_num.as_bytes();
            ec_bytes[..eb.len()].copy_from_slice(eb);
            if let Some(last) = self.ec_intervals_buf.last_mut()
                && last.gene_bytes == ec_bytes
                && last.end == seq_id_u32
            {
                last.end = seq_id_u32 + 1;
            } else {
                self.ec_intervals_buf.push(GeneSeqInterval {
                    gene_bytes: ec_bytes,
                    start: seq_id_u32,
                    end: seq_id_u32 + 1,
                });
                if spool_dir.is_some()
                    && self.ec_intervals_buf.len() >= run_budget.tax_run_pairs.get() as usize
                {
                    flush_gene_run_buf(
                        &mut self.ec_intervals_buf,
                        &mut self.ec_runs,
                        spool_dir,
                        run_budget,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn push_sequence_tax_and_gene_facets(
        &mut self,
        seq_id_u32: u32,
        tax_id: Option<TaxId>,
        gene_symbol: Option<GeneSymbol>,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
    ) -> anyhow::Result<()> {
        let raw_tax = tax_id.map_or(0, TaxId::get);
        self.push_raw_tax(raw_tax, spool_dir)?;
        if raw_tax != 0 {
            if raw_tax != self.last_inserted_tax {
                self.tax_keys_bitmap.insert(raw_tax);
                self.last_inserted_tax = raw_tax;
            }
            self.tax_pairs_buf.push(TaxSeqPair {
                tax_id: raw_tax,
                seq_id: seq_id_u32,
            });
            if spool_dir.is_some()
                && self.tax_pairs_buf.len() >= run_budget.tax_run_pairs.get() as usize
            {
                self.flush_tax_run(spool_dir, run_budget)?;
            }
        }

        if let Some(sym) = gene_symbol {
            let mut gene_bytes = [0u8; 16];
            let sb = sym.as_bytes();
            gene_bytes[..sb.len()].copy_from_slice(sb);
            if let Some(last) = self.gene_intervals_buf.last_mut()
                && last.gene_bytes == gene_bytes
                && last.end == seq_id_u32
            {
                last.end = seq_id_u32 + 1;
            } else {
                self.gene_intervals_buf.push(GeneSeqInterval {
                    gene_bytes,
                    start: seq_id_u32,
                    end: seq_id_u32 + 1,
                });
                if spool_dir.is_some()
                    && self.gene_intervals_buf.len() >= run_budget.tax_run_pairs.get() as usize
                {
                    self.flush_gene_run(spool_dir, run_budget)?;
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn push_family_interval(
        &mut self,
        family_id: Option<FamilyId>,
        start_seq_id: u32,
        count: u32,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
    ) -> anyhow::Result<()> {
        let Some(fam) = family_id else {
            return Ok(());
        };
        if count == 0 {
            return Ok(());
        }
        let fid = fam.get();
        let end_seq_id = start_seq_id.saturating_add(count);
        if let Some(last) = self.family_intervals_buf.last_mut()
            && last.family_id == fid
            && last.end == start_seq_id
        {
            last.end = end_seq_id;
        } else {
            self.family_intervals_buf.push(FamilySeqInterval {
                family_id: fid,
                start: start_seq_id,
                end: end_seq_id,
            });
            if spool_dir.is_some()
                && self.family_intervals_buf.len() >= run_budget.tax_run_pairs.get() as usize
            {
                self.flush_family_run(spool_dir, run_budget)?;
            }
        }
        Ok(())
    }

    fn push_raw_tax(&mut self, raw_tax: u32, spool_dir: Option<&Path>) -> std::io::Result<()> {
        if raw_tax == 0 && self.raw_tax_mem.is_empty() && self.tax_seq_spool.is_none() {
            self.leading_zero_tax_count = self.leading_zero_tax_count.saturating_add(1);
            return Ok(());
        }
        if self.leading_zero_tax_count > 0 {
            let zeros = self.leading_zero_tax_count;
            self.leading_zero_tax_count = 0;
            if let Some(dir) = spool_dir
                && zeros.saturating_add(1) >= 65_536
            {
                if self.tax_seq_spool.is_none() {
                    self.tax_seq_spool = Some(BufTempFile::create(dir)?);
                }
                if let Some(spool) = &mut self.tax_seq_spool {
                    const ZERO_CHUNK: [u8; 8192] = [0u8; 8192];
                    let mut rem_bytes = zeros.saturating_mul(4);
                    while rem_bytes > 0 {
                        let step = usize::try_from(rem_bytes.min(ZERO_CHUNK.len() as u64))
                            .unwrap_or(ZERO_CHUNK.len());
                        spool.writer.write_all(&ZERO_CHUNK[..step])?;
                        rem_bytes -= step as u64;
                    }
                }
            } else {
                let zero_len = usize::try_from(zeros)
                    .map_err(|_| std::io::Error::other("leading_zero_tax_count overflow"))?;
                self.raw_tax_mem.resize(zero_len, 0u32);
            }
        }
        self.raw_tax_mem.push(raw_tax);
        if let Some(dir) = spool_dir
            && self.raw_tax_mem.len() >= 65_536
        {
            self.flush_raw_tax_mem_to_spool(dir)?;
        }
        Ok(())
    }

    fn flush_raw_tax_mem_to_spool(&mut self, dir: &Path) -> std::io::Result<()> {
        if self.raw_tax_mem.is_empty() {
            return Ok(());
        }
        if self.tax_seq_spool.is_none() {
            self.tax_seq_spool = Some(BufTempFile::create(dir)?);
        }
        if let Some(spool) = &mut self.tax_seq_spool {
            spool
                .writer
                .write_all(bytemuck::cast_slice(&self.raw_tax_mem))?;
            self.raw_tax_mem.clear();
        }
        Ok(())
    }

    fn flush_tax_run(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
    ) -> anyhow::Result<()> {
        flush_tax_run_buf(
            &mut self.tax_pairs_buf,
            &mut self.tax_runs,
            spool_dir,
            run_budget,
        )
    }

    fn flush_family_run(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
    ) -> anyhow::Result<()> {
        flush_family_run_buf(
            &mut self.family_intervals_buf,
            &mut self.family_runs,
            spool_dir,
            run_budget,
        )
    }

    fn flush_gene_run(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
    ) -> anyhow::Result<()> {
        flush_gene_run_buf(
            &mut self.gene_intervals_buf,
            &mut self.gene_runs,
            spool_dir,
            run_budget,
        )
    }

    fn take_ordered_tax_keys_and_flags(&mut self) -> (Vec<u32>, u16) {
        let mut tax_keys: Vec<u32> = std::mem::take(&mut self.tax_keys_bitmap).iter().collect();
        if let Some(ref pvtax) = self.taxonomy_fallback
            && !tax_keys.is_empty()
        {
            tax_keys.sort_unstable_by_key(|&k| (pvtax.dfs_rank_by_raw(k).unwrap_or(u32::MAX), k));
            return (
                tax_keys,
                META_FLAG_DFS_RANK_ORDERED_TAX | META_FLAG_TAX_SPECIES_LUT,
            );
        }
        (tax_keys, 0)
    }

    /// Splits `self` into disjoint mutable borrows for parallel Section 4 sub-section finalization.
    pub(crate) fn split_for_parallel_finalize(
        &mut self,
    ) -> (
        Vec<u32>,
        u16,
        SeqTaxFinalizer<'_>,
        TaxFamilyBitmapFinalizer<'_>,
        GeneIndexFinalizer<'_>,
        GeneIndexFinalizer<'_>,
    ) {
        let (tax_keys, meta_flags) = self.take_ordered_tax_keys_and_flags();
        let seq_tax = SeqTaxFinalizer {
            raw_tax_mem: &mut self.raw_tax_mem,
            tax_seq_spool: &mut self.tax_seq_spool,
        };
        let tax_fam = TaxFamilyBitmapFinalizer {
            meta_flags,
            tax_organisms: &mut self.tax_organisms,
            taxonomy_fallback: &self.taxonomy_fallback,
            tax_pairs_buf: &mut self.tax_pairs_buf,
            tax_runs: &mut self.tax_runs,
            family_intervals_buf: &mut self.family_intervals_buf,
            family_runs: &mut self.family_runs,
        };
        let gene_idx = GeneIndexFinalizer {
            gene_intervals_buf: &mut self.gene_intervals_buf,
            gene_runs: &mut self.gene_runs,
        };
        let ec_idx = GeneIndexFinalizer {
            gene_intervals_buf: &mut self.ec_intervals_buf,
            gene_runs: &mut self.ec_runs,
        };
        (tax_keys, meta_flags, seq_tax, tax_fam, gene_idx, ec_idx)
    }

    pub fn write_seq_tax_section<W: Write>(
        &mut self,
        num_seqs: u32,
        out: &mut W,
    ) -> anyhow::Result<Vec<u32>> {
        let (tax_keys, _) = self.take_ordered_tax_keys_and_flags();
        let mut finalizer = SeqTaxFinalizer {
            raw_tax_mem: &mut self.raw_tax_mem,
            tax_seq_spool: &mut self.tax_seq_spool,
        };
        finalizer.write_into(num_seqs, &tax_keys, out)?;
        Ok(tax_keys)
    }

    pub fn write_bitmap_and_tax_org_sections<W: Write>(
        &mut self,
        tax_keys: &[u32],
        family_mapping_mode: FamilyMappingMode,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        out: &mut W,
    ) -> anyhow::Result<()> {
        let meta_flags = if self.taxonomy_fallback.is_some() && !tax_keys.is_empty() {
            META_FLAG_DFS_RANK_ORDERED_TAX | META_FLAG_TAX_SPECIES_LUT
        } else {
            0
        };
        let mut finalizer = TaxFamilyBitmapFinalizer {
            meta_flags,
            tax_organisms: &mut self.tax_organisms,
            taxonomy_fallback: &self.taxonomy_fallback,
            tax_pairs_buf: &mut self.tax_pairs_buf,
            tax_runs: &mut self.tax_runs,
            family_intervals_buf: &mut self.family_intervals_buf,
            family_runs: &mut self.family_runs,
        };
        finalizer.write_into(tax_keys, family_mapping_mode, spool_dir, run_budget, out)
    }

    /// Hard safety ceiling on distinct gene symbols in Section 4 (`GeneIndex`, `Plan §3 Failure Domain 3`).
    pub const MAX_INTERNED_GENES: usize = 262_144;

    pub fn write_gene_index_section<W: Write>(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        out: &mut W,
    ) -> anyhow::Result<()> {
        let mut finalizer = GeneIndexFinalizer {
            gene_intervals_buf: &mut self.gene_intervals_buf,
            gene_runs: &mut self.gene_runs,
        };
        finalizer.write_into(spool_dir, run_budget, out)
    }
}

fn flush_tax_run_buf(
    tax_pairs_buf: &mut Vec<TaxSeqPair>,
    tax_runs: &mut Vec<File>,
    spool_dir: Option<&Path>,
    run_budget: ExternalRunBudget,
) -> anyhow::Result<()> {
    if tax_pairs_buf.is_empty() {
        return Ok(());
    }
    let Some(dir) = spool_dir else {
        return Ok(());
    };
    pvault_core::sort::stable_radix_sort_by_u32_key(tax_pairs_buf, |p| p.tax_id);
    let mut run_file = BufTempFile::create(dir)?;
    run_file
        .writer
        .write_all(bytemuck::cast_slice(tax_pairs_buf))?;
    tax_runs.push(run_file.into_file()?);
    tax_pairs_buf.clear();

    let cap = usize::from(run_budget.max_open_runs_per_kind.get()).max(2);
    if tax_runs.len() >= cap {
        ExternalKWayMerger::<TaxSeqPair>::compact_runs_in_place(tax_runs, dir, |_, _| false)?;
    }
    Ok(())
}

fn flush_family_run_buf(
    family_intervals_buf: &mut Vec<FamilySeqInterval>,
    family_runs: &mut Vec<File>,
    spool_dir: Option<&Path>,
    run_budget: ExternalRunBudget,
) -> anyhow::Result<()> {
    if family_intervals_buf.is_empty() {
        return Ok(());
    }
    let Some(dir) = spool_dir else {
        return Ok(());
    };
    pvault_core::sort::stable_radix_sort_by_u32_key(family_intervals_buf, |i| i.family_id);
    let mut run_file = BufTempFile::create(dir)?;
    run_file
        .writer
        .write_all(bytemuck::cast_slice(family_intervals_buf))?;
    family_runs.push(run_file.into_file()?);
    family_intervals_buf.clear();

    let cap = usize::from(run_budget.max_open_runs_per_kind.get()).max(2);
    if family_runs.len() >= cap {
        ExternalKWayMerger::<FamilySeqInterval>::compact_runs_in_place(
            family_runs,
            dir,
            |cur, next| {
                if cur.family_id == next.family_id && cur.end >= next.start {
                    cur.end = cur.end.max(next.end);
                    true
                } else {
                    false
                }
            },
        )?;
    }
    Ok(())
}

fn flush_gene_run_buf(
    gene_intervals_buf: &mut Vec<GeneSeqInterval>,
    gene_runs: &mut Vec<File>,
    spool_dir: Option<&Path>,
    run_budget: ExternalRunBudget,
) -> anyhow::Result<()> {
    if gene_intervals_buf.is_empty() {
        return Ok(());
    }
    let Some(dir) = spool_dir else {
        return Ok(());
    };
    if gene_intervals_buf.len() >= 16_384 && rayon::current_num_threads() > 1 {
        gene_intervals_buf.par_sort_unstable();
    } else {
        GeneSeqInterval::sort_arrival_buffer(gene_intervals_buf);
    }
    let mut run_file = BufTempFile::create(dir)?;
    run_file
        .writer
        .write_all(bytemuck::cast_slice(gene_intervals_buf))?;
    gene_runs.push(run_file.into_file()?);
    gene_intervals_buf.clear();

    let cap = usize::from(run_budget.max_open_runs_per_kind.get()).max(2);
    if gene_runs.len() >= cap {
        ExternalKWayMerger::<GeneSeqInterval>::compact_runs_in_place(
            gene_runs,
            dir,
            |cur, next| {
                if cur.gene_bytes == next.gene_bytes && cur.end >= next.start {
                    cur.end = cur.end.max(next.end);
                    true
                } else {
                    false
                }
            },
        )?;
    }
    Ok(())
}

pub(crate) struct SeqTaxFinalizer<'a> {
    raw_tax_mem: &'a mut Vec<u32>,
    tax_seq_spool: &'a mut Option<BufTempFile>,
}

impl SeqTaxFinalizer<'_> {
    pub(crate) fn write_into<W: Write>(
        &mut self,
        num_seqs: u32,
        tax_keys: &[u32],
        out: &mut W,
    ) -> anyhow::Result<()> {
        // INV-META-ELIDE-EMPTY-TAX: When zero taxonomy annotations exist across the vault
        // (e.g., colabfold_envdb), elide both seq_tax_u16 and seq_tax_u32 payloads completely.
        if tax_keys.is_empty() {
            *self.tax_seq_spool = None;
            self.raw_tax_mem.clear();
            write_u32_io(out, 0)?;
            write_u32_io(out, 0)?;
            return Ok(());
        }

        let use_u16_tax = tax_keys.len() < usize::from(u16::MAX);
        let lut = TaxRankLookup::new(tax_keys);

        if let Some(mut spool) = self.tax_seq_spool.take() {
            if !self.raw_tax_mem.is_empty() {
                spool
                    .writer
                    .write_all(bytemuck::cast_slice(self.raw_tax_mem))?;
                self.raw_tax_mem.clear();
            }
            let mut reader = spool.into_reader()?;
            if use_u16_tax {
                write_u32_io(out, num_seqs)?;
                let mut raw_buf = vec![0u32; 65_536];
                let mut u16_buf = Vec::with_capacity(65_536);
                let mut remaining = num_seqs as usize;
                while remaining > 0 {
                    let chunk = remaining.min(raw_buf.len());
                    reader.read_exact(bytemuck::cast_slice_mut(&mut raw_buf[..chunk]))?;
                    u16_buf.clear();
                    u16_buf.extend(raw_buf[..chunk].iter().map(|&t| lut.rank_u16(t)));
                    out.write_all(bytemuck::cast_slice(&u16_buf))?;
                    remaining -= chunk;
                }
                write_u32_io(out, 0)?;
            } else {
                write_u32_io(out, 0)?;
                write_u32_io(out, num_seqs)?;
                let mut raw_buf = vec![0u32; 65_536];
                let mut u32_buf = Vec::with_capacity(65_536);
                let mut remaining = num_seqs as usize;
                while remaining > 0 {
                    let chunk = remaining.min(raw_buf.len());
                    reader.read_exact(bytemuck::cast_slice_mut(&mut raw_buf[..chunk]))?;
                    u32_buf.clear();
                    u32_buf.extend(raw_buf[..chunk].iter().map(|&t| lut.rank_u32(t)));
                    out.write_all(bytemuck::cast_slice(&u32_buf))?;
                    remaining -= chunk;
                }
            }
        } else {
            let raw_tax = std::mem::take(self.raw_tax_mem);
            if use_u16_tax {
                write_u32_io(out, u32::try_from(raw_tax.len())?)?;
                let u16_vec: Vec<u16> =
                    if raw_tax.len() >= 16_384 && rayon::current_num_threads() > 1 {
                        raw_tax.par_iter().map(|&t| lut.rank_u16(t)).collect()
                    } else {
                        raw_tax.iter().map(|&t| lut.rank_u16(t)).collect()
                    };
                out.write_all(bytemuck::cast_slice(&u16_vec))?;
                write_u32_io(out, 0)?;
            } else {
                write_u32_io(out, 0)?;
                let u32_vec: Vec<u32> =
                    if raw_tax.len() >= 16_384 && rayon::current_num_threads() > 1 {
                        raw_tax.par_iter().map(|&t| lut.rank_u32(t)).collect()
                    } else {
                        raw_tax.iter().map(|&t| lut.rank_u32(t)).collect()
                    };
                write_pod_slice_io(out, &u32_vec)?;
            }
        }
        Ok(())
    }
}

pub(crate) struct TaxFamilyBitmapFinalizer<'a> {
    meta_flags: u16,
    tax_organisms: &'a mut crate::metadata::accession::TaxOrganismMap,
    taxonomy_fallback: &'a Option<std::sync::Arc<crate::taxonomy::TaxPvtaxView>>,
    tax_pairs_buf: &'a mut Vec<TaxSeqPair>,
    tax_runs: &'a mut Vec<File>,
    family_intervals_buf: &'a mut Vec<FamilySeqInterval>,
    family_runs: &'a mut Vec<File>,
}

struct SortedRoaringEmitter {
    u16_vals: Vec<u16>,
    single_hi16: Option<u16>,
    spilled_to_bm: bool,
    fallback_bm: RoaringBitmap,
}

impl SortedRoaringEmitter {
    fn new() -> Self {
        Self {
            u16_vals: Vec::with_capacity(4096),
            single_hi16: None,
            spilled_to_bm: false,
            fallback_bm: RoaringBitmap::new(),
        }
    }

    #[cold]
    #[inline(never)]
    fn spill_to_fallback_bm(&mut self) {
        if self.spilled_to_bm {
            return;
        }
        self.spilled_to_bm = true;
        self.fallback_bm.clear();
        if let Some(hi) = self.single_hi16.take() {
            let prefix = u32::from(hi) << 16;
            for &lo in &self.u16_vals {
                let _ = self.fallback_bm.try_push(prefix | u32::from(lo));
            }
            self.u16_vals.clear();
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "hi and lo decompose a u32 into its high and low 16-bit halves"
    )]
    fn push_monotonic(&mut self, seq_id: u32) {
        if !self.spilled_to_bm {
            let hi = (seq_id >> 16) as u16;
            let lo = seq_id as u16;
            match self.single_hi16 {
                None => {
                    self.single_hi16 = Some(hi);
                    self.u16_vals.push(lo);
                    return;
                }
                Some(prev_hi) if prev_hi == hi && self.u16_vals.len() < 4096 => {
                    if self.u16_vals.last().copied() < Some(lo) {
                        self.u16_vals.push(lo);
                        return;
                    } else if self.u16_vals.last() == Some(&lo) {
                        return;
                    }
                }
                _ => {}
            }
            self.spill_to_fallback_bm();
        }
        if self.fallback_bm.try_push(seq_id).is_err() {
            self.fallback_bm.insert(seq_id);
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "hi and lo decompose u32 interval bounds into 16-bit container coordinates"
    )]
    fn insert_monotonic_interval(&mut self, start: u32, end: u32) {
        if end <= start {
            return;
        }
        if end == start + 1 {
            self.push_monotonic(start);
            return;
        }
        let span = (end - start) as usize;
        if !self.spilled_to_bm && span <= 4096 {
            let hi_start = (start >> 16) as u16;
            let hi_last = ((end - 1) >> 16) as u16;
            if hi_start == hi_last
                && self.u16_vals.len() + span <= 4096
                && self.single_hi16.is_none_or(|h| h == hi_start)
                && self
                    .u16_vals
                    .last()
                    .is_none_or(|&last| last < (start as u16))
            {
                self.single_hi16 = Some(hi_start);
                self.u16_vals.extend((start as u16)..=((end - 1) as u16));
                return;
            }
        }
        self.spill_to_fallback_bm();
        self.fallback_bm.insert_range(start..end);
    }

    #[inline]
    fn serialize_and_clear(&mut self, sink: &mut SpillByteSink) -> anyhow::Result<u32> {
        if !self.spilled_to_bm
            && let Some(hi16) = self.single_hi16.take()
            && !self.u16_vals.is_empty()
        {
            #[cfg(target_endian = "little")]
            {
                let k = self.u16_vals.len();
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "single-container fast path guarantees 1 <= k <= 4096"
                )]
                let card_m1 = (k - 1) as u16;
                let mut hdr = [0u8; 16];
                hdr[0..4].copy_from_slice(&12346u32.to_le_bytes());
                hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
                hdr[8..10].copy_from_slice(&hi16.to_le_bytes());
                hdr[10..12].copy_from_slice(&card_m1.to_le_bytes());
                hdr[12..16].copy_from_slice(&16u32.to_le_bytes());
                sink.write_two_slices(&hdr, bytemuck::cast_slice(&self.u16_vals))?;
                self.u16_vals.clear();
                return Ok(u32::try_from(16 + k * 2)?);
            }
            #[cfg(not(target_endian = "little"))]
            {
                self.single_hi16 = Some(hi16);
                self.spill_to_fallback_bm();
            }
        }
        let start = sink.byte_len();
        self.fallback_bm.serialize_into(&mut *sink)?;
        let byte_len = u32::try_from(sink.byte_len() - start)?;
        self.clear();
        Ok(byte_len)
    }

    #[inline]
    fn clear(&mut self) {
        self.u16_vals.clear();
        self.single_hi16 = None;
        if self.spilled_to_bm {
            self.fallback_bm.clear();
            self.spilled_to_bm = false;
        }
    }
}

impl TaxFamilyBitmapFinalizer<'_> {
    fn emit_tax_bitmaps<F>(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        mut emit: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(u32, &mut SortedRoaringEmitter) -> anyhow::Result<()>,
    {
        let mut emitter = SortedRoaringEmitter::new();
        if self.tax_runs.is_empty() {
            let mut pairs = std::mem::take(self.tax_pairs_buf);
            pvault_core::sort::stable_radix_sort_by_u32_key(&mut pairs, |p| p.tax_id);
            let mut cur_tax = None;
            for pair in pairs {
                if cur_tax != Some(pair.tax_id) {
                    if let Some(prev_key) = cur_tax {
                        emit(prev_key, &mut emitter)?;
                    }
                    cur_tax = Some(pair.tax_id);
                }
                emitter.push_monotonic(pair.seq_id);
            }
            if let Some(last_key) = cur_tax {
                emit(last_key, &mut emitter)?;
            }
        } else {
            if !self.tax_pairs_buf.is_empty() {
                flush_tax_run_buf(self.tax_pairs_buf, self.tax_runs, spool_dir, run_budget)?;
            }
            *self.tax_pairs_buf = Vec::new();
            let run_files = std::mem::take(self.tax_runs);
            let buf_cap = compute_merge_run_buf_capacity(run_files.len());
            let mut cur_tax = None;
            ExternalKWayMerger::<TaxSeqPair>::merge_runs(run_files, buf_cap, |pair| {
                if cur_tax != Some(pair.tax_id) {
                    if let Some(prev_key) = cur_tax {
                        emit(prev_key, &mut emitter)?;
                    }
                    cur_tax = Some(pair.tax_id);
                }
                emitter.push_monotonic(pair.seq_id);
                Ok(())
            })?;
            if let Some(last_key) = cur_tax {
                emit(last_key, &mut emitter)?;
            }
        }
        Ok(())
    }

    fn emit_family_bitmaps<F>(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        mut emit: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(u32, &mut SortedRoaringEmitter) -> anyhow::Result<()>,
    {
        let mut emitter = SortedRoaringEmitter::new();
        if self.family_runs.is_empty() {
            let mut intervals = std::mem::take(self.family_intervals_buf);
            pvault_core::sort::stable_radix_sort_by_u32_key(&mut intervals, |i| i.family_id);
            let mut cur_fam = None;
            for item in intervals {
                if cur_fam != Some(item.family_id) {
                    if let Some(prev_key) = cur_fam {
                        emit(prev_key, &mut emitter)?;
                    }
                    cur_fam = Some(item.family_id);
                }
                emitter.insert_monotonic_interval(item.start, item.end);
            }
            if let Some(last_key) = cur_fam {
                emit(last_key, &mut emitter)?;
            }
        } else {
            if !self.family_intervals_buf.is_empty() {
                flush_family_run_buf(
                    self.family_intervals_buf,
                    self.family_runs,
                    spool_dir,
                    run_budget,
                )?;
            }
            *self.family_intervals_buf = Vec::new();
            let run_files = std::mem::take(self.family_runs);
            let buf_cap = compute_merge_run_buf_capacity(run_files.len());
            let mut cur_fam = None;
            ExternalKWayMerger::<FamilySeqInterval>::merge_runs(run_files, buf_cap, |item| {
                if cur_fam != Some(item.family_id) {
                    if let Some(prev_key) = cur_fam {
                        emit(prev_key, &mut emitter)?;
                    }
                    cur_fam = Some(item.family_id);
                }
                emitter.insert_monotonic_interval(item.start, item.end);
                Ok(())
            })?;
            if let Some(last_key) = cur_fam {
                emit(last_key, &mut emitter)?;
            }
        }
        Ok(())
    }

    pub(crate) fn write_into<W: Write>(
        &mut self,
        tax_keys: &[u32],
        family_mapping_mode: FamilyMappingMode,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        out: &mut W,
    ) -> anyhow::Result<()> {
        let mut tax_dir = Vec::with_capacity(tax_keys.len());
        let mut family_dir = Vec::new();
        let mut bitmap_arena = SpillByteSink::new(spool_dir, tax_keys.len() * 32);

        {
            let mut emit_bitmap = |key_id: u32,
                                   emitter: &mut SortedRoaringEmitter,
                                   dir_vec: &mut Vec<BitmapIndexEntryV2>|
             -> anyhow::Result<()> {
                let offset = bitmap_arena.byte_len();
                let byte_len = emitter.serialize_and_clear(&mut bitmap_arena)?;
                dir_vec.push(BitmapIndexEntryV2 {
                    offset,
                    key_id,
                    byte_len,
                });
                Ok(())
            };

            self.emit_tax_bitmaps(spool_dir, run_budget, |key_id, emitter| {
                emit_bitmap(key_id, emitter, &mut tax_dir)
            })?;

            if (self.meta_flags & META_FLAG_DFS_RANK_ORDERED_TAX) != 0 && tax_dir.len() > 1 {
                // `emit_tax_bitmaps` emits `tax_dir` in ascending `key_id` order; permute `tax_dir`
                // to align 1:1 with `tax_keys` (`(dfs_rank(key_id), key_id)` order).
                let mut ordered_tax_dir = Vec::with_capacity(tax_keys.len());
                for &raw_key in tax_keys {
                    if let Ok(pos) = tax_dir.binary_search_by_key(&raw_key, |e| e.key_id) {
                        ordered_tax_dir.push(tax_dir[pos]);
                    }
                }
                tax_dir = ordered_tax_dir;
            }

            if family_mapping_mode == FamilyMappingMode::GeneralDisjointBitmaps {
                self.emit_family_bitmaps(spool_dir, run_budget, |fam_id, emitter| {
                    emit_bitmap(fam_id, emitter, &mut family_dir)
                })?;
            } else {
                *self.family_intervals_buf = Vec::new();
                *self.family_runs = Vec::new();
            }
        }

        write_pod_slice_io(out, &tax_dir)?;
        drop(tax_dir);
        write_pod_slice_io(out, &family_dir)?;
        drop(family_dir);
        bitmap_arena.write_u64_prefixed_into(out)?;

        // Write `tax_organism_names` CSR dictionary aligned 1:1 with `tax_dir` (`tax_keys`)
        let mut tax_org_spool = CsrStringSpool::new();
        for &raw_tax in tax_keys {
            let org_name = self
                .tax_organisms
                .get(&raw_tax)
                .map(String::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    self.taxonomy_fallback.as_ref().and_then(|pvtax| {
                        TaxId::new(raw_tax).and_then(|id| pvtax.scientific_name(id))
                    })
                })
                .unwrap_or("");
            tax_org_spool.push(org_name, spool_dir)?;
        }
        self.tax_organisms.clear();
        tax_org_spool.write_v2_csr_into(out)?;

        // RM-103 (`INV-MULTIMER-SPECIES-LUT`): Persist `tax_rank_to_species_id: [u32; U]` when flagged.
        if (self.meta_flags & META_FLAG_TAX_SPECIES_LUT) != 0 {
            let species_lut: Vec<u32> = match self.taxonomy_fallback.as_ref() {
                Some(pvtax) => tax_keys
                    .iter()
                    .map(|&raw_tax| pvtax.normalize_raw_to_species_or_self(raw_tax))
                    .collect(),
                None => tax_keys.to_vec(),
            };
            write_pod_slice_io(out, &species_lut)?;
        }

        // RM-101 (`INV-PVTAX-DFS-RANK-JOIN`): Persist `tax_dir_dfs_ranks: [u32; U]` when flagged.
        if (self.meta_flags & META_FLAG_DFS_RANK_ORDERED_TAX) != 0 {
            let dfs_ranks: Vec<u32> = match self.taxonomy_fallback.as_ref() {
                Some(pvtax) => tax_keys
                    .iter()
                    .map(|&raw_tax| pvtax.dfs_rank_by_raw(raw_tax).unwrap_or(u32::MAX))
                    .collect(),
                None => vec![u32::MAX; tax_keys.len()],
            };
            write_pod_slice_io(out, &dfs_ranks)?;
        }

        Ok(())
    }
}

pub(crate) struct GeneIndexFinalizer<'a> {
    gene_intervals_buf: &'a mut Vec<GeneSeqInterval>,
    gene_runs: &'a mut Vec<File>,
}

impl GeneIndexFinalizer<'_> {
    fn emit_gene_bitmaps<F>(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        mut emit: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut([u8; 16], &mut SortedRoaringEmitter) -> anyhow::Result<()>,
    {
        let mut emitter = SortedRoaringEmitter::new();
        if self.gene_runs.is_empty() {
            let mut intervals = std::mem::take(self.gene_intervals_buf);
            if intervals.len() >= 16_384 && rayon::current_num_threads() > 1 {
                intervals.par_sort_unstable();
            } else {
                GeneSeqInterval::sort_arrival_buffer(&mut intervals);
            }
            let mut cur_gene: Option<[u8; 16]> = None;
            for item in intervals {
                if cur_gene != Some(item.gene_bytes) {
                    if let Some(prev_key) = cur_gene {
                        emit(prev_key, &mut emitter)?;
                    }
                    cur_gene = Some(item.gene_bytes);
                }
                emitter.insert_monotonic_interval(item.start, item.end);
            }
            if let Some(last_key) = cur_gene {
                emit(last_key, &mut emitter)?;
            }
        } else {
            if !self.gene_intervals_buf.is_empty() {
                flush_gene_run_buf(
                    self.gene_intervals_buf,
                    self.gene_runs,
                    spool_dir,
                    run_budget,
                )?;
            }
            *self.gene_intervals_buf = Vec::new();
            let run_files = std::mem::take(self.gene_runs);
            let buf_cap = compute_merge_run_buf_capacity(run_files.len());
            let mut cur_gene: Option<[u8; 16]> = None;
            ExternalKWayMerger::<GeneSeqInterval>::merge_runs(run_files, buf_cap, |item| {
                if cur_gene != Some(item.gene_bytes) {
                    if let Some(prev_key) = cur_gene {
                        emit(prev_key, &mut emitter)?;
                    }
                    cur_gene = Some(item.gene_bytes);
                }
                emitter.insert_monotonic_interval(item.start, item.end);
                Ok(())
            })?;
            if let Some(last_key) = cur_gene {
                emit(last_key, &mut emitter)?;
            }
        }
        Ok(())
    }

    pub(crate) fn write_into<W: Write>(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        out: &mut W,
    ) -> anyhow::Result<()> {
        let mut gene_names = CsrStringSpool::new();
        let mut gene_bitmap_offsets = vec![0u64];
        let mut gene_bitmap_arena = SpillByteSink::new(spool_dir, 4096);

        self.emit_gene_bitmaps(spool_dir, run_budget, |gene_bytes, emitter| {
            if gene_bitmap_offsets.len() > FacetSpooler::MAX_INTERNED_GENES {
                emitter.clear();
                return Ok(());
            }
            let len = gene_bytes
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(gene_bytes.len());
            let gene_str = core::str::from_utf8(&gene_bytes[..len]).unwrap_or("");
            let _ = gene_names.push(gene_str, spool_dir)?;
            let _ = emitter.serialize_and_clear(&mut gene_bitmap_arena)?;
            gene_bitmap_offsets.push(gene_bitmap_arena.byte_len());
            Ok(())
        })?;

        gene_names.write_v2_csr_into(out)?;
        write_pod_slice_io(out, &gene_bitmap_offsets)?;
        drop(gene_bitmap_offsets);
        gene_bitmap_arena.write_u64_prefixed_into(out)?;
        Ok(())
    }
}
