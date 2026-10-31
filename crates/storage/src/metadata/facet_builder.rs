//! Taxon & Family Facet Bitmap Spooler (`pvault_storage::metadata::facet_builder`).

use crate::metadata::builder::{CsrStringSpool, ExternalRunBudget, MonotonicRunBitmap};
use crate::metadata::io::{
    write_byte_slice_u64_io, write_pod_slice_io, write_u32_io, write_u64_io,
};
use crate::metadata::merge::{ExternalKWayMerger, FamilySeqInterval, GeneSeqInterval, TaxSeqPair};
use crate::metadata::{BitmapIndexEntryV2, FamilyMappingMode};
use crate::spool::BufTempFile;
use pvault_core::types::{FamilyId, GeneSymbol, TaxId};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

/// External-merge builder for `seq_tax_u16`/`seq_tax_u32`, `tax_dir`, `family_dir`,
/// and the normalized `TaxId -> OrganismName` CSR dictionary.
pub struct FacetSpooler {
    tax_keys_bitmap: RoaringBitmap,
    last_inserted_tax: u32,
    pub(crate) tax_organisms: HashMap<u32, String>,
    pub(crate) taxonomy_fallback: Option<std::sync::Arc<crate::taxonomy::TaxPvtaxView>>,
    raw_tax_mem: Vec<u32>,
    tax_seq_spool: Option<BufTempFile>,
    tax_pairs_buf: Vec<TaxSeqPair>,
    pub(crate) tax_runs: Vec<File>,
    family_intervals_buf: Vec<FamilySeqInterval>,
    pub(crate) family_runs: Vec<File>,
    gene_intervals_buf: Vec<GeneSeqInterval>,
    pub(crate) gene_runs: Vec<File>,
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
            tax_organisms: HashMap::new(),
            taxonomy_fallback: None,
            raw_tax_mem: Vec::new(),
            tax_seq_spool: None,
            tax_pairs_buf: Vec::new(),
            tax_runs: Vec::new(),
            family_intervals_buf: Vec::new(),
            family_runs: Vec::new(),
            gene_intervals_buf: Vec::new(),
            gene_runs: Vec::new(),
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

        if let Some(fam) = family_id {
            let fid = fam.get();
            if let Some(last) = self.family_intervals_buf.last_mut()
                && last.family_id == fid
                && last.end == seq_id_u32
            {
                last.end = seq_id_u32 + 1;
            } else {
                self.family_intervals_buf.push(FamilySeqInterval {
                    family_id: fid,
                    start: seq_id_u32,
                    end: seq_id_u32 + 1,
                });
                if spool_dir.is_some()
                    && self.family_intervals_buf.len() >= run_budget.tax_run_pairs.get() as usize
                {
                    self.flush_family_run(spool_dir, run_budget)?;
                }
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

    fn push_raw_tax(&mut self, raw_tax: u32, spool_dir: Option<&Path>) -> std::io::Result<()> {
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
        if self.tax_pairs_buf.is_empty() {
            return Ok(());
        }
        let Some(dir) = spool_dir else {
            return Ok(());
        };
        pvault_core::sort::stable_radix_sort_by_u32_key(&mut self.tax_pairs_buf, |p| p.tax_id);
        let mut run_file = BufTempFile::create(dir)?;
        run_file
            .writer
            .write_all(bytemuck::cast_slice(&self.tax_pairs_buf))?;
        self.tax_runs.push(run_file.into_file()?);
        self.tax_pairs_buf.clear();

        let cap = usize::from(run_budget.max_open_runs_per_kind.get()).max(2);
        if self.tax_runs.len() >= cap {
            ExternalKWayMerger::<TaxSeqPair>::compact_runs_in_place(
                &mut self.tax_runs,
                dir,
                |_, _| false,
            )?;
        }
        Ok(())
    }

    fn flush_family_run(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
    ) -> anyhow::Result<()> {
        if self.family_intervals_buf.is_empty() {
            return Ok(());
        }
        let Some(dir) = spool_dir else {
            return Ok(());
        };
        pvault_core::sort::stable_radix_sort_by_u32_key(&mut self.family_intervals_buf, |i| {
            i.family_id
        });
        let mut run_file = BufTempFile::create(dir)?;
        run_file
            .writer
            .write_all(bytemuck::cast_slice(&self.family_intervals_buf))?;
        self.family_runs.push(run_file.into_file()?);
        self.family_intervals_buf.clear();

        let cap = usize::from(run_budget.max_open_runs_per_kind.get()).max(2);
        if self.family_runs.len() >= cap {
            ExternalKWayMerger::<FamilySeqInterval>::compact_runs_in_place(
                &mut self.family_runs,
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

    fn flush_gene_run(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
    ) -> anyhow::Result<()> {
        if self.gene_intervals_buf.is_empty() {
            return Ok(());
        }
        let Some(dir) = spool_dir else {
            return Ok(());
        };
        self.gene_intervals_buf.par_sort_unstable();
        let mut run_file = BufTempFile::create(dir)?;
        run_file
            .writer
            .write_all(bytemuck::cast_slice(&self.gene_intervals_buf))?;
        self.gene_runs.push(run_file.into_file()?);
        self.gene_intervals_buf.clear();

        let cap = usize::from(run_budget.max_open_runs_per_kind.get()).max(2);
        if self.gene_runs.len() >= cap {
            ExternalKWayMerger::<GeneSeqInterval>::compact_runs_in_place(
                &mut self.gene_runs,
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

    pub fn write_seq_tax_section<W: Write>(
        &mut self,
        num_seqs: u32,
        out: &mut W,
    ) -> anyhow::Result<Vec<u32>> {
        let tax_keys: Vec<u32> = std::mem::take(&mut self.tax_keys_bitmap).iter().collect();
        let use_u16_tax = tax_keys.len() < usize::from(u16::MAX);
        let rank_u32_of = |raw_tax: u32| -> u32 {
            if raw_tax == 0 {
                0
            } else {
                tax_keys
                    .binary_search(&raw_tax)
                    .ok()
                    .and_then(|idx| u32::try_from(idx + 1).ok())
                    .unwrap_or(0)
            }
        };
        let rank_of = |raw_tax: u32| -> u16 { u16::try_from(rank_u32_of(raw_tax)).unwrap_or(0) };

        if let Some(mut spool) = self.tax_seq_spool.take() {
            if !self.raw_tax_mem.is_empty() {
                spool
                    .writer
                    .write_all(bytemuck::cast_slice(&self.raw_tax_mem))?;
                self.raw_tax_mem.clear();
            }
            let mut reader = spool.into_reader()?;
            if use_u16_tax {
                write_u32_io(out, num_seqs)?;
                let mut raw_buf = vec![0u32; 16_384];
                let mut u16_buf = Vec::with_capacity(16_384);
                let mut remaining = num_seqs as usize;
                while remaining > 0 {
                    let chunk = remaining.min(raw_buf.len());
                    reader.read_exact(bytemuck::cast_slice_mut(&mut raw_buf[..chunk]))?;
                    u16_buf.clear();
                    u16_buf.extend(raw_buf[..chunk].iter().map(|&t| rank_of(t)));
                    out.write_all(bytemuck::cast_slice(&u16_buf))?;
                    remaining -= chunk;
                }
                write_u32_io(out, 0)?;
            } else {
                write_u32_io(out, 0)?;
                write_u32_io(out, num_seqs)?;
                let mut raw_buf = vec![0u32; 16_384];
                let mut u32_buf = Vec::with_capacity(16_384);
                let mut remaining = num_seqs as usize;
                while remaining > 0 {
                    let chunk = remaining.min(raw_buf.len());
                    reader.read_exact(bytemuck::cast_slice_mut(&mut raw_buf[..chunk]))?;
                    u32_buf.clear();
                    u32_buf.extend(raw_buf[..chunk].iter().map(|&t| rank_u32_of(t)));
                    out.write_all(bytemuck::cast_slice(&u32_buf))?;
                    remaining -= chunk;
                }
            }
        } else {
            let raw_tax = std::mem::take(&mut self.raw_tax_mem);
            if use_u16_tax {
                write_u32_io(out, u32::try_from(raw_tax.len())?)?;
                let u16_vec: Vec<u16> = raw_tax.into_iter().map(rank_of).collect();
                out.write_all(bytemuck::cast_slice(&u16_vec))?;
                write_u32_io(out, 0)?;
            } else {
                write_u32_io(out, 0)?;
                let u32_vec: Vec<u32> = raw_tax.into_iter().map(rank_u32_of).collect();
                write_pod_slice_io(out, &u32_vec)?;
            }
        }
        Ok(tax_keys)
    }

    fn emit_tax_bitmaps<F>(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        mut emit: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(u32, &RoaringBitmap) -> anyhow::Result<()>,
    {
        let mut reusable_bm = MonotonicRunBitmap::new();
        if self.tax_runs.is_empty() {
            let mut pairs = std::mem::take(&mut self.tax_pairs_buf);
            pvault_core::sort::stable_radix_sort_by_u32_key(&mut pairs, |p| p.tax_id);
            let mut cur_tax = None;
            for pair in pairs {
                if cur_tax != Some(pair.tax_id) {
                    if let Some(prev_key) = cur_tax {
                        emit(prev_key, reusable_bm.flush_and_as_bitmap())?;
                        reusable_bm.clear();
                    }
                    cur_tax = Some(pair.tax_id);
                }
                reusable_bm.push_monotonic(pair.seq_id);
            }
            if let Some(last_key) = cur_tax {
                emit(last_key, reusable_bm.flush_and_as_bitmap())?;
            }
        } else {
            if !self.tax_pairs_buf.is_empty() {
                self.flush_tax_run(spool_dir, run_budget)?;
            }
            self.tax_pairs_buf = Vec::new();
            let run_files = std::mem::take(&mut self.tax_runs);
            let mut cur_tax = None;
            ExternalKWayMerger::<TaxSeqPair>::merge_runs(run_files, 128 * 1024, |pair| {
                if cur_tax != Some(pair.tax_id) {
                    if let Some(prev_key) = cur_tax {
                        emit(prev_key, reusable_bm.flush_and_as_bitmap())?;
                        reusable_bm.clear();
                    }
                    cur_tax = Some(pair.tax_id);
                }
                reusable_bm.push_monotonic(pair.seq_id);
                Ok(())
            })?;
            if let Some(last_key) = cur_tax {
                emit(last_key, reusable_bm.flush_and_as_bitmap())?;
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
        F: FnMut(u32, &RoaringBitmap) -> anyhow::Result<()>,
    {
        let mut reusable_bm = RoaringBitmap::new();
        if self.family_runs.is_empty() {
            let mut intervals = std::mem::take(&mut self.family_intervals_buf);
            pvault_core::sort::stable_radix_sort_by_u32_key(&mut intervals, |i| i.family_id);
            let mut cur_fam = None;
            for item in intervals {
                if cur_fam != Some(item.family_id) {
                    if let Some(prev_key) = cur_fam {
                        emit(prev_key, &reusable_bm)?;
                        reusable_bm.clear();
                    }
                    cur_fam = Some(item.family_id);
                }
                reusable_bm.insert_range(item.start..item.end);
            }
            if let Some(last_key) = cur_fam {
                emit(last_key, &reusable_bm)?;
            }
        } else {
            if !self.family_intervals_buf.is_empty() {
                self.flush_family_run(spool_dir, run_budget)?;
            }
            self.family_intervals_buf = Vec::new();
            let run_files = std::mem::take(&mut self.family_runs);
            let mut cur_fam = None;
            ExternalKWayMerger::<FamilySeqInterval>::merge_runs(run_files, 128 * 1024, |item| {
                if cur_fam != Some(item.family_id) {
                    if let Some(prev_key) = cur_fam {
                        emit(prev_key, &reusable_bm)?;
                        reusable_bm.clear();
                    }
                    cur_fam = Some(item.family_id);
                }
                reusable_bm.insert_range(item.start..item.end);
                Ok(())
            })?;
            if let Some(last_key) = cur_fam {
                emit(last_key, &reusable_bm)?;
            }
        }
        Ok(())
    }

    pub fn write_bitmap_and_tax_org_sections<W: Write>(
        &mut self,
        tax_keys: &[u32],
        family_mapping_mode: FamilyMappingMode,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        out: &mut W,
    ) -> anyhow::Result<()> {
        let mut tax_dir = Vec::with_capacity(tax_keys.len());
        let mut family_dir = Vec::new();
        let mut bitmap_arena_mem = Vec::new();
        let mut bitmap_arena_spool = match spool_dir {
            Some(dir) => Some(BufTempFile::create(dir)?),
            None => None,
        };
        let mut arena_offset = 0u64;

        {
            let mut emit_bitmap = |key_id: u32,
                                   bm: &RoaringBitmap,
                                   dir_vec: &mut Vec<BitmapIndexEntryV2>|
             -> anyhow::Result<()> {
                let byte_len = u32::try_from(bm.serialized_size())?;
                let offset = arena_offset;
                arena_offset = arena_offset
                    .checked_add(u64::from(byte_len))
                    .ok_or_else(|| anyhow::anyhow!("bitmap_arena overflow"))?;
                if let Some(spool) = &mut bitmap_arena_spool {
                    bm.serialize_into(&mut spool.writer)?;
                } else {
                    bm.serialize_into(&mut bitmap_arena_mem)?;
                }
                dir_vec.push(BitmapIndexEntryV2 {
                    offset,
                    key_id,
                    byte_len,
                });
                Ok(())
            };

            self.emit_tax_bitmaps(spool_dir, run_budget, |key_id, bm| {
                emit_bitmap(key_id, bm, &mut tax_dir)
            })?;

            // Only serialize `family_dir` bitmaps in `GeneralDisjointBitmaps` mode.
            if family_mapping_mode == FamilyMappingMode::GeneralDisjointBitmaps {
                self.emit_family_bitmaps(spool_dir, run_budget, |fam_id, bm| {
                    emit_bitmap(fam_id, bm, &mut family_dir)
                })?;
            } else {
                self.family_intervals_buf = Vec::new();
                self.family_runs = Vec::new();
            }
        }

        write_pod_slice_io(out, &tax_dir)?;
        drop(tax_dir);
        write_pod_slice_io(out, &family_dir)?;
        drop(family_dir);

        if let Some(spool) = bitmap_arena_spool {
            let mut reader = spool.into_reader()?;
            write_u64_io(out, arena_offset)?;
            std::io::copy(&mut reader, out)?;
        } else {
            write_byte_slice_u64_io(out, &bitmap_arena_mem)?;
        }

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

        Ok(())
    }

    fn emit_gene_bitmaps<F>(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        mut emit: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut([u8; 16], &RoaringBitmap) -> anyhow::Result<()>,
    {
        let mut reusable_bm = RoaringBitmap::new();
        if self.gene_runs.is_empty() {
            let mut intervals = std::mem::take(&mut self.gene_intervals_buf);
            intervals.par_sort_unstable();
            let mut cur_gene: Option<[u8; 16]> = None;
            for item in intervals {
                if cur_gene != Some(item.gene_bytes) {
                    if let Some(prev_key) = cur_gene {
                        emit(prev_key, &reusable_bm)?;
                        reusable_bm.clear();
                    }
                    cur_gene = Some(item.gene_bytes);
                }
                reusable_bm.insert_range(item.start..item.end);
            }
            if let Some(last_key) = cur_gene {
                emit(last_key, &reusable_bm)?;
            }
        } else {
            if !self.gene_intervals_buf.is_empty() {
                self.flush_gene_run(spool_dir, run_budget)?;
            }
            self.gene_intervals_buf = Vec::new();
            let run_files = std::mem::take(&mut self.gene_runs);
            let mut cur_gene: Option<[u8; 16]> = None;
            ExternalKWayMerger::<GeneSeqInterval>::merge_runs(run_files, 128 * 1024, |item| {
                if cur_gene != Some(item.gene_bytes) {
                    if let Some(prev_key) = cur_gene {
                        emit(prev_key, &reusable_bm)?;
                        reusable_bm.clear();
                    }
                    cur_gene = Some(item.gene_bytes);
                }
                reusable_bm.insert_range(item.start..item.end);
                Ok(())
            })?;
            if let Some(last_key) = cur_gene {
                emit(last_key, &reusable_bm)?;
            }
        }
        Ok(())
    }

    /// Hard safety ceiling on distinct gene symbols in Section 4 (`GeneIndex`, `Plan §3 Failure Domain 3`).
    pub const MAX_INTERNED_GENES: usize = 262_144;

    pub fn write_gene_index_section<W: Write>(
        &mut self,
        spool_dir: Option<&Path>,
        run_budget: ExternalRunBudget,
        out: &mut W,
    ) -> anyhow::Result<()> {
        let mut gene_names = CsrStringSpool::new();
        let mut gene_bitmap_offsets = vec![0u64];
        let mut gene_bitmap_arena_mem = Vec::new();
        let mut gene_bitmap_arena_spool = match spool_dir {
            Some(dir) => Some(BufTempFile::create(dir)?),
            None => None,
        };
        let mut arena_offset = 0u64;

        self.emit_gene_bitmaps(spool_dir, run_budget, |gene_bytes, bm| {
            if gene_bitmap_offsets.len() > Self::MAX_INTERNED_GENES {
                return Ok(());
            }
            let len = gene_bytes
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(gene_bytes.len());
            let gene_str = core::str::from_utf8(&gene_bytes[..len]).unwrap_or("");
            let _ = gene_names.push(gene_str, spool_dir)?;
            let byte_len = u64::try_from(bm.serialized_size())?;
            arena_offset = arena_offset
                .checked_add(byte_len)
                .ok_or_else(|| anyhow::anyhow!("gene_bitmap_arena overflow"))?;
            if let Some(spool) = &mut gene_bitmap_arena_spool {
                bm.serialize_into(&mut spool.writer)?;
            } else {
                bm.serialize_into(&mut gene_bitmap_arena_mem)?;
            }
            gene_bitmap_offsets.push(arena_offset);
            Ok(())
        })?;

        gene_names.write_v2_csr_into(out)?;
        write_pod_slice_io(out, &gene_bitmap_offsets)?;
        drop(gene_bitmap_offsets);
        if let Some(spool) = gene_bitmap_arena_spool {
            let mut reader = spool.into_reader()?;
            write_u64_io(out, arena_offset)?;
            std::io::copy(&mut reader, out)?;
        } else {
            write_byte_slice_u64_io(out, &gene_bitmap_arena_mem)?;
        }
        Ok(())
    }
}
