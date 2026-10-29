//! Background Commit Pipe & Spooled Section Sink Coordinator (`pvault_storage::writer::commit_pipe`).

use super::EncodedCluster;
use super::sinks::AssembledClusterSections;
use crate::metadata::PreDecomposedMemberMeta;
use crate::metadata::page_builder::ResolvedPageSlotInput;
use crate::spool::BufTempFile;
use pvault_core::search::SyncmerBucketId;
use pvault_core::types::{
    ClusterDeltaOffset, FamilyId, RawClusterMeta, RawSeqBiophys, RawSeqEntry, ShardId, TaxId,
    TerminalSignatureKey,
};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const MAX_FAMILY_MAP_ENTRIES: usize = 1_048_576;
const SINGLETON_SPOOL_MEM_LIMIT: usize = 8 * 1024 * 1024;
const SINGLETON_FLUSH_BATCH_SIZE: usize = 65_536;

pub(super) struct CommitBatchJob {
    pub(super) encoded_batch: Vec<EncodedCluster>,
    pub(super) batch_tiers: Vec<Vec<u8>>,
    pub(super) batch_seqs: usize,
}

enum SingletonBacking {
    InMemory(Vec<u8>),
    Spooled(BufTempFile),
}

pub(super) struct SingletonSpool {
    count: usize,
    backing: SingletonBacking,
}

struct DeferredSingletonRecord {
    centroid_len: u16,
    tier_mask: u8,
    mean_res_mass_q: u8,
    tax_id: Option<TaxId>,
    family_hash: u64,
    biophys: RawSeqBiophys,
    packed_centroid_aa: Vec<u8>,
    syncmer_buckets: Vec<SyncmerBucketId>,
    terminal_keys: Vec<TerminalSignatureKey>,
    family_acc: String,
    acc: String,
    desc: String,
}

impl SingletonSpool {
    pub(super) const fn new() -> Self {
        Self {
            count: 0,
            backing: SingletonBacking::InMemory(Vec::new()),
        }
    }

    fn serialize_record(encoded: &EncodedCluster, tier_mask: u8, out: &mut Vec<u8>) {
        let m = &encoded.member_meta[0];
        let (acc, desc) = encoded.member_acc_desc(m);
        let family_acc = encoded.family_accession();
        let tax_raw = m.tax_id.map_or(0u32, TaxId::get);
        let aa_len = u32::try_from(encoded.packed_centroid_aa.len()).unwrap_or(0);
        let sync_count = u32::try_from(encoded.syncmer_buckets.len()).unwrap_or(0);
        let term_count = u16::try_from(encoded.terminal_keys.len()).unwrap_or(0);
        let fam_len = u16::try_from(family_acc.len()).unwrap_or(0);
        let acc_len = u16::try_from(acc.len()).unwrap_or(0);
        let desc_len = u16::try_from(desc.len()).unwrap_or(0);

        out.extend_from_slice(&encoded.centroid_len.to_le_bytes());
        out.push(tier_mask);
        out.push(encoded.cluster_biophys_zone.mean_res_mass_q);
        out.extend_from_slice(&tax_raw.to_le_bytes());
        out.extend_from_slice(&encoded.family_hash.to_le_bytes());
        out.extend_from_slice(bytemuck::bytes_of(&encoded.member_biophys[0]));
        out.extend_from_slice(&aa_len.to_le_bytes());
        out.extend_from_slice(&sync_count.to_le_bytes());
        out.extend_from_slice(&term_count.to_le_bytes());
        out.extend_from_slice(&fam_len.to_le_bytes());
        out.extend_from_slice(&acc_len.to_le_bytes());
        out.extend_from_slice(&desc_len.to_le_bytes());
        out.extend_from_slice(&encoded.packed_centroid_aa[..aa_len as usize]);
        for &b in &encoded.syncmer_buckets[..sync_count as usize] {
            out.extend_from_slice(&b.get().to_le_bytes());
        }
        for &t in &encoded.terminal_keys[..usize::from(term_count)] {
            out.extend_from_slice(&t.raw().to_le_bytes());
        }
        out.extend_from_slice(&family_acc.as_bytes()[..usize::from(fam_len)]);
        out.extend_from_slice(&acc.as_bytes()[..usize::from(acc_len)]);
        out.extend_from_slice(&desc.as_bytes()[..usize::from(desc_len)]);
    }

    fn read_record<R: Read>(reader: &mut R) -> std::io::Result<DeferredSingletonRecord> {
        let mut hdr = [0u8; 44];
        reader.read_exact(&mut hdr)?;
        let centroid_len = u16::from_le_bytes([hdr[0], hdr[1]]);
        let tier_mask = hdr[2];
        let mean_res_mass_q = hdr[3];
        let tax_raw = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let tax_id = TaxId::new(tax_raw);
        let family_hash = u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]);
        let biophys: RawSeqBiophys = bytemuck::pod_read_unaligned(&hdr[16..28]);
        let aa_len = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]) as usize;
        let sync_count = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]) as usize;
        let term_count = u16::from_le_bytes([hdr[36], hdr[37]]) as usize;
        let fam_len = u16::from_le_bytes([hdr[38], hdr[39]]) as usize;
        let acc_len = u16::from_le_bytes([hdr[40], hdr[41]]) as usize;
        let desc_len = u16::from_le_bytes([hdr[42], hdr[43]]) as usize;

        let mut packed_centroid_aa = vec![0u8; aa_len];
        reader.read_exact(&mut packed_centroid_aa)?;

        let mut syncmer_buckets = Vec::with_capacity(sync_count);
        for _ in 0..sync_count {
            let mut raw = [0u8; 4];
            reader.read_exact(&mut raw)?;
            if let Some(id) = SyncmerBucketId::new(u32::from_le_bytes(raw)) {
                syncmer_buckets.push(id);
            }
        }

        let mut terminal_keys = Vec::with_capacity(term_count);
        for _ in 0..term_count {
            let mut raw = [0u8; 2];
            reader.read_exact(&mut raw)?;
            if let Some(key) = TerminalSignatureKey::from_raw(u16::from_le_bytes(raw)) {
                terminal_keys.push(key);
            }
        }

        let mut str_buf = vec![0u8; fam_len + acc_len + desc_len];
        reader.read_exact(&mut str_buf)?;
        let family_acc = String::from_utf8_lossy(&str_buf[..fam_len]).into_owned();
        let acc = String::from_utf8_lossy(&str_buf[fam_len..fam_len + acc_len]).into_owned();
        let desc = String::from_utf8_lossy(&str_buf[fam_len + acc_len..]).into_owned();

        Ok(DeferredSingletonRecord {
            centroid_len,
            tier_mask,
            mean_res_mass_q,
            tax_id,
            family_hash,
            biophys,
            packed_centroid_aa,
            syncmer_buckets,
            terminal_keys,
            family_acc,
            acc,
            desc,
        })
    }

    pub(super) fn push(
        &mut self,
        encoded: &EncodedCluster,
        tier_mask: u8,
        spool_dir: Option<&Path>,
    ) -> std::io::Result<()> {
        self.count += 1;
        if let SingletonBacking::InMemory(buf) = &self.backing
            && let Some(dir) = spool_dir
            && buf.len() >= SINGLETON_SPOOL_MEM_LIMIT
        {
            let mut f = BufTempFile::create(dir)?;
            if !buf.is_empty() {
                f.writer.write_all(buf)?;
            }
            self.backing = SingletonBacking::Spooled(f);
        }

        match &mut self.backing {
            SingletonBacking::InMemory(buf) => {
                Self::serialize_record(encoded, tier_mask, buf);
                Ok(())
            }
            SingletonBacking::Spooled(f) => {
                let mut scratch = Vec::with_capacity(128);
                Self::serialize_record(encoded, tier_mask, &mut scratch);
                f.writer.write_all(&scratch)
            }
        }
    }
}

pub(super) struct CommitSinkState {
    pub(super) spool_dir: Option<PathBuf>,
    pub(super) cluster_dir_spool_threshold: usize,
    pub(super) centroid_spool_threshold_bytes: usize,
    pub(super) assembled: AssembledClusterSections,
    pub(super) family_map: HashMap<u64, FamilyId>,
    pub(super) current_seq_id: u32,
    pub(super) singleton_spool: SingletonSpool,
}

impl CommitSinkState {
    fn resolve_family_id_by_parts(
        &mut self,
        family_acc: &str,
        first_member_acc: &str,
        precomputed_hash: u64,
        cluster_idx: u32,
    ) -> anyhow::Result<Option<FamilyId>> {
        let spool_dir = self.spool_dir.as_deref();
        if self
            .assembled
            .family_elision
            .force_per_seq_explicit_family_names
        {
            let next_idx = self.assembled.family_names.push(family_acc, spool_dir)?;
            let id = FamilyId::new(next_idx).ok_or_else(|| anyhow::anyhow!("FamilyId overflow"))?;
            return Ok(Some(id));
        }
        if family_acc.is_empty() {
            self.assembled.family_elision.all_clusters_1to1_family = false;
            self.assembled.family_elision.all_families_match_centroid = false;
            return Ok(None);
        }
        if first_member_acc != family_acc {
            self.assembled.family_elision.all_families_match_centroid = false;
        }
        if let Some(&id) = self.family_map.get(&precomputed_hash)
            && self
                .assembled
                .family_names
                .matches_at(id.get(), family_acc)?
        {
            self.assembled.family_elision.all_clusters_1to1_family = false;
            Ok(Some(id))
        } else {
            let next_idx = self.assembled.family_names.push(family_acc, spool_dir)?;
            let id = FamilyId::new(next_idx).ok_or_else(|| anyhow::anyhow!("FamilyId overflow"))?;
            if id.get() != cluster_idx {
                self.assembled.family_elision.all_clusters_1to1_family = false;
            }
            if self.family_map.len() >= MAX_FAMILY_MAP_ENTRIES {
                self.family_map.clear();
            }
            self.family_map.insert(precomputed_hash, id);
            Ok(Some(id))
        }
    }

    fn commit_direct_singleton<'a>(
        &mut self,
        encoded: &'a EncodedCluster,
        tier_mask: u8,
    ) -> anyhow::Result<ResolvedPageSlotInput<'a>> {
        let m = &encoded.member_meta[0];
        let (acc, desc) = encoded.member_acc_desc(m);
        let family_acc = encoded.family_accession();
        let cluster_idx = u32::try_from(self.assembled.total_clusters)?;
        let first_seq_id = self.current_seq_id;
        let centroid_len = encoded.centroid_len;

        let fam_id =
            self.resolve_family_id_by_parts(family_acc, acc, encoded.family_hash, cluster_idx)?;
        let spool_dir = self.spool_dir.as_deref();

        self.assembled.centroid_arena.append(
            &encoded.packed_centroid_aa,
            &[],
            false,
            spool_dir,
            self.centroid_spool_threshold_bytes,
        )?;

        self.assembled.total_residues = self
            .assembled
            .total_residues
            .saturating_add(u64::from(centroid_len));

        let single_entry = RawSeqEntry {
            local_delta_len: 0,
            seq_len: centroid_len,
            pct_id_to_centroid: 100,
            cov_to_centroid: 100,
        };
        self.assembled.seq_dir.append_cluster_entries(
            &[single_entry],
            &[ClusterDeltaOffset::ZERO],
            &[],
            None,
            spool_dir,
        )?;

        self.assembled.syncmer_index.append_cluster_with_terminals(
            first_seq_id,
            centroid_len,
            &encoded.syncmer_buckets,
            &encoded.terminal_keys,
            spool_dir,
        )?;

        self.assembled.biophys_index.append_cluster_biophys(
            &encoded.member_biophys[..1],
            &[centroid_len],
            encoded.cluster_biophys_zone.mean_res_mass_q,
            None,
            spool_dir,
        )?;

        let mut pre = m.pre;
        if pre.gene_symbol.is_none() && !family_acc.is_empty() {
            pre.gene_symbol = pvault_core::types::GeneSymbol::extract_from_header(family_acc, "");
        }
        if self.assembled.has_tier_masks {
            if (tier_mask & 0x01) != 0 {
                pre.reviewed = true;
            }
            self.assembled.tier_masks.push(tier_mask);
            self.assembled
                .domain_bounds
                .push(extract_domain_bounds(acc, pre.range, centroid_len));
            self.assembled
                .dom_family_ids
                .push(fam_id.map_or(0, FamilyId::get));
        }

        let slot_input = self.assembled.meta_builder.stage_sequence_for_page_batch(
            acc,
            &pre,
            desc,
            m.tax_id,
            fam_id,
            centroid_len,
        )?;

        self.current_seq_id += 1;
        self.assembled.total_clusters += 1;
        Ok(slot_input)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "cohesive batch commit pipeline partitioning multi-member clusters into Range A and deferring singletons to SingletonSpool"
    )]
    pub(super) fn commit_batch(&mut self, job: &CommitBatchJob) -> anyhow::Result<()> {
        if !job.batch_tiers.is_empty() {
            self.assembled.has_tier_masks = true;
        }
        let mut resolved_page_inputs = Vec::with_capacity(job.batch_seqs);
        self.assembled
            .meta_builder
            .reserve_for_page_batch(job.batch_seqs);
        let mut seq_lens_scratch = Vec::new();

        for (c_pos, encoded) in job.encoded_batch.iter().enumerate() {
            let cluster_tiers = job.batch_tiers.get(c_pos).map_or(&[][..], Vec::as_slice);
            if encoded.member_meta.len() == 1 {
                let t_mask = cluster_tiers.first().copied().unwrap_or(0);
                if self
                    .assembled
                    .family_elision
                    .force_per_seq_explicit_family_names
                {
                    let slot_input = self.commit_direct_singleton(encoded, t_mask)?;
                    resolved_page_inputs.push(slot_input);
                } else {
                    self.singleton_spool
                        .push(encoded, t_mask, self.spool_dir.as_deref())?;
                }
                continue;
            }
            if self
                .assembled
                .family_elision
                .force_per_seq_explicit_family_names
            {
                anyhow::bail!(
                    "Multi-member cluster (len={}) rejected in direct-singleton explicit family-name mode",
                    encoded.member_meta.len()
                );
            }

            let cluster_idx = u32::try_from(self.assembled.raw_clusters.len())?;
            let first_seq_id = self.current_seq_id;
            let member_count = u32::try_from(encoded.member_meta.len())?;
            let centroid_len = encoded.centroid_len;

            let first_acc = encoded
                .member_meta
                .first()
                .map_or("", |m| encoded.member_acc_desc(m).0);
            let fam_id = self.resolve_family_id_by_parts(
                encoded.family_accession(),
                first_acc,
                encoded.family_hash,
                cluster_idx,
            )?;
            let spool_dir = self.spool_dir.as_deref();

            let c_offset = self.assembled.centroid_arena.append(
                &encoded.packed_centroid_aa,
                &encoded.packed_centroid_ent,
                true,
                spool_dir,
                self.centroid_spool_threshold_bytes,
            )?;

            self.assembled.total_residues = self
                .assembled
                .total_residues
                .saturating_add(encoded.cluster_residues);

            self.assembled.seq_dir.append_cluster_entries(
                &encoded.seq_entries,
                &encoded.local_delta_offsets,
                &encoded.member_edit_zones,
                Some(encoded.cluster_edit_zone_union),
                spool_dir,
            )?;

            self.assembled.syncmer_index.append_cluster_with_terminals(
                first_seq_id,
                centroid_len,
                &encoded.syncmer_buckets,
                &encoded.terminal_keys,
                spool_dir,
            )?;

            seq_lens_scratch.clear();
            seq_lens_scratch.extend(encoded.seq_entries.iter().map(|e| e.seq_len));
            self.assembled.biophys_index.append_cluster_biophys(
                &encoded.member_biophys,
                &seq_lens_scratch,
                encoded.cluster_biophys_zone.mean_res_mass_q,
                Some(encoded.cluster_biophys_zone),
                spool_dir,
            )?;

            for (m_idx, m) in encoded.member_meta.iter().enumerate() {
                let (acc, desc) = encoded.member_acc_desc(m);
                let mut pre = m.pre;
                if self.assembled.has_tier_masks {
                    let t_mask = cluster_tiers.get(m_idx).copied().unwrap_or(0);
                    if (t_mask & 0x01) != 0 {
                        pre.reviewed = true;
                    }
                    self.assembled.tier_masks.push(t_mask);
                    self.assembled
                        .domain_bounds
                        .push(extract_domain_bounds(acc, pre.range, m.seq_len));
                    self.assembled
                        .dom_family_ids
                        .push(fam_id.map_or(0, FamilyId::get));
                }
                let slot_input = self
                    .assembled
                    .meta_builder
                    .stage_sequence_for_page_batch(acc, &pre, desc, m.tax_id, fam_id, m.seq_len)?;
                resolved_page_inputs.push(slot_input);
            }

            let (delta_block_offset, delta_block_len) = self.assembled.delta_arena.append_aligned(
                &encoded.cluster_delta_buf,
                1,
                spool_dir,
            )?;

            self.assembled.raw_clusters.append(
                RawClusterMeta {
                    first_seq_id,
                    member_count,
                    centroid_len,
                    delta_shard_id: ShardId::MONOLITHIC.get(),
                    delta_block_len,
                    delta_block_offset,
                    centroid_data_offset: c_offset,
                },
                spool_dir,
                self.cluster_dir_spool_threshold,
            )?;

            self.current_seq_id += member_count;
            self.assembled.total_clusters += 1;
            self.assembled.multi_member_seq_end = u64::from(self.current_seq_id);
        }

        if !resolved_page_inputs.is_empty() {
            self.assembled
                .meta_builder
                .flush_resolved_page_batch_with_pack(
                    &resolved_page_inputs,
                    Some(&mut self.assembled.delta_arena),
                )?;
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "cohesive Range B singleton flush pipeline appending canonical sequences, seq_lens, syncmers, and SoA biophysics"
    )]
    pub(super) fn flush_deferred_singletons(&mut self) -> anyhow::Result<()> {
        let total_singletons = self.singleton_spool.count;
        if total_singletons == 0 {
            return Ok(());
        }
        let spool = std::mem::replace(&mut self.singleton_spool, SingletonSpool::new());
        let mut reader: Box<dyn Read> = match spool.backing {
            SingletonBacking::InMemory(buf) => Box::new(std::io::Cursor::new(buf)),
            SingletonBacking::Spooled(f) => Box::new(f.into_reader()?),
        };

        let mut remaining = total_singletons;
        let mut batch_records =
            Vec::with_capacity(total_singletons.min(SINGLETON_FLUSH_BATCH_SIZE));
        let mut batch_fam_ids =
            Vec::with_capacity(total_singletons.min(SINGLETON_FLUSH_BATCH_SIZE));
        let mut batch_pre = Vec::with_capacity(total_singletons.min(SINGLETON_FLUSH_BATCH_SIZE));
        while remaining > 0 {
            let chunk_len = remaining.min(SINGLETON_FLUSH_BATCH_SIZE);
            batch_records.clear();
            batch_fam_ids.clear();
            batch_pre.clear();
            self.assembled
                .meta_builder
                .reserve_for_page_batch(chunk_len);

            for _ in 0..chunk_len {
                let rec = SingletonSpool::read_record(&mut reader)?;
                let cluster_idx = u32::try_from(self.assembled.total_clusters)?;
                let first_seq_id = self.current_seq_id;

                let fam_id = self.resolve_family_id_by_parts(
                    &rec.family_acc,
                    &rec.acc,
                    rec.family_hash,
                    cluster_idx,
                )?;
                let spool_dir = self.spool_dir.as_deref();

                self.assembled.centroid_arena.append(
                    &rec.packed_centroid_aa,
                    &[],
                    false,
                    spool_dir,
                    self.centroid_spool_threshold_bytes,
                )?;

                self.assembled.total_residues = self
                    .assembled
                    .total_residues
                    .saturating_add(u64::from(rec.centroid_len));

                let single_entry = RawSeqEntry {
                    local_delta_len: 0,
                    seq_len: rec.centroid_len,
                    pct_id_to_centroid: 100,
                    cov_to_centroid: 100,
                };
                self.assembled.seq_dir.append_cluster_entries(
                    &[single_entry],
                    &[ClusterDeltaOffset::ZERO],
                    &[],
                    None,
                    spool_dir,
                )?;

                self.assembled.syncmer_index.append_cluster_with_terminals(
                    first_seq_id,
                    rec.centroid_len,
                    &rec.syncmer_buckets,
                    &rec.terminal_keys,
                    spool_dir,
                )?;

                self.assembled.biophys_index.append_cluster_biophys(
                    &[rec.biophys],
                    &[rec.centroid_len],
                    rec.mean_res_mass_q,
                    None,
                    spool_dir,
                )?;

                let mut pre = PreDecomposedMemberMeta::from_member(&rec.acc, &rec.desc, rec.tax_id);
                if pre.gene_symbol.is_none() && !rec.family_acc.is_empty() {
                    pre.gene_symbol =
                        pvault_core::types::GeneSymbol::extract_from_header(&rec.family_acc, "");
                }
                if self.assembled.has_tier_masks {
                    if (rec.tier_mask & 0x01) != 0 {
                        pre.reviewed = true;
                    }
                    self.assembled.tier_masks.push(rec.tier_mask);
                    self.assembled.domain_bounds.push(extract_domain_bounds(
                        &rec.acc,
                        pre.range,
                        rec.centroid_len,
                    ));
                    self.assembled
                        .dom_family_ids
                        .push(fam_id.map_or(0, FamilyId::get));
                }
                batch_fam_ids.push(fam_id);
                batch_pre.push(pre);
                batch_records.push(rec);

                self.current_seq_id += 1;
                self.assembled.total_clusters += 1;
            }

            let mut resolved_page_inputs = Vec::with_capacity(chunk_len);
            for ((rec, pre), &fam_id) in batch_records
                .iter()
                .zip(batch_pre.iter())
                .zip(batch_fam_ids.iter())
            {
                let slot_input = self.assembled.meta_builder.stage_sequence_for_page_batch(
                    &rec.acc,
                    pre,
                    &rec.desc,
                    rec.tax_id,
                    fam_id,
                    rec.centroid_len,
                )?;
                resolved_page_inputs.push(slot_input);
            }

            self.assembled
                .meta_builder
                .flush_resolved_page_batch_with_pack(
                    &resolved_page_inputs,
                    Some(&mut self.assembled.delta_arena),
                )?;
            remaining -= chunk_len;
        }
        Ok(())
    }
}

pub(super) struct BackgroundCommitPipe {
    tx: Option<std::sync::mpsc::SyncSender<CommitBatchJob>>,
    handle: Option<std::thread::JoinHandle<anyhow::Result<CommitSinkState>>>,
}

impl BackgroundCommitPipe {
    pub(super) fn spawn(mut state: CommitSinkState) -> std::io::Result<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<CommitBatchJob>(4);
        let handle = std::thread::Builder::new()
            .name("pvault-commit".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    state.commit_batch(&job)?;
                }
                state.flush_deferred_singletons()?;
                Ok(state)
            })?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }

    pub(super) fn send_batch(&mut self, job: CommitBatchJob) -> anyhow::Result<()> {
        let send_ok = self.tx.as_ref().is_some_and(|tx| tx.send(job).is_ok());
        if send_ok {
            return Ok(());
        }
        let _ = self.tx.take();
        if let Some(handle) = self.handle.take() {
            match handle.join() {
                Ok(Err(e)) => return Err(e),
                Ok(Ok(_)) => {
                    anyhow::bail!("VaultWriter background commit worker exited unexpectedly")
                }
                Err(_) => anyhow::bail!("VaultWriter background commit worker panicked"),
            }
        }
        anyhow::bail!("VaultWriter background commit channel closed")
    }

    pub(super) fn join_state(mut self) -> anyhow::Result<CommitSinkState> {
        let _ = self.tx.take();
        let handle = self
            .handle
            .take()
            .ok_or_else(|| anyhow::anyhow!("Missing VaultWriter commit worker handle"))?;
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("VaultWriter background commit worker panicked"))?
    }
}

impl Drop for BackgroundCommitPipe {
    fn drop(&mut self) {
        let _ = self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[inline]
fn extract_domain_bounds(
    acc: &str,
    range: Option<crate::metadata::accession::AccessionRange>,
    seq_len: u16,
) -> [u16; 2] {
    if let Some(r) = range {
        return [r.start.max(1), r.end().max(1)];
    }
    if let Some((_, rng)) = acc.rsplit_once('/')
        && let Some((s_str, e_str)) = rng.split_once('-')
        && let (Ok(s), Ok(e)) = (s_str.parse::<u16>(), e_str.parse::<u16>())
        && s >= 1
        && e >= s
    {
        return [s, e];
    }
    [1, seq_len.max(1)]
}
