//! Background Commit Pipe & Spooled Section Sink Coordinator (`pvault_storage::writer::commit_pipe`).

use super::EncodedCluster;
use super::sinks::AssembledClusterSections;
use pvault_core::types::{FamilyId, RawClusterMeta, ShardId};
use std::collections::HashMap;
use std::path::PathBuf;

const MAX_FAMILY_MAP_ENTRIES: usize = 1_048_576;

pub(super) struct CommitBatchJob {
    pub(super) encoded_batch: Vec<EncodedCluster>,
    pub(super) batch_seqs: usize,
}

pub(super) struct CommitSinkState {
    pub(super) spool_dir: Option<PathBuf>,
    pub(super) cluster_dir_spool_threshold: usize,
    pub(super) centroid_spool_threshold_bytes: usize,
    pub(super) assembled: AssembledClusterSections,
    pub(super) family_map: HashMap<u64, FamilyId>,
    pub(super) current_seq_id: u32,
}

impl CommitSinkState {
    fn resolve_cluster_family_id(
        &mut self,
        encoded: &EncodedCluster,
        cluster_idx: u32,
    ) -> anyhow::Result<Option<FamilyId>> {
        let family_acc = encoded.family_accession();
        if family_acc.is_empty() {
            self.assembled.all_clusters_1to1_family = false;
            self.assembled.all_families_match_centroid = false;
            return Ok(None);
        }
        if encoded
            .member_meta
            .first()
            .is_none_or(|m| encoded.member_acc_desc(m).0 != family_acc)
        {
            self.assembled.all_families_match_centroid = false;
        }
        let precomputed_hash = encoded.family_hash;
        let spool_dir = self.spool_dir.as_deref();
        if let Some(&id) = self.family_map.get(&precomputed_hash)
            && self
                .assembled
                .family_names
                .matches_at(id.get(), family_acc)?
        {
            self.assembled.all_clusters_1to1_family = false;
            Ok(Some(id))
        } else {
            let next_idx = self.assembled.family_names.push(family_acc, spool_dir)?;
            let id = FamilyId::new(next_idx).ok_or_else(|| anyhow::anyhow!("FamilyId overflow"))?;
            if id.get() != cluster_idx {
                self.assembled.all_clusters_1to1_family = false;
            }
            if self.family_map.len() >= MAX_FAMILY_MAP_ENTRIES {
                self.family_map.clear();
            }
            self.family_map.insert(precomputed_hash, id);
            Ok(Some(id))
        }
    }

    pub(super) fn commit_batch(&mut self, job: &CommitBatchJob) -> anyhow::Result<()> {
        let mut resolved_page_inputs = Vec::with_capacity(job.batch_seqs);
        self.assembled
            .meta_builder
            .reserve_for_page_batch(job.batch_seqs);

        for encoded in &job.encoded_batch {
            let cluster_idx = u32::try_from(self.assembled.raw_clusters.len())?;
            let first_seq_id = self.current_seq_id;
            let member_count = u32::try_from(encoded.member_meta.len())?;
            let centroid_len = encoded.centroid_len;

            let fam_id = self.resolve_cluster_family_id(encoded, cluster_idx)?;
            let spool_dir = self.spool_dir.as_deref();

            let c_offset = self.assembled.centroid_arena.append(
                &encoded.packed_centroid_aa,
                &encoded.packed_centroid_ent,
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
                spool_dir,
            )?;

            self.assembled.syncmer_index.append_cluster(
                first_seq_id,
                centroid_len,
                &encoded.syncmer_buckets,
                spool_dir,
            )?;

            self.assembled.biophys_index.append_cluster_biophys(
                &encoded.member_biophys,
                encoded.cluster_biophys_zone,
                spool_dir,
            )?;

            for m in &encoded.member_meta {
                let (acc, desc) = encoded.member_acc_desc(m);
                let slot_input = self.assembled.meta_builder.stage_sequence_for_page_batch(
                    acc, &m.pre, desc, m.tax_id, fam_id, m.seq_len,
                )?;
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
        }

        self.assembled
            .meta_builder
            .flush_resolved_page_batch_with_pack(
                &resolved_page_inputs,
                Some(&mut self.assembled.delta_arena),
            )?;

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
