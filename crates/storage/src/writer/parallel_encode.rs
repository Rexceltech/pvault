//! LPT Work-Balanced Parallel Cluster Encoding (`pvault_storage::writer::parallel_encode`).

use super::{CuratedSignalPeptideMode, IngestCluster, IngestMember};
use crate::metadata::PreDecomposedMemberMeta;
use pvault_codec::delta_codec::{
    DeltaEncodeContext, DeltaEncodeScratch, try_encode_member_frame_with_scratch,
};
use pvault_codec::tables::FrozenStaticCdfTables;
use pvault_core::biophysics::{SeqBiophysOverflow, SignalPeptideOverride};
use pvault_core::delta::decode_sequence_into;
use pvault_core::packed::{pack_entropy_2bit, pack_residues_5bit};
use pvault_core::search::{SyncmerBucketId, extract_open_syncmers_residues};
use pvault_core::types::{
    BiologicalContentAccumulator, ClusterBiophysZone, ClusterDeltaOffset, IndexedBioEntry,
    LARGE_MEMBER_DELTA_ESCAPE_SENTINEL, ProteinExistence, RawSeqBiophys, RawSeqEntry, Residue,
    SeqHash64, SequenceTermini, TaxId,
};
use rayon::prelude::*;
use std::hash::{Hash, Hasher};

/// Maximum number of light clusters (`weight < heavy_singleton_threshold`) grouped into a single
/// stealable LPT micro-batch.
const LIGHT_MICRO_BATCH_CLUSTERS: usize = 16;

#[inline]
#[must_use]
pub fn hash_family_accession(s: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    s.as_bytes().hash(&mut hasher);
    hasher.finish()
}

/// Compact per-member metadata descriptor indexing into [`EncodedCluster::header_arena`].
#[derive(Copy, Clone, Debug)]
pub struct EncodedMemberMetaRecord {
    pub acc_offset: u32,
    pub acc_len: u16,
    pub desc_len: u16,
    pub tax_id: Option<TaxId>,
    pub seq_len: u16,
    pub pre: PreDecomposedMemberMeta,
}

/// Self-contained encoded cluster payload ready for [`super::commit_pipe::BackgroundCommitPipe`].
pub struct EncodedCluster {
    pub centroid_len: u16,
    pub family_acc_len: u16,
    pub packed_centroid_aa: Vec<u8>,
    pub packed_centroid_ent: Vec<u8>,
    pub syncmer_buckets: Vec<SyncmerBucketId>,
    pub cluster_delta_buf: Vec<u8>,
    pub seq_entries: Vec<RawSeqEntry>,
    pub member_exact_delta_lens: Vec<u32>,
    pub local_delta_offsets: Vec<ClusterDeltaOffset>,
    pub member_biophys: Vec<RawSeqBiophys>,
    pub member_termini: Vec<SequenceTermini>,
    /// Sparse `(intra_cluster_member_idx, SeqBiophysOverflow)` sorted ascending (`empty` when 0 members overflow).
    pub member_overflows: Vec<(u32, SeqBiophysOverflow)>,
    pub cluster_biophys_zone: ClusterBiophysZone,
    pub header_arena: String,
    pub member_meta: Vec<EncodedMemberMetaRecord>,
    pub cluster_residues: u64,
    pub family_hash: u64,
    pub cluster_bio_digest: BiologicalContentAccumulator,
}

#[inline]
#[must_use]
pub fn clamp_str_to_u16_char_boundary(s: &str) -> (&str, u16) {
    let max_len = s.len().min(usize::from(u16::MAX));
    let mut end = max_len;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "end <= u16::MAX by construction"
    )]
    (&s[..end], end as u16)
}

impl EncodedCluster {
    #[inline]
    pub(super) fn family_accession(&self) -> &str {
        self.header_arena
            .get(..usize::from(self.family_acc_len))
            .unwrap_or("")
    }

    #[inline]
    pub(super) fn member_acc_desc(&self, m: &EncodedMemberMetaRecord) -> (&str, &str) {
        let acc_s = m.acc_offset as usize;
        let acc_e = acc_s + usize::from(m.acc_len);
        let desc_e = acc_e + usize::from(m.desc_len);
        let acc = self.header_arena.get(acc_s..acc_e).unwrap_or("");
        let desc = self.header_arena.get(acc_e..desc_e).unwrap_or("");
        (acc, desc)
    }
}

/// Flat 1D CSR representation of per-cluster member `PfamTier` bitmasks across an encode batch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchTierMasks {
    cluster_offsets: Vec<u32>,
    tier_arena: Vec<u8>,
}

impl BatchTierMasks {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cluster_offsets: Vec::new(),
            tier_arena: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tier_arena.is_empty()
    }

    #[inline]
    pub fn push_cluster_tiers(&mut self, tiers: &[u8]) {
        if self.cluster_offsets.is_empty() {
            self.cluster_offsets.push(0);
        }
        self.tier_arena.extend_from_slice(tiers);
        let end = u32::try_from(self.tier_arena.len()).unwrap_or(u32::MAX);
        self.cluster_offsets.push(end);
    }

    #[inline]
    pub fn push_zero_tiers(&mut self, member_count: usize) {
        if self.cluster_offsets.is_empty() {
            self.cluster_offsets.push(0);
        }
        self.tier_arena
            .resize(self.tier_arena.len() + member_count, 0);
        let end = u32::try_from(self.tier_arena.len()).unwrap_or(u32::MAX);
        self.cluster_offsets.push(end);
    }

    #[inline]
    #[must_use]
    pub fn cluster_tiers(&self, cluster_idx: usize) -> &[u8] {
        let Some(&start) = self.cluster_offsets.get(cluster_idx) else {
            return &[];
        };
        let Some(&end) = self.cluster_offsets.get(cluster_idx + 1) else {
            return &[];
        };
        self.tier_arena
            .get(start as usize..end as usize)
            .unwrap_or(&[])
    }
}

/// Flat 1D CSR representation of Longest-Processing-Time-First (LPT) work-balanced stripes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkBalancedStripes {
    offsets: Vec<u32>,
    cluster_indices: Vec<u32>,
}

impl WorkBalancedStripes {
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cluster_indices.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn stripe(&self, stripe_idx: usize) -> Option<&[u32]> {
        let start = *self.offsets.get(stripe_idx)? as usize;
        let end = *self.offsets.get(stripe_idx + 1)? as usize;
        self.cluster_indices.get(start..end)
    }
}

/// Partitions `(orig_idx, work_weight)` items into deterministic Longest-Processing-Time-First (LPT)
/// stripes in a flat 1D CSR [`WorkBalancedStripes`] arena (`2` heap allocations total).
///
/// - Items are sorted in strict descending `work_weight` order (with `orig_idx` tie-breaking).
/// - All heavy items (`weight >= heavy_singleton_threshold`) are placed at the very front of the
///   returned CSR (`0..H`) as 1-item singleton stripes so all Rayon worker threads immediately
///   pull the heaviest clusters at $t = 0$.
/// - All remaining light items (`weight < heavy_singleton_threshold`) are grouped in descending
///   LPT order into fine-grained stealable micro-batches of at most `16` clusters (`H..M`),
///   preventing tail stragglers while amortizing atomic work-queue pulls.
#[must_use]
pub fn partition_work_balanced_stripes(
    mut order: Vec<(usize, u64)>,
    heavy_singleton_threshold: u64,
) -> WorkBalancedStripes {
    if order.is_empty() {
        return WorkBalancedStripes::default();
    }
    order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split_idx = order.partition_point(|&(_, weight)| weight >= heavy_singleton_threshold);
    let (heavy_slice, light_slice) = order.split_at(split_idx);

    let num_light_batches = light_slice.len().div_ceil(LIGHT_MICRO_BATCH_CLUSTERS);
    let total_stripes = heavy_slice.len() + num_light_batches;
    let mut offsets = Vec::with_capacity(total_stripes + 1);
    let mut cluster_indices = Vec::with_capacity(order.len());
    offsets.push(0);

    for &(orig_idx, _) in heavy_slice {
        cluster_indices.push(u32::try_from(orig_idx).unwrap_or(u32::MAX));
        offsets.push(u32::try_from(cluster_indices.len()).unwrap_or(u32::MAX));
    }
    for chunk in light_slice.chunks(LIGHT_MICRO_BATCH_CLUSTERS) {
        for &(orig_idx, _) in chunk {
            cluster_indices.push(u32::try_from(orig_idx).unwrap_or(u32::MAX));
        }
        offsets.push(u32::try_from(cluster_indices.len()).unwrap_or(u32::MAX));
    }

    WorkBalancedStripes {
        offsets,
        cluster_indices,
    }
}

#[inline]
fn apply_reference_entry(
    pre: &mut PreDecomposedMemberMeta,
    tid: &mut Option<TaxId>,
    entry: &crate::metadata::UniProtRefRecord,
) {
    pre.reviewed = true;
    if pre.pe == ProteinExistence::Unknown && entry.pe != ProteinExistence::Unknown {
        pre.pe = entry.pe;
    }
    if pre.gene_symbol.is_none() {
        pre.gene_symbol = entry.gene_symbol;
    }
    if pre.ec.is_none() {
        pre.ec = entry.ec;
    }
    if pre.locations.is_empty() {
        pre.locations = entry.locations;
    }
    if tid.is_none() {
        *tid = entry.tax_id;
    }
}

#[inline]
fn append_member_header_and_digest(
    cluster: &IngestCluster,
    member: &IngestMember,
    m_idx: usize,
    centroid_hash: SeqHash64,
    header_arena: &mut String,
    cluster_bio_digest: &mut BiologicalContentAccumulator,
) -> anyhow::Result<EncodedMemberMetaRecord> {
    let ref_table = crate::metadata::global_uniprot_reference();
    let norm_acc = match ref_table.as_deref() {
        Some(rt) => rt.normalize_sprot_accession(&member.accession),
        None => std::borrow::Cow::Borrowed(member.accession.as_str()),
    };
    let (mut pre, mut resolved_tax_id) = match member.pre_meta {
        Some(mut pre) => {
            let mut tid = member.tax_id;
            if let Some(rt) = ref_table.as_deref() {
                if let Some(entry) = rt.lookup_member(&norm_acc, &member.description) {
                    apply_reference_entry(&mut pre, &mut tid, entry);
                }
                if tid.is_none() {
                    let sp_slice = norm_acc
                        .get(usize::from(pre.species_start)..usize::from(pre.species_end))
                        .unwrap_or("");
                    if !sp_slice.is_empty() {
                        tid = rt.lookup_mnemonic_tax_id(sp_slice);
                    }
                }
            }
            (pre, tid)
        }
        None => PreDecomposedMemberMeta::from_member_with_resolved_tax(
            &norm_acc,
            &member.description,
            member.tax_id,
        ),
    };
    if m_idx == 0
        && !pre.reviewed
        && !cluster.family_accession.is_empty()
        && let Some(rt) = ref_table.as_deref()
        && let Some(entry) = rt.lookup_by_token(&cluster.family_accession)
    {
        apply_reference_entry(&mut pre, &mut resolved_tax_id, entry);
    }
    if !cluster.family_id_name.is_empty()
        && cluster.family_id_name != cluster.family_accession
        && (pre.gene_symbol.is_none()
            || (m_idx == 0 && !member.description.contains("GN=") && ref_table.is_none()))
        && let Some(short_gene) =
            pvault_core::types::GeneSymbol::from_ascii_token(&cluster.family_id_name)
    {
        pre.gene_symbol = Some(short_gene);
    }
    let (acc_str, acc_len) = clamp_str_to_u16_char_boundary(&norm_acc);
    let (desc_str, desc_len) = clamp_str_to_u16_char_boundary(&member.description);
    let acc_offset = if m_idx == 0 && norm_acc.as_ref() == cluster.family_accession {
        0u32
    } else {
        let off = u32::try_from(header_arena.len())?;
        header_arena.push_str(acc_str);
        off
    };
    header_arena.push_str(desc_str);

    if m_idx == 0 {
        cluster_bio_digest.record_sequence_with_termini(
            centroid_hash,
            resolved_tax_id,
            acc_str,
            member.seq_len,
            member.termini,
        );
    } else {
        let entry = IndexedBioEntry::new(
            centroid_hash,
            resolved_tax_id,
            acc_str,
            member.seq_len,
            member.pct_id_to_centroid,
            member.cov_to_centroid,
            member.termini,
        )
        .with_unpacked_overhangs(&member.n_prefix, &member.c_suffix);
        cluster_bio_digest.record_indexed_bio_entry(entry);
    }

    Ok(EncodedMemberMetaRecord {
        acc_offset,
        acc_len,
        desc_len,
        tax_id: resolved_tax_id,
        seq_len: member.seq_len,
        pre,
    })
}

/// Resolves the authoritative [`SignalPeptideOverride`] for a sequence member being ingested.
#[inline]
#[must_use]
pub fn resolve_member_sp_override(
    curated_sp_mode: CuratedSignalPeptideMode,
    accession: &str,
    description: &str,
) -> SignalPeptideOverride {
    if !curated_sp_mode.is_curated() {
        return SignalPeptideOverride::Predicted;
    }
    match crate::metadata::global_uniprot_reference().as_deref() {
        Some(rt) => rt.resolve_curated_signal_peptide_override(accession, description),
        None => SignalPeptideOverride::curated_flag(false),
    }
}

#[inline]
fn encode_non_centroid_member_delta_and_biophys(
    cluster: &IngestCluster,
    member: &IngestMember,
    tables: &FrozenStaticCdfTables,
    curated_sp_mode: CuratedSignalPeptideMode,
    rans_scratch: &mut DeltaEncodeScratch,
    member_seq_scratch: &mut Vec<Residue>,
    cluster_delta_buf: &mut Vec<u8>,
) -> anyhow::Result<(
    ClusterDeltaOffset,
    u32,
    RawSeqBiophys,
    Option<SeqBiophysOverflow>,
)> {
    let delta = member
        .delta_from_centroid
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Non-centroid member missing SequenceDelta"))?;
    let rec_start = cluster_delta_buf.len();
    let rec_start_u32 = u32::try_from(rec_start).map_err(|_| {
        anyhow::anyhow!("Cluster delta record start offset {rec_start} exceeds u32::MAX")
    })?;
    try_encode_member_frame_with_scratch(
        &DeltaEncodeContext {
            tables,
            centroid: &cluster.centroid,
            col_entropy_bins: &cluster.col_entropy_bins,
            pct_id_to_centroid: member.pct_id_to_centroid,
        },
        &member.n_prefix,
        &member.c_suffix,
        delta,
        rans_scratch,
        cluster_delta_buf,
    )?;
    let _ = u32::try_from(cluster_delta_buf.len()).map_err(|_| {
        anyhow::anyhow!(
            "Cluster delta_block_len ({} bytes) exceeds u32::MAX",
            cluster_delta_buf.len()
        )
    })?;
    let exact_len = u32::try_from(cluster_delta_buf.len() - rec_start)?;
    let (bio, ovf) = if let Some(pre_bio) = member.pre_biophys {
        (pre_bio, member.pre_biophys_overflow)
    } else {
        decode_sequence_into(&cluster.centroid, delta, member_seq_scratch)?;
        if !member.n_prefix.is_empty() {
            member_seq_scratch.splice(0..0, member.n_prefix.iter().copied());
        }
        if !member.c_suffix.is_empty() {
            member_seq_scratch.extend_from_slice(&member.c_suffix);
        }
        let sp_override =
            resolve_member_sp_override(curated_sp_mode, &member.accession, &member.description);
        RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
            pvault_core::types::PolypeptideSlice::with_termini(member_seq_scratch, member.termini),
            sp_override,
        )
    };
    Ok((ClusterDeltaOffset(rec_start_u32), exact_len, bio, ovf))
}

#[inline]
fn inherit_centroid_meta_defaults(
    m_idx: usize,
    member_meta: &[EncodedMemberMetaRecord],
    meta_rec: &mut EncodedMemberMetaRecord,
) {
    if m_idx > 0
        && let Some(cent) = member_meta.first()
    {
        if meta_rec.pre.gene_symbol.is_none() {
            meta_rec.pre.gene_symbol = cent.pre.gene_symbol;
        }
        if meta_rec.pre.pe == ProteinExistence::Unknown {
            meta_rec.pre.pe = cent.pre.pe;
        }
    }
}

#[inline]
fn encode_centroid_biophys(
    cluster: &IngestCluster,
    member: &IngestMember,
    curated_sp_mode: CuratedSignalPeptideMode,
) -> (RawSeqBiophys, Option<SeqBiophysOverflow>) {
    if let Some(pre_bio) = member.pre_biophys {
        return (pre_bio, member.pre_biophys_overflow);
    }
    let sp_override =
        resolve_member_sp_override(curated_sp_mode, &member.accession, &member.description);
    RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
        pvault_core::types::PolypeptideSlice::with_termini(&cluster.centroid, member.termini),
        sp_override,
    )
}

fn encode_single_cluster(
    cluster: &IngestCluster,
    tables: &FrozenStaticCdfTables,
    curated_sp_mode: CuratedSignalPeptideMode,
    rans_scratch: &mut DeltaEncodeScratch,
    member_seq_scratch: &mut Vec<Residue>,
) -> anyhow::Result<EncodedCluster> {
    let centroid_len = u16::try_from(cluster.centroid.len())?;
    let packed_centroid_aa = pack_residues_5bit(&cluster.centroid);
    let packed_centroid_ent = if cluster.members.len() <= 1 {
        Vec::new()
    } else {
        pack_entropy_2bit(&cluster.col_entropy_bins)
    };
    let mut syncmer_buckets = Vec::with_capacity(cluster.centroid.len() / 2);
    extract_open_syncmers_residues(&cluster.centroid, &mut syncmer_buckets);

    let family_hash = if cluster.family_accession.is_empty() {
        0
    } else {
        hash_family_accession(&cluster.family_accession)
    };
    let centroid_hash = SeqHash64::compute(&cluster.centroid);
    let mut cluster_bio_digest = BiologicalContentAccumulator::new();
    let member_cap = cluster.members.len();
    let mut cluster_delta_buf = Vec::with_capacity(member_cap.saturating_sub(1) * 8);
    let mut seq_entries = Vec::with_capacity(member_cap);
    let mut member_exact_delta_lens = Vec::with_capacity(member_cap);
    let mut local_delta_offsets = Vec::with_capacity(member_cap);
    let mut member_biophys = Vec::with_capacity(member_cap);
    let mut member_termini = Vec::with_capacity(member_cap);
    let mut member_overflows = Vec::new();
    let mut header_arena = String::with_capacity(cluster.family_accession.len() + member_cap * 48);
    let (family_acc_str, family_acc_len) =
        clamp_str_to_u16_char_boundary(&cluster.family_accession);
    header_arena.push_str(family_acc_str);
    let mut member_meta: Vec<EncodedMemberMetaRecord> = Vec::with_capacity(member_cap);
    let mut cluster_residues = 0u64;

    for (m_idx, member) in cluster.members.iter().enumerate() {
        cluster_residues += u64::from(member.seq_len);
        let mut meta_rec = append_member_header_and_digest(
            cluster,
            member,
            m_idx,
            centroid_hash,
            &mut header_arena,
            &mut cluster_bio_digest,
        )?;
        inherit_centroid_meta_defaults(m_idx, &member_meta, &mut meta_rec);
        member_meta.push(meta_rec);

        let (local_delta_offset, exact_delta_len, bio_rec, ovf_opt) = if m_idx == 0 {
            let (bio, ovf) = encode_centroid_biophys(cluster, member, curated_sp_mode);
            (ClusterDeltaOffset::ZERO, 0u32, bio, ovf)
        } else {
            encode_non_centroid_member_delta_and_biophys(
                cluster,
                member,
                tables,
                curated_sp_mode,
                rans_scratch,
                member_seq_scratch,
                &mut cluster_delta_buf,
            )?
        };
        if let Some(ovf) = ovf_opt
            && let Ok(m_u32) = u32::try_from(m_idx)
        {
            member_overflows.push((m_u32, ovf));
        }
        let local_delta_len =
            u16::try_from(exact_delta_len).unwrap_or(LARGE_MEMBER_DELTA_ESCAPE_SENTINEL);
        seq_entries.push(RawSeqEntry {
            local_delta_len,
            seq_len: member.seq_len,
            pct_id_to_centroid: member.pct_id_to_centroid,
            cov_to_centroid: member.cov_to_centroid,
        });
        member_exact_delta_lens.push(exact_delta_len);
        local_delta_offsets.push(local_delta_offset);
        member_biophys.push(bio_rec);
        member_termini.push(member.termini);
    }

    let cluster_biophys_zone =
        ClusterBiophysZone::from_members(&cluster.centroid, &member_biophys, &seq_entries);
    Ok(EncodedCluster {
        centroid_len,
        family_acc_len,
        packed_centroid_aa,
        packed_centroid_ent,
        syncmer_buckets,
        cluster_delta_buf,
        seq_entries,
        member_exact_delta_lens,
        local_delta_offsets,
        member_biophys,
        member_termini,
        member_overflows,
        cluster_biophys_zone,
        header_arena,
        member_meta,
        cluster_residues,
        family_hash,
        cluster_bio_digest,
    })
}

/// Pre-encodes a batch of clusters (packed centroid, rANS member delta block, `RawSeqEntry` structs,
/// pre-hashed family accession, and commutative `BiologicalContentAccumulator`) in parallel via `rayon`.
pub(super) fn encode_clusters_parallel(
    clusters: &[IngestCluster],
    tables: &FrozenStaticCdfTables,
    curated_sp_mode: CuratedSignalPeptideMode,
) -> anyhow::Result<Vec<EncodedCluster>> {
    if clusters.is_empty() {
        return Ok(Vec::new());
    }
    if clusters.len() <= 1 {
        let mut rans_scratch = DeltaEncodeScratch::default();
        let mut member_seq_scratch = Vec::with_capacity(1024);
        let mut out = Vec::with_capacity(clusters.len());
        for cluster in clusters {
            out.push(encode_single_cluster(
                cluster,
                tables,
                curated_sp_mode,
                &mut rans_scratch,
                &mut member_seq_scratch,
            )?);
        }
        return Ok(out);
    }

    let max_threads = rayon::current_num_threads().max(1);

    let order: Vec<(usize, u64)> = clusters
        .iter()
        .enumerate()
        .map(|(idx, c)| (idx, c.work_weight()))
        .collect();
    let heavy_threshold = if clusters.len() <= max_threads.saturating_mul(16) {
        0
    } else {
        65_536
    };
    let stripes = partition_work_balanced_stripes(order, heavy_threshold);

    let next_stripe = std::sync::atomic::AtomicUsize::new(0);
    let worker_count = max_threads.min(stripes.len());
    let stripe_results = (0..worker_count)
        .into_par_iter()
        .with_max_len(1)
        .map(|_| -> anyhow::Result<Vec<(usize, EncodedCluster)>> {
            let mut rans_scratch = DeltaEncodeScratch::default();
            let mut member_seq_scratch = Vec::with_capacity(1024);
            let mut out = Vec::new();
            loop {
                let s_idx = next_stripe.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(stripe) = stripes.stripe(s_idx) else {
                    break;
                };
                for &orig_idx_u32 in stripe {
                    let orig_idx = orig_idx_u32 as usize;
                    let enc = encode_single_cluster(
                        &clusters[orig_idx],
                        tables,
                        curated_sp_mode,
                        &mut rans_scratch,
                        &mut member_seq_scratch,
                    )?;
                    out.push((orig_idx, enc));
                }
            }
            Ok(out)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut slots: Vec<Option<EncodedCluster>> = std::iter::repeat_with(|| None)
        .take(clusters.len())
        .collect();
    for (orig_idx, enc) in stripe_results.into_iter().flatten() {
        slots[orig_idx] = Some(enc);
    }
    Ok(slots.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::{LIGHT_MICRO_BATCH_CLUSTERS, partition_work_balanced_stripes};

    #[test]
    fn test_partition_work_balanced_stripes_bijective_and_isolates_heavy_singletons() {
        assert!(partition_work_balanced_stripes(Vec::new(), 256).is_empty());

        let n = 500usize;
        let order: Vec<(usize, u64)> = (0..n)
            .map(|i| {
                let w = if i < 10 {
                    5_500 + (i as u64) * 500
                } else {
                    (250 - ((i - 10) % 250)) as u64
                };
                (i, w)
            })
            .collect();

        let stripes = partition_work_balanced_stripes(order, 256);
        let expected_light_batches = (n - 10).div_ceil(LIGHT_MICRO_BATCH_CLUSTERS);
        assert_eq!(stripes.len(), 10 + expected_light_batches);

        // Verify strict front-loaded descending LPT order for heavy singletons (0..10)
        for rank in 0..10 {
            let stripe = stripes.stripe(rank).unwrap();
            assert_eq!(stripe, &[u32::try_from(9 - rank).unwrap()]);
        }
        // Verify light micro-batches are bounded by LIGHT_MICRO_BATCH_CLUSTERS (16)
        for s_idx in 10..stripes.len() {
            let stripe = stripes.stripe(s_idx).unwrap();
            assert!(!stripe.is_empty());
            assert!(stripe.len() <= LIGHT_MICRO_BATCH_CLUSTERS);
        }

        let mut seen = vec![false; n];
        let mut singleton_heavy_count = 0usize;
        for s_idx in 0..stripes.len() {
            let stripe = stripes.stripe(s_idx).unwrap();
            assert!(!stripe.is_empty());
            if stripe.len() == 1 && stripe[0] < 10 {
                singleton_heavy_count += 1;
            }
            for &idx_u32 in stripe {
                let idx = idx_u32 as usize;
                assert!(!seen[idx], "duplicate index {idx}");
                seen[idx] = true;
            }
        }
        assert_eq!(singleton_heavy_count, 10);
        assert!(seen.into_iter().all(|v| v));
    }
}
