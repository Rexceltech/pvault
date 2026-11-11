//! Cross-Vault `.p3d <-> .pvault` Sorted Bucket Probe Sweep & 1D Anchoring Builder (`pvault_query::service::p3d_join_builder`).
//!
//! Collects primary and secondary `.p3d` chain accessions into a contiguous 1D string arena
//! ([`P3dBucketAccArena`]), maps them to `.pvault` accession/stem buckets, executes a parallel
//! monotonic bucket probe sweep, and anchors subfragment 1D coordinate windows.

use super::VaultService;
use super::p3d_join_cache::P3dJoinEntry;
use core::num::{NonZeroU16, NonZeroU32};
use pvault_core::types::{P3dChainId, Residue, SeqId};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;

impl<S: VaultStorage> VaultService<S> {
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
        let mut bucket_records = P3dBucketAccArena {
            spans: Vec::with_capacity(cfg.chains.len()),
            arena: String::with_capacity(cfg.chains.len().saturating_mul(10)),
        };
        let mut saw_pipe_primary = false;
        for b_idx in 0..p3d_buckets {
            cfg.p3d_meta
                .for_each_accession_in_bucket(b_idx, |p3d_seq_id, acc| {
                    let idx = p3d_seq_id.get() as usize;
                    let (Some(chain_id), Some(span_len)) = (
                        (idx < cfg.chains.len())
                            .then(|| P3dChainId::new(p3d_seq_id.get()))
                            .flatten(),
                        cfg.chains
                            .get(idx)
                            .and_then(|c| NonZeroU16::new(c.span_len)),
                    ) else {
                        return;
                    };
                    if acc.starts_with("sp|") || acc.starts_with("tr|") {
                        saw_pipe_primary = true;
                        let pa = pvault_storage::p3d::AccessionDomainQuery::parse(acc);
                        bucket_records.push(chain_id, span_len, pa.bare_accession);
                        if cfg.probe_bare_stems
                            && pa.stem_without_range != pa.bare_accession
                            && cfg
                                .p3d_meta
                                .family_name_by_index(idx)
                                .is_none_or(str::is_empty)
                        {
                            bucket_records.push(chain_id, span_len, pa.stem_without_range);
                        }
                    } else {
                        bucket_records.push(chain_id, span_len, acc);
                    }
                });
        }
        let primary_only_len = bucket_records.spans.len();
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
            {
                bucket_records.push(chain_id, span_len, sec);
            }
        }
        if saw_pipe_primary || bucket_records.spans.len() > primary_only_len {
            bucket_records.sort_and_dedup();
        }

        let mut probes = Self::collect_sorted_p3d_bucket_probes(cfg, &bucket_records);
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
                        &bucket_records,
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
        bucket_records: &P3dBucketAccArena,
    ) -> Vec<P3dBucketProbe> {
        const PRIMARY_BUCKETS_PER_TASK: usize = 64;

        let mut probes: Vec<P3dBucketProbe> = bucket_records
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
                    let acc = bucket_records.acc_str(*span);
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
        bucket_records: &P3dBucketAccArena,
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

        let Some(&span) = bucket_records.spans.get(probe.p3d_item_idx as usize) else {
            return;
        };
        let acc = bucket_records.acc_str(span);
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
                            cursors.anchoring,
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
        anchoring: UniRefAnchoringPolicy,
        out: &mut Vec<P3dJoinEntry>,
    ) {
        if span_len == 0 {
            return;
        }
        match anchoring {
            UniRefAnchoringPolicy::Deferred => {
                out.push(P3dJoinEntry::unanchored(sid.get(), chain_id));
            }
            UniRefAnchoringPolicy::Immediate => {
                if let Some(e) = self.reader.seq_entry(sid).filter(|e| e.seq_len > 0) {
                    let slen = if e.seq_len == span_len { e.seq_len } else { 0 };
                    out.push(P3dJoinEntry::anchored(sid.get(), chain_id, 0, slen));
                }
            }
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
struct P3dChainAccSpan {
    chain_id: P3dChainId,
    span_len: NonZeroU16,
    acc_start: u32,
    acc_len: NonZeroU16,
}

const _: () = assert!(core::mem::size_of::<Option<P3dChainAccSpan>>() == 12);

struct P3dBucketAccArena {
    spans: Vec<P3dChainAccSpan>,
    arena: String,
}

impl P3dBucketAccArena {
    #[inline]
    fn push(&mut self, chain_id: P3dChainId, span_len: NonZeroU16, acc: &str) {
        if let Ok(acc_u16) = u16::try_from(acc.len())
            && let Some(acc_len) = NonZeroU16::new(acc_u16)
            && let Ok(acc_start) = u32::try_from(self.arena.len())
        {
            self.arena.push_str(acc);
            self.spans.push(P3dChainAccSpan {
                chain_id,
                span_len,
                acc_start,
                acc_len,
            });
        }
    }

    fn sort_and_dedup(&mut self) {
        let Self { spans, arena } = self;
        let arena_ref = arena.as_str();
        spans.par_sort_unstable_by(|a, b| {
            let sa = &arena_ref
                [a.acc_start as usize..(a.acc_start as usize) + usize::from(a.acc_len.get())];
            let sb = &arena_ref
                [b.acc_start as usize..(b.acc_start as usize) + usize::from(b.acc_len.get())];
            sa.cmp(sb).then_with(|| a.chain_id.cmp(&b.chain_id))
        });
        spans.dedup_by(|a, b| {
            a.chain_id == b.chain_id
                && arena_ref
                    [a.acc_start as usize..(a.acc_start as usize) + usize::from(a.acc_len.get())]
                    == arena_ref[b.acc_start as usize
                        ..(b.acc_start as usize) + usize::from(b.acc_len.get())]
        });
    }

    #[inline]
    fn acc_str(&self, span: P3dChainAccSpan) -> &str {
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
