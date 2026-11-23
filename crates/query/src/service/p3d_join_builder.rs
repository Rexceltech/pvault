//! Cross-Vault `.p3d <-> .pvault` Sorted Bucket Probe Sweep & 1D Anchoring Builder (`pvault_query::service::p3d_join_builder`).
//!
//! Collects primary and secondary `.p3d` chain accessions into a contiguous 1D string arena
//! ([`P3dBucketAccArena`]), maps them to `.pvault` accession/stem buckets, executes a parallel
//! monotonic bucket probe sweep, and anchors subfragment 1D coordinate windows.

use super::{
    P3dJoinEntry, P3dSliceSummaries, RawSlice3dSummary, SLICE_FLAG_HAS_DSSP,
    SLICE_FLAG_HAS_QUALITY, SLICE_PLDDT_UNAVAILABLE, VaultService,
};
use core::num::{NonZeroU16, NonZeroU32};
use pvault_core::types::{
    P3dChainId, PolymerGapRun, RawP3dChainEntry, Residue, SecondaryStructure, SeqHash64, SeqId,
    SoaStructure3dView, StructureSource,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, ChainHomologyMatchInput, CrossTableJoinKey, P3dCanonicalSpan,
    certify_homologous_chain_window_with_segments,
};
use rayon::prelude::*;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Stage1AnchorState {
    /// Full-origin non-experimental gap-free chain (`chain.span_start == 0 && !is_experimental && gap_runs.is_empty()`):
    /// directly certified as `EXACT_1D_EQUIV` at `cand_local_s0` with zero `.pvpack` decode.
    VerifiedExact1dEquiv,
    /// Candidate requiring Stage 2 `certify_homologous_chain_window` homology verification
    /// (with optional explicit canonical `ACC/s1-e1` domain bounds).
    NeedsStage2Verify {
        explicit_domain: Option<(NonZeroU16, NonZeroU16)>,
    },
}

impl Stage1AnchorState {
    #[inline]
    const fn needs_stage2(self) -> bool {
        matches!(self, Self::NeedsStage2Verify { .. })
    }

    #[inline]
    const fn explicit_domain(self) -> Option<(NonZeroU16, NonZeroU16)> {
        match self {
            Self::VerifiedExact1dEquiv => None,
            Self::NeedsStage2Verify { explicit_domain } => explicit_domain,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) struct Stage1JoinCandidate {
    pub(super) pvault_seq_id: u32,
    pub(super) chain_id: P3dChainId,
    pub(super) cand_local_s0: u16,
    pub(super) expected_len: u16,
    pub(super) state: Stage1AnchorState,
}

impl Stage1JoinCandidate {
    #[inline]
    pub(super) const fn state_sort_rank(self) -> u8 {
        match self.state {
            Stage1AnchorState::VerifiedExact1dEquiv => 0,
            Stage1AnchorState::NeedsStage2Verify {
                explicit_domain: Some(_),
            } => 1,
            Stage1AnchorState::NeedsStage2Verify {
                explicit_domain: None,
            } => 2,
        }
    }

    #[inline]
    const fn into_direct_entry(self) -> Option<P3dJoinEntry> {
        match self.state {
            Stage1AnchorState::VerifiedExact1dEquiv => Some(P3dJoinEntry::exact_1d_equiv(
                self.pvault_seq_id,
                self.chain_id,
                self.cand_local_s0,
                self.expected_len,
            )),
            Stage1AnchorState::NeedsStage2Verify { .. } => None,
        }
    }
}

impl<S: VaultStorage> VaultService<S> {
    fn collect_pvault_matches_for_stem_with_target(
        &self,
        cursor: &mut pvault_storage::metadata::SortedStemJoinCursor<'_>,
        probe_prefix: &str,
        probe: P3dChainJoinProbe<'_>,
        out: &mut Vec<Stage1JoinCandidate>,
    ) {
        let Some(chain_span) = P3dCanonicalSpan::from_raw(probe.span_start, probe.span_len) else {
            return;
        };
        let has_gaps = !probe.gap_runs.is_empty();
        let needs_verify = probe.span_start > 0 || probe.is_experimental || has_gaps;
        cursor.scan_stem_matches(probe_prefix, probe.limit, |stem_entry| {
            let pvault_seq_id = stem_entry.seq_id;
            let Some(entry) = self.reader.seq_entry(pvault_seq_id) else {
                return;
            };
            if entry.seq_len == 0 {
                return;
            }
            let pa = stem_entry.to_domain_query();
            let acc_matches = match probe.match_mode {
                StemMatchMode::ExactStemWithoutRange => pa.stem_without_range == probe.target_acc,
                StemMatchMode::StemOrBareAccession => {
                    pa.stem_without_range == probe.target_acc
                        || pa.bare_accession == probe.target_acc
                }
            };
            if !acc_matches {
                return;
            }
            if let Some((s1, e1)) = pa.domain_range_1based {
                if !needs_verify
                    && let Some(local_range) =
                        chain_span.translate_1based_inclusive_with_gaps(probe.gap_runs, s1, e1)
                    && local_range.len() == usize::from(entry.seq_len)
                    && let Ok(cand_local_s0) = u16::try_from(local_range.start)
                {
                    out.push(Stage1JoinCandidate {
                        pvault_seq_id: pvault_seq_id.get(),
                        chain_id: probe.chain_id,
                        cand_local_s0,
                        expected_len: entry.seq_len,
                        state: Stage1AnchorState::VerifiedExact1dEquiv,
                    });
                    return;
                }
                out.push(Stage1JoinCandidate {
                    pvault_seq_id: pvault_seq_id.get(),
                    chain_id: probe.chain_id,
                    cand_local_s0: 0,
                    expected_len: entry.seq_len,
                    state: Stage1AnchorState::NeedsStage2Verify {
                        explicit_domain: Some((s1, e1)),
                    },
                });
            } else if !needs_verify && entry.seq_len == probe.span_len {
                out.push(Stage1JoinCandidate {
                    pvault_seq_id: pvault_seq_id.get(),
                    chain_id: probe.chain_id,
                    cand_local_s0: 0,
                    expected_len: entry.seq_len,
                    state: Stage1AnchorState::VerifiedExact1dEquiv,
                });
            } else {
                out.push(Stage1JoinCandidate {
                    pvault_seq_id: pvault_seq_id.get(),
                    chain_id: probe.chain_id,
                    cand_local_s0: 0,
                    expected_len: entry.seq_len,
                    state: Stage1AnchorState::NeedsStage2Verify {
                        explicit_domain: None,
                    },
                });
            }
        });
    }

    pub(super) fn sweep_target_bucket_sorted_p3d_probes(
        &self,
        cfg: P3dSortedProbeSweepConfig<'_>,
    ) -> Vec<Stage1JoinCandidate> {
        const PROBES_PER_SWEEP_TASK: usize = 16_384;

        let bucket_records = Self::build_p3d_bucket_acc_arena(cfg);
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

    fn push_primary_p3d_acc_record(
        cfg: P3dSortedProbeSweepConfig<'_>,
        p3d_seq_id: SeqId,
        acc: &str,
        bucket_records: &mut P3dBucketAccArena,
        saw_pipe_primary: &mut bool,
    ) {
        let idx = p3d_seq_id.get() as usize;
        let (Some(chain_id), Some(chain_entry)) = (
            (idx < cfg.chains.len())
                .then(|| P3dChainId::new(p3d_seq_id.get()))
                .flatten(),
            cfg.chains.get(idx),
        ) else {
            return;
        };
        let Some(span_len) = NonZeroU16::new(chain_entry.span_len) else {
            return;
        };
        let is_experimental = cfg
            .soa_3d
            .source(idx)
            .is_some_and(StructureSource::is_experimental)
            || !cfg.soa_3d.chain_gap_runs(idx).is_empty()
            || !cfg.soa_3d.chain_ref_segments(idx).is_empty();
        if acc.starts_with("sp|") || acc.starts_with("tr|") {
            *saw_pipe_primary = true;
            let pa = pvault_storage::p3d::AccessionDomainQuery::parse(acc);
            bucket_records.push(
                chain_id,
                chain_entry.span_start,
                span_len,
                is_experimental,
                pa.bare_accession,
            );
            if cfg.probe_bare_stems
                && pa.stem_without_range != pa.bare_accession
                && cfg
                    .p3d_meta
                    .family_name_by_index(idx)
                    .is_none_or(str::is_empty)
            {
                bucket_records.push(
                    chain_id,
                    chain_entry.span_start,
                    span_len,
                    is_experimental,
                    pa.stem_without_range,
                );
            }
        } else {
            bucket_records.push(
                chain_id,
                chain_entry.span_start,
                span_len,
                is_experimental,
                acc,
            );
            if let Some(rest) = acc.strip_prefix("AF-").or_else(|| acc.strip_prefix("af-")) {
                let af_ac = rest.split('-').next().unwrap_or("");
                if !af_ac.is_empty() && af_ac != acc {
                    *saw_pipe_primary = true;
                    bucket_records.push(
                        chain_id,
                        chain_entry.span_start,
                        span_len,
                        is_experimental,
                        af_ac,
                    );
                }
            }
        }
    }

    fn build_p3d_bucket_acc_arena(cfg: P3dSortedProbeSweepConfig<'_>) -> P3dBucketAccArena {
        let p3d_buckets = cfg.p3d_meta.bucket_count();
        let mut bucket_records = P3dBucketAccArena {
            spans: Vec::with_capacity(cfg.chains.len()),
            arena: String::with_capacity(cfg.chains.len().saturating_mul(10)),
        };
        let mut saw_pipe_primary = false;
        for b_idx in 0..p3d_buckets {
            cfg.p3d_meta
                .for_each_accession_in_bucket(b_idx, |p3d_seq_id, acc| {
                    Self::push_primary_p3d_acc_record(
                        cfg,
                        p3d_seq_id,
                        acc,
                        &mut bucket_records,
                        &mut saw_pipe_primary,
                    );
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
                let is_experimental = cfg
                    .soa_3d
                    .source(idx)
                    .is_some_and(StructureSource::is_experimental)
                    || !cfg.soa_3d.chain_gap_runs(idx).is_empty()
                    || !cfg.soa_3d.chain_ref_segments(idx).is_empty();
                bucket_records.push(
                    chain_id,
                    cfg.chains[idx].span_start,
                    span_len,
                    is_experimental,
                    sec,
                );
            }
        }
        for acc_entry in cfg.soa_3d.ref_seq_sub_arena().acc_index() {
            let idx = acc_entry.chain_id as usize;
            let len = acc_entry
                .ref_accession
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(16);
            let acc_str = core::str::from_utf8(&acc_entry.ref_accession[..len]).unwrap_or("");
            if idx < cfg.chains.len()
                && !acc_str.is_empty()
                && let Some(chain_id) = P3dChainId::new(acc_entry.chain_id)
                && let Some(span_len) = NonZeroU16::new(cfg.chains[idx].span_len)
            {
                bucket_records.push(
                    chain_id,
                    cfg.chains[idx].span_start,
                    span_len,
                    true,
                    acc_str,
                );
            }
        }
        if saw_pipe_primary || bucket_records.spans.len() > primary_only_len {
            bucket_records.sort_and_dedup();
        }
        bucket_records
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
                        let b = u32::try_from(
                            cfg.pvault_meta.find_candidate_bucket_by_stem(&uniref_buf),
                        )
                        .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::UniRef100,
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
                            role: P3dProbeRole::SpPipe,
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
                            role: P3dProbeRole::TrPipe,
                        });
                    }
                    if cfg.probe_bare_stems {
                        let b = u32::try_from(cfg.pvault_meta.find_candidate_bucket_by_stem(acc))
                            .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::Bare,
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
                        role: P3dProbeRole::Secondary,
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
        out: &mut Vec<Stage1JoinCandidate>,
    ) {
        if matches!(probe.role, P3dProbeRole::Secondary) {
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
            if let Some(chain_entry) = cfg.chains.get(idx)
                && let Some(secc) = cursors.sec_cursor.as_mut()
            {
                let gap_runs = cfg.soa_3d.chain_gap_runs(idx);
                let is_experimental = cfg
                    .soa_3d
                    .source(idx)
                    .is_some_and(StructureSource::is_experimental)
                    || !gap_runs.is_empty()
                    || !cfg.soa_3d.chain_ref_segments(idx).is_empty();
                let join_probe = P3dChainJoinProbe {
                    target_acc: sec,
                    match_mode: StemMatchMode::StemOrBareAccession,
                    span_start: chain_entry.span_start,
                    span_len: chain_entry.span_len,
                    is_experimental,
                    gap_runs,
                    chain_id,
                    limit: cfg.limit,
                };
                self.collect_pvault_matches_for_stem_with_target(secc, sec, join_probe, out);
            }
            return;
        }

        let Some(&span) = bucket_records.spans.get(probe.p3d_item_idx as usize) else {
            return;
        };
        let acc = bucket_records.acc_str(span);
        let join_probe = P3dChainJoinProbe {
            target_acc: acc,
            match_mode: StemMatchMode::StemOrBareAccession,
            span_start: span.span_start,
            span_len: span.span_len.get(),
            is_experimental: span.is_experimental,
            gap_runs: cfg.soa_3d.chain_gap_runs(span.chain_id.get() as usize),
            chain_id: span.chain_id,
            limit: cfg.limit,
        };
        match probe.role {
            P3dProbeRole::UniRef100 => {
                if let Some(uc) = cursors.uniref_cursor.as_mut() {
                    cursors.uniref_probe.clear();
                    cursors.uniref_probe.push_str("UniRef100_");
                    cursors.uniref_probe.push_str(acc);
                    let uniref_join_probe = P3dChainJoinProbe {
                        match_mode: StemMatchMode::ExactStemWithoutRange,
                        ..join_probe
                    };
                    self.collect_pvault_matches_for_stem_with_target(
                        uc,
                        &cursors.uniref_probe,
                        uniref_join_probe,
                        out,
                    );
                }
            }
            P3dProbeRole::SpPipe => {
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
            P3dProbeRole::TrPipe => {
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
            P3dProbeRole::Bare => {
                if let Some(sc) = cursors.stem_cursor.as_mut() {
                    self.collect_pvault_matches_for_stem_with_target(sc, acc, join_probe, out);
                }
            }
            P3dProbeRole::Secondary => {}
        }
    }

    pub(super) fn anchor_p3d_join_entries(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        chains: &[RawP3dChainEntry],
        candidates: &[Stage1JoinCandidate],
    ) -> Vec<P3dJoinEntry> {
        const CHUNK_SIZE: usize = 4_096;

        if !candidates.iter().any(|c| c.state.needs_stage2()) {
            return candidates
                .iter()
                .copied()
                .filter_map(Stage1JoinCandidate::into_direct_entry)
                .collect();
        }
        let _seq_guard = (candidates.len() > 16_384)
            .then(|| pvault_storage::ScopedSequentialGuard::member_deltas(self.reader.storage()));
        let p3d_table = p3d.packed_residue_table();
        let soa_3d = p3d.index_view().soa_3d();
        let ctx = Stage2AnchorContext {
            chains,
            soa_3d: &soa_3d,
            p3d_table: p3d_table.as_ref(),
        };
        if candidates.len() > CHUNK_SIZE {
            candidates
                .par_chunks(CHUNK_SIZE)
                .flat_map_iter(|chunk| self.anchor_p3d_join_chunk(chunk, ctx))
                .collect()
        } else {
            self.anchor_p3d_join_chunk(candidates, ctx)
        }
    }

    pub(super) fn append_small_vault_certified_seq_hash_joins(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        chains: &[RawP3dChainEntry],
        matched_pairs: &mut Vec<P3dJoinEntry>,
    ) {
        let Some(table) = p3d.packed_residue_table() else {
            return;
        };
        let soa_3d = p3d.index_view().soa_3d();
        let num_seqs = self.reader.metadata().num_seqs();
        let mut scratch = Stage2DecodeScratch::default();
        let mut added = false;

        let mut already_joined = roaring::RoaringBitmap::new();
        for e in matched_pairs.iter() {
            already_joined.insert(e.pvault_seq_id);
        }

        for raw_sid in 0..num_seqs {
            if already_joined.contains(raw_sid) {
                continue;
            }
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            let Some(se) = self.reader.seq_entry(sid) else {
                continue;
            };
            if se.seq_len == 0 || !scratch.ensure_decoded(&self.reader, sid, se.seq_len) {
                continue;
            }
            let hash = SeqHash64::compute(&scratch.seq_residues);
            let hash_cids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(hash));
            if hash_cids.is_empty() {
                continue;
            }
            let acc_owned = self.reader.metadata().get_accession(sid).ok();
            let parsed_acc = acc_owned.as_deref().map(AccessionDomainQuery::parse);
            let explicit_domain = parsed_acc.and_then(|pa| pa.domain_range_1based);
            let target_bare_acc = parsed_acc.map(|pa| pa.bare_accession);
            for cid in hash_cids {
                if matched_pairs
                    .iter()
                    .any(|e| e.pvault_seq_id == raw_sid && e.chain_id == cid)
                {
                    continue;
                }
                let c_idx = cid.get() as usize;
                let Some(chain) = chains.get(c_idx) else {
                    continue;
                };
                let Some(slice) = table.resolve_residue_slice(cid, 0, chain.span_len) else {
                    continue;
                };
                if !slice.unpack_into(&mut scratch.chain_residues) {
                    continue;
                }
                let gap_runs = soa_3d.chain_gap_runs(c_idx);
                let is_experimental = soa_3d
                    .source(c_idx)
                    .is_some_and(StructureSource::is_experimental);
                if let Some(certified) = certify_homologous_chain_window_with_segments(
                    ChainHomologyMatchInput {
                        target_seq: &scratch.seq_residues,
                        explicit_domain_1based: explicit_domain,
                        chain_residues: &scratch.chain_residues,
                        chain_span_start_0based: chain.span_start,
                        chain_gap_runs: gap_runs,
                        is_experimental,
                    },
                    soa_3d.chain_ref_segments(c_idx),
                    target_bare_acc,
                ) {
                    matched_pairs.push(P3dJoinEntry::from_certified(raw_sid, cid, certified));
                    added = true;
                }
            }
        }
        if added {
            matched_pairs.sort_unstable_by_key(|e| (e.pvault_seq_id, e.chain_id.get()));
            matched_pairs
                .dedup_by(|a, b| a.pvault_seq_id == b.pvault_seq_id && a.chain_id == b.chain_id);
        }
    }

    fn anchor_p3d_join_chunk(
        &self,
        chunk: &[Stage1JoinCandidate],
        ctx: Stage2AnchorContext<'_>,
    ) -> Vec<P3dJoinEntry> {
        let mut out = Vec::with_capacity(chunk.len());
        let mut scratch = Stage2DecodeScratch::default();

        for &cand in chunk {
            if let Some(direct) = cand.into_direct_entry() {
                out.push(direct);
                continue;
            }
            if let Some(entry) = self.resolve_stage2_join_candidate(cand, ctx, &mut scratch) {
                out.push(entry);
            }
        }
        out
    }

    fn resolve_stage2_join_candidate(
        &self,
        cand: Stage1JoinCandidate,
        ctx: Stage2AnchorContext<'_>,
        scratch: &mut Stage2DecodeScratch,
    ) -> Option<P3dJoinEntry> {
        let c_idx = cand.chain_id.get() as usize;
        let seq_id = SeqId::new(cand.pvault_seq_id)?;
        let chain = ctx.chains.get(c_idx)?;
        let pv_entry = self.reader.seq_entry(seq_id)?;
        if pv_entry.seq_len == 0 || chain.span_len == 0 {
            return None;
        }
        let table = ctx.p3d_table?;
        if !scratch.ensure_decoded(&self.reader, seq_id, pv_entry.seq_len) {
            return None;
        }
        let slice = table.resolve_residue_slice(cand.chain_id, 0, chain.span_len)?;
        if !slice.unpack_into(&mut scratch.chain_residues) {
            return None;
        }
        let gap_runs = ctx.soa_3d.chain_gap_runs(c_idx);
        let ref_segs = ctx.soa_3d.chain_ref_segments(c_idx);
        let is_experimental = ctx
            .soa_3d
            .source(c_idx)
            .is_some_and(StructureSource::is_experimental);
        let acc_owned = (!ref_segs.is_empty())
            .then(|| self.reader.metadata().get_accession(seq_id).ok())
            .flatten();
        let target_bare_acc = acc_owned
            .as_deref()
            .map(|a| AccessionDomainQuery::parse(a).bare_accession);
        let certified = certify_homologous_chain_window_with_segments(
            ChainHomologyMatchInput {
                target_seq: &scratch.seq_residues,
                explicit_domain_1based: cand.state.explicit_domain(),
                chain_residues: &scratch.chain_residues,
                chain_span_start_0based: chain.span_start,
                chain_gap_runs: gap_runs,
                is_experimental,
            },
            ref_segs,
            target_bare_acc,
        )?;
        Some(P3dJoinEntry::from_certified(
            cand.pvault_seq_id,
            cand.chain_id,
            certified,
        ))
    }

    /// Computes slice-local [`RawSlice3dSummary`] records for all `matched_pairs` on
    /// `VaultEntityKind::DomainSlice` vaults (`INV-P3DJOIN-V9-SLICE-SUMMARY-1`,
    /// `INV-P3DJOIN-V9-MODALITY-PURITY-3`).
    ///
    /// Full-chain entries (`chain_start_0based == 0 && chain_atom_len == chain.span_len`) fast-path
    /// directly from `soa_3d` with zero `.p3d.pack` reads; sub-chain slices group by ascending
    /// `chain_id` so each distinct parent chain's `State 0` `AnchoredTorsionFrame` is loaded at most once.
    pub(super) fn build_domain_slice_summaries(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        chains: &[RawP3dChainEntry],
        soa_3d: &SoaStructure3dView<'_>,
        matched_pairs: &[P3dJoinEntry],
    ) -> P3dSliceSummaries {
        let mut summaries = vec![RawSlice3dSummary::UNAVAILABLE; matched_pairs.len()];
        let mut sub_chain_tasks: Vec<(u32, u32)> = Vec::new();
        for (entry_idx, entry) in matched_pairs.iter().enumerate() {
            let c_idx = entry.chain_id.get() as usize;
            let Some(chain) = chains.get(c_idx) else {
                continue;
            };
            if entry.chain_start_0based == 0 && entry.chain_atom_len == chain.span_len {
                summaries[entry_idx] = summarize_full_chain_from_soa(soa_3d, c_idx);
            } else if let Ok(idx_u32) = u32::try_from(entry_idx) {
                sub_chain_tasks.push((entry.chain_id.get(), idx_u32));
            }
        }
        if !sub_chain_tasks.is_empty() {
            if sub_chain_tasks.len() > 4_096 {
                sub_chain_tasks.par_sort_unstable();
            } else {
                sub_chain_tasks.sort_unstable();
            }
            let mut groups: Vec<(u32, usize, usize)> = Vec::new();
            let mut pos = 0usize;
            while pos < sub_chain_tasks.len() {
                let cid_raw = sub_chain_tasks[pos].0;
                let mut end = pos + 1;
                while end < sub_chain_tasks.len() && sub_chain_tasks[end].0 == cid_raw {
                    end += 1;
                }
                groups.push((cid_raw, pos, end));
                pos = end;
            }
            let computed: Vec<(u32, RawSlice3dSummary)> = groups
                .par_iter()
                .flat_map_iter(|&(cid_raw, g_start, g_end)| {
                    let mut local = Vec::with_capacity(g_end - g_start);
                    let Some(chain_id) = P3dChainId::new(cid_raw) else {
                        return local;
                    };
                    let Ok((frame, _mean_q, src)) = p3d.load_state0_frame(chain_id) else {
                        return local;
                    };
                    let is_experimental = src.is_experimental();
                    let dssp_override =
                        super::p3d_join_v10::resolve_parent_kabsch_sander_dssp_states(
                            p3d, soa_3d, chain_id, &frame,
                        );
                    for &(_, entry_idx_u32) in &sub_chain_tasks[g_start..g_end] {
                        let entry = matched_pairs[entry_idx_u32 as usize];
                        let s = summarize_slice_from_frame_with_dssp(
                            &frame,
                            dssp_override.as_deref(),
                            entry.chain_start_0based,
                            entry.chain_atom_len,
                            is_experimental,
                        );
                        local.push((entry_idx_u32, s));
                    }
                    local
                })
                .collect();
            for (entry_idx_u32, summary) in computed {
                summaries[entry_idx_u32 as usize] = summary;
            }
        }
        P3dSliceSummaries::from_boxed(summaries.into_boxed_slice())
    }
}

#[inline]
fn summarize_full_chain_from_soa(
    soa_3d: &SoaStructure3dView<'_>,
    c_idx: usize,
) -> RawSlice3dSummary {
    let mut summary = RawSlice3dSummary::UNAVAILABLE;
    let h = soa_3d.helix_pct_q(c_idx);
    let s = soa_3d.sheet_pct_q(c_idx);
    let c = soa_3d.coil_pct_q(c_idx);
    if h <= 200 && s <= 200 && c <= 200 {
        summary.helix_pct_q = h;
        summary.sheet_pct_q = s;
        summary.coil_pct_q = c;
        summary.flags |= SLICE_FLAG_HAS_DSSP;
    }
    if let (Some(mean_p), Some(min_p)) = (
        soa_3d.predicted_mean_plddt_at(c_idx),
        soa_3d.predicted_min_plddt_at(c_idx),
    ) {
        summary.mean_plddt_u8 = mean_p;
        summary.min_plddt_u8 = min_p;
        summary.flags |= SLICE_FLAG_HAS_QUALITY;
    } else if let (Some(mean_b), Some(max_b)) = (
        soa_3d.experimental_mean_bfactor_half_at(c_idx),
        soa_3d.experimental_max_bfactor_half_at(c_idx),
    ) {
        summary.mean_bfactor_half_u8 = mean_b;
        summary.max_bfactor_half_u8 = max_b;
        summary.flags |= SLICE_FLAG_HAS_QUALITY;
    }
    summary
}

#[cfg(test)]
pub(super) fn summarize_slice_from_frame(
    frame: &pvault_3d::nerf::AnchoredTorsionFrame,
    chain_start_0based: u16,
    chain_atom_len: u16,
    is_experimental: bool,
) -> RawSlice3dSummary {
    summarize_slice_from_frame_with_dssp(
        frame,
        None,
        chain_start_0based,
        chain_atom_len,
        is_experimental,
    )
}

fn summarize_slice_from_frame_with_dssp(
    frame: &pvault_3d::nerf::AnchoredTorsionFrame,
    dssp_states: Option<&[SecondaryStructure]>,
    chain_start_0based: u16,
    chain_atom_len: u16,
    is_experimental: bool,
) -> RawSlice3dSummary {
    let start = usize::from(chain_start_0based);
    let len = usize::from(chain_atom_len);
    let Some(end) = start.checked_add(len) else {
        return RawSlice3dSummary::UNAVAILABLE;
    };
    if len == 0 || end > frame.torsions.len() {
        return RawSlice3dSummary::UNAVAILABLE;
    }
    let mut helix = 0u32;
    let mut sheet = 0u32;
    let mut coil = 0u32;
    if let Some(states) = dssp_states.and_then(|s| s.get(start..end)) {
        for &st in states {
            match st {
                SecondaryStructure::Helix => helix += 1,
                SecondaryStructure::Sheet => sheet += 1,
                SecondaryStructure::Loop | SecondaryStructure::Turn => coil += 1,
            }
        }
    } else {
        for t in &frame.torsions[start..end] {
            match t.secondary_structure() {
                SecondaryStructure::Helix => helix += 1,
                SecondaryStructure::Sheet => sheet += 1,
                SecondaryStructure::Loop | SecondaryStructure::Turn => coil += 1,
            }
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "Slice length and secondary-structure counts <= u16::MAX (65,535) are exact in f32 (24-bit mantissa)"
    )]
    let (h_pct, s_pct, c_pct) = {
        let n = len as f32;
        (
            (helix as f32 * 100.0) / n,
            (sheet as f32 * 100.0) / n,
            (coil as f32 * 100.0) / n,
        )
    };
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Secondary-structure percentages scaled by 2.0 are clamped to [0.0, 200.0] before casting to u8"
    )]
    let mut summary = RawSlice3dSummary {
        helix_pct_q: (h_pct * 2.0).round().clamp(0.0, 200.0) as u8,
        sheet_pct_q: (s_pct * 2.0).round().clamp(0.0, 200.0) as u8,
        coil_pct_q: (c_pct * 2.0).round().clamp(0.0, 200.0) as u8,
        mean_plddt_u8: SLICE_PLDDT_UNAVAILABLE,
        min_plddt_u8: SLICE_PLDDT_UNAVAILABLE,
        mean_bfactor_half_u8: 0,
        max_bfactor_half_u8: 0,
        flags: SLICE_FLAG_HAS_DSSP,
    };
    if let Some(q_slice) = frame.quality_q.get(start..end) {
        apply_slice_quality_stats(q_slice, is_experimental, &mut summary);
    }
    summary
}

fn apply_slice_quality_stats(
    q_slice: &[u8],
    is_experimental: bool,
    summary: &mut RawSlice3dSummary,
) {
    if is_experimental {
        let mut pos_sum = 0u64;
        let mut pos_count = 0u64;
        let mut max_q = 0u8;
        for &q in q_slice {
            if q > 0 {
                pos_sum += u64::from(q);
                pos_count += 1;
                max_q = max_q.max(q);
            }
        }
        if pos_count > 0 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "pos_sum <= 65,535 * 255 (< 2^24) and pos_count <= 65,535 are exact in f64"
            )]
            let mean_half = (pos_sum as f64 / pos_count as f64)
                .round()
                .clamp(1.0, 255.0);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "mean_half is clamped to [1.0, 255.0] before casting to u8"
            )]
            {
                summary.mean_bfactor_half_u8 = mean_half as u8;
            }
            summary.max_bfactor_half_u8 = max_q;
            summary.flags |= SLICE_FLAG_HAS_QUALITY;
        }
        return;
    }
    let mut sum = 0u64;
    let mut count = 0u64;
    let mut min_q = 100u8;
    for &q in q_slice {
        if q <= 100 {
            sum += u64::from(q);
            count += 1;
            min_q = min_q.min(q);
        }
    }
    if count > 0 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "sum <= 65,535 * 100 (< 2^23) and count <= 65,535 are exact in f64"
        )]
        let mean_p = (sum as f64 / count as f64).round().clamp(0.0, 100.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "mean_p is clamped to [0.0, 100.0] before casting to u8"
        )]
        {
            summary.mean_plddt_u8 = mean_p as u8;
        }
        summary.min_plddt_u8 = min_q;
        summary.flags |= SLICE_FLAG_HAS_QUALITY;
    }
}

#[derive(Copy, Clone)]
struct Stage2AnchorContext<'a> {
    chains: &'a [RawP3dChainEntry],
    soa_3d: &'a SoaStructure3dView<'a>,
    p3d_table: Option<&'a pvault_storage::p3d::P3dPackedResidueTable<'a>>,
}

struct Stage2DecodeScratch {
    cluster_cache: Option<(
        pvault_core::types::ClusterId,
        crate::reader::CentroidProfile,
        bytes::Bytes,
    )>,
    decoded_seq_id: Option<u32>,
    seq_residues: Vec<Residue>,
    chain_residues: Vec<Residue>,
}

impl Default for Stage2DecodeScratch {
    fn default() -> Self {
        Self {
            cluster_cache: None,
            decoded_seq_id: None,
            seq_residues: Vec::with_capacity(512),
            chain_residues: Vec::with_capacity(512),
        }
    }
}

impl Stage2DecodeScratch {
    fn ensure_decoded<S: VaultStorage>(
        &mut self,
        reader: &crate::reader::VaultReader<S>,
        seq_id: SeqId,
        expected_len: u16,
    ) -> bool {
        let raw_id = seq_id.get();
        let ok = if self.decoded_seq_id == Some(raw_id) {
            true
        } else if reader
            .decode_sequence_with_cluster_cache(
                seq_id,
                &mut self.cluster_cache,
                &mut self.seq_residues,
            )
            .is_ok()
        {
            self.decoded_seq_id = Some(raw_id);
            true
        } else {
            false
        };
        ok && self.seq_residues.len() == usize::from(expected_len)
    }
}

#[derive(Copy, Clone, Debug)]
struct P3dChainAccSpan {
    chain_id: P3dChainId,
    acc_start: u32,
    span_start: u16,
    span_len: NonZeroU16,
    acc_len: NonZeroU16,
    is_experimental: bool,
}

const _: () = assert!(core::mem::size_of::<Option<P3dChainAccSpan>>() == 16);

struct P3dBucketAccArena {
    spans: Vec<P3dChainAccSpan>,
    arena: String,
}

impl P3dBucketAccArena {
    #[inline]
    fn push(
        &mut self,
        chain_id: P3dChainId,
        span_start: u16,
        span_len: NonZeroU16,
        is_experimental: bool,
        acc: &str,
    ) {
        if let Ok(acc_u16) = u16::try_from(acc.len())
            && let Some(acc_len) = NonZeroU16::new(acc_u16)
            && let Ok(acc_start) = u32::try_from(self.arena.len())
        {
            self.arena.push_str(acc);
            self.spans.push(P3dChainAccSpan {
                chain_id,
                acc_start,
                span_start,
                span_len,
                acc_len,
                is_experimental,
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

#[derive(Copy, Clone)]
pub(super) struct P3dSortedProbeSweepConfig<'a> {
    pub(super) p3d_meta: &'a pvault_storage::metadata::MetadataIndex,
    pub(super) pvault_meta: &'a pvault_storage::metadata::MetadataIndex,
    pub(super) chains: &'a [RawP3dChainEntry],
    pub(super) soa_3d: &'a SoaStructure3dView<'a>,
    pub(super) probe_uniref: bool,
    pub(super) pipe_presence: pvault_storage::metadata::UniProtPipePrefixPresence,
    pub(super) probe_bare_stems: bool,
    pub(super) exclusively_uniref100: bool,
    pub(super) limit: NonZeroU32,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum StemMatchMode {
    ExactStemWithoutRange = 0,
    StemOrBareAccession = 1,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum P3dProbeRole {
    UniRef100 = 1,
    SpPipe = 2,
    TrPipe = 3,
    Bare = 4,
    Secondary = 5,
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
    match_mode: StemMatchMode,
    span_start: u16,
    span_len: u16,
    is_experimental: bool,
    gap_runs: &'a [PolymerGapRun],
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
        }
    }
}
