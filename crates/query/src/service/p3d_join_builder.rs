//! Cross-Vault `.p3d <-> .pvault` Sorted Bucket Probe Sweep & 1D Anchoring Builder (`pvault_query::service::p3d_join_builder`).
//!
//! Collects primary and secondary `.p3d` chain accessions into a contiguous 1D string arena
//! ([`P3dBucketAccArena`]), maps them to `.pvault` accession/stem buckets, executes a parallel
//! monotonic bucket probe sweep, and anchors subfragment 1D coordinate windows.

use super::VaultService;
use super::p3d_join_cache::P3dJoinEntry;
use core::num::{NonZeroU16, NonZeroU32};
use pvault_core::types::{
    P3dChainId, PolymerGapRun, RawP3dChainEntry, Residue, SeqId, SoaStructure3dView,
    StructureSource,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::P3dCanonicalSpan;
use rayon::prelude::*;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Stage1AnchorState {
    /// Full-origin non-experimental chain (`chain.span_start == 0 && !is_experimental`):
    /// directly anchored at `cand_local_s0` with zero `.pvpack` decode.
    VerifiedAnchored = 0,
    /// Explicit canonical `ACC/s1-e1` domain range requiring Stage 2 residue verification
    /// strictly at `cand_local_s0 .. cand_local_s0 + expected_len` (no `.windows` fallback).
    NeedsResidueVerifyExplicitDomain = 1,
    /// Un-ranged sequence requiring Stage 2 verification (`0..expected_len` or `.windows`).
    NeedsResidueVerifyUnranged = 2,
    /// Partial construct (`span_len < entry.seq_len`) on an un-ranged `.pvault` sequence.
    UnanchoredSubfragment = 3,
}

const _: () = assert!(core::mem::size_of::<Option<Stage1AnchorState>>() == 1);

impl Stage1AnchorState {
    #[inline]
    const fn needs_stage2(self) -> bool {
        matches!(
            self,
            Self::NeedsResidueVerifyExplicitDomain | Self::NeedsResidueVerifyUnranged
        )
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
    const fn into_direct_entry(self) -> P3dJoinEntry {
        match self.state {
            Stage1AnchorState::VerifiedAnchored => P3dJoinEntry::anchored(
                self.pvault_seq_id,
                self.chain_id,
                self.cand_local_s0,
                self.expected_len,
            ),
            Stage1AnchorState::NeedsResidueVerifyExplicitDomain
            | Stage1AnchorState::NeedsResidueVerifyUnranged
            | Stage1AnchorState::UnanchoredSubfragment => {
                P3dJoinEntry::unanchored(self.pvault_seq_id, self.chain_id)
            }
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
            if pa.stem_without_range != probe.target_acc && pa.bare_accession != probe.target_acc {
                return;
            }
            if let Some((s1, e1)) = pa.domain_range_1based {
                if let Some(local_range) =
                    chain_span.translate_1based_inclusive_with_gaps(probe.gap_runs, s1, e1)
                {
                    if local_range.len() != usize::from(entry.seq_len) {
                        return;
                    }
                    let Ok(cand_local_s0) = u16::try_from(local_range.start) else {
                        return;
                    };
                    out.push(Stage1JoinCandidate {
                        pvault_seq_id: pvault_seq_id.get(),
                        chain_id: probe.chain_id,
                        cand_local_s0,
                        expected_len: entry.seq_len,
                        state: if needs_verify {
                            Stage1AnchorState::NeedsResidueVerifyExplicitDomain
                        } else {
                            Stage1AnchorState::VerifiedAnchored
                        },
                    });
                } else if has_gaps
                    && let Some(sub_range) = chain_span.translate_1based_modeled_subspan_with_gaps(
                        probe.gap_runs,
                        s1,
                        e1,
                    )
                    && !sub_range.is_empty()
                {
                    out.push(Stage1JoinCandidate {
                        pvault_seq_id: pvault_seq_id.get(),
                        chain_id: probe.chain_id,
                        cand_local_s0: 0,
                        expected_len: 0,
                        state: Stage1AnchorState::UnanchoredSubfragment,
                    });
                }
            } else if entry.seq_len == probe.span_len {
                out.push(Stage1JoinCandidate {
                    pvault_seq_id: pvault_seq_id.get(),
                    chain_id: probe.chain_id,
                    cand_local_s0: 0,
                    expected_len: entry.seq_len,
                    state: if needs_verify {
                        Stage1AnchorState::NeedsResidueVerifyUnranged
                    } else {
                        Stage1AnchorState::VerifiedAnchored
                    },
                });
            } else if entry.seq_len < probe.span_len {
                out.push(Stage1JoinCandidate {
                    pvault_seq_id: pvault_seq_id.get(),
                    chain_id: probe.chain_id,
                    cand_local_s0: 0,
                    expected_len: entry.seq_len,
                    state: Stage1AnchorState::NeedsResidueVerifyUnranged,
                });
            } else {
                out.push(Stage1JoinCandidate {
                    pvault_seq_id: pvault_seq_id.get(),
                    chain_id: probe.chain_id,
                    cand_local_s0: 0,
                    expected_len: 0,
                    state: Stage1AnchorState::UnanchoredSubfragment,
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
                        || !cfg.soa_3d.chain_gap_runs(idx).is_empty();
                    if acc.starts_with("sp|") || acc.starts_with("tr|") {
                        saw_pipe_primary = true;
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
                let is_experimental = cfg
                    .soa_3d
                    .source(idx)
                    .is_some_and(StructureSource::is_experimental)
                    || !cfg.soa_3d.chain_gap_runs(idx).is_empty();
                bucket_records.push(
                    chain_id,
                    cfg.chains[idx].span_start,
                    span_len,
                    is_experimental,
                    sec,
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
        out: &mut Vec<Stage1JoinCandidate>,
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
            if let Some(chain_entry) = cfg.chains.get(idx)
                && let Some(secc) = cursors.sec_cursor.as_mut()
            {
                let gap_runs = cfg.soa_3d.chain_gap_runs(idx);
                let is_experimental = cfg
                    .soa_3d
                    .source(idx)
                    .is_some_and(StructureSource::is_experimental)
                    || !gap_runs.is_empty();
                let join_probe = P3dChainJoinProbe {
                    target_acc: sec,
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
            span_start: span.span_start,
            span_len: span.span_len.get(),
            is_experimental: span.is_experimental,
            gap_runs: cfg.soa_3d.chain_gap_runs(span.chain_id.get() as usize),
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
                        self.push_uniref_join_match(sid, span, cursors.anchoring, out);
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
        span: P3dChainAccSpan,
        anchoring: UniRefAnchoringPolicy,
        out: &mut Vec<Stage1JoinCandidate>,
    ) {
        let needs_verify = span.span_start > 0 || span.is_experimental;
        match anchoring {
            UniRefAnchoringPolicy::Deferred => {
                out.push(Stage1JoinCandidate {
                    pvault_seq_id: sid.get(),
                    chain_id: span.chain_id,
                    cand_local_s0: 0,
                    expected_len: 0,
                    state: Stage1AnchorState::NeedsResidueVerifyUnranged,
                });
            }
            UniRefAnchoringPolicy::Immediate => {
                let Some(e) = self.reader.seq_entry(sid).filter(|e| e.seq_len > 0) else {
                    return;
                };
                let span_len = span.span_len.get();
                let state = if e.seq_len > span_len {
                    Stage1AnchorState::UnanchoredSubfragment
                } else if e.seq_len == span_len && !needs_verify {
                    Stage1AnchorState::VerifiedAnchored
                } else {
                    Stage1AnchorState::NeedsResidueVerifyUnranged
                };
                out.push(Stage1JoinCandidate {
                    pvault_seq_id: sid.get(),
                    chain_id: span.chain_id,
                    cand_local_s0: 0,
                    expected_len: if state == Stage1AnchorState::UnanchoredSubfragment {
                        0
                    } else {
                        e.seq_len
                    },
                    state,
                });
            }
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
                .map(Stage1JoinCandidate::into_direct_entry)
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

    fn anchor_p3d_join_chunk(
        &self,
        chunk: &[Stage1JoinCandidate],
        ctx: Stage2AnchorContext<'_>,
    ) -> Vec<P3dJoinEntry> {
        let mut out = Vec::with_capacity(chunk.len());
        let mut scratch = Stage2DecodeScratch::default();

        for &cand in chunk {
            if !cand.state.needs_stage2() {
                out.push(cand.into_direct_entry());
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
        if pv_entry.seq_len > chain.span_len {
            return Some(P3dJoinEntry::unanchored(cand.pvault_seq_id, cand.chain_id));
        }
        let gap_runs = ctx.soa_3d.chain_gap_runs(c_idx);
        let has_polymer_gaps = gap_runs.iter().any(|g| g.missing_residues > 0);
        let needs_verify = chain.span_start > 0
            || !gap_runs.is_empty()
            || ctx
                .soa_3d
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental);
        if cand.state == Stage1AnchorState::NeedsResidueVerifyUnranged
            && !needs_verify
            && pv_entry.seq_len == chain.span_len
        {
            return Some(P3dJoinEntry::anchored(
                cand.pvault_seq_id,
                cand.chain_id,
                0,
                pv_entry.seq_len,
            ));
        }

        let Some(table) = ctx.p3d_table else {
            return Some(P3dJoinEntry::unanchored(cand.pvault_seq_id, cand.chain_id));
        };
        if !scratch.ensure_decoded(&self.reader, seq_id, pv_entry.seq_len) {
            return Some(P3dJoinEntry::unanchored(cand.pvault_seq_id, cand.chain_id));
        }

        if cand.state == Stage1AnchorState::NeedsResidueVerifyExplicitDomain {
            if pv_entry.seq_len == cand.expected_len
                && let Some(slice) =
                    table.resolve_residue_slice(cand.chain_id, cand.cand_local_s0, pv_entry.seq_len)
                && slice.unpack_into(&mut scratch.chain_residues)
                && scratch.chain_residues == scratch.seq_residues
            {
                return Some(P3dJoinEntry::anchored(
                    cand.pvault_seq_id,
                    cand.chain_id,
                    cand.cand_local_s0,
                    pv_entry.seq_len,
                ));
            }
            return Some(P3dJoinEntry::unanchored(cand.pvault_seq_id, cand.chain_id));
        }

        if let Some(slice) = table.resolve_residue_slice(cand.chain_id, 0, chain.span_len)
            && slice.unpack_into(&mut scratch.chain_residues)
            && scratch.chain_residues.len() >= scratch.seq_residues.len()
        {
            if pv_entry.seq_len == chain.span_len {
                if !has_polymer_gaps && scratch.chain_residues == scratch.seq_residues {
                    return Some(P3dJoinEntry::anchored(
                        cand.pvault_seq_id,
                        cand.chain_id,
                        0,
                        pv_entry.seq_len,
                    ));
                }
            } else if let Some(pos) = scratch
                .chain_residues
                .windows(scratch.seq_residues.len())
                .enumerate()
                .find_map(|(pos, w)| {
                    (w == scratch.seq_residues.as_slice()
                        && !gap_runs.iter().any(|g| {
                            g.missing_residues > 0
                                && (pos + 1..pos + scratch.seq_residues.len())
                                    .contains(&usize::from(g.atom_idx))
                        }))
                    .then_some(pos)
                })
                && let Ok(start_0based) = u16::try_from(pos)
            {
                return Some(P3dJoinEntry::anchored(
                    cand.pvault_seq_id,
                    cand.chain_id,
                    start_0based,
                    pv_entry.seq_len,
                ));
            }
        }
        Some(P3dJoinEntry::unanchored(cand.pvault_seq_id, cand.chain_id))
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum UniRefAnchoringPolicy {
    Immediate,
    Deferred,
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
