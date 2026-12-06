//! `SeqId <-> P3dChainId` Bitmap Projection & Joined Accession Resolution
//! (`pvault_query::service::p3d_chain_filter::projection`).

use crate::service::{ConformationFilter, VaultService};
use core::num::NonZeroU32;
use pvault_core::types::{P3dChainId, SeqId, VaultEntityKind};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::MonotonicRunBitmap;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use roaring::RoaringBitmap;

/// Projects a `.pvault` `SeqId` bitmap from `svc` into `.p3d` `P3dChainId`s across all
/// many-to-many join runs (`INV-3DI-CHAIN-FILTER-PARITY-1`).
#[must_use]
pub fn project_service_seq_bitmap_to_chains<S: VaultStorage>(
    svc: &VaultService<S>,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    seq_bm: &RoaringBitmap,
) -> RoaringBitmap {
    if seq_bm.is_empty() {
        return RoaringBitmap::new();
    }
    let num_chains = u32::try_from(p3d.index_view().header().num_chains).unwrap_or(u32::MAX);
    if svc.is_coindexed_p3d() {
        let mut out = match svc.universe_mask() {
            Some(u) => seq_bm & u,
            None => seq_bm.clone(),
        };
        if out.max().is_some_and(|m| m >= num_chains) {
            out.remove_range(num_chains..=u32::MAX);
        }
        return out;
    }
    if svc.requires_p3d_join_sidecar() {
        return svc.p3d_join_bitmaps().map_or_else(RoaringBitmap::new, |j| {
            j.project_seq_bitmap_to_chains(seq_bm, svc.universe_mask())
        });
    }
    let mut out = RoaringBitmap::new();
    let mut run_entries = Vec::new();
    let mut scratch_seq = Vec::new();
    let mut scratch_chain = Vec::new();
    for raw_id in seq_bm {
        if svc.universe_mask().is_some_and(|u| !u.contains(raw_id)) {
            continue;
        }
        if let Some(sid) = SeqId::new(raw_id) {
            svc.certify_exempt_p3d_entries_for_seq(
                p3d,
                sid,
                &mut run_entries,
                &mut scratch_seq,
                &mut scratch_chain,
            );
            for e in &run_entries {
                out.insert(e.chain_id.get());
            }
        }
    }
    out
}

/// Maps a `.p3d` `P3dChainId` bitmap back to **all** joined `.pvault` `SeqId`s on `svc`
/// surviving `svc.universe_mask()` and optional `scope_bm` (preserving `1:N` multi-domain `pfam_a` rows).
#[must_use]
pub fn collect_service_seq_ids_for_chains<S: VaultStorage>(
    svc: &VaultService<S>,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    chain_bm: &RoaringBitmap,
    scope_bm: Option<&RoaringBitmap>,
) -> RoaringBitmap {
    if chain_bm.is_empty() {
        return RoaringBitmap::new();
    }
    if svc.is_coindexed_p3d() {
        let num_seqs = u32::try_from(svc.reader().index_view().header().num_seqs).unwrap_or(0);
        let mut out = chain_bm.clone();
        if out.max().is_some_and(|m| m >= num_seqs) {
            out.remove_range(num_seqs..=u32::MAX);
        }
        if let Some(u) = svc.universe_mask() {
            out &= u;
        }
        if let Some(s) = scope_bm {
            out &= s;
        }
        return out;
    }
    if svc.requires_p3d_join_sidecar() {
        return svc.p3d_join_bitmaps().map_or_else(RoaringBitmap::new, |j| {
            j.collect_seq_ids_for_chains(chain_bm, scope_bm, svc.universe_mask())
        });
    }
    let base = svc.full_universe_bitmap();
    let mut out = MonotonicRunBitmap::new();
    let mut run_entries = Vec::new();
    let mut scratch_seq = Vec::new();
    let mut scratch_chain = Vec::new();
    for raw_id in &base {
        if scope_bm.is_some_and(|s| !s.contains(raw_id)) {
            continue;
        }
        if let Some(sid) = SeqId::new(raw_id) {
            svc.certify_exempt_p3d_entries_for_seq(
                p3d,
                sid,
                &mut run_entries,
                &mut scratch_seq,
                &mut scratch_chain,
            );
            if run_entries
                .iter()
                .any(|e| chain_bm.contains(e.chain_id.get()))
            {
                out.push_monotonic(raw_id);
            }
        }
    }
    out.into_bitmap()
}

/// Collects the primary `.pvault` `SeqId` and all multi-domain / same-protein sub-spans for `cid`
/// surviving `svc.universe_mask()` and optional `scope_bm` (`INV-3DI-CHAIN-FILTER-PARITY-1`).
pub fn collect_primary_and_domain_seq_ids_for_chain<S: VaultStorage>(
    svc: &VaultService<S>,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
    scope_bm: Option<&RoaringBitmap>,
    out: &mut RoaringBitmap,
) {
    let chain_span_len = p3d
        .index_view()
        .chain_entry(cid)
        .map_or(0, |ce| ce.span_len);
    let primary_sid = svc.seq_id_for_p3d_chain(cid);
    let dom_opt = svc.reader().domain_sidecar();
    let domain_protein_id = |sid: SeqId| -> Option<NonZeroU32> {
        dom_opt?
            .protein_id_for_seq(sid)
            .and_then(|pid| pid.checked_add(1))
            .and_then(NonZeroU32::new)
    };
    let primary_pid = primary_sid.and_then(domain_protein_id);
    let mut single_chain_bm = RoaringBitmap::new();
    single_chain_bm.insert(cid.get());
    let joined = collect_service_seq_ids_for_chains(svc, p3d, &single_chain_bm, scope_bm);
    let join_opt = svc.p3d_join_bitmaps();
    let mut run_buf = Vec::new();
    let before_len = out.len();
    for raw_sid in &joined {
        let is_primary = primary_sid.is_some_and(|ps| ps.get() == raw_sid);
        let same_protein = primary_pid.is_some()
            && SeqId::new(raw_sid)
                .and_then(domain_protein_id)
                .is_some_and(|pid| Some(pid) == primary_pid);
        let is_subspan = if let (Some(j), Some(s)) = (join_opt, SeqId::new(raw_sid)) {
            j.collect_entries_for_seq(s, &mut run_buf);
            run_buf
                .iter()
                .any(|e| e.chain_id == cid && e.chain_atom_len < chain_span_len)
        } else {
            false
        };
        if is_primary || same_protein || is_subspan {
            out.insert(raw_sid);
        }
    }
    if out.len() == before_len
        && let Some(first_sid) = joined.min()
    {
        out.insert(first_sid);
    }
}

/// Resolves the primary `.p3djoin` joined `.pvault` accession for `cid` across `services`,
/// prioritizing `FullLengthProtein` vaults ahead of `DomainSlice` vaults.
#[must_use]
pub fn resolve_joined_accession_for_chain<S: VaultStorage>(
    services: &[&VaultService<S>],
    cid: P3dChainId,
) -> Option<String> {
    for &want_full_length in &[true, false] {
        for &svc in services {
            if svc.is_coindexed_p3d() {
                continue;
            }
            let is_full = svc.reader().entity_kind() == VaultEntityKind::FullLengthProtein;
            if is_full != want_full_length {
                continue;
            }
            if let Some(join_idx) = svc.p3d_join_bitmaps()
                && let Some(sid) = join_idx.seq_id_for_chain(cid)
                && let Ok(acc) = svc.reader().metadata().get_accession(sid)
                && !acc.is_empty()
            {
                return Some(acc);
            }
        }
    }
    None
}

pub(super) fn project_chain_scope_to_service_seqs<S: VaultStorage>(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    u_p3d: &RoaringBitmap,
    svc: &VaultService<S>,
    scope: &RoaringBitmap,
) -> RoaringBitmap {
    if scope.is_empty() {
        return RoaringBitmap::new();
    }
    if scope.len() == u_p3d.len() {
        return svc.eval_has_3d_filter(None, ConformationFilter::With3dEnsemble);
    }
    collect_service_seq_ids_for_chains(svc, p3d, scope, None)
}

#[inline]
pub(super) fn linked_chains_for_service<S: VaultStorage>(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    u_p3d: &RoaringBitmap,
    svc: &VaultService<S>,
    scope: &RoaringBitmap,
) -> RoaringBitmap {
    if scope.is_empty() {
        return RoaringBitmap::new();
    }
    if svc.universe_mask().is_none()
        && svc.requires_p3d_join_sidecar()
        && let Some(join_idx) = svc.p3d_join_bitmaps()
    {
        let mut run = MonotonicRunBitmap::new();
        for raw_cid in scope {
            if let Some(cid) = P3dChainId::new(raw_cid)
                && join_idx.seq_id_for_chain(cid).is_some()
            {
                run.push_monotonic(raw_cid);
            }
        }
        return run.into_bitmap();
    }
    let seqs = project_chain_scope_to_service_seqs(p3d, u_p3d, svc, scope);
    if seqs.is_empty() {
        return RoaringBitmap::new();
    }
    let mut chains = project_service_seq_bitmap_to_chains(svc, p3d, &seqs);
    chains &= scope;
    chains
}
