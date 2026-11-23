//! Typed Full-Chain vs. Protein-Join 3D Constellation Windows (`pvault_query::dsl::eval::p3d_bridge::constellation_window`).
//!
//! Enforces compile-time separation between:
//! - [`FullChainAtomWindow`]: always covers `0..full_len` of a `.p3d` chain with zero join cropping
//!   (used unconditionally for unanchored `ConstellationSpec`s in `FROM structures` and `chain(...)`,
//!   and as the orphan-chain fallback for anchored specs).
//! - [`ProteinJoinAtomWindow`]: covers a single certified [`P3dJoinEntry`] partner span with its
//!   canonical `UniProt` residue origin (used for anchored `ConstellationSpec`s across all joined
//!   partner spans of chimeric chains, and for bare `.pvault` / `protein(...)` evaluation).

use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_3d::{ConstellationEvalFrame, ConstellationSpec};
use pvault_core::types::{
    CanonicalSpan0, P3dChainId, PolymerGapRun, RawRefSeqSegment, RefSegmentTarget, Residue,
};
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};

use crate::p3d_join::P3dJoinEntry;

/// Uncropped full `.p3d` chain atom window (`0..full_len`), making accidental primary-entry
/// cropping unrepresentable at compile time.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FullChainAtomWindow {
    pub(crate) full_len: u16,
    pub(crate) raw_span_start: u16,
}

/// Certified `.p3djoin` protein-relative atom sub-window for a single joined sequence span.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ProteinJoinAtomWindow {
    pub(crate) atom_start_0based: u16,
    pub(crate) atom_len: u16,
    pub(crate) canonical_origin_0based: u16,
}

impl ProteinJoinAtomWindow {
    /// Constructs a validated [`ProteinJoinAtomWindow`] from a certified [`P3dJoinEntry`].
    ///
    /// Pass `explicit_dom_s0 = Some(dom_s0)` for `DomainSlice` or explicit `/s1-e1` accessions,
    /// or `None` for full-length protein joins.
    #[inline]
    #[must_use]
    pub(crate) fn from_join_entry(
        entry: P3dJoinEntry,
        full_win: FullChainAtomWindow,
        is_experimental: bool,
        explicit_dom_s0: Option<u16>,
    ) -> Option<Self> {
        let s0 = usize::from(entry.chain_start_0based);
        let len = entry.chain_atom_len;
        if len == 0 || s0.saturating_add(usize::from(len)) > usize::from(full_win.full_len) {
            return None;
        }
        let canonical_origin_0based = if let Some(dom_s0) = explicit_dom_s0 {
            entry.canonical_origin_0based(dom_s0)
        } else if is_experimental || entry.seq_start_0based > 0 {
            entry.seq_start_0based
        } else if entry.chain_start_0based == 0 && len == full_win.full_len {
            full_win.raw_span_start
        } else {
            entry.seq_start_0based
        };
        CanonicalSpan0::from_raw(canonical_origin_0based, len)?;
        Some(Self {
            atom_start_0based: entry.chain_start_0based,
            atom_len: len,
            canonical_origin_0based,
        })
    }
}

/// Flat sorted slab of `(raw_chain_id, ProteinJoinAtomWindow)` collected once per constellation
/// candidate batch (`|scope| <= MAX_3D_CONSTELLATION_CANDIDATES`), eliminating per-chain linear
/// scans and jagged `Vec<Vec<_>>` allocations.
#[derive(Clone, Debug, Default)]
pub(crate) struct BatchChainJoinWindows {
    entries: Vec<(u32, ProteinJoinAtomWindow)>,
}

impl BatchChainJoinWindows {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, cid: P3dChainId, win: ProteinJoinAtomWindow) {
        self.entries.push((cid.get(), win));
    }

    /// Sorts by `(chain_id, window)` and removes duplicate windows so chimeric multi-vault
    /// joins evaluate each distinct `(start, len, origin)` at most once per chain.
    pub(crate) fn sort_and_dedup(&mut self) {
        self.entries.sort_unstable();
        self.entries.dedup();
    }

    /// Returns the deduplicated slice of joined [`ProteinJoinAtomWindow`]s for `cid` in $O(\log K)$.
    #[inline]
    #[must_use]
    pub(crate) fn windows_for_chain(&self, cid: P3dChainId) -> &[(u32, ProteinJoinAtomWindow)] {
        let raw = cid.get();
        let start = self.entries.partition_point(|&(c, _)| c < raw);
        let mut end = start;
        while end < self.entries.len() && self.entries[end].0 == raw {
            end += 1;
        }
        &self.entries[start..end]
    }
}

/// Cohesive per-chain immutable metadata passed into typed constellation evaluators.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ChainConstellationTarget<'a> {
    pub(crate) cid: P3dChainId,
    pub(crate) full_win: FullChainAtomWindow,
    pub(crate) chain_gaps: &'a [PolymerGapRun],
    pub(crate) ref_segments: &'a [RawRefSeqSegment],
}

/// Reusable per-worker scratch buffers and lazily decoded `state0` frame cache for a single chain.
#[derive(Default)]
pub(crate) struct ChainConstellationScratch {
    pub(crate) residues: Vec<Residue>,
    pub(crate) slice_gaps: Vec<PolymerGapRun>,
}

/// Returns `true` iff `spec` contains at least one position-anchored residue node (e.g. `195S-57H`).
#[inline]
#[must_use]
pub(crate) fn constellation_has_any_anchored_node(spec: &ConstellationSpec) -> bool {
    spec.nodes().iter().any(|n| n.pos_1based.is_some())
}

/// Slices full-chain `PolymerGapRun` offsets into a `[start_0based .. start_0based + eff_len)` sub-window.
pub(crate) fn slice_window_gap_runs<'a>(
    chain_gaps: &'a [PolymerGapRun],
    full_len: u16,
    start_0based: u16,
    eff_len: u16,
    scratch: &'a mut Vec<PolymerGapRun>,
) -> &'a [PolymerGapRun] {
    if chain_gaps.is_empty() {
        return &[];
    }
    let s0 = usize::from(start_0based);
    if s0 == 0 && eff_len == full_len {
        return chain_gaps;
    }
    scratch.clear();
    let end = s0.saturating_add(usize::from(eff_len));
    for g in chain_gaps {
        let a = usize::from(g.atom_idx);
        if a > s0
            && a < end
            && let Ok(rel) = u16::try_from(a - s0)
        {
            scratch.push(PolymerGapRun {
                atom_idx: rel,
                missing_residues: g.missing_residues,
            });
        }
    }
    scratch.as_slice()
}

fn load_state0_cached<'a>(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
    state0_cache: &'a mut Option<AnchoredTorsionFrame>,
) -> Option<&'a AnchoredTorsionFrame> {
    if state0_cache.is_none() {
        let Ok((state0, _, _)) = p3d.load_state0_frame(cid) else {
            return None;
        };
        *state0_cache = Some(state0);
    }
    state0_cache.as_ref()
}

/// Evaluates `spec` over the uncropped [`FullChainAtomWindow`] (`0..full_len`) of `target.cid`.
pub(crate) fn eval_constellation_on_full_chain_window(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    target: ChainConstellationTarget<'_>,
    spec: &ConstellationSpec,
    scratch: &mut ChainConstellationScratch,
    state0_cache: &mut Option<AnchoredTorsionFrame>,
) -> anyhow::Result<bool> {
    if target.full_win.full_len == 0 {
        return Ok(false);
    }
    if !p3d.unpack_chain_residues_window(
        target.cid,
        0,
        target.full_win.full_len,
        &mut scratch.residues,
    )? {
        return Ok(false);
    }
    if !spec.matches_stage1_residues_with_gaps(
        &scratch.residues,
        target.full_win.raw_span_start,
        target.chain_gaps,
    ) {
        return Ok(false);
    }
    let Some(state0) = load_state0_cached(p3d, target.cid, state0_cache) else {
        return Ok(false);
    };
    spec.matches_stage2_frame(&scratch.residues, state0, 0, target.full_win.raw_span_start)
}

/// Evaluates `spec` over a specific joined [`ProteinJoinAtomWindow`] of `target.cid`.
pub(crate) fn eval_constellation_on_protein_window(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    target: ChainConstellationTarget<'_>,
    win: ProteinJoinAtomWindow,
    spec: &ConstellationSpec,
    scratch: &mut ChainConstellationScratch,
    state0_cache: &mut Option<AnchoredTorsionFrame>,
) -> anyhow::Result<bool> {
    if win.atom_len == 0 {
        return Ok(false);
    }
    if !p3d.unpack_chain_residues_window(
        target.cid,
        win.atom_start_0based,
        win.atom_len,
        &mut scratch.residues,
    )? {
        return Ok(false);
    }
    let eff_gaps = slice_window_gap_runs(
        target.chain_gaps,
        target.full_win.full_len,
        win.atom_start_0based,
        win.atom_len,
        &mut scratch.slice_gaps,
    );
    if !spec.matches_stage1_residues_with_gaps(
        &scratch.residues,
        win.canonical_origin_0based,
        eff_gaps,
    ) {
        return Ok(false);
    }
    let Some(state0) = load_state0_cached(p3d, target.cid, state0_cache) else {
        return Ok(false);
    };
    spec.matches_stage2_frame(
        &scratch.residues,
        state0,
        usize::from(win.atom_start_0based),
        win.canonical_origin_0based,
    )
}

fn eval_constellation_on_chimeric_ref_segments(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    target: ChainConstellationTarget<'_>,
    spec: &ConstellationSpec,
    scratch: &mut ChainConstellationScratch,
    state0_cache: &mut Option<AnchoredTorsionFrame>,
) -> anyhow::Result<bool> {
    if target.full_win.full_len == 0 || target.ref_segments.is_empty() {
        return Ok(false);
    }
    if !p3d.unpack_chain_residues_window(
        target.cid,
        0,
        target.full_win.full_len,
        &mut scratch.residues,
    )? {
        return Ok(false);
    }
    for (i, seg) in target.ref_segments.iter().enumerate() {
        if target.ref_segments[..i]
            .iter()
            .any(|prev| prev.ref_accession == seg.ref_accession)
        {
            continue;
        }
        let acc_str = seg.ref_accession_str();
        if acc_str.is_empty() {
            continue;
        }
        let eval_frame = ConstellationEvalFrame::RefSegments {
            ref_segments: target.ref_segments,
            target: RefSegmentTarget::ExactAccession(acc_str),
        };
        if !spec.matches_stage1_in_frame(&scratch.residues, eval_frame, target.chain_gaps) {
            continue;
        }
        let Some(state0) = load_state0_cached(p3d, target.cid, state0_cache) else {
            return Ok(false);
        };
        if spec.matches_stage2_frame_in_frame(&scratch.residues, state0, 0, eval_frame)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Evaluates a positive `ConstellationSpec` in chain space (`FROM structures` or `chain(...)`):
/// - Chimeric `PV3DREF1` chains ALWAYS evaluate per distinct `ref_accession` in their authentic
///   multi-segment coordinate frame (never shadowed by single-segment `joined_windows`).
/// - Unanchored specs on linear chains ALWAYS evaluate on [`FullChainAtomWindow`] (zero join cropping).
/// - Anchored specs on linear chains evaluate across all joined [`ProteinJoinAtomWindow`]s attached
///   to `target.cid`, falling back to [`FullChainAtomWindow`] when the chain is orphan.
pub(crate) fn eval_constellation_in_chain_space(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    target: ChainConstellationTarget<'_>,
    joined_windows: &[(u32, ProteinJoinAtomWindow)],
    spec: &ConstellationSpec,
    scratch: &mut ChainConstellationScratch,
    state0_cache: &mut Option<AnchoredTorsionFrame>,
) -> anyhow::Result<bool> {
    if !target.ref_segments.is_empty() {
        return eval_constellation_on_chimeric_ref_segments(
            p3d,
            target,
            spec,
            scratch,
            state0_cache,
        );
    }
    if !constellation_has_any_anchored_node(spec) || joined_windows.is_empty() {
        return eval_constellation_on_full_chain_window(p3d, target, spec, scratch, state0_cache);
    }
    for &(_, win) in joined_windows {
        if eval_constellation_on_protein_window(p3d, target, win, spec, scratch, state0_cache)? {
            return Ok(true);
        }
    }
    Ok(false)
}
