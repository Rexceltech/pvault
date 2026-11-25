//! Typed Sequence Coordinate Frames & Cargo-to-Expressed Rebasing
//! (`pvault_audit::chain_eval::frames`).
//!
//! Separates the full submitted expressed construct (`ExpressedPolypeptide<'a>`) from the
//! post-cleavage mature polypeptide (`MatureCargoView<'a>`) at compile time, and centralizes
//! total cargo-to-expressed 1-based coordinate rebasing (`CargoToExpressedFrame`) for N- and
//! C-terminal built-in fusion constructs (`INV-W2A-THREE-PHASE-BIFURCATION-2`, `INV-W0-1`).

use super::ChainAuditExecutionMode;
use super::ChainEvolutionaryAnd3dExtras;
use super::biology::ResolvedSignalPeptide;
use super::motifs::PartitionedChainMotifs;
use super::outcomes::{CladeEvalOutcome, RescueTrackOutcome};
use crate::ExactMemberAnchor;
use crate::ExactMemberMatchFrame;
use crate::dto::{ChainSurfaceAuditDto, ConstructDomainSource, ConstructDomainSpanDto};
use crate::linkers_orthologs::ChainDomainsAndLinkers;
use crate::surface_and_rescue::ResolvedDualTrackTemplates;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, CleavageMatureProfileDto, ExtremeCTagPolicy, FusionTagTerminus,
    MIN_MATURE_CORE_LEN, ProteaseCutHit, SignalPeptideOverride, SignalPeptideProvenance,
    SolubleCoreCropDto, TopologySpanDto, TopologySpanKind, detect_builtin_fusion_tag,
    peel_chained_n_terminal_protease, resolve_signal_peptide_residues,
    scan_terminal_engineering_cassettes_with_policy, signal_peptide_cleavage_pos,
};
use pvault_core::types::{
    CentroidCol, CentroidCol0, ClusterId, Construct, ConstructPos1, ConstructSpan1, FrameMask,
    FrameMaskRef, FrameProjection, P3dChainId, PolypeptideSlice, Pos0, Residue, SeqId,
    SequenceTermini, SubcellularLocation, TOPOLOGY_TM_SENTINEL, unpack_topology_sp,
    unpack_topology_tm,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::VaultLookupExt;
use pvault_query::service::colabfold::{ChainClusterHitCsr, ChainStructuralHitCsr};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, P3dPackedResidueTable, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use std::borrow::Cow;
use std::num::{NonZeroU16, NonZeroU32};
use std::ops::Range;

/// Wootton & Federhen (1993) Shannon sequence entropy threshold (bits) below which a protein
/// query or `.p3d` template is rejected as a zero-complexity homopolymer / cryo-EM poly-`ALA`
/// backbone-only trace (`INV-W4C-POLYALA-ENTROPY-4`).
pub(crate) const LOW_COMPLEXITY_SHANNON_ENTROPY_MIN_BITS: f64 = 0.5;

/// Computes exact Wootton & Federhen (1993) Shannon sequence entropy (in bits, `f64`) from a
/// stack-allocated 26-symbol [`Residue`] count histogram (`INV-W4C-POLYALA-ENTROPY-4`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Construct and template lengths are bounded by <= u16::MAX (65_535), fitting losslessly in f64 mantissa"
)]
pub(crate) fn shannon_entropy_bits_from_counts(
    counts: &[u32; Residue::COUNT],
    total: usize,
) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let inv_n = 1.0_f64 / (total as f64);
    let mut entropy = 0.0_f64;
    for &c in counts {
        if c > 0 {
            let p = f64::from(c) * inv_n;
            entropy -= p * p.log2();
        }
    }
    entropy.max(0.0)
}

/// Computes Wootton & Federhen (1993) Shannon sequence entropy (in bits, `f64`) over `residues`
/// in a single $O(N)$ pass with zero heap allocations (`INV-W4C-POLYALA-ENTROPY-4`).
#[must_use]
pub(crate) fn shannon_sequence_entropy_bits(residues: &[Residue]) -> f64 {
    if residues.is_empty() {
        return 0.0;
    }
    let mut counts = [0u32; Residue::COUNT];
    for &r in residues {
        let idx = r.as_usize();
        if let Some(slot) = counts.get_mut(idx) {
            *slot = slot.saturating_add(1);
        }
    }
    shannon_entropy_bits_from_counts(&counts, residues.len())
}

/// Returns `true` iff `residues` is empty or has Wootton & Federhen (1993) Shannon entropy
/// `< 0.5` bits (`INV-W4C-POLYALA-ENTROPY-4`).
#[inline]
#[must_use]
pub(crate) fn is_low_complexity_sequence(residues: &[Residue]) -> bool {
    residues.is_empty()
        || shannon_sequence_entropy_bits(residues) < LOW_COMPLEXITY_SHANNON_ENTROPY_MIN_BITS
}

/// Returns `true` iff `counts` (total length `n > 0`) violates either the `> 20%` `Residue::X`
/// unmodeled-sidechain guard (`INV-W1A-X-GUARD-3LAYER-2`) or the Wootton & Federhen (1993)
/// low-complexity guard $H(\mathbf{p}) < 0.5$ bits (`INV-W4C-POLYALA-ENTROPY-4`).
///
/// Exact Schur-concavity fast path: for any discrete distribution with maximum symbol probability
/// `p_max <= 0.88`, binary entropy satisfies `H(p) >= H2(p_max) >= H2(0.88) ~= 0.52936 > 0.5` bits
/// unconditionally, avoiding all `f64::log2` evaluations on normal proteins with zero approximation.
#[inline]
#[must_use]
fn counts_are_unmodeled_or_low_complexity(counts: &[u32; Residue::COUNT], n: usize) -> bool {
    let x_count = counts[Residue::X.as_usize()] as usize;
    if x_count.saturating_mul(5) > n {
        return true;
    }
    let max_count = counts.iter().copied().max().unwrap_or(0) as usize;
    if max_count.saturating_mul(100) <= n.saturating_mul(88) {
        return false;
    }
    shannon_entropy_bits_from_counts(counts, n) < LOW_COMPLEXITY_SHANNON_ENTROPY_MIN_BITS
}

/// Combined unmodeled-sidechain (`> 20%` `Residue::X`, `INV-W1A-X-GUARD-3LAYER-2`) and
/// Wootton & Federhen (1993) low-complexity poly-`ALA` trace (`H < 0.5` bits,
/// `INV-W4C-POLYALA-ENTROPY-4`) predicate over a residue slice in a single $O(N)$ pass.
#[must_use]
pub(crate) fn is_unmodeled_or_low_complexity_residues(residues: &[Residue]) -> bool {
    let n = residues.len();
    if n == 0 {
        return true;
    }
    let mut counts = [0u32; Residue::COUNT];
    for &r in residues {
        let idx = r.as_usize();
        if let Some(slot) = counts.get_mut(idx) {
            *slot = slot.saturating_add(1);
        }
    }
    counts_are_unmodeled_or_low_complexity(&counts, n)
}

/// Rejects unmodeled poly-`UNK` (`> 20%` `Residue::X`, `INV-W1A-X-GUARD-3LAYER-2`) and
/// zero-complexity cryo-EM poly-`ALA` backbone traces (`H < 0.5` bits,
/// `INV-W4C-POLYALA-ENTROPY-4`) post-load.
#[inline]
#[must_use]
pub(crate) fn is_unmodeled_or_low_complexity_p3d_template(p3d_ctx: &PrecomputedCluster3d) -> bool {
    let active = p3d_ctx.active_3d_residues();
    let n = active.len().min(p3d_ctx.atoms0.len());
    is_unmodeled_or_low_complexity_residues(&active[..n])
}

/// Zero-allocation pre-NeRF `.p3d` packed-sequence check using a pre-hoisted
/// [`P3dPackedResidueTable`] to avoid repeated section-header validation inside hot loops
/// (`INV-W1A-X-GUARD-3LAYER-2`, `INV-W4C-POLYALA-ENTROPY-4`).
#[inline]
#[must_use]
pub(crate) fn is_unmodeled_or_low_complexity_p3d_chain_with_table(
    packed_table: Option<&P3dPackedResidueTable<'_>>,
    cid: P3dChainId,
) -> bool {
    let Some(table) = packed_table else {
        return false;
    };
    let Ok((packed, len)) = table.chain_residues_packed(cid) else {
        return false;
    };
    let n = usize::from(len);
    if n == 0 {
        return true;
    }
    let mut counts = [0u32; Residue::COUNT];
    let _ = pvault_core::simd::visit_packed_residues_5bit(packed, len, |_idx, res| {
        let idx = res.as_usize();
        if let Some(slot) = counts.get_mut(idx) {
            *slot = slot.saturating_add(1);
        }
        core::ops::ControlFlow::<()>::Continue(())
    });
    counts_are_unmodeled_or_low_complexity(&counts, n)
}

/// Zero-allocation pre-NeRF `.p3d` packed-sequence check returning `true` when `cid` has
/// `> 20%` `Residue::X` (`INV-W1A-X-GUARD-3LAYER-2`) OR Wootton & Federhen (1993) Shannon
/// entropy `< 0.5` bits (`INV-W4C-POLYALA-ENTROPY-4`). Returns `false` if packed residues are
/// unavailable (deferring to [`is_unmodeled_or_low_complexity_p3d_template`] post-load).
#[inline]
#[must_use]
pub(crate) fn is_unmodeled_or_low_complexity_p3d_chain_packed(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
) -> bool {
    let table = p3d.packed_residue_table();
    is_unmodeled_or_low_complexity_p3d_chain_with_table(table.as_ref(), cid)
}

/// Closed 1-byte classification of small terminal cassette stripping between `eval_chain` and
/// `cargo_chain` (`INV-W4C-CARGO-NORM-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum CassetteStripKind {
    #[default]
    None = 0,
    NTermOnly = 1,
    CTermOnly = 2,
    BothTermini = 3,
}

const _: () = assert!(core::mem::size_of::<CassetteStripKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CassetteStripKind>>() == 1);

impl CassetteStripKind {
    #[inline]
    #[must_use]
    pub(crate) const fn from_flags(stripped_n: bool, stripped_c: bool) -> Self {
        match (stripped_n, stripped_c) {
            (false, false) => Self::None,
            (true, false) => Self::NTermOnly,
            (false, true) => Self::CTermOnly,
            (true, true) => Self::BothTermini,
        }
    }

    /// Composes a cargo-frame [`ExactMemberMatchFrame`] into the containing `eval_chain` frame so
    /// N-terminal small-cassette stripping preserves `INV-D1-EXACT-ANCHOR-4` and C-terminal
    /// stripping preserves engineered `C-tag` (`EPEA`) detection in `chain_eval/mod.rs`.
    #[inline]
    #[must_use]
    pub(crate) const fn compose_exact_match_frame(
        self,
        probe_frame: ExactMemberMatchFrame,
    ) -> ExactMemberMatchFrame {
        match self {
            Self::None => probe_frame,
            Self::NTermOnly | Self::BothTermini => ExactMemberMatchFrame::NTermCassetteShifted,
            Self::CTermOnly => match probe_frame {
                ExactMemberMatchFrame::NTermCassetteShifted => {
                    ExactMemberMatchFrame::NTermCassetteShifted
                }
                ExactMemberMatchFrame::FullLengthVerbatim
                | ExactMemberMatchFrame::CTermCassetteStripped => {
                    ExactMemberMatchFrame::CTermCassetteStripped
                }
            },
        }
    }
}

/// Cohesive pre-search prepared chain uniting `expressed_chain` (`1..=L_exp`), `eval_chain`
/// (bifurcated only on built-in large fusions for exact `diagnostics_view.rs` compatibility), and
/// `cargo_chain` (both large fusions and canonical small terminal cassettes stripped for
/// cluster/novelty/3D template invariance) alongside its execution regime (`INV-SEAM-5`,
/// `INV-W4C-CARGO-NORM-1`).
#[derive(Clone, Debug)]
pub(crate) struct PreparedChain {
    pub(crate) expressed_chain: ParsedFastaChain,
    pub(crate) eval_chain: ParsedFastaChain,
    pub(crate) cargo_chain: ParsedFastaChain,
    pub(crate) cargo_offset_in_eval: u16,
    pub(crate) cassette_strip_kind: CassetteStripKind,
    /// `true` iff `cargo_chain` starts at the `P1' == Pro` blocking residue immediately after a
    /// stripped blocked N-terminal protease motif (`P0-1`), enabling safe 1-aa `P`-scar probing
    /// before initiator `M` during exact-member lookup.
    pub(crate) blocked_n_p1_prime_scar: bool,
    pub(crate) builtin_fusion: Option<BuiltInFusionTagHit>,
    pub(crate) execution_mode: ChainAuditExecutionMode,
}

impl PreparedChain {
    /// Builds an un-bifurcated [`PreparedChain`] from a raw [`ParsedFastaChain`] (used by
    /// `build_complex_viability_report_with_options` and short-circuit paths).
    #[must_use]
    pub(crate) fn from_raw(
        chain: ParsedFastaChain,
        execution_mode: ChainAuditExecutionMode,
    ) -> Self {
        Self {
            expressed_chain: chain.clone(),
            eval_chain: chain.clone(),
            cargo_chain: chain,
            cargo_offset_in_eval: 0,
            cassette_strip_kind: CassetteStripKind::None,
            blocked_n_p1_prime_scar: false,
            builtin_fusion: None,
            execution_mode,
        }
    }
}

/// Clones a [`ResolvedDualTrackTemplates`] (`Arc::clone` on `primary_3d` + `Clone` on
/// `afdb_disorder_track`) without modifying out-of-scope `surface_and_rescue.rs`.
#[must_use]
pub(crate) fn clone_dual_track(src: &ResolvedDualTrackTemplates) -> ResolvedDualTrackTemplates {
    ResolvedDualTrackTemplates {
        primary_3d: src.primary_3d.clone(),
        afdb_disorder_track: src.afdb_disorder_track.clone(),
    }
}

/// Pre-resolved per-chain 3D template entry produced once in Phase A (`resolve_chain_template_catalog`)
/// and shared across Stage-5 PDB novelty (`multimer_novelty.rs`) and spine construction (`spine.rs`)
/// with zero duplicate `NeRF` decodes (`INV-W4C-TEMPLATE-CATALOG-3`).
pub(crate) struct ResolvedChainTemplateEntry {
    pub(crate) dual_track: ResolvedDualTrackTemplates,
    pub(crate) primary_exp_cid: Option<P3dChainId>,
    pub(crate) experimental_cids: Vec<P3dChainId>,
    pub(crate) cargo_sp_override: SignalPeptideOverride,
    pub(crate) eval_sp_override: SignalPeptideOverride,
    pub(crate) eval_curated_stored_tm: Option<u8>,
}

/// Single-pass per-chain resolved 3D template catalog shared between `surface_audit` and
/// `shared_pdb_assemblies` novelty (`INV-W4C-TEMPLATE-CATALOG-3`).
#[derive(Default)]
pub(crate) struct ResolvedTemplateCatalog {
    pub(crate) entries: Vec<Option<ResolvedChainTemplateEntry>>,
}

/// Cohesive inputs for Phase A single-pass [`ResolvedTemplateCatalog`] construction
/// (`INV-W4C-TEMPLATE-CATALOG-3`, `INV-SEAM-5`).
pub(crate) struct TemplateCatalogBuildInput<'a> {
    pub(crate) prepared: &'a [PreparedChain],
    pub(crate) cargo_chains: &'a [ParsedFastaChain],
    pub(crate) cargo_partition: &'a crate::sibling_assembly::SequenceEquivalencePartition,
    pub(crate) primary_clusters: &'a ChainClusterHitCsr,
    pub(crate) exact_member_anchors: &'a [Option<ExactMemberAnchor>],
    pub(crate) per_chain_hits: &'a ChainStructuralHitCsr,
    pub(crate) explicit_cid: Option<ClusterId>,
}

/// Expands a cargo-frame boolean mask into a containing `eval_chain` mask of length `eval_len` at
/// 0-based start offset `offset0`.
#[must_use]
pub(crate) fn expand_bool_mask_at_offset(
    cargo_mask: &[bool],
    offset0: usize,
    eval_len: usize,
) -> Vec<bool> {
    if offset0 == 0 && cargo_mask.len() == eval_len {
        return cargo_mask.to_vec();
    }
    let mut out = vec![false; eval_len];
    for (i, &flag) in cargo_mask.iter().enumerate() {
        if flag && let Some(dst) = offset0.checked_add(i).and_then(|pos| out.get_mut(pos)) {
            *dst = true;
        }
    }
    out
}

/// Shifts 0-based cargo-frame residue indices by `+offset0` into `0..eval_len`.
#[must_use]
pub(crate) fn shift_usize_indices_at_offset(
    indices: &[usize],
    offset0: usize,
    eval_len: usize,
) -> Vec<usize> {
    if offset0 == 0 {
        return indices.iter().copied().filter(|&i| i < eval_len).collect();
    }
    indices
        .iter()
        .filter_map(|&i| {
            let shifted = i.checked_add(offset0)?;
            (shifted < eval_len).then_some(shifted)
        })
        .collect()
}

/// Iteratively peels any immediately downstream canonical N-terminal protease (e.g., `TEV`
/// following `SUMO` `Ulp1` in `His6-SUMO-TEV-GFP`) ahead of cargo slicing so both homolog search
/// and cleavage/N-degron diagnostics observe the innermost cleaved N-terminus
/// (`INV-W1A-ITERATIVE-N-PEEL-3`).
#[must_use]
pub(crate) fn peel_builtin_n_fusion_hit(
    residues: &[Residue],
    mut hit: BuiltInFusionTagHit,
) -> BuiltInFusionTagHit {
    if hit.terminus != FusionTagTerminus::NTerm {
        return hit;
    }
    let cargo_e0 = usize::from(hit.cargo_span_1based.end_1based()).min(residues.len());
    let peeled = peel_chained_n_terminal_protease(
        residues,
        ProteaseCutHit {
            label: hit.protease_label,
            motif_start: hit.scissile_cut_0based,
            scissile_cut: hit.scissile_cut_0based,
            motif_recognition_end: hit.motif_recognition_end_0based,
        },
        cargo_e0,
    );
    if peeled.motif_recognition_end > hit.motif_recognition_end_0based
        && let Ok(new_s1) = u16::try_from(peeled.motif_recognition_end.saturating_add(1))
        && let Ok(new_e1) = u16::try_from(cargo_e0)
        && let Some(new_span) = ConstructSpan1::from_raw_1based(new_s1, new_e1)
    {
        hit.protease_label = peeled.label;
        hit.scissile_cut_0based = peeled.scissile_cut;
        hit.motif_recognition_end_0based = peeled.motif_recognition_end;
        hit.cargo_span_1based = new_span;
    }
    hit
}

/// Vault-independent cargo subslice extractor for cold modal batch seeding
/// (`INV-W4C-BATCH-PARENT-DEFECT-2`), stripping both built-in large fusion tags and canonical small
/// terminal affinity/protease cassettes (excluding ambiguous standalone `EPEA`) while preserving
/// `>= MIN_MATURE_CORE_LEN` (`30 aa`).
#[must_use]
pub(crate) fn normalize_sequence_for_batch_seeding(residues: &[Residue]) -> &[Residue] {
    if residues.len() < MIN_MATURE_CORE_LEN {
        return residues;
    }
    let poly = PolypeptideSlice::full_length(residues);
    let mut sub = residues;
    if let Some(hit) = detect_builtin_fusion_tag(poly, SignalPeptideOverride::Predicted)
        .map(|h| peel_builtin_n_fusion_hit(residues, h))
    {
        let s0 = usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1));
        let e0 = usize::from(hit.cargo_span_1based.end_1based()).min(residues.len());
        if e0.saturating_sub(s0) >= MIN_MATURE_CORE_LEN {
            sub = &residues[s0..e0];
        }
    }
    let outer_sp = signal_peptide_cleavage_pos(PolypeptideSlice::full_length(sub));
    let scan = scan_terminal_engineering_cassettes_with_policy(
        sub,
        outer_sp,
        ExtremeCTagPolicy::SuppressExactWildType,
    );
    let s0 = scan.n_synthetic_end.min(sub.len());
    let e0 = scan.c_synthetic_start.min(sub.len()).max(s0);
    if e0.saturating_sub(s0) >= MIN_MATURE_CORE_LEN {
        &sub[s0..e0]
    } else {
        sub
    }
}

/// Extreme C-terminal 4-aa `CaptureSelect` `C-tag` motif (`EPEA`).
pub(crate) const EXTREME_CTAG_EPEA: [Residue; 4] = [Residue::E, Residue::P, Residue::E, Residue::A];

/// Returns `true` iff `query` ends with `EPEA` AND its last 4 residues align 1-to-1 flush to
/// `homolog`'s extreme C-terminus with zero overhang and `>= 75%` (`>= 3 / 4`) residue identity
/// (`INV-W1A-CONSERVED-CTAG-4`).
#[must_use]
pub(crate) fn is_flush_conserved_cterm_epea(query: &[Residue], homolog: &[Residue]) -> bool {
    let q_len = query.len();
    let h_len = homolog.len();
    if q_len < 4 || h_len < 4 || query[(q_len - 4)..] != EXTREME_CTAG_EPEA {
        return false;
    }
    let h_tail = &homolog[(h_len - 4)..];
    let tail_matches = EXTREME_CTAG_EPEA
        .iter()
        .zip(h_tail)
        .filter(|&(a, b)| a == b)
        .count();
    if tail_matches < 3 {
        return false;
    }
    let proj = FrameProjection::<Construct, CentroidCol>::build(query, homolog);
    let q_base = q_len - 4;
    let h_base = h_len - 4;
    for offset in 0..4 {
        let Some(q_col) = Pos0::<Construct>::try_from_usize(q_base + offset) else {
            return false;
        };
        let Some(h_col) = proj.project_0based(q_col) else {
            return false;
        };
        if h_col.as_usize() != h_base + offset {
            return false;
        }
    }
    true
}

/// Zero-copy typed view of the full submitted expressed construct (`1..=L_exp`, `INV-W0-1`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ExpressedPolypeptide<'a>(PolypeptideSlice<'a>);

impl<'a> ExpressedPolypeptide<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn new(slice: PolypeptideSlice<'a>) -> Self {
        Self(slice)
    }

    #[inline]
    #[must_use]
    pub(crate) fn from_parsed_chain(chain: &'a ParsedFastaChain) -> Self {
        Self(chain.as_polypeptide_slice())
    }

    #[inline]
    #[must_use]
    pub(crate) const fn as_slice(self) -> PolypeptideSlice<'a> {
        self.0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn residues(self) -> &'a [Residue] {
        self.0.residues()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn len(self) -> usize {
        self.0.len()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn termini(self) -> SequenceTermini {
        self.0.termini()
    }

    #[inline]
    #[must_use]
    pub(crate) fn subslice(self, range: Range<usize>) -> Option<PolypeptideSlice<'a>> {
        self.0.subslice(range)
    }
}

/// Zero-copy typed view of the post-cleavage mature polypeptide inside `ExpressedPolypeptide<'a>`
/// (`INV-W0-1`).
///
/// Guarantees a non-empty subslice (`1 <= expressed_span.start <= expressed_span.end <= L_exp`)
/// with exact expressed-frame coordinates and tag-shift state so downstream biophysics, fitness,
/// and cysteine accounting routines never accidentally read uncleaved tags or raw sequences.
#[derive(Copy, Clone, Debug)]
pub(crate) struct MatureCargoView<'a> {
    expressed_span: ConstructSpan1,
    slice: PolypeptideSlice<'a>,
    is_tag_shifted: bool,
}

impl<'a> MatureCargoView<'a> {
    fn from_span(expressed: ExpressedPolypeptide<'a>, raw_span: ConstructSpan1) -> Option<Self> {
        let exp_len = expressed.len();
        let s0 = usize::from(raw_span.start_1based().saturating_sub(1)).min(exp_len);
        let e0 = usize::from(raw_span.end_1based()).min(exp_len).max(s0);
        if e0 <= s0 {
            return None;
        }
        let slice = expressed.subslice(s0..e0)?;
        let start1 = u16::try_from(s0.saturating_add(1)).ok()?;
        let end1 = u16::try_from(e0).ok()?;
        let expressed_span = ConstructSpan1::from_raw_1based(start1, end1)?;
        let is_tag_shifted = s0 > 0 || e0 < exp_len;
        Some(Self {
            expressed_span,
            slice,
            is_tag_shifted,
        })
    }

    /// Derives the canonical post-cleavage mature polypeptide view from `expressed` and
    /// `cleavage` (`INV-W0-1`).
    ///
    /// Returns `None` when `expressed` is empty, `cleavage.mature_len == 0`, `cleavage.mature_span`
    /// is absent, or the clamped interval is empty.
    #[must_use]
    pub(crate) fn from_cleavage_profile(
        expressed: ExpressedPolypeptide<'a>,
        cleavage: &CleavageMatureProfileDto,
    ) -> Option<Self> {
        if expressed.is_empty() || cleavage.mature_len == 0 {
            return None;
        }
        Self::from_span(expressed, cleavage.mature_span?)
    }

    /// Derives the scar-free biological target-core view (`cleavage.target_core_span`, falling
    /// back to `cleavage.mature_span`) for evolutionary parent matching and fitness scoring so
    /// N/C affinity tags and 1–2 aa protease cleavage scars (`G`/`S`/`GP`/`GS`/`-ENLYFQ`) stay
    /// invariant with the untagged wild-type cargo (`INV-W1C-1`, `INV-W4C-CARGO-NORM-1`).
    #[must_use]
    pub(crate) fn target_core_from_cleavage_profile(
        expressed: ExpressedPolypeptide<'a>,
        cleavage: &CleavageMatureProfileDto,
    ) -> Option<Self> {
        if expressed.is_empty() || cleavage.mature_len == 0 {
            return None;
        }
        let raw_span = cleavage.target_core_span.or(cleavage.mature_span)?;
        Self::from_span(expressed, raw_span)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn expressed_span(self) -> ConstructSpan1 {
        self.expressed_span
    }

    #[inline]
    #[must_use]
    pub(crate) const fn slice(self) -> PolypeptideSlice<'a> {
        self.slice
    }

    #[inline]
    #[must_use]
    pub(crate) const fn residues(self) -> &'a [Residue] {
        self.slice.residues()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn len(self) -> usize {
        self.slice.len()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_tag_shifted(self) -> bool {
        self.is_tag_shifted
    }

    /// Returns the post-signal-peptide mature residue slice respecting single-authority
    /// [`ResolvedSignalPeptide`] (trimming strictly when `sp` is `Active` and overlaps the
    /// N-terminus of `expressed_span`; leaving `self.residues()` untouched when `None`,
    /// `ActiveUnlocalizedCurated`, or `SuppressedCytoplasmic`).
    #[must_use]
    pub(crate) fn post_sp_residues(self, sp: ResolvedSignalPeptide) -> &'a [Residue] {
        let Some(sp_end) = sp.cleavage_pos() else {
            return self.slice().residues();
        };
        let sp_end0 = usize::from(sp_end.get());
        let mat_s0 = if self.is_tag_shifted() {
            usize::from(self.expressed_span().start_1based().saturating_sub(1))
        } else {
            0
        };
        let rel_trim = sp_end0.saturating_sub(mat_s0).min(self.len());
        &self.slice().residues()[rel_trim..]
    }
}

/// Unconditionally extracted expressed-frame signal peptide bounds for an N-terminally shifted
/// fusion construct (`cargo_offset0 > 0`), preserving cassette-masked leaders (`sp_start > 1`).
#[derive(Clone, Debug, Default)]
pub(super) struct ExpressedSpContext {
    pub(super) has_signal_peptide: bool,
    pub(super) provenance: Option<SignalPeptideProvenance>,
    pub(super) cleavage_pos: Option<ConstructPos1>,
    pub(super) topology_span: Option<TopologySpanDto>,
}

/// Total cargo-to-expressed 1-based coordinate-frame translator and per-residue mask expander
/// (`INV-W2A-THREE-PHASE-BIFURCATION-2`, `RW-10`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct CargoToExpressedFrame {
    offset0: u16,
    cargo_len: usize,
    expressed_len: usize,
    is_bifurcated: bool,
}

impl CargoToExpressedFrame {
    #[inline]
    pub(super) const fn cargo_offset0(self) -> usize {
        self.offset0 as usize
    }

    #[inline]
    pub(super) fn from_fusion(
        builtin_fusion: Option<BuiltInFusionTagHit>,
        expressed_len: usize,
    ) -> Self {
        match builtin_fusion {
            Some(hit) => {
                let offset0 = hit.cargo_span_1based.start_1based().saturating_sub(1);
                let cargo_len = usize::from(hit.cargo_span_1based.len_u16())
                    .min(expressed_len.saturating_sub(usize::from(offset0)));
                Self {
                    offset0,
                    cargo_len,
                    expressed_len,
                    is_bifurcated: true,
                }
            }
            None => Self {
                offset0: 0,
                cargo_len: expressed_len,
                expressed_len,
                is_bifurcated: false,
            },
        }
    }

    #[inline]
    pub(super) const fn is_shifted(self) -> bool {
        self.offset0 > 0
    }

    #[inline]
    pub(super) const fn is_bifurcated(self) -> bool {
        self.is_bifurcated
    }

    #[inline]
    pub(super) fn shift_pos(self, pos: ConstructPos1) -> ConstructPos1 {
        if self.offset0 == 0 {
            return pos;
        }
        pos.get()
            .checked_add(self.offset0)
            .and_then(ConstructPos1::new)
            .unwrap_or(pos)
    }

    #[inline]
    pub(super) fn shift_span(self, span: ConstructSpan1) -> ConstructSpan1 {
        if self.offset0 == 0 {
            return span;
        }
        span.checked_shift(self.offset0).unwrap_or(span)
    }

    pub(super) fn expand_frame_mask(
        self,
        cargo_mask: FrameMaskRef<'_, Construct>,
    ) -> Cow<'_, [bool]> {
        self.expand_bool_mask(cargo_mask.as_bool_slice())
    }

    pub(super) fn expand_bool_mask(self, cargo_mask: &[bool]) -> Cow<'_, [bool]> {
        if !self.is_bifurcated || (self.offset0 == 0 && cargo_mask.len() == self.expressed_len) {
            return Cow::Borrowed(cargo_mask);
        }
        let mut out = vec![false; self.expressed_len];
        let s0 = usize::from(self.offset0);
        for (i, &flag) in cargo_mask.iter().enumerate() {
            if let Some(slot) = out.get_mut(s0.saturating_add(i)) {
                *slot = flag;
            }
        }
        Cow::Owned(out)
    }

    fn expand_aligned_cols(
        self,
        cargo_cols: Vec<Option<CentroidCol0>>,
    ) -> Vec<Option<CentroidCol0>> {
        if !self.is_bifurcated || (self.offset0 == 0 && cargo_cols.len() == self.expressed_len) {
            return cargo_cols;
        }
        let mut out = vec![None; self.expressed_len];
        let s0 = usize::from(self.offset0);
        for (i, col_opt) in cargo_cols.into_iter().enumerate() {
            if let Some(slot) = out.get_mut(s0.saturating_add(i)) {
                *slot = col_opt;
            }
        }
        out
    }

    /// Rebases a cargo-frame [`SolubleCoreCropDto`] into expressed-construct `1..=expressed_len`
    /// coordinates while preserving healthy contiguous N- or C-terminal built-in fusion tags and
    /// upholding exact frame accounting (`RW-10`, `COH-CROP-FRAME-2`):
    /// `recommended_span.len() + trimmed_n_term_residues + trimmed_c_term_residues == expressed_len`.
    pub(super) fn rebase_cargo_crop_to_cloneable(
        self,
        crop: &mut SolubleCoreCropDto,
        expressed_sp: Option<&ExpressedSpContext>,
        expressed_residues: &[Residue],
        builtin_fusion: Option<BuiltInFusionTagHit>,
    ) {
        if self.offset0 > 0 {
            for ts in &mut crop.topology_spans {
                ts.span = self.shift_span(ts.span);
            }
            for motif in &mut crop.removed_functional_motifs {
                motif.span = self.shift_span(motif.span);
            }
            for rat in &mut crop.rationale {
                if let Some(shifted) = shift_text_aa_coords(rat, self.offset0) {
                    *rat = shifted;
                }
            }
            if let Some(sp_ctx) = expressed_sp
                && sp_ctx.has_signal_peptide
            {
                crop.topology_spans.retain(|ts| {
                    if ts.kind == TopologySpanKind::SignalPeptide {
                        return false;
                    }
                    if ts.kind == TopologySpanKind::TransmembraneHelix
                        && let Some(sp_ts) = sp_ctx.topology_span
                    {
                        let overlaps = ts.span.start_1based() <= sp_ts.span.end_1based()
                            && sp_ts.span.start_1based() <= ts.span.end_1based();
                        return !overlaps;
                    }
                    true
                });
                crop.signal_peptide_cleavage_pos = sp_ctx.cleavage_pos;
                if let Some(sp_span) = sp_ctx.topology_span {
                    crop.topology_spans.insert(0, sp_span);
                }
            } else {
                // Preserve any shifted cargo SignalPeptide span (at sp_start == offset0 + 1 > 1)
                // so `TerminalArchitecture` emits `MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE` (`P0-5`)
                // on N-terminal fusion constructs such as `MBP-TEV-SP-Cargo`.
                crop.signal_peptide_cleavage_pos =
                    crop.signal_peptide_cleavage_pos.map(|p| self.shift_pos(p));
            }
        }
        let exp_len_u16 =
            u16::try_from(self.expressed_len.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
        if exp_len_u16 == 0 {
            return;
        }
        if !crop.crop_applied {
            crop.recommended_span = ConstructSpan1::from_raw_1based(1, exp_len_u16);
            crop.trimmed_n_term_residues = 0;
            crop.trimmed_c_term_residues = 0;
            return;
        }
        let Some(cargo_rec) = crop.recommended_span else {
            return;
        };
        let cargo_trimmed_n = crop.trimmed_n_term_residues;
        let cargo_trimmed_c = crop.trimmed_c_term_residues;
        let mat_span = self.shift_span(cargo_rec);
        let mat_s = mat_span.start_1based().min(exp_len_u16);
        let mat_e = mat_span.end_1based().min(exp_len_u16).max(mat_s);

        let cassette = scan_terminal_engineering_cassettes_with_policy(
            expressed_residues,
            None,
            ExtremeCTagPolicy::SuppressExactWildType,
        );
        let has_n_fusion = self.offset0 > 0;
        let has_c_fusion =
            usize::from(self.offset0).saturating_add(self.cargo_len) < self.expressed_len;
        let has_misordered_sp = has_n_fusion
            && crop
                .topology_spans
                .iter()
                .any(|ts| ts.kind == TopologySpanKind::SignalPeptide && ts.span.start_1based() > 1);
        let has_blocked_n_protease = cassette.n_protease.is_blocked()
            || builtin_fusion.is_some_and(|hit| {
                hit.terminus == FusionTagTerminus::NTerm
                    && expressed_residues.get(hit.scissile_cut_0based) == Some(&Residue::P)
            });
        let has_blocked_c_protease = cassette.c_protease.is_blocked()
            || builtin_fusion.is_some_and(|hit| {
                hit.terminus == FusionTagTerminus::CTerm
                    && expressed_residues.get(hit.scissile_cut_0based) == Some(&Residue::P)
            });

        let preserve_n_fusion =
            has_n_fusion && cargo_trimmed_n == 0 && !has_misordered_sp && !has_blocked_n_protease;
        let preserve_c_fusion = has_c_fusion && cargo_trimmed_c == 0 && !has_blocked_c_protease;

        let clone_s = if preserve_n_fusion { 1 } else { mat_s };
        let clone_e = if preserve_c_fusion {
            exp_len_u16
        } else {
            mat_e
        };
        crop.recommended_span = ConstructSpan1::from_raw_1based(clone_s, clone_e);
        crop.trimmed_n_term_residues = clone_s.saturating_sub(1);
        crop.trimmed_c_term_residues = exp_len_u16.saturating_sub(clone_e);
        crop.crop_applied = crop.trimmed_n_term_residues > 0 || crop.trimmed_c_term_residues > 0;
    }

    pub(super) fn rebase_crop_abstention_reason(self, reason: &mut Option<Cow<'static, str>>) {
        if self.offset0 == 0 {
            return;
        }
        if let Some(cow) = reason.as_mut()
            && let Some(shifted) = shift_text_aa_coords(cow.as_ref(), self.offset0)
        {
            *cow = Cow::Owned(shifted);
        }
    }

    pub(super) fn rebase_evo_3d(self, evo_3d: &mut ChainEvolutionaryAnd3dExtras) {
        if !self.is_bifurcated {
            return;
        }
        if self.offset0 > 0 {
            if let CladeEvalOutcome::Evaluated {
                ref mut aligned_span,
                ref mut unaudited_segments,
                ref mut violations,
                ..
            } = evo_3d.clade_outcome
            {
                *aligned_span = aligned_span.map(|sp| self.shift_span(sp));
                for seg in unaudited_segments {
                    *seg = self.shift_span(*seg);
                }
                for viol in violations {
                    viol.query_pos_1based = viol.query_pos_1based.map(|p| self.shift_pos(p));
                }
            }
            for cof in &mut evo_3d.extra_verified_3d_cofactor_spans {
                cof.binding_span = cof.binding_span.map(|sp| self.shift_span(sp));
            }
            if let Some(surf) = evo_3d.surface_audit.as_mut() {
                self.rebase_surface_audit(surf);
            }
            for pos in &mut evo_3d.redox_occupied_cys_1based {
                *pos = self.shift_pos(*pos);
            }
            for cys in &mut evo_3d.raw_tail_exposed_free_cysteines {
                cys.residue_1based = self.shift_pos(cys.residue_1based);
            }
            if let RescueTrackOutcome::Proposed(ref mut muts) = evo_3d.pross_outcome {
                for m in muts {
                    m.position_1based = self.shift_pos(m.position_1based);
                }
            }
            if let RescueTrackOutcome::Proposed(ref mut patches) = evo_3d.serp_outcome {
                for patch in patches {
                    patch.span = self.shift_span(patch.span);
                    for tok in &mut patch.suggested_substitutions {
                        if let Some(shifted) = shift_substitution_token(tok, self.offset0) {
                            *tok = shifted;
                        }
                    }
                }
            }
        }
        if let Some(cols) = evo_3d.aligned_query_cols.take() {
            evo_3d.aligned_query_cols = Some(self.expand_aligned_cols(cols));
        }
        if let Some(mask) = evo_3d.extra_cofactor_pocket_mask.take() {
            evo_3d.extra_cofactor_pocket_mask = Some(FrameMask::from_vec(
                self.expand_frame_mask(mask.as_ref()).into_owned(),
            ));
        }
    }

    fn rebase_surface_audit(self, surf: &mut ChainSurfaceAuditDto) {
        for pair in &mut surf.disulfide_pairs {
            pair.res_i_1based = self.shift_pos(pair.res_i_1based);
            pair.res_j_1based = self.shift_pos(pair.res_j_1based);
        }
        for cys in &mut surf.exposed_free_cysteines {
            cys.residue_1based = self.shift_pos(cys.residue_1based);
        }
        for pos in &mut surf.metal_coordinated_residues {
            *pos = self.shift_pos(*pos);
        }
        for dom in &mut surf.projected_domains {
            dom.query_span = self.shift_span(dom.query_span);
        }
    }

    pub(super) fn rebase_domains_and_linkers(self, dl: &mut ChainDomainsAndLinkers) {
        if self.offset0 == 0 {
            return;
        }
        for dom in &mut dl.domains {
            dom.span = self.shift_span(dom.span);
        }
        for lnk in &mut dl.inter_domain_linkers {
            lnk.span = self.shift_span(lnk.span);
        }
        for m in &mut dl.template_mutations {
            m.pos_1based = self.shift_pos(m.pos_1based);
            m.hgvs_short = format!("{}{}{}", m.ref_residue, m.pos_1based.get(), m.alt_residue);
        }
    }

    pub(super) fn rebase_motifs(self, motifs: &mut PartitionedChainMotifs) {
        if self.offset0 == 0 {
            return;
        }
        for m in &mut motifs.liability_motifs {
            if let Some(old_sp) = m.span {
                let new_sp = self.shift_span(old_sp);
                let old_tok = format!("[{}..={}]", old_sp.start_1based(), old_sp.end_1based());
                let new_tok = format!("[{}..={}]", new_sp.start_1based(), new_sp.end_1based());
                m.display = m.display.replacen(&old_tok, &new_tok, 1);
                m.span = Some(new_sp);
            }
        }
        for site in &mut motifs.nglyc_sites {
            site.span = self.shift_span(site.span);
        }
        for cof in &mut motifs.cofactors {
            cof.binding_span = cof.binding_span.map(|sp| self.shift_span(sp));
        }
    }
}

fn shift_substitution_token(token: &str, offset0: u16) -> Option<String> {
    if offset0 == 0 {
        return None;
    }
    let trimmed = token.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() < 3
        || !bytes[0].is_ascii_alphabetic()
        || !bytes[bytes.len() - 1].is_ascii_alphabetic()
    {
        return None;
    }
    let pos1 = trimmed[1..bytes.len() - 1].parse::<u16>().ok()?;
    let shifted = pos1.checked_add(offset0)?;
    Some(format!(
        "{}{shifted}{}",
        char::from(bytes[0]),
        char::from(bytes[bytes.len() - 1])
    ))
}

fn parse_u16_prefix(s: &str) -> Option<(u16, usize)> {
    let end = s.bytes().take_while(u8::is_ascii_digit).count();
    if end == 0 {
        return None;
    }
    let val = s[..end].parse::<u16>().ok()?;
    Some((val, end))
}

fn shift_text_aa_coords(text: &str, offset0: u16) -> Option<String> {
    if offset0 == 0 || (!text.contains("aa ") && !text.contains("micro-snap at ")) {
        return None;
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    let mut changed = false;

    while i < bytes.len() {
        let at_word_boundary = i == 0 || matches!(bytes[i - 1], b'(' | b' ' | b',' | b'[');
        if at_word_boundary
            && text[i..].starts_with("aa ")
            && let Some((start_pos, digits_len)) = parse_u16_prefix(&text[i + 3..])
            && let Some(shifted_start) = start_pos.checked_add(offset0)
        {
            out.push_str("aa ");
            out.push_str(&shifted_start.to_string());
            let mut next = i + 3 + digits_len;
            if let Some(sep) = if text[next..].starts_with("..=") {
                Some("..=")
            } else if text[next..].starts_with("..") {
                Some("..")
            } else {
                None
            } && let Some((end_pos, end_digits)) = parse_u16_prefix(&text[next + sep.len()..])
                && let Some(shifted_end) = end_pos.checked_add(offset0)
            {
                out.push_str(sep);
                out.push_str(&shifted_end.to_string());
                next += sep.len() + end_digits;
            }
            i = next;
            changed = true;
            continue;
        }
        if text[i..].starts_with("micro-snap at ") {
            let prefix_len = "micro-snap at ".len();
            let rest = &text[i + prefix_len..];
            if let Some(first_b) = rest.as_bytes().first().copied()
                && first_b.is_ascii_uppercase()
                && let Some((pos, digits_len)) = parse_u16_prefix(&rest[1..])
                && let Some(shifted) = pos.checked_add(offset0)
            {
                out.push_str("micro-snap at ");
                out.push(char::from(first_b));
                out.push_str(&shifted.to_string());
                i += prefix_len + 1 + digits_len;
                changed = true;
                continue;
            }
        }
        let ch = text[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    changed.then_some(out)
}

/// Opportunistic reviewed Swiss-Prot reference annotations resolved via exact-sequence lookup
/// against `VaultService::reviewed_reference_vault()` (`INV-S1B-ZERO-COPY-MMAP-1`,
/// `INV-S1B-COORD-REBASE-TOTALITY-3`, `INV-S1B-CURATED-PROVENANCE-HONESTY-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReviewedReferenceHint {
    pub(crate) seq_id: SeqId,
    pub(crate) cluster_id: ClusterId,
    pub(crate) matched_accession: String,
    pub(crate) match_frame: ExactMemberMatchFrame,
    pub(crate) cargo_offset0: u16,
    pub(crate) cargo_sp_override: SignalPeptideOverride,
    pub(crate) eval_sp_override: SignalPeptideOverride,
    pub(crate) curated_sp_cleavage_pos: Option<ConstructPos1>,
    pub(crate) curated_stored_tm: Option<u8>,
    pub(crate) compartment_hints: Vec<String>,
    pub(crate) domains: Vec<ConstructDomainSpanDto>,
}

#[inline]
fn find_subslice_offset(haystack: &[Residue], needle: &[Residue]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn probe_reviewed_exact_seq<S: VaultStorage>(
    ref_vault: &VaultReader<S>,
    seq: &[Residue],
) -> Option<(ClusterId, SeqId)> {
    if seq.is_empty() || seq.len() > usize::from(u16::MAX) {
        return None;
    }
    if let Some(hit) = ref_vault
        .find_exact_centroid_seq_id(seq, None)
        .or_else(|| ref_vault.find_exact_member_in_compact_vault(seq, None))
    {
        return Some(hit);
    }
    if seq.contains(&Residue::U) {
        let mapped: Vec<Residue> = seq
            .iter()
            .map(|&r| if r == Residue::U { Residue::X } else { r })
            .collect();
        return ref_vault
            .find_exact_centroid_seq_id(&mapped, None)
            .or_else(|| ref_vault.find_exact_member_in_compact_vault(&mapped, None));
    }
    None
}

fn extract_bracket_tag_value(desc: &str, prefix: &str) -> Option<String> {
    let start = desc.find('[')?;
    let mut rest = &desc[start..];
    while let Some(open) = rest.find('[') {
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find(']') else {
            break;
        };
        let inside = after_open[..close].trim();
        if let Some(val) = inside.strip_prefix(prefix) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
        rest = &after_open[close + 1..];
    }
    None
}

fn extract_reviewed_compartment_hints(
    meta: &pvault_storage::metadata::MetadataIndex,
    sid: SeqId,
    desc: &str,
) -> Vec<String> {
    let mut hints = Vec::new();
    for loc in SubcellularLocation::ALL {
        if meta.bitmap_for_location(loc).contains(sid.get()) {
            hints.push(loc.as_str().to_owned());
        }
    }
    if hints.is_empty()
        && let Some(sub) = extract_bracket_tag_value(desc, "SUBCELL=")
    {
        hints.push(sub);
    }
    let has_outer_hint = hints.iter().any(|h| {
        h.eq_ignore_ascii_case("outer_membrane") || h.eq_ignore_ascii_case("cell_outer_membrane")
    });
    if !has_outer_hint {
        let subcell_mentions_outer = extract_bracket_tag_value(desc, "SUBCELL=").is_some_and(|s| {
            let low = s.to_ascii_lowercase();
            low.contains("outer membrane") || low.contains("outer_membrane")
        });
        let desc_lower = desc.to_ascii_lowercase();
        let desc_mentions_outer_barrel = (meta
            .bitmap_for_location(SubcellularLocation::CellMembrane)
            .contains(sid.get())
            || desc_lower.contains("outer membrane"))
            && (desc_lower.contains("outer membrane") || desc_lower.contains("porin"));
        if subcell_mentions_outer || desc_mentions_outer_barrel {
            hints.push("outer_membrane".to_owned());
        }
    }
    hints
}

fn resolve_reviewed_curated_sp_and_tm<S: VaultStorage>(
    ref_vault: &VaultReader<S>,
    sid: SeqId,
    matched_seq: &[Residue],
    match_frame: ExactMemberMatchFrame,
    cargo_offset0: u16,
    query_len: usize,
) -> (
    SignalPeptideOverride,
    SignalPeptideOverride,
    Option<ConstructPos1>,
    Option<u8>,
) {
    if !ref_vault.has_curated_signal_peptide() {
        return (
            SignalPeptideOverride::Predicted,
            SignalPeptideOverride::Predicted,
            None,
            None,
        );
    }
    let Some(soa) = ref_vault.index_view().soa_biophys() else {
        return (
            SignalPeptideOverride::Predicted,
            SignalPeptideOverride::Predicted,
            None,
            None,
        );
    };
    let raw = soa.raw_seq_biophys(sid.get() as usize);
    let sp_flag = unpack_topology_sp(raw.topology_q);
    let stored_tm = unpack_topology_tm(raw.topology_q);
    let native_cleavage_end = if sp_flag {
        let resolved = resolve_signal_peptide_residues(
            PolypeptideSlice::full_length(matched_seq),
            SignalPeptideOverride::curated_flag(true),
        );
        NonZeroU16::new(resolved.cleavage_end)
            .filter(|pos| usize::from(pos.get()) <= matched_seq.len())
    } else {
        None
    };
    let cargo_sp_override = SignalPeptideOverride::Curated {
        has_signal_peptide: sp_flag,
        cleavage_end: native_cleavage_end,
    };
    let curated_sp_cleavage_pos = native_cleavage_end.and_then(|pos| {
        let shifted = pos.get().checked_add(cargo_offset0)?;
        (usize::from(shifted) <= query_len)
            .then(|| ConstructPos1::new(shifted))
            .flatten()
    });
    let (eval_sp_override, curated_stored_tm) = match match_frame {
        ExactMemberMatchFrame::FullLengthVerbatim
        | ExactMemberMatchFrame::CTermCassetteStripped => (
            cargo_sp_override,
            (stored_tm < TOPOLOGY_TM_SENTINEL).then_some(stored_tm),
        ),
        // INV-D1-EXACT-ANCHOR-4 / INV-S2A-2: when an N-terminal synthetic cassette shifts
        // coordinates, always evaluate eval-frame residue 1 via SignalP-HMM (`Predicted`) so
        // exogenous secretory leaders (e.g., IgK-His6-TEV-CAH2) are never curated-suppressed.
        ExactMemberMatchFrame::NTermCassetteShifted => (SignalPeptideOverride::Predicted, None),
    };
    (
        cargo_sp_override,
        eval_sp_override,
        curated_sp_cleavage_pos,
        curated_stored_tm,
    )
}

fn resolve_pdom_family_label<S: VaultStorage>(
    reader: &VaultReader<S>,
    family_id: u32,
    seq_id: SeqId,
) -> Option<String> {
    if let Some(fid) = pvault_core::types::FamilyId::new(family_id)
        && let Some(name) = reader.metadata().family_name(fid)
        && !name.is_empty()
    {
        return Some(name.to_owned());
    }
    reader
        .index_view()
        .cluster_id_for_seq(seq_id)
        .and_then(|cid| reader.family_for_cluster(cid))
        .map(|(_, name)| name.into_owned())
        .filter(|n| !n.is_empty())
}

fn collect_pdom_raw_spans_from_reader<S: VaultStorage>(
    reader: &VaultReader<S>,
    seed_seq_id: Option<SeqId>,
    uniprot_stem: &str,
) -> Vec<([u16; 2], Option<String>)> {
    let Some(dom) = reader.domain_sidecar() else {
        return Vec::new();
    };
    if let Some(sid) = seed_seq_id {
        if let Some(loci) =
            pvault_query::reader::lookup::collect_pdom_csr_loci_for_seq_id(reader, sid, None)
            && !loci.is_empty()
        {
            return loci
                .into_iter()
                .filter_map(|locus| {
                    let sp = locus.canon_span_1based?;
                    let label = resolve_pdom_family_label(reader, locus.family_id, locus.seq_id);
                    Some(([sp.start_1based(), sp.end_1based()], label))
                })
                .collect();
        }
        if let Some(sp) = dom.domain_span1_for_seq(sid) {
            let label = resolve_pdom_family_label(reader, 0, sid);
            return vec![([sp.start_1based(), sp.end_1based()], label)];
        }
        return Vec::new();
    }
    if uniprot_stem.is_empty() {
        return Vec::new();
    }
    if let Some(loci) = pvault_query::reader::lookup::collect_pdom_csr_loci_for_stem(
        reader,
        uniprot_stem,
        &[],
        None,
        pvault_query::reader::lookup::PdomSeedLookupMode::FastPrefixOnly,
    ) && !loci.is_empty()
    {
        return loci
            .into_iter()
            .filter_map(|locus| {
                let sp = locus.canon_span_1based?;
                let label = resolve_pdom_family_label(reader, locus.family_id, locus.seq_id);
                Some(([sp.start_1based(), sp.end_1based()], label))
            })
            .collect();
    }
    let limit = NonZeroU32::new(64).unwrap_or(NonZeroU32::MIN);
    let hits = reader.metadata().scan_accession_prefix(uniprot_stem, limit);
    let mut out = Vec::new();
    for (sid, acc) in hits {
        let acc_stem = pvault_storage::pdom::extract_uniprot_protein_stem(&acc);
        if !acc_stem.eq_ignore_ascii_case(uniprot_stem) {
            continue;
        }
        if let Some(sp) = dom.domain_span1_for_seq(sid) {
            let label = resolve_pdom_family_label(reader, 0, sid);
            out.push(([sp.start_1based(), sp.end_1based()], label));
        }
    }
    out
}

fn rebase_native_pdom_spans(
    raw_spans: &[([u16; 2], Option<String>)],
    matched_len: usize,
    cargo_offset0: u16,
    query_len: usize,
) -> Vec<ConstructDomainSpanDto> {
    let Ok(matched_len_u16) = u16::try_from(matched_len) else {
        return Vec::new();
    };
    if matched_len_u16 == 0 || query_len == 0 {
        return Vec::new();
    }
    let mut staged: Vec<([u16; 2], Option<String>)> = raw_spans
        .iter()
        .filter_map(|&([s1, e1], ref label)| {
            // INV-S1B-COORD-REBASE-TOTALITY-3: validate strictly against native 1..=matched_len
            // before checked +cargo_offset0 rebasing (preventing C-tag or longer-isoform bleed).
            if s1 == 0 || s1 > matched_len_u16 || e1 < s1 {
                return None;
            }
            let clamped_e1 = e1.min(matched_len_u16);
            let shifted_s1 = s1.checked_add(cargo_offset0)?;
            let shifted_e1 = clamped_e1.checked_add(cargo_offset0)?;
            if usize::from(shifted_e1) > query_len {
                return None;
            }
            Some(([shifted_s1, shifted_e1], label.clone()))
        })
        .collect();
    staged.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out: Vec<ConstructDomainSpanDto> = Vec::with_capacity(staged.len());
    for ([s1, e1], label_opt) in staged {
        if let Some(prev) = out.last()
            && s1 <= prev.span.end_1based()
        {
            continue;
        }
        if let Some(span) = ConstructSpan1::from_raw_1based(s1, e1) {
            let label = label_opt
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| format!("Domain {}", out.len() + 1));
            out.push(ConstructDomainSpanDto {
                span,
                source: ConstructDomainSource::PfamPdom,
                label,
            });
        }
    }
    out
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Opportunistically resolves curated Swiss-Prot `FT SIGNAL`, subcellular compartment hints,
    /// and fallback `.pdom` domain spans from `self.reviewed_reference_vault()` for an unreviewed
    /// primary vault (`INV-S1B-ZERO-COPY-MMAP-1`, `INV-S1B-BOUNDED-SIDE-LOOKUP-2`).
    ///
    /// Returns `None` immediately with zero overhead when `reviewed_reference_vault` is `None`.
    #[must_use]
    pub(crate) fn lookup_reviewed_reference_hint(
        self,
        query_residues: &[Residue],
        cargo_residues: &[Residue],
    ) -> Option<ReviewedReferenceHint> {
        let ref_vault = self.reviewed_reference_vault()?;
        if query_residues.is_empty() {
            return None;
        }

        let (cluster_id, seq_id, matched_seq, cargo_offset0, match_frame) =
            if let Some((cid, sid)) = probe_reviewed_exact_seq(ref_vault, query_residues) {
                (
                    cid,
                    sid,
                    query_residues,
                    0u16,
                    ExactMemberMatchFrame::FullLengthVerbatim,
                )
            } else if !cargo_residues.is_empty() && cargo_residues != query_residues {
                let offset = find_subslice_offset(query_residues, cargo_residues)?;
                let offset0 = u16::try_from(offset).ok()?;
                let (cid, sid) = probe_reviewed_exact_seq(ref_vault, cargo_residues)?;
                let frame = if offset0 > 0 {
                    ExactMemberMatchFrame::NTermCassetteShifted
                } else {
                    ExactMemberMatchFrame::CTermCassetteStripped
                };
                (cid, sid, cargo_residues, offset0, frame)
            } else {
                return None;
            };

        let ref_meta = ref_vault.metadata();
        let (matched_accession, desc) = ref_meta
            .get_header(seq_id)
            .unwrap_or_else(|_| (format!("seq_{}", seq_id.get()), String::new()));

        let (cargo_sp_override, eval_sp_override, curated_sp_cleavage_pos, curated_stored_tm) =
            resolve_reviewed_curated_sp_and_tm(
                ref_vault,
                seq_id,
                matched_seq,
                match_frame,
                cargo_offset0,
                query_residues.len(),
            );
        let compartment_hints = extract_reviewed_compartment_hints(ref_meta, seq_id, &desc);

        let stem = pvault_storage::pdom::extract_uniprot_protein_stem(&matched_accession);
        let mut raw_pdom_spans = collect_pdom_raw_spans_from_reader(ref_vault, Some(seq_id), stem);
        if raw_pdom_spans.is_empty() && !stem.is_empty() {
            for dom_reader in self.domain_vaults() {
                let spans = collect_pdom_raw_spans_from_reader(dom_reader, None, stem);
                if !spans.is_empty() {
                    raw_pdom_spans = spans;
                    break;
                }
            }
        }
        let domains = rebase_native_pdom_spans(
            &raw_pdom_spans,
            matched_seq.len(),
            cargo_offset0,
            query_residues.len(),
        );

        Some(ReviewedReferenceHint {
            seq_id,
            cluster_id,
            matched_accession,
            match_frame,
            cargo_offset0,
            cargo_sp_override,
            eval_sp_override,
            curated_sp_cleavage_pos,
            curated_stored_tm,
            compartment_hints,
            domains,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::{
        DatasetProvenance, ProvenancePreset, RawSeqBiophys, TopologyMode, VaultEntityKind,
    };
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::{CuratedSignalPeptideMode, VaultWriter};
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    /// Canonical 110-aa human preproinsulin (`P01308`, SP `1..=24`, mature `25..=110`).
    const INS_HUMAN_110: &str = concat!(
        "MALWMRLLPLLALLALWGPDPAAA",
        "FVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
    );

    fn parse_res(s: &str) -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid residue"))
            .collect()
    }

    fn build_unreviewed_primary_vault(dir: &std::path::Path) -> Arc<VaultReader<LocalMmapStorage>> {
        let sto =
            format!("# STOCKHOLM 1.0\n#=GF ID UniRef30Fam\nUniRef100_UNK {INS_HUMAN_110}\n//\n");
        let path = dir.join("uniref30_2601.pvault");
        let mut w = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
            DatasetProvenance::from_preset(ProvenancePreset::UniRef30, "2026_01"),
        );
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).expect("sto");
        w.finish(&path).expect("finish primary");
        Arc::new(VaultReader::open(LocalMmapStorage::open(&path).expect("mmap")).expect("open"))
    }

    fn build_curated_sprot_reference_vault(
        dir: &std::path::Path,
    ) -> (
        Arc<VaultReader<LocalMmapStorage>>,
        Vec<Residue>,
        Vec<Residue>,
    ) {
        let centroid_res = parse_res(INS_HUMAN_110);
        // Non-centroid member in the same multi-member cluster (single point variant at pos 50)
        let mut member_res = centroid_res.clone();
        member_res[50] = Residue::A;
        let member_str: String = member_res.iter().map(|r| r.to_char()).collect();
        let (mut cent_bio, cent_ovf) =
            RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
                PolypeptideSlice::full_length(&centroid_res),
                SignalPeptideOverride::curated_with_end(true, 24),
            );
        let (mut mem_bio, mem_ovf) = RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
            PolypeptideSlice::full_length(&member_res),
            SignalPeptideOverride::curated_with_end(true, 24),
        );
        cent_bio.topology_q = pvault_core::types::pack_topology_q(1, 0, true);
        mem_bio.topology_q = pvault_core::types::pack_topology_q(0, 0, true);

        let sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n",
                "#=GF ID SP_INS\n",
                "#=GF AC SP00001\n",
                "#=GS sp|P01308|INS_HUMAN DE Insulin OS=Homo sapiens [SUBCELL=Secreted]\n",
                "#=GS sp|P01309|INS_VAR DE Insulin variant OS=Homo sapiens [SUBCELL=Secreted]\n",
                "sp|P01308|INS_HUMAN {cent}\n",
                "sp|P01309|INS_VAR {mem}\n",
                "//\n"
            ),
            cent = INS_HUMAN_110,
            mem = member_str
        );
        let path = dir.join("sprot2503.pvault");
        let mut w = VaultWriter::new(TopologyMode::Monolithic)
            .with_provenance(DatasetProvenance::from_preset(
                ProvenancePreset::UniProtSwissProt,
                "2025_03",
            ))
            .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
            c.members[0].pre_biophys = Some(cent_bio);
            c.members[0].pre_biophys_overflow = cent_ovf;
            c.members[1].pre_biophys = Some(mem_bio);
            c.members[1].pre_biophys_overflow = mem_ovf;
            w.add_cluster(c)
        })
        .expect("parse curated stockholm");
        w.finish(&path).expect("finish sprot");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&path).expect("mmap")).expect("open"),
        );
        assert!(reader.has_curated_signal_peptide());
        (reader, centroid_res, member_res)
    }

    fn build_companion_pdom_vault(dir: &std::path::Path) -> Arc<VaultReader<LocalMmapStorage>> {
        // Two domains on P01308: one valid in-bounds (25..=108), plus one longer-isoform span
        // (115..=140) that MUST be dropped during native 1..=110 validation (zero C-tag bleed!).
        let dom1 = &INS_HUMAN_110[24..108];
        let dom2 = "ACDEFGHIKLMNPQRSTVWYACDEFG";
        let sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n",
                "#=GF ID Insulin\n",
                "#=GF AC PF00049.1\n",
                "P01308.1/25-108 {dom1}\n",
                "//\n",
                "# STOCKHOLM 1.0\n",
                "#=GF ID IsoformTail\n",
                "#=GF AC PF99999.1\n",
                "P01308.1/115-140 {dom2}\n",
                "//\n"
            ),
            dom1 = dom1,
            dom2 = dom2
        );
        let path = dir.join("pfam_a.pvault");
        let mut w = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::DomainSlice)
            .with_provenance(DatasetProvenance::from_preset(
                ProvenancePreset::PfamA,
                "37.0",
            ));
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).expect("sto");
        w.finish(&path).expect("finish pdom");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&path).expect("mmap")).expect("open"),
        );
        assert!(reader.domain_sidecar().is_some());
        reader
    }

    #[test]
    fn test_reviewed_reference_hint_full_length_and_non_centroid() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let primary = build_unreviewed_primary_vault(tmp.path());
        let (sprot, centroid_res, member_res) = build_curated_sprot_reference_vault(tmp.path());
        let pfam = build_companion_pdom_vault(tmp.path());

        // Standalone service without reviewed_reference_vault returns None immediately
        let standalone =
            VaultService::new(Arc::clone(&primary)).with_domain_vault(Arc::clone(&pfam));
        assert!(
            crate::AuditSvc(&standalone)
                .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
                .is_none()
        );

        let bridged = standalone.with_reviewed_reference_vault(Arc::clone(&sprot));
        let audit = crate::AuditSvc(&bridged);

        // Full-length exact centroid match
        let full_hint = audit
            .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
            .expect("full-length centroid hint");
        assert_eq!(full_hint.matched_accession, "sp|P01308|INS_HUMAN");
        assert_eq!(
            full_hint.match_frame,
            ExactMemberMatchFrame::FullLengthVerbatim
        );
        assert_eq!(full_hint.cargo_offset0, 0);
        assert!(matches!(
            full_hint.cargo_sp_override,
            SignalPeptideOverride::Curated {
                has_signal_peptide: true,
                cleavage_end: Some(_)
            }
        ));
        assert_eq!(full_hint.eval_sp_override, full_hint.cargo_sp_override);
        let native_sp = full_hint
            .curated_sp_cleavage_pos
            .expect("curated SP cleavage pos")
            .get();
        assert!((15..=48).contains(&native_sp));
        assert_eq!(full_hint.curated_stored_tm, Some(1));
        assert!(
            full_hint
                .compartment_hints
                .iter()
                .any(|h| h.eq_ignore_ascii_case("Secreted"))
        );
        assert_eq!(
            full_hint.domains.len(),
            1,
            "out-of-bounds isoform span dropped"
        );
        assert_eq!(full_hint.domains[0].span.start_1based(), 25);
        assert_eq!(full_hint.domains[0].span.end_1based(), 108);
        assert_eq!(full_hint.domains[0].source, ConstructDomainSource::PfamPdom);
        assert_eq!(full_hint.domains[0].label, "PF00049");

        // Non-centroid multi-member exact match (Pass 1b compact-vault path)
        let member_hint = audit
            .lookup_reviewed_reference_hint(&member_res, &member_res)
            .expect("non-centroid member hint");
        assert_eq!(member_hint.matched_accession, "sp|P01309|INS_VAR");
        assert_eq!(member_hint.curated_stored_tm, Some(0));
        assert!(member_hint.curated_sp_cleavage_pos.is_some());
    }

    #[test]
    fn test_reviewed_reference_hint_tagged_rebasing_and_abstention() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let primary = build_unreviewed_primary_vault(tmp.path());
        let (sprot, centroid_res, _member_res) = build_curated_sprot_reference_vault(tmp.path());
        let pfam = build_companion_pdom_vault(tmp.path());
        let bridged = VaultService::new(primary)
            .with_domain_vault(pfam)
            .with_reviewed_reference_vault(sprot);
        let audit = crate::AuditSvc(&bridged);
        let native_sp = audit
            .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
            .and_then(|h| h.curated_sp_cleavage_pos)
            .expect("native SP")
            .get();

        // N-tagged construct (13-aa His6 prefix + native curated SP cargo):
        // verifies +tag_len coordinate rebasing & INV-D1-EXACT-ANCHOR-4 eval_sp_override/tm
        let n_tag = parse_res("MGSSHHHHHHSSG");
        let tag_len = u16::try_from(n_tag.len()).expect("tag len");
        let mut n_tagged = n_tag;
        n_tagged.extend_from_slice(&centroid_res);
        let n_hint = audit
            .lookup_reviewed_reference_hint(&n_tagged, &centroid_res)
            .expect("N-tagged cargo fallback hint");
        assert_eq!(
            n_hint.match_frame,
            ExactMemberMatchFrame::NTermCassetteShifted
        );
        assert_eq!(n_hint.cargo_offset0, tag_len);
        assert_eq!(
            n_hint.curated_sp_cleavage_pos.map(ConstructPos1::get),
            Some(native_sp + tag_len)
        );
        assert_eq!(n_hint.eval_sp_override, SignalPeptideOverride::Predicted);
        assert_eq!(n_hint.curated_stored_tm, None);
        assert_eq!(n_hint.domains.len(), 1);
        assert_eq!(n_hint.domains[0].span.start_1based(), 25 + tag_len);
        assert_eq!(n_hint.domains[0].span.end_1based(), 108 + tag_len);

        // C-tagged construct (native cargo + 30-aa synthetic C-tag):
        // verifies CTermCassetteStripped & zero bleed of isoform span 115..=140 into C-tag
        let c_tag = parse_res("GSGSGSGSGSGSGSGSGSGSGSGSGSGSGS");
        let mut c_tagged = centroid_res.clone();
        c_tagged.extend_from_slice(&c_tag);
        let c_hint = audit
            .lookup_reviewed_reference_hint(&c_tagged, &centroid_res)
            .expect("C-tagged cargo fallback hint");
        assert_eq!(
            c_hint.match_frame,
            ExactMemberMatchFrame::CTermCassetteStripped
        );
        assert_eq!(c_hint.cargo_offset0, 0);
        assert_eq!(c_hint.curated_stored_tm, Some(1));
        assert_eq!(
            c_hint.domains.len(),
            1,
            "native 1..=110 bound must drop isoform 115..=140 even though query len is 140"
        );
        assert_eq!(c_hint.domains[0].span.end_1based(), 108);

        // Unrelated sequence and non-subslice cargo abstain cleanly
        let unrelated = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
        assert!(
            audit
                .lookup_reviewed_reference_hint(&unrelated, &unrelated)
                .is_none()
        );
        assert!(
            audit
                .lookup_reviewed_reference_hint(&unrelated, &centroid_res)
                .is_none()
        );
    }

    #[test]
    fn test_reviewed_reference_hint_shifted_non_sp_cargo_preserves_exogenous_leader() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let unrelated = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
        let mut no_sp_bio = RawSeqBiophys::from_polypeptide_with_sp_override(
            PolypeptideSlice::full_length(&unrelated),
            SignalPeptideOverride::curated_flag(false),
        );
        no_sp_bio.topology_q = pvault_core::types::pack_topology_q(0, 0, false);
        let no_sp_sto = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID SP_CYTO\n",
            "sp|P00918|CAH2_HUMAN ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
            "//\n"
        );
        let no_sp_path = tmp.path().join("sprot_nosp.pvault");
        let mut w_nosp = VaultWriter::new(TopologyMode::Monolithic)
            .with_provenance(DatasetProvenance::from_preset(
                ProvenancePreset::UniProtSwissProt,
                "2025_03",
            ))
            .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
        parse_stockholm_stream(Cursor::new(no_sp_sto.as_bytes()), |mut c| {
            c.members[0].pre_biophys = Some(no_sp_bio);
            w_nosp.add_cluster(c)
        })
        .expect("parse no-sp stockholm");
        w_nosp.finish(&no_sp_path).expect("finish no-sp sprot");
        let no_sp_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&no_sp_path).expect("mmap"))
                .expect("open no-sp"),
        );
        let bridged_nosp = VaultService::new(build_unreviewed_primary_vault(tmp.path()))
            .with_reviewed_reference_vault(no_sp_reader);
        let mut igk_tagged = parse_res("METDTLLLWVLLLWVPGSTGDHHHHHHENLYFQG");
        igk_tagged.extend_from_slice(&unrelated);
        let shifted_nosp_hint = crate::AuditSvc(&bridged_nosp)
            .lookup_reviewed_reference_hint(&igk_tagged, &unrelated)
            .expect("shifted non-SP cargo hint");
        assert_eq!(
            shifted_nosp_hint.cargo_sp_override,
            SignalPeptideOverride::curated_flag(false)
        );
        assert_eq!(
            shifted_nosp_hint.eval_sp_override,
            SignalPeptideOverride::Predicted,
            "NTermCassetteShifted must keep eval_sp_override = Predicted for exogenous leaders"
        );
    }
}
