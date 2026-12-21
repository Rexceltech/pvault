//! Typed Sequence Coordinate Frames & Cargo-to-Expressed Rebasing
//! (`pvault_audit::chain_eval::frames`).
//!
//! Separates the full submitted expressed construct (`ExpressedPolypeptide<'a>`) from the
//! post-cleavage mature polypeptide (`MatureCargoView<'a>`) at compile time, and centralizes
//! total cargo-to-expressed 1-based coordinate rebasing (`CargoToExpressedFrame`) for N- and
//! C-terminal built-in fusion constructs (`INV-W2A-THREE-PHASE-BIFURCATION-2`, `INV-W0-1`).

use super::biology::ResolvedSignalPeptide;
use super::motifs::PartitionedChainMotifs;
use super::outcomes::CladeEvalOutcome;
use super::{ChainHomologyStage2, ChainStructureStage3};
use crate::ExactMemberAnchor;
use crate::ExactMemberMatchFrame;
use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto};
use crate::linkers_orthologs::ChainDomainsAndLinkers;
use crate::surface_and_rescue::ResolvedDualTrackTemplates;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, CleavageMatureProfileDto, ExtremeCTagPolicy, FusionTagTerminus,
    MIN_MATURE_CORE_LEN, ProteaseCutHit, SignalPeptideOverride, TopologySpanDto, TopologySpanKind,
    detect_builtin_fusion_tag, peel_chained_n_terminal_protease,
    scan_terminal_engineering_cassettes_with_policy,
};
use pvault_core::types::{
    CentroidCol, CentroidCol0, ClusterId, Construct, ConstructPos1, ConstructSpan1, FrameMaskRef,
    FrameProjection, P3dChainId, PolypeptideSlice, Pos0, Residue, SeqHash64, SeqId,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::VaultLookupExt;
use pvault_query::service::colabfold::{ChainClusterHitCsr, ChainStructuralHitCsr};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, P3dPackedResidueTable, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use std::borrow::Cow;
use std::num::NonZeroU32;
use std::ops::Range;

pub(crate) use pvault_core::biophysics::{
    is_low_complexity_sequence, shannon_sequence_entropy_bits,
};

/// Returns `true` iff `counts` (total length `n > 0`) violates either the `> 20%` `Residue::X`
/// unmodeled-sidechain guard (`INV-W1A-X-GUARD-3LAYER-2`) or the Wootton & Federhen (1993)
/// low-complexity guard $H(\mathbf{p}) < 0.5$ bits (`INV-W4C-POLYALA-ENTROPY-4`), routed through
/// the exact Schur-concavity fast path in `pvault_core::biophysics::counts_are_low_complexity`.
#[inline]
#[must_use]
fn counts_are_unmodeled_or_low_complexity(counts: &[u32; Residue::COUNT], n: usize) -> bool {
    let x_count = counts[Residue::X.as_usize()] as usize;
    if x_count.saturating_mul(5) > n {
        return true;
    }
    pvault_core::biophysics::counts_are_low_complexity(counts)
}

/// Combined unmodeled-sidechain (`> 20%` `Residue::X`, `INV-W1A-X-GUARD-3LAYER-2`) and
/// Wootton & Federhen (1993) low-complexity poly-`ALA` trace (`H < 0.5` bits,
/// `INV-W4C-POLYALA-ENTROPY-4`) predicate over a residue slice in a single $O(N)$ pass.
#[must_use]
fn is_unmodeled_or_low_complexity_residues(residues: &[Residue]) -> bool {
    let n = residues.len();
    if n == 0 {
        return true;
    }
    let counts = pvault_core::biophysics::count_residues_26(residues);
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

    #[inline]
    #[must_use]
    pub(crate) const fn stripped_n_term(self) -> bool {
        matches!(self, Self::NTermOnly | Self::BothTermini)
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
/// Closed 1-byte Stage-0 short-circuit reason (`INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`,
/// `INV-P2-7-ULTRA-SHORT-PEPTIDE`, `INV-W1A-X-GUARD-3LAYER-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ShortCircuitReason {
    /// Chain `< MIN_PROTEIN_AUDIT_PEPTIDE_LEN` (`10 aa`): short-circuits globular biophysics,
    /// topology, buffer/pI, homology, and 3D pipelines cleanly.
    TooShortPeptide = 0,
    /// Chain flagged `NUCLEOTIDE_LIKE_SEQUENCE`.
    NucleotideLikeSequence = 1,
    /// Chain flagged `AMBIGUOUS_RESIDUE_SEQUENCE`.
    AmbiguousResidueSequence = 2,
    /// Leading internal stop codon at raw position 1 (`*MKVL...`) truncated expressed polypeptide
    /// to `0 aa` (`INV-W7-7`).
    LeadingInternalStopCodon = 3,
}

impl ShortCircuitReason {
    /// Monotonic precedence rank for short-circuit conflict resolution:
    /// `LeadingInternalStopCodon > AmbiguousResidueSequence > NucleotideLikeSequence > TooShortPeptide`.
    #[inline]
    #[must_use]
    pub(crate) const fn precedence_rank(self) -> u8 {
        match self {
            Self::TooShortPeptide => 1,
            Self::NucleotideLikeSequence => 2,
            Self::AmbiguousResidueSequence => 3,
            Self::LeadingInternalStopCodon => 4,
        }
    }
}

/// Closed 1-byte execution regime for non-short-circuited valid protein/peptide chains
/// (`INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
///
/// Stage 2–4 evaluation functions accept `(EvaluatedChainKind, &ValidPreparedChain)` so
/// short-circuited chains are physically excluded at compile time.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum EvaluatedChainKind {
    /// Normal protein chain audited across 1D biophysics, homology, 3D, and evolutionary layers.
    #[default]
    FullProtein = 0,
    /// Chain `< SYNCMER_BYPASS_QUERY_LEN` (`16 aa`) on a large unfiltered vault: runs fast $O(L)$
    /// 1D biophysics/cleavage/buffer/N-degron checks and skips homology/3D search cleanly.
    ShortPeptide1d = 1,
}

impl EvaluatedChainKind {
    #[inline]
    #[must_use]
    pub(crate) const fn is_full_protein(self) -> bool {
        matches!(self, Self::FullProtein)
    }
}

/// Request-scoped memoization of the Stage-1 cluster-level conserved C-terminal `EPEA` check
/// (`INV-L9-EPEA-CACHE-1`), eliminating redundant 16-member cluster decodes in Stage 4 when the
/// evaluated `eval_chain` slice and resolved `ClusterId` match identically (`0 B` persistent RAM).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConservedCtermEpeaCache {
    pub(crate) cluster_id: ClusterId,
    pub(crate) conserved: bool,
}

/// Prepared valid protein/peptide chain carrying `expressed_chain`, `eval_chain`, and tag-stripped
/// `cargo_chain` (`INV-SEAM-5`, `INV-W4C-CARGO-NORM-1`, `INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
#[derive(Clone, Debug)]
pub(crate) struct ValidPreparedChain {
    pub(crate) expressed_chain: ParsedFastaChain,
    pub(crate) eval_chain: ParsedFastaChain,
    pub(crate) cargo_chain: ParsedFastaChain,
    pub(crate) cargo_offset_in_eval: u16,
    pub(crate) cassette_strip_kind: CassetteStripKind,
    /// Indicates whether `cargo_chain` starts at a 1-aa N-terminal protease `P1'` scar
    /// (`BlockedPro` after a sterically blocked site, or `CleavableNonGs` after a cleavable
    /// non-`G/S` `P1'` site such as `ENLYFQ↓R`), enabling safe `&residues[1..]` search/3D probing
    /// strictly after verbatim full-length probing (`INV-CORE-UNIFIED-PIPELINE-7`).
    pub(crate) n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar,
    pub(crate) builtin_fusion: Option<BuiltInFusionTagHit>,
    /// Stage-1 memoized conserved C-terminal `EPEA` verdict for `eval_chain.residues` when
    /// evaluated verbatim (`n_s0 == 0 && c_e0_no_epea == eval_len`, `INV-L9-EPEA-CACHE-1`).
    pub(crate) conserved_cterm_epea_cache: Option<ConservedCtermEpeaCache>,
    /// Ingress raw-to-expressed coordinate map (`INV-W1-COORD-SSOT-4`).
    pub(crate) coord_map: crate::fasta_input::RawToExpressedCoordMap,
}

impl ValidPreparedChain {
    #[must_use]
    pub(crate) fn from_raw(chain: ParsedFastaChain) -> Self {
        let len = chain.residues.len();
        Self::from_raw_with_coord_map(
            chain,
            crate::fasta_input::RawToExpressedCoordMap::identity(len),
        )
    }

    #[must_use]
    pub(crate) fn from_raw_with_coord_map(
        chain: ParsedFastaChain,
        coord_map: crate::fasta_input::RawToExpressedCoordMap,
    ) -> Self {
        Self {
            expressed_chain: chain.clone(),
            eval_chain: chain.clone(),
            cargo_chain: chain,
            cargo_offset_in_eval: 0,
            cassette_strip_kind: CassetteStripKind::None,
            n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar::None,
            builtin_fusion: None,
            conserved_cterm_epea_cache: None,
            coord_map,
        }
    }

    /// Returns the 0-based start offset of `cargo_chain` inside `expressed_chain` (combining any
    /// built-in N-terminal fusion offset with `cargo_offset_in_eval`).
    #[inline]
    #[must_use]
    pub(crate) fn cargo_offset_in_expressed(&self) -> usize {
        let eval_offset0 = self.builtin_fusion.map_or(0usize, |hit| {
            usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1))
        });
        eval_offset0.saturating_add(usize::from(self.cargo_offset_in_eval))
    }
}

/// Consuming per-chain Stage-1 typestate replacing `PreparedChain { execution_mode }` + parallel
/// `chain_modes: &[ChainAuditExecutionMode]` slices (`INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
#[derive(Clone, Debug)]
pub(crate) enum PreparedChainState {
    ShortCircuited {
        expressed_chain: ParsedFastaChain,
        reason: ShortCircuitReason,
    },
    ShortPeptide1d(Box<ValidPreparedChain>),
    FullProtein(Box<ValidPreparedChain>),
}

impl PreparedChainState {
    #[must_use]
    pub(crate) fn from_raw_full(chain: ParsedFastaChain) -> Self {
        Self::FullProtein(Box::new(ValidPreparedChain::from_raw(chain)))
    }

    #[inline]
    #[must_use]
    pub(crate) fn expressed_chain(&self) -> &ParsedFastaChain {
        match self {
            Self::ShortCircuited {
                expressed_chain, ..
            } => expressed_chain,
            Self::ShortPeptide1d(v) | Self::FullProtein(v) => &v.expressed_chain,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn cargo_chain(&self) -> &ParsedFastaChain {
        match self {
            Self::ShortCircuited {
                expressed_chain, ..
            } => expressed_chain,
            Self::ShortPeptide1d(v) | Self::FullProtein(v) => &v.cargo_chain,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn eval_chain(&self) -> &ParsedFastaChain {
        match self {
            Self::ShortCircuited {
                expressed_chain, ..
            } => expressed_chain,
            Self::ShortPeptide1d(v) | Self::FullProtein(v) => &v.eval_chain,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn evaluated_kind(&self) -> Option<EvaluatedChainKind> {
        match self {
            Self::ShortCircuited { .. } => None,
            Self::ShortPeptide1d(_) => Some(EvaluatedChainKind::ShortPeptide1d),
            Self::FullProtein(_) => Some(EvaluatedChainKind::FullProtein),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn as_valid_chain(&self) -> Option<&ValidPreparedChain> {
        match self {
            Self::ShortCircuited { .. } => None,
            Self::ShortPeptide1d(v) | Self::FullProtein(v) => Some(v),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn as_valid(&self) -> Option<(EvaluatedChainKind, &ValidPreparedChain)> {
        match self {
            Self::ShortCircuited { .. } => None,
            Self::ShortPeptide1d(v) => Some((EvaluatedChainKind::ShortPeptide1d, v)),
            Self::FullProtein(v) => Some((EvaluatedChainKind::FullProtein, v)),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn as_full_protein(&self) -> Option<&ValidPreparedChain> {
        match self {
            Self::FullProtein(v) => Some(v),
            Self::ShortCircuited { .. } | Self::ShortPeptide1d(_) => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_full_protein(&self) -> bool {
        matches!(self, Self::FullProtein(_))
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_valid_protein(&self) -> bool {
        matches!(self, Self::FullProtein(_) | Self::ShortPeptide1d(_))
    }
}

/// Source resolution override for a parent-anchored 3D template target
/// (`INV-W14B-PARENT-3D-ANCHOR-SSOT-1`, `INV-INLINE-3D-NO-P3D-ALIAS-2`).
#[derive(Clone)]
pub(crate) enum ParentTemplateSourceOverride {
    /// Explicit `.p3d` parent chain (`ResolvedParentSource::P3dTemplate`): load directly without
    /// mutant `structural_hits` displacement.
    DirectP3dChain(P3dChainId),
    /// In-memory parsed `.pdb`/`.cif` or staged `@s_<16-hex>` parent chain
    /// (`ResolvedParentSource::InlineStructure`): bind directly even when `structure_vault == None`.
    DirectInlineStructure(std::sync::Arc<PrecomputedCluster3d>),
    /// Vault-sequence or raw-sequence parent: resolve structural hits and templates strictly in
    /// `parent_ref_chain` coordinates (`ExactWtTier::ExactWt` outranks mutant deposits).
    VaultAnchored {
        target_cid: Option<ClusterId>,
        exact_anchor: Option<ExactMemberAnchor>,
    },
}

impl core::fmt::Debug for ParentTemplateSourceOverride {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::DirectP3dChain(cid) => f.debug_tuple("DirectP3dChain").field(cid).finish(),
            Self::DirectInlineStructure(p3d) => f
                .debug_struct("DirectInlineStructure")
                .field("atoms_len", &p3d.atoms0.len())
                .finish(),
            Self::VaultAnchored {
                target_cid,
                exact_anchor,
            } => f
                .debug_struct("VaultAnchored")
                .field("target_cid", target_cid)
                .field("exact_anchor", exact_anchor)
                .finish(),
        }
    }
}

impl PartialEq for ParentTemplateSourceOverride {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::DirectP3dChain(a), Self::DirectP3dChain(b)) => a == b,
            (Self::DirectInlineStructure(a), Self::DirectInlineStructure(b)) => {
                std::sync::Arc::ptr_eq(a, b)
            }
            (
                Self::VaultAnchored {
                    target_cid: a_cid,
                    exact_anchor: a_anc,
                },
                Self::VaultAnchored {
                    target_cid: b_cid,
                    exact_anchor: b_anc,
                },
            ) => a_cid == b_cid && a_anc == b_anc,
            _ => false,
        }
    }
}

impl Eq for ParentTemplateSourceOverride {}

impl core::hash::Hash for ParentTemplateSourceOverride {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        core::mem::discriminant(self).hash(state);
        match self {
            Self::DirectP3dChain(cid) => cid.hash(state),
            Self::DirectInlineStructure(p3d) => std::sync::Arc::as_ptr(p3d).addr().hash(state),
            Self::VaultAnchored {
                target_cid,
                exact_anchor,
            } => {
                target_cid.hash(state);
                exact_anchor.hash(state);
            }
        }
    }
}

/// Immutable per-chain parent-anchored 3D resolution target built strictly when `!seeded_from_parent`,
/// a bound homologous `explicit_parent` aligns over `>= 75%` of `cargo_chain`, AND
/// `cargo_chain.residues != parent.residues[aln.p_lo..=aln.p_hi]` (`>= 1` mutation or indel) — or
/// unconditionally for homologous `ResolvedParentSource::InlineStructure` parents (including
/// exact-WT, `seeded_from_parent`, and verbatim sub-slices `cargo_res == parent_slice`;
/// `INV-W14B-PARENT-3D-ANCHOR-SSOT-1`, `INV-INLINE-3D-NO-P3D-ALIAS-2`).
#[derive(Clone, Debug)]
pub(crate) struct ParentAnchoredTemplateTarget {
    pub(crate) ref_chain: ParsedFastaChain,
    pub(crate) ref_hash: SeqHash64,
    pub(crate) source_override: ParentTemplateSourceOverride,
}

/// Minimum glocal query coverage (`75%`) required to anchor whole-chain Stage-3 3D template
/// selection onto an explicit mutated parent (`INV-W14B-PARENT-3D-ANCHOR-SSOT-1`).
const MIN_PARENT_3D_ANCHOR_QUERY_COV_PCT: usize = 75;

/// Constructs a [`ParentAnchoredTemplateTarget`] for explicit parent 3D anchoring.
///
/// - For `ResolvedParentSource::InlineStructure`: binds directly when `seeded_from_parent` or
///   `cargo_res == parent_res`, and preserves the BLOSUM62 homology + `>= 75%` coverage gate when
///   `cargo_res != parent_res` (binding unconditionally once homologous, even for verbatim
///   cropped/mature WT sub-slices `cargo_res == parent_slice`).
/// - For vault/`.p3d`/raw parents: preserves exact `INV-W14B-PARENT-3D-ANCHOR-SSOT-1` behavior
///   (returns `None` on `seeded_from_parent`, exact-WT, verbatim sub-slices, chimeras `< 75%`,
///   or non-homologous parents).
#[must_use]
pub(crate) fn build_parent_anchored_template_target(
    seeded_from_parent: bool,
    cargo_chain: &ParsedFastaChain,
    explicit_parent: Option<&crate::dto::ResolvedParentChain>,
) -> Option<ParentAnchoredTemplateTarget> {
    let parent = explicit_parent?;
    let cargo_res = cargo_chain.residues.as_slice();
    let parent_res = parent.residues.as_slice();
    if cargo_res.len() < crate::fasta_input::MIN_PROTEIN_AUDIT_PEPTIDE_LEN
        || parent_res.len() < crate::fasta_input::MIN_PROTEIN_AUDIT_PEPTIDE_LEN
    {
        return None;
    }

    if let crate::dto::ResolvedParentSource::InlineStructure { precomputed_3d, .. } = &parent.source
    {
        let parent_slice = if seeded_from_parent || cargo_res == parent_res {
            parent_res
        } else {
            if !crate::linkers_orthologs::are_sequences_homologous_blosum62(cargo_res, parent_res) {
                return None;
            }
            let (aln, _) = super::domain_cover::align_query_slice_to_explicit_parent_with_proj(
                cargo_res,
                parent_res,
                Some(MIN_PARENT_3D_ANCHOR_QUERY_COV_PCT),
                false,
            )?;
            parent_res.get(aln.p_lo..=aln.p_hi)?
        };
        let parent_ref_hash = SeqHash64::compute(parent_slice);
        let parent_ref_chain = ParsedFastaChain {
            chain_id: cargo_chain.chain_id,
            header: parent.label.clone(),
            raw_header: parent.label.clone(),
            residues: parent_slice.to_vec(),
            termini: cargo_chain.termini,
        };
        return Some(ParentAnchoredTemplateTarget {
            ref_chain: parent_ref_chain,
            ref_hash: parent_ref_hash,
            source_override: ParentTemplateSourceOverride::DirectInlineStructure(
                std::sync::Arc::clone(precomputed_3d),
            ),
        });
    }

    if seeded_from_parent || cargo_res == parent_res {
        return None;
    }
    if !crate::linkers_orthologs::are_sequences_homologous_blosum62(cargo_res, parent_res) {
        return None;
    }
    let (aln, _) = super::domain_cover::align_query_slice_to_explicit_parent_with_proj(
        cargo_res,
        parent_res,
        Some(MIN_PARENT_3D_ANCHOR_QUERY_COV_PCT),
        false,
    )?;
    let parent_slice = parent_res.get(aln.p_lo..=aln.p_hi)?;
    if cargo_res == parent_slice {
        return None;
    }
    let parent_source_override = match &parent.source {
        crate::dto::ResolvedParentSource::P3dTemplate { chain_id, .. } => {
            ParentTemplateSourceOverride::DirectP3dChain(*chain_id)
        }
        crate::dto::ResolvedParentSource::VaultSequence {
            seq_id, cluster_id, ..
        } => ParentTemplateSourceOverride::VaultAnchored {
            target_cid: *cluster_id,
            exact_anchor: Some(ExactMemberAnchor {
                seq_id: *seq_id,
                match_frame: ExactMemberMatchFrame::FullLengthVerbatim,
                scope: crate::ExactAnchorClusterScope::InPrimaryCluster,
            }),
        },
        crate::dto::ResolvedParentSource::RawSequence { .. }
        | crate::dto::ResolvedParentSource::InlineStructure { .. } => {
            ParentTemplateSourceOverride::VaultAnchored {
                target_cid: None,
                exact_anchor: None,
            }
        }
    };
    let parent_ref_hash = SeqHash64::compute(parent_slice);
    let parent_ref_chain = ParsedFastaChain {
        chain_id: cargo_chain.chain_id,
        header: parent.label.clone(),
        raw_header: parent.label.clone(),
        residues: parent_slice.to_vec(),
        termini: cargo_chain.termini,
    };
    Some(ParentAnchoredTemplateTarget {
        ref_chain: parent_ref_chain,
        ref_hash: parent_ref_hash,
        source_override: parent_source_override,
    })
}

/// Pre-resolved per-chain 3D template entry produced once in Phase A (`resolve_chain_template_catalog`)
/// and shared across Stage-5 PDB novelty (`multimer_novelty.rs`) and spine construction (`spine.rs`)
/// with zero duplicate `NeRF` decodes (`INV-W4C-TEMPLATE-CATALOG-3`).
pub(crate) struct ResolvedChainTemplateEntry {
    pub(crate) dual_track: ResolvedDualTrackTemplates,
    pub(crate) primary_exp_cid: Option<P3dChainId>,
    pub(crate) experimental_cids: Vec<P3dChainId>,
    pub(crate) is_parent_anchored_3d: bool,
}

/// Single-pass per-chain resolved 3D template catalog shared between `surface_audit` and
/// `shared_pdb_assemblies` novelty (`INV-W4C-TEMPLATE-CATALOG-3`).
#[derive(Default)]
pub(crate) struct ResolvedTemplateCatalog {
    pub(crate) entries: Vec<Option<ResolvedChainTemplateEntry>>,
}

/// Cohesive inputs for Phase A single-pass [`ResolvedTemplateCatalog`] construction
/// (`INV-W4C-TEMPLATE-CATALOG-3`, `INV-SEAM-5`, `INV-W14B-PARENT-3D-ANCHOR-SSOT-1`).
pub(crate) struct TemplateCatalogBuildInput<'a> {
    pub(crate) prepared: &'a [PreparedChainState],
    pub(crate) cargo_chains: &'a [ParsedFastaChain],
    pub(crate) cargo_partition: &'a crate::sibling_assembly::SequenceEquivalencePartition,
    pub(crate) primary_clusters: &'a ChainClusterHitCsr,
    pub(crate) exact_member_anchors: &'a [Option<ExactMemberAnchor>],
    pub(crate) per_chain_hits: &'a ChainStructuralHitCsr,
    pub(crate) cluster_pin: crate::ClusterPin,
    pub(crate) parent_anchored_targets: &'a [Option<ParentAnchoredTemplateTarget>],
}

/// Expands a cargo-frame boolean mask into a containing `eval_chain` mask of length `eval_len` at
/// 0-based start offset `offset0`.
#[must_use]
pub(super) fn expand_bool_mask_at_offset(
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
pub(super) fn shift_usize_indices_at_offset(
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

/// Shared N-terminal chained protease peeling helper used by both `peel_builtin_n_fusion_hit`
/// (`frames.rs`) and `peel_large_n_fusion_tag_hit` (`chain_eval/mod.rs`).
#[must_use]
pub(super) fn peel_n_protease_cut(
    residues: &[Residue],
    label: &'static str,
    scissile_cut: usize,
    motif_recognition_end: usize,
    end_limit: usize,
) -> ProteaseCutHit {
    peel_chained_n_terminal_protease(
        residues,
        ProteaseCutHit {
            label,
            motif_start: scissile_cut,
            scissile_cut,
            motif_recognition_end,
        },
        end_limit,
    )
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
    let peeled = peel_n_protease_cut(
        residues,
        hit.protease_label,
        hit.scissile_cut_0based,
        hit.motif_recognition_end_0based,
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
    let outer_sp = pvault_core::biophysics::resolve_construct_sp_cleavage_end(
        PolypeptideSlice::full_length(sub),
        SignalPeptideOverride::Predicted,
    );
    let mf_alpha_strip_end =
        pvault_core::biophysics::recombinant_mf_alpha_cargo_strip_offset(sub).unwrap_or(0);
    let scan = scan_terminal_engineering_cassettes_with_policy(
        sub,
        outer_sp,
        ExtremeCTagPolicy::SuppressExactWildType,
    );
    let s0 = scan.n_synthetic_end.max(mf_alpha_strip_end).min(sub.len());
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
fn is_flush_conserved_cterm_epea(query: &[Residue], homolog: &[Residue]) -> bool {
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

/// Returns `true` iff `query` ends with extreme C-terminal `EPEA` AND the cluster centroid of
/// `cid` (or `>= 50%` consensus across up to `16` decoded cluster members, min `2` flush members)
/// aligns flush to that `EPEA` C-terminus at `>= 75%` identity (`INV-W1A-CONSERVED-CTAG-4`,
/// `INV-L9-EPEA-CACHE-1`).
#[must_use]
pub(crate) fn has_cluster_conserved_cterm_epea<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &[Residue],
    cid: ClusterId,
) -> bool {
    if !query.ends_with(&EXTREME_CTAG_EPEA) {
        return false;
    }
    if let Some(meta) = reader.cluster_meta(cid)
        && let Some(centroid_sid) = SeqId::new(meta.first_seq_id)
        && let Ok(centroid_seq) = reader.decode_sequence(centroid_sid)
        && is_flush_conserved_cterm_epea(query, &centroid_seq)
    {
        return true;
    }
    let range = reader.index_view().cluster_seq_id_range(cid);
    let mut cluster_cache = None;
    let mut scratch = Vec::new();
    let mut decoded = 0usize;
    let mut flush_matches = 0usize;
    for raw_sid in range.take(16) {
        let Some(sid) = SeqId::new(raw_sid) else {
            continue;
        };
        if reader
            .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
            .is_err()
        {
            continue;
        }
        decoded += 1;
        if is_flush_conserved_cterm_epea(query, &scratch) {
            flush_matches += 1;
        }
    }
    decoded >= 2 && flush_matches >= 2 && flush_matches.saturating_mul(2) >= decoded
}

/// Shifts one compact `<WT><pos1><MUT>` highlight notation by `+offset0` into full-length
/// expressed coordinates, returning `None` on malformed input, overflow, or `> expressed_len`
/// (`INV-B2`).
fn shift_single_mutation_notation(raw: &str, offset0: u16, expressed_len: usize) -> Option<String> {
    let bytes = raw.as_bytes();
    if bytes.len() < 3 {
        return None;
    }
    let wt = bytes[0] as char;
    let mt = bytes[bytes.len() - 1] as char;
    if !wt.is_ascii_alphabetic() || !mt.is_ascii_alphabetic() {
        return None;
    }
    let pos1: u16 = raw[1..bytes.len() - 1].parse().ok()?;
    let shifted = pos1.checked_add(offset0)?;
    if shifted == 0 || usize::from(shifted) > expressed_len {
        return None;
    }
    Some(format!("{wt}{shifted}{mt}"))
}

/// Rebases `ConstructFitnessSummary.{top_stabilizing, top_compensatory_pairs}` from cargo-frame
/// coordinates into full-length expressed coordinates on bifurcated N-terminal fusions (`INV-B2`).
pub(crate) fn rebase_compact_fitness_highlights(
    top_stabilizing: &mut Vec<pvault_core::epistasis::VepTopStabilizingPickDto>,
    top_compensatory_pairs: &mut Vec<pvault_core::epistasis::VepTopCompensatoryPairDto>,
    offset0: u16,
    expressed_len: usize,
) {
    if offset0 == 0 {
        return;
    }
    top_stabilizing.retain_mut(|pick| {
        let Some(shifted) = shift_single_mutation_notation(&pick.mutation, offset0, expressed_len)
        else {
            return false;
        };
        pick.mutation = shifted;
        true
    });
    top_compensatory_pairs.retain_mut(|pair| {
        let Some((left, right)) = pair.pair.split_once(':') else {
            return false;
        };
        let (Some(sl), Some(sr)) = (
            shift_single_mutation_notation(left, offset0, expressed_len),
            shift_single_mutation_notation(right, offset0, expressed_len),
        ) else {
            return false;
        };
        pair.pair = format!("{sl}:{sr}");
        true
    });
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

/// Clamps a 1-based `raw_span` onto `expressed` and returns `(clamped_span, slice, is_tag_shifted)`.
/// Shared strictly as a private clamping helper between compile-time-distinct [`MatureCargoView`]
/// and [`TargetCoreView`].
fn clamp_expressed_span(
    expressed: ExpressedPolypeptide<'_>,
    raw_span: ConstructSpan1,
) -> Option<(ConstructSpan1, PolypeptideSlice<'_>, bool)> {
    let exp_len = expressed.len();
    let s0 = usize::from(raw_span.start_1based().saturating_sub(1)).min(exp_len);
    let e0 = usize::from(raw_span.end_1based()).min(exp_len).max(s0);
    if e0 <= s0 {
        return None;
    }
    let slice = expressed.subslice(s0..e0)?;
    let start1 = u16::try_from(s0.saturating_add(1)).ok()?;
    let end1 = u16::try_from(e0).ok()?;
    let clamped = ConstructSpan1::from_raw_1based(start1, end1)?;
    let is_tag_shifted = s0 > 0 || e0 < exp_len;
    Some((clamped, slice, is_tag_shifted))
}

impl<'a> MatureCargoView<'a> {
    fn from_span(expressed: ExpressedPolypeptide<'a>, raw_span: ConstructSpan1) -> Option<Self> {
        let (expressed_span, slice, is_tag_shifted) = clamp_expressed_span(expressed, raw_span)?;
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
    /// N-terminus of `expressed_span`; leaving `self.residues()` untouched when `Absent`).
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

/// Compile-time-distinct zero-copy view of the post-cleavage, scar-stripped biological target core
/// (`cleavage.target_core_span`, falling back to `cleavage.mature_span`, `INV-SEAM-TARGET-CORE-5`).
///
/// Enforces at compile time that clade conservation, column-violation scanning, and evolutionary
/// fitness scoring never accidentally consume uncleaved N/C affinity tags or 1–2 aa protease
/// cleavage scars (`DDDDK`, `IEGR`, `TEV`, `HRV-3C`, `Thrombin`, `SUMO`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct TargetCoreView<'a> {
    target_core_span: ConstructSpan1,
    slice: PolypeptideSlice<'a>,
}

impl<'a> TargetCoreView<'a> {
    fn from_span(expressed: ExpressedPolypeptide<'a>, raw_span: ConstructSpan1) -> Option<Self> {
        let (target_core_span, slice, _) = clamp_expressed_span(expressed, raw_span)?;
        Some(Self {
            target_core_span,
            slice,
        })
    }

    /// Derives the scar-free biological target-core view from `expressed` and `cleavage`
    /// (`cleavage.target_core_span`, falling back to `cleavage.mature_span`).
    #[must_use]
    pub(crate) fn from_cleavage_profile(
        expressed: ExpressedPolypeptide<'a>,
        cleavage: &CleavageMatureProfileDto,
    ) -> Option<Self> {
        if expressed.is_empty() || cleavage.mature_len == 0 {
            return None;
        }
        let raw_span = cleavage.target_core_span.or(cleavage.mature_span)?;
        Self::from_span(expressed, raw_span)
    }

    /// Fallback constructor spanning the entire non-empty `expressed` polypeptide (`1..=L_exp`)
    /// when no cleavage trimming occurred.
    #[must_use]
    pub(crate) fn full_expressed(expressed: ExpressedPolypeptide<'a>) -> Option<Self> {
        if expressed.is_empty() {
            return None;
        }
        let end1 = u16::try_from(expressed.len()).ok()?;
        let span = ConstructSpan1::from_raw_1based(1, end1)?;
        Self::from_span(expressed, span)
    }

    /// Returns the 0-based half-open `[start0, end0)` bounds inside the parent construct frame.
    #[inline]
    #[must_use]
    pub(crate) const fn bounds_0based(self) -> (usize, usize) {
        (
            self.target_core_span.start_1based().saturating_sub(1) as usize,
            self.target_core_span.end_1based() as usize,
        )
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
    pub(crate) const fn starts_at_origin(self) -> bool {
        self.target_core_span.start_1based() == 1
    }

    /// Builds a flat contiguous [`crate::structural_model::DomainResidueMap`] mapping local
    /// `0..self.len()` indices to construct-frame 0-based coordinates.
    #[inline]
    #[must_use]
    pub(crate) fn to_residue_map(self) -> crate::structural_model::DomainResidueMap {
        let (s0, e0) = self.bounds_0based();
        crate::structural_model::DomainResidueMap::contiguous(s0, e0)
    }

    /// Intersects an arbitrary domain cover [`crate::structural_model::DomainResidueMap`] with
    /// this scar-free target-core span (`INV-SEAM-TARGET-CORE-5`).
    #[inline]
    #[must_use]
    pub(crate) fn clamp_domain_map(
        self,
        map: &crate::structural_model::DomainResidueMap,
        seq_len: usize,
    ) -> crate::structural_model::DomainResidueMap {
        let (s0, e0) = self.bounds_0based();
        map.clamp_to_range_0based(s0, e0, seq_len)
    }
}

/// Closed 1-byte origin classification of an expressed-frame signal peptide on an N-terminally
/// shifted built-in fusion construct (`cargo_offset0 > 0`; `INV-W11-SP-POSTERIOR-SSOT-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ExpressedSpOrigin {
    /// No signal peptide detected on either `expressed_chain` or shifted `cargo_chain`.
    #[default]
    None = 1,
    /// Signal peptide originates at residue 1 of `expressed_chain` (e.g., `MalE-MBP-TEV-Cargo`,
    /// `IgK-Fc-Cargo`).
    ExpressedNterm = 2,
    /// Signal peptide originates on `cargo_chain` behind an N-terminal built-in fusion partner
    /// (e.g., `MBP-TEV-NativeSP-Cargo`, `start > 1`).
    ShiftedFromCargo = 3,
}

const _: () = assert!(core::mem::size_of::<ExpressedSpOrigin>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExpressedSpOrigin>>() == 1);

impl ExpressedSpOrigin {
    #[inline]
    #[must_use]
    pub(crate) const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Unconditionally extracted expressed-frame signal peptide bounds for an N-terminally shifted
/// fusion construct (`cargo_offset0 > 0`), preserving cassette-masked leaders (`sp_start > 1`)
/// and exact origin (`ExpressedNterm` vs `ShiftedFromCargo`; `INV-W11-SP-POSTERIOR-SSOT-2`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ExpressedSpContext {
    pub(super) origin: ExpressedSpOrigin,
    pub(super) cleavage_pos: Option<ConstructPos1>,
    pub(super) topology_span: Option<TopologySpanDto>,
}

impl ExpressedSpContext {
    #[inline]
    #[must_use]
    pub(super) const fn has_signal_peptide(&self) -> bool {
        self.origin.is_active()
    }
}

/// Total cargo-to-expressed 1-based coordinate-frame translator and per-residue mask expander
/// (`INV-W2A-THREE-PHASE-BIFURCATION-2`, `RW-10`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CargoToExpressedFrame {
    offset0: u16,
    expressed_len: usize,
    is_bifurcated: bool,
}

impl CargoToExpressedFrame {
    #[inline]
    pub(super) const fn cargo_offset0(self) -> usize {
        self.offset0 as usize
    }

    #[inline]
    pub(crate) fn from_fusion(
        builtin_fusion: Option<BuiltInFusionTagHit>,
        expressed_len: usize,
    ) -> Self {
        match builtin_fusion {
            Some(hit) => {
                let offset0 = hit.cargo_span_1based.start_1based().saturating_sub(1);
                Self {
                    offset0,
                    expressed_len,
                    is_bifurcated: true,
                }
            }
            None => Self {
                offset0: 0,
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

    fn expand_bool_mask(self, cargo_mask: &[bool]) -> Cow<'_, [bool]> {
        if !self.is_bifurcated || (self.offset0 == 0 && cargo_mask.len() == self.expressed_len) {
            return Cow::Borrowed(cargo_mask);
        }
        Cow::Owned(expand_bool_mask_at_offset(
            cargo_mask,
            usize::from(self.offset0),
            self.expressed_len,
        ))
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

    /// Rebases cargo-frame internal topology spans and signal-peptide cleavage position into
    /// expressed-construct `1..=expressed_len` coordinates, preserving cassette-masked leaders
    /// (`sp_start > 1`) for `MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE`.
    pub(super) fn rebase_cargo_topology_to_expressed(
        self,
        topology_spans: &mut Vec<TopologySpanDto>,
        signal_peptide_cleavage_pos: &mut Option<ConstructPos1>,
        expressed_sp: Option<&ExpressedSpContext>,
    ) {
        if self.offset0 == 0 {
            return;
        }
        for ts in topology_spans.iter_mut() {
            ts.span = self.shift_span(ts.span);
        }
        if let Some(sp_ctx) = expressed_sp
            && sp_ctx.has_signal_peptide()
        {
            topology_spans.retain(|ts| {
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
            *signal_peptide_cleavage_pos = sp_ctx.cleavage_pos;
            if let Some(sp_span) = sp_ctx.topology_span {
                topology_spans.insert(0, sp_span);
            }
        } else {
            // Preserve any shifted cargo SignalPeptide span (at sp_start == offset0 + 1 > 1)
            // so `TerminalArchitecture` emits `MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE` (`P0-5`)
            // on N-terminal fusion constructs such as `MBP-TEV-SP-Cargo`.
            *signal_peptide_cleavage_pos = signal_peptide_cleavage_pos.map(|p| self.shift_pos(p));
        }
    }

    fn rebase_fitness_outcome(self, fitness: &mut super::outcomes::FitnessEvalOutcome) {
        match *fitness {
            super::outcomes::FitnessEvalOutcome::Scored {
                ref mut summary, ..
            } => {
                if let Some(pvault_core::epistasis::FitnessScope::DomainScoped {
                    ref mut scored_span,
                    ..
                }) = summary.fitness_scope
                {
                    *scored_span = self.shift_span(*scored_span);
                }
                for pos in &mut summary.unscored_out_of_domain_positions {
                    *pos = self.shift_pos(*pos);
                }
                rebase_compact_fitness_highlights(
                    &mut summary.top_stabilizing,
                    &mut summary.top_compensatory_pairs,
                    self.offset0,
                    self.expressed_len,
                );
            }
            super::outcomes::FitnessEvalOutcome::AbstainedParentMutationsOutsideDomain {
                ref mut unscored_positions,
                ..
            } => {
                for pos in unscored_positions {
                    *pos = self.shift_pos(*pos);
                }
            }
            _ => {}
        }
    }

    pub(crate) fn rebase_stage2_and_stage3(
        self,
        stage2: &mut ChainHomologyStage2,
        stage3: &mut ChainStructureStage3,
    ) {
        if !self.is_bifurcated {
            return;
        }
        if self.offset0 > 0 {
            if let CladeEvalOutcome::Audited {
                ref mut aligned_span,
                ref mut unaudited_segments,
                ref mut tradeoff_signal,
                ..
            } = *stage2.anchor.clade_outcome_mut()
            {
                *aligned_span = aligned_span.map(|sp| self.shift_span(sp));
                for seg in unaudited_segments {
                    *seg = self.shift_span(*seg);
                }
                *tradeoff_signal =
                    tradeoff_signal.shift_by(usize::from(self.offset0), self.expressed_len);
            }
            self.rebase_fitness_outcome(&mut stage2.fitness_outcome);
        }
        stage3
            .structural_model
            .rebase_construct_positions(usize::from(self.offset0), self.expressed_len);
        if let Some(cols) = stage2.anchor.take_aligned_query_cols() {
            stage2
                .anchor
                .set_aligned_query_cols(Some(self.expand_aligned_cols(cols)));
        }
    }

    pub(super) fn rebase_domains_and_linkers(self, dl: &mut ChainDomainsAndLinkers) {
        if self.offset0 == 0 {
            return;
        }
        for dom in &mut dl.domains {
            dom.span = self.shift_span(dom.span);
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
        for span in &mut motifs.nglyc_sequon_spans {
            *span = self.shift_span(*span);
        }
        for cof in &mut motifs.cofactors {
            cof.binding_span = cof.binding_span.map(|sp| self.shift_span(sp));
        }
    }
}

/// Read-only reviewed Swiss-Prot reference metadata resolved via exact-sequence lookup against
/// `VaultService::reviewed_reference_vault()` (`INV-S1B-ZERO-COPY-MMAP-1`,
/// `INV-S1B-COORD-REBASE-TOTALITY-3`, `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
///
/// Strictly informational: never overrides de novo 1D signal-peptide or transmembrane verdicts
/// and never feeds `evaluate_chain_predicted_sp_clamp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReviewedReferenceHint {
    pub(crate) seq_id: SeqId,
    pub(crate) cluster_id: ClusterId,
    pub(crate) matched_accession: String,
    pub(crate) match_frame: ExactMemberMatchFrame,
    pub(crate) cargo_offset0: u16,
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

fn extract_reviewed_compartment_hints(
    meta: &pvault_storage::metadata::MetadataIndex,
    sid: SeqId,
    desc: &str,
) -> Vec<String> {
    let mut hints = Vec::new();
    crate::linkers_orthologs::populate_reviewed_compartment_hints(meta, sid, desc, &mut hints);
    hints
}

pub(super) fn resolve_pdom_family_label<S: VaultStorage>(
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
            compartment_hints,
            domains,
        })
    }
}
