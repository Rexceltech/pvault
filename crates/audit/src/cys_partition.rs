//! Disjoint 7-Role 3D Cysteine Partition SSOT (`pvault_audit::cys_partition`,
//! `INV-W9-CYS-DISJOINT-5`).
//!
//! Partitions every mature `Residue::C` inside `mature_span` into strictly one of 7 mutually
//! exclusive roles using the single post-flicker-bridged `modeled_mask` shared with
//! `ChainStructuralModel::compute_unmodeled_3d_spans` and per-position `abstained_low_res_mask`:
//!
//! `Unmodeled > MetalCoordinated > IntrachainDisulfide > InterchainDisulfide > FreeAbstainedLowRes > FreeExposed > FreeBuried`
//!
//! Guarantees unconditionally:
//! 1. `unmodeled_3d_spans ∩ modeled_3d_cys == ∅` (fixing `CD4 P01730` `Cys445`),
//! 2. `MetalCoordinated` strictly precedes `IntrachainDisulfide` (fixing `MT2 P02795` `Cys15–Cys29`),
//! 3. Exact 7-bucket wire conservation:
//!    `2 * disulfide_pairs_total_count + interchain_disulfide_cysteines_count`
//!    `+ metal_coordinated_cysteines_count + exposed_free_cysteines_total_count`
//!    `+ buried_free_cysteines_count + abstained_free_cysteines_count`
//!    `+ unmodeled_mature_cys_count == mature_cys_count`.

use crate::dto::{
    ChainSurfaceAuditDto, CofactorAnnotationDto, ConstructDomainSource, ConstructDomainSpanDto,
};
use pvault_3d::hse::DisulfidePairRankKey;
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

/// Closed 1-byte redox-fold policy gating catalytic `C-x-x-C` and Class I flavoprotein
/// `C-x(4)-C` disulfide exemptions (`A3`, `INV-W9B-2`, `INV-W9B-5`).
///
/// Prevents non-redox structural `C-x-x-C` disulfides (e.g., secreted serine protease `DPP4`
/// `CLSC` Cys444–Cys447) from being exempted as cytosolic catalytic thioredoxin active sites.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum RedoxCxxcPolicy {
    /// Non-redox fold: neither vicinal `C-x-x-C` nor `C-x(4)-C` pairs classify as catalytic.
    #[default]
    NonRedoxFold = 1,
    /// Verified thioredoxin / glutaredoxin / PDI / `DsbA` / `DsbB` / Erv1 redox fold: vicinal
    /// `C-x-x-C` (`|i - j| == 3`) pairs classify as catalytic redox dithiols.
    RedoxFoldAnnotated = 2,
    /// Verified flavoprotein / pyridine nucleotide-disulfide oxidoreductase fold (`PF00070` /
    /// `PF07992` / `PF02852` or flavin/NAD Class-I oxidoreductase context): both vicinal
    /// `C-x-x-C` (`|i - j| == 3`) and Class-I `C-x(4)-C` (`|i - j| == 5`) pairs classify as
    /// catalytic.
    FlavoproteinRedoxFold = 3,
}

const _: () = assert!(core::mem::size_of::<RedoxCxxcPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<RedoxCxxcPolicy>>() == 1);

impl RedoxCxxcPolicy {
    /// Resolves the single chain-level redox-fold policy once from `.pdom` Pfam annotations,
    /// flavin/NAD cofactor context, and canonical `PS00194`/`PS00195` fallback when `.pdom` is
    /// absent (`A3`, `INV-W9B-5`). Retained for unit-test parity alongside [`RedoxCxxcScope`].
    #[cfg(test)]
    #[must_use]
    pub(crate) fn resolve(
        domains: &[ConstructDomainSpanDto],
        cofactors: &[CofactorAnnotationDto],
        matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
        expressed_residues: &[Residue],
    ) -> Self {
        let mut has_redox_pdom = false;
        let mut has_flavoprotein_pdom = false;
        let mut has_any_pdom = false;
        for dom in domains {
            if dom.source == ConstructDomainSource::PfamPdom {
                has_any_pdom = true;
            }
            if pvault_core::types::is_pfam_redox_cxxc_fold(&dom.label) {
                has_redox_pdom = true;
                if is_pfam_flavoprotein_disulfide_reductase(&dom.label) {
                    has_flavoprotein_pdom = true;
                }
            }
        }
        let has_flavin =
            crate::chain_eval::holo_propagate::has_flavin_prosthetic_cofactor(cofactors);
        let has_nad = crate::chain_eval::holo_propagate::has_nad_cofactor(cofactors);
        if has_flavoprotein_pdom
            || has_flavin
            || (has_nad && has_class1_oxidoreductase_cxxxxc_in_sequence(expressed_residues))
        {
            return Self::FlavoproteinRedoxFold;
        }
        if has_redox_pdom {
            return Self::RedoxFoldAnnotated;
        }
        if !has_any_pdom
            && (has_prosite_trx_or_grx_motif(matched_motifs)
                || has_canonical_trx_or_grx_active_site_sequence(expressed_residues))
        {
            return Self::RedoxFoldAnnotated;
        }
        Self::NonRedoxFold
    }

    /// Returns `true` iff `(res_i_1based, res_j_1based)` is a catalytic redox dithiol under this
    /// policy (`|i - j| == 3` for redox folds; `|i - j| == 3` or `5` for flavoprotein redox folds).
    #[inline]
    #[must_use]
    pub(crate) const fn is_catalytic_pair(
        self,
        res_i_1based: ConstructPos1,
        res_j_1based: ConstructPos1,
    ) -> bool {
        let sep = res_i_1based.get().abs_diff(res_j_1based.get());
        match self {
            Self::NonRedoxFold => false,
            Self::RedoxFoldAnnotated => sep == 3,
            Self::FlavoproteinRedoxFold => sep == 3 || sep == 5,
        }
    }
}

/// Per-domain redox dithiol exemption span pairing a 1-based closed `.pdom` interval with its
/// resolved 1-byte [`RedoxCxxcPolicy`] (`INV-W9B-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RedoxCxxcDomainSpan {
    pub(crate) span: ConstructSpan1,
    pub(crate) policy: RedoxCxxcPolicy,
}

impl RedoxCxxcDomainSpan {
    #[inline]
    #[must_use]
    const fn contains_pair(self, res_i_1based: ConstructPos1, res_j_1based: ConstructPos1) -> bool {
        let s = self.span.start_1based();
        let e = self.span.end_1based();
        let i = res_i_1based.get();
        let j = res_j_1based.get();
        i >= s && i <= e && j >= s && j <= e
    }
}

/// Domain-span-scoped catalytic redox dithiol policy (`INV-W9B-5`), preventing thioredoxin /
/// flavoprotein solubility fusion tags (e.g., `TrxA-Cargo`) from exempting structural `C-x-x-C` /
/// `C-x(4)-C` disulfides in fused cargo domains while preserving chain-wide fallback when `.pdom`
/// is absent or when verified 3D flavin/`NAD`+`C-x(4)-C` cofactors lie outside listed Pfam IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RedoxCxxcScope {
    /// Chain-wide fallback strictly when `.pdom` is absent or when cofactor-verified flavoprotein
    /// evidence cannot be anchored to a specific `.pdom` span.
    ChainWideFallback(RedoxCxxcPolicy),
    /// Per-domain redox/flavoprotein spans (`.pdom`-anchored): only pairs where BOTH cysteines
    /// reside inside a listed span are eligible for catalytic dithiol exemption.
    DomainScoped(Vec<RedoxCxxcDomainSpan>),
}

impl Default for RedoxCxxcScope {
    #[inline]
    fn default() -> Self {
        Self::ChainWideFallback(RedoxCxxcPolicy::NonRedoxFold)
    }
}

impl RedoxCxxcScope {
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn chain_wide(policy: RedoxCxxcPolicy) -> Self {
        Self::ChainWideFallback(policy)
    }

    /// Resolves a domain-span-scoped redox policy from finalized domain DTOs, cofactors, PROSITE
    /// motifs, and expressed residues (`INV-W9B-5`).
    #[must_use]
    pub(crate) fn resolve(
        domains: &[ConstructDomainSpanDto],
        cofactors: &[CofactorAnnotationDto],
        matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
        expressed_residues: &[Residue],
    ) -> Self {
        let has_flavin =
            crate::chain_eval::holo_propagate::has_flavin_prosthetic_cofactor(cofactors);
        let has_nad = crate::chain_eval::holo_propagate::has_nad_cofactor(cofactors);
        let pdom_iter = domains
            .iter()
            .filter(|d| d.source == ConstructDomainSource::PfamPdom)
            .map(|d| (d.span, d.label.as_str()));
        Self::resolve_from_spans(
            pdom_iter,
            has_flavin,
            has_nad,
            matched_motifs,
            expressed_residues,
        )
    }

    /// Stage-3 cargo-frame equivalent of [`Self::resolve`] using pre-DOMAK `.pdom` spans and
    /// verified 3D cofactor codes (`INV-W11B-TOPO-SIDEDNESS-1`).
    #[must_use]
    pub(crate) fn resolve_from_stage3(
        pdom_spans: &[crate::linkers_orthologs::LabeledDomainSpan],
        verified_3d_cofactors: &[pvault_core::types::CofactorCode],
        matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
        cargo_residues: &[Residue],
    ) -> Self {
        let has_flavin = verified_3d_cofactors
            .iter()
            .any(|c| matches!(c.as_str(), "FAD" | "FMN"));
        let has_nad = verified_3d_cofactors
            .iter()
            .any(|c| matches!(c.as_str(), "NAD" | "NAP" | "NDP" | "NAI"));
        let pdom_iter = pdom_spans
            .iter()
            .filter_map(|sp| sp.family_name.as_deref().map(|lbl| (sp.span, lbl)));
        Self::resolve_from_spans(
            pdom_iter,
            has_flavin,
            has_nad,
            matched_motifs,
            cargo_residues,
        )
    }

    fn resolve_from_spans<'a, I>(
        pdom_spans: I,
        has_flavin: bool,
        has_nad: bool,
        matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
        residues: &[Residue],
    ) -> Self
    where
        I: Iterator<Item = (ConstructSpan1, &'a str)>,
    {
        let mut all_pdom: Vec<(ConstructSpan1, &'a str)> = Vec::new();
        let mut redox_spans: Vec<RedoxCxxcDomainSpan> = Vec::new();
        for (span, label) in pdom_spans {
            all_pdom.push((span, label));
            if pvault_core::types::is_pfam_redox_cxxc_fold(label) {
                let policy = if is_pfam_flavoprotein_disulfide_reductase(label)
                    || has_flavin
                    || (has_nad && span_has_class1_oxidoreductase_cxxxxc(residues, span))
                {
                    RedoxCxxcPolicy::FlavoproteinRedoxFold
                } else {
                    RedoxCxxcPolicy::RedoxFoldAnnotated
                };
                redox_spans.push(RedoxCxxcDomainSpan { span, policy });
            }
        }
        if !redox_spans.is_empty() {
            return Self::DomainScoped(redox_spans);
        }
        let cofactor_flavo =
            has_flavin || (has_nad && has_class1_oxidoreductase_cxxxxc_in_sequence(residues));
        if !all_pdom.is_empty() {
            if cofactor_flavo {
                let mut motif_spans: Vec<RedoxCxxcDomainSpan> = all_pdom
                    .iter()
                    .filter(|&&(sp, _)| {
                        span_has_class1_oxidoreductase_cxxxxc(residues, sp)
                            || span_has_any_vicinal_dithiol(residues, sp)
                    })
                    .map(|&(span, _)| RedoxCxxcDomainSpan {
                        span,
                        policy: RedoxCxxcPolicy::FlavoproteinRedoxFold,
                    })
                    .collect();
                if !motif_spans.is_empty() {
                    motif_spans
                        .sort_unstable_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
                    return Self::DomainScoped(motif_spans);
                }
                return Self::ChainWideFallback(RedoxCxxcPolicy::FlavoproteinRedoxFold);
            }
            return Self::DomainScoped(Vec::new());
        }
        if cofactor_flavo {
            return Self::ChainWideFallback(RedoxCxxcPolicy::FlavoproteinRedoxFold);
        }
        if has_prosite_trx_or_grx_motif(matched_motifs)
            || has_canonical_trx_or_grx_active_site_sequence(residues)
        {
            return Self::ChainWideFallback(RedoxCxxcPolicy::RedoxFoldAnnotated);
        }
        Self::ChainWideFallback(RedoxCxxcPolicy::NonRedoxFold)
    }

    /// Returns `true` iff `(res_i_1based, res_j_1based)` is a catalytic redox dithiol inside an
    /// authorized redox/flavoprotein domain span (or chain-wide fallback when `.pdom` is absent).
    #[inline]
    #[must_use]
    pub(crate) fn is_catalytic_pair(
        &self,
        res_i_1based: ConstructPos1,
        res_j_1based: ConstructPos1,
    ) -> bool {
        match self {
            Self::ChainWideFallback(policy) => policy.is_catalytic_pair(res_i_1based, res_j_1based),
            Self::DomainScoped(spans) => spans.iter().any(|s| {
                s.contains_pair(res_i_1based, res_j_1based)
                    && s.policy.is_catalytic_pair(res_i_1based, res_j_1based)
            }),
        }
    }
}

fn span_slice_residues(residues: &[Residue], span: ConstructSpan1) -> &[Residue] {
    let s0 = usize::from(span.start_1based().saturating_sub(1)).min(residues.len());
    let e0 = usize::from(span.end_1based()).min(residues.len()).max(s0);
    &residues[s0..e0]
}

fn span_has_class1_oxidoreductase_cxxxxc(residues: &[Residue], span: ConstructSpan1) -> bool {
    has_class1_oxidoreductase_cxxxxc_in_sequence(span_slice_residues(residues, span))
}

fn span_has_any_vicinal_dithiol(residues: &[Residue], span: ConstructSpan1) -> bool {
    let sub = span_slice_residues(residues, span);
    sub.windows(4)
        .any(|w| w[0] == Residue::C && w[3] == Residue::C)
        || sub
            .windows(6)
            .any(|w| w[0] == Residue::C && w[5] == Residue::C)
}

fn is_pfam_flavoprotein_disulfide_reductase(label: &str) -> bool {
    label
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .any(|tok| {
            let base = tok.split('.').next().unwrap_or(tok);
            base.eq_ignore_ascii_case("PF00070")
                || base.eq_ignore_ascii_case("PF07992")
                || base.eq_ignore_ascii_case("PF02852")
        })
}

fn has_class1_oxidoreductase_cxxxxc_in_sequence(residues: &[Residue]) -> bool {
    (1..=residues.len().saturating_sub(5)).any(|i1| {
        u16::try_from(i1).is_ok_and(|pos1| {
            crate::chain_eval::motifs::matches_class1_oxidoreductase_cxxxxc_hexapeptide(
                residues,
                pos1,
                pos1.saturating_add(5),
            )
        })
    })
}

fn has_prosite_trx_or_grx_motif(
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
) -> bool {
    matched_motifs.iter().any(|m| {
        m.id.eq_ignore_ascii_case("PS00194")
            || m.id.eq_ignore_ascii_case("PS00195")
            || m.secondary_id.as_deref().is_some_and(|s| {
                s.eq_ignore_ascii_case("PS00194") || s.eq_ignore_ascii_case("PS00195")
            })
    })
}

fn has_canonical_trx_or_grx_active_site_sequence(residues: &[Residue]) -> bool {
    // Canonical Trx (`W-C-G-[PH]-C`) or Grx (`C-P-[YF]-C`) active-site fallback strictly when
    // `.pdom` is absent (minimal synthetic unit vaults).
    residues.windows(5).any(|w| {
        w[0] == Residue::W
            && w[1] == Residue::C
            && w[2] == Residue::G
            && matches!(w[3], Residue::P | Residue::H)
            && w[4] == Residue::C
    }) || residues.windows(4).any(|w| {
        w[0] == Residue::C
            && w[1] == Residue::P
            && matches!(w[2], Residue::Y | Residue::F)
            && w[3] == Residue::C
    })
}

/// Closed 1-byte mutually exclusive 3D cysteine accounting role (`INV-W9-CYS-DISJOINT-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Cysteine3dRole {
    Unmodeled = 1,
    MetalCoordinated = 2,
    IntrachainDisulfide = 3,
    InterchainDisulfide = 4,
    FreeAbstainedLowRes = 5,
    FreeExposed = 6,
    FreeBuried = 7,
}

const _: () = assert!(core::mem::size_of::<Cysteine3dRole>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Cysteine3dRole>>() == 1);

/// Closed 3-variant authority governing which 3D cysteine disulfides may mutate Tier-1 exact
/// physics (`mature_oxidized_mw_da`, `exact_mass.disulfide_bonds`, `mature_a280_molar`,
/// `non_titratable_cys_masked`, oxidized Bjellqvist pI/charge) (`INV-W14A-AFDB-DISULFIDE-TIER1-4`).
///
/// Predicted AFDB geometric Cys–Cys proximities remain informational in `surface_audit`
/// (preserving `INV-W9-CYS-DISJOINT-5` 7-bucket conservation) and never mutate Tier-1 physics.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum DisulfidePhysicsAuthority<'a> {
    /// All modeled domains are experimental PDB/EM/NMR (zero allocation).
    #[default]
    AllExperimental,
    /// All modeled domains are predicted AFDB/ESMFold (zero Tier-1 physics mutation).
    PredictedInfoOnly,
    /// Mixed composite model (e.g., AFDB + experimental PDB): only cysteines residing on
    /// experimentally modeled coordinates (`mask[q0] == true`) may mutate Tier-1 physics.
    PerPositionExperimentalMask(&'a [bool]),
}

impl DisulfidePhysicsAuthority<'_> {
    #[inline]
    #[must_use]
    pub(crate) fn allows_position_0based(self, q0: usize) -> bool {
        match self {
            Self::AllExperimental => true,
            Self::PredictedInfoOnly => false,
            Self::PerPositionExperimentalMask(mask) => mask.get(q0).copied().unwrap_or(false),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn allows_pair_0based(self, qi0: usize, qj0: usize) -> bool {
        self.allows_position_0based(qi0) && self.allows_position_0based(qj0)
    }

    #[inline]
    #[must_use]
    pub(crate) fn allows_pair_1based(self, res_i_1based: u16, res_j_1based: u16) -> bool {
        let Some(qi0) = res_i_1based.checked_sub(1) else {
            return false;
        };
        let Some(qj0) = res_j_1based.checked_sub(1) else {
            return false;
        };
        self.allows_pair_0based(usize::from(qi0), usize::from(qj0))
    }
}

/// Owned counterpart to [`DisulfidePhysicsAuthority`] avoiding heap allocation on
/// single-modality chains (`AllExperimental` / `PredictedInfoOnly`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum OwnedDisulfidePhysicsAuthority {
    #[default]
    AllExperimental,
    PredictedInfoOnly,
    PerPositionExperimentalMask(Vec<bool>),
}

impl OwnedDisulfidePhysicsAuthority {
    #[inline]
    #[must_use]
    pub(crate) fn as_borrowed(&self) -> DisulfidePhysicsAuthority<'_> {
        match self {
            Self::AllExperimental => DisulfidePhysicsAuthority::AllExperimental,
            Self::PredictedInfoOnly => DisulfidePhysicsAuthority::PredictedInfoOnly,
            Self::PerPositionExperimentalMask(mask) => {
                DisulfidePhysicsAuthority::PerPositionExperimentalMask(mask.as_slice())
            }
        }
    }
}

/// Exact untruncated mature-span experimental disulfide counts computed inside
/// [`Cysteine3dPartition::partition`] prior to `truncate_cys_audit_lists`
/// (`INV-W14A-AFDB-DISULFIDE-TIER1-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ExperimentalMatureDisulfideCounts {
    pub(crate) intrachain_pairs: u16,
    pub(crate) interchain_cys: u16,
}

impl ExperimentalMatureDisulfideCounts {
    /// Intent-gated `(intrachain_pairs, interchain_cys)` tuple for Tier-1 exact physics
    /// (`Secreted | Membrane` preserves experimental counts; `Cytosolic` is always `(0, 0)`).
    #[inline]
    #[must_use]
    pub(crate) const fn for_intent(self, intent: ConstructCompartmentIntent) -> (u16, u16) {
        match intent {
            ConstructCompartmentIntent::Cytosolic => (0, 0),
            ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane => {
                (self.intrachain_pairs, self.interchain_cys)
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn masked_cys_count(self, intent: ConstructCompartmentIntent) -> u16 {
        let (intra, inter) = self.for_intent(intent);
        intra.saturating_mul(2).saturating_add(inter)
    }
}

/// Cohesive read-only input bundle for [`Cysteine3dPartition::partition`].
pub(crate) struct Cysteine3dPartitionInput<'a> {
    pub(crate) expressed_residues: &'a [Residue],
    pub(crate) mature_span: ConstructSpan1,
    /// Post-flicker-bridged per-residue 3D modeled mask over `0..expressed_residues.len()`.
    pub(crate) modeled_mask: &'a [bool],
    /// Per-residue `SidechainAuthority::AbstainLowRes` mask (`> 3.50 Å`) supporting mixed-resolution
    /// composite 3D models.
    pub(crate) abstained_low_res_mask: &'a [bool],
    /// All metal-coordinating residue positions (including non-Cys donors for `metal_coordinated_residues`
    /// plus vetted 3D metal Cys, `PF00131` metallothionein Cys, apo/1D Fe-S ligation-motif Cys, and
    /// soft-thiolate metal-cage Cys).
    pub(crate) metal_coordinated_positions: &'a [ConstructPos1],
    /// Per-residue verified interchain disulfide mask over `0..expressed_residues.len()`.
    pub(crate) interchain_disulfide_mask: &'a [bool],
    pub(crate) raw_disulfide_pairs: &'a [DisulfideCysPairDto],
    /// Ambiguous cryo-EM disulfide twilight-zone cysteine pairs (`> 2.20 Å` experimental templates,
    /// `4.50..=5.15 Å` convergent `Cβ–Cβ`) that must abstain from `EXPOSED_FREE_CYSTEINE_3D` and
    /// route into the disjoint `FreeAbstainedLowRes` bucket (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
    pub(crate) ambiguous_cryoem_disulfide_pairs: &'a [(ConstructPos1, ConstructPos1)],
    pub(crate) raw_exposed_free_cys: &'a [ExposedFreeCysDto],
    pub(crate) redox_scope: &'a RedoxCxxcScope,
    /// Experimental-only Tier-1 disulfide physics gate (`INV-W14A-AFDB-DISULFIDE-TIER1-4`).
    pub(crate) physics_authority: DisulfidePhysicsAuthority<'a>,
}

/// Complete disjoint cysteine partition projected onto [`ChainSurfaceAuditDto`].
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Cysteine3dPartition {
    pub(crate) mature_cys_count: u16,
    pub(crate) unmodeled_mature_cys_count: u16,
    pub(crate) disulfide_pairs: Vec<DisulfideCysPairDto>,
    pub(crate) disulfide_pairs_total_count: u16,
    pub(crate) catalytic_cxxc_pairs_count: u16,
    pub(crate) interchain_disulfide_cysteines_count: u16,
    /// Exact untruncated mature experimental disulfide counts permitted to mutate Tier-1 exact
    /// physics (`INV-W14A-AFDB-DISULFIDE-TIER1-4`).
    pub(crate) experimental_mature_disulfides: ExperimentalMatureDisulfideCounts,
    pub(crate) metal_coordinated_residues: Vec<ConstructPos1>,
    pub(crate) metal_coordinated_cysteines_count: u16,
    pub(crate) exposed_free_cysteines: Vec<ExposedFreeCysDto>,
    pub(crate) exposed_free_cysteines_total_count: u16,
    pub(crate) buried_free_cysteines_count: u16,
    pub(crate) abstained_free_cysteines_count: u16,
    /// Subset of `abstained_free_cysteines_count` attributable to `CryoEmTwilightAmbiguous` pairs.
    pub(crate) ambiguous_cryoem_disulfide_cys_count: u16,
    pub(crate) disulfide_bonded_cys_1based: Vec<ConstructPos1>,
}

impl Cysteine3dPartition {
    /// Partitions every mature `Residue::C` inside `inp.mature_span` into strictly one
    /// [`Cysteine3dRole`] in a single linear pass with greedy non-overlapping disulfide pairing.
    #[must_use]
    pub(crate) fn partition(inp: &Cysteine3dPartitionInput<'_>) -> Self {
        let seq_len = inp.expressed_residues.len();
        if seq_len == 0 {
            return Self::default();
        }
        let mat_s0 = usize::from(inp.mature_span.start_1based().saturating_sub(1)).min(seq_len);
        let mat_e0 = usize::from(inp.mature_span.end_1based()).min(seq_len);
        if mat_s0 >= mat_e0 {
            return Self::default();
        }

        let mut role_by_idx: Vec<Option<Cysteine3dRole>> = vec![None; seq_len];
        // Pass 1 & 2: Identify mature cysteines, lock Unmodeled via shared modeled_mask, and
        // assign MetalCoordinated strictly before IntrachainDisulfide.
        let (mature_cys_count, unmodeled_mature_cys_count) =
            mark_mature_and_unmodeled_cysteines(inp, mat_s0, mat_e0, &mut role_by_idx);
        let (metal_coordinated_residues, metal_coordinated_cysteines_count) =
            assign_metal_coordinated_cysteines(inp, mat_s0, mat_e0, &mut role_by_idx);

        // Pass 3: IntrachainDisulfide (non-overlapping greedy pairing).
        let (mut disulfide_pairs, mut disulfide_bonded_cys_1based, catalytic_cxxc_pairs_count) =
            assign_intrachain_disulfides(inp, mat_s0, mat_e0, &mut role_by_idx);
        let disulfide_pairs_total_count = u16::try_from(disulfide_pairs.len()).unwrap_or(u16::MAX);
        // Compute untruncated experimental mature intrachain disulfide count strictly BEFORE
        // `truncate_cys_audit_lists` (`INV-W14A-AFDB-DISULFIDE-TIER1-4`).
        let experimental_intrachain_pairs = u16::try_from(
            disulfide_pairs
                .iter()
                .filter(|p| {
                    inp.physics_authority
                        .allows_pair_1based(p.res_i_1based.get(), p.res_j_1based.get())
                })
                .count(),
        )
        .unwrap_or(u16::MAX);

        // Pass 4: InterchainDisulfide.
        let (interchain_disulfide_cysteines_count, experimental_interchain_cys) =
            assign_interchain_disulfides(
                inp,
                mat_s0,
                mat_e0,
                &mut role_by_idx,
                &mut disulfide_bonded_cys_1based,
            );
        let experimental_mature_disulfides = ExperimentalMatureDisulfideCounts {
            intrachain_pairs: experimental_intrachain_pairs,
            interchain_cys: experimental_interchain_cys,
        };

        // Pass 4b: Ambiguous cryo-EM disulfide twilight-zone pairs -> FreeAbstainedLowRes strictly
        // ahead of FreeExposed | FreeBuried (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`,
        // `INV-W9-CYS-DISJOINT-5`).
        let ambiguous_cryoem_disulfide_cys_count =
            assign_ambiguous_cryoem_disulfides(inp, mat_s0, mat_e0, &mut role_by_idx);

        // Pass 5: Remaining modeled free cysteines -> FreeAbstainedLowRes | FreeExposed | FreeBuried.
        let (mut exposed_free_cysteines, buried_free_cysteines_count, low_res_abstained_cys_count) =
            assign_free_cysteine_roles(inp, mat_s0, mat_e0, &mut role_by_idx);
        let abstained_free_cysteines_count =
            low_res_abstained_cys_count.saturating_add(ambiguous_cryoem_disulfide_cys_count);
        let exposed_free_cysteines_total_count =
            u16::try_from(exposed_free_cysteines.len()).unwrap_or(u16::MAX);

        pvault_3d::truncate_cys_audit_lists(&mut disulfide_pairs, &mut exposed_free_cysteines);

        Self {
            mature_cys_count,
            unmodeled_mature_cys_count,
            disulfide_pairs,
            disulfide_pairs_total_count,
            catalytic_cxxc_pairs_count,
            interchain_disulfide_cysteines_count,
            experimental_mature_disulfides,
            metal_coordinated_residues,
            metal_coordinated_cysteines_count,
            exposed_free_cysteines,
            exposed_free_cysteines_total_count,
            buried_free_cysteines_count,
            abstained_free_cysteines_count,
            ambiguous_cryoem_disulfide_cys_count,
            disulfide_bonded_cys_1based,
        }
    }

    /// Projects this disjoint partition directly onto `surf` (`INV-W9-CYS-DISJOINT-5`).
    pub(crate) fn apply_to_surface_audit(&self, surf: &mut ChainSurfaceAuditDto) {
        surf.disulfide_pairs.clone_from(&self.disulfide_pairs);
        surf.disulfide_pairs_total_count = self.disulfide_pairs_total_count;
        surf.catalytic_cxxc_pairs_count = self.catalytic_cxxc_pairs_count;
        surf.interchain_disulfide_cysteines_count = self.interchain_disulfide_cysteines_count;
        surf.metal_coordinated_residues
            .clone_from(&self.metal_coordinated_residues);
        surf.metal_coordinated_cysteines_count = self.metal_coordinated_cysteines_count;
        surf.exposed_free_cysteines
            .clone_from(&self.exposed_free_cysteines);
        surf.exposed_free_cysteines_total_count = self.exposed_free_cysteines_total_count;
        surf.buried_free_cysteines_count = self.buried_free_cysteines_count;
        surf.abstained_free_cysteines_count = self.abstained_free_cysteines_count;
        surf.unmodeled_mature_cys_count = self.unmodeled_mature_cys_count;
        surf.mature_cys_count = self.mature_cys_count;
    }

    /// Single-authority experimental disulfide-only non-titratable cysteine count for Bjellqvist
    /// `pI` / buffer evaluation (`A5`, `INV-W9B-5`, `INV-W14A-AFDB-DISULFIDE-TIER1-4`): masks
    /// strictly experimentally verified oxidized covalent disulfide cysteines
    /// (`2 * experimental_intrachain + experimental_interchain`) under `Secreted | Membrane`
    /// intent and `0` under reducing `Cytosolic` intent. Predicted AFDB proximities and
    /// metal-coordinated thiolates are strictly excluded.
    #[inline]
    #[must_use]
    pub(crate) const fn disulfide_cys_masked_count(
        &self,
        intent: ConstructCompartmentIntent,
    ) -> u16 {
        self.experimental_mature_disulfides.masked_cys_count(intent)
    }
}

fn mark_mature_and_unmodeled_cysteines(
    inp: &Cysteine3dPartitionInput<'_>,
    mat_s0: usize,
    mat_e0: usize,
    role_by_idx: &mut [Option<Cysteine3dRole>],
) -> (u16, u16) {
    let mut mature_cys_count = 0u16;
    let mut unmodeled_mature_cys_count = 0u16;
    for (q0, &res) in inp
        .expressed_residues
        .iter()
        .enumerate()
        .take(mat_e0)
        .skip(mat_s0)
    {
        if res != Residue::C {
            continue;
        }
        mature_cys_count = mature_cys_count.saturating_add(1);
        if !inp.modeled_mask.get(q0).copied().unwrap_or(false) {
            role_by_idx[q0] = Some(Cysteine3dRole::Unmodeled);
            unmodeled_mature_cys_count = unmodeled_mature_cys_count.saturating_add(1);
        }
    }
    (mature_cys_count, unmodeled_mature_cys_count)
}

fn assign_metal_coordinated_cysteines(
    inp: &Cysteine3dPartitionInput<'_>,
    mat_s0: usize,
    mat_e0: usize,
    role_by_idx: &mut [Option<Cysteine3dRole>],
) -> (Vec<ConstructPos1>, u16) {
    let mut metal_coordinated_residues: Vec<ConstructPos1> = Vec::new();
    let mut metal_coordinated_cysteines_count = 0u16;
    for &pos1 in inp.metal_coordinated_positions {
        let q0 = usize::from(pos1.get().saturating_sub(1));
        if q0 < mat_s0 || q0 >= mat_e0 || !inp.modeled_mask.get(q0).copied().unwrap_or(false) {
            continue;
        }
        metal_coordinated_residues.push(pos1);
        if inp.expressed_residues[q0] == Residue::C && role_by_idx[q0].is_none() {
            role_by_idx[q0] = Some(Cysteine3dRole::MetalCoordinated);
            metal_coordinated_cysteines_count = metal_coordinated_cysteines_count.saturating_add(1);
        }
    }
    metal_coordinated_residues.sort_unstable();
    metal_coordinated_residues.dedup();
    (
        metal_coordinated_residues,
        metal_coordinated_cysteines_count,
    )
}

#[inline]
fn finite_dist_or_inf(d: f32) -> f32 {
    if d.is_finite() { d } else { f32::INFINITY }
}

fn assign_intrachain_disulfides(
    inp: &Cysteine3dPartitionInput<'_>,
    mat_s0: usize,
    mat_e0: usize,
    role_by_idx: &mut [Option<Cysteine3dRole>],
) -> (Vec<DisulfideCysPairDto>, Vec<ConstructPos1>, u16) {
    let mut sorted_pairs: Vec<DisulfideCysPairDto> = inp
        .raw_disulfide_pairs
        .iter()
        .copied()
        .map(|mut p| {
            if p.res_i_1based > p.res_j_1based {
                core::mem::swap(&mut p.res_i_1based, &mut p.res_j_1based);
            }
            p
        })
        .collect();
    // Deduplicate identical `(res_i, res_j)` candidate entries keeping the geometry closest to
    // Petersen et al. (1999) canonical Cβ–Cβ = 3.80 Å (`INV-W1B-DISULFIDE-GEOM-2`).
    sorted_pairs.sort_unstable_by(|a, b| {
        (a.res_i_1based, a.res_j_1based)
            .cmp(&(b.res_i_1based, b.res_j_1based))
            .then_with(|| {
                DisulfidePairRankKey::from_cb_distance(a.cb_distance_a)
                    .cmp(&DisulfidePairRankKey::from_cb_distance(b.cb_distance_a))
            })
            .then_with(|| {
                finite_dist_or_inf(a.ca_distance_a).total_cmp(&finite_dist_or_inf(b.ca_distance_a))
            })
    });
    sorted_pairs.dedup_by_key(|p| (p.res_i_1based, p.res_j_1based));
    // Greedy pairing ordered via the canonical DisulfidePairRankKey SSOT (ascending |d_CB - 3.80 Å|,
    // tie-breaking on Cα distance then deterministic sequence indices) so sterically compressed
    // pairs (e.g. 2.50 Å) never steal cysteines from ideal 3.80 Å disulfides (`INV-W1B-DISULFIDE-GEOM-2`).
    sorted_pairs.sort_unstable_by(|a, b| {
        DisulfidePairRankKey::from_cb_distance(a.cb_distance_a)
            .cmp(&DisulfidePairRankKey::from_cb_distance(b.cb_distance_a))
            .then_with(|| {
                finite_dist_or_inf(a.ca_distance_a).total_cmp(&finite_dist_or_inf(b.ca_distance_a))
            })
            .then_with(|| (a.res_i_1based, a.res_j_1based).cmp(&(b.res_i_1based, b.res_j_1based)))
    });

    let mut disulfide_pairs: Vec<DisulfideCysPairDto> = Vec::with_capacity(sorted_pairs.len());
    let mut disulfide_bonded_cys_1based: Vec<ConstructPos1> =
        Vec::with_capacity(sorted_pairs.len().saturating_mul(2));
    let mut catalytic_cxxc_pairs_count = 0u16;
    for pair in sorted_pairs {
        if pair.res_i_1based == pair.res_j_1based {
            continue;
        }
        let qi = usize::from(pair.res_i_1based.get().saturating_sub(1));
        let qj = usize::from(pair.res_j_1based.get().saturating_sub(1));
        if qi < mat_s0
            || qi >= mat_e0
            || qj < mat_s0
            || qj >= mat_e0
            || inp.expressed_residues[qi] != Residue::C
            || inp.expressed_residues[qj] != Residue::C
            || role_by_idx[qi].is_some()
            || role_by_idx[qj].is_some()
        {
            continue;
        }
        role_by_idx[qi] = Some(Cysteine3dRole::IntrachainDisulfide);
        role_by_idx[qj] = Some(Cysteine3dRole::IntrachainDisulfide);
        disulfide_pairs.push(pair);
        disulfide_bonded_cys_1based.push(pair.res_i_1based);
        disulfide_bonded_cys_1based.push(pair.res_j_1based);
        if inp
            .redox_scope
            .is_catalytic_pair(pair.res_i_1based, pair.res_j_1based)
        {
            catalytic_cxxc_pairs_count = catalytic_cxxc_pairs_count.saturating_add(1);
        }
    }
    disulfide_pairs.sort_unstable_by_key(|p| (p.res_i_1based, p.res_j_1based));
    (
        disulfide_pairs,
        disulfide_bonded_cys_1based,
        catalytic_cxxc_pairs_count,
    )
}

fn assign_interchain_disulfides(
    inp: &Cysteine3dPartitionInput<'_>,
    mat_s0: usize,
    mat_e0: usize,
    role_by_idx: &mut [Option<Cysteine3dRole>],
    disulfide_bonded_cys_1based: &mut Vec<ConstructPos1>,
) -> (u16, u16) {
    let mut count = 0u16;
    let mut experimental_count = 0u16;
    for (q0, slot) in role_by_idx.iter_mut().enumerate().take(mat_e0).skip(mat_s0) {
        if inp.expressed_residues[q0] == Residue::C
            && slot.is_none()
            && inp
                .interchain_disulfide_mask
                .get(q0)
                .copied()
                .unwrap_or(false)
        {
            *slot = Some(Cysteine3dRole::InterchainDisulfide);
            count = count.saturating_add(1);
            if inp.physics_authority.allows_position_0based(q0) {
                experimental_count = experimental_count.saturating_add(1);
            }
            if let Some(pos1) = ConstructPos1::try_from_usize(q0.saturating_add(1)) {
                disulfide_bonded_cys_1based.push(pos1);
            }
        }
    }
    disulfide_bonded_cys_1based.sort_unstable();
    disulfide_bonded_cys_1based.dedup();
    (count, experimental_count)
}

fn assign_ambiguous_cryoem_disulfides(
    inp: &Cysteine3dPartitionInput<'_>,
    mat_s0: usize,
    mat_e0: usize,
    role_by_idx: &mut [Option<Cysteine3dRole>],
) -> u16 {
    let mut count = 0u16;
    for &(pi, pj) in inp.ambiguous_cryoem_disulfide_pairs {
        if pi == pj {
            continue;
        }
        let qi = usize::from(pi.get().saturating_sub(1));
        let qj = usize::from(pj.get().saturating_sub(1));
        if qi < mat_s0
            || qi >= mat_e0
            || qj < mat_s0
            || qj >= mat_e0
            || inp.expressed_residues[qi] != Residue::C
            || inp.expressed_residues[qj] != Residue::C
            || role_by_idx[qi].is_some()
            || role_by_idx[qj].is_some()
        {
            continue;
        }
        role_by_idx[qi] = Some(Cysteine3dRole::FreeAbstainedLowRes);
        role_by_idx[qj] = Some(Cysteine3dRole::FreeAbstainedLowRes);
        count = count.saturating_add(2);
    }
    count
}

fn assign_free_cysteine_roles(
    inp: &Cysteine3dPartitionInput<'_>,
    mat_s0: usize,
    mat_e0: usize,
    role_by_idx: &mut [Option<Cysteine3dRole>],
) -> (Vec<ExposedFreeCysDto>, u16, u16) {
    let seq_len = inp.expressed_residues.len();
    let mut exposed_by_q0: Vec<Option<ExposedFreeCysDto>> = vec![None; seq_len];
    for &c in inp.raw_exposed_free_cys {
        let q0 = usize::from(c.residue_1based.get().saturating_sub(1));
        if q0 < seq_len {
            exposed_by_q0[q0] = Some(c);
        }
    }

    let mut exposed_free_cysteines: Vec<ExposedFreeCysDto> = Vec::new();
    let mut buried_free_cysteines_count = 0u16;
    let mut abstained_free_cysteines_count = 0u16;
    for (q0, slot) in role_by_idx.iter_mut().enumerate().take(mat_e0).skip(mat_s0) {
        if inp.expressed_residues[q0] != Residue::C || slot.is_some() {
            continue;
        }
        if inp.abstained_low_res_mask.get(q0).copied().unwrap_or(false) {
            *slot = Some(Cysteine3dRole::FreeAbstainedLowRes);
            abstained_free_cysteines_count = abstained_free_cysteines_count.saturating_add(1);
        } else if let Some(exp_dto) = exposed_by_q0[q0] {
            *slot = Some(Cysteine3dRole::FreeExposed);
            exposed_free_cysteines.push(exp_dto);
        } else {
            *slot = Some(Cysteine3dRole::FreeBuried);
            buried_free_cysteines_count = buried_free_cysteines_count.saturating_add(1);
        }
    }
    exposed_free_cysteines.sort_unstable_by_key(|c| c.residue_1based);
    (
        exposed_free_cysteines,
        buried_free_cysteines_count,
        abstained_free_cysteines_count,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cys_partition_enforces_disjoint_precedence_and_exact_conservation() {
        // 7 mature cysteines across all 7 roles (plus 1 cleaved N-term Cys at pos 1 outside mature 5..=30).
        let mut seq = vec![Residue::A; 30];
        seq[0] = Residue::C; // cleaved SP Cys (outside mature_span 5..=30)
        seq[5] = Residue::C; // pos 6: Unmodeled (e.g. CD4 Cys445 on low-pLDDT tail)
        seq[7] = Residue::C; // pos 8: MetalCoordinated (also proposed in bogus disulfide with pos 10!)
        seq[9] = Residue::C; // pos 10: MetalCoordinated (e.g. MT2 Cys15-Cys29)
        seq[11] = Residue::C; // pos 12: IntrachainDisulfide with pos 14
        seq[13] = Residue::C; // pos 14: IntrachainDisulfide with pos 12
        seq[15] = Residue::C; // pos 16: InterchainDisulfide
        seq[17] = Residue::C; // pos 18: FreeAbstainedLowRes (> 3.50 Å domain)
        seq[19] = Residue::C; // pos 20: FreeExposed
        seq[21] = Residue::C; // pos 22: FreeBuried

        let mut modeled = vec![true; 30];
        modeled[5] = false; // pos 6 unmodeled!
        let mut abstained = vec![false; 30];
        abstained[17] = true; // pos 18 on low-res domain
        let mut interchain = vec![false; 30];
        interchain[15] = true; // pos 16 interchain

        let pos = |p: u16| ConstructPos1::new(p).expect("pos1");
        let part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
            expressed_residues: &seq,
            mature_span: ConstructSpan1::from_raw_1based(5, 30).expect("span"),
            modeled_mask: &modeled,
            abstained_low_res_mask: &abstained,
            metal_coordinated_positions: &[pos(8), pos(10)],
            interchain_disulfide_mask: &interchain,
            raw_disulfide_pairs: &[
                DisulfideCysPairDto {
                    res_i_1based: pos(8),
                    res_j_1based: pos(10),
                    ca_distance_a: 5.8,
                    cb_distance_a: 4.7,
                },
                DisulfideCysPairDto {
                    res_i_1based: pos(12),
                    res_j_1based: pos(14),
                    ca_distance_a: 5.1,
                    cb_distance_a: 3.7,
                },
            ],
            ambiguous_cryoem_disulfide_pairs: &[],
            raw_exposed_free_cys: &[
                // Bogus exposed entry on unmodeled pos 6 (CD4 bug) must be dropped!
                ExposedFreeCysDto {
                    residue_1based: pos(6),
                    hse_up: 1,
                    coord_8a: 4,
                },
                ExposedFreeCysDto {
                    residue_1based: pos(20),
                    hse_up: 4,
                    coord_8a: 8,
                },
            ],
            redox_scope: &RedoxCxxcScope::chain_wide(RedoxCxxcPolicy::NonRedoxFold),
            physics_authority: DisulfidePhysicsAuthority::AllExperimental,
        });

        assert_eq!(part.mature_cys_count, 9);
        assert_eq!(part.unmodeled_mature_cys_count, 1);
        assert_eq!(part.metal_coordinated_cysteines_count, 2);
        assert_eq!(part.disulfide_pairs_total_count, 1);
        assert_eq!(part.interchain_disulfide_cysteines_count, 1);
        assert_eq!(part.abstained_free_cysteines_count, 1);
        assert_eq!(part.exposed_free_cysteines_total_count, 1);
        assert_eq!(part.exposed_free_cysteines[0].residue_1based, pos(20));
        assert_eq!(part.buried_free_cysteines_count, 1);

        let sum = 2 * part.disulfide_pairs_total_count
            + part.interchain_disulfide_cysteines_count
            + part.metal_coordinated_cysteines_count
            + part.exposed_free_cysteines_total_count
            + part.buried_free_cysteines_count
            + part.abstained_free_cysteines_count
            + part.unmodeled_mature_cys_count;
        assert_eq!(sum, part.mature_cys_count);
    }

    #[test]
    fn redox_scope_exempts_trx_and_fad_spans_without_exempting_fused_cargo() {
        // 1. TrxA (aa 1..=30) fused to disulfide-stabilized cargo (aa 35..=70):
        //    TrxA catalytic C10-C13 (`|i-j| == 3`) MUST be exempted, while cargo structural
        //    C50-C53 (`|i-j| == 3`) MUST NOT be exempted!
        let mut seq = vec![Residue::A; 70];
        seq[9] = Residue::C; // pos 10 (TrxA active site)
        seq[12] = Residue::C; // pos 13 (TrxA active site)
        seq[49] = Residue::C; // pos 50 (Cargo structural CXXC)
        seq[52] = Residue::C; // pos 53 (Cargo structural CXXC)
        let domains = [
            ConstructDomainSpanDto {
                span: ConstructSpan1::from_raw_1based(1, 30).expect("trx"),
                label: "PF00085 Thioredoxin".to_owned(),
                source: ConstructDomainSource::PfamPdom,
            },
            ConstructDomainSpanDto {
                span: ConstructSpan1::from_raw_1based(35, 70).expect("cargo"),
                label: "PF00018 SH3_1".to_owned(),
                source: ConstructDomainSource::PfamPdom,
            },
        ];
        let scope = RedoxCxxcScope::resolve(&domains, &[], &[], &seq);
        let pos = |p: u16| ConstructPos1::new(p).expect("pos1");
        assert!(scope.is_catalytic_pair(pos(10), pos(13)));
        assert!(
            !scope.is_catalytic_pair(pos(50), pos(53)),
            "Cargo domain structural C-x-x-C on TrxA-Cargo fusion must NOT be exempted"
        );
        let modeled = vec![true; 70];
        let falses = vec![false; 70];
        let part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
            expressed_residues: &seq,
            mature_span: ConstructSpan1::from_raw_1based(1, 70).expect("span"),
            modeled_mask: &modeled,
            abstained_low_res_mask: &falses,
            metal_coordinated_positions: &[],
            interchain_disulfide_mask: &falses,
            raw_disulfide_pairs: &[
                DisulfideCysPairDto {
                    res_i_1based: pos(10),
                    res_j_1based: pos(13),
                    cb_distance_a: 3.8,
                    ca_distance_a: 5.2,
                },
                DisulfideCysPairDto {
                    res_i_1based: pos(50),
                    res_j_1based: pos(53),
                    cb_distance_a: 3.9,
                    ca_distance_a: 5.4,
                },
            ],
            ambiguous_cryoem_disulfide_pairs: &[],
            raw_exposed_free_cys: &[],
            redox_scope: &scope,
            physics_authority: DisulfidePhysicsAuthority::AllExperimental,
        });
        assert_eq!(part.disulfide_pairs_total_count, 2);
        assert_eq!(part.catalytic_cxxc_pairs_count, 1);

        // 2. Cofactor-verified flavoprotein (FAD) whose `.pdom` label lies outside
        //    `{PF00070, PF07992, PF02852}` must STILL exempt its Class-I `C-x(4)-C` catalytic pair!
        let mut flavo_seq = vec![Residue::A; 80];
        flavo_seq[19] = Residue::C; // pos 20
        flavo_seq[24] = Residue::C; // pos 25 (`|25 - 20| == 5`)
        let flavo_domains = [
            ConstructDomainSpanDto {
                span: ConstructSpan1::from_raw_1based(1, 40).expect("dom1"),
                label: "PF99999 Unlisted_Flavoprotein".to_owned(),
                source: ConstructDomainSource::PfamPdom,
            },
            ConstructDomainSpanDto {
                span: ConstructSpan1::from_raw_1based(45, 80).expect("dom2"),
                label: "PF00018 SH3_1".to_owned(),
                source: ConstructDomainSource::PfamPdom,
            },
        ];
        let fad_cof = [CofactorAnnotationDto::new(
            "FAD",
            pvault_core::types::CofactorClass::ProstheticMetalOrRedox,
            crate::dto::CofactorProvenance::PdbHolo,
            true,
        )];
        let flavo_scope = RedoxCxxcScope::resolve(&flavo_domains, &fad_cof, &[], &flavo_seq);
        assert!(
            flavo_scope.is_catalytic_pair(pos(20), pos(25)),
            "FAD-verified flavoprotein outside listed Pfam IDs must retain C-x(4)-C exemption"
        );
        assert!(
            !flavo_scope.is_catalytic_pair(pos(50), pos(55)),
            "Unrelated cargo domain span on FAD-verified fusion must not be exempted"
        );
    }

    #[test]
    fn greedy_disulfide_pairing_prefers_shortest_geometric_distance_over_sequence_index() {
        let pos = |p: u16| ConstructPos1::new(p).expect("pos1");
        let mut knot_seq = vec![Residue::A; 60];
        knot_seq[9] = Residue::C; // pos 10
        knot_seq[12] = Residue::C; // pos 13
        knot_seq[49] = Residue::C; // pos 50
        let knot_modeled = vec![true; 60];
        let knot_falses = vec![false; 60];
        let knot_part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
            expressed_residues: &knot_seq,
            mature_span: ConstructSpan1::from_raw_1based(1, 60).expect("span"),
            modeled_mask: &knot_modeled,
            abstained_low_res_mask: &knot_falses,
            metal_coordinated_positions: &[],
            interchain_disulfide_mask: &knot_falses,
            raw_disulfide_pairs: &[
                DisulfideCysPairDto {
                    res_i_1based: pos(10),
                    res_j_1based: pos(13),
                    cb_distance_a: 4.8,
                    ca_distance_a: 6.1,
                },
                DisulfideCysPairDto {
                    res_i_1based: pos(10),
                    res_j_1based: pos(50),
                    cb_distance_a: 3.7,
                    ca_distance_a: 5.1,
                },
                DisulfideCysPairDto {
                    res_i_1based: pos(13),
                    res_j_1based: pos(50),
                    cb_distance_a: f32::NAN,
                    ca_distance_a: 5.0,
                },
            ],
            ambiguous_cryoem_disulfide_pairs: &[],
            raw_exposed_free_cys: &[],
            redox_scope: &RedoxCxxcScope::chain_wide(RedoxCxxcPolicy::NonRedoxFold),
            physics_authority: DisulfidePhysicsAuthority::AllExperimental,
        });
        assert_eq!(knot_part.disulfide_pairs.len(), 1);
        assert_eq!(knot_part.disulfide_pairs[0].res_i_1based, pos(10));
        assert_eq!(
            knot_part.disulfide_pairs[0].res_j_1based,
            pos(50),
            "Closer-to-ideal Cβ distance (3.7 Å) must win over lower-index (10, 13) (4.8 Å)"
        );

        // Ranking inversion check (`INV-W1B-DISULFIDE-GEOM-2`): ideal 3.80 Å Cβ–Cβ must strictly
        // beat a sterically compressed 2.50 Å Cβ–Cβ candidate sharing Cys10.
        let inversion_part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
            expressed_residues: &knot_seq,
            mature_span: ConstructSpan1::from_raw_1based(1, 60).expect("span"),
            modeled_mask: &knot_modeled,
            abstained_low_res_mask: &knot_falses,
            metal_coordinated_positions: &[],
            interchain_disulfide_mask: &knot_falses,
            raw_disulfide_pairs: &[
                DisulfideCysPairDto {
                    res_i_1based: pos(10),
                    res_j_1based: pos(13),
                    cb_distance_a: 2.50,
                    ca_distance_a: 4.40,
                },
                DisulfideCysPairDto {
                    res_i_1based: pos(10),
                    res_j_1based: pos(50),
                    cb_distance_a: 3.80,
                    ca_distance_a: 5.30,
                },
            ],
            ambiguous_cryoem_disulfide_pairs: &[],
            raw_exposed_free_cys: &[],
            redox_scope: &RedoxCxxcScope::chain_wide(RedoxCxxcPolicy::NonRedoxFold),
            physics_authority: DisulfidePhysicsAuthority::AllExperimental,
        });
        assert_eq!(inversion_part.disulfide_pairs.len(), 1);
        assert_eq!(inversion_part.disulfide_pairs[0].res_i_1based, pos(10));
        assert_eq!(
            inversion_part.disulfide_pairs[0].res_j_1based,
            pos(50),
            "Ideal 3.80 Å Cβ pair must strictly beat sterically compressed 2.50 Å pair"
        );
    }
}
