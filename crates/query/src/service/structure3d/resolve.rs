//! `.p3d` / `.p3djoin` / `.pdom` Chain, Accession & Canonical Window Resolution (`pvault_query::service::structure3d::resolve`).

use super::super::discovery::PrecomputedCluster3d;
use super::super::dto::ResidueContactQuery;
use super::super::{P3dJoinEntry, P3dJoinIndex, VaultService};
use core::num::NonZeroU32;
use pvault_3d::math::dist_sq;
use pvault_core::types::{
    CofactorClass, CofactorCode, ExperimentalResolution, P3dChainId, RefSegmentTarget, Residue,
    SeqHash64, SeqId, StructureSource, VaultEntityKind,
    translate_canonical_pos_1based_with_segments,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, AfdbModelSelector, ChainLookupQuery, CrossTableJoinKey,
    EnsembleResolutionSource, GeometryCoordError, P3dChainSelector, P3dPinnedIndexView,
    P3dStructuralSearchHitDto, ResolvedSequenceEnsemble3D,
    slice_chain_by_canonical_range_for_target,
};

/// Closed policy governing whether chimeric multi-segment `PV3DREF1` chains are projected down
/// to a single linear certified window (required by linear-only consumers such as PDB export,
/// construct audits, `overview`, and `search_3di`) or preserved intact for segment-aware 3D
/// geometry and constellation measurement (`INV-PV3DREF1-LINEAR-ISOLATION-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChimericResolutionPolicy {
    LinearSingleSegment = 0,
    PreserveMultiSegmentChimera = 1,
}

const _: () = assert!(core::mem::size_of::<Option<ChimericResolutionPolicy>>() == 1);

/// Coarse 1D sequence-identity equivalence tier preventing single-point mutations
/// (`100%` -> `99%`) or short tags from flipping template selection between AFDB
/// and experimental PDB structures (`INV-3D-TEMPLATE-TIER-RANK-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TemplateIdentityTier {
    /// `>= 95%` aligned 1D identity (wild-type, point mutants, and `.p3djoin`-certified entries).
    IdenticalOrPointMutant = 0,
    /// `85..95%` aligned 1D identity (close ortholog / engineered variant).
    CloseHomolog = 1,
    /// `70..85%` aligned 1D identity (moderate homolog).
    ModerateHomolog = 2,
    /// `< 70%` aligned 1D identity (distant homolog).
    DistantHomolog = 3,
}

const _: () = assert!(core::mem::size_of::<Option<TemplateIdentityTier>>() == 1);

impl TemplateIdentityTier {
    /// Classifies an integer percentage identity (`0..=100`) into its coarse equivalence tier.
    #[inline]
    #[must_use]
    pub const fn from_pct_id(pct_id_1d: u8) -> Self {
        if pct_id_1d >= 95 {
            Self::IdenticalOrPointMutant
        } else if pct_id_1d >= 85 {
            Self::CloseHomolog
        } else if pct_id_1d >= 70 {
            Self::ModerateHomolog
        } else {
            Self::DistantHomolog
        }
    }
}

/// Coarse query-coverage equivalence tier (`INV-3D-TEMPLATE-TIER-RANK-1`).
///
/// Placed strictly above [`StructuralAccuracyTier`] so `< 50%` partial fragments never hijack
/// `>= 50%` full-length structures in `.p3djoin` or construct audits, while grouping all
/// primary-homology-eligible templates (`>= 50%`, including `1.68 Å` p53 DBD `2XWR_A` at `51%`
/// and short peptides at `>= 50%`) together so high-resolution crystals beat low-resolution
/// full-length cryo-EM models, and separating folded subdomains (`>= 15%` and `>= 40 aa`, e.g.,
/// FUS `6SNJ` `24%` / `131 aa`) strictly above short peptide co-crystals (`4FDD` `3%` / `16 aa`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TemplateCoverageTier {
    /// `>= 50%` effective coverage (primary construct-homology eligible templates).
    PrimaryConstructCover = 0,
    /// `< 50%` coverage covering a real folded subdomain (`>= 15%` coverage and `>= 40` aligned aa).
    FoldedSubdomain = 1,
    /// Short peptide co-crystal or tiny fragment (`< 15%` coverage or `< 40` aligned aa).
    ShortPeptideOrFragment = 2,
}

const _: () = assert!(core::mem::size_of::<TemplateCoverageTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TemplateCoverageTier>>() == 1);

impl TemplateCoverageTier {
    /// Minimum aligned residue count (`40 aa`) required to qualify as a folded subdomain below `50%`.
    pub const FOLDED_SUBDOMAIN_MIN_AA: u16 = 40;
    /// Minimum effective coverage percentage (`15%`) required to qualify as a folded subdomain below `50%`.
    pub const FOLDED_SUBDOMAIN_MIN_PCT: u8 = 15;

    /// Classifies `(aligned_aa, eff_cov_pct)` into its 3-tier coverage equivalence class
    /// (monotone non-increasing in both `aligned_aa` and `cov_pct`).
    #[inline]
    #[must_use]
    pub const fn from_aligned_and_pct(aligned_aa: u16, cov_pct: u8) -> Self {
        if cov_pct >= 50 {
            Self::PrimaryConstructCover
        } else if cov_pct >= Self::FOLDED_SUBDOMAIN_MIN_PCT
            && aligned_aa >= Self::FOLDED_SUBDOMAIN_MIN_AA
        {
            Self::FoldedSubdomain
        } else {
            Self::ShortPeptideOrFragment
        }
    }
}

/// Folded-core completeness tier (`>= 70%` vs `< 70%`) placed strictly below [`StructuralAccuracyTier`]
/// so within equal structural accuracy tier, complete folded-core structures still beat `50..69%`
/// single-domain templates (`INV-3D-TEMPLATE-TIER-RANK-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FoldedCoreCompleteTier {
    /// `>= 70%` effective coverage (complete folded/mature core).
    FoldedCoreComplete = 0,
    /// `< 70%` effective coverage.
    SubCoreCoverage = 1,
}

const _: () = assert!(core::mem::size_of::<FoldedCoreCompleteTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<FoldedCoreCompleteTier>>() == 1);

impl FoldedCoreCompleteTier {
    #[inline]
    #[must_use]
    pub const fn from_pct(cov_pct: u8) -> Self {
        if cov_pct >= 70 {
            Self::FoldedCoreComplete
        } else {
            Self::SubCoreCoverage
        }
    }
}

pub use pvault_storage::p3d::StructuralAccuracyTier;

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "scaled is checked finite and clamped to [1.0, u16::MAX as f32] before cast to u16"
)]
fn quantize_resolution_angstroms(resolution_angstroms: Option<f32>) -> u16 {
    let Some(r) = resolution_angstroms else {
        return 0;
    };
    if !r.is_finite() || r <= 0.0 {
        return 0;
    }
    let scaled = (r * 100.0).round();
    if scaled >= f32::from(u16::MAX) {
        u16::MAX
    } else {
        scaled.max(1.0) as u16
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "half_b is checked finite and clamped to [1.0, 255.0] before cast to u16"
)]
fn quantize_mean_bfactor_half(mean_b_factor: Option<f32>) -> u16 {
    let Some(b) = mean_b_factor else {
        return u16::MAX;
    };
    if !b.is_finite() || b <= 0.0 {
        return u16::MAX;
    }
    (b * 2.0).round().clamp(1.0, 255.0) as u16
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped tm_score * 1000.0 is finite in [0.0, 1000.0] before cast to u16"
)]
fn quantize_neg_tm_milli(tm_score: Option<f32>) -> u16 {
    let Some(tm) = tm_score.filter(|v| v.is_finite()) else {
        return u16::MAX;
    };
    let tm_milli = (tm.clamp(0.0, 1.0) * 1000.0).round() as u16;
    1000u16.saturating_sub(tm_milli)
}

#[inline]
fn ratio_pct_u8(num: u32, den: u32) -> u8 {
    if den == 0 {
        return 0;
    }
    u8::try_from(((num.saturating_mul(100)) / den).min(100)).unwrap_or(100)
}

/// Provable upper bound on target coverage percentage (`min(construct_len, span_len) * 100 / span_len`)
/// for branch-and-bound `TemplateRankKey` lower-bound keys (`lb_key <= exact_key`, `P0-3a`).
#[inline]
#[must_use]
pub fn optimistic_target_cov_pct(span_len: u32, construct_len: u32) -> u8 {
    if span_len == 0 {
        return 0;
    }
    ratio_pct_u8(construct_len.min(span_len), span_len)
}

/// Coarse target-coverage completeness tier preventing crystallization-fusion host chains
/// (e.g., 400-aa GPCR-T4L `4WTV_A`, `cov_target = 42%`) from outranking standalone experimental
/// structures (`3FI5_A`, `cov_target = 100%`) (`P0-3a`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetCompletenessTier {
    /// Target chain is predominantly covered by the query (`cov_target >= 70%`).
    StandaloneMatch = 0,
    /// Query covers `< 70%` of a larger fusion host or multi-domain target chain.
    PartialOrFusionHost = 1,
}

impl TargetCompletenessTier {
    #[inline]
    #[must_use]
    pub const fn from_pct(cov_target_pct: u8) -> Self {
        if cov_target_pct >= 70 {
            Self::StandaloneMatch
        } else {
            Self::PartialOrFusionHost
        }
    }
}

/// Bidirectional completeness tier preferring full-length experimental templates (`min(cov_q, cov_t) >= 80%`,
/// e.g., exact WT NMR `1XQ8_A` at `100%/100%` or high-res crystal `1HZN_A` at `84%/100%`) over
/// partial-coverage fragments/fibrils (`9IC7_n` at `70%`) strictly within the same
/// experimental/predicted class (`P1-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BidirectionalCompleteTier {
    FullBidirectional = 0,
    PartialCoverage = 1,
}

impl BidirectionalCompleteTier {
    #[inline]
    #[must_use]
    pub const fn from_min_pct(min_bidir_cov_pct: u8) -> Self {
        if min_bidir_cov_pct >= 80 {
            Self::FullBidirectional
        } else {
            Self::PartialCoverage
        }
    }
}

/// Closed 1-byte biological cofactor tie-break priority (`BioHolo (0) < ApoOrInhibitorOnly (1)`)
/// replacing inverted `not_any_bio_holo: bool` inside [`TemplatePostIdentityTieKey`]
/// (`INV-3D-TEMPLATE-TIER-RANK-1`, `INV-W4C-RANK-SSOT-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BioHoloPriority {
    /// Experimental chain carrying at least one non-glycan, non-inhibitor biological cofactor.
    BioHolo = 0,
    /// Apo, inhibitor-only, glycan-only, or predicted chain.
    #[default]
    ApoOrInhibitorOnly = 1,
}

const _: () = assert!(core::mem::size_of::<BioHoloPriority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BioHoloPriority>>() == 1);

impl BioHoloPriority {
    /// Classifies an experimental chain's cofactor iterator into [`BioHoloPriority`].
    #[inline]
    #[must_use]
    pub fn from_experimental_cofactors_iter<I>(is_exp: bool, codes: I) -> Self
    where
        I: IntoIterator<Item = CofactorCode>,
    {
        if !is_exp {
            return Self::ApoOrInhibitorOnly;
        }
        for c in codes {
            if c.is_covalent_glycan_monosaccharide() {
                continue;
            }
            if matches!(
                c.classify_cofactor(),
                Some(cls) if cls != CofactorClass::SmallMoleculeLigandOrInhibitor
            ) {
                return Self::BioHolo;
            }
        }
        Self::ApoOrInhibitorOnly
    }

    #[inline]
    #[must_use]
    fn from_experimental_cofactors(is_exp: bool, codes: &[CofactorCode]) -> Self {
        if !is_exp || codes.is_empty() {
            return Self::ApoOrInhibitorOnly;
        }
        Self::from_experimental_cofactors_iter(true, codes.iter().copied())
    }
}

/// Explicit policy governing which `PV3DASM2` Biological Assembly 1 partner chains are admitted
/// into oligomer interface contact flagging and multichain `PVVEP07` backbone conditioning
/// (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum AssemblyPartnerFilter {
    /// Admit all valid Biological Assembly 1 partner chains (default for multimer audits,
    /// direct geometry queries, and backwards-compatible callers).
    #[default]
    IncludeAllAssembly1Partners = 0,
    /// On single-chain monomer audits, keep homomeric symmetry mates (`partner_cid == self_cid`)
    /// and same-species native partners, while excluding heterologous cross-species partner chains
    /// (different canonical species `TaxId`, e.g., exogenous inhibitor BLIP, camelid nanobody,
    /// murine Fab) from `PVVEP07` partner conditioning and `iface:` contact flags.
    ExcludeCrossSpeciesPartners = 1,
}

const _: () = assert!(core::mem::size_of::<Option<AssemblyPartnerFilter>>() == 1);

/// 1-byte niche-optimized Biological Assembly 1 partner-species classification for
/// [`TemplateRankKey`] (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`, `INV-W4C-ASM1-EXCLUSION-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AssemblyPartnerSpeciesClass {
    /// Monomeric (`in_assembly1 && total_chains <= 1`), unannotated (`!has_assembly1_meta()`),
    /// predicted, neutral-policy, or pure homomer (`in_assembly1 && homomer_copies >= total_chains`;
    /// preferred ahead of heteromeric complexes and out-of-Assembly-1 ASU copies).
    #[default]
    SameSpeciesOrMonomer = 0,
    /// Biological Assembly 1 heteromer whose partner chains are all same-species (e.g., `9PCQ_B00A`
    /// Calmodulin+eEF2K, `6XRE_M` p53+Pol II, `1DXT_B` HBA+HBB tetramer).
    SameSpeciesHeteromer = 1,
    /// Annotated experimental chain excluded from Biological Assembly 1 (`has_assembly1_meta()
    /// && !in_assembly1()`, e.g., Assembly-2 ASU copy `1UIW_F`). Prevents out-of-Assembly-1 copies
    /// from outranking Biological Assembly 1 monomers or same-species heteromers.
    NonAssembly1AsuCopy = 2,
    /// Experimental Biological Assembly 1 heteromer containing at least one cross-species exogenous
    /// partner chain (e.g., `7DHI_R` camelid nanobody, `2BTO_T` T7 polymerase).
    CrossSpeciesHeteromer = 3,
}

const _: () = assert!(core::mem::size_of::<AssemblyPartnerSpeciesClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AssemblyPartnerSpeciesClass>>() == 1);

/// Explicit template-ranking policy governing whether single-chain monomer audits prefer
/// monomeric, homomeric, or same-species experimental assemblies over cross-species heterologous
/// complexes within the same `(identity_tier, coverage_tier, accuracy_tier, holo)` tier
/// (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MonomerAssemblyPreference {
    /// Neutral ranking (multimer audits and generic `.p3d` lookup): cross-species flag stays `false`.
    #[default]
    Neutral = 0,
    /// Single-chain monomer audit preference: experimental chains whose `PV3DASM2` Biological
    /// Assembly 1 includes a cross-species partner chain (`has_cross_species_assembly_partner = true`)
    /// sort after clean monomeric, homomeric, and same-species high-resolution crystals.
    PreferSameSpeciesOrMonomer = 1,
}

const _: () = assert!(core::mem::size_of::<Option<MonomerAssemblyPreference>>() == 1);

/// Cohesive read-only ranking context bundling the `.p3d` reader, optional taxonomy reader for
/// strain-to-species normalization, and monomer assembly preference (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
#[derive(Copy, Clone)]
pub struct TemplateRankingPolicy<'a> {
    pub p3d_reader:
        &'a pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    pub tax_reader: Option<&'a pvault_storage::taxonomy::TaxPvtaxView>,
    pub monomer_pref: MonomerAssemblyPreference,
}

impl<'a> TemplateRankingPolicy<'a> {
    /// Constructs a [`TemplateRankingPolicy`] from read-only vault/taxonomy views and preference.
    #[inline]
    #[must_use]
    pub const fn new(
        p3d_reader: &'a pvault_storage::p3d::StructureVaultReader<
            pvault_storage::p3d::LocalP3dMmapStorage,
        >,
        tax_reader: Option<&'a pvault_storage::taxonomy::TaxPvtaxView>,
        monomer_pref: MonomerAssemblyPreference,
    ) -> Self {
        Self {
            p3d_reader,
            tax_reader,
            monomer_pref,
        }
    }
}

/// Returns `true` when two raw NCBI `TaxId`s belong to the same canonical species (normalizing
/// strain/subspecies `TaxId`s via `tax_reader` when available), or when either side is unannotated
/// (`0`, fail-safe so synthetic/unannotated chains are never dropped or demoted).
#[inline]
#[must_use]
pub fn are_same_species_tax_ids(
    self_tax: u32,
    partner_tax: u32,
    tax_reader: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> bool {
    if self_tax == 0 || partner_tax == 0 || self_tax == partner_tax {
        return true;
    }
    tax_reader.is_some_and(|tax| {
        tax.normalize_raw_to_species_or_self(self_tax)
            == tax.normalize_raw_to_species_or_self(partner_tax)
    })
}

/// Zero-copy, stack-only pinned-view predicate returning `true` iff `chain_id` participates in a
/// `PV3DASM2` Biological Assembly 1 heteromer containing at least one sibling chain from a
/// different canonical species (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
///
/// Reuses a caller-pinned [`P3dPinnedIndexView`] to avoid repeated section-header revalidation
/// inside candidate-ranking loops.
#[must_use]
pub fn chain_has_cross_species_assembly1_partner_in_view(
    p3d_view: &P3dPinnedIndexView<'_>,
    meta_idx: &pvault_storage::metadata::MetadataIndex,
    chain_id: P3dChainId,
    tax_reader: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> bool {
    let Some(meta) = p3d_view.chain_assembly_meta(chain_id) else {
        return false;
    };
    if !meta.has_assembly1_meta()
        || !meta.in_assembly1()
        || meta.assembly1_total_chains <= 1
        || meta.assembly1_homomer_copies >= meta.assembly1_total_chains
    {
        return false;
    }
    let Some(self_tax) = SeqId::new(chain_id.get())
        .and_then(|sid| meta_idx.seq_tax_id(sid))
        .map(pvault_core::types::TaxId::get)
        .filter(|&t| t != 0)
    else {
        return false;
    };
    for &op in p3d_view.assembly_ops_for_chain(chain_id) {
        if (op.flags & pvault_core::types::ASM_OP_BIOMT_ASSEMBLY1) == 0 || !op.is_valid_proper_se3()
        {
            continue;
        }
        if op.source_chain_id == chain_id.get() {
            continue;
        }
        let partner_tax = SeqId::new(op.source_chain_id)
            .and_then(|sid| meta_idx.seq_tax_id(sid))
            .map_or(0, pvault_core::types::TaxId::get);
        if !are_same_species_tax_ids(self_tax, partner_tax, tax_reader) {
            return true;
        }
    }
    false
}

/// Zero-copy, stack-only pinned-view classifier partitioning experimental Biological Assembly 1
/// templates into [`AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer`] (monomers, unannotated, or
/// pure homomers), [`AssemblyPartnerSpeciesClass::SameSpeciesHeteromer`] (same-species heteromers
/// such as `1DXT_B`, `9PCQ_B00A`, `6XRE_M`), [`AssemblyPartnerSpeciesClass::NonAssembly1AsuCopy`]
/// (annotated ASU chains excluded from Biological Assembly 1 such as `1UIW_F`), and
/// [`AssemblyPartnerSpeciesClass::CrossSpeciesHeteromer`] (heteromers containing a cross-species
/// exogenous partner such as `7DHI_R` or `2BTO_T`; `INV-W4C-ASM1-EXCLUSION-2`).
#[must_use]
pub fn classify_assembly1_partner_species_in_view(
    p3d_view: &P3dPinnedIndexView<'_>,
    meta_idx: &pvault_storage::metadata::MetadataIndex,
    chain_id: P3dChainId,
    tax_reader: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> AssemblyPartnerSpeciesClass {
    let Some(meta) = p3d_view.chain_assembly_meta(chain_id) else {
        return AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer;
    };
    if !meta.has_assembly1_meta() {
        return AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer;
    }
    if !meta.in_assembly1() {
        return AssemblyPartnerSpeciesClass::NonAssembly1AsuCopy;
    }
    if meta.assembly1_total_chains <= 1
        || meta.assembly1_homomer_copies >= meta.assembly1_total_chains
    {
        return AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer;
    }
    if chain_has_cross_species_assembly1_partner_in_view(p3d_view, meta_idx, chain_id, tax_reader) {
        AssemblyPartnerSpeciesClass::CrossSpeciesHeteromer
    } else {
        AssemblyPartnerSpeciesClass::SameSpeciesHeteromer
    }
}

/// Zero-copy, stack-only predicate returning `true` iff `chain_id` participates in a `PV3DASM2`
/// Biological Assembly 1 heteromer containing at least one sibling chain from a different canonical
/// species (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
///
/// Guarantees:
/// - $O(1)$ fast-exit (`false`) on monomers, unannotated chains, and pure homomers
///   (`assembly1_homomer_copies >= assembly1_total_chains`).
/// - Bounded `<= 128` op scan with zero heap allocation on heteromers.
/// - Fail-safe `false` whenever `chain_id` or a partner lacks a non-zero `TaxId`.
#[cfg(test)]
#[must_use]
pub fn chain_has_cross_species_assembly1_partner(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    chain_id: P3dChainId,
    tax_reader: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> bool {
    let p3d_view = p3d_reader.index_view();
    chain_has_cross_species_assembly1_partner_in_view(
        &p3d_view,
        p3d_reader.metadata(),
        chain_id,
        tax_reader,
    )
}

/// Maximum quantized experimental resolution (`2.20 Å` = `220` hundredths) admitting
/// unambiguous atomic disulfide authority without triggering cryo-EM disulfide twilight
/// abstention (`pvault_3d::hse::disulfide_geom::CRYOEM_DISULFIDE_TWILIGHT_MIN_RES_A = 2.20`;
/// `INV-W14A-DISULFIDE-RES-RANK-5`).
pub const DISULFIDE_TWILIGHT_RESOLUTION_MAX_HUNDREDTHS: u16 = 220;

/// Closed 1-byte experimental disulfide-resolution authority tier
/// (`AtomicUnambiguous (0) < TwilightOrLower (1)`) separating `<= 2.20 Å` atomic-resolution
/// experimental structures (strict covalent disulfide authority) from `> 2.20 Å` twilight-zone
/// cryo-EM/crystal structures, NMR ensembles (`res_hundredths == 0`), predicted models, and
/// exogenous/non-Assembly-1 chains demoted under `PreferSameSpeciesOrMonomer`
/// (`INV-W14A-DISULFIDE-RES-RANK-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DisulfideResolutionTier {
    /// Experimental structure with finite resolution `0 < res <= 2.20 Å`.
    AtomicUnambiguous = 0,
    /// Experimental `> 2.20 Å` twilight/low-res, NMR/unannotated (`0`), predicted model, or
    /// exogenous/non-Assembly-1 chain demoted under `PreferSameSpeciesOrMonomer`.
    TwilightOrLower = 1,
}

const _: () = assert!(core::mem::size_of::<DisulfideResolutionTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfideResolutionTier>>() == 1);

impl DisulfideResolutionTier {
    #[inline]
    #[must_use]
    pub const fn from_modality_resolution(is_experimental: bool, res_hundredths: u16) -> Self {
        if is_experimental
            && res_hundredths > 0
            && res_hundredths <= DISULFIDE_TWILIGHT_RESOLUTION_MAX_HUNDREDTHS
        {
            Self::AtomicUnambiguous
        } else {
            Self::TwilightOrLower
        }
    }
}

/// Closed 1-byte exact wild-type tier (`ExactWt (0) < NonExact (1)`) separating `100%`-WT
/// structures from `< 100%` mutant/homolog templates ahead of holo-ligand and partner-species
/// tiers (`INV-CORE-WT-RANK-1`, `INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExactWtTier {
    ExactWt = 0,
    NonExact = 1,
}

const _: () = assert!(core::mem::size_of::<ExactWtTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExactWtTier>>() == 1);

impl ExactWtTier {
    #[inline]
    #[must_use]
    pub const fn from_pct_id(pct_id: u8) -> Self {
        if pct_id >= 100 {
            Self::ExactWt
        } else {
            Self::NonExact
        }
    }
}

/// Canonical 8-tier structural authority equivalence class strictly preceding
/// `assembly_partner_species_class` inside [`TemplateRankKey`] (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`,
/// `INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-CORE-WT-RANK-1`, `INV-W14A-DISULFIDE-RES-RANK-5`).
///
/// Shared as the single source of truth across Phase-A [`TemplateRankKey`], Phase-B
/// `MonomerNoveltyHitRankKey`, Stage-5 `MonomerNoveltyRank`, and Phase-C
/// `reconcile_solved_primary_template`, placing [`TemplateCoverageTier`] above
/// [`StructuralAccuracyTier`], [`DisulfideResolutionTier`] strictly after completeness tiers and
/// immediately ahead of [`ExactWtTier`], and [`ExactWtTier`] ahead of
/// `assembly_partner_species_class`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PreSpeciesAuthorityTier {
    pub identity_tier: TemplateIdentityTier,
    pub coverage_tier: TemplateCoverageTier,
    pub accuracy_tier: StructuralAccuracyTier,
    pub target_completeness_tier: TargetCompletenessTier,
    pub folded_core_complete_tier: FoldedCoreCompleteTier,
    pub bidirectional_complete_tier: BidirectionalCompleteTier,
    pub disulfide_resolution_tier: DisulfideResolutionTier,
    pub exact_wt_tier: ExactWtTier,
}

impl PreSpeciesAuthorityTier {
    /// Returns `true` iff every authority tier strictly preceding `exact_wt_tier` (fields 1–7,
    /// including [`DisulfideResolutionTier`]) matches `other` identically. Used by branch-and-bound
    /// identity-mismatch prefilters so a `<= 2.20 Å` candidate is never falsely pruned against a
    /// `> 2.20 Å` twilight incumbent (`INV-W14A-DISULFIDE-RES-RANK-5`).
    #[inline]
    #[must_use]
    pub const fn matches_above_exact_wt(self, other: Self) -> bool {
        (self.identity_tier as u8 == other.identity_tier as u8)
            && (self.coverage_tier as u8 == other.coverage_tier as u8)
            && (self.accuracy_tier as u8 == other.accuracy_tier as u8)
            && (self.target_completeness_tier as u8 == other.target_completeness_tier as u8)
            && (self.folded_core_complete_tier as u8 == other.folded_core_complete_tier as u8)
            && (self.bidirectional_complete_tier as u8 == other.bidirectional_complete_tier as u8)
            && (self.disulfide_resolution_tier as u8 == other.disulfide_resolution_tier as u8)
    }
}

/// Canonical monomer template authority tuple shared identically across Phase A
/// ([`TemplateRankKey`]), Phase B (`MonomerNoveltyHitRankKey`), Stage 5 (`MonomerNoveltyRank`),
/// and Phase C (`monomer_cross_species_blocks_shared_promotion`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonomerAuthorityTier {
    pub pre_species: PreSpeciesAuthorityTier,
    pub partner_species_class: AssemblyPartnerSpeciesClass,
}

/// Shared post-authority identity, coverage, resolution, and biological-holo tie-breaker tuple
/// embedded directly inside [`TemplateRankKey`] and shared identically across Phase A, Phase B
/// (`MonomerNoveltyHitRankKey`), Stage 5 (`MonomerNoveltyRank`), and Phase C (`INV-W4C-RANK-SSOT-1`).
///
/// Places continuous `neg_pct_id_1d` immediately after [`MonomerAuthorityTier`], followed by
/// bidirectional completeness (`neg_min_bidir_cov_pct`, `neg_cov_pct`) strictly ahead of sub-tier
/// `resolution_hundredths_key` and [`BioHoloPriority`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TemplatePostIdentityTieKey {
    pub neg_pct_id_1d: core::cmp::Reverse<u8>,
    pub neg_min_bidir_cov_pct: core::cmp::Reverse<u8>,
    pub neg_cov_pct: core::cmp::Reverse<u8>,
    pub resolution_hundredths_key: u16,
    pub bio_holo_priority: BioHoloPriority,
}

#[derive(Copy, Clone, Debug)]
struct TemplateRankAssembleInput {
    is_experimental: bool,
    res_hundredths: u16,
    mean_plddt: Option<u8>,
    bio_holo_priority: BioHoloPriority,
    source_rank: u8,
    secondary_quality_key: u16,
    pct_id_1d: u8,
    aligned_aa: u16,
    effective_cov_pct: u8,
    cov_target_pct: u8,
    neg_tm_milli: u16,
    chain_id: u32,
}

/// Deterministic, dimensionally homogeneous lexicographic priority key for 3D structural template
/// selection across `.p3d` join resolution, construct audits, and Stage-5 structural fallback
/// (`INV-3D-TEMPLATE-TIER-RANK-1`, `P0-3a`, `P1-4`, `INV-3D-MONOMER-EXOGENOUS-GUARD-1`,
/// `INV-CORE-WT-RANK-1`, `INV-W4C-RANK-SSOT-1`).
///
/// Lower keys compare better. Physically embeds [`MonomerAuthorityTier`] followed directly by
/// [`TemplatePostIdentityTieKey`] so Phase A, Phase B, Stage 5, and Phase C share one canonical
/// total order where coverage (`neg_min_bidir_cov_pct`, `neg_cov_pct`) strictly precedes sub-tier
/// `resolution_hundredths_key` and [`BioHoloPriority`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TemplateRankKey {
    /// Canonical 7-tier pre-species structural authority + Biological Assembly 1 partner-species class.
    pub authority: MonomerAuthorityTier,
    /// Canonical post-authority identity, coverage, sub-tier resolution, and bio-holo tie-breaker.
    pub tie: TemplatePostIdentityTieKey,
    /// Dataset priority (`WwPdb (0) < AfdbSwissProt (1) < ...`).
    pub source_rank: u8,
    /// Modality-pure quality tie-breaker: positive `mean_b_factor_half` (`1..=255`) or `u16::MAX`
    /// for experimental chains; `100 - mean_plddt` (`0..=100`) or `u16::MAX` for predicted chains.
    pub secondary_quality_key: u16,
    /// Dimensionless structural-alignment tie-breaker (`1000 - tm_milli` in `0..=1000` when from
    /// a structural search hit with finite `tm_score`, or `u16::MAX` otherwise).
    pub neg_tm_milli: u16,
    /// Deterministic `P3dChainId` tie-breaker.
    pub chain_id: u32,
}

impl TemplateRankKey {
    /// Returns `true` iff this template originates from an experimental PDB/EM/NMR structure.
    #[inline]
    #[must_use]
    pub const fn is_experimental(self) -> bool {
        self.authority.pre_species.accuracy_tier.is_experimental()
    }

    /// Extracts the canonical 7-tier pre-species structural authority tuple strictly preceding
    /// `partner_species_class` (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`, `INV-CORE-WT-RANK-1`).
    #[inline]
    #[must_use]
    pub const fn pre_species_authority_tier(self) -> PreSpeciesAuthorityTier {
        self.authority.pre_species
    }

    /// Extracts the canonical monomer template authority tuple shared across Phase A, Phase B,
    /// Stage 5, and Phase C (`PreSpeciesAuthorityTier` -> `AssemblyPartnerSpeciesClass`).
    #[inline]
    #[must_use]
    pub const fn monomer_authority_tier(self) -> MonomerAuthorityTier {
        self.authority
    }

    /// Extracts the canonical post-authority identity, coverage, resolution, and bio-holo
    /// tie-breaker tuple.
    #[inline]
    #[must_use]
    pub const fn post_identity_tie_key(self) -> TemplatePostIdentityTieKey {
        self.tie
    }

    #[inline]
    #[must_use]
    const fn assemble(input: TemplateRankAssembleInput) -> Self {
        let clamped_id = if input.pct_id_1d > 100 {
            100
        } else {
            input.pct_id_1d
        };
        let clamped_cov = if input.effective_cov_pct > 100 {
            100
        } else {
            input.effective_cov_pct
        };
        let clamped_target = if input.cov_target_pct > 100 {
            100
        } else {
            input.cov_target_pct
        };
        let min_bidir = if clamped_cov < clamped_target {
            clamped_cov
        } else {
            clamped_target
        };
        let (accuracy_tier, resolution_hundredths_key) =
            StructuralAccuracyTier::from_modality_quality(
                input.is_experimental,
                input.res_hundredths,
                input.mean_plddt,
            );
        Self {
            authority: MonomerAuthorityTier {
                pre_species: PreSpeciesAuthorityTier {
                    identity_tier: TemplateIdentityTier::from_pct_id(clamped_id),
                    coverage_tier: TemplateCoverageTier::from_aligned_and_pct(
                        input.aligned_aa,
                        clamped_cov,
                    ),
                    accuracy_tier,
                    target_completeness_tier: TargetCompletenessTier::from_pct(clamped_target),
                    folded_core_complete_tier: FoldedCoreCompleteTier::from_pct(clamped_cov),
                    bidirectional_complete_tier: BidirectionalCompleteTier::from_min_pct(min_bidir),
                    disulfide_resolution_tier: DisulfideResolutionTier::from_modality_resolution(
                        input.is_experimental,
                        input.res_hundredths,
                    ),
                    exact_wt_tier: ExactWtTier::from_pct_id(clamped_id),
                },
                partner_species_class: AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer,
            },
            tie: TemplatePostIdentityTieKey {
                neg_pct_id_1d: core::cmp::Reverse(clamped_id),
                neg_min_bidir_cov_pct: core::cmp::Reverse(min_bidir),
                neg_cov_pct: core::cmp::Reverse(clamped_cov),
                resolution_hundredths_key,
                bio_holo_priority: input.bio_holo_priority,
            },
            source_rank: input.source_rank,
            secondary_quality_key: input.secondary_quality_key,
            neg_tm_milli: input.neg_tm_milli,
            chain_id: input.chain_id,
        }
    }

    /// Constructs a zero-copy `TemplateRankKey` directly from `P3dPinnedIndexView::soa_3d()` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn from_p3d_chain_in_view(
        cid: P3dChainId,
        p3d_view: &P3dPinnedIndexView<'_>,
        pct_id_1d: u8,
        aligned_aa: u16,
        effective_cov_pct: u8,
        cov_target_pct: u8,
    ) -> Self {
        let c_idx = cid.get() as usize;
        let soa = p3d_view.soa_3d();
        let src = soa.source(c_idx).unwrap_or(StructureSource::AfdbSwissProt);
        let is_experimental = src.is_experimental();
        let res_hundredths = if is_experimental {
            soa.resolution_hundredths_at(c_idx)
        } else {
            0
        };
        let bio_holo_priority = if is_experimental {
            BioHoloPriority::from_experimental_cofactors_iter(
                true,
                soa.chain_ligand_entries_iter(c_idx).map(|e| e.code),
            )
        } else {
            BioHoloPriority::ApoOrInhibitorOnly
        };
        let q0 = soa.mean_plddt_q(c_idx);
        let mean_plddt = (!is_experimental && q0 <= 100).then_some(q0);
        let secondary_quality_key = if is_experimental {
            if q0 == 0 { u16::MAX } else { u16::from(q0) }
        } else if q0 <= 100 {
            u16::from(100 - q0)
        } else {
            u16::MAX
        };
        Self::assemble(TemplateRankAssembleInput {
            is_experimental,
            res_hundredths,
            mean_plddt,
            bio_holo_priority,
            source_rank: src.priority_rank(),
            secondary_quality_key,
            pct_id_1d,
            aligned_aa,
            effective_cov_pct,
            cov_target_pct,
            neg_tm_milli: u16::MAX,
            chain_id: cid.get(),
        })
    }

    /// Constructs a `TemplateRankKey` for a Stage-5 [`P3dStructuralSearchHitDto`], consulting
    /// `p3d_view` when available for exact modality-pure metadata.
    #[inline]
    #[must_use]
    pub fn from_structural_hit(
        hit: &P3dStructuralSearchHitDto,
        p3d_view: Option<&P3dPinnedIndexView<'_>>,
        aligned_aa: u16,
        effective_cov_pct: u8,
        cov_target_pct: u8,
    ) -> Self {
        let view_cid = p3d_view
            .and_then(|v| P3dChainId::new(hit.chain_id).filter(|&c| v.chain_entry(c).is_some()));
        let clamped_id = hit.pct_id_1d.min(100);
        let clamped_cov = effective_cov_pct.min(100);
        let clamped_target = cov_target_pct.min(100);
        let neg_tm_milli = quantize_neg_tm_milli(hit.tm_score);
        if let (Some(v), Some(cid)) = (p3d_view, view_cid) {
            let mut key = Self::from_p3d_chain_in_view(
                cid,
                v,
                clamped_id,
                aligned_aa,
                clamped_cov,
                clamped_target,
            );
            key.neg_tm_milli = neg_tm_milli;
            return key;
        }
        let is_experimental = StructureSource::is_experimental_label(&hit.source);
        let source_rank = if is_experimental {
            StructureSource::WwPdb.priority_rank()
        } else {
            StructureSource::AfdbSwissProt.priority_rank()
        };
        let res_hundredths = if is_experimental {
            quantize_resolution_angstroms(hit.resolution_angstroms)
        } else {
            0
        };
        let mean_plddt = (!is_experimental)
            .then_some(hit.mean_plddt)
            .flatten()
            .filter(|&p| p <= 100);
        let secondary_quality_key = if is_experimental {
            quantize_mean_bfactor_half(hit.mean_b_factor)
        } else {
            mean_plddt.map_or(u16::MAX, |p| u16::from(100 - p))
        };
        Self::assemble(TemplateRankAssembleInput {
            is_experimental,
            res_hundredths,
            mean_plddt,
            bio_holo_priority: BioHoloPriority::ApoOrInhibitorOnly,
            source_rank,
            secondary_quality_key,
            pct_id_1d: clamped_id,
            aligned_aa,
            effective_cov_pct: clamped_cov,
            cov_target_pct: clamped_target,
            neg_tm_milli,
            chain_id: hit.chain_id,
        })
    }

    /// Single SSOT constructor for Phase-B and Stage-5 novelty hit ranking, combining
    /// [`Self::from_structural_hit`] (with `hit.aln_len`, `hit.cov_query`, `hit.cov_target`) and
    /// optional [`TemplateRankingPolicy`] resolution (`INV-W4C-RANK-SSOT-1`).
    #[inline]
    #[must_use]
    pub fn from_novelty_structural_hit(
        hit: &P3dStructuralSearchHitDto,
        p3d_view: Option<&P3dPinnedIndexView<'_>>,
        policy: Option<TemplateRankingPolicy<'_>>,
    ) -> Self {
        let base = Self::from_structural_hit(
            hit,
            p3d_view,
            u16::try_from(hit.aln_len).unwrap_or(u16::MAX),
            hit.cov_query,
            hit.cov_target,
        );
        match (P3dChainId::new(hit.chain_id), p3d_view) {
            (Some(cid), Some(view)) => base.with_optional_ranking_policy_in_view(cid, view, policy),
            (Some(cid), None) => base.with_optional_ranking_policy(cid, policy),
            (None, _) => base,
        }
    }

    /// Constructs a `TemplateRankKey` from an already-loaded [`PrecomputedCluster3d`] and its
    /// projected construct `(pct_id_1d, aligned_aa, effective_cov_pct, cov_target_pct)`.
    #[inline]
    #[must_use]
    pub fn from_precomputed_3d(
        p3d_ctx: &PrecomputedCluster3d,
        pct_id_1d: u8,
        aligned_aa: u16,
        effective_cov_pct: u8,
        cov_target_pct: u8,
    ) -> Self {
        let src = p3d_ctx
            .resolved_3d
            .structure_source
            .unwrap_or(StructureSource::AfdbSwissProt);
        let is_experimental = src.is_experimental();
        let res_hundredths = if is_experimental {
            quantize_resolution_angstroms(p3d_ctx.resolved_3d.resolution_angstroms)
        } else {
            0
        };
        let bio_holo_priority = BioHoloPriority::from_experimental_cofactors(
            is_experimental,
            &p3d_ctx.resolved_3d.bound_cofactors,
        );
        let mean_plddt = (!is_experimental)
            .then_some(p3d_ctx.resolved_3d.mean_plddt)
            .flatten()
            .filter(|&p| p <= 100);
        let secondary_quality_key = if is_experimental {
            quantize_mean_bfactor_half(p3d_ctx.resolved_3d.mean_b_factor)
        } else {
            mean_plddt.map_or(u16::MAX, |p| u16::from(100 - p))
        };
        let chain_id_raw = match p3d_ctx.resolved_3d.source {
            EnsembleResolutionSource::LinkedStructureVault { chain_id } => chain_id.get(),
            EnsembleResolutionSource::InlineStructure => u32::MAX,
        };
        Self::assemble(TemplateRankAssembleInput {
            is_experimental,
            res_hundredths,
            mean_plddt,
            bio_holo_priority,
            source_rank: src.priority_rank(),
            secondary_quality_key,
            pct_id_1d,
            aligned_aa,
            effective_cov_pct,
            cov_target_pct,
            neg_tm_milli: u16::MAX,
            chain_id: chain_id_raw,
        })
    }

    /// Re-projects the identity and coverage fields of an already-built [`TemplateRankKey`] in
    /// $O(1)$ arithmetic while preserving all per-chain `.p3d` metadata, resolution,
    /// and assembly-partner species classification (`INV-L6-RESOLVE-RANK-4`).
    #[inline]
    #[must_use]
    pub const fn with_coverage_and_identity(
        mut self,
        pct_id_1d: u8,
        aligned_aa: u16,
        effective_cov_pct: u8,
        cov_target_pct: u8,
    ) -> Self {
        let clamped_id = if pct_id_1d > 100 { 100 } else { pct_id_1d };
        let clamped_cov = if effective_cov_pct > 100 {
            100
        } else {
            effective_cov_pct
        };
        let clamped_target = if cov_target_pct > 100 {
            100
        } else {
            cov_target_pct
        };
        let min_bidir = if clamped_cov <= clamped_target {
            clamped_cov
        } else {
            clamped_target
        };
        self.authority.pre_species.identity_tier = TemplateIdentityTier::from_pct_id(clamped_id);
        self.authority.pre_species.coverage_tier =
            TemplateCoverageTier::from_aligned_and_pct(aligned_aa, clamped_cov);
        self.authority.pre_species.target_completeness_tier =
            TargetCompletenessTier::from_pct(clamped_target);
        self.authority.pre_species.folded_core_complete_tier =
            FoldedCoreCompleteTier::from_pct(clamped_cov);
        self.authority.pre_species.bidirectional_complete_tier =
            BidirectionalCompleteTier::from_min_pct(min_bidir);
        self.authority.pre_species.exact_wt_tier = ExactWtTier::from_pct_id(clamped_id);
        self.tie.neg_pct_id_1d = core::cmp::Reverse(clamped_id);
        self.tie.neg_min_bidir_cov_pct = core::cmp::Reverse(min_bidir);
        self.tie.neg_cov_pct = core::cmp::Reverse(clamped_cov);
        self
    }

    /// Assigns `partner_species_class` while atomically maintaining
    /// `INV-3D-MONOMER-EXOGENOUS-GUARD-1` and `INV-W14A-DISULFIDE-RES-RANK-5`: demoting
    /// `disulfide_resolution_tier` to `TwilightOrLower` for
    /// `NonAssembly1AsuCopy | CrossSpeciesHeteromer` chains so exogenous or non-Assembly-1
    /// structures never outrank clean native monomers on resolution alone.
    #[inline]
    #[must_use]
    pub const fn with_partner_species_class(
        mut self,
        species_class: AssemblyPartnerSpeciesClass,
    ) -> Self {
        self.authority.partner_species_class = species_class;
        if matches!(
            species_class,
            AssemblyPartnerSpeciesClass::NonAssembly1AsuCopy
                | AssemblyPartnerSpeciesClass::CrossSpeciesHeteromer
        ) {
            self.authority.pre_species.disulfide_resolution_tier =
                DisulfideResolutionTier::TwilightOrLower;
        }
        self
    }

    /// Applies an optional monomer assembly-partner preference using a caller-pinned
    /// [`P3dPinnedIndexView`] (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`, `INV-L6-RESOLVE-RANK-4`,
    /// `INV-W9-TEMPLATE-RANK-ISOLATION-6`).
    ///
    /// For `UnresolvedSidechainLowResExperimental` (`> 3.50 Å`, static `.p3d` metadata), keeps
    /// `partner_species_class = SameSpeciesOrMonomer` so coverage/resolution/TM dominate cleanly
    /// while preserving strict `Ord` transitivity and `lb_key <= exact_key` admissibility.
    #[inline]
    #[must_use]
    pub fn with_ranking_policy_in_view(
        self,
        cid: P3dChainId,
        p3d_view: &P3dPinnedIndexView<'_>,
        policy: TemplateRankingPolicy<'_>,
    ) -> Self {
        if policy.monomer_pref == MonomerAssemblyPreference::PreferSameSpeciesOrMonomer
            && self.is_experimental()
            && self.authority.pre_species.accuracy_tier
                != StructuralAccuracyTier::UnresolvedSidechainLowResExperimental
        {
            let species_class = classify_assembly1_partner_species_in_view(
                p3d_view,
                policy.p3d_reader.metadata(),
                cid,
                policy.tax_reader,
            );
            return self.with_partner_species_class(species_class);
        }
        self
    }

    /// Convenience pinned-view sibling of [`Self::with_optional_ranking_policy`].
    #[inline]
    #[must_use]
    pub fn with_optional_ranking_policy_in_view(
        self,
        cid: P3dChainId,
        p3d_view: &P3dPinnedIndexView<'_>,
        policy: Option<TemplateRankingPolicy<'_>>,
    ) -> Self {
        match policy {
            Some(p) => self.with_ranking_policy_in_view(cid, p3d_view, p),
            None => self,
        }
    }

    /// Applies an optional monomer assembly-partner preference (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
    ///
    /// Deterministic per-chain property: applying it identically to both branch-and-bound lower-bound
    /// keys and exact keys preserves `lb_key <= exact_key`.
    #[inline]
    #[must_use]
    pub fn with_ranking_policy(self, cid: P3dChainId, policy: TemplateRankingPolicy<'_>) -> Self {
        if policy.monomer_pref != MonomerAssemblyPreference::PreferSameSpeciesOrMonomer
            || !self.is_experimental()
        {
            return self;
        }
        let p3d_view = policy.p3d_reader.index_view();
        self.with_ranking_policy_in_view(cid, &p3d_view, policy)
    }

    /// Convenience sibling of [`Self::with_ranking_policy`] for call sites where the `.p3d` vault
    /// reader may be absent.
    #[inline]
    #[must_use]
    pub fn with_optional_ranking_policy(
        self,
        cid: P3dChainId,
        policy: Option<TemplateRankingPolicy<'_>>,
    ) -> Self {
        match policy {
            Some(p) => self.with_ranking_policy(cid, p),
            None => self,
        }
    }
}

/// Deterministic $O(1)$ zero-copy metadata rank key for selecting at most one parallel AFDB /
/// predicted disorder authority chain when the primary template is experimental
/// (`INV-3D-DUAL-TRACK-DISORDER-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AfdbDisorderRankKey {
    pub not_afdb_source: bool,
    pub coverage_tier: TemplateCoverageTier,
    pub span_len_diff: u16,
    pub neg_mean_plddt: u8,
    pub chain_id: u32,
}

impl AfdbDisorderRankKey {
    /// Builds an $O(1)$ rank key for a non-experimental `.p3d` chain relative to `construct_len`.
    #[inline]
    #[must_use]
    pub fn from_p3d_chain_in_view(
        cid: P3dChainId,
        p3d_view: &P3dPinnedIndexView<'_>,
        construct_len: u16,
    ) -> Self {
        let c_idx = cid.get() as usize;
        let soa = p3d_view.soa_3d();
        let src = soa.source(c_idx).unwrap_or(StructureSource::AfdbSwissProt);
        let span_len = p3d_view.chains().get(c_idx).map_or(0, |e| e.span_len);
        let cov_pct = ratio_pct_u8(u32::from(span_len), u32::from(construct_len));
        let mean_p = soa.mean_plddt_q(c_idx);
        let neg_mean_plddt = if mean_p <= 100 { 100 - mean_p } else { 255 };
        Self {
            not_afdb_source: !src.is_afdb(),
            coverage_tier: TemplateCoverageTier::from_aligned_and_pct(span_len, cov_pct),
            span_len_diff: span_len.abs_diff(construct_len),
            neg_mean_plddt,
            chain_id: cid.get(),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawChainWindowInput<'a> {
    pub chain_id: P3dChainId,
    pub full_len: u16,
    pub raw_span_start: u16,
    pub is_experimental: bool,
    pub chain_gap_runs: &'a [pvault_core::types::PolymerGapRun],
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CanonicalChainWindow {
    pub atom_start_0based: u16,
    pub atom_len: u16,
    pub canonical_origin_0based: u16,
}

impl CanonicalChainWindow {
    #[inline]
    #[must_use]
    pub(crate) const fn atom_range(self) -> core::ops::Range<usize> {
        let s = self.atom_start_0based as usize;
        s..(s + self.atom_len as usize)
    }
}

struct DomainChainEnvelopeAcc {
    min_c_start: usize,
    max_c_end: usize,
    min_expected_canon0: usize,
    anchor_expected_canon0: usize,
    anchor_poly_start: usize,
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct AccessionServiceRankKey {
    unjoined_fallback: bool,
    kind_mismatch: bool,
    match_tier: u8,
}

type SharedP3dReader = std::sync::Arc<
    pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
>;

/// Orders borrowed `&VaultService` handles for accession-based 3D/3Di resolution so
/// `FullLengthProtein` vaults precede `DomainSlice` vaults whenever `acc` carries no explicit
/// `/s1-e1` domain range, while prioritizing vaults with an active 1D or `.p3djoin` match ahead of
/// unjoined raw `.p3d` fallbacks (`INV-3DI-QUERY-CERTIFIED-FIRST-1`).
#[must_use]
pub fn order_service_refs_for_accession<'a, S: VaultStorage>(
    targets: &[&'a VaultService<S>],
    acc: &str,
) -> Vec<&'a VaultService<S>> {
    if targets.len() <= 1 {
        return targets.to_vec();
    }
    let trimmed = acc.trim();
    let prefer_full_length = AccessionDomainQuery::parse(trimmed)
        .domain_range_1based
        .is_none();
    let mut cached_p3d_cid: Option<(&SharedP3dReader, Option<P3dChainId>)> = None;
    let mut keyed = Vec::with_capacity(targets.len());
    for &svc in targets {
        let is_full =
            svc.reader().entity_kind() == pvault_core::types::VaultEntityKind::FullLengthProtein;
        let tier = if svc.has_primary_1d_accession_match(trimmed) {
            0u8
        } else {
            let cid_opt = svc.structure_vault().and_then(|p3d| {
                if let Some((prev_p3d, prev_cid)) = cached_p3d_cid
                    && std::sync::Arc::ptr_eq(prev_p3d, p3d)
                {
                    return prev_cid;
                }
                let resolved_cid = p3d.resolve_primary_chain_id_for_selector(trimmed);
                cached_p3d_cid = Some((p3d, resolved_cid));
                resolved_cid
            });
            if cid_opt.is_some_and(|cid| {
                svc.p3d_join_bitmaps()
                    .is_some_and(|j| j.primary_entry_for_chain(cid).is_some())
            }) {
                1u8
            } else {
                2u8
            }
        };
        keyed.push((
            AccessionServiceRankKey {
                unjoined_fallback: tier == 2,
                kind_mismatch: is_full != prefer_full_length,
                match_tier: tier,
            },
            svc,
        ));
    }
    keyed.sort_by_key(|&(k, _)| k);
    keyed.into_iter().map(|(_, svc)| svc).collect()
}

/// Orders multi-vault `(name, VaultService)` targets for accession-based 3D geometry and PDB export
/// so `FullLengthProtein` vaults precede `DomainSlice` vaults whenever `acc` carries no explicit
/// `/s1-e1` domain range, while prioritizing vaults with an active 1D or `.p3djoin` match ahead of
/// unjoined raw `.p3d` fallbacks.
#[must_use]
pub fn order_services_for_accession<'a, S: VaultStorage>(
    targets: &'a [(String, VaultService<S>)],
    acc: &str,
) -> Vec<&'a VaultService<S>> {
    let refs: Vec<&'a VaultService<S>> = targets.iter().map(|(_, s)| s).collect();
    order_service_refs_for_accession(&refs, acc)
}

/// Filters crystallographic solvents, buffers, and `BioLiP2` 463-code artifact ligands out of
/// `bound_cofactors` and clears `cofactor_contact_positions` when no biological ligands remain
/// (`INV-5`).
#[inline]
#[must_use]
pub fn filter_biological_cofactors(
    mut bound_cofactors: Vec<pvault_core::types::CofactorCode>,
    mut contact_positions: Vec<u16>,
) -> (Vec<pvault_core::types::CofactorCode>, Vec<u16>) {
    bound_cofactors.retain(|c| !c.is_non_biological_hetatm());
    if bound_cofactors.is_empty() {
        contact_positions.clear();
    }
    (bound_cofactors, contact_positions)
}

impl<S: VaultStorage> VaultService<S> {
    #[inline]
    fn into_resolved_sequence_ensemble_3d(
        resolved: pvault_storage::p3d::ResolvedP3dChain,
    ) -> ResolvedSequenceEnsemble3D {
        let resolution_angstroms = resolved.resolution.map(ExperimentalResolution::angstroms);
        let (bound_cofactors, cofactor_contact_positions) = filter_biological_cofactors(
            resolved.bound_cofactors,
            resolved.cofactor_contact_positions,
        );
        ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault {
                chain_id: resolved.chain_id,
            },
            chain_residues: resolved.residues,
            ensemble: resolved.ensemble,
            states_3di: Some(resolved.states_3di),
            span: Some(resolved.span),
            full_chain_len: Some(resolved.full_chain_len),
            termini: resolved.termini,
            ref_segments: resolved.ref_segments,
            seqres_n_lead: resolved.seqres_n_lead,
            seqres_c_tail: resolved.seqres_c_tail,
            mean_plddt: resolved.mean_plddt,
            mean_b_factor: resolved.mean_b_factor,
            resolution_angstroms,
            primary_accession: Some(resolved.accession),
            secondary_accession: resolved.secondary_accession,
            structure_source: Some(resolved.source),
            license: Some(resolved.license),
            bound_cofactors,
            cofactor_contact_positions,
            ligand_contacts: resolved.ligand_contacts,
            disulfide_pairs: resolved.disulfide_pairs,
            interchain_disulfide_positions: resolved.interchain_disulfide_positions,
        }
    }

    /// Resolves `chain_id` to its primary `.pvault` [`SeqId`] in $O(1)$ (`~2 ns`) via co-indexed identity
    /// or `.p3djoin`'s `chain_to_seq_id` reverse map (`INV-P3DJOIN-BIDIRECTIONAL`).
    #[inline]
    #[must_use]
    pub fn seq_id_for_p3d_chain(&self, chain_id: P3dChainId) -> Option<SeqId> {
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            return join_idx.seq_id_for_chain(chain_id);
        }
        if self.is_coindexed_p3d() {
            let sid = SeqId::new(chain_id.get())?;
            return self.reader.seq_entry(sid).map(|_| sid);
        }
        None
    }

    /// Resolves `seq_id` to its highest-priority [`P3dJoinEntry`] via $O(\log K)$ binary search (`~20 ns`)
    /// over `.p3djoin`'s sorted `(pvault_seq_id, chain_id)` table (`INV-P3DJOIN-POINT-RESOLVE`).
    #[inline]
    #[must_use]
    pub fn resolve_p3d_chain_for_seq(&self, seq_id: SeqId) -> Option<P3dJoinEntry> {
        let p3d = self.structure_vault.as_ref()?;
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let raw_id = seq_id.get();
            let start = join_idx.seq_to_chain.partition_point_seq_id(raw_id);
            let first = join_idx.seq_to_chain.entry_at(start)?;
            if first.pvault_seq_id != raw_id {
                return None;
            }
            let second = join_idx.seq_to_chain.entry_at(start + 1);
            if second.is_none_or(|e| e.pvault_seq_id != raw_id) {
                return Some(first);
            }
            let target_len = self.reader.seq_entry(seq_id).map(|e| e.seq_len);
            let p3d_view = p3d.index_view();
            let acc_owned = (self.reader.entity_kind() == VaultEntityKind::FullLengthProtein)
                .then(|| self.reader.metadata().get_accession(seq_id).ok())
                .flatten();
            let ref_target = acc_owned
                .as_deref()
                .map(AccessionDomainQuery::parse)
                .filter(|pa| pa.domain_range_1based.is_none())
                .map_or(RefSegmentTarget::PrimaryAccession, |pa| {
                    RefSegmentTarget::AccessionOrPrimary(pa.bare_accession)
                });
            let mut best = first;
            let mut best_key = (
                u8::from(!first.is_exact_1d_equiv()),
                p3d_view.chain_priority_key_for_target(first.chain_id, target_len, ref_target),
            );
            let mut idx = start + 1;
            while let Some(cand) = join_idx.seq_to_chain.entry_at(idx) {
                if cand.pvault_seq_id != raw_id {
                    break;
                }
                let key = (
                    u8::from(!cand.is_exact_1d_equiv()),
                    p3d_view.chain_priority_key_for_target(cand.chain_id, target_len, ref_target),
                );
                if key < best_key {
                    best = cand;
                    best_key = key;
                }
                idx += 1;
            }
            return Some(best);
        }
        if self.is_coindexed_p3d() {
            let cid = P3dChainId::new(seq_id.get())?;
            let entry = p3d.index_view().chain_entry(cid)?;
            if entry.span_len == 0 {
                return None;
            }
            return Some(P3dJoinEntry::anchored(seq_id.get(), cid, 0, entry.span_len));
        }
        None
    }

    #[inline]
    pub(crate) fn explicit_canonical_domain_for_seq(
        &self,
        seq_id: SeqId,
    ) -> Option<(core::num::NonZeroU16, core::num::NonZeroU16)> {
        let acc = self.reader.metadata().get_accession(seq_id).ok()?;
        AccessionDomainQuery::parse(&acc).domain_range_1based
    }

    fn try_slice_join_entry_chain(
        entry: P3dJoinEntry,
        mut resolved: pvault_storage::p3d::ResolvedP3dChain,
        explicit_domain: Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
    ) -> Option<ResolvedSequenceEnsemble3D> {
        let full_len = resolved.span.len();
        let s0 = usize::from(entry.chain_start_0based);
        let e0 = s0.saturating_add(usize::from(entry.chain_atom_len));
        if entry.chain_atom_len == 0 || e0 > full_len {
            return None;
        }
        if (s0..e0) != (0..full_len) && !resolved.slice_to_range(s0..e0) {
            return None;
        }
        if let Some((s1, _)) = explicit_domain {
            if !resolved.set_canonical_origin_0based(entry.canonical_origin_0based(s1.get() - 1)) {
                return None;
            }
        } else if (resolved.source.is_experimental() || entry.seq_start_0based > 0)
            && !resolved.set_canonical_origin_0based(entry.seq_start_0based)
        {
            return None;
        }
        Some(Self::into_resolved_sequence_ensemble_3d(resolved))
    }

    /// Resolves the 3D conformational ensemble and precomputed `3Di` state sequence for `seq_id`
    /// exclusively from the attached `.p3d` Structural Vault (`INV-AUTHENTIC-3D-ONLY`, `INV-P3DJOIN-POINT-RESOLVE`).
    ///
    /// Strictly enforces [`ChimericResolutionPolicy::LinearSingleSegment`] so linear consumers
    /// (`export_sequence_pdb`, construct audits, `overview`, `search_3di`) never receive a raw
    /// multi-segment chimeric chain.
    pub fn resolve_sequence_ensemble_3d(
        &self,
        seq_id: SeqId,
        seq_residues: &[Residue],
    ) -> anyhow::Result<ResolvedSequenceEnsemble3D> {
        self.resolve_sequence_ensemble_3d_with_policy(
            seq_id,
            seq_residues,
            &[],
            ChimericResolutionPolicy::LinearSingleSegment,
        )
    }

    pub(crate) fn try_load_join_entry(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        entry: P3dJoinEntry,
        preserve_chimera: bool,
        explicit_domain: Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
    ) -> Option<ResolvedSequenceEnsemble3D> {
        let resolved = p3d.load_chain(entry.chain_id).ok()?;
        if preserve_chimera && !resolved.ref_segments.is_empty() {
            return Some(Self::into_resolved_sequence_ensemble_3d(resolved));
        }
        Self::try_slice_join_entry_chain(entry, resolved, explicit_domain)
    }

    fn rank_and_load_join_entries(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        ctx: JoinResolutionCtx<'_>,
        run_entries: &[P3dJoinEntry],
    ) -> Option<ResolvedSequenceEnsemble3D> {
        if run_entries.is_empty() {
            return None;
        }
        let explicit_dom_s0 = ctx.explicit_domain.map_or(0, |(s1, _)| s1.get() - 1);
        let target_len = u16::try_from(ctx.seq_residues.len()).ok();
        let preserve_chimera = matches!(
            ctx.policy,
            ChimericResolutionPolicy::PreserveMultiSegmentChimera
        ) && ctx.explicit_domain.is_none();
        let acc_owned = preserve_chimera
            .then(|| self.reader.metadata().get_accession(ctx.seq_id).ok())
            .flatten();
        let ref_target = preserve_chimera.then(|| {
            acc_owned
                .as_deref()
                .map_or(RefSegmentTarget::PrimaryAccession, |a| {
                    RefSegmentTarget::AccessionOrPrimary(
                        AccessionDomainQuery::parse(a).bare_accession,
                    )
                })
        });
        if run_entries.len() == 1 {
            return Self::try_load_join_entry(
                p3d,
                run_entries[0],
                preserve_chimera,
                ctx.explicit_domain,
            );
        }
        let p3d_view = p3d.index_view();
        let rank_ctx = JoinEntryRankCtx {
            p3d_view: &p3d_view,
            explicit_dom_s0,
            target_len,
            ref_target,
            contact_pairs: ctx.contact_pairs,
        };
        let best_idx = rank_ctx.select_best_index(run_entries);
        if let Some(ens) = Self::try_load_join_entry(
            p3d,
            run_entries[best_idx],
            preserve_chimera,
            ctx.explicit_domain,
        ) {
            return Some(ens);
        }
        // Rare fallback when the winning entry fails `load_chain` or canonical slicing:
        // compute full keys once per remaining entry ($O(N)$) and sort stably.
        let mut remaining: Vec<(u8, TemplateRankKey, usize)> = run_entries
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != best_idx)
            .map(|(idx, &entry)| {
                let (not_covers, key) = rank_ctx.full_rank_key(entry);
                (not_covers, key, idx)
            })
            .collect();
        remaining.sort_by_key(|&(not_covers, key, _)| (not_covers, key));
        for (_, _, idx) in remaining {
            if let Some(ens) = Self::try_load_join_entry(
                p3d,
                run_entries[idx],
                preserve_chimera,
                ctx.explicit_domain,
            ) {
                return Some(ens);
            }
        }
        None
    }

    pub(super) fn resolve_sequence_ensemble_3d_with_policy(
        &self,
        seq_id: SeqId,
        seq_residues: &[Residue],
        contact_pairs: &[ResidueContactQuery],
        policy: ChimericResolutionPolicy,
    ) -> anyhow::Result<ResolvedSequenceEnsemble3D> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "No orthogonal .p3d structure vault is attached to resolve 3D structure for seq_id {}",
                seq_id.get()
            )
        })?;
        let explicit_domain = self.explicit_canonical_domain_for_seq(seq_id);
        let ctx = JoinResolutionCtx {
            seq_id,
            seq_residues,
            contact_pairs,
            policy,
            explicit_domain,
        };
        if self.requires_p3d_join_sidecar() {
            if let Some(join_idx) = self.p3d_join_bitmaps() {
                let mut run_entries = Vec::new();
                join_idx.collect_entries_for_seq(seq_id, &mut run_entries);
                if let Some(ens) = self.rank_and_load_join_entries(p3d, ctx, &run_entries) {
                    return Ok(ens);
                }
            }
            let acc = self.reader.metadata().get_accession(seq_id).ok();
            anyhow::bail!(
                "No 3D structure found in .p3d vault for sequence '{}' (seq_id {})",
                acc.as_deref().unwrap_or("<unknown>"),
                seq_id.get()
            );
        }
        if self.is_coindexed_p3d()
            && let Some(chain_id) = P3dChainId::new(seq_id.get())
            && let Ok(resolved) = p3d.load_chain(chain_id)
        {
            return Ok(Self::into_resolved_sequence_ensemble_3d(resolved));
        }
        if matches!(
            policy,
            ChimericResolutionPolicy::PreserveMultiSegmentChimera
        ) && explicit_domain.is_none()
        {
            let mut run_entries = Vec::new();
            let mut scratch_chain = Vec::new();
            self.certify_exempt_p3d_entries_for_seq_with_residues(
                p3d,
                seq_id,
                seq_residues,
                &mut run_entries,
                &mut scratch_chain,
            );
            if let Some(ens) = self.rank_and_load_join_entries(p3d, ctx, &run_entries) {
                return Ok(ens);
            }
        }
        let seq_hash = SeqHash64::compute(seq_residues);
        let acc = self.reader.metadata().get_accession(seq_id).ok();
        if let Some(resolved) = p3d.resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash,
            accession: acc.as_deref(),
            target_residues: seq_residues,
        })? {
            return Ok(Self::into_resolved_sequence_ensemble_3d(resolved));
        }

        anyhow::bail!(
            "No 3D structure found in .p3d vault for sequence '{}' (seq_id {})",
            acc.as_deref().unwrap_or("<unknown>"),
            seq_id.get()
        )
    }
}

#[derive(Copy, Clone)]
struct JoinResolutionCtx<'a> {
    seq_id: SeqId,
    seq_residues: &'a [Residue],
    contact_pairs: &'a [ResidueContactQuery],
    policy: ChimericResolutionPolicy,
    explicit_domain: Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
}

/// Exact lexicographic prefix matching `(u8::from(!covers_pairs), PreSpeciesAuthorityTier)` in
/// `(u8::from(!covers_pairs), TemplateRankKey)` (`INV-L6-RESOLVE-RANK-4`).
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct JoinEntryPreCofactorPrefix {
    not_covers_pairs: u8,
    pre_species: PreSpeciesAuthorityTier,
}

#[derive(Copy, Clone)]
pub(super) struct JoinEntryRankCtx<'a> {
    pub(super) p3d_view: &'a P3dPinnedIndexView<'a>,
    pub(super) explicit_dom_s0: u16,
    pub(super) target_len: Option<u16>,
    pub(super) ref_target: Option<RefSegmentTarget<'a>>,
    pub(super) contact_pairs: &'a [ResidueContactQuery],
}

impl JoinEntryRankCtx<'_> {
    #[inline]
    fn entry_coverage_and_prefix(
        self,
        entry: P3dJoinEntry,
    ) -> (JoinEntryPreCofactorPrefix, u8, u16, u8, u8) {
        let covers_pairs = join_entry_covers_contact_pairs(
            self.p3d_view,
            entry,
            self.explicit_dom_s0,
            self.ref_target,
            self.contact_pairs,
        );
        let pct_id_1d = if entry.flags.is_near_exact_mutant() {
            95
        } else {
            100
        };
        let eff_len = match self.ref_target {
            Some(t) if !self.p3d_view.chain_ref_segments(entry.chain_id).is_empty() => {
                self.p3d_view.effective_target_atom_len(entry.chain_id, t)
            }
            _ => entry.chain_atom_len,
        };
        let cov_pct = match self.target_len {
            Some(tl) => ratio_pct_u8(u32::from(eff_len), u32::from(tl)),
            None => 100,
        };
        let chain_span_len = self
            .p3d_view
            .chain_entry(entry.chain_id)
            .map_or(u32::from(entry.chain_atom_len), |c| u32::from(c.span_len));
        let cov_target_pct = ratio_pct_u8(u32::from(eff_len), chain_span_len);
        let c_idx = entry.chain_id.get() as usize;
        let soa = self.p3d_view.soa_3d();
        let src = soa.source(c_idx).unwrap_or(StructureSource::AfdbSwissProt);
        let is_exp = src.is_experimental();
        let res_h = if is_exp {
            soa.resolution_hundredths_at(c_idx)
        } else {
            0
        };
        let q0 = soa.mean_plddt_q(c_idx);
        let mean_plddt = (!is_exp && q0 <= 100).then_some(q0);
        let (accuracy_tier, _) =
            StructuralAccuracyTier::from_modality_quality(is_exp, res_h, mean_plddt);
        let clamped_cov = cov_pct.min(100);
        let clamped_target = cov_target_pct.min(100);
        let min_bidir = clamped_cov.min(clamped_target);
        let prefix = JoinEntryPreCofactorPrefix {
            not_covers_pairs: u8::from(!covers_pairs),
            pre_species: PreSpeciesAuthorityTier {
                identity_tier: TemplateIdentityTier::from_pct_id(pct_id_1d),
                coverage_tier: TemplateCoverageTier::from_aligned_and_pct(eff_len, clamped_cov),
                accuracy_tier,
                target_completeness_tier: TargetCompletenessTier::from_pct(clamped_target),
                folded_core_complete_tier: FoldedCoreCompleteTier::from_pct(clamped_cov),
                bidirectional_complete_tier: BidirectionalCompleteTier::from_min_pct(min_bidir),
                disulfide_resolution_tier: DisulfideResolutionTier::from_modality_resolution(
                    is_exp, res_h,
                ),
                exact_wt_tier: ExactWtTier::from_pct_id(pct_id_1d),
            },
        };
        (prefix, pct_id_1d, eff_len, clamped_cov, clamped_target)
    }

    #[inline]
    pub(super) fn full_rank_key(self, entry: P3dJoinEntry) -> (u8, TemplateRankKey) {
        let (prefix, pct_id_1d, eff_len, cov_pct, cov_target_pct) =
            self.entry_coverage_and_prefix(entry);
        let key = TemplateRankKey::from_p3d_chain_in_view(
            entry.chain_id,
            self.p3d_view,
            pct_id_1d,
            eff_len,
            cov_pct,
            cov_target_pct,
        );
        (prefix.not_covers_pairs, key)
    }

    /// Selects the index of the lexicographically best `.p3djoin` entry in a single $O(N)$ pass,
    /// bypassing per-chain cofactor classification whenever the pre-cofactor prefix is dominated
    /// (`INV-L6-RESOLVE-RANK-4`).
    pub(super) fn select_best_index(self, run_entries: &[P3dJoinEntry]) -> usize {
        let mut best: Option<(JoinEntryPreCofactorPrefix, TemplateRankKey, usize)> = None;
        for (idx, &entry) in run_entries.iter().enumerate() {
            let (prefix, pct_id_1d, eff_len, cov_pct, cov_target_pct) =
                self.entry_coverage_and_prefix(entry);
            if best.is_some_and(|(bp, _, _)| prefix > bp) {
                continue;
            }
            let key = TemplateRankKey::from_p3d_chain_in_view(
                entry.chain_id,
                self.p3d_view,
                pct_id_1d,
                eff_len,
                cov_pct,
                cov_target_pct,
            );
            if best.is_none_or(|(bp, bk, _)| {
                (prefix.not_covers_pairs, key) < (bp.not_covers_pairs, bk)
            }) {
                best = Some((prefix, key, idx));
            }
        }
        best.map_or(0, |(_, _, idx)| idx)
    }
}

impl<S: VaultStorage> VaultService<S> {
    pub(crate) fn lookup_first_masked_pvault_seq(
        &self,
        trimmed: &str,
        allow_ranged_on_unranged_query: bool,
    ) -> Option<SeqId> {
        let parsed = AccessionDomainQuery::parse(trimmed);
        let req_range = parsed.domain_range_1based;
        let stem_cap = if req_range.is_some() {
            NonZeroU32::new(64).unwrap_or(NonZeroU32::MIN)
        } else {
            NonZeroU32::MIN
        };
        let meta = self.reader.metadata();
        let umask = self.universe_mask();

        let mut cands: Vec<(SeqId, String)> = if let Some(sid) = meta.lookup_accession(trimmed) {
            vec![(sid, trimmed.to_owned())]
        } else {
            meta.lookup_accession_stem_fast(trimmed, stem_cap)
        };
        cands.retain(|(sid, acc)| {
            umask.is_none_or(|m| m.contains(sid.get()))
                && self.candidate_matches_domain_bounds(
                    *sid,
                    acc,
                    req_range,
                    allow_ranged_on_unranged_query,
                )
        });

        let bridged_stems = if cands.is_empty() {
            let bridged = self.collect_fast_bridged_protein_stems(trimmed);
            for alt in &bridged {
                for (sid, acc) in meta.lookup_accession_stem_fast(alt, stem_cap) {
                    if umask.is_none_or(|m| m.contains(sid.get()))
                        && self.candidate_matches_domain_bounds(
                            sid,
                            &acc,
                            req_range,
                            allow_ranged_on_unranged_query,
                        )
                        && !cands.iter().any(|(existing, _)| *existing == sid)
                    {
                        cands.push((sid, acc));
                    }
                }
            }
            bridged
        } else {
            Vec::new()
        };

        if cands.is_empty() {
            self.collect_fast_pdom_csr_seq_candidates(
                trimmed,
                &bridged_stems,
                allow_ranged_on_unranged_query,
                &mut cands,
            );
        }
        cands
            .iter()
            .find(|(sid, _)| self.has_3d_for_seq(*sid))
            .or_else(|| cands.first())
            .map(|(sid, _)| *sid)
    }

    fn candidate_matches_domain_bounds(
        &self,
        sid: SeqId,
        acc: &str,
        req_range: Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
        allow_fuzzy_or_ranged: bool,
    ) -> bool {
        let cand_bounds = self
            .reader
            .domain_sidecar()
            .and_then(|d| d.domain_bounds_for_seq(sid))
            .or_else(|| AccessionDomainQuery::parse(acc).domain_range_1based);
        match req_range {
            Some((q_s1, q_e1)) => {
                let Some((c_s1, c_e1)) = cand_bounds else {
                    return false;
                };
                if !allow_fuzzy_or_ranged {
                    return (c_s1, c_e1) == (q_s1, q_e1);
                }
                spans_have_reciprocal_half_overlap(
                    (c_s1.get(), c_e1.get()),
                    (q_s1.get(), q_e1.get()),
                )
            }
            None => allow_fuzzy_or_ranged || cand_bounds.is_none(),
        }
    }

    fn collect_fast_bridged_protein_stems(&self, raw_probe: &str) -> Vec<String> {
        let base = pvault_storage::pdom::extract_uniprot_protein_stem(raw_probe);
        if base.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        let mut push_alt = |cand: &str| {
            let s = pvault_storage::pdom::extract_uniprot_protein_stem(cand);
            if !s.is_empty()
                && !s.eq_ignore_ascii_case(base)
                && !out.iter().any(|ex| ex.eq_ignore_ascii_case(s))
            {
                out.push(s.to_owned());
            }
        };
        if let Some(rt) = pvault_storage::metadata::global_uniprot_reference()
            && let Some(rec) = rt.lookup_member(base, "")
        {
            push_alt(rec.primary_acc.as_str());
            push_alt(rec.entry_name.as_str());
        }
        if let Some(ref p3d) = self.structure_vault {
            let p3d_view = p3d.index_view();
            let soa = p3d_view.soa_3d();
            for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(base)) {
                if soa
                    .source(cid.get() as usize)
                    .is_some_and(pvault_core::types::StructureSource::is_experimental)
                {
                    continue;
                }
                if let Some(sec) = p3d.secondary_accession(cid) {
                    push_alt(sec);
                }
                if let Some(sid) = SeqId::new(cid.get())
                    && let Ok(prim) = p3d.metadata().get_accession(sid)
                {
                    let stripped = prim
                        .rsplit_once("-F")
                        .filter(|(_, f)| !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()))
                        .map_or(prim.as_str(), |(p, _)| p);
                    push_alt(stripped);
                }
            }
        }
        out
    }

    fn collect_fast_pdom_csr_seq_candidates(
        &self,
        raw_probe: &str,
        bridged_stems: &[String],
        allow_fuzzy_or_ranged: bool,
        out: &mut Vec<(SeqId, String)>,
    ) {
        let parsed = AccessionDomainQuery::parse(raw_probe);
        if parsed.domain_range_1based.is_none() && !allow_fuzzy_or_ranged {
            return;
        }
        let Some(loci) = crate::reader::lookup::collect_pdom_csr_loci_for_stem(
            self.reader.as_ref(),
            raw_probe,
            bridged_stems,
            self.universe_mask(),
            crate::reader::lookup::PdomSeedLookupMode::FastPrefixOnly,
        ) else {
            return;
        };
        let requested_span = parsed.domain_range_1based.and_then(|(s, e)| {
            pvault_core::types::CanonicalSpan1::from_raw_1based(s.get(), e.get())
        });
        for locus in loci {
            let sid = locus.seq_id;
            let locus_span = locus.canon_span_1based;
            if let Some(req_sp) = requested_span {
                let Some(ls) = locus_span else {
                    continue;
                };
                let matches = if allow_fuzzy_or_ranged {
                    spans_have_reciprocal_half_overlap(
                        (ls.start_1based(), ls.end_1based()),
                        (req_sp.start_1based(), req_sp.end_1based()),
                    )
                } else {
                    (ls.start_1based(), ls.end_1based())
                        == (req_sp.start_1based(), req_sp.end_1based())
                };
                if !matches {
                    continue;
                }
            }
            if let Ok(acc) = self.reader.metadata().get_accession(sid) {
                out.push((sid, acc));
                if out.len() >= 8 {
                    return;
                }
            }
        }
    }

    #[inline]
    pub(crate) fn has_primary_1d_accession_match(&self, trimmed: &str) -> bool {
        if let Some(seq_id) = self.reader.metadata().lookup_accession(trimmed)
            && self
                .universe_mask()
                .is_none_or(|u| u.contains(seq_id.get()))
        {
            return true;
        }
        let prefer_pvault_stem = self.reader.entity_kind()
            == pvault_core::types::VaultEntityKind::FullLengthProtein
            || AccessionDomainQuery::parse(trimmed)
                .domain_range_1based
                .is_some();
        prefer_pvault_stem
            && self
                .lookup_first_masked_pvault_seq(trimmed, false)
                .is_some()
    }

    pub(crate) fn resolve_canonical_p3d_chain_window(
        &self,
        join_idx: &P3dJoinIndex,
        input: RawChainWindowInput<'_>,
    ) -> Option<CanonicalChainWindow> {
        let e = join_idx.primary_entry_for_chain(input.chain_id)?;
        let full_len = usize::from(input.full_len);
        let s0 = usize::from(e.chain_start_0based);
        let e0 = s0.saturating_add(usize::from(e.chain_atom_len));
        if e.chain_atom_len == 0 || e0 > full_len {
            return None;
        }
        let primary_sid = SeqId::new(e.pvault_seq_id)?;
        let explicit_dom = self.explicit_canonical_domain_for_seq(primary_sid);
        let is_domain_join = explicit_dom.is_some()
            || self.reader.entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice;
        if is_domain_join {
            return self.resolve_domain_slice_canonical_window(
                join_idx,
                input,
                primary_sid,
                (e, explicit_dom),
            );
        }
        let canonical_origin_0based = if input.is_experimental || e.seq_start_0based > 0 {
            e.seq_start_0based
        } else if s0 == 0 && e.chain_atom_len == input.full_len {
            input.raw_span_start
        } else {
            e.seq_start_0based
        };
        pvault_core::types::CanonicalSpan0::from_raw(canonical_origin_0based, e.chain_atom_len)?;
        Some(CanonicalChainWindow {
            atom_start_0based: e.chain_start_0based,
            atom_len: e.chain_atom_len,
            canonical_origin_0based,
        })
    }

    fn resolve_domain_slice_canonical_window(
        &self,
        join_idx: &P3dJoinIndex,
        input: RawChainWindowInput<'_>,
        primary_sid: SeqId,
        (e, explicit_dom): (
            P3dJoinEntry,
            Option<(core::num::NonZeroU16, core::num::NonZeroU16)>,
        ),
    ) -> Option<CanonicalChainWindow> {
        let dom_s0 = explicit_dom.map_or(0usize, |(s1, _)| usize::from(s1.get() - 1));
        let expected_canon0 = dom_s0.saturating_add(usize::from(e.seq_start_0based));
        let poly_c_start = pvault_core::types::polymer_offset_0based_slice(
            input.chain_gap_runs,
            usize::from(e.chain_start_0based),
        );
        let stored_canon0 = usize::from(input.raw_span_start).saturating_add(poly_c_start);
        if stored_canon0 == expected_canon0 {
            return Some(CanonicalChainWindow {
                atom_start_0based: 0,
                atom_len: input.full_len,
                canonical_origin_0based: input.raw_span_start,
            });
        }
        let mut env = DomainChainEnvelopeAcc {
            min_c_start: usize::from(e.chain_start_0based),
            max_c_end: usize::from(e.chain_start_0based)
                .saturating_add(usize::from(e.chain_atom_len)),
            min_expected_canon0: expected_canon0,
            anchor_expected_canon0: expected_canon0,
            anchor_poly_start: poly_c_start,
        };
        self.expand_sibling_domain_chain_envelope(join_idx, input, primary_sid, &mut env);
        let atom_start_0based = u16::try_from(env.min_c_start).ok()?;
        let atom_len = u16::try_from(env.max_c_end.checked_sub(env.min_c_start)?).ok()?;
        let canonical_origin_0based = u16::try_from(env.min_expected_canon0).ok()?;
        pvault_core::types::CanonicalSpan0::from_raw(canonical_origin_0based, atom_len)?;
        Some(CanonicalChainWindow {
            atom_start_0based,
            atom_len,
            canonical_origin_0based,
        })
    }

    fn expand_sibling_domain_chain_envelope(
        &self,
        join_idx: &P3dJoinIndex,
        input: RawChainWindowInput<'_>,
        primary_sid: SeqId,
        env: &mut DomainChainEnvelopeAcc,
    ) {
        let mut visit = |sib_sid: SeqId| {
            if sib_sid == primary_sid
                || self
                    .universe_mask()
                    .is_some_and(|u| !u.contains(sib_sid.get()))
            {
                return;
            }
            let Some(sib_e) = join_idx.entry_for_seq_and_chain(sib_sid, input.chain_id) else {
                return;
            };
            let sib_s0 = usize::from(sib_e.chain_start_0based);
            let sib_e0 = sib_s0.saturating_add(usize::from(sib_e.chain_atom_len));
            if sib_e.chain_atom_len == 0 || sib_e0 > usize::from(input.full_len) {
                return;
            }
            let sib_dom_s0 = self
                .explicit_canonical_domain_for_seq(sib_sid)
                .map_or(0usize, |(s1, _)| usize::from(s1.get() - 1));
            let sib_expected = sib_dom_s0.saturating_add(usize::from(sib_e.seq_start_0based));
            let sib_poly =
                pvault_core::types::polymer_offset_0based_slice(input.chain_gap_runs, sib_s0);
            if sib_expected.checked_add(env.anchor_poly_start)
                != env.anchor_expected_canon0.checked_add(sib_poly)
            {
                return;
            }
            if sib_s0 < env.min_c_start {
                env.min_c_start = sib_s0;
                env.min_expected_canon0 = sib_expected;
            }
            if sib_e0 > env.max_c_end {
                env.max_c_end = sib_e0;
            }
        };

        if let Some(dom) = self.reader.domain_sidecar()
            && let Some(pid) = dom.protein_id_for_seq(primary_sid)
        {
            let locus_range = dom.protein_locus_range(pid);
            for (locus_idx, locus) in locus_range.zip(dom.protein_loci(pid)) {
                if let Some(rep_sid) = SeqId::new(locus.rep_seq_id) {
                    visit(rep_sid);
                }
                if let Ok(lid_u32) = u32::try_from(locus_idx)
                    && let Some(lid) = pvault_core::types::DomainLocusId::new(lid_u32)
                {
                    for &raw_sid in dom.locus_seq_ids(lid) {
                        if let Some(sib_sid) = SeqId::new(raw_sid) {
                            visit(sib_sid);
                        }
                    }
                }
            }
            return;
        }
        if let Ok(primary_acc) = self.reader.metadata().get_accession(primary_sid) {
            let stem = AccessionDomainQuery::parse(&primary_acc).stem_without_range;
            if !stem.is_empty()
                && let Some(limit) = NonZeroU32::new(64)
            {
                for (cand_sid, cand_acc) in self
                    .reader
                    .metadata()
                    .lookup_accession_stem_fast(stem, limit)
                {
                    if AccessionDomainQuery::parse(&cand_acc)
                        .stem_without_range
                        .eq_ignore_ascii_case(stem)
                    {
                        visit(cand_sid);
                    }
                }
            }
        }
    }

    pub(super) fn canonicalize_loaded_p3d_chain(
        &self,
        join_idx: &P3dJoinIndex,
        mut resolved: pvault_storage::p3d::ResolvedP3dChain,
    ) -> pvault_storage::p3d::ResolvedP3dChain {
        if !resolved.ref_segments.is_empty() {
            return resolved;
        }
        let Some(win) = self.resolve_canonical_p3d_chain_window(
            join_idx,
            RawChainWindowInput {
                chain_id: resolved.chain_id,
                full_len: resolved.span.len_u16(),
                raw_span_start: resolved.span.start().get(),
                is_experimental: resolved.source.is_experimental(),
                chain_gap_runs: &resolved.ensemble.state0.gap_runs,
            },
        ) else {
            return resolved;
        };
        let full_len = resolved.span.len();
        let range = win.atom_range();
        if (range == (0..full_len) || resolved.slice_to_range(range))
            && resolved.span.start().get() != win.canonical_origin_0based
        {
            let _ = resolved.set_canonical_origin_0based(win.canonical_origin_0based);
        }
        if self.reader.entity_kind() != pvault_core::types::VaultEntityKind::DomainSlice
            && let Some(e) = join_idx.primary_entry_for_chain(resolved.chain_id)
            && let Some(sid) = SeqId::new(e.pvault_seq_id)
            && let Some(seq_entry) = self.reader.seq_entry(sid)
            && usize::from(seq_entry.seq_len) >= resolved.residues.len()
        {
            resolved.full_chain_len = seq_entry.seq_len;
        }
        resolved
    }

    /// Resolves and loads a `.p3d` chain against this service's attached `.p3d` vault, applying
    /// reverse `.p3djoin` v8 expression-tag stripping, `AfdbModelSelector` modality probing,
    /// lazy SIFTS homology gating, and canonical origin rebasing (`"6S9Z_A"`, `"1M17_A"`)
    /// whenever `!force_full_chain` (`INV-GEOM-COORD-PROJECTION-1`, `INV-3DI-QUERY-CERTIFIED-FIRST-1`).
    pub fn resolve_and_load_p3d_chain_canonical(
        &self,
        selector: &str,
        force_full_chain: bool,
    ) -> anyhow::Result<pvault_storage::p3d::ResolvedP3dChain> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        let parsed = P3dChainSelector::parse(selector)
            .ok_or_else(|| GeometryCoordError::InvalidSelectorSyntax(selector.to_owned()))?;
        if force_full_chain {
            return p3d.resolve_and_load_chain_by_p3d_selector(parsed);
        }
        let join_idx = self.p3d_join_bitmaps();
        match parsed {
            P3dChainSelector::ByChainId(cid) => {
                let raw =
                    p3d.resolve_and_load_chain_by_p3d_selector(P3dChainSelector::ByChainId(cid))?;
                Ok(match join_idx {
                    Some(j) => self.canonicalize_loaded_p3d_chain(j, raw),
                    None => raw,
                })
            }
            P3dChainSelector::ByAccession(trimmed) => {
                let fallback_1d = self.resolve_full_length_1d_fallback_for_p3d(trimmed);
                let ref_target = RefSegmentTarget::AccessionOrPrimary(
                    AccessionDomainQuery::parse(trimmed).bare_accession,
                );
                p3d.try_resolve_accession_candidates_with(
                    trimmed,
                    fallback_1d.as_deref(),
                    |chain, sifts_rebased, dom_range| {
                        let mut canon = if !sifts_rebased && let Some(j) = join_idx {
                            self.canonicalize_loaded_p3d_chain(j, chain)
                        } else {
                            chain
                        };
                        if let Some((s1, e1)) = dom_range {
                            slice_chain_by_canonical_range_for_target(
                                &mut canon, s1, e1, ref_target,
                            )
                            .then_some(canon)
                        } else {
                            Some(canon)
                        }
                    },
                )
            }
        }
    }

    /// Resolves and loads an explicit `.p3d` chain selector canonically into a
    /// [`PrecomputedCluster3d`] with reconstructed `State 0` backbone coordinates, enabling
    /// explicit FASTA header pins (`AF-...`, `2KQP_A`, `chain_N`) to resolve prior to `BySeqHash`
    /// (`INV-3D-TEMPLATE-TIER-RANK-1`).
    #[must_use]
    pub fn load_canonical_p3d_chain_as_precomputed(
        &self,
        selector: &str,
    ) -> Option<PrecomputedCluster3d> {
        let chain = self
            .resolve_and_load_p3d_chain_canonical(selector, false)
            .ok()?;
        let atoms0 = chain
            .ensemble
            .state0
            .reconstruct_full(&chain.residues)
            .ok()?;
        let resolved_3d = Self::into_resolved_sequence_ensemble_3d(chain);
        let rep_residues = resolved_3d.chain_residues.clone();
        let slice_frame = self.structure_vault.as_ref().map_or(
            crate::service::discovery::P3dChainSliceFrame::FullChain,
            |p3d| {
                Self::infer_slice_frame_for_loaded(
                    p3d,
                    &resolved_3d,
                    &resolved_3d.chain_residues,
                    atoms0.len(),
                )
            },
        );
        Some(
            PrecomputedCluster3d::new(rep_residues, resolved_3d, atoms0)
                .with_slice_frame(slice_frame),
        )
    }

    fn resolve_full_length_1d_fallback_for_p3d(&self, trimmed: &str) -> Option<Vec<Residue>> {
        if self.reader.entity_kind() != pvault_core::types::VaultEntityKind::FullLengthProtein
            || AfdbModelSelector::parse(trimmed).is_some()
        {
            return None;
        }
        let pa = AccessionDomainQuery::parse(trimmed);
        for probe in [pa.stem_without_range, pa.bare_accession, pa.raw_query] {
            if !probe.is_empty()
                && let Some(sid) = self.lookup_first_masked_pvault_seq(probe, false)
                && let Ok(seq) = self.reader.decode_sequence(sid)
                && !seq.is_empty()
            {
                return Some(seq);
            }
        }
        None
    }

    pub(super) fn resolve_primary_pvault_seq_before_p3d(
        &self,
        trimmed: &str,
    ) -> anyhow::Result<Option<SeqId>> {
        if let Some(seq_id) = self.reader.metadata().lookup_accession(trimmed)
            && self
                .universe_mask()
                .is_none_or(|u| u.contains(seq_id.get()))
        {
            return Ok(Some(seq_id));
        }
        if AfdbModelSelector::parse(trimmed).is_some() {
            if self.structure_vault.is_some() {
                return Ok(None);
            }
            anyhow::bail!(
                "No .p3d structure vault attached to resolve AlphaFold selector '{trimmed}'"
            );
        }
        let prefer_pvault_stem = self.reader.entity_kind()
            == pvault_core::types::VaultEntityKind::FullLengthProtein
            || AccessionDomainQuery::parse(trimmed)
                .domain_range_1based
                .is_some();
        if prefer_pvault_stem
            && let Some(seq_id) = self.lookup_first_masked_pvault_seq(trimmed, false)
        {
            return Ok(Some(seq_id));
        }
        Ok(None)
    }
}

#[inline]
pub(super) fn spans_have_reciprocal_half_overlap(cand_1b: (u16, u16), req_1b: (u16, u16)) -> bool {
    let s = cand_1b.0.max(req_1b.0);
    let e = cand_1b.1.min(req_1b.1);
    if e < s {
        return false;
    }
    let cand_len = cand_1b.1.saturating_sub(cand_1b.0).saturating_add(1);
    let req_len = req_1b.1.saturating_sub(req_1b.0).saturating_add(1);
    (u32::from(e - s) + 1) * 2 >= u32::from(cand_len.max(req_len))
}

fn join_entry_covers_contact_pairs(
    p3d_view: &P3dPinnedIndexView<'_>,
    entry: P3dJoinEntry,
    explicit_dom_s0: u16,
    ref_target: Option<RefSegmentTarget<'_>>,
    contact_pairs: &[ResidueContactQuery],
) -> bool {
    if contact_pairs.is_empty() {
        return true;
    }
    let c_idx = entry.chain_id.get() as usize;
    let soa_3d = p3d_view.soa_3d();
    let chain_gaps = soa_3d.chain_gap_runs(c_idx);
    let ref_segments = soa_3d.chain_ref_segments(c_idx);
    if let Some(target) = ref_target
        && !ref_segments.is_empty()
    {
        let full_len = p3d_view
            .chain_entry(entry.chain_id)
            .map_or(0, |c| usize::from(c.span_len));
        return contact_pairs.iter().all(|p| {
            translate_canonical_pos_1based_with_segments(
                0,
                full_len,
                chain_gaps,
                ref_segments,
                target,
                p.r1.get(),
            )
            .is_ok()
                && translate_canonical_pos_1based_with_segments(
                    0,
                    full_len,
                    chain_gaps,
                    ref_segments,
                    target,
                    p.r2.get(),
                )
                .is_ok()
        });
    }
    let atom_len = usize::from(entry.chain_atom_len);
    if atom_len == 0 {
        return false;
    }
    let origin_0based = entry.canonical_origin_0based(explicit_dom_s0);
    let mut owned_slice_gaps = Vec::new();
    let eff_gaps = slice_chain_gap_runs(
        chain_gaps,
        u16::MAX,
        entry.chain_start_0based,
        entry.chain_atom_len,
        &mut owned_slice_gaps,
    );
    let pos_at = |r: usize| -> u16 {
        let rel = u16::try_from(pvault_core::types::polymer_offset_0based_slice(eff_gaps, r))
            .unwrap_or(u16::MAX);
        origin_0based.saturating_add(rel).saturating_add(1)
    };
    let is_modeled = |req1: u16| -> bool {
        let mut lo = 0usize;
        let mut hi = atom_len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pos_at(mid) < req1 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo < atom_len && pos_at(lo) == req1
    };
    contact_pairs
        .iter()
        .all(|p| is_modeled(p.r1.get()) && is_modeled(p.r2.get()))
}

#[inline]
/// Slices and shifts chain-level [`PolymerGapRun`] markers into window-relative coordinates
/// `[0 .. eff_len)` for a sub-chain window starting at `start_0based`.
pub(in crate::service) fn slice_chain_gap_runs<'a>(
    chain_gaps: &'a [pvault_core::types::PolymerGapRun],
    full_len: u16,
    start_0based: u16,
    eff_len: u16,
    owned_slice_gaps: &'a mut Vec<pvault_core::types::PolymerGapRun>,
) -> &'a [pvault_core::types::PolymerGapRun] {
    if chain_gaps.is_empty() {
        return &[];
    }
    let s0 = usize::from(start_0based);
    if s0 == 0 && eff_len == full_len {
        return chain_gaps;
    }
    owned_slice_gaps.clear();
    let end = s0.saturating_add(usize::from(eff_len));
    for g in chain_gaps {
        let a = usize::from(g.atom_idx);
        if a > s0
            && a < end
            && let Ok(rel) = u16::try_from(a - s0)
        {
            owned_slice_gaps.push(pvault_core::types::PolymerGapRun {
                atom_idx: rel,
                missing_residues: g.missing_residues,
            });
        }
    }
    owned_slice_gaps.as_slice()
}

pub(super) fn resolve_join_entry_span_and_slice_gaps<'a>(
    entry: P3dJoinEntry,
    explicit_dom_s0: u16,
    chain_entry: &pvault_core::types::RawP3dChainEntry,
    chain_gaps: &'a [pvault_core::types::PolymerGapRun],
    start_0based: u16,
    eff_len: u16,
    owned_slice_gaps: &'a mut Vec<pvault_core::types::PolymerGapRun>,
) -> (u16, &'a [pvault_core::types::PolymerGapRun]) {
    let span_start_0based = entry.canonical_origin_0based(explicit_dom_s0);
    let sliced = slice_chain_gap_runs(
        chain_gaps,
        chain_entry.span_len,
        start_0based,
        eff_len,
        owned_slice_gaps,
    );
    (span_start_0based, sliced)
}

#[inline]
fn is_finite_xyz3(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Quantized SE(3) matrix/translation components are clamped strictly within i32 range"
)]
fn quantize_se3_component(v: f32) -> i32 {
    if !v.is_finite() {
        return i32::MAX;
    }
    (v * 1_000.0_f32).round().clamp(-2.0e9_f32, 2.0e9_f32) as i32
}

#[inline]
pub(super) fn canonical_se3_pose_key(
    op: &pvault_core::types::RawAssemblyOp,
) -> (u32, [i32; 9], [i32; 3]) {
    let mut r = [0i32; 9];
    for (dst, &src) in r.iter_mut().zip(&op.rot_3x3) {
        *dst = quantize_se3_component(src);
    }
    let t = [
        quantize_se3_component(op.trans[0]),
        quantize_se3_component(op.trans[1]),
        quantize_se3_component(op.trans[2]),
    ];
    (op.source_chain_id, r, t)
}

/// Translation-invariant duplicate-pose check matching `Se3Transform::is_near_duplicate`:
/// `||R_self - R_op||_F < 1e-2 && ||T_self(c_local) - T_op(c_local)||_2 < 0.5 A`.
#[inline]
pub(super) fn is_near_duplicate_self_pose(
    self_op: &pvault_core::types::RawAssemblyOp,
    op: &pvault_core::types::RawAssemblyOp,
    self_center_local: [f32; 3],
    self_center_world: [f32; 3],
) -> bool {
    let mut frob_sq = 0.0_f32;
    for (&a, &b) in self_op.rot_3x3.iter().zip(&op.rot_3x3) {
        let d = a - b;
        frob_sq += d * d;
    }
    if !frob_sq.is_finite() || frob_sq >= 1e-4 {
        return false;
    }
    let op_center_world = op.transform_point(self_center_local);
    let d2 = dist_sq(self_center_world, op_center_world);
    d2.is_finite() && d2 < 0.25
}

pub(super) fn compute_atoms_bounding_sphere(
    atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> Option<([f32; 3], f32)> {
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sz = 0.0_f64;
    let mut count = 0usize;
    for atom in atoms {
        if is_finite_xyz3(atom.ca) {
            sx += f64::from(atom.ca[0]);
            sy += f64::from(atom.ca[1]);
            sz += f64::from(atom.ca[2]);
            count += 1;
        }
        let cb = if is_finite_xyz3(atom.cb) {
            atom.cb
        } else {
            pvault_3d::dauparas_virtual_cb(atom)
        };
        if is_finite_xyz3(cb) {
            sx += f64::from(cb[0]);
            sy += f64::from(cb[1]);
            sz += f64::from(cb[2]);
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "Atom counts <= 65536 fit losslessly in f64 and bounded centroid narrows cleanly to f32"
    )]
    let center = [
        (sx / (count as f64)) as f32,
        (sy / (count as f64)) as f32,
        (sz / (count as f64)) as f32,
    ];
    let mut max_r2 = 0.0_f32;
    for atom in atoms {
        if is_finite_xyz3(atom.ca) {
            max_r2 = max_r2.max(dist_sq(center, atom.ca));
        }
        let cb = if is_finite_xyz3(atom.cb) {
            atom.cb
        } else {
            pvault_3d::dauparas_virtual_cb(atom)
        };
        if is_finite_xyz3(cb) {
            max_r2 = max_r2.max(dist_sq(center, cb));
        }
    }
    let radius = max_r2.sqrt();
    radius.is_finite().then_some((center, radius))
}

pub(super) fn transform_backbone_atoms_by_op(
    atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    op: &pvault_core::types::RawAssemblyOp,
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    atoms
        .iter()
        .map(|a| pvault_3d::nerf::BackboneResidueAtoms {
            n: op.transform_point(a.n),
            ca: op.transform_point(a.ca),
            c: op.transform_point(a.c),
            o: op.transform_point(a.o),
            cb: op.transform_point(a.cb),
        })
        .collect()
}

struct CachedPartnerChain {
    atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    center: [f32; 3],
    radius: f32,
}

pub(super) fn dedup_valid_assembly1_ops(
    raw_ops: &[pvault_core::types::RawAssemblyOp],
) -> Vec<pvault_core::types::RawAssemblyOp> {
    let mut dedup_ops = Vec::with_capacity(raw_ops.len());
    let mut seen_keys = std::collections::HashSet::with_capacity(raw_ops.len());
    for &op in raw_ops {
        if (op.flags & pvault_core::types::ASM_OP_BIOMT_ASSEMBLY1) == 0 || !op.is_valid_proper_se3()
        {
            continue;
        }
        if seen_keys.insert(canonical_se3_pose_key(&op)) {
            dedup_ops.push(op);
        }
    }
    dedup_ops
}

fn load_cached_partner_chain(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    partner_cid: P3dChainId,
) -> Option<CachedPartnerChain> {
    let chain = p3d_reader.load_chain(partner_cid).ok()?;
    let atoms = chain
        .ensemble
        .state0
        .reconstruct_full(&chain.residues)
        .ok()?;
    let (center, radius) = compute_atoms_bounding_sphere(&atoms)?;
    Some(CachedPartnerChain {
        atoms,
        center,
        radius,
    })
}

#[inline]
fn chain_tax_id_raw(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    chain_id: P3dChainId,
) -> u32 {
    SeqId::new(chain_id.get())
        .and_then(|sid| p3d_reader.metadata().seq_tax_id(sid))
        .map_or(0, pvault_core::types::TaxId::get)
}

#[inline]
fn should_skip_assembly_partner_chain(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    self_cid: P3dChainId,
    self_tax: u32,
    partner_cid: P3dChainId,
    filter: AssemblyPartnerFilter,
    tax_reader: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> bool {
    if filter == AssemblyPartnerFilter::IncludeAllAssembly1Partners
        || partner_cid == self_cid
        || self_tax == 0
    {
        return false;
    }
    let partner_tax = chain_tax_id_raw(p3d_reader, partner_cid);
    !are_same_species_tax_ids(self_tax, partner_tax, tax_reader)
}

/// Computes the per-atom `PV3DASM2` Biological Assembly 1 oligomeric inter-chain interface contact
/// mask (`<= 8.0 Å` $C_\alpha$/$C_\beta$) for `chain_id`.
///
/// Admits all Biological Assembly 1 partner chains (`AssemblyPartnerFilter::IncludeAllAssembly1Partners`).
/// For single-chain monomer audits that exclude cross-species exogenous partners, use
/// [`compute_pv3dasm2_oligomer_interface_mask_with_filter`].
#[cfg(test)]
#[must_use]
pub fn compute_pv3dasm2_oligomer_interface_mask(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    chain_id: P3dChainId,
    self_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> Option<Vec<bool>> {
    compute_pv3dasm2_oligomer_interface_mask_with_filter(
        p3d_reader,
        chain_id,
        self_atoms,
        AssemblyPartnerFilter::IncludeAllAssembly1Partners,
        None,
    )
}

/// Filter-aware oligomer interface mask (`<= 8.0 Å` $C_\alpha$/$C_\beta$) supporting single-chain
/// monomer exogenous-partner exclusion (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`,
/// `INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
#[must_use]
pub fn compute_pv3dasm2_oligomer_interface_mask_with_filter(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    chain_id: P3dChainId,
    self_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    filter: AssemblyPartnerFilter,
    tax_reader: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> Option<Vec<bool>> {
    if self_atoms.is_empty() {
        return None;
    }
    let meta = p3d_reader.chain_assembly_meta(chain_id)?;
    if !meta.has_assembly1_meta() || !meta.in_assembly1() || meta.assembly1_total_chains <= 1 {
        return None;
    }
    let entry_id = p3d_reader.assembly_entry_id(chain_id)?;
    let dedup_ops = dedup_valid_assembly1_ops(p3d_reader.assembly_ops_for_entry(entry_id));
    let self_idx = dedup_ops
        .iter()
        .position(|op| op.source_chain_id == chain_id.get() && op.is_exact_identity())
        .or_else(|| {
            dedup_ops
                .iter()
                .position(|op| op.source_chain_id == chain_id.get())
        })?;
    let self_op = dedup_ops[self_idx];
    let (self_center_local, self_radius) = compute_atoms_bounding_sphere(self_atoms)?;
    let self_center_world = self_op.transform_point(self_center_local);
    let self_is_identity = self_op.is_exact_identity();
    let self_is_full_chain = p3d_reader
        .index_view()
        .chain_entry(chain_id)
        .is_some_and(|e| usize::from(e.span_len) == self_atoms.len());
    let self_tax = if filter == AssemblyPartnerFilter::ExcludeCrossSpeciesPartners {
        chain_tax_id_raw(p3d_reader, chain_id)
    } else {
        0
    };

    let mut partner_cache: std::collections::HashMap<P3dChainId, Option<CachedPartnerChain>> =
        std::collections::HashMap::new();
    let mut self_world_owned: Option<Vec<pvault_3d::nerf::BackboneResidueAtoms>> = None;
    let mut mask = vec![false; self_atoms.len()];
    let mut any_contact = false;
    let cutoff = pvault_3d::hse::OLIGOMER_INTERFACE_CONTACT_CUTOFF_A;

    for (idx, &op) in dedup_ops.iter().enumerate() {
        if idx == self_idx {
            continue;
        }
        if op.source_chain_id == chain_id.get()
            && is_near_duplicate_self_pose(&self_op, &op, self_center_local, self_center_world)
        {
            continue;
        }
        let Some(partner_cid) = P3dChainId::new(op.source_chain_id) else {
            continue;
        };
        if should_skip_assembly_partner_chain(
            p3d_reader,
            chain_id,
            self_tax,
            partner_cid,
            filter,
            tax_reader,
        ) {
            continue;
        }
        let (partner_atoms_ref, partner_center, partner_radius) =
            if partner_cid == chain_id && self_is_full_chain {
                (self_atoms, self_center_local, self_radius)
            } else {
                let entry = partner_cache
                    .entry(partner_cid)
                    .or_insert_with(|| load_cached_partner_chain(p3d_reader, partner_cid));
                let Some(cached) = entry.as_ref() else {
                    continue;
                };
                (cached.atoms.as_slice(), cached.center, cached.radius)
            };

        let partner_center_world = op.transform_point(partner_center);
        let max_sep = self_radius + partner_radius + cutoff + 1e-2;
        if dist_sq(self_center_world, partner_center_world) > max_sep * max_sep {
            continue;
        }

        let self_world: &[pvault_3d::nerf::BackboneResidueAtoms] = if self_is_identity {
            self_atoms
        } else {
            self_world_owned
                .get_or_insert_with(|| transform_backbone_atoms_by_op(self_atoms, &self_op))
                .as_slice()
        };
        let partner_world_owned = (!op.is_exact_identity())
            .then(|| transform_backbone_atoms_by_op(partner_atoms_ref, &op));
        let partner_world = partner_world_owned.as_deref().unwrap_or(partner_atoms_ref);

        if pvault_3d::hse::mark_interchain_interface_contacts(
            self_world,
            partner_world,
            cutoff,
            &mut mask,
        ) {
            any_contact = true;
        }
    }

    any_contact.then_some(mask)
}

/// Default $C_\alpha$ interface crop cutoff (`15.0 Å`) for `PV3DASM2` Biological Assembly 1
/// multi-chain partner backbone assembly (`INV-PVVEP-MULTICHAIN-ASM-1`).
pub const PARTNER_INTERFACE_CROP_CUTOFF_A: f32 = 15.0;

/// Combined result of a single fused `PV3DASM2` Biological Assembly 1 partner scan.
#[derive(Clone, Debug)]
pub struct Pv3dAsm2OligomerContext {
    /// Per-target-atom `<= 8.0 Å` dual $C_\alpha$/$C_\beta$ inter-chain interface contact mask.
    pub interface_mask: Option<Vec<bool>>,
    /// Per-target-atom closest `<= 8.0 Å` dual $C_\alpha$/$C_\beta$ inter-chain partner label and
    /// distance in tenths of Å (`RM-171`, `INV-AUDIT-STAGE-SSOT-3`).
    pub interface_contacts: Option<Vec<Option<(pvault_core::epistasis::SmallAsciiTag, u16)>>>,
    /// Interface-cropped (`<= 15.0 Å` $C_\alpha$) multi-chain partner backbones in the target
    /// chain's coordinate frame (`target_len + partner_len <= max_total_residues`).
    pub partner_context: Option<pvault_3d::PartnerBackboneContext>,
    /// Number of valid Biological Assembly 1 partner instances evaluated for this chain
    /// (preserves confirmed-negative multi-chain evaluation status even when `interface_mask`
    /// and `partner_context` are both `None`).
    pub partners_evaluated: usize,
}

/// Computes exact proper-$SE(3)$ relative transform (`T_rel = T_self^{-1} o T_partner`,
/// `R_rel = R_s^T * R_p`, `t_rel = R_s^T * (t_p - t_s)`),
/// placing partner atoms directly into the target chain's local coordinate frame without altering
/// target coordinates or virtual-$C_\beta$ chirality (`INV-PVVEP-MULTICHAIN-ASM-1`).
#[inline]
pub(super) fn compose_relative_se3_op(
    self_op: &pvault_core::types::RawAssemblyOp,
    partner_op: &pvault_core::types::RawAssemblyOp,
) -> pvault_core::types::RawAssemblyOp {
    if self_op.is_exact_identity() {
        return *partner_op;
    }
    let rs = &self_op.rot_3x3;
    let rp = &partner_op.rot_3x3;
    let mut r_rel = [0.0_f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            r_rel[i * 3 + j] = rs[i] * rp[j] + rs[3 + i] * rp[3 + j] + rs[6 + i] * rp[6 + j];
        }
    }
    let dt = [
        partner_op.trans[0] - self_op.trans[0],
        partner_op.trans[1] - self_op.trans[1],
        partner_op.trans[2] - self_op.trans[2],
    ];
    let t_rel = [
        rs[0] * dt[0] + rs[3] * dt[1] + rs[6] * dt[2],
        rs[1] * dt[0] + rs[4] * dt[1] + rs[7] * dt[2],
        rs[2] * dt[0] + rs[5] * dt[1] + rs[8] * dt[2],
    ];
    pvault_core::types::RawAssemblyOp {
        rot_3x3: r_rel,
        trans: t_rel,
        ..*partner_op
    }
}

fn build_canonical_poly_indices(
    n_atoms: usize,
    gap_runs: &[pvault_3d::nerf::PolymerGapRun],
) -> Vec<i64> {
    if n_atoms == 0 {
        return Vec::new();
    }
    let canon = pvault_3d::nerf::canonicalize_polymer_gap_runs(gap_runs, n_atoms);
    let mut out = Vec::with_capacity(n_atoms);
    let mut cur = 0i64;
    let mut cursor = 0usize;
    out.push(0);
    for r in 1..n_atoms {
        let mut extra = 0i64;
        while cursor < canon.len() && usize::from(canon[cursor].atom_idx) == r {
            extra += i64::from(canon[cursor].missing_residues);
            cursor += 1;
        }
        cur += 1 + extra;
        out.push(cur);
    }
    out
}

fn build_partner_chain_membrane_labels(
    residues: &[Residue],
) -> Option<Vec<pvault_3d::MembraneResidueLabel>> {
    if residues.is_empty()
        || pvault_core::biophysics::count_tm_helices_19(
            pvault_core::types::PolypeptideSlice::full_length(residues),
        ) == 0
    {
        return None;
    }
    let identity_map: Vec<Option<usize>> = (0..residues.len()).map(Some).collect();
    pvault_3d::build_atom_membrane_labels(residues, &identity_map, residues.len())
}

struct CachedPartnerComplexChain {
    atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    residues: Vec<Residue>,
    orig_poly_idx: Vec<i64>,
    membrane_labels: Option<Vec<pvault_3d::MembraneResidueLabel>>,
    auth_chain_tag: Option<pvault_core::epistasis::SmallAsciiTag>,
    center: [f32; 3],
    radius: f32,
}

fn extract_partner_chain_tag(accession: &str) -> Option<pvault_core::epistasis::SmallAsciiTag> {
    let suffix = accession.rsplit_once('_').map_or(accession, |(_, s)| s);
    pvault_core::epistasis::SmallAsciiTag::from_ascii_str(suffix)
}

fn load_cached_partner_complex_chain(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    partner_cid: P3dChainId,
) -> Option<CachedPartnerComplexChain> {
    let chain = p3d_reader.load_chain(partner_cid).ok()?;
    let atoms = chain
        .ensemble
        .state0
        .reconstruct_full(&chain.residues)
        .ok()?;
    if atoms.len() != chain.residues.len() || atoms.is_empty() {
        return None;
    }
    let (center, radius) = compute_atoms_bounding_sphere(&atoms)?;
    let orig_poly_idx = build_canonical_poly_indices(atoms.len(), &chain.ensemble.state0.gap_runs);
    let membrane_labels = build_partner_chain_membrane_labels(&chain.residues);
    let auth_chain_tag = extract_partner_chain_tag(&chain.accession);
    Some(CachedPartnerComplexChain {
        atoms,
        residues: chain.residues,
        orig_poly_idx,
        membrane_labels,
        auth_chain_tag,
        center,
        radius,
    })
}

#[inline]
fn is_finite_backbone_ncaco(a: &pvault_3d::nerf::BackboneResidueAtoms) -> bool {
    is_finite_xyz3(a.n) && is_finite_xyz3(a.ca) && is_finite_xyz3(a.c) && is_finite_xyz3(a.o)
}

struct RetainedPartnerOpData {
    rel_atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    partner_cid: P3dChainId,
}

#[derive(Copy, Clone)]
struct PartnerCropCandidate {
    op_slot: usize,
    orig_idx: usize,
    min_d2: f32,
}

fn scan_partner_within_ca_cutoff(
    self_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    self_ca_blocks: Option<&[pvault_3d::state3di::CaBlockAabb]>,
    partner_rel_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    op_slot: usize,
    cutoff_a: f32,
    out: &mut Vec<PartnerCropCandidate>,
) -> bool {
    let cutoff_sq = cutoff_a * cutoff_a;
    let prune_sq = cutoff_sq.mul_add(1.0 + 1e-5, 1e-5);
    let mut any_found = false;
    for (j, p_atom) in partner_rel_atoms.iter().enumerate() {
        if !is_finite_backbone_ncaco(p_atom) {
            continue;
        }
        let p_ca = p_atom.ca;
        let mut best_d2 = f32::INFINITY;
        if let Some(blocks) = self_ca_blocks {
            for (b_idx, blk) in blocks.iter().enumerate() {
                if blk.min_dist_sq_to_point(p_ca) > prune_sq.min(best_d2.mul_add(1.0 + 1e-5, 1e-5))
                {
                    continue;
                }
                let s0 = b_idx * pvault_3d::state3di::CA_BLOCK_LEN;
                let s1 = (s0 + pvault_3d::state3di::CA_BLOCK_LEN).min(self_atoms.len());
                for s_atom in &self_atoms[s0..s1] {
                    if is_finite_xyz3(s_atom.ca) {
                        best_d2 = best_d2.min(dist_sq(p_ca, s_atom.ca));
                    }
                }
            }
        } else {
            for s_atom in self_atoms {
                if is_finite_xyz3(s_atom.ca) {
                    best_d2 = best_d2.min(dist_sq(p_ca, s_atom.ca));
                }
            }
        }
        if best_d2.is_finite() && best_d2 <= cutoff_sq {
            out.push(PartnerCropCandidate {
                op_slot,
                orig_idx: j,
                min_d2: best_d2,
            });
            any_found = true;
        }
    }
    any_found
}

struct RetainedPartnerSlotView<'a> {
    atoms: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    residues: &'a [Residue],
    orig_poly_idx: &'a [i64],
    membrane_labels: Option<&'a [pvault_3d::MembraneResidueLabel]>,
}

fn finalize_partner_crop_context(
    slots: &[Option<RetainedPartnerSlotView<'_>>],
    mut candidates: Vec<PartnerCropCandidate>,
    budget: usize,
) -> Option<pvault_3d::PartnerBackboneContext> {
    if candidates.is_empty() || budget == 0 {
        return None;
    }
    if candidates.len() > budget {
        candidates.sort_unstable_by(|a, b| {
            a.min_d2
                .total_cmp(&b.min_d2)
                .then_with(|| a.op_slot.cmp(&b.op_slot))
                .then_with(|| a.orig_idx.cmp(&b.orig_idx))
        });
        candidates.truncate(budget);
    }
    // Re-sort by (op_slot, orig_idx) so every partner copy occupies a contiguous ascending span.
    candidates.sort_unstable_by(|a, b| {
        a.op_slot
            .cmp(&b.op_slot)
            .then_with(|| a.orig_idx.cmp(&b.orig_idx))
    });

    let any_tm = candidates.iter().any(|c| {
        slots
            .get(c.op_slot)
            .and_then(Option::as_ref)
            .is_some_and(|s| s.membrane_labels.is_some())
    });

    let n = candidates.len();
    let mut atoms = Vec::with_capacity(n);
    let mut residues = Vec::with_capacity(n);
    let mut chain_ids = Vec::with_capacity(n);
    let mut partner_orig_res_idx = Vec::with_capacity(n);
    let mut partner_gap_runs = Vec::new();
    let mut membrane_labels = any_tm.then(|| Vec::with_capacity(n));

    let mut cur_op_slot: Option<usize> = None;
    let mut cur_chain_id: u16 = 0;
    let mut prev_poly_idx: i64 = 0;

    for cand in candidates {
        let Some(slot) = slots.get(cand.op_slot).and_then(Option::as_ref) else {
            continue;
        };
        let out_idx = atoms.len();
        let poly_idx = slot.orig_poly_idx[cand.orig_idx];
        if cur_op_slot == Some(cand.op_slot) {
            let delta = poly_idx.saturating_sub(prev_poly_idx);
            if delta > 1 {
                let missing =
                    u16::try_from((delta - 1).min(i64::from(u16::MAX))).unwrap_or(u16::MAX);
                let atom_idx = u16::try_from(out_idx).ok()?;
                partner_gap_runs.push(pvault_3d::nerf::PolymerGapRun {
                    atom_idx,
                    missing_residues: missing,
                });
            }
        } else {
            cur_op_slot = Some(cand.op_slot);
            cur_chain_id = cur_chain_id.checked_add(1)?;
        }
        prev_poly_idx = poly_idx;
        let orig_res_u16 =
            u16::try_from(poly_idx.clamp(0, i64::from(u16::MAX))).unwrap_or(u16::MAX);
        atoms.push(slot.atoms[cand.orig_idx]);
        residues.push(slot.residues[cand.orig_idx]);
        chain_ids.push(cur_chain_id);
        partner_orig_res_idx.push(orig_res_u16);
        if let Some(ref mut mem_out) = membrane_labels {
            let lbl = slot
                .membrane_labels
                .and_then(|ls| ls.get(cand.orig_idx).copied())
                .unwrap_or(pvault_3d::MembraneResidueLabel::Soluble);
            mem_out.push(lbl);
        }
    }

    (!atoms.is_empty()).then_some(pvault_3d::PartnerBackboneContext {
        atoms,
        residues,
        chain_ids,
        partner_orig_res_idx,
        partner_gap_runs,
        membrane_labels,
    })
}

struct Assembly1SelfFrame {
    dedup_ops: Vec<pvault_core::types::RawAssemblyOp>,
    self_idx: usize,
    self_op: pvault_core::types::RawAssemblyOp,
    self_center_local: [f32; 3],
    self_center_world: [f32; 3],
    self_radius: f32,
}

fn prepare_assembly1_self_frame(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    chain_id: P3dChainId,
    self_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
) -> Option<Assembly1SelfFrame> {
    if self_atoms.is_empty() {
        return None;
    }
    let meta = p3d_reader.chain_assembly_meta(chain_id)?;
    if !meta.has_assembly1_meta() || !meta.in_assembly1() || meta.assembly1_total_chains <= 1 {
        return None;
    }
    let entry_id = p3d_reader.assembly_entry_id(chain_id)?;
    let mut dedup_ops = dedup_valid_assembly1_ops(p3d_reader.assembly_ops_for_entry(entry_id));
    dedup_ops.sort_unstable_by_key(canonical_se3_pose_key);
    let self_idx = dedup_ops
        .iter()
        .position(|op| op.source_chain_id == chain_id.get() && op.is_exact_identity())
        .or_else(|| {
            dedup_ops
                .iter()
                .position(|op| op.source_chain_id == chain_id.get())
        })?;
    let self_op = dedup_ops[self_idx];
    let (self_center_local, self_radius) = compute_atoms_bounding_sphere(self_atoms)?;
    let self_center_world = self_op.transform_point(self_center_local);
    Some(Assembly1SelfFrame {
        dedup_ops,
        self_idx,
        self_op,
        self_center_local,
        self_center_world,
        self_radius,
    })
}

/// Resolves both the `<= 8.0 Å` $C_\alpha$/$C_\beta$ `PV3DASM2` Biological Assembly 1 oligomeric
/// interface contact mask AND the `<= 15.0 Å` $C_\alpha$ multi-chain `PVVEP07` partner
/// backbone context in a **single fused pass** over Biological Assembly 1 partner ops
/// (`INV-PVVEP-MULTICHAIN-ASM-1`).
///
/// Guarantees:
/// - $O(1)$ zero-allocation fast-exit (`None`) for monomers (`assembly1_total_chains <= 1`) or
///   chains lacking `PV3DASM2` metadata.
/// - Deterministic partner op ordering (`canonical_se3_pose_key`), proper-$SE(3)$ relative frame
///   transformation ($T_{\text{rel}} = T_{\text{self}}^{-1} \circ T_{\text{partner}}$), contiguous
///   distinct partner `chain_ids >= 1`, exact `PolymerGapRun` injection across cropped segments,
///   and strict `target_len + partner_len <= max_total_residues` closest-residue budgeting.
fn format_partner_interface_tag(
    is_homomer: bool,
    total_homomer_mates: usize,
    sym_copy_count: &mut usize,
    auth_chain_tag: Option<pvault_core::epistasis::SmallAsciiTag>,
) -> Option<pvault_core::epistasis::SmallAsciiTag> {
    if is_homomer {
        *sym_copy_count += 1;
        if total_homomer_mates <= 1 {
            pvault_core::epistasis::SmallAsciiTag::from_ascii_str("sym")
        } else {
            pvault_core::epistasis::SmallAsciiTag::from_ascii_str(&format!("sym{sym_copy_count}"))
        }
    } else {
        auth_chain_tag.or_else(|| pvault_core::epistasis::SmallAsciiTag::from_ascii_str("P"))
    }
}

fn merge_partner_interface_contacts(
    scratch_tenths: &[Option<u16>],
    partner_tag: Option<pvault_core::epistasis::SmallAsciiTag>,
    mask: &mut [bool],
    best_contacts: &mut [Option<(pvault_core::epistasis::SmallAsciiTag, u16)>],
) {
    for (i, &opt_d) in scratch_tenths.iter().enumerate() {
        let Some(d_tenths) = opt_d else {
            continue;
        };
        mask[i] = true;
        if let Some(tag) = partner_tag {
            let replace = match best_contacts[i] {
                None => true,
                Some((cur_tag, cur_d)) => (d_tenths, tag.as_str()) < (cur_d, cur_tag.as_str()),
            };
            if replace {
                best_contacts[i] = Some((tag, d_tenths));
            }
        }
    }
}

fn transform_partner_atoms_if_in_range(
    frame: &Assembly1SelfFrame,
    op: &pvault_core::types::RawAssemblyOp,
    cached: &CachedPartnerComplexChain,
    max_cutoff: f32,
) -> Option<([f32; 3], Vec<pvault_3d::nerf::BackboneResidueAtoms>)> {
    let partner_center_world = op.transform_point(cached.center);
    let max_sep = frame.self_radius + cached.radius + max_cutoff + 1e-2;
    if dist_sq(frame.self_center_world, partner_center_world) > max_sep * max_sep {
        return None;
    }
    let rel_op = compose_relative_se3_op(&frame.self_op, op);
    let rel_atoms = if rel_op.is_exact_identity() {
        cached.atoms.clone()
    } else {
        transform_backbone_atoms_by_op(&cached.atoms, &rel_op)
    };
    Some((partner_center_world, rel_atoms))
}

struct OligomerInterfaceAccum {
    mask: Vec<bool>,
    best_contacts: Vec<Option<(pvault_core::epistasis::SmallAsciiTag, u16)>>,
    scratch_tenths: Vec<Option<u16>>,
    any_contact: bool,
    sym_copy_count: usize,
    total_homomer_mates: usize,
}

impl OligomerInterfaceAccum {
    fn new(self_len: usize, total_homomer_mates: usize) -> Self {
        Self {
            mask: vec![false; self_len],
            best_contacts: vec![None; self_len],
            scratch_tenths: vec![None; self_len],
            any_contact: false,
            sym_copy_count: 0,
            total_homomer_mates,
        }
    }

    fn record_partner_if_in_cutoff(
        &mut self,
        self_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
        rel_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
        is_homomer: bool,
        auth_chain_tag: Option<pvault_core::epistasis::SmallAsciiTag>,
        iface_cutoff: f32,
    ) {
        self.scratch_tenths.fill(None);
        if pvault_3d::hse::compute_interchain_interface_min_dist_tenths(
            self_atoms,
            rel_atoms,
            iface_cutoff,
            &mut self.scratch_tenths,
        ) {
            self.any_contact = true;
            let partner_tag = format_partner_interface_tag(
                is_homomer,
                self.total_homomer_mates,
                &mut self.sym_copy_count,
                auth_chain_tag,
            );
            merge_partner_interface_contacts(
                &self.scratch_tenths,
                partner_tag,
                &mut self.mask,
                &mut self.best_contacts,
            );
        }
    }
}

/// Resolves `PV3DASM2` Biological Assembly 1 oligomer interface contacts and `PVVEP07`
/// multichain backbone partner context for `chain_id`, admitting all Assembly 1 partners.
///
/// For single-chain monomer audits that exclude cross-species exogenous partners, use
/// [`resolve_pv3dasm2_oligomer_context_with_filter`].
#[must_use]
pub fn resolve_pv3dasm2_oligomer_context(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    chain_id: P3dChainId,
    self_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    max_total_residues: usize,
) -> Option<Pv3dAsm2OligomerContext> {
    resolve_pv3dasm2_oligomer_context_with_filter(
        p3d_reader,
        chain_id,
        self_atoms,
        max_total_residues,
        AssemblyPartnerFilter::IncludeAllAssembly1Partners,
        None,
    )
}

#[derive(Copy, Clone)]
struct AssemblyPartnerFilterCtx<'a> {
    p3d_reader:
        &'a pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    self_cid: P3dChainId,
    self_tax: u32,
    filter: AssemblyPartnerFilter,
    tax_reader: Option<&'a pvault_storage::taxonomy::TaxPvtaxView>,
}

impl<'a> AssemblyPartnerFilterCtx<'a> {
    #[inline]
    fn new(
        p3d_reader: &'a pvault_storage::p3d::StructureVaultReader<
            pvault_storage::p3d::LocalP3dMmapStorage,
        >,
        self_cid: P3dChainId,
        filter: AssemblyPartnerFilter,
        tax_reader: Option<&'a pvault_storage::taxonomy::TaxPvtaxView>,
    ) -> Self {
        let self_tax = if filter == AssemblyPartnerFilter::ExcludeCrossSpeciesPartners {
            chain_tax_id_raw(p3d_reader, self_cid)
        } else {
            0
        };
        Self {
            p3d_reader,
            self_cid,
            self_tax,
            filter,
            tax_reader,
        }
    }

    #[inline]
    fn skips(self, partner_cid: P3dChainId) -> bool {
        should_skip_assembly_partner_chain(
            self.p3d_reader,
            self.self_cid,
            self.self_tax,
            partner_cid,
            self.filter,
            self.tax_reader,
        )
    }
}

fn finalize_pv3dasm2_partner_crop_context(
    retained_ops: &[RetainedPartnerOpData],
    partner_cache: &std::collections::HashMap<P3dChainId, Option<CachedPartnerComplexChain>>,
    candidates: Vec<PartnerCropCandidate>,
    partner_budget: usize,
) -> Option<pvault_3d::PartnerBackboneContext> {
    let slots: Vec<Option<RetainedPartnerSlotView<'_>>> = retained_ops
        .iter()
        .map(|op_data| {
            let cached = partner_cache.get(&op_data.partner_cid)?.as_ref()?;
            Some(RetainedPartnerSlotView {
                atoms: &op_data.rel_atoms,
                residues: &cached.residues,
                orig_poly_idx: &cached.orig_poly_idx,
                membrane_labels: cached.membrane_labels.as_deref(),
            })
        })
        .collect();
    finalize_partner_crop_context(&slots, candidates, partner_budget)
}

/// Filter-aware sibling of [`resolve_pv3dasm2_oligomer_context`] supporting single-chain monomer
/// exogenous-partner exclusion (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`).
#[must_use]
pub fn resolve_pv3dasm2_oligomer_context_with_filter(
    p3d_reader: &pvault_storage::p3d::StructureVaultReader<
        pvault_storage::p3d::LocalP3dMmapStorage,
    >,
    chain_id: P3dChainId,
    self_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    max_total_residues: usize,
    filter: AssemblyPartnerFilter,
    tax_reader: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> Option<Pv3dAsm2OligomerContext> {
    let frame = prepare_assembly1_self_frame(p3d_reader, chain_id, self_atoms)?;
    let iface_cutoff = pvault_3d::hse::OLIGOMER_INTERFACE_CONTACT_CUTOFF_A;
    let crop_cutoff = PARTNER_INTERFACE_CROP_CUTOFF_A;
    let partner_budget = max_total_residues.saturating_sub(self_atoms.len());
    let self_ca_blocks = (partner_budget > 0
        && self_atoms.len() >= pvault_3d::state3di::CA_BLOCK_MIN_CHAIN_LEN)
        .then(|| pvault_3d::state3di::CaBlockAabb::from_points_with(self_atoms, |a| a.ca));
    let partner_filter = AssemblyPartnerFilterCtx::new(p3d_reader, chain_id, filter, tax_reader);

    let mut partner_cache: std::collections::HashMap<
        P3dChainId,
        Option<CachedPartnerComplexChain>,
    > = std::collections::HashMap::new();
    let total_homomer_mates = frame
        .dedup_ops
        .iter()
        .enumerate()
        .filter(|&(i, op)| i != frame.self_idx && op.source_chain_id == chain_id.get())
        .count();
    let mut iface = OligomerInterfaceAccum::new(self_atoms.len(), total_homomer_mates);
    let mut retained_ops: Vec<RetainedPartnerOpData> = Vec::new();
    let mut candidates: Vec<PartnerCropCandidate> = Vec::new();
    let mut partners_evaluated = 0usize;

    for (idx, &op) in frame.dedup_ops.iter().enumerate() {
        if idx == frame.self_idx
            || (op.source_chain_id == chain_id.get()
                && is_near_duplicate_self_pose(
                    &frame.self_op,
                    &op,
                    frame.self_center_local,
                    frame.self_center_world,
                ))
        {
            continue;
        }
        let Some(partner_cid) =
            P3dChainId::new(op.source_chain_id).filter(|&cid| !partner_filter.skips(cid))
        else {
            continue;
        };
        let Some(cached) = partner_cache
            .entry(partner_cid)
            .or_insert_with(|| load_cached_partner_complex_chain(p3d_reader, partner_cid))
            .as_ref()
        else {
            continue;
        };
        partners_evaluated += 1;
        let Some((partner_center_world, rel_atoms)) =
            transform_partner_atoms_if_in_range(&frame, &op, cached, crop_cutoff.max(iface_cutoff))
        else {
            continue;
        };

        let iface_max_sep = frame.self_radius + cached.radius + iface_cutoff + 1e-2;
        if dist_sq(frame.self_center_world, partner_center_world) <= iface_max_sep * iface_max_sep {
            iface.record_partner_if_in_cutoff(
                self_atoms,
                &rel_atoms,
                partner_cid == chain_id,
                cached.auth_chain_tag,
                iface_cutoff,
            );
        }
        if partner_budget > 0
            && scan_partner_within_ca_cutoff(
                self_atoms,
                self_ca_blocks.as_deref(),
                &rel_atoms,
                retained_ops.len(),
                crop_cutoff,
                &mut candidates,
            )
        {
            retained_ops.push(RetainedPartnerOpData {
                rel_atoms,
                partner_cid,
            });
        }
    }

    let interface_mask = iface.any_contact.then_some(iface.mask);
    let interface_contacts = iface.any_contact.then_some(iface.best_contacts);
    let partner_context = finalize_pv3dasm2_partner_crop_context(
        &retained_ops,
        &partner_cache,
        candidates,
        partner_budget,
    );
    (partners_evaluated > 0 || interface_mask.is_some() || partner_context.is_some()).then_some(
        Pv3dAsm2OligomerContext {
            interface_mask,
            interface_contacts,
            partner_context,
            partners_evaluated,
        },
    )
}

/// Borrowed target chain descriptor for [`build_same_frame_oligomer_context`]
/// (`INV-INLINE-MULTICHAIN-PARTNER-SSOT-1`, `INV-PREDICTED-PARTNER-PLDDT-GUARD-2`).
#[derive(Copy, Clone, Debug)]
pub struct SameFrameSelfChain<'a> {
    pub atoms: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    pub quality: pvault_3d::PerResidue3dQuality<'a>,
}

/// Borrowed sibling partner chain descriptor in the same model-0 world coordinate frame for
/// [`build_same_frame_oligomer_context`] (`INV-INLINE-MULTICHAIN-PARTNER-SSOT-1`).
#[derive(Copy, Clone, Debug)]
pub struct SameFramePartnerChain<'a> {
    pub atoms: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    pub residues: &'a [Residue],
    pub gap_runs: &'a [pvault_3d::nerf::PolymerGapRun],
    pub quality: pvault_3d::PerResidue3dQuality<'a>,
    pub chain_label: &'a str,
}

struct RetainedSameFramePartner<'a> {
    atoms: std::borrow::Cow<'a, [pvault_3d::nerf::BackboneResidueAtoms]>,
    residues: &'a [Residue],
    orig_poly_idx: Vec<i64>,
    membrane_labels: Option<Vec<pvault_3d::MembraneResidueLabel>>,
}

/// Builds a [`Pv3dAsm2OligomerContext`] (`8.0 Å` dual $C_\alpha$/$C_\beta$ interface mask/contacts
/// and `15.0 Å` $C_\alpha$ cropped partner backbones capped at
/// `min(max_total_residues - self_atoms.len(), PVVEP07_MAX_PARTNER_RESIDUES)`) directly from
/// sibling chains already sharing the target chain's model-0 world coordinate frame
/// (`INV-INLINE-MULTICHAIN-PARTNER-SSOT-1`).
///
/// On predicted structures (`PerResidue3dQuality::PredictedPlddt`), residues with valid decoded
/// `pLDDT < 50` are masked to non-finite coordinates before distance scanning and partner cropping
/// (`INV-PREDICTED-PARTNER-PLDDT-GUARD-2`), preserving original residue indices for exact
/// `PolymerGapRun` injection while preventing disordered floating tails from creating false
/// interfaces or steric walls. Experimental and unannotated structures retain all finite
/// coordinates with zero extra allocation (`Cow::Borrowed`).
#[must_use]
pub fn build_same_frame_oligomer_context(
    self_chain: &SameFrameSelfChain<'_>,
    partners: &[SameFramePartnerChain<'_>],
    max_total_residues: usize,
) -> Option<Pv3dAsm2OligomerContext> {
    if self_chain.atoms.is_empty() || partners.is_empty() {
        return None;
    }
    let masked_self =
        pvault_3d::mask_low_plddt_backbone_atoms(self_chain.atoms, self_chain.quality);
    let (self_center, self_radius) = compute_atoms_bounding_sphere(&masked_self)?;

    let iface_cutoff = pvault_3d::hse::OLIGOMER_INTERFACE_CONTACT_CUTOFF_A;
    let crop_cutoff = PARTNER_INTERFACE_CROP_CUTOFF_A;
    let max_cutoff = crop_cutoff.max(iface_cutoff);
    let partner_budget = max_total_residues
        .saturating_sub(self_chain.atoms.len())
        .min(pvault_core::biophysics::pvvep::PVVEP07_MAX_PARTNER_RESIDUES);
    let self_ca_blocks = (partner_budget > 0
        && masked_self.len() >= pvault_3d::state3di::CA_BLOCK_MIN_CHAIN_LEN)
        .then(|| pvault_3d::state3di::CaBlockAabb::from_points_with(&masked_self, |a| a.ca));

    let mut iface = OligomerInterfaceAccum::new(self_chain.atoms.len(), 0);
    let mut retained: Vec<RetainedSameFramePartner<'_>> = Vec::new();
    let mut candidates: Vec<PartnerCropCandidate> = Vec::new();
    let mut partners_evaluated = 0usize;

    for partner in partners {
        if partner.atoms.is_empty() || partner.atoms.len() != partner.residues.len() {
            continue;
        }
        let masked_partner =
            pvault_3d::mask_low_plddt_backbone_atoms(partner.atoms, partner.quality);
        let Some((p_center, p_radius)) = compute_atoms_bounding_sphere(&masked_partner) else {
            continue;
        };
        partners_evaluated += 1;
        let max_sep = self_radius + p_radius + max_cutoff + 1e-2;
        if dist_sq(self_center, p_center) > max_sep * max_sep {
            continue;
        }
        let iface_max_sep = self_radius + p_radius + iface_cutoff + 1e-2;
        if dist_sq(self_center, p_center) <= iface_max_sep * iface_max_sep {
            let auth_tag =
                pvault_core::epistasis::SmallAsciiTag::from_ascii_str(partner.chain_label);
            iface.record_partner_if_in_cutoff(
                &masked_self,
                &masked_partner,
                false,
                auth_tag,
                iface_cutoff,
            );
        }
        if partner_budget > 0
            && scan_partner_within_ca_cutoff(
                &masked_self,
                self_ca_blocks.as_deref(),
                &masked_partner,
                retained.len(),
                crop_cutoff,
                &mut candidates,
            )
        {
            let orig_poly_idx = build_canonical_poly_indices(partner.atoms.len(), partner.gap_runs);
            let membrane_labels = build_partner_chain_membrane_labels(partner.residues);
            retained.push(RetainedSameFramePartner {
                atoms: masked_partner,
                residues: partner.residues,
                orig_poly_idx,
                membrane_labels,
            });
        }
    }

    let interface_mask = iface.any_contact.then_some(iface.mask);
    let interface_contacts = iface.any_contact.then_some(iface.best_contacts);
    let slots: Vec<Option<RetainedPartnerSlotView<'_>>> = retained
        .iter()
        .map(|p| {
            Some(RetainedPartnerSlotView {
                atoms: &p.atoms,
                residues: p.residues,
                orig_poly_idx: &p.orig_poly_idx,
                membrane_labels: p.membrane_labels.as_deref(),
            })
        })
        .collect();
    let partner_context = finalize_partner_crop_context(&slots, candidates, partner_budget);
    (partners_evaluated > 0 || interface_mask.is_some() || partner_context.is_some()).then_some(
        Pv3dAsm2OligomerContext {
            interface_mask,
            interface_contacts,
            partner_context,
            partners_evaluated,
        },
    )
}

#[inline]
const fn mix_oligomer_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn canonical_oligomer_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0
    } else if v.is_nan() {
        f32::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

struct OligomerDigest128 {
    lo: u64,
    hi: u64,
}

impl OligomerDigest128 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self {
            lo: mix_oligomer_splitmix64(seed),
            hi: mix_oligomer_splitmix64(seed ^ 0xa5a5_5a5a_f0f0_0f0f),
        }
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.lo = mix_oligomer_splitmix64(self.lo ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15));
        self.hi = mix_oligomer_splitmix64(
            self.hi.rotate_left(17) ^ v.wrapping_mul(0xd6e8_feb8_6659_fd93),
        );
    }

    #[inline]
    fn write_xyz(&mut self, p: [f32; 3]) {
        let a = u64::from(canonical_oligomer_f32_bits(p[0]));
        let b = u64::from(canonical_oligomer_f32_bits(p[1]));
        let c = u64::from(canonical_oligomer_f32_bits(p[2]));
        self.write_u64(a | (b << 32));
        self.write_u64(c);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            self.write_u64(u64::from_le_bytes(c));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.write_u64(u64::from_le_bytes(tail));
        }
    }

    #[inline]
    const fn finish_nonzero(self) -> (u64, u64) {
        if self.lo == 0 && self.hi == 0 {
            (1, 0)
        } else {
            (self.lo, self.hi)
        }
    }
}

/// Computes a deterministic non-zero 128-bit content hash over a [`Pv3dAsm2OligomerContext`]
/// so `ChainVepCache` strictly isolates monomer vs. complex and shifted-partner evaluations
/// (`(0, 0)` is strictly reserved for `None`; `INV-MONOMER-ZERO-OVERHEAD-4`).
#[must_use]
pub fn hash_oligomer_context_128(ctx: &Pv3dAsm2OligomerContext) -> (u64, u64) {
    let mut h = OligomerDigest128::new(0x4f4c_4947_4354_5801);
    h.write_u64(ctx.partners_evaluated as u64);
    match ctx.interface_mask.as_deref() {
        None => h.write_u64(0),
        Some(mask) => {
            h.write_u64(1);
            h.write_u64(mask.len() as u64);
            for chunk in mask.chunks(64) {
                let mut bits = 0u64;
                for (bit, &flag) in chunk.iter().enumerate() {
                    if flag {
                        bits |= 1u64 << bit;
                    }
                }
                h.write_u64(bits);
            }
        }
    }
    match ctx.interface_contacts.as_deref() {
        None => h.write_u64(0),
        Some(contacts) => {
            h.write_u64(1);
            h.write_u64(contacts.len() as u64);
            for slot in contacts {
                match slot {
                    None => h.write_u64(0),
                    Some((tag, dist_tenths)) => {
                        h.write_u64(u64::from(*dist_tenths) | (1u64 << 16));
                        h.write_bytes(tag.as_str().as_bytes());
                    }
                }
            }
        }
    }
    match ctx.partner_context.as_ref() {
        None => h.write_u64(0),
        Some(partner) => {
            h.write_u64(1);
            h.write_u64(partner.atoms.len() as u64);
            for atom in &partner.atoms {
                h.write_xyz(atom.n);
                h.write_xyz(atom.ca);
                h.write_xyz(atom.c);
                h.write_xyz(atom.o);
                h.write_xyz(atom.cb);
            }
            for &r in &partner.residues {
                h.write_u64(u64::from(r.as_u8()));
            }
            for (&cid, &orig) in partner.chain_ids.iter().zip(&partner.partner_orig_res_idx) {
                h.write_u64(u64::from(cid) | (u64::from(orig) << 16));
            }
            h.write_u64(partner.partner_gap_runs.len() as u64);
            for run in &partner.partner_gap_runs {
                h.write_u64(u64::from(run.atom_idx) | (u64::from(run.missing_residues) << 16));
            }
        }
    }
    h.finish_nonzero()
}
