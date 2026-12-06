//! Field catalog, predicate sum types, and domain architecture patterns for the 4-Tier Filter Mini-DSL.

use crate::prosite::PrositePattern;
use pvault_3d::ConstellationSpec;
use pvault_core::biophysics::{BiophysicsMetric, TerminalMetricKind, TerminusKind};
use pvault_core::predicates::{
    BoolPredicate, BoundKind, ConformationFilter, NumericPredicate, Polarized, PredicatePolarity,
    RangeBound, TerminalWindowPredicate,
};
use pvault_core::types::{
    ClusterId, CofactorCode, LicenseKind, Percentage, PfamTier, SeqId, StructureSource,
    SubcellularLocation, TaxId,
};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Closed 5-tier execution cost hierarchy (`Option<EvalCostTier>` is 1 byte via niche optimization).
///
/// Discriminants are ordered strictly by ascending evaluation cost (`Tier 0 -> Tier 1 -> Tier 2 -> Tier 3B -> Tier 3A`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EvalCostTier {
    /// Tier 0: Precomputed `RoaringBitmap`s, binary-searched index tables, and handle bitmaps.
    Tier0IndexBitmap = 1,
    /// Tier 1: `ClusterDir` (`RawClusterMeta`) and `CentroidEntropyArena` SWAR `popcnt`.
    Tier1ClusterDir = 2,
    /// Tier 2: `SeqDir` (`RawSeqEntry`) linear candidate refinement.
    Tier2SeqDir = 3,
    /// Tier 3B: `.p3d` `ChainDir`, `ConformationDir`, and State 0 `SecondaryStructure` torsion frame scan.
    Tier3BStructure3D = 4,
    /// Tier 3A: 1D `AaComposition` (`[u16; 20]`) biophysical evaluation over `CentroidArena` + `DeltaArena`.
    Tier3ABiophysics1D = 5,
}

const _: () = assert!(core::mem::size_of::<Option<EvalCostTier>>() == 1);

/// Closed attribute resolution policy for every canonical `WHERE` field evaluated over
/// `FROM structures` (`INV-P3D-PE-AUTHORITY-5`, `Option<ChainAttrResolution>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ChainAttrResolution {
    /// Evaluated natively on `.p3d` / `.p3d.p1d` (exact chain-level attribute).
    ChainNative = 1,
    /// Single-valued curated protein attribute where highest-authority curated values (`1..=5`)
    /// mask unannotated sentinels (`0` / `None`) across attached vaults.
    CuratedSingleValued = 2,
    /// Multi-valued or source-existential attribute spanning `.p3d.p1d` and/or relational vaults.
    MultiValuedExistential = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ChainAttrResolution>>() == 1);

/// Closed `.p3d` presence & nullability classification driving context-aware `ABS` tautology
/// lowering and chain-space semantics (`Option<P3dPresenceKind>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum P3dPresenceKind {
    /// Total, non-nullable on every `.p3d` chain (`U_p3d`).
    ChainNativeTotal = 1,
    /// Strictly relational-only `.pvault` field requiring a joined `.pvault` sequence record on
    /// `FROM structures` (orphan `.p3d` chains strictly excluded on positive presence).
    RelationalRequired = 2,
    /// Nullable on `.p3d` chains depending on structure modality, DSSP availability, or
    /// multi-conformation presence (`plddt`, `b_factor`, `resolution`, `*_pct`, `hinge_*`).
    ModalityGuarded = 3,
    /// Guarded by intact N- or C-terminus status (`n_term_*`, `c_term_*`).
    TerminusGuarded = 4,
    /// Spans `0..=5` (`0` = unannotated / non-`UniProt`, `1..=5` = `UniProt` PE levels).
    PeNullable = 5,
    /// Total (`>= 1`) strictly inside `chain(...)` (`ChainScope`); requires `has_3d = true` in
    /// `VaultSeq`, `ProteinScope`, and top-level/clustered `P3dChain`.
    ConformationsPresence = 6,
    /// Dual-source `.p3d.p1d` + `.pvault` existential field where orphan `.p3d` chains carrying
    /// `.p3d.p1d` metadata can satisfy positive predicates.
    DualSourceExistential = 7,
}

const _: () = assert!(core::mem::size_of::<Option<P3dPresenceKind>>() == 1);

/// Closed floating-point storage & precision policy (`INV-DSL-FLOAT-PRECISION-1`,
/// `Option<FloatPrecisionPolicy>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FloatPrecisionPolicy {
    /// Discrete integer, boolean, enum, string, motif, constellation, or architecture field.
    NotFloat = 1,
    /// Floating-point metric evaluated exactly in RAM without an 8-bit quantization split.
    ExactInRam = 2,
    /// Continuous 1D biophysical float stored as an 8-bit quantized byte in Section 6 `SoaBiophysView`.
    SoaQuantizedByte = 3,
    /// Molecular weight (`mw`): cluster-approximate `mw_da` in quantized mode vs. exact composition MW.
    ClusterApproxMw = 4,
}

const _: () = assert!(core::mem::size_of::<Option<FloatPrecisionPolicy>>() == 1);

/// Closed physical & parser `f32` domain specification for every canonical `WHERE` field
/// (`INV-SPOT-1`, `Option<FloatDomainSpec>` is 1 byte via niche optimization).
///
/// Drives **both** parser float-literal validation (`dsl::parser`) and `ABS(<field> - c)`
/// domain clamping (`dsl::optimizer::abs`) from a single source of truth on [`FieldCapabilities`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FloatDomainSpec {
    /// Non-float or integer-parsed field (`len`, `pe`, `conformations`, strings, booleans, enums).
    NotFloat = 1,
    /// Unbounded finite `f32`: `(-∞, +∞)` (`charge`, `gravy`, `max_hydro_19`, terminal windows).
    Unbounded = 2,
    /// Non-negative finite `f32`: `[0.0, +∞)`, rejecting leading `'+'` (`pi`, `mw`, `a280`,
    /// `aliphatic_index`, `seq_entropy`, `cys`, `pro`, `trp_tyr`, `hinge_residues`, `hinge_rmsd`).
    NonNegative = 3,
    /// Strictly positive finite `f32`: `(0.0, +∞)` (`resolution`).
    Positive = 4,
    /// Unit fraction finite `f32`: `[0.0, 1.0]` (`fcr`).
    UnitFraction = 5,
    /// Percentage finite `f32`: `[0.0, 100.0]` (`conserved_pct`, `cys_pct`, `aromatic_pct`,
    /// `pro_pct`, `plddt`, `min_plddt`, `helix_pct`, `sheet_pct`, `coil_pct`).
    Percentage = 6,
    /// Experimental crystallographic B-factor in Å²: `[0.5, 127.5]` (`b_factor`, `max_b_factor`).
    ExperimentalBFactor = 7,
}

const _: () = assert!(core::mem::size_of::<Option<FloatDomainSpec>>() == 1);

impl FloatDomainSpec {
    /// Returns `true` iff this field parses and lowers `NumericPredicate<f32>` literals.
    #[inline]
    #[must_use]
    pub const fn is_float_domain(self) -> bool {
        !matches!(self, Self::NotFloat)
    }

    /// Returns the finite lower physical/parser bound, if any.
    #[inline]
    #[must_use]
    pub const fn lower_bound(self) -> Option<RangeBound<f32>> {
        match self {
            Self::NotFloat | Self::Unbounded => None,
            Self::NonNegative | Self::UnitFraction | Self::Percentage => {
                Some(RangeBound::included(0.0))
            }
            Self::Positive => Some(RangeBound::excluded(0.0)),
            Self::ExperimentalBFactor => Some(RangeBound::included(0.5)),
        }
    }

    /// Returns the finite upper physical/parser bound, if any.
    #[inline]
    #[must_use]
    pub const fn upper_bound(self) -> Option<RangeBound<f32>> {
        match self {
            Self::NotFloat | Self::Unbounded | Self::NonNegative | Self::Positive => None,
            Self::UnitFraction => Some(RangeBound::included(1.0)),
            Self::Percentage => Some(RangeBound::included(100.0)),
            Self::ExperimentalBFactor => Some(RangeBound::included(127.5)),
        }
    }

    /// Returns `true` iff finite `v` lies inside this float domain.
    #[inline]
    #[must_use]
    pub fn contains(self, v: f32) -> bool {
        if !self.is_float_domain() || !v.is_finite() {
            return false;
        }
        let lo_ok = match self.lower_bound() {
            None => true,
            Some(RangeBound {
                value,
                kind: BoundKind::Included,
            }) => v >= value,
            Some(RangeBound {
                value,
                kind: BoundKind::Excluded,
            }) => v > value,
        };
        let hi_ok = match self.upper_bound() {
            None => true,
            Some(RangeBound {
                value,
                kind: BoundKind::Included,
            }) => v <= value,
            Some(RangeBound {
                value,
                kind: BoundKind::Excluded,
            }) => v < value,
        };
        lo_ok && hi_ok
    }

    /// Intersects a candidate lower bound with this domain's lower bound.
    #[inline]
    #[must_use]
    pub fn intersect_lo(self, bound: RangeBound<f32>) -> RangeBound<f32> {
        let Some(dlo) = self.lower_bound() else {
            return bound;
        };
        let val = if bound.value == 0.0 { 0.0 } else { bound.value };
        if val < dlo.value {
            dlo
        } else if val.total_cmp(&dlo.value).is_eq() {
            let kind = if bound.kind == BoundKind::Excluded || dlo.kind == BoundKind::Excluded {
                BoundKind::Excluded
            } else {
                BoundKind::Included
            };
            RangeBound {
                value: dlo.value,
                kind,
            }
        } else {
            bound
        }
    }

    /// Intersects a candidate upper bound with this domain's upper bound.
    #[inline]
    #[must_use]
    pub fn intersect_hi(self, bound: RangeBound<f32>) -> RangeBound<f32> {
        let Some(dhi) = self.upper_bound() else {
            return bound;
        };
        let val = if bound.value == 0.0 { 0.0 } else { bound.value };
        if val > dhi.value {
            dhi
        } else if val.total_cmp(&dhi.value).is_eq() {
            let kind = if bound.kind == BoundKind::Excluded || dhi.kind == BoundKind::Excluded {
                BoundKind::Excluded
            } else {
                BoundKind::Included
            };
            RangeBound {
                value: dhi.value,
                kind,
            }
        } else {
            bound
        }
    }
}

/// Closed orthogonal domain-layer classification inside `FROM structures` `protein(...)`
/// (`INV-P3D-PROTEIN-AUTHORITY-6`, `Option<DomainLayerRole>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DomainLayerRole {
    /// Never treated as an orthogonal domain-layer predicate inside `protein(...)`.
    Never = 1,
    /// Unconditionally orthogonal domain-layer (`arch`, `tier`).
    Always = 2,
    /// Domain-layer inside `protein(...)` iff `DomainSlice` vaults are attached and no
    /// `FullLengthProtein` vault carries `FamilyMappingMode::ExplicitFamilyNames` (`family`, `family_id`).
    WhenExplicitFamilyOnly = 3,
}

const _: () = assert!(core::mem::size_of::<Option<DomainLayerRole>>() == 1);

/// Compile-time exhaustive capability descriptor for every [`CanonicalFilterField`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FieldCapabilities {
    pub chain_resolution: ChainAttrResolution,
    pub p3d_presence: P3dPresenceKind,
    pub domain_layer_role: DomainLayerRole,
    pub float_precision_policy: FloatPrecisionPolicy,
    /// Single source of truth for parser & `ABS` float literal domain bounds (`INV-SPOT-1`).
    pub float_domain: FloatDomainSpec,
    /// `true` iff `.p3d.p1d` authoritative NCBI taxonomy masks relational fallback (`tax_id`, `clade`, `species`).
    pub tax_authority_bound: bool,
    /// `true` iff persisted and evaluated slice-locally in `.p3djoin` v9 `RawSlice3dSummary`
    /// (`plddt`, `min_plddt`, `b_factor`, `max_b_factor`, `helix_pct`, `sheet_pct`, `coil_pct`).
    pub domain_slice_local: bool,
    /// `true` iff `1:1` chain-native `.p3d`/`.p3d.p1d` total field safe to invert across `NOT`
    /// under `OptimizerUniverseScope::P3dChain` (`INV-P3D-CHAIN-EXPLAIN-AND-ARCH-5`).
    pub p3d_chain_native_total: bool,
}

const _: () = assert!(core::mem::size_of::<FieldCapabilities>() == 8);

impl FieldCapabilities {
    /// Returns `true` iff this field is unconditionally an orthogonal domain-layer predicate
    /// (`arch`, `tier`).
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn is_domain_layer(self) -> bool {
        matches!(self.domain_layer_role, DomainLayerRole::Always)
    }

    /// Returns `true` iff this field can be absent/`NULL` on some `.p3d` chains under
    /// `FROM structures` (`P3dChain`), so negated predicates (`!=`, `NOT BETWEEN`, `NOT IN`)
    /// must never fold into contradiction against positive domains.
    #[inline]
    #[must_use]
    pub const fn is_nullable_in_p3d_chain(self) -> bool {
        !matches!(
            self.p3d_presence,
            P3dPresenceKind::ChainNativeTotal | P3dPresenceKind::ConformationsPresence
        )
    }

    /// Returns `true` iff this field is `1:N` multi-valued across joined `.pvault` rows on
    /// `FROM structures` (`P3dChain`), so distinct conjuncts on the same field must not
    /// contract across one another (`INV-P3D-CHAIN-EXPLAIN-AND-ARCH-5`).
    #[inline]
    #[must_use]
    pub const fn is_multi_valued_in_p3d_chain(self) -> bool {
        matches!(
            self.chain_resolution,
            ChainAttrResolution::MultiValuedExistential
        )
    }

    /// Returns `true` iff this field is directly sortable as a chain-native metric on
    /// `FROM structures` (`ORDER BY`), excluding `.pvault`-only cluster/membership metrics.
    #[inline]
    #[must_use]
    pub const fn supports_p3d_structures_sort(self) -> bool {
        matches!(self.chain_resolution, ChainAttrResolution::ChainNative)
    }

    #[inline]
    const fn with_float_domain(mut self, float_domain: FloatDomainSpec) -> Self {
        self.float_domain = float_domain;
        self
    }

    const TAX_AUTHORITY_DUAL: Self = Self {
        chain_resolution: ChainAttrResolution::MultiValuedExistential,
        p3d_presence: P3dPresenceKind::DualSourceExistential,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NotFloat,
        tax_authority_bound: true,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const DUAL_SOURCE_NON_FLOAT: Self = Self {
        chain_resolution: ChainAttrResolution::MultiValuedExistential,
        p3d_presence: P3dPresenceKind::DualSourceExistential,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NotFloat,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const CURATED_PE: Self = Self {
        chain_resolution: ChainAttrResolution::CuratedSingleValued,
        p3d_presence: P3dPresenceKind::PeNullable,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NotFloat,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const RELATIONAL_FAMILY: Self = Self {
        chain_resolution: ChainAttrResolution::MultiValuedExistential,
        p3d_presence: P3dPresenceKind::RelationalRequired,
        domain_layer_role: DomainLayerRole::WhenExplicitFamilyOnly,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NotFloat,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const RELATIONAL_DOMAIN_LAYER: Self = Self {
        chain_resolution: ChainAttrResolution::MultiValuedExistential,
        p3d_presence: P3dPresenceKind::RelationalRequired,
        domain_layer_role: DomainLayerRole::Always,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NotFloat,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const RELATIONAL_NON_FLOAT: Self = Self {
        chain_resolution: ChainAttrResolution::MultiValuedExistential,
        p3d_presence: P3dPresenceKind::RelationalRequired,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NotFloat,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const RELATIONAL_EXACT_FLOAT: Self = Self {
        chain_resolution: ChainAttrResolution::MultiValuedExistential,
        p3d_presence: P3dPresenceKind::RelationalRequired,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::ExactInRam,
        float_domain: FloatDomainSpec::Percentage,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const CHAIN_NATIVE_INVERTIBLE: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::ChainNativeTotal,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NotFloat,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: true,
    };

    const CHAIN_NATIVE_NON_FLOAT: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::ChainNativeTotal,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NotFloat,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const CHAIN_NATIVE_SOA_QUANTIZED: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::ChainNativeTotal,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::SoaQuantizedByte,
        float_domain: FloatDomainSpec::Unbounded,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const CHAIN_NATIVE_MW: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::ChainNativeTotal,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::ClusterApproxMw,
        float_domain: FloatDomainSpec::NonNegative,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const CHAIN_NATIVE_EXACT_FLOAT: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::ChainNativeTotal,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::ExactInRam,
        float_domain: FloatDomainSpec::Percentage,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const TERMINUS_GUARDED: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::TerminusGuarded,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::ExactInRam,
        float_domain: FloatDomainSpec::Unbounded,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const MODALITY_GUARDED_SLICE_LOCAL: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::ModalityGuarded,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::ExactInRam,
        float_domain: FloatDomainSpec::Percentage,
        tax_authority_bound: false,
        domain_slice_local: true,
        p3d_chain_native_total: false,
    };

    const MODALITY_GUARDED_FLOAT: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::ModalityGuarded,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::ExactInRam,
        float_domain: FloatDomainSpec::NonNegative,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const MODALITY_GUARDED_INT: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::ModalityGuarded,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NonNegative,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };

    const CONFORMATIONS_PRESENCE: Self = Self {
        chain_resolution: ChainAttrResolution::ChainNative,
        p3d_presence: P3dPresenceKind::ConformationsPresence,
        domain_layer_role: DomainLayerRole::Never,
        float_precision_policy: FloatPrecisionPolicy::NotFloat,
        float_domain: FloatDomainSpec::NotFloat,
        tax_authority_bound: false,
        domain_slice_local: false,
        p3d_chain_native_total: false,
    };
}

/// Closed 67-variant canonical `WHERE` filter field catalog (`Option<CanonicalFilterField>` is 1 byte
/// via niche optimization, `INV-DSL-CANONICAL-FIELDS-1`).
///
/// Every filterable field in the `WHERE` Mini-DSL has exactly one canonical `snake_case` identifier
/// with zero aliases across the Rust parser, TypeScript UI catalog, Python SDK, and documentation.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalFilterField {
    // Tier 0: Index & Metadata Bitmaps (18 fields)
    TaxId = 1,
    Clade = 2,
    Species = 3,
    Family = 4,
    FamilyId = 5,
    ClusterId = 6,
    SeqId = 7,
    Accession = 8,
    Gene = 9,
    Description = 10,
    Pe = 11,
    Reviewed = 12,
    Has3d = 13,
    ChainCount = 67,
    Tier = 14,
    Arch = 15,
    Ec = 56,
    Location = 57,
    // Tier 1: Cluster Directory (3 fields)
    ClusterSize = 16,
    CentroidLen = 17,
    ConservedPct = 18,
    // Tier 2: Sequence Directory (4 fields)
    Len = 19,
    PctId = 20,
    Cov = 21,
    IsCentroid = 22,
    // Tier 3A: 1D Biophysics, Terminus Integrity & PROSITE Motifs (26 fields)
    Pi = 23,
    Charge = 24,
    Gravy = 25,
    Cys = 26,
    CysPct = 27,
    AromaticPct = 28,
    TrpTyr = 29,
    SeqEntropy = 30,
    Mw = 31,
    AliphaticIndex = 32,
    Pro = 33,
    ProPct = 62,
    A280 = 34,
    Fcr = 35,
    MaxHydro19 = 36,
    TmHelices = 58,
    HasSignalPeptide = 59,
    CoiledCoils = 60,
    LongestIdr = 61,
    HasIntactNTerm = 65,
    HasIntactCTerm = 66,
    Motif = 37,
    NTermGravy = 38,
    CTermGravy = 39,
    NTermCharge = 40,
    CTermCharge = 41,
    // Tier 3B: .p3d 3D Structure & Kinematics (16 fields)
    Plddt = 42,
    MinPlddt = 43,
    BFactor = 63,
    MaxBFactor = 64,
    Resolution = 44,
    Source = 45,
    License = 46,
    Cofactor = 47,
    Conformations = 48,
    HelixPct = 49,
    SheetPct = 50,
    CoilPct = 51,
    Motif3di = 52,
    HingeResidues = 53,
    HingeRmsd = 54,
    Triad = 55,
}

const _: () = assert!(core::mem::size_of::<Option<CanonicalFilterField>>() == 1);

impl CanonicalFilterField {
    /// Complete ordered list of all 67 canonical `WHERE` filter fields (`INV-DSL-CANONICAL-FIELDS-1`).
    pub const ALL: &'static [Self; 67] = &[
        Self::TaxId,
        Self::Clade,
        Self::Species,
        Self::Family,
        Self::FamilyId,
        Self::ClusterId,
        Self::SeqId,
        Self::Accession,
        Self::Gene,
        Self::Description,
        Self::Pe,
        Self::Reviewed,
        Self::Has3d,
        Self::ChainCount,
        Self::Tier,
        Self::Arch,
        Self::Ec,
        Self::Location,
        Self::ClusterSize,
        Self::CentroidLen,
        Self::ConservedPct,
        Self::Len,
        Self::PctId,
        Self::Cov,
        Self::IsCentroid,
        Self::Pi,
        Self::Charge,
        Self::Gravy,
        Self::Cys,
        Self::CysPct,
        Self::AromaticPct,
        Self::TrpTyr,
        Self::SeqEntropy,
        Self::Mw,
        Self::AliphaticIndex,
        Self::Pro,
        Self::ProPct,
        Self::A280,
        Self::Fcr,
        Self::MaxHydro19,
        Self::TmHelices,
        Self::HasSignalPeptide,
        Self::CoiledCoils,
        Self::LongestIdr,
        Self::HasIntactNTerm,
        Self::HasIntactCTerm,
        Self::Motif,
        Self::NTermGravy,
        Self::CTermGravy,
        Self::NTermCharge,
        Self::CTermCharge,
        Self::Plddt,
        Self::MinPlddt,
        Self::BFactor,
        Self::MaxBFactor,
        Self::Resolution,
        Self::Source,
        Self::License,
        Self::Cofactor,
        Self::Conformations,
        Self::HelixPct,
        Self::SheetPct,
        Self::CoilPct,
        Self::Motif3di,
        Self::HingeResidues,
        Self::HingeRmsd,
        Self::Triad,
    ];

    /// Returns the exact canonical `snake_case` field name.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TaxId => "tax_id",
            Self::Clade => "clade",
            Self::Species => "species",
            Self::Family => "family",
            Self::FamilyId => "family_id",
            Self::ClusterId => "cluster_id",
            Self::SeqId => "seq_id",
            Self::Accession => "accession",
            Self::Gene => "gene",
            Self::Description => "description",
            Self::Pe => "pe",
            Self::Reviewed => "reviewed",
            Self::Has3d => "has_3d",
            Self::ChainCount => "chain_count",
            Self::Tier => "tier",
            Self::Arch => "arch",
            Self::Ec => "ec",
            Self::Location => "location",
            Self::ClusterSize => "cluster_size",
            Self::CentroidLen => "centroid_len",
            Self::ConservedPct => "conserved_pct",
            Self::Len => "len",
            Self::PctId => "pct_id",
            Self::Cov => "cov",
            Self::IsCentroid => "is_centroid",
            Self::Pi => "pi",
            Self::Charge => "charge",
            Self::Gravy => "gravy",
            Self::Cys => "cys",
            Self::CysPct => "cys_pct",
            Self::AromaticPct => "aromatic_pct",
            Self::TrpTyr => "trp_tyr",
            Self::SeqEntropy => "seq_entropy",
            Self::Mw => "mw",
            Self::AliphaticIndex => "aliphatic_index",
            Self::Pro => "pro",
            Self::ProPct => "pro_pct",
            Self::A280 => "a280_01pct",
            Self::Fcr => "fcr",
            Self::MaxHydro19 => "max_hydro_19",
            Self::TmHelices => "tm_helices",
            Self::HasSignalPeptide => "has_signal_peptide",
            Self::CoiledCoils => "coiled_coils",
            Self::LongestIdr => "longest_idr",
            Self::HasIntactNTerm => "has_intact_n_term",
            Self::HasIntactCTerm => "has_intact_c_term",
            Self::Motif => "motif",
            Self::NTermGravy => "n_term_gravy",
            Self::CTermGravy => "c_term_gravy",
            Self::NTermCharge => "n_term_charge",
            Self::CTermCharge => "c_term_charge",
            Self::Plddt => "plddt",
            Self::MinPlddt => "min_plddt",
            Self::BFactor => "b_factor",
            Self::MaxBFactor => "max_b_factor",
            Self::Resolution => "resolution",
            Self::Source => "source",
            Self::License => "license",
            Self::Cofactor => "cofactor",
            Self::Conformations => "conformations",
            Self::HelixPct => "helix_pct",
            Self::SheetPct => "sheet_pct",
            Self::CoilPct => "coil_pct",
            Self::Motif3di => "motif_3di",
            Self::HingeResidues => "hinge_residues",
            Self::HingeRmsd => "hinge_rmsd",
            Self::Triad => "triad",
        }
    }

    /// Maps the 15 continuous 1D biophysical filter fields (`FieldPredicate::Biophysics1d`) to
    /// their canonical [`BiophysicsMetric`] (`None` for integer topology/IDR and non-biophysics fields).
    #[inline]
    #[must_use]
    pub const fn biophysics_metric(self) -> Option<BiophysicsMetric> {
        use BiophysicsMetric as Bm;
        Some(match self {
            Self::Pi => Bm::IsoelectricPoint,
            Self::Charge => Bm::NetChargePh74,
            Self::Gravy => Bm::Gravy,
            Self::Cys => Bm::CysCount,
            Self::CysPct => Bm::CysPct,
            Self::AromaticPct => Bm::AromaticPct,
            Self::TrpTyr => Bm::TrpTyrCount,
            Self::SeqEntropy => Bm::ShannonEntropyBits,
            Self::Mw => Bm::MolecularWeightDa,
            Self::AliphaticIndex => Bm::AliphaticIndex,
            Self::Pro => Bm::ProCount,
            Self::ProPct => Bm::ProPct,
            Self::A280 => Bm::Uv280Extinction,
            Self::Fcr => Bm::FractionChargedResidues,
            Self::MaxHydro19 => Bm::MaxHydropathyWindow19,
            _ => return None,
        })
    }

    /// Maps all 11 numeric `.p3d` structural filter fields (`FieldPredicate::Structure3d`) to
    /// their canonical [`Structure3dMetric`].
    #[inline]
    #[must_use]
    pub const fn structure_3d_metric(self) -> Option<Structure3dMetric> {
        use Structure3dMetric as Sm;
        Some(match self {
            Self::Plddt => Sm::Plddt,
            Self::MinPlddt => Sm::MinPlddt,
            Self::BFactor => Sm::BFactor,
            Self::MaxBFactor => Sm::MaxBFactor,
            Self::Resolution => Sm::Resolution,
            Self::Conformations => Sm::Conformations,
            Self::HelixPct => Sm::HelixPct,
            Self::SheetPct => Sm::SheetPct,
            Self::CoilPct => Sm::CoilPct,
            Self::HingeResidues => Sm::HingeResidues,
            Self::HingeRmsd => Sm::HingeRmsd,
            _ => return None,
        })
    }

    /// Returns the execution cost tier for this canonical field.
    #[inline]
    #[must_use]
    pub const fn cost_tier(self) -> EvalCostTier {
        match self {
            Self::TaxId
            | Self::Clade
            | Self::Species
            | Self::Family
            | Self::FamilyId
            | Self::ClusterId
            | Self::SeqId
            | Self::Accession
            | Self::Gene
            | Self::Description
            | Self::Pe
            | Self::Reviewed
            | Self::Has3d
            | Self::ChainCount
            | Self::Tier
            | Self::Arch
            | Self::Ec
            | Self::Location => EvalCostTier::Tier0IndexBitmap,
            Self::ClusterSize | Self::CentroidLen | Self::ConservedPct => {
                EvalCostTier::Tier1ClusterDir
            }
            Self::Len | Self::PctId | Self::Cov | Self::IsCentroid => EvalCostTier::Tier2SeqDir,
            Self::Pi
            | Self::Charge
            | Self::Gravy
            | Self::Cys
            | Self::CysPct
            | Self::AromaticPct
            | Self::TrpTyr
            | Self::SeqEntropy
            | Self::Mw
            | Self::AliphaticIndex
            | Self::Pro
            | Self::ProPct
            | Self::A280
            | Self::Fcr
            | Self::MaxHydro19
            | Self::TmHelices
            | Self::HasSignalPeptide
            | Self::CoiledCoils
            | Self::LongestIdr
            | Self::HasIntactNTerm
            | Self::HasIntactCTerm
            | Self::Motif
            | Self::NTermGravy
            | Self::CTermGravy
            | Self::NTermCharge
            | Self::CTermCharge => EvalCostTier::Tier3ABiophysics1D,
            Self::Plddt
            | Self::MinPlddt
            | Self::BFactor
            | Self::MaxBFactor
            | Self::Resolution
            | Self::Source
            | Self::License
            | Self::Cofactor
            | Self::Conformations
            | Self::HelixPct
            | Self::SheetPct
            | Self::CoilPct
            | Self::Motif3di
            | Self::HingeResidues
            | Self::HingeRmsd
            | Self::Triad => EvalCostTier::Tier3BStructure3D,
        }
    }

    /// Parses a case-insensitive canonical field identifier (`INV-DSL-CANONICAL-FIELDS-1`).
    ///
    /// Rejects all legacy aliases (`None`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tax_id" => Some(Self::TaxId),
            "clade" => Some(Self::Clade),
            "species" => Some(Self::Species),
            "family" => Some(Self::Family),
            "family_id" => Some(Self::FamilyId),
            "cluster_id" => Some(Self::ClusterId),
            "seq_id" => Some(Self::SeqId),
            "accession" => Some(Self::Accession),
            "gene" => Some(Self::Gene),
            "description" => Some(Self::Description),
            "pe" => Some(Self::Pe),
            "reviewed" => Some(Self::Reviewed),
            "has_3d" => Some(Self::Has3d),
            "chain_count" => Some(Self::ChainCount),
            "tier" => Some(Self::Tier),
            "arch" => Some(Self::Arch),
            "ec" => Some(Self::Ec),
            "location" => Some(Self::Location),
            "cluster_size" => Some(Self::ClusterSize),
            "centroid_len" => Some(Self::CentroidLen),
            "conserved_pct" => Some(Self::ConservedPct),
            "len" => Some(Self::Len),
            "pct_id" => Some(Self::PctId),
            "cov" => Some(Self::Cov),
            "is_centroid" => Some(Self::IsCentroid),
            "pi" => Some(Self::Pi),
            "charge" => Some(Self::Charge),
            "gravy" => Some(Self::Gravy),
            "cys" => Some(Self::Cys),
            "cys_pct" => Some(Self::CysPct),
            "aromatic_pct" => Some(Self::AromaticPct),
            "trp_tyr" => Some(Self::TrpTyr),
            "seq_entropy" => Some(Self::SeqEntropy),
            "mw" => Some(Self::Mw),
            "aliphatic_index" => Some(Self::AliphaticIndex),
            "pro" => Some(Self::Pro),
            "pro_pct" => Some(Self::ProPct),
            "a280_01pct" => Some(Self::A280),
            "fcr" => Some(Self::Fcr),
            "max_hydro_19" => Some(Self::MaxHydro19),
            "tm_helices" => Some(Self::TmHelices),
            "has_signal_peptide" => Some(Self::HasSignalPeptide),
            "coiled_coils" => Some(Self::CoiledCoils),
            "longest_idr" => Some(Self::LongestIdr),
            "has_intact_n_term" => Some(Self::HasIntactNTerm),
            "has_intact_c_term" => Some(Self::HasIntactCTerm),
            "motif" => Some(Self::Motif),
            "n_term_gravy" => Some(Self::NTermGravy),
            "c_term_gravy" => Some(Self::CTermGravy),
            "n_term_charge" => Some(Self::NTermCharge),
            "c_term_charge" => Some(Self::CTermCharge),
            "plddt" => Some(Self::Plddt),
            "min_plddt" => Some(Self::MinPlddt),
            "b_factor" => Some(Self::BFactor),
            "max_b_factor" => Some(Self::MaxBFactor),
            "resolution" => Some(Self::Resolution),
            "source" => Some(Self::Source),
            "license" => Some(Self::License),
            "cofactor" => Some(Self::Cofactor),
            "conformations" => Some(Self::Conformations),
            "helix_pct" => Some(Self::HelixPct),
            "sheet_pct" => Some(Self::SheetPct),
            "coil_pct" => Some(Self::CoilPct),
            "motif_3di" => Some(Self::Motif3di),
            "hinge_residues" => Some(Self::HingeResidues),
            "hinge_rmsd" => Some(Self::HingeRmsd),
            "triad" => Some(Self::Triad),
            _ => None,
        }
    }

    /// Returns `true` iff this field is valid inside a `chain(...)` `.p3d` subquery scope
    /// (`INV-DSL-SCOPE-STATIC-1`): the 16 native `.p3d` fields plus the 28 chain-native `.p3d.p1d`
    /// 1D biophysical/sequence/terminus/motif fields (`44` allowed, `23` vault/cluster/curation fields rejected).
    #[inline]
    #[must_use]
    pub const fn is_chain_scope_allowed(self) -> bool {
        matches!(
            self,
            // 16 Tier-3B .p3d structural fields
            Self::Source
                | Self::Resolution
                | Self::Plddt
                | Self::MinPlddt
                | Self::BFactor
                | Self::MaxBFactor
                | Self::Cofactor
                | Self::Conformations
                | Self::HelixPct
                | Self::SheetPct
                | Self::CoilPct
                | Self::Motif3di
                | Self::HingeResidues
                | Self::HingeRmsd
                | Self::Triad
                | Self::License
                // 28 chain-native 1D .p3d.p1d fields
                | Self::Accession
                | Self::Len
                | Self::Motif
                | Self::Pi
                | Self::Charge
                | Self::Gravy
                | Self::Cys
                | Self::CysPct
                | Self::AromaticPct
                | Self::TrpTyr
                | Self::SeqEntropy
                | Self::Mw
                | Self::AliphaticIndex
                | Self::Pro
                | Self::ProPct
                | Self::A280
                | Self::Fcr
                | Self::MaxHydro19
                | Self::TmHelices
                | Self::HasSignalPeptide
                | Self::CoiledCoils
                | Self::LongestIdr
                | Self::HasIntactNTerm
                | Self::HasIntactCTerm
                | Self::NTermGravy
                | Self::CTermGravy
                | Self::NTermCharge
                | Self::CTermCharge
        )
    }

    /// Returns the compile-time exhaustive [`FieldCapabilities`] descriptor for this field
    /// (zero `_ =>` wildcard so adding a new canonical field fails compilation until classified).
    #[inline]
    #[must_use]
    pub const fn capabilities(self) -> FieldCapabilities {
        match self {
            Self::TaxId | Self::Clade | Self::Species => FieldCapabilities::TAX_AUTHORITY_DUAL,
            Self::Accession
            | Self::Gene
            | Self::Description
            | Self::Ec
            | Self::Location
            | Self::Reviewed => FieldCapabilities::DUAL_SOURCE_NON_FLOAT,
            Self::Pe => FieldCapabilities::CURATED_PE,
            Self::Family | Self::FamilyId => FieldCapabilities::RELATIONAL_FAMILY,
            Self::Tier | Self::Arch => FieldCapabilities::RELATIONAL_DOMAIN_LAYER,
            Self::ClusterId
            | Self::SeqId
            | Self::ClusterSize
            | Self::CentroidLen
            | Self::PctId
            | Self::Cov
            | Self::IsCentroid => FieldCapabilities::RELATIONAL_NON_FLOAT,
            Self::ConservedPct => FieldCapabilities::RELATIONAL_EXACT_FLOAT,
            Self::Len
            | Self::Has3d
            | Self::ChainCount
            | Self::TmHelices
            | Self::HasSignalPeptide
            | Self::CoiledCoils
            | Self::LongestIdr
            | Self::HasIntactNTerm
            | Self::HasIntactCTerm
            | Self::Motif => FieldCapabilities::CHAIN_NATIVE_INVERTIBLE,
            Self::Cys | Self::TrpTyr | Self::Pro => FieldCapabilities::CHAIN_NATIVE_NON_FLOAT
                .with_float_domain(FloatDomainSpec::NonNegative),
            Self::Source | Self::License | Self::Cofactor | Self::Motif3di | Self::Triad => {
                FieldCapabilities::CHAIN_NATIVE_NON_FLOAT
            }
            Self::Charge | Self::Gravy | Self::MaxHydro19 => {
                FieldCapabilities::CHAIN_NATIVE_SOA_QUANTIZED
            }
            Self::Pi | Self::SeqEntropy | Self::AliphaticIndex | Self::A280 => {
                FieldCapabilities::CHAIN_NATIVE_SOA_QUANTIZED
                    .with_float_domain(FloatDomainSpec::NonNegative)
            }
            Self::AromaticPct => FieldCapabilities::CHAIN_NATIVE_SOA_QUANTIZED
                .with_float_domain(FloatDomainSpec::Percentage),
            Self::Fcr => FieldCapabilities::CHAIN_NATIVE_SOA_QUANTIZED
                .with_float_domain(FloatDomainSpec::UnitFraction),
            Self::Mw => FieldCapabilities::CHAIN_NATIVE_MW,
            Self::CysPct | Self::ProPct => FieldCapabilities::CHAIN_NATIVE_EXACT_FLOAT,
            Self::NTermGravy | Self::CTermGravy | Self::NTermCharge | Self::CTermCharge => {
                FieldCapabilities::TERMINUS_GUARDED
            }
            Self::Plddt | Self::MinPlddt | Self::HelixPct | Self::SheetPct | Self::CoilPct => {
                FieldCapabilities::MODALITY_GUARDED_SLICE_LOCAL
            }
            Self::BFactor | Self::MaxBFactor => FieldCapabilities::MODALITY_GUARDED_SLICE_LOCAL
                .with_float_domain(FloatDomainSpec::ExperimentalBFactor),
            Self::Resolution => FieldCapabilities::MODALITY_GUARDED_FLOAT
                .with_float_domain(FloatDomainSpec::Positive),
            Self::HingeRmsd => FieldCapabilities::MODALITY_GUARDED_FLOAT,
            Self::HingeResidues => FieldCapabilities::MODALITY_GUARDED_INT,
            Self::Conformations => FieldCapabilities::CONFORMATIONS_PRESENCE,
        }
    }

    /// Returns `true` iff this field is a numeric metric/count/percentage eligible for
    /// `ABS(<field> - <target>) <op> <tol>` window predicates (41 supported fields, zero wildcard).
    #[inline]
    #[must_use]
    pub const fn supports_abs(self) -> bool {
        match self {
            Self::Pe
            | Self::ChainCount
            | Self::ClusterSize
            | Self::CentroidLen
            | Self::ConservedPct
            | Self::Len
            | Self::PctId
            | Self::Cov
            | Self::Pi
            | Self::Charge
            | Self::Gravy
            | Self::Cys
            | Self::CysPct
            | Self::AromaticPct
            | Self::TrpTyr
            | Self::SeqEntropy
            | Self::Mw
            | Self::AliphaticIndex
            | Self::Pro
            | Self::ProPct
            | Self::A280
            | Self::Fcr
            | Self::MaxHydro19
            | Self::TmHelices
            | Self::CoiledCoils
            | Self::LongestIdr
            | Self::NTermGravy
            | Self::CTermGravy
            | Self::NTermCharge
            | Self::CTermCharge
            | Self::Plddt
            | Self::MinPlddt
            | Self::BFactor
            | Self::MaxBFactor
            | Self::Resolution
            | Self::Conformations
            | Self::HelixPct
            | Self::SheetPct
            | Self::CoilPct
            | Self::HingeResidues
            | Self::HingeRmsd => true,
            Self::TaxId
            | Self::Clade
            | Self::Species
            | Self::Family
            | Self::FamilyId
            | Self::ClusterId
            | Self::SeqId
            | Self::Accession
            | Self::Gene
            | Self::Description
            | Self::Reviewed
            | Self::Has3d
            | Self::Tier
            | Self::Arch
            | Self::Ec
            | Self::Location
            | Self::IsCentroid
            | Self::HasSignalPeptide
            | Self::HasIntactNTerm
            | Self::HasIntactCTerm
            | Self::Motif
            | Self::Source
            | Self::License
            | Self::Cofactor
            | Self::Motif3di
            | Self::Triad => false,
        }
    }
}

impl fmt::Display for CanonicalFilterField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validated exact string literal guaranteed to contain no unclassified `*` or `%` wildcards
/// (or validated trailing `.*` hierarchy wildcards exclusively for `CanonicalFilterField::Ec`),
/// constructible only through wildcard-classification constructors (`INV-DSL-INSET-CLASSIFY-6`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExactLiteral(String);

impl ExactLiteral {
    /// Constructs an [`ExactLiteral`] iff `raw` contains neither `*` nor `%`.
    #[inline]
    #[must_use]
    pub fn try_new(raw: String) -> Option<Self> {
        if raw.contains('*') || raw.contains('%') {
            None
        } else {
            Some(Self(raw))
        }
    }

    /// Constructs an [`ExactLiteral`] for `CanonicalFilterField::Ec` iff `raw` contains no `%`
    /// and any `*` is strictly a valid trailing `.*` hierarchy wildcard (e.g. `"2.*.*"`).
    #[inline]
    #[must_use]
    pub fn try_new_ec(raw: String) -> Option<Self> {
        if raw.contains('%') {
            return None;
        }
        if raw.contains('*') && !is_valid_trailing_ec_wildcard_str(&raw) {
            return None;
        }
        Some(Self(raw))
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[inline]
    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl core::ops::Deref for ExactLiteral {
    type Target = str;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ExactLiteral {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ExactLiteral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validates whether `raw` is a trailing EC hierarchy wildcard (e.g. `"2.*.*"`, `"2.4.*"`).
/// Literal `UniProt` partial EC codes with `'-'` (e.g. `"2.4.1.-"`) are NOT wildcards
/// (`INV-DSL-SYNTAX-STRICT-AND-EXPLAIN-9`).
#[must_use]
pub fn is_valid_trailing_ec_wildcard_str(raw: &str) -> bool {
    let trimmed = raw.trim();
    let clean = if trimmed.len() >= 3 && trimmed.as_bytes()[..2].eq_ignore_ascii_case(b"ec") {
        let rest = trimmed[2..].trim_start();
        rest.strip_prefix(':')
            .or_else(|| rest.strip_prefix('='))
            .unwrap_or(rest)
            .trim_start()
    } else {
        trimmed
    };
    let mut cur = clean;
    let mut stripped = false;
    while let Some(stem) = cur.strip_suffix(".*") {
        cur = stem;
        stripped = true;
    }
    stripped && !cur.is_empty() && !cur.contains('*') && !cur.contains('%')
}

/// Strongly-typed string matching predicate for `species`, `family`, `accession`, `gene`, and `description`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StringMatchPredicate {
    /// Case-insensitive exact match (`=`) or negated exact match (`!=`).
    Exact {
        pattern: String,
        polarity: PredicatePolarity,
    },
    /// Case-insensitive prefix match (`^=` or `LIKE 'PF00001%'`).
    Prefix {
        prefix: String,
        polarity: PredicatePolarity,
    },
    /// Case-insensitive suffix match (`ENDS_WITH` or `LIKE '%ase'`).
    Suffix {
        suffix: String,
        polarity: PredicatePolarity,
    },
    /// Case-insensitive substring match (`~=` / `CONTAINS` / `LIKE '%HUMAN%'`).
    Contains {
        needle: String,
        polarity: PredicatePolarity,
    },
    /// Case-insensitive discrete set membership (`IN ('HUMAN', 'ECOLI')`) restricted to validated [`ExactLiteral`]s.
    InSet {
        values: Vec<ExactLiteral>,
        polarity: PredicatePolarity,
    },
    /// Matches any non-empty value (`= '*'`, `LIKE '%'`), or empty/unannotated value when negated (`!= '*'`, `NOT LIKE '%'`).
    AnyNonEmpty { polarity: PredicatePolarity },
}

/// Multi-conjunct fused `description` predicate combining a non-zero 256-bit positive trigram
/// Bloom mask with 2 or more `StringMatchPredicate`s evaluated in a single `HeaderPage` pass (`RM-100`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedDescriptionPredicate {
    pub preds: Vec<StringMatchPredicate>,
    pub required_bloom: pvault_storage::metadata::HeaderPageTrigramBloom256,
}

impl StringMatchPredicate {
    /// Splits inline negation (`!=`, `!^=`, `!~=`, `NOT IN`) into `(positive_predicate, is_negated)`.
    #[inline]
    #[must_use]
    pub fn split_negation(&self) -> (Self, bool) {
        match self {
            Self::Exact {
                pattern,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::Exact {
                    pattern: pattern.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::Prefix {
                prefix,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::Prefix {
                    prefix: prefix.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::Suffix {
                suffix,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::Suffix {
                    suffix: suffix.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::Contains {
                needle,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::Contains {
                    needle: needle.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::InSet {
                    values: values.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::AnyNonEmpty {
                polarity: PredicatePolarity::Negated,
            } => (
                Self::AnyNonEmpty {
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            other => (other.clone(), false),
        }
    }

    /// Returns the 256-bit positive ASCII trigram Bloom filter mask required for any candidate
    /// string to satisfy `self` (`HeaderPageTrigramBloom256::ZERO` for negated predicates or `< 3` byte needles).
    #[must_use]
    pub fn positive_trigram_bloom_256(
        &self,
    ) -> pvault_storage::metadata::HeaderPageTrigramBloom256 {
        use pvault_storage::metadata::{HeaderPageTrigramBloom256, ascii_upper_trigram_mask_256};

        match self {
            Self::Exact {
                pattern: pat,
                polarity: PredicatePolarity::Positive,
            }
            | Self::Prefix {
                prefix: pat,
                polarity: PredicatePolarity::Positive,
            }
            | Self::Suffix {
                suffix: pat,
                polarity: PredicatePolarity::Positive,
            }
            | Self::Contains {
                needle: pat,
                polarity: PredicatePolarity::Positive,
            } => ascii_upper_trigram_mask_256(pat.as_bytes()),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                let Some((first, rest)) = values.split_first() else {
                    return HeaderPageTrigramBloom256::ZERO;
                };
                let mut mask = ascii_upper_trigram_mask_256(first.as_bytes());
                for val in rest {
                    mask.intersect_with(ascii_upper_trigram_mask_256(val.as_bytes()));
                }
                mask
            }
            _ => HeaderPageTrigramBloom256::ZERO,
        }
    }

    /// Evaluates this string predicate against `candidate` (ASCII case-insensitive).
    #[must_use]
    pub fn matches_str(&self, candidate: &str) -> bool {
        match self {
            Self::Exact { pattern, polarity } => {
                polarity.apply(candidate.eq_ignore_ascii_case(pattern))
            }
            Self::Prefix { prefix, polarity } => {
                let c_bytes = candidate.as_bytes();
                let p_bytes = prefix.as_bytes();
                let hit = c_bytes.len() >= p_bytes.len()
                    && c_bytes[..p_bytes.len()].eq_ignore_ascii_case(p_bytes);
                polarity.apply(hit)
            }
            Self::Suffix { suffix, polarity } => {
                let c_bytes = candidate.as_bytes();
                let s_bytes = suffix.as_bytes();
                let hit = c_bytes.len() >= s_bytes.len()
                    && c_bytes[c_bytes.len() - s_bytes.len()..].eq_ignore_ascii_case(s_bytes);
                polarity.apply(hit)
            }
            Self::Contains { needle, polarity } => {
                let n_bytes = needle.as_bytes();
                let h_bytes = candidate.as_bytes();
                let hit = if let Some((&first, rest)) = n_bytes.split_first() {
                    if n_bytes.len() > h_bytes.len() {
                        false
                    } else {
                        let last_start = h_bytes.len() - n_bytes.len();
                        let lo = first.to_ascii_lowercase();
                        let hi = first.to_ascii_uppercase();
                        memchr::memchr2_iter(lo, hi, &h_bytes[..=last_start]).any(|pos| {
                            h_bytes[pos + 1..pos + 1 + rest.len()].eq_ignore_ascii_case(rest)
                        })
                    }
                } else {
                    true
                };
                polarity.apply(hit)
            }
            Self::InSet { values, polarity } => {
                let hit = values.iter().any(|v| candidate.eq_ignore_ascii_case(v));
                polarity.apply(hit)
            }
            Self::AnyNonEmpty { polarity } => polarity.apply(!candidate.is_empty()),
        }
    }

    /// Inverts this string match predicate (`!(self.matches_str(s))`).
    #[must_use]
    pub fn invert(&self) -> Self {
        match self {
            Self::Exact { pattern, polarity } => Self::Exact {
                pattern: pattern.clone(),
                polarity: polarity.invert(),
            },
            Self::Prefix { prefix, polarity } => Self::Prefix {
                prefix: prefix.clone(),
                polarity: polarity.invert(),
            },
            Self::Suffix { suffix, polarity } => Self::Suffix {
                suffix: suffix.clone(),
                polarity: polarity.invert(),
            },
            Self::Contains { needle, polarity } => Self::Contains {
                needle: needle.clone(),
                polarity: polarity.invert(),
            },
            Self::InSet { values, polarity } => Self::InSet {
                values: values.clone(),
                polarity: polarity.invert(),
            },
            Self::AnyNonEmpty { polarity } => Self::AnyNonEmpty {
                polarity: polarity.invert(),
            },
        }
    }
}

/// Closed 11-variant `.p3d` numeric structural metric (`Option<Structure3dMetric>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Structure3dMetric {
    /// State 0 predicted mean `pLDDT` confidence score (`0..=100`, predicted structures only).
    Plddt = 1,
    /// Experimental structure resolution in Ångströms (`> 0.0`, e.g. `2.0`).
    Resolution = 2,
    /// Number of stored 3D conformations for the chain (`>= 1`).
    Conformations = 3,
    /// Percentage (`0.0..=100.0`) of State 0 residues in $\alpha$-helix (`SecondaryStructure::Helix`).
    HelixPct = 4,
    /// Percentage (`0.0..=100.0`) of State 0 residues in $\beta$-sheet (`SecondaryStructure::Sheet`).
    SheetPct = 5,
    /// Percentage (`0.0..=100.0`) of State 0 residues in loop/turn/coil (`SecondaryStructure::Loop | Turn`).
    CoilPct = 6,
    /// Active hinge residue count between State 0 and State 1 (`POPCNT` of `active_residue_mask`, `0` if `conf_count < 2`).
    HingeResidues = 7,
    /// Reconstructed 3D backbone RMSD in Ångströms between State 0 and State 1 (`0.0` if `conf_count < 2`).
    HingeRmsd = 8,
    /// State 0 predicted minimum per-residue `pLDDT` confidence score (`0..=100`, predicted structures only).
    MinPlddt = 9,
    /// State 0 experimental mean Debye-Waller $B$-factor in $\text{\AA}^2$ (`0.5..=127.5`, experimental X-ray/cryo-EM only).
    BFactor = 10,
    /// State 0 experimental maximum per-residue Debye-Waller $B$-factor in $\text{\AA}^2$ (`0.5..=127.5`, experimental X-ray/cryo-EM only).
    MaxBFactor = 11,
}

impl Structure3dMetric {
    /// Returns the canonical lowercase `WHERE` DSL field identifier for this metric.
    #[inline]
    #[must_use]
    pub const fn as_dsl_name(self) -> &'static str {
        match self {
            Self::Plddt => "plddt",
            Self::Resolution => "resolution",
            Self::Conformations => "conformations",
            Self::HelixPct => "helix_pct",
            Self::SheetPct => "sheet_pct",
            Self::CoilPct => "coil_pct",
            Self::HingeResidues => "hinge_residues",
            Self::HingeRmsd => "hinge_rmsd",
            Self::MinPlddt => "min_plddt",
            Self::BFactor => "b_factor",
            Self::MaxBFactor => "max_b_factor",
        }
    }

    /// Returns the short-circuit evaluation priority within Tier 3B (`1..=5`, lower is cheaper).
    #[inline]
    #[must_use]
    pub const fn eval_priority(self) -> u8 {
        match self {
            Self::Plddt
            | Self::MinPlddt
            | Self::BFactor
            | Self::MaxBFactor
            | Self::Resolution
            | Self::Conformations
            | Self::HelixPct
            | Self::SheetPct
            | Self::CoilPct => 1,
            Self::HingeResidues => 3,
            Self::HingeRmsd => 5,
        }
    }
}

const _: () = assert!(core::mem::size_of::<Structure3dMetric>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Structure3dMetric>>() == 1);

/// Maximum number of ordered steps allowed in a single [`ArchPattern`] (`INV-PDOM-PROTEIN-CSR`).
pub const MAX_ARCH_STEPS: usize = 8;

/// Default minimum residue gap (`next.env_start as i32 - prev.env_end as i32`) allowed between
/// consecutive N-to-C domain architecture steps when using `~` or `->` (`-32` residues to tolerate
/// minor Pfam HMM envelope overlaps).
pub const DEFAULT_ARCH_MIN_LINKER_GAP: i32 = -32;

/// Target selector for a single step in an ordered [`ArchPattern`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArchTarget {
    /// Any Pfam domain (`*` wildcard step).
    Wildcard,
    /// Specific Pfam family accession (`PF00017`) or short name (`SH2`).
    Family(String),
}

/// Single step in an N-to-C ordered domain architecture chain (`INV-PDOM-PROTEIN-CSR`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchStep {
    /// Family selector (`PF00017`, `SH2`, or `*`).
    pub target: ArchTarget,
    /// Minimum repetition count (`0` only for unquantified `*` wildcard steps).
    pub min_rep: u8,
    /// Maximum repetition count (`>= min_rep`, up to `u8::MAX` for unquantified `*` wildcard steps).
    pub max_rep: u8,
    /// Minimum residue gap (`next.env_start as i32 - prev.env_end as i32`) from the preceding
    /// matched domain step (`-32` default).
    pub min_linker_gap: i32,
    /// Maximum residue gap from the preceding matched domain step (`i32::MAX` default).
    pub max_linker_gap: i32,
}

/// Compiled N-to-C domain architecture query (`WHERE arch = 'SH2~SH3~Pkinase'`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchPattern {
    /// Ordered N-to-C architecture steps (`1..=8`).
    pub steps: Vec<ArchStep>,
    /// Original raw pattern string for diagnostics.
    pub raw: String,
    /// Match polarity (`Positive` or `Negated`).
    pub polarity: PredicatePolarity,
}

impl ArchPattern {
    /// Inverts the polarity of this architecture pattern (`Positive <-> Negated`).
    #[must_use]
    pub fn invert(&self) -> Self {
        Self {
            steps: self.steps.clone(),
            raw: self.raw.clone(),
            polarity: self.polarity.invert(),
        }
    }

    /// Parses an N-to-C domain architecture syntax string (`PF00017~PF00018~PF00069`,
    /// `SH2 -> SH3 -> Pkinase`, `PF00017-[5..50]->PF00069`, `SH2~*~Pkinase`, `WD40{4,8}`).
    pub fn parse(raw: &str, polarity: PredicatePolarity) -> anyhow::Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            anyhow::bail!("Empty domain architecture pattern");
        }
        let mut rem = trimmed;
        let mut steps = Vec::with_capacity(4);
        let mut min_gap = DEFAULT_ARCH_MIN_LINKER_GAP;
        let mut max_gap = i32::MAX;

        loop {
            let (after_step, step) = parse_arch_step_token(rem, min_gap, max_gap, trimmed)?;
            steps.push(step);
            if steps.len() > MAX_ARCH_STEPS {
                anyhow::bail!(
                    "Domain architecture pattern '{trimmed}' exceeds maximum of {MAX_ARCH_STEPS} steps"
                );
            }
            rem = after_step.trim_start();
            if rem.is_empty() {
                break;
            }
            let (after_sep, next_min, next_max) = parse_arch_separator(rem, trimmed)?;
            rem = after_sep.trim_start();
            if rem.is_empty() {
                anyhow::bail!("Trailing separator in domain architecture pattern '{trimmed}'");
            }
            min_gap = next_min;
            max_gap = next_max;
        }

        if !steps.iter().any(|s| s.min_rep >= 1) {
            anyhow::bail!(
                "Domain architecture pattern '{trimmed}' must contain at least one mandatory domain step"
            );
        }

        Ok(Self {
            steps,
            raw: trimmed.to_owned(),
            polarity,
        })
    }
}

fn parse_arch_separator<'a>(rem: &'a str, raw: &str) -> anyhow::Result<(&'a str, i32, i32)> {
    let s = rem.trim_start();
    if let Some(rest) = s.strip_prefix("->") {
        return Ok((rest, DEFAULT_ARCH_MIN_LINKER_GAP, i32::MAX));
    }
    if let Some(after_open) = s.strip_prefix("~[") {
        let (after_close, lo, hi) = parse_arch_bracket_gap(after_open, raw)?;
        let after_close_trimmed = after_close.trim_start();
        let rest = after_close_trimmed
            .strip_prefix("->")
            .or_else(|| after_close_trimmed.strip_prefix('~'))
            .unwrap_or(after_close_trimmed);
        return Ok((rest, lo, hi));
    }
    if let Some(rest) = s.strip_prefix('~') {
        return Ok((rest, DEFAULT_ARCH_MIN_LINKER_GAP, i32::MAX));
    }
    if let Some(after_open) = s.strip_prefix("-[") {
        let (after_close, lo, hi) = parse_arch_bracket_gap(after_open, raw)?;
        let after_close_trimmed = after_close.trim_start();
        let Some(rest) = after_close_trimmed
            .strip_prefix("->")
            .or_else(|| after_close_trimmed.strip_prefix('~'))
        else {
            anyhow::bail!(
                "Expected '->' or '~' after linker gap bounds '[...]' in domain architecture pattern '{raw}'"
            );
        };
        return Ok((rest, lo, hi));
    }
    anyhow::bail!(
        "Expected '~', '->', or '-[min..max]->' separator in domain architecture pattern '{raw}', found '{s}'"
    )
}

fn parse_arch_bracket_gap<'a>(
    after_open: &'a str,
    raw: &str,
) -> anyhow::Result<(&'a str, i32, i32)> {
    let Some(close_idx) = after_open.find(']') else {
        anyhow::bail!("Unclosed '[' in linker gap bounds for architecture pattern '{raw}'");
    };
    let inner = after_open[..close_idx].trim();
    let after_close = &after_open[close_idx + 1..];
    let (lo_s, hi_s) = inner
        .split_once("..=")
        .or_else(|| inner.split_once(".."))
        .or_else(|| inner.split_once(','))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid linker gap bounds '[{inner}]' in architecture pattern '{raw}' (expected '[min..max]')"
            )
        })?;
    let lo: i32 = lo_s.trim().parse().map_err(|_| {
        anyhow::anyhow!("Invalid minimum linker gap '{lo_s}' in architecture pattern '{raw}'")
    })?;
    let hi: i32 = hi_s.trim().parse().map_err(|_| {
        anyhow::anyhow!("Invalid maximum linker gap '{hi_s}' in architecture pattern '{raw}'")
    })?;
    if lo > hi {
        anyhow::bail!(
            "Invalid linker gap bounds '[{inner}]' in architecture pattern '{raw}': min ({lo}) > max ({hi})"
        );
    }
    Ok((after_close, lo, hi))
}

fn parse_arch_step_token<'a>(
    rem: &'a str,
    min_linker_gap: i32,
    max_linker_gap: i32,
    raw: &str,
) -> anyhow::Result<(&'a str, ArchStep)> {
    let s = rem.trim_start();
    let (target, after_target) = if let Some(rest) = s.strip_prefix('*') {
        (ArchTarget::Wildcard, rest)
    } else {
        let bytes = s.as_bytes();
        let mut end = 0usize;
        while end < bytes.len() {
            let b = bytes[end];
            if b == b'-' && (s[end..].starts_with("->") || s[end..].starts_with("-[")) {
                break;
            }
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'|') {
                end += 1;
            } else {
                break;
            }
        }
        if end == 0 || s[..end].split('|').any(|part| part.trim().is_empty()) {
            anyhow::bail!(
                "Expected Pfam family accession/name or '*' in architecture pattern '{raw}', found '{s}'"
            );
        }
        (ArchTarget::Family(s[..end].to_owned()), &s[end..])
    };

    let after_trimmed = after_target.trim_start();
    let (rest, min_rep, max_rep) = if let Some(after_brace) = after_trimmed.strip_prefix('{') {
        parse_arch_quantifier(after_brace, raw)?
    } else {
        match target {
            ArchTarget::Wildcard => (after_target, 0, u8::MAX),
            ArchTarget::Family(_) => (after_target, 1, 1),
        }
    };

    Ok((
        rest,
        ArchStep {
            target,
            min_rep,
            max_rep,
            min_linker_gap,
            max_linker_gap,
        },
    ))
}

fn parse_arch_quantifier<'a>(after_brace: &'a str, raw: &str) -> anyhow::Result<(&'a str, u8, u8)> {
    let Some(close_idx) = after_brace.find('}') else {
        anyhow::bail!("Unclosed '{{' quantifier in architecture pattern '{raw}'");
    };
    let inner = after_brace[..close_idx].trim();
    let rest = &after_brace[close_idx + 1..];
    if let Some((lo_s, hi_s)) = inner
        .split_once(',')
        .or_else(|| inner.split_once("..="))
        .or_else(|| inner.split_once(".."))
    {
        let lo: u8 = lo_s
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid repetition lower bound '{lo_s}' in '{raw}'"))?;
        let hi: u8 = hi_s
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid repetition upper bound '{hi_s}' in '{raw}'"))?;
        if hi == 0 || lo > hi {
            anyhow::bail!(
                "Invalid repetition quantifier '{{{inner}}}' in '{raw}' (expected min <= max and max >= 1)"
            );
        }
        Ok((rest, lo, hi))
    } else {
        let exact: u8 = inner
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid repetition count '{{{inner}}}' in '{raw}'"))?;
        if exact == 0 {
            anyhow::bail!("Repetition count '{{0}}' is not valid in architecture pattern '{raw}'");
        }
        Ok((rest, exact, exact))
    }
}

/// Execution routing strategy for a [`FieldPredicate`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PredEvalRoute {
    /// Direct Tier-0 index/bitmap lookup (`TaxId`, `Clade`, `Species`, `FamilyId`, `FamilyName`,
    /// `ClusterId`, `SeqId`, `Accession`, `Gene`, `Pe`, `Reviewed`, `Has3d`, `Tier`, `DomainArch`).
    Tier0Direct = 1,
    /// Multi-pass fused `AND` pipeline (`FusedAndPlan`: Tier 1, Tier 2, Tier 3A, Tier 3B).
    FusedPipeline = 2,
}

const _: () = assert!(core::mem::size_of::<Option<PredEvalRoute>>() == 1);

/// Storage-backed `.p3d` residue slice evaluation helpers for [`TerminalWindowPredicate`].
pub trait TerminalWindowPredicateP3dExt {
    /// Evaluates this predicate directly on a 5-bit packed `.p3d` residue slice gated by the
    /// `.pvault` sequence's [`pvault_core::types::SequenceTermini`] (`INV-TERMINUS-PREDICATE-GUARD-1`).
    fn matches_p3d_residue_slice_with_termini(
        &self,
        slice: pvault_storage::p3d::P3dResidueSlice<'_>,
        termini: pvault_core::types::SequenceTermini,
    ) -> bool;
}

impl TerminalWindowPredicateP3dExt for TerminalWindowPredicate {
    #[inline]
    fn matches_p3d_residue_slice_with_termini(
        &self,
        slice: pvault_storage::p3d::P3dResidueSlice<'_>,
        termini: pvault_core::types::SequenceTermini,
    ) -> bool {
        let raw_hit = self.terminus.is_intact_in(termini)
            && match slice {
                pvault_storage::p3d::P3dResidueSlice::FullChainPacked { packed_5bit, len } => {
                    let m = pvault_core::biophysics::eval_terminal_biophysics_packed(
                        packed_5bit,
                        usize::from(len),
                        self.terminus,
                        self.window_len,
                        termini,
                    );
                    self.matches_metrics_positive(m)
                }
                pvault_storage::p3d::P3dResidueSlice::SubChainWindow {
                    packed_5bit,
                    chain_len,
                    start_0based,
                    slice_len,
                } => {
                    let m = pvault_core::biophysics::eval_terminal_biophysics_subwindow(
                        pvault_core::biophysics::PackedSubwindowSlice {
                            packed_seq: packed_5bit,
                            chain_len: usize::from(chain_len),
                            start_0based: usize::from(start_0based),
                            slice_len: usize::from(slice_len),
                        },
                        self.terminus,
                        self.window_len,
                        termini,
                    );
                    self.matches_metrics_positive(m)
                }
            };
        self.polarity.apply(raw_hit)
    }
}

/// Closed sum type of all filterable fields across Cost Tiers 0–3B.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldPredicate {
    // --- Tier 0: Index & Bitmap Operations ---
    TaxId(NumericPredicate<TaxId>),
    Clade {
        selectors: Vec<pvault_storage::taxonomy::CladeSelector>,
        polarity: PredicatePolarity,
    },
    Species(StringMatchPredicate),
    FamilyId(NumericPredicate<u32>),
    FamilyName(StringMatchPredicate),
    ClusterId(NumericPredicate<ClusterId>),
    SeqId(NumericPredicate<SeqId>),
    Accession(StringMatchPredicate),
    Gene(StringMatchPredicate),
    Pe(NumericPredicate<u8>),
    Reviewed(BoolPredicate),
    Has3d(Polarized<ConformationFilter>),
    ChainCount(NumericPredicate<u32>),
    Tier {
        tiers: Vec<PfamTier>,
        polarity: PredicatePolarity,
    },
    Description(StringMatchPredicate),
    DescriptionFused(FusedDescriptionPredicate),
    DomainArch(ArchPattern),
    Ec(StringMatchPredicate),
    Location {
        locations: Vec<SubcellularLocation>,
        polarity: PredicatePolarity,
    },

    // --- Tier 1: ClusterDir & CentroidEntropyArena ---
    ClusterSize(NumericPredicate<u32>),
    CentroidLen(NumericPredicate<u16>),
    ConservedPct(NumericPredicate<f32>),

    // --- Tier 2: SeqDir RawSeqEntry ---
    SeqLen(NumericPredicate<u16>),
    PctId(NumericPredicate<Percentage>),
    Cov(NumericPredicate<Percentage>),
    IsCentroid(BoolPredicate),

    // --- Tier 3B: .p3d 3D Structural, 3Di Motif, Secondary Structure & Hinge Dynamics ---
    StructureSource {
        sources: Vec<StructureSource>,
        polarity: PredicatePolarity,
    },
    StructureLicense {
        licenses: Vec<LicenseKind>,
        polarity: PredicatePolarity,
    },
    StructureCofactor {
        cofactors: Vec<CofactorCode>,
        wildcard_any: bool,
        polarity: PredicatePolarity,
    },
    Structure3diMotif {
        pattern: Box<PrositePattern>,
        raw: String,
        polarity: PredicatePolarity,
    },
    Structure3d {
        metric: Structure3dMetric,
        pred: NumericPredicate<f32>,
    },
    StructureConstellation {
        spec: Box<ConstellationSpec>,
        raw: String,
        polarity: PredicatePolarity,
    },

    // --- Tier 3A: 1D Biophysical Properties, Terminus Integrity & PROSITE Sequence Motifs ---
    Biophysics1d {
        metric: BiophysicsMetric,
        pred: NumericPredicate<f32>,
    },
    TmHelices(NumericPredicate<u8>),
    HasSignalPeptide(BoolPredicate),
    CoiledCoils(NumericPredicate<u8>),
    LongestIdr(NumericPredicate<u16>),
    HasIntactNTerm(BoolPredicate),
    HasIntactCTerm(BoolPredicate),
    TerminalBiophysics(TerminalWindowPredicate),
    PrositeMotif {
        pattern: Box<PrositePattern>,
        raw: String,
        polarity: PredicatePolarity,
    },
}

impl FieldPredicate {
    /// Returns the execution cost tier for this field predicate.
    #[inline]
    #[must_use]
    pub const fn cost_tier(&self) -> EvalCostTier {
        match self {
            Self::TaxId(_)
            | Self::Clade { .. }
            | Self::Species(_)
            | Self::FamilyId(_)
            | Self::FamilyName(_)
            | Self::ClusterId(_)
            | Self::SeqId(_)
            | Self::Accession(_)
            | Self::Gene(_)
            | Self::Pe(_)
            | Self::Reviewed(_)
            | Self::Has3d(_)
            | Self::ChainCount(_)
            | Self::Tier { .. }
            | Self::Description(_)
            | Self::DescriptionFused(_)
            | Self::DomainArch(_)
            | Self::Ec(_)
            | Self::Location { .. } => EvalCostTier::Tier0IndexBitmap,
            Self::ClusterSize(_) | Self::CentroidLen(_) | Self::ConservedPct(_) => {
                EvalCostTier::Tier1ClusterDir
            }
            Self::SeqLen(_) | Self::PctId(_) | Self::Cov(_) | Self::IsCentroid(_) => {
                EvalCostTier::Tier2SeqDir
            }
            Self::StructureSource { .. }
            | Self::StructureLicense { .. }
            | Self::StructureCofactor { .. }
            | Self::Structure3diMotif { .. }
            | Self::Structure3d { .. }
            | Self::StructureConstellation { .. } => EvalCostTier::Tier3BStructure3D,
            Self::Biophysics1d { .. }
            | Self::TmHelices(_)
            | Self::HasSignalPeptide(_)
            | Self::CoiledCoils(_)
            | Self::LongestIdr(_)
            | Self::HasIntactNTerm(_)
            | Self::HasIntactCTerm(_)
            | Self::TerminalBiophysics(_)
            | Self::PrositeMotif { .. } => EvalCostTier::Tier3ABiophysics1D,
        }
    }

    /// Returns the execution routing strategy (`Tier0Direct` vs `FusedPipeline`) for this predicate (`ARCH-1`).
    #[inline]
    #[must_use]
    pub const fn eval_route(&self) -> PredEvalRoute {
        match self.cost_tier() {
            EvalCostTier::Tier0IndexBitmap => PredEvalRoute::Tier0Direct,
            EvalCostTier::Tier1ClusterDir
            | EvalCostTier::Tier2SeqDir
            | EvalCostTier::Tier3ABiophysics1D
            | EvalCostTier::Tier3BStructure3D => PredEvalRoute::FusedPipeline,
        }
    }

    /// Returns the short-circuit evaluation priority within Tier 3B (`1..=5`, lower is cheaper).
    #[inline]
    #[must_use]
    pub const fn p3d_eval_priority(&self) -> u8 {
        match self {
            Self::StructureSource { .. }
            | Self::StructureLicense { .. }
            | Self::StructureCofactor { .. } => 1,
            Self::Structure3diMotif { .. } => 2,
            Self::Structure3d { metric, .. } => metric.eval_priority(),
            Self::StructureConstellation { .. } => 5,
            _ => 255,
        }
    }

    /// Attempts to invert `self` (`NOT pred -> pred_inverted`) if and only if the predicate is
    /// total and non-nullable (`INV-OPT-NNF-TOTAL-INVERSION`):
    /// - `SeqLen`, `CentroidLen`, `ClusterSize`, `ClusterId`, `SeqId`, `IsCentroid`, `Has3d` (`With3dEnsemble <-> Without3dEnsemble`),
    /// - `Species`, `FamilyName`, `PrositeMotif`, and `Accession` (`Exact`, `Prefix`, `InSet` via `apply_polarity_bitmap`; `Contains` via `matches_str`).
    ///
    /// Returns `None` for nullable/optional fields (`TaxId`, `FamilyId`), multi-chain existential `.p3d`
    /// predicates (`StructureSource`, `Structure3diMotif`, `Structure3d`), `f32`-tolerance predicates
    /// (`ConservedPct`, `Biophysics1d`), and `PctId`/`Cov`.
    #[must_use]
    pub fn try_invert_total(&self) -> Option<Self> {
        match self {
            Self::SeqLen(np) => Some(Self::SeqLen(np.invert_ord())),
            Self::CentroidLen(np) => Some(Self::CentroidLen(np.invert_ord())),
            Self::ClusterSize(np) => Some(Self::ClusterSize(np.invert_ord())),
            Self::ClusterId(np) => Some(Self::ClusterId(np.invert_ord())),
            Self::SeqId(np) => Some(Self::SeqId(np.invert_ord())),
            Self::IsCentroid(bp) => Some(Self::IsCentroid(bp.invert_total())),
            Self::Reviewed(bp) => Some(Self::Reviewed(bp.invert_total())),
            Self::Has3d(cf) => Some(Self::Has3d(cf.invert_total())),
            Self::ChainCount(np) => Some(Self::ChainCount(np.invert_ord())),
            Self::Species(sp) => Some(Self::Species(sp.invert())),
            Self::FamilyName(sp) => Some(Self::FamilyName(sp.invert())),
            Self::Accession(sp) => Some(Self::Accession(sp.invert())),
            Self::Gene(sp) => Some(Self::Gene(sp.invert())),
            Self::Description(sp) => Some(Self::Description(sp.invert())),
            Self::Clade {
                selectors,
                polarity,
            } => Some(Self::Clade {
                selectors: selectors.clone(),
                polarity: polarity.invert(),
            }),
            Self::Tier { tiers, polarity } => Some(Self::Tier {
                tiers: tiers.clone(),
                polarity: polarity.invert(),
            }),
            Self::Ec(sp) => Some(Self::Ec(sp.invert())),
            Self::Location {
                locations,
                polarity,
            } => Some(Self::Location {
                locations: locations.clone(),
                polarity: polarity.invert(),
            }),
            Self::PrositeMotif {
                pattern,
                raw,
                polarity,
            } => Some(Self::PrositeMotif {
                pattern: pattern.clone(),
                raw: raw.clone(),
                polarity: polarity.invert(),
            }),
            Self::TmHelices(np) => Some(Self::TmHelices(np.invert_ord())),
            Self::HasSignalPeptide(bp) => Some(Self::HasSignalPeptide(bp.invert_total())),
            Self::CoiledCoils(np) => Some(Self::CoiledCoils(np.invert_ord())),
            Self::LongestIdr(np) => Some(Self::LongestIdr(np.invert_ord())),
            Self::HasIntactNTerm(bp) => Some(Self::HasIntactNTerm(bp.invert_total())),
            Self::HasIntactCTerm(bp) => Some(Self::HasIntactCTerm(bp.invert_total())),
            // Non-total / nullable / domain-sharded (`DomainArch`: positive emits matched domains
            // only while negated excludes all protein domains) / existential `.p3d` predicates:
            _ => None,
        }
    }

    /// Exhaustively splits any inline-negated atomic [`FieldPredicate`] (`PredicatePolarity::Negated`)
    /// into its strictly-positive counterpart (`Some(pos_pred)`), returning `None` for positive
    /// leaves and compound [`FieldPredicate::DescriptionFused`] (`INV-DSL-POSITIVE-ATOMIC-1`).
    ///
    /// Deliberately matches every variant explicitly with zero `_ => None` wildcard so adding a
    /// new `FieldPredicate` variant fails compilation until its polarity splitting is specified.
    #[must_use]
    pub fn split_negation(&self) -> Option<Self> {
        match self {
            Self::TaxId(np) => pos_num(np, Self::TaxId),
            Self::FamilyId(np) => pos_num(np, Self::FamilyId),
            Self::ClusterId(np) => pos_num(np, Self::ClusterId),
            Self::SeqId(np) => pos_num(np, Self::SeqId),
            Self::Pe(np) => pos_num(np, Self::Pe),
            Self::ChainCount(np) => pos_num(np, Self::ChainCount),
            Self::ClusterSize(np) => pos_num(np, Self::ClusterSize),
            Self::CentroidLen(np) => pos_num(np, Self::CentroidLen),
            Self::ConservedPct(np) => pos_num(np, Self::ConservedPct),
            Self::SeqLen(np) => pos_num(np, Self::SeqLen),
            Self::PctId(np) => pos_num(np, Self::PctId),
            Self::Cov(np) => pos_num(np, Self::Cov),
            Self::TmHelices(np) => pos_num(np, Self::TmHelices),
            Self::CoiledCoils(np) => pos_num(np, Self::CoiledCoils),
            Self::LongestIdr(np) => pos_num(np, Self::LongestIdr),
            Self::Biophysics1d { metric, pred } => pos_biophys(*metric, pred),
            Self::Structure3d { metric, pred } => pos_structure_3d(*metric, pred),
            Self::TerminalBiophysics(tp) => pos_terminal_biophys(tp),
            Self::Reviewed(bp) => pos_bool(*bp, Self::Reviewed),
            Self::IsCentroid(bp) => pos_bool(*bp, Self::IsCentroid),
            Self::HasSignalPeptide(bp) => pos_bool(*bp, Self::HasSignalPeptide),
            Self::HasIntactNTerm(bp) => pos_bool(*bp, Self::HasIntactNTerm),
            Self::HasIntactCTerm(bp) => pos_bool(*bp, Self::HasIntactCTerm),
            Self::Has3d(cf) => pos_has_3d(*cf),
            Self::Species(sp) => pos_str(sp, Self::Species),
            Self::FamilyName(sp) => pos_str(sp, Self::FamilyName),
            Self::Accession(sp) => pos_str(sp, Self::Accession),
            Self::Gene(sp) => pos_str(sp, Self::Gene),
            Self::Description(sp) => pos_str(sp, Self::Description),
            Self::Ec(sp) => pos_str(sp, Self::Ec),
            Self::DescriptionFused(_) => None,
            Self::Clade {
                selectors,
                polarity,
            } => pos_clade(selectors, *polarity),
            Self::Location {
                locations,
                polarity,
            } => pos_location(locations, *polarity),
            Self::Tier { tiers, polarity } => pos_tier(tiers, *polarity),
            Self::DomainArch(pat) => pos_arch(pat),
            Self::PrositeMotif {
                pattern,
                raw,
                polarity,
            } => pos_motif(pattern, raw, *polarity, false),
            Self::StructureSource { sources, polarity } => pos_sources(sources, *polarity),
            Self::StructureLicense { licenses, polarity } => pos_licenses(licenses, *polarity),
            Self::StructureCofactor {
                cofactors,
                wildcard_any,
                polarity,
            } => pos_cofactors(cofactors, *wildcard_any, *polarity),
            Self::Structure3diMotif {
                pattern,
                raw,
                polarity,
            } => pos_motif(pattern, raw, *polarity, true),
            Self::StructureConstellation {
                spec,
                raw,
                polarity,
            } => pos_constellation(spec, raw, *polarity),
        }
    }

    /// Returns the exact [`CanonicalFilterField`] corresponding to this [`FieldPredicate`]
    /// (zero `_ =>` wildcard so adding a new `FieldPredicate` fails compilation until mapped).
    #[inline]
    #[must_use]
    pub const fn canonical_field(&self) -> CanonicalFilterField {
        match self {
            Self::TaxId(_) => CanonicalFilterField::TaxId,
            Self::Clade { .. } => CanonicalFilterField::Clade,
            Self::Species(_) => CanonicalFilterField::Species,
            Self::FamilyId(_) => CanonicalFilterField::FamilyId,
            Self::FamilyName(_) => CanonicalFilterField::Family,
            Self::ClusterId(_) => CanonicalFilterField::ClusterId,
            Self::SeqId(_) => CanonicalFilterField::SeqId,
            Self::Accession(_) => CanonicalFilterField::Accession,
            Self::Gene(_) => CanonicalFilterField::Gene,
            Self::Pe(_) => CanonicalFilterField::Pe,
            Self::Reviewed(_) => CanonicalFilterField::Reviewed,
            Self::Has3d(_) => CanonicalFilterField::Has3d,
            Self::ChainCount(_) => CanonicalFilterField::ChainCount,
            Self::Tier { .. } => CanonicalFilterField::Tier,
            Self::Description(_) | Self::DescriptionFused(_) => CanonicalFilterField::Description,
            Self::DomainArch(_) => CanonicalFilterField::Arch,
            Self::Ec(_) => CanonicalFilterField::Ec,
            Self::Location { .. } => CanonicalFilterField::Location,
            Self::ClusterSize(_) => CanonicalFilterField::ClusterSize,
            Self::CentroidLen(_) => CanonicalFilterField::CentroidLen,
            Self::ConservedPct(_) => CanonicalFilterField::ConservedPct,
            Self::SeqLen(_) => CanonicalFilterField::Len,
            Self::PctId(_) => CanonicalFilterField::PctId,
            Self::Cov(_) => CanonicalFilterField::Cov,
            Self::IsCentroid(_) => CanonicalFilterField::IsCentroid,
            Self::StructureSource { .. } => CanonicalFilterField::Source,
            Self::StructureLicense { .. } => CanonicalFilterField::License,
            Self::StructureCofactor { .. } => CanonicalFilterField::Cofactor,
            Self::Structure3diMotif { .. } => CanonicalFilterField::Motif3di,
            Self::Structure3d { metric, .. } => match metric {
                Structure3dMetric::Plddt => CanonicalFilterField::Plddt,
                Structure3dMetric::MinPlddt => CanonicalFilterField::MinPlddt,
                Structure3dMetric::BFactor => CanonicalFilterField::BFactor,
                Structure3dMetric::MaxBFactor => CanonicalFilterField::MaxBFactor,
                Structure3dMetric::Resolution => CanonicalFilterField::Resolution,
                Structure3dMetric::Conformations => CanonicalFilterField::Conformations,
                Structure3dMetric::HelixPct => CanonicalFilterField::HelixPct,
                Structure3dMetric::SheetPct => CanonicalFilterField::SheetPct,
                Structure3dMetric::CoilPct => CanonicalFilterField::CoilPct,
                Structure3dMetric::HingeResidues => CanonicalFilterField::HingeResidues,
                Structure3dMetric::HingeRmsd => CanonicalFilterField::HingeRmsd,
            },
            Self::StructureConstellation { .. } => CanonicalFilterField::Triad,
            Self::Biophysics1d { metric, .. } => match metric {
                BiophysicsMetric::IsoelectricPoint => CanonicalFilterField::Pi,
                BiophysicsMetric::NetChargePh74 => CanonicalFilterField::Charge,
                BiophysicsMetric::Gravy => CanonicalFilterField::Gravy,
                BiophysicsMetric::CysCount => CanonicalFilterField::Cys,
                BiophysicsMetric::CysPct => CanonicalFilterField::CysPct,
                BiophysicsMetric::AromaticPct => CanonicalFilterField::AromaticPct,
                BiophysicsMetric::TrpTyrCount => CanonicalFilterField::TrpTyr,
                BiophysicsMetric::ShannonEntropyBits => CanonicalFilterField::SeqEntropy,
                BiophysicsMetric::MolecularWeightDa => CanonicalFilterField::Mw,
                BiophysicsMetric::AliphaticIndex => CanonicalFilterField::AliphaticIndex,
                BiophysicsMetric::ProCount => CanonicalFilterField::Pro,
                BiophysicsMetric::ProPct => CanonicalFilterField::ProPct,
                BiophysicsMetric::Uv280Extinction => CanonicalFilterField::A280,
                BiophysicsMetric::FractionChargedResidues => CanonicalFilterField::Fcr,
                BiophysicsMetric::MaxHydropathyWindow19 => CanonicalFilterField::MaxHydro19,
                BiophysicsMetric::Topology => CanonicalFilterField::TmHelices,
                BiophysicsMetric::LongestIdr => CanonicalFilterField::LongestIdr,
            },
            Self::TmHelices(_) => CanonicalFilterField::TmHelices,
            Self::HasSignalPeptide(_) => CanonicalFilterField::HasSignalPeptide,
            Self::CoiledCoils(_) => CanonicalFilterField::CoiledCoils,
            Self::LongestIdr(_) => CanonicalFilterField::LongestIdr,
            Self::HasIntactNTerm(_) => CanonicalFilterField::HasIntactNTerm,
            Self::HasIntactCTerm(_) => CanonicalFilterField::HasIntactCTerm,
            Self::TerminalBiophysics(tp) => match (tp.terminus, tp.metric) {
                (TerminusKind::NTerm, TerminalMetricKind::Gravy) => {
                    CanonicalFilterField::NTermGravy
                }
                (TerminusKind::CTerm, TerminalMetricKind::Gravy) => {
                    CanonicalFilterField::CTermGravy
                }
                (TerminusKind::NTerm, TerminalMetricKind::NetChargePh74) => {
                    CanonicalFilterField::NTermCharge
                }
                (TerminusKind::CTerm, TerminalMetricKind::NetChargePh74) => {
                    CanonicalFilterField::CTermCharge
                }
            },
            Self::PrositeMotif { .. } => CanonicalFilterField::Motif,
        }
    }

    /// Returns `true` iff `self` is a `1:1` chain-native `.p3d`/`.p3d.p1d` total field safe to
    /// invert across `NOT` under `OptimizerUniverseScope::P3dChain` (`INV-P3D-CHAIN-EXPLAIN-AND-ARCH-5`).
    #[inline]
    #[must_use]
    pub const fn is_p3d_chain_native_total(&self) -> bool {
        self.canonical_field().capabilities().p3d_chain_native_total
    }
}

fn pos_num<T: Clone>(
    np: &NumericPredicate<T>,
    wrap: fn(NumericPredicate<T>) -> FieldPredicate,
) -> Option<FieldPredicate> {
    np.is_negated()
        .then(|| wrap(NumericPredicate::positive(np.pred.clone())))
}

#[inline]
fn pos_bool(
    bp: BoolPredicate,
    wrap: fn(BoolPredicate) -> FieldPredicate,
) -> Option<FieldPredicate> {
    bp.is_negated()
        .then(|| wrap(BoolPredicate::positive(bp.pred)))
}

#[inline]
fn pos_has_3d(cf: Polarized<ConformationFilter>) -> Option<FieldPredicate> {
    cf.is_negated()
        .then(|| FieldPredicate::Has3d(Polarized::positive(cf.pred)))
}

fn pos_str(
    sp: &StringMatchPredicate,
    wrap: fn(StringMatchPredicate) -> FieldPredicate,
) -> Option<FieldPredicate> {
    let (pos, neg) = sp.split_negation();
    neg.then(|| wrap(pos))
}

fn pos_biophys(metric: BiophysicsMetric, pred: &NumericPredicate<f32>) -> Option<FieldPredicate> {
    pred.is_negated().then(|| FieldPredicate::Biophysics1d {
        metric,
        pred: NumericPredicate::positive(pred.pred.clone()),
    })
}

fn pos_structure_3d(
    metric: Structure3dMetric,
    pred: &NumericPredicate<f32>,
) -> Option<FieldPredicate> {
    pred.is_negated().then(|| FieldPredicate::Structure3d {
        metric,
        pred: NumericPredicate::positive(pred.pred.clone()),
    })
}

fn pos_terminal_biophys(tp: &TerminalWindowPredicate) -> Option<FieldPredicate> {
    tp.polarity.is_negated().then(|| {
        let mut pos = tp.clone();
        pos.polarity = PredicatePolarity::Positive;
        FieldPredicate::TerminalBiophysics(pos)
    })
}

fn pos_clade(
    selectors: &[pvault_storage::taxonomy::CladeSelector],
    polarity: PredicatePolarity,
) -> Option<FieldPredicate> {
    polarity.is_negated().then(|| FieldPredicate::Clade {
        selectors: selectors.to_vec(),
        polarity: PredicatePolarity::Positive,
    })
}

fn pos_location(
    locations: &[SubcellularLocation],
    polarity: PredicatePolarity,
) -> Option<FieldPredicate> {
    polarity.is_negated().then(|| FieldPredicate::Location {
        locations: locations.to_vec(),
        polarity: PredicatePolarity::Positive,
    })
}

fn pos_tier(tiers: &[PfamTier], polarity: PredicatePolarity) -> Option<FieldPredicate> {
    polarity.is_negated().then(|| FieldPredicate::Tier {
        tiers: tiers.to_vec(),
        polarity: PredicatePolarity::Positive,
    })
}

fn pos_arch(pat: &ArchPattern) -> Option<FieldPredicate> {
    pat.polarity.is_negated().then(|| {
        FieldPredicate::DomainArch(ArchPattern {
            steps: pat.steps.clone(),
            raw: pat.raw.clone(),
            polarity: PredicatePolarity::Positive,
        })
    })
}

fn pos_motif(
    pattern: &PrositePattern,
    raw: &str,
    polarity: PredicatePolarity,
    is_3di: bool,
) -> Option<FieldPredicate> {
    polarity.is_negated().then(|| {
        let pattern = Box::new(pattern.clone());
        let raw = raw.to_owned();
        if is_3di {
            FieldPredicate::Structure3diMotif {
                pattern,
                raw,
                polarity: PredicatePolarity::Positive,
            }
        } else {
            FieldPredicate::PrositeMotif {
                pattern,
                raw,
                polarity: PredicatePolarity::Positive,
            }
        }
    })
}

fn pos_sources(sources: &[StructureSource], polarity: PredicatePolarity) -> Option<FieldPredicate> {
    polarity
        .is_negated()
        .then(|| FieldPredicate::StructureSource {
            sources: sources.to_vec(),
            polarity: PredicatePolarity::Positive,
        })
}

fn pos_licenses(licenses: &[LicenseKind], polarity: PredicatePolarity) -> Option<FieldPredicate> {
    polarity
        .is_negated()
        .then(|| FieldPredicate::StructureLicense {
            licenses: licenses.to_vec(),
            polarity: PredicatePolarity::Positive,
        })
}

fn pos_cofactors(
    cofactors: &[CofactorCode],
    wildcard_any: bool,
    polarity: PredicatePolarity,
) -> Option<FieldPredicate> {
    polarity
        .is_negated()
        .then(|| FieldPredicate::StructureCofactor {
            cofactors: cofactors.to_vec(),
            wildcard_any,
            polarity: PredicatePolarity::Positive,
        })
}

fn pos_constellation(
    spec: &ConstellationSpec,
    raw: &str,
    polarity: PredicatePolarity,
) -> Option<FieldPredicate> {
    polarity
        .is_negated()
        .then(|| FieldPredicate::StructureConstellation {
            spec: Box::new(spec.clone()),
            raw: raw.to_owned(),
            polarity: PredicatePolarity::Positive,
        })
}
