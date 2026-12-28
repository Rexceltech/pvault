//! Reusable Single-Pass `PVVEP08` Landscape Driver, Functional Site Locks & Batch Variant
//! Scoring Engine (`pvault_audit::vep_landscape`, `RM-181`, `INV-PVVEP05-LANDSCAPE-API-1`,
//! `INV-VEP-GIANT-STREAM-3`, `INV-VEP-UNITS-HOMOGENEITY-6`).
//!
//! Designed as the canonical single source of truth shared across:
//! - REST `POST /api/v1/vep/landscape` (JSON + 64B-aligned `PVVL01` binary framing) and
//!   `POST /api/v1/vep/score-variants`
//! - CLI `pvault score-variants`
//! - Lean MCP `pvault_evaluate_construct` highlights (`extract_compact_fitness_highlights_bits`)
//! - Wave 3 `RM-179` (`optimize-construct`) via [`FunctionalSiteLocks::to_site_constraints`]
//! - Wave 4 `RM-182` Web Workbench via [`VepLandscapeResult::encode_pvvl01`].

use crate::chain_eval::holo_propagate::{
    extract_direct_metal_cof2_atom_contacts, rebased_chain_ligand_entries,
};
use crate::chain_eval::is_catalytic_or_prosite_active_site_motif;
use crate::chain_eval::pvvep::{
    ChainVepCache, MsaPoolScope, PreprojectedWindow3dInput, PvvepLandscapeRequest,
    PvvepMsaStageCtx, PvvepProteinLandscape, build_mutant_backbone_atom_mask,
};
use crate::dto::MsaSourceKind;
use crate::parent_input::{
    ParentInputKind, parse_parent_staged_handle, select_inline_structure_parent_chains,
    select_staged_structure_parent_chains,
};
use crate::projection::AtomConstructProjection;
use crate::structural_model::Domain3dModality;
use pvault_3d::PerResidue3dQuality;
use pvault_3d::hse::solve_native_template_disulfide_pairs_with_authoritative;
use pvault_core::biophysics::pvvep::{
    AlignedPvvepBuf, FunctionalLockBits, MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, PVVL01_GNM_CHANNELS,
    Pvvep08FusedOutput, PvvlEncodeOptions, PvvlEncodeSpec, PvvlError, SiteConstraint,
    UNKNOWN_OR_GAP_AA_U8, encode_pvvl01, f16_bits_to_f32, sanitize_potts_temp,
    score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d,
};
use pvault_core::biophysics::{ConstructCompartmentIntent, ExpressionHost};
use pvault_core::epistasis::{
    FitnessSource, MutationEditOp, MutationSpecError, clean_zero_f32, parse_mutation_spec,
    trim_bom_and_whitespace, validate_mutation_edits_against_wt,
};
use pvault_core::types::{
    ClusterId, CofactorClass, LIGAND_MIN_DIST_UNKNOWN, P3dChainId, Percentage, PolypeptideSlice,
    Residue, SeqId,
};
use pvault_query::dms_scoring::backbone::ResolvedBackbone;
use pvault_query::dms_scoring::vep::build_giant_sub_windows_for_sets;
use pvault_query::dms_scoring::vep_features::{
    OwnedAnalyticalIndel3d, ResolvedGiantVep3d, ResolvedVepBackbone,
    build_resolved_vep_fragment_with_indel_3d, extract_aa_agnostic_cofactor_pocket,
};
use pvault_query::reader::VaultConservationExt;
use pvault_query::reader::epistasis_pool::EpistasisPoolPass2Policy;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::structure3d::{
    AssemblyPartnerFilter, compute_pv3dasm2_oligomer_interface_mask_with_filter,
    filter_biological_cofactors, resolve_pv3dasm2_oligomer_context_with_filter,
};
use pvault_query::service::{
    MappedPvvepModel, MetadataFilterSpec, StagedStructureResolver, VaultService,
    merge_chain_selectors,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    EnsembleResolutionSource, LocalP3dMmapStorage, ResolvedSequenceEnsemble3D, StructureVaultReader,
};
use pvault_storage::taxonomy::TaxPvtaxView;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Maximum heavy-atom contact distance (`3.8 Å = 38 tenths`) for chain-local `PV3DCOF2` cofactor
/// contacts (`INV-W3-5`).
const MAX_COFACTOR_LOCK_DIST_TENTH_A: u8 = 38;

/// Default maximum stabilizing single-mutant highlights returned in [`VepLandscapeResponseDto`].
pub const DEFAULT_TOP_K_STABILIZING: usize = 20;

/// Default maximum compensatory pairwise `J_ij` highlights returned in [`VepLandscapeResponseDto`].
pub const DEFAULT_TOP_K_COUPLINGS: usize = 20;

/// Default edge scan cap for full landscape highlight extraction (`<= 256` strongest `J_ij` edges).
const LANDSCAPE_HIGHLIGHT_EDGE_SCAN_LIMIT: usize = 256;

/// Canonical score unit string emitted on all VEP landscape & batch scoring DTOs
/// (`INV-VEP-UNITS-HOMOGENEITY-6`).
pub const VEP_SCORE_UNIT_CALIBRATED_NATS: &str = "calibrated_nats";

// =============================================================================
// Public ADTs & Wire DTOs
// =============================================================================

/// Closed 1-byte biological or optimizer reason why a residue is locked against mutation
/// (`INV-PVVEP05-LANDSCAPE-API-1`, consumed directly by Wave 3 `RM-179`, `INV-B4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FunctionalLockReason {
    CatalyticActiveSite = 1,
    CofactorMetalContact = 2,
    IntrachainDisulfide = 3,
    OligomerInterface = 4,
    SignalPeptide = 5,
    UnalignedSegment = 6,
    LowPlddtDisorderedTail = 7,
    UserLocked = 8,
    SafetyLocked = 9,
}

const _: () = assert!(core::mem::size_of::<FunctionalLockReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<FunctionalLockReason>>() == 1);

impl FunctionalLockReason {
    /// Returns the matching [`FunctionalLockBits`] single-bit flag for core biological locks
    /// (`bits 0..=3`), or [`FunctionalLockBits::EMPTY`] for optimizer/user/safety locks.
    #[inline]
    #[must_use]
    pub const fn bit(self) -> FunctionalLockBits {
        match self {
            Self::CatalyticActiveSite => FunctionalLockBits::CATALYTIC_ACTIVE_SITE,
            Self::CofactorMetalContact => FunctionalLockBits::COFACTOR_METAL_CONTACT,
            Self::IntrachainDisulfide => FunctionalLockBits::INTRACHAIN_DISULFIDE,
            Self::OligomerInterface => FunctionalLockBits::OLIGOMER_INTERFACE,
            Self::SignalPeptide
            | Self::UnalignedSegment
            | Self::LowPlddtDisorderedTail
            | Self::UserLocked
            | Self::SafetyLocked => FunctionalLockBits::EMPTY,
        }
    }

    /// Expands a validated [`FunctionalLockBits`] mask into ordered [`FunctionalLockReason`] entries.
    #[must_use]
    pub fn reasons_from_mask(mask: u8) -> Vec<Self> {
        let mut out = Vec::with_capacity(4);
        if (mask & FunctionalLockBits::CATALYTIC_ACTIVE_SITE.bits()) != 0 {
            out.push(Self::CatalyticActiveSite);
        }
        if (mask & FunctionalLockBits::COFACTOR_METAL_CONTACT.bits()) != 0 {
            out.push(Self::CofactorMetalContact);
        }
        if (mask & FunctionalLockBits::INTRACHAIN_DISULFIDE.bits()) != 0 {
            out.push(Self::IntrachainDisulfide);
        }
        if (mask & FunctionalLockBits::OLIGOMER_INTERFACE.bits()) != 0 {
            out.push(Self::OligomerInterface);
        }
        out
    }
}

/// One lossless run-length-encoded functional lock span in 1-based closed full-protein coordinates
/// (`INV-W2B-RLE-LOSSLESS-1`).
///
/// Contiguous 1-based residues sharing identical `(mask, reasons)` are merged into a single
/// `[start..=end]` span; `wt_aa` is populated iff `start == end` (single-residue span) and omitted
/// on multi-residue spans for wire compactness.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FunctionalLockSpanDto {
    pub start: u16,
    pub end: u16,
    pub mask: u8,
    pub reasons: Vec<FunctionalLockReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wt_aa: Option<char>,
}

impl FunctionalLockSpanDto {
    /// Exact number of residues covered by this closed 1-based span (`end - start + 1`).
    #[inline]
    #[must_use]
    pub const fn residue_count(&self) -> usize {
        (self.end.saturating_sub(self.start) as usize).saturating_add(1)
    }

    /// Returns `true` iff 1-based coordinate `pos1` lies inside `[start..=end]`.
    #[inline]
    #[must_use]
    pub const fn contains_pos1(&self, pos1: u16) -> bool {
        pos1 >= self.start && pos1 <= self.end
    }
}

/// Appends one locked 1-based residue into a sorted ascending RLE span vector, merging strictly
/// adjacent residues (`prev.end + 1 == pos_1based`) that share identical `(mask, reasons)` and
/// clearing `wt_aa` when a span grows beyond length 1 (`INV-W2B-RLE-LOSSLESS-1`).
pub(crate) fn push_rle_functional_lock_site(
    spans: &mut Vec<FunctionalLockSpanDto>,
    pos_1based: u16,
    wt_aa: char,
    mask: u8,
    reasons: Vec<FunctionalLockReason>,
) {
    if let Some(last) = spans.last_mut()
        && last.end.checked_add(1) == Some(pos_1based)
        && last.mask == mask
        && last.reasons == reasons
    {
        last.end = pos_1based;
        last.wt_aa = None;
        return;
    }
    spans.push(FunctionalLockSpanDto {
        start: pos_1based,
        end: pos_1based,
        mask,
        reasons,
        wt_aa: Some(wt_aa),
    });
}

/// Closed 1-byte provenance of experimental holo cofactor/metal locks applied on a
/// [`VepLandscapeResult`] (`INV-W2B-HOLO-SSOT-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum HoloCofactorLockSource {
    #[default]
    None = 1,
    PrimaryExperimentalTemplate = 2,
    ClusterSiblingExperimentalPdbs = 3,
}

const _: () = assert!(core::mem::size_of::<HoloCofactorLockSource>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HoloCofactorLockSource>>() == 1);

/// Per-residue functional lock mask and RLE structured spans reusable by Wave 3 `RM-179`
/// (`optimize-construct`) with zero extraction duplication (`INV-PVVEP05-LANDSCAPE-API-1`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunctionalSiteLocks {
    /// `[L]` per-residue [`FunctionalLockBits`] bitmask (`bits 0..=3`, `bits 4..=7 == 0`).
    pub per_residue_mask: Vec<u8>,
    /// Sorted, non-overlapping RLE locked spans (`start` ascending).
    pub locked_sites: Vec<FunctionalLockSpanDto>,
}

impl FunctionalSiteLocks {
    /// Converts these locks directly into per-site [`SiteConstraint`]s for `pvault-core::biophysics::pvvep::optimize`
    /// (`SiteConstraint::Locked` for any locked or non-canonical wild-type residue;
    /// `SiteConstraint::AnyCanonical` for all other canonical residues).
    #[must_use]
    pub fn to_site_constraints(&self, wt_aa: &[u8]) -> Vec<SiteConstraint> {
        wt_aa
            .iter()
            .enumerate()
            .map(|(i, &aa)| {
                let locked = self.per_residue_mask.get(i).copied().unwrap_or(0) != 0;
                if locked || usize::from(aa) >= NUM_AA_CHANNELS {
                    SiteConstraint::Locked
                } else {
                    SiteConstraint::AnyCanonical
                }
            })
            .collect()
    }

    /// Slices full-protein locks into half-open window `[ws..we)`, clamping overlapping spans to
    /// `[ws+1..=we]` in original 1-based coordinates and recomputing `wt_aa` when a clamped span
    /// collapses to length 1 (`INV-W2B-RLE-LOSSLESS-1`).
    #[must_use]
    pub fn slice_window(&self, ws: usize, we: usize, full_wt_residues: &[Residue]) -> Self {
        let end = we.min(self.per_residue_mask.len());
        let start = ws.min(end);
        let mask = self.per_residue_mask[start..end].to_vec();
        let s1 = u16::try_from(start.saturating_add(1)).unwrap_or(u16::MAX);
        let e1 = u16::try_from(end).unwrap_or(u16::MAX);
        let sites = if start >= end {
            Vec::new()
        } else {
            self.locked_sites
                .iter()
                .filter_map(|span| {
                    if span.end < s1 || span.start > e1 {
                        return None;
                    }
                    let clamped_start = span.start.max(s1);
                    let clamped_end = span.end.min(e1);
                    let wt_aa = (clamped_start == clamped_end).then(|| {
                        span.wt_aa.unwrap_or_else(|| {
                            full_wt_residues
                                .get(usize::from(clamped_start.saturating_sub(1)))
                                .copied()
                                .map_or('X', Residue::to_char)
                        })
                    });
                    Some(FunctionalLockSpanDto {
                        start: clamped_start,
                        end: clamped_end,
                        mask: span.mask,
                        reasons: span.reasons.clone(),
                        wt_aa,
                    })
                })
                .collect()
        };
        Self {
            per_residue_mask: mask,
            locked_sites: sites,
        }
    }

    /// RLE-encodes strictly the sorted, deduplicated **touched** locked sites in `positions0`
    /// (never returning full enclosing spans from `functional_locks`; `INV-W2B-RLE-LOSSLESS-1`),
    /// matching WASM `collect_lock_hits_for_edits` 1:1.
    #[must_use]
    pub fn hits_for_positions0(
        &self,
        positions0: &[usize],
        wt_residues: &[Residue],
    ) -> Vec<FunctionalLockSpanDto> {
        if self.per_residue_mask.is_empty() || positions0.is_empty() {
            return Vec::new();
        }
        let mut uniq_pos0: Vec<usize> = positions0
            .iter()
            .copied()
            .filter(|&p0| self.per_residue_mask.get(p0).copied().unwrap_or(0) != 0)
            .collect();
        uniq_pos0.sort_unstable();
        uniq_pos0.dedup();
        let mut out = Vec::new();
        for p0 in uniq_pos0 {
            let Ok(pos_1based) = u16::try_from(p0.saturating_add(1)) else {
                break;
            };
            let bits = self.per_residue_mask[p0] & FunctionalLockBits::KNOWN_MASK;
            let wt_aa = wt_residues.get(p0).copied().map_or('X', Residue::to_char);
            push_rle_functional_lock_site(
                &mut out,
                pos_1based,
                wt_aa,
                bits,
                FunctionalLockReason::reasons_from_mask(bits),
            );
        }
        out
    }
}

/// Active tower regime for a VEP landscape or batch scoring run (`size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum VepLandscapeRegime {
    Dual3dEvo = 1,
    EvoOnly = 2,
    Struct3dOnly = 3,
}

const _: () = assert!(core::mem::size_of::<VepLandscapeRegime>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VepLandscapeRegime>>() == 1);

impl VepLandscapeRegime {
    #[inline]
    #[must_use]
    pub(crate) const fn from_fitness_source(src: FitnessSource) -> Option<Self> {
        match src {
            FitnessSource::PvvepDual3dEvo => Some(Self::Dual3dEvo),
            FitnessSource::PvvepEvoOnly => Some(Self::EvoOnly),
            FitnessSource::Pvvep3dOnly => Some(Self::Struct3dOnly),
            FitnessSource::AnalyticalMsaFallback => None,
        }
    }
}

/// Per-residue bounded Gaussian Network Model (GNM) dynamics unpacked lazily from
/// [`PvvepProteinLandscape`] (`0` duplicate eigensolves, `INV-PVVEP05-LANDSCAPE-API-1`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct GnmDynamicsSummary {
    pub has_gnm: bool,
    pub valid_components: u16,
    pub max_component_size: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub msf: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fast_stiffness: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mean_reff: Vec<f32>,
}

impl GnmDynamicsSummary {
    /// Unpacks the interleaved `[L * 3]` `f16` GNM buffer moved from `OwnedPvvepStruct3d`.
    #[must_use]
    pub(crate) fn from_landscape(landscape: &PvvepProteinLandscape) -> Self {
        let l = landscape.seq_len();
        let Some(ref raw_f16) = landscape.gnm_dynamics_f16 else {
            return Self::default();
        };
        if raw_f16.len() != l * PVVL01_GNM_CHANNELS || l == 0 {
            return Self::default();
        }
        let mut msf = Vec::with_capacity(l);
        let mut fast_stiffness = Vec::with_capacity(l);
        let mut mean_reff = Vec::with_capacity(l);
        for i in 0..l {
            let base = i * PVVL01_GNM_CHANNELS;
            msf.push(clean_finite_f32(f16_bits_to_f32(raw_f16[base])));
            fast_stiffness.push(clean_finite_f32(f16_bits_to_f32(raw_f16[base + 1])));
            mean_reff.push(clean_finite_f32(f16_bits_to_f32(raw_f16[base + 2])));
        }
        Self {
            has_gnm: true,
            valid_components: landscape.gnm_valid_components,
            max_component_size: landscape.gnm_max_component_size,
            msf,
            fast_stiffness,
            mean_reff,
        }
    }

    /// Packs `[L * 3]` interleaved `[msf, fast_stiffness, mean_reff]` for `PVVL01` encoding.
    #[must_use]
    pub fn to_interleaved_f32(&self) -> Option<Vec<f32>> {
        if !self.has_gnm || self.msf.is_empty() {
            return None;
        }
        let l = self.msf.len();
        if self.fast_stiffness.len() != l || self.mean_reff.len() != l {
            return None;
        }
        let mut out = Vec::with_capacity(l * PVVL01_GNM_CHANNELS);
        for i in 0..l {
            out.push(self.msf[i]);
            out.push(self.fast_stiffness[i]);
            out.push(self.mean_reff[i]);
        }
        Some(out)
    }
}

/// Top ranked stabilizing single-site mutation in calibrated physical nats (`> 0.0`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VepStabilizingMutationDto {
    pub pos_1based: u16,
    pub wt_aa: String,
    pub mut_aa: String,
    pub mutation: String,
    pub fused_delta_e: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub struct3d_delta_e: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evo_delta_e: Option<f32>,
}

/// Top ranked compensatory pairwise `J_ij` (+ Hopfield) epistatic rescue pair in calibrated
/// physical nats (`epistatic_delta_e > 0.0`, `total_delta_e == additive + epistatic`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VepCompensatoryPairDto {
    pub pos_i: u16,
    pub pos_j: u16,
    pub wt_i: String,
    pub wt_j: String,
    pub mut_i: String,
    pub mut_j: String,
    pub epistatic_delta_e: f32,
    pub total_delta_e: f32,
    pub j_frob_norm: f32,
}

/// Optional flat `[L, 20]` calibrated physical-nat landscape matrices returned when
/// `include_matrices = true` on JSON `POST /api/v1/vep/landscape`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VepLandscapeMatricesDto {
    /// `[L * 20]` row-major fused single-mutant `ΔE` in calibrated physical nats (`WT == 0.0`).
    pub fused_delta_e: Vec<f32>,
    /// Optional `[L * 20]` Pass-1 unattenuated `Struct3dTowerV4` `ΔE` in calibrated nats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub struct3d_delta_e: Option<Vec<f32>>,
    /// Optional `[L * 20]` Pass-1 unattenuated `EvoTowerV6` `ΔE` in calibrated nats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evo_delta_e: Option<Vec<f32>>,
    /// `[L]` per-residue `PoE-F1` 3D weight (`[0.0, 1.0]`).
    pub alpha_3d: Vec<f32>,
    /// `[L]` per-residue `PoE-F1` Evo weight (`[0.0, 1.0]`).
    pub beta_evo: Vec<f32>,
}

/// Canonical JSON response for `POST /api/v1/vep/landscape`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VepLandscapeResponseDto {
    pub target_label: String,
    pub wt_seq: String,
    pub seq_len: usize,
    pub window_start_1: u32,
    pub full_seq_len: u32,
    pub regime: VepLandscapeRegime,
    pub score_unit: String,
    pub sigma_fused_nats: f32,
    pub neff: f32,
    /// Scoring MSA Ekeberg `Neff` actually consumed by `PVVEP08` `EvoTower` (`None` under 3D-only;
    /// `INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_neff: Option<f32>,
    /// Estimator basis for `msa_neff` (`"raw_sample_ekeberg_pool"` when populated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_neff_basis: Option<pvault_core::types::NeffBasisKind>,
    /// Number of aligned rows in the `<= 2,048`-row MSA pool actually consumed by `PVVEP08` `EvoTower`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_pool_rows: Option<u32>,
    /// Single-cluster Ekeberg `Neff` of the matched vault cluster prior to multi-cluster pooling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_neff: Option<f32>,
    /// Estimator basis for `cluster_neff` (`"horvitz_thompson_cluster"` when populated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_neff_basis: Option<pvault_core::types::NeffBasisKind>,
    /// Provenance of the evolutionary MSA used for `PVVEP08` scoring.
    pub msa_source: MsaSourceKind,
    pub vep_model_label: String,
    pub functional_lock_mask: Vec<u8>,
    pub functional_locks: Vec<FunctionalLockSpanDto>,
    pub top_stabilizing: Vec<VepStabilizingMutationDto>,
    pub top_couplings: Vec<VepCompensatoryPairDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gnm: Option<GnmDynamicsSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrices: Option<VepLandscapeMatricesDto>,
}

/// Closed 1-byte variant category for [`VepScoredVariantDto`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum VepVariantScoreKind {
    WildType = 1,
    SingleMissense = 2,
    MultiMutant = 3,
    Deletion = 4,
    Insertion = 5,
    Truncation = 6,
    Delins = 7,
    Invalid = 8,
}

const _: () = assert!(core::mem::size_of::<VepVariantScoreKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VepVariantScoreKind>>() == 1);

/// Closed 1-byte per-variant scoring status for [`VepScoredVariantDto`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum VepVariantScoreStatus {
    Scored = 1,
    AbstainedUncovered = 2,
    OutOfBounds = 3,
    WtMismatch = 4,
    InvalidSpec = 5,
    OversizedEdit = 6,
}

const _: () = assert!(core::mem::size_of::<VepVariantScoreStatus>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VepVariantScoreStatus>>() == 1);

/// Per-variant score record emitted by [`VepLandscapeDriver::score_variants_batch`]
/// (all energies in calibrated `T = 1.0` physical nats, `INV-VEP-UNITS-HOMOGENEITY-6`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VepScoredVariantDto {
    pub index: usize,
    pub label: String,
    pub raw_spec: String,
    pub variant_kind: VepVariantScoreKind,
    pub status: VepVariantScoreStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_delta_e: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additive_delta_e: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistatic_delta_e: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub struct3d_delta_e: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evo_delta_e: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lock_hits: Vec<FunctionalLockSpanDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Canonical JSON response for `POST /api/v1/vep/score-variants` and `pvault score-variants`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VepScoreVariantsResponseDto {
    pub target_label: String,
    pub seq_len: usize,
    pub regime: VepLandscapeRegime,
    pub score_unit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_fused_nats: Option<f32>,
    pub windowed_giant_chain: bool,
    pub scored_count: usize,
    pub failed_count: usize,
    pub variants: Vec<VepScoredVariantDto>,
}

// =============================================================================
// Driver Inputs & Context
// =============================================================================

/// Closed target protein input for [`VepLandscapeDriver`].
#[derive(Copy, Clone, Debug)]
pub enum VepTargetInput<'a> {
    /// Raw canonical amino-acid sequence or single-record FASTA text.
    SequenceOrFasta(&'a str),
    /// Vault or `.p3d` accession token (e.g. `P04637`, `1QYS_A`).
    Accession(&'a str),
    /// Tenant-scoped staged structure handle (`@s_<16-hex>[#<chain>]`).
    StagedHandle {
        handle: &'a str,
        chain: Option<&'a str>,
    },
    /// Inline `.pdb` or `.cif` coordinate payload.
    InlineStructure {
        text: &'a str,
        chain: Option<&'a str>,
    },
}

impl<'a> VepTargetInput<'a> {
    /// Classifies a polymorphic raw string into [`VepTargetInput`] using [`ParentInputKind::classify`].
    #[must_use]
    pub fn from_polymorphic(raw: &'a str, chain: Option<&'a str>) -> Self {
        let trimmed = trim_bom_and_whitespace(raw);
        match ParentInputKind::classify(trimmed) {
            ParentInputKind::StagedHandle(h) => Self::StagedHandle { handle: h, chain },
            ParentInputKind::InlineStructureText(t) => Self::InlineStructure { text: t, chain },
            ParentInputKind::InlineFasta(f) | ParentInputKind::BareRawSequence(f) => {
                Self::SequenceOrFasta(f)
            }
            ParentInputKind::SingleTokenAccession(tok)
            | ParentInputKind::LocalStructurePath { path: tok, .. } => Self::Accession(tok),
        }
    }
}

/// Optional 1-based inclusive window for giant-chain (`L > 2048`) landscape queries.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VepLandscapeWindow {
    pub start_1based: u32,
    pub len: u32,
}

/// Cohesive request bundle for [`VepLandscapeDriver::compute_landscape`].
#[derive(Copy, Clone)]
pub struct VepLandscapeRequest<'a> {
    pub target: VepTargetInput<'a>,
    pub window: Option<VepLandscapeWindow>,
    pub top_k_stabilizing: usize,
    pub top_k_couplings: usize,
    pub intent: ConstructCompartmentIntent,
    pub host: Option<ExpressionHost>,
    pub staged_resolver: Option<&'a dyn StagedStructureResolver>,
}

/// Shared execution context for [`VepLandscapeDriver`], supporting both vault-backed (`service =
/// Some(...)`) and standalone 3D-only (`service = None` with inline `.pdb`/`.cif` or `.p3d`) modes.
pub struct VepDriverContext<'a, S: VaultStorage> {
    pub service: Option<&'a VaultService<S>>,
    pub p3d_reader: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    pub tax_reader: Option<Arc<TaxPvtaxView>>,
    pub vep_model: &'a MappedPvvepModel,
}

impl<'a, S: VaultStorage> VepDriverContext<'a, S> {
    /// Builds a [`VepDriverContext`] directly from an attached [`VaultService`].
    pub fn from_service(service: &'a VaultService<S>) -> anyhow::Result<Self> {
        let vep_model = service.vep_model().ok_or_else(|| {
            anyhow::anyhow!(
                "PVVEP08 neural model is not loaded on this VaultService; supply --vep-model or configure PVAULT_VEP_MODEL"
            )
        })?;
        Ok(Self {
            service: Some(service),
            p3d_reader: service.structure_vault().cloned(),
            tax_reader: service.reader().metadata().taxonomy().cloned().or_else(|| {
                service
                    .structure_vault()
                    .and_then(|p3d| p3d.metadata().taxonomy().cloned())
            }),
            vep_model,
        })
    }

    /// Builds a standalone 3D-only [`VepDriverContext`] without a `.pvault` sequence database.
    #[must_use]
    pub fn standalone(
        vep_model: &'a MappedPvvepModel,
        p3d_reader: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    ) -> Self {
        Self {
            service: None,
            p3d_reader,
            tax_reader: None,
            vep_model,
        }
    }
}

/// Complete single-pass landscape output reusable across REST JSON, `PVVL01` binary framing,
/// and Wave 3 `RM-179` optimization (`INV-PVVEP05-LANDSCAPE-API-1`).
pub struct VepLandscapeResult {
    pub target_label: String,
    pub wt_residues: Vec<Residue>,
    pub wt_aa: Vec<u8>,
    pub window_start_1: u32,
    pub full_seq_len: u32,
    pub regime: VepLandscapeRegime,
    pub neff: f32,
    pub msa_neff: Option<f32>,
    pub msa_pool_rows: Option<u32>,
    pub cluster_neff: Option<f32>,
    pub msa_source: MsaSourceKind,
    pub vep_model_label: String,
    pub fused: Box<Pvvep08FusedOutput>,
    pub gnm: GnmDynamicsSummary,
    pub functional_locks: FunctionalSiteLocks,
    pub(crate) holo_lock_source: HoloCofactorLockSource,
    pub top_stabilizing: Vec<VepStabilizingMutationDto>,
    pub top_couplings: Vec<VepCompensatoryPairDto>,
    /// Retained single-pass 3D template (`Arc` move, zero re-decode) for `RM-179` 3D surface
    /// developability cross-checks (`INV-PVVEP-OPTIMIZE-4SURFACE-1`).
    pub(crate) resolved_p3d: Option<Arc<PrecomputedCluster3d>>,
    /// Construct-to-3D-atom index projection (`[L]`) moved directly from `PvvepProteinLandscape`.
    pub(crate) ref_to_atom: Vec<Option<usize>>,
    /// Per-residue epistemic scoring mask (`[L]`): `true` iff at least one active tower covers `i`.
    pub(crate) site_can_score: Vec<bool>,
    /// Per-residue homolog template mismatch mask (`[L]`): `true` iff WT != mapped 3D template AA.
    pub(crate) site_template_mismatch: Vec<bool>,
    /// Per-residue apo-metal / cofactor-blind ligand mask (`[L]`).
    pub(crate) site_cofactor_blind: Vec<bool>,
    /// Resolved atom-frame oligomeric interface mask (`[atoms0.len()]`), reused across both
    /// functional lock extraction and `RM-179` WT `HseSapInput`.
    pub(crate) quaternary_interface_mask: Option<Vec<bool>>,
    /// Primary vault cluster resolved for this target (reused for MSA-backed `PVTOPO01 v3` SP
    /// detection in `vep_optimize` without re-searching the vault; `INV-OPT-SP-MSA-PARITY-2`).
    pub(crate) primary_cluster_id: Option<ClusterId>,
    /// Exact pinned vault sequence ID resolved for this target (`INV-OPT-SP-MSA-PARITY-2`).
    pub(crate) pinned_seq_id: Option<SeqId>,
    /// Per-residue 3D tower physical coverage mask (`[L]` when 3D tower active, empty otherwise),
    /// moved directly from `PvvepProteinLandscape` for per-tower candidate scoring (`INV-OPT-TOWER-UNITS-4`).
    pub(crate) struct3d_col_covered: Vec<bool>,
    /// Per-residue Evo MSA tower physical coverage mask (`[L]` when Evo tower active, empty
    /// otherwise), moved directly from `PvvepProteinLandscape` (`INV-OPT-TOWER-UNITS-4`).
    pub(crate) msa_col_covered: Vec<bool>,
}

impl VepLandscapeResult {
    /// Evaluates Pass-1 single-site guarded `(fused_nats, evo_nats, struct3d_nats)` and classifies
    /// `(pos0, alt)` via [`pvault_core::epistasis::MutationalEffectClass::classify`] in exact
    /// parity with `evaluate_construct` (`INV-V82-POE-FUSION-1`):
    /// - Gates Pass-1 `struct3d_nats` strictly on `struct3d_col_covered[pos0] && fused.c_3d[pos0] > 0.0
    ///   && !site_template_mismatch[pos0]` and `evo_nats` strictly on `msa_col_covered[pos0] &&
    ///   fused.m_evo[pos0] > 0.0`.
    /// - Applies exact `site_cofactor_blind` clamping (`struct3d <= 0.0`, `fused <= evo` or `<= 0.0`).
    /// - Populates [`pvault_core::epistasis::EffectClassStructuralGuards`] from
    ///   `functional_locks.per_residue_mask[pos0]` plus `UNMODELED_3D_GAP` when `Dual3dEvo` lacks
    ///   positive physical 3D confidence (`!struct3d_col_covered[pos0] || fused.c_3d[pos0] <= 0.0`).
    #[must_use]
    pub(crate) fn classify_single_edit_for_constraints(
        &self,
        pos0: usize,
        alt: u8,
    ) -> Option<pvault_core::epistasis::MutationalEffectClass> {
        let seq_len = self.wt_aa.len();
        let alt_idx = usize::from(alt);
        if pos0 >= seq_len || alt_idx >= NUM_AA_CHANNELS {
            return None;
        }
        let wt_idx = usize::from(self.wt_aa[pos0]);
        if wt_idx >= NUM_AA_CHANNELS || alt_idx == wt_idx {
            return None;
        }
        let has_3d = self.fused.struct3d.is_some();
        let has_evo = self.fused.evo.is_some();
        let s3d_covered = has_3d
            && self
                .struct3d_col_covered
                .get(pos0)
                .copied()
                .unwrap_or(false);
        let c3d_pos = self
            .fused
            .c_3d
            .get(pos0)
            .copied()
            .is_some_and(|w| w.is_finite() && w > 0.0);
        let msa_covered = has_evo && self.msa_col_covered.get(pos0).copied().unwrap_or(false);
        let m_evo_pos = self
            .fused
            .m_evo
            .get(pos0)
            .copied()
            .is_some_and(|w| w.is_finite() && w > 0.0);
        let is_mismatch = self
            .site_template_mismatch
            .get(pos0)
            .copied()
            .unwrap_or(false);
        let is_cof_blind = self.site_cofactor_blind.get(pos0).copied().unwrap_or(false);

        let mut s3d_nats = (s3d_covered && c3d_pos && !is_mismatch)
            .then(|| {
                self.fused.struct3d_cond_raw.as_deref().and_then(|raw| {
                    single_site_tower_de_nats(raw, self.fused.s3d_potts_temp, pos0, wt_idx, alt_idx)
                })
            })
            .flatten();
        let evo_nats = (msa_covered && m_evo_pos)
            .then(|| {
                self.fused.evo_cond_raw.as_deref().and_then(|raw| {
                    single_site_tower_de_nats(raw, self.fused.evo_potts_temp, pos0, wt_idx, alt_idx)
                })
            })
            .flatten();

        let mut composite = if is_mismatch {
            evo_nats?
        } else {
            let raw_fused = self
                .fused
                .fused_single_de_nats
                .get(pos0)
                .and_then(|r| r.get(alt_idx))
                .copied()?;
            if !raw_fused.is_finite() {
                return None;
            }
            raw_fused
        };
        if is_cof_blind {
            if let Some(s3) = s3d_nats.as_mut()
                && *s3 > 0.0
            {
                *s3 = 0.0;
            }
            composite = evo_nats.map_or_else(|| composite.min(0.0), |evo| composite.min(evo));
        }

        let fitness_source = match self.regime {
            VepLandscapeRegime::Dual3dEvo => FitnessSource::PvvepDual3dEvo,
            VepLandscapeRegime::EvoOnly => FitnessSource::PvvepEvoOnly,
            VepLandscapeRegime::Struct3dOnly => FitnessSource::Pvvep3dOnly,
        };
        let guards = self.single_site_structural_guards(pos0, fitness_source, s3d_covered, c3d_pos);
        Some(pvault_core::epistasis::MutationalEffectClass::classify(
            pvault_core::epistasis::MutationalEffectClassInput {
                composite_score: f64_to_clean_f32(composite),
                msa_total_delta_e: evo_nats.map(f64_to_clean_f32),
                struct3d_delta_e: s3d_nats.map(f64_to_clean_f32),
                fitness_source,
                guards,
            },
        ))
    }

    fn single_site_structural_guards(
        &self,
        pos0: usize,
        fitness_source: FitnessSource,
        s3d_covered: bool,
        c3d_pos: bool,
    ) -> pvault_core::epistasis::EffectClassStructuralGuards {
        let lock_bits = self
            .functional_locks
            .per_residue_mask
            .get(pos0)
            .copied()
            .unwrap_or(0);
        let mut guards = pvault_core::epistasis::EffectClassStructuralGuards::EMPTY;
        if (lock_bits & FunctionalLockBits::INTRACHAIN_DISULFIDE.bits()) != 0 {
            guards = guards.with_disulfide_break();
        }
        if (lock_bits & FunctionalLockBits::CATALYTIC_ACTIVE_SITE.bits()) != 0 {
            guards = guards.with_active_site();
        }
        if (lock_bits & FunctionalLockBits::COFACTOR_METAL_CONTACT.bits()) != 0 {
            guards = guards.with_metal_ligand();
        }
        if fitness_source == FitnessSource::PvvepDual3dEvo && (!s3d_covered || !c3d_pos) {
            guards = guards.with_unmodeled_3d_gap();
        }
        guards
    }

    /// Evaluates Pass-1 unattenuated `(evo_delta_e, struct3d_delta_e)` in calibrated physical
    /// **nats** for a candidate substitution list `[(pos0, alt_aa)]`, matching
    /// [`PvvepProteinLandscape::score_substitutions`] SSOT (`INV-OPT-TOWER-UNITS-4`):
    /// - Returns `(None, None)` when neither active tower covers any mutated site.
    /// - Abstains `struct3d_delta_e = None` when the 3D tower is inactive, all mutated sites are
    ///   unmodeled in 3D, or any mutated site is `template_mismatch`.
    /// - Clamps positive `struct3d_delta_e` to `<= 0.0` when any mutated site is `cofactor_blind`.
    #[must_use]
    pub(crate) fn score_candidate_tower_nats(
        &self,
        mutations: &[(usize, u8)],
    ) -> (Option<f32>, Option<f32>) {
        let has_evo = self.fused.evo.is_some();
        let has_3d = self.fused.struct3d.is_some();
        if mutations.is_empty() {
            return (has_evo.then_some(0.0), has_3d.then_some(0.0));
        }

        let seq_len = self.wt_aa.len();
        let s3d_mask = (has_3d && self.struct3d_col_covered.len() == seq_len)
            .then_some(self.struct3d_col_covered.as_slice());
        let msa_mask = (has_evo && self.msa_col_covered.len() == seq_len)
            .then_some(self.msa_col_covered.as_slice());

        let mut any_template_mismatch = false;
        let mut any_cofactor_blind = false;
        let mut unmodeled_3d_count = 0usize;
        let mut covered_msa_count = 0usize;
        let mut covered_3d_count = 0usize;
        for &(pos, alt) in mutations {
            if pos >= seq_len || alt >= 20 || self.wt_aa[pos] >= 20 {
                return (None, None);
            }
            any_template_mismatch |= self
                .site_template_mismatch
                .get(pos)
                .copied()
                .unwrap_or(false);
            any_cofactor_blind |= self.site_cofactor_blind.get(pos).copied().unwrap_or(false);
            let s3d_cov = has_3d && s3d_mask.is_none_or(|m| m[pos]);
            let msa_cov = has_evo && msa_mask.is_none_or(|m| m[pos]);
            if has_3d && !s3d_cov {
                unmodeled_3d_count += 1;
            }
            if msa_cov {
                covered_msa_count += 1;
            }
            if s3d_cov {
                covered_3d_count += 1;
            }
        }
        if covered_msa_count == 0 && covered_3d_count == 0 {
            return (None, None);
        }

        let raw = self.fused.score_substitutions_decomposed_with_masks(
            &self.wt_aa,
            mutations,
            s3d_mask,
            msa_mask,
        );
        if !raw.delta_e_total_nats.is_finite() {
            return (None, None);
        }
        let evo_nats = raw
            .evo_total_nats
            .filter(|v| v.is_finite())
            .map(f64_to_clean_f32);

        if any_template_mismatch {
            if !has_evo || covered_msa_count == 0 {
                return (None, None);
            }
            return (evo_nats, None);
        }

        let all_sites_unmodeled_3d = has_3d && unmodeled_3d_count == mutations.len();
        let struct3d_nats = if all_sites_unmodeled_3d {
            None
        } else {
            raw.struct3d_total_nats.filter(|v| v.is_finite()).map(|v| {
                let n = f64_to_clean_f32(v);
                if any_cofactor_blind && n > 0.0 {
                    0.0
                } else {
                    n
                }
            })
        };
        (evo_nats, struct3d_nats)
    }

    /// Encodes this landscape into a canonical 64-byte-aligned, CRC32C-checksummed `PVVL01`
    /// binary wire frame (`INV-PVVL-WIRE-64B-1`).
    pub fn encode_pvvl01(&self, opts: PvvlEncodeOptions) -> Result<AlignedPvvepBuf, PvvlError> {
        let gnm_interleaved = self.gnm.to_interleaved_f32();
        let spec = PvvlEncodeSpec {
            fused: &self.fused,
            window_start_1: self.window_start_1,
            full_seq_len: self.full_seq_len,
            functional_lock_mask: Some(&self.functional_locks.per_residue_mask),
            gnm_dynamics: gnm_interleaved.as_deref(),
        };
        encode_pvvl01(&spec, opts)
    }

    /// Materializes the canonical JSON [`VepLandscapeResponseDto`], optionally including full
    /// `[L, 20]` calibrated physical-nat matrices (`include_matrices = true`).
    #[must_use]
    pub fn to_response_dto(&self, include_matrices: bool) -> VepLandscapeResponseDto {
        let wt_seq: String = self.wt_residues.iter().map(|r| r.to_char()).collect();
        let matrices = include_matrices.then(|| build_landscape_matrices_dto(&self.fused));
        VepLandscapeResponseDto {
            target_label: self.target_label.clone(),
            wt_seq,
            seq_len: self.wt_residues.len(),
            window_start_1: self.window_start_1,
            full_seq_len: self.full_seq_len,
            regime: self.regime,
            score_unit: VEP_SCORE_UNIT_CALIBRATED_NATS.to_owned(),
            sigma_fused_nats: f64_to_clean_f32(self.fused.sigma_fused_nats()),
            neff: clean_finite_f32(self.neff),
            msa_neff: self.msa_neff.map(clean_finite_f32),
            msa_neff_basis: self
                .msa_neff
                .map(|_| pvault_core::types::NeffBasisKind::RawSampleEkebergPool),
            msa_pool_rows: self.msa_pool_rows,
            cluster_neff: self.cluster_neff.map(clean_finite_f32),
            cluster_neff_basis: self
                .cluster_neff
                .map(|_| pvault_core::types::NeffBasisKind::HorvitzThompsonCluster),
            msa_source: self.msa_source,
            vep_model_label: self.vep_model_label.clone(),
            functional_lock_mask: self.functional_locks.per_residue_mask.clone(),
            functional_locks: self.functional_locks.locked_sites.clone(),
            top_stabilizing: self.top_stabilizing.clone(),
            top_couplings: self.top_couplings.clone(),
            gnm: self.gnm.has_gnm.then(|| self.gnm.clone()),
            matrices,
        }
    }
}

// =============================================================================
// Functional Site Lock Extraction SSOT
// =============================================================================

/// Single-source-of-truth boolean mask of catalytic active-site and experimental holo
/// cofactor/metal contact positions (`CATALYTIC_ACTIVE_SITE | COFACTOR_METAL_CONTACT`) shared
/// between `VepLandscapeDriver` (`optimize_construct`) and `evaluate_construct` windowed DMS
/// (`INV-4`, unifying e.g. `KRAS` P-loop `10..=18` lock boundaries across both tools).
#[must_use]
pub(crate) fn extract_active_site_and_cofactor_lock_mask(
    ref_residues: &[Residue],
    p3d_opt: Option<&PrecomputedCluster3d>,
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    include_cofactor_metal: bool,
) -> Vec<bool> {
    let l = ref_residues.len();
    if l == 0 {
        return Vec::new();
    }
    let mut mask = vec![0u8; l];
    let mut disulfide_partner_pos1: Vec<Option<u16>> = vec![None; l];
    if let Some(p3d) = p3d_opt {
        let proj = if p3d.active_3d_residues() == ref_residues && p3d.atoms0.len() == l {
            AtomConstructProjection::from_offset(l, l, 0, 0, l)
        } else {
            AtomConstructProjection::build(p3d, ref_residues)
        };
        stamp_disulfide_locks(p3d, &proj, &mut mask, &mut disulfide_partner_pos1);
        if include_cofactor_metal {
            stamp_cofactor_metal_locks(p3d, p3d_reader, &proj, &mut mask);
        }
    }
    stamp_prosite_catalytic_locks(ref_residues, &disulfide_partner_pos1, &mut mask);
    let active_or_cof = FunctionalLockBits::CATALYTIC_ACTIVE_SITE.bits()
        | FunctionalLockBits::COFACTOR_METAL_CONTACT.bits();
    mask.into_iter().map(|b| (b & active_or_cof) != 0).collect()
}

/// Fast per-residue [`FunctionalLockBits`] extractor used on the `pvault audit` hot path
/// (`INV-VEP-HOTPATH-AUDIT-5`) and shared 1:1 with [`extract_functional_site_locks`].
#[must_use]
pub(crate) fn extract_functional_lock_mask_fast(
    ref_residues: &[Residue],
    p3d_opt: Option<&PrecomputedCluster3d>,
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    tax_reader: Option<&TaxPvtaxView>,
    cached_oligomer_mask: Option<&[bool]>,
) -> Vec<u8> {
    let l = ref_residues.len();
    if l == 0 {
        return Vec::new();
    }
    let mut mask = vec![0u8; l];
    let mut disulfide_partner_pos1: Vec<Option<u16>> = vec![None; l];
    if let Some(p3d) = p3d_opt {
        let proj = if p3d.active_3d_residues() == ref_residues && p3d.atoms0.len() == l {
            AtomConstructProjection::from_offset(l, l, 0, 0, l)
        } else {
            AtomConstructProjection::build(p3d, ref_residues)
        };
        stamp_disulfide_locks(p3d, &proj, &mut mask, &mut disulfide_partner_pos1);
        stamp_cofactor_metal_locks(p3d, p3d_reader, &proj, &mut mask);
        if let Some(cached) = cached_oligomer_mask {
            project_atom_bool_mask_to_lock(
                cached,
                &proj,
                FunctionalLockBits::OLIGOMER_INTERFACE.bits(),
                &mut mask,
            );
        } else {
            stamp_oligomer_interface_locks(p3d, p3d_reader, tax_reader, &proj, &mut mask);
        }
    }
    stamp_prosite_catalytic_locks(ref_residues, &disulfide_partner_pos1, &mut mask);
    mask
}

/// Extracts structured [`FunctionalSiteLocks`] combining PROSITE catalytic active sites (with
/// `INV-W11-PRECURSOR-MW-AND-ACTIVE-SITE-9` structural-disulfide-outside-motif guard), vetted
/// `PV3DCOF2` metal/heme/Fe-S + biological cofactor contacts (excluding organic inhibitors/buffers
/// per `INV-CORE-METAL-INHIBITOR-ISO-4`), native intrachain 3D disulfides, and `PV3DASM2`/inline
/// multimer oligomeric interface residues (`INV-PVVEP05-LANDSCAPE-API-1`).
#[must_use]
pub fn extract_functional_site_locks(
    ref_residues: &[Residue],
    p3d_opt: Option<&PrecomputedCluster3d>,
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    tax_reader: Option<&TaxPvtaxView>,
) -> FunctionalSiteLocks {
    extract_functional_site_locks_with_oligomer(ref_residues, p3d_opt, p3d_reader, tax_reader, None)
}

fn build_functional_locks_from_mask(
    ref_residues: &[Residue],
    mask: Vec<u8>,
) -> FunctionalSiteLocks {
    let mut locked_sites = Vec::new();
    for (i, &bits) in mask.iter().enumerate() {
        if bits == 0 {
            continue;
        }
        let Ok(pos_1based) = u16::try_from(i.saturating_add(1)) else {
            break;
        };
        let wt_aa = ref_residues.get(i).copied().map_or('X', Residue::to_char);
        let clean = bits & FunctionalLockBits::KNOWN_MASK;
        push_rle_functional_lock_site(
            &mut locked_sites,
            pos_1based,
            wt_aa,
            clean,
            FunctionalLockReason::reasons_from_mask(clean),
        );
    }
    FunctionalSiteLocks {
        per_residue_mask: mask,
        locked_sites,
    }
}

pub(crate) fn extract_functional_site_locks_with_oligomer(
    ref_residues: &[Residue],
    p3d_opt: Option<&PrecomputedCluster3d>,
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    tax_reader: Option<&TaxPvtaxView>,
    cached_oligomer_mask: Option<&[bool]>,
) -> FunctionalSiteLocks {
    let mask = extract_functional_lock_mask_fast(
        ref_residues,
        p3d_opt,
        p3d_reader,
        tax_reader,
        cached_oligomer_mask,
    );
    build_functional_locks_from_mask(ref_residues, mask)
}

/// Extracts full-protein [`FunctionalSiteLocks`] unified with `evaluate_construct`'s single-source
/// same-accession / cluster-sibling experimental holo cofactor authority
/// (`AuditSvc::resolve_validated_chain_holo_cofactors`; `INV-W2B-HOLO-SSOT-5`).
///
/// Returns `(full_locks, cluster_holo_pocket_mask_full, holo_lock_source)` in full-protein
/// coordinates (`0..ref_residues.len()`), ready for `[ws..we]` window projection.
fn extract_functional_site_locks_with_cluster_holo<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    ref_residues: &[Residue],
    p3d_opt: Option<&PrecomputedCluster3d>,
    cached_oligomer_mask: Option<&[bool]>,
) -> (
    FunctionalSiteLocks,
    Option<Vec<bool>>,
    HoloCofactorLockSource,
) {
    let cof_bit = FunctionalLockBits::COFACTOR_METAL_CONTACT.bits();
    let mut mask = extract_functional_lock_mask_fast(
        ref_residues,
        p3d_opt,
        ctx.p3d_reader.as_deref(),
        ctx.tax_reader.as_deref(),
        cached_oligomer_mask,
    );
    let primary_is_exp = p3d_opt.is_some_and(|p| {
        p.resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental)
    });
    let had_primary_exp_cofactor = primary_is_exp && mask.iter().any(|&b| (b & cof_bit) != 0);

    let mut cluster_holo_pocket: Option<Vec<bool>> = None;
    let mut added_cluster_holo = false;
    if let (Some(service), Some(p3d)) = (ctx.service, p3d_opt) {
        let has_sp = pvault_core::biophysics::has_construct_signal_peptide(
            PolypeptideSlice::full_length(ref_residues),
            pvault_core::biophysics::SignalPeptideOverride::Predicted,
        );
        let redox_ctx =
            crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(
                has_sp,
            );
        let holo = crate::AuditSvc(service).resolve_validated_chain_holo_cofactors(
            ref_residues,
            Some(p3d),
            redox_ctx,
        );
        let pocket = holo.cofactor_pocket_mask.as_bool_slice();
        let mut any_pocket = false;
        for (slot, &locked) in mask.iter_mut().zip(pocket.iter()) {
            if locked {
                any_pocket = true;
                if (*slot & cof_bit) == 0 {
                    added_cluster_holo = true;
                }
                *slot |= cof_bit;
            }
        }
        if any_pocket {
            cluster_holo_pocket = Some(pocket.to_vec());
        }
    }

    let holo_lock_source = if had_primary_exp_cofactor {
        HoloCofactorLockSource::PrimaryExperimentalTemplate
    } else if added_cluster_holo || cluster_holo_pocket.is_some() {
        HoloCofactorLockSource::ClusterSiblingExperimentalPdbs
    } else {
        HoloCofactorLockSource::None
    };
    let full_locks = build_functional_locks_from_mask(ref_residues, mask);
    (full_locks, cluster_holo_pocket, holo_lock_source)
}

fn stamp_disulfide_locks(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    mask: &mut [u8],
    partner_pos1: &mut [Option<u16>],
) {
    let active_3d = p3d.active_3d_residues();
    if p3d.atoms0.is_empty() || active_3d.len() < p3d.atoms0.len() {
        return;
    }
    let chi_frame = Domain3dModality::trusted_chi_frame_for_template(p3d);
    let pairs = solve_native_template_disulfide_pairs_with_authoritative(
        &p3d.atoms0,
        &active_3d[..p3d.atoms0.len()],
        &p3d.resolved_3d.ensemble.state0.gap_runs,
        chi_frame,
        &p3d.resolved_3d.disulfide_pairs,
    );
    let bit = FunctionalLockBits::INTRACHAIN_DISULFIDE.bits();
    for (idx_a, idx_b) in pairs {
        let Some(p_a) = proj
            .atom_to_construct
            .get(idx_a)
            .copied()
            .flatten()
            .map(pvault_core::types::Pos0::as_usize)
        else {
            continue;
        };
        let Some(p_b) = proj
            .atom_to_construct
            .get(idx_b)
            .copied()
            .flatten()
            .map(pvault_core::types::Pos0::as_usize)
        else {
            continue;
        };
        if p_a < mask.len() && p_b < mask.len() {
            mask[p_a] |= bit;
            mask[p_b] |= bit;
            partner_pos1[p_a] = u16::try_from(p_b.saturating_add(1)).ok();
            partner_pos1[p_b] = u16::try_from(p_a.saturating_add(1)).ok();
        }
    }
}

/// Returns `true` iff `motif` is a degenerate bare 4–5 aa non-PROSITE catalytic regex
/// (`serine_hydrolase_gxsxg` `G-x-S-x-G` or `dexh_box` `D-E-x-H`) that must NOT auto-lock
/// arbitrary residues as `CatalyticActiveSite` without 3D corroboration (`INV-B3`).
#[inline]
fn is_uncorroborated_short_catalytic_regex(
    motif: &pvault_query::prosite::MatchedCatalogMotifDto,
) -> bool {
    matches!(motif.id.as_str(), "serine_hydrolase_gxsxg" | "dexh_box")
        && motif.secondary_id.is_none()
}

fn stamp_prosite_catalytic_locks(
    ref_residues: &[Residue],
    disulfide_partner_pos1: &[Option<u16>],
    mask: &mut [u8],
) {
    let motifs = pvault_query::prosite::scan_sequence_motifs(
        PolypeptideSlice::cropped(ref_residues),
        None,
        false,
    );
    let bit = FunctionalLockBits::CATALYTIC_ACTIVE_SITE.bits();
    let ss_bit = FunctionalLockBits::INTRACHAIN_DISULFIDE.bits();
    let cof_bit = FunctionalLockBits::COFACTOR_METAL_CONTACT.bits();
    for motif in &motifs {
        if !is_catalytic_or_prosite_active_site_motif(motif) {
            continue;
        }
        let needs_3d_corroboration = is_uncorroborated_short_catalytic_regex(motif);
        for &sp in &motif.spans {
            let s1 = sp.start_1based();
            let e1 = sp.end_1based();
            let s0 = usize::from(s1.saturating_sub(1));
            let e0 = usize::from(e1).min(mask.len());
            if needs_3d_corroboration && !mask[s0..e0].iter().any(|&b| (b & cof_bit) != 0) {
                continue;
            }
            for (pos0, slot) in mask.iter_mut().enumerate().take(e0).skip(s0) {
                let is_structural_disulfide_outside_motif = (*slot & ss_bit) != 0
                    && disulfide_partner_pos1
                        .get(pos0)
                        .copied()
                        .flatten()
                        .is_some_and(|partner| partner < s1 || partner > e1);
                if !is_structural_disulfide_outside_motif {
                    *slot |= bit;
                }
            }
        }
    }
}

fn stamp_cofactor_metal_locks(
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    proj: &AtomConstructProjection,
    mask: &mut [u8],
) {
    let bit = FunctionalLockBits::COFACTOR_METAL_CONTACT.bits();
    let mut atom_contacts: Vec<u16> = Vec::new();
    let mut used_cof2 = false;

    if let Some((_, metal_atoms)) = extract_direct_metal_cof2_atom_contacts(p3d_reader, p3d) {
        used_cof2 = true;
        atom_contacts.extend(metal_atoms.as_ref().iter_all());
    }
    let entries = rebased_chain_ligand_entries(p3d_reader, p3d);
    if !entries.is_empty() {
        used_cof2 = true;
        for entry in entries {
            if entry.code.is_coordinating_metal_or_cluster() {
                continue;
            }
            let is_bio_cofactor = matches!(
                entry.code.classify_cofactor(),
                Some(
                    CofactorClass::ProstheticMetalOrRedox
                        | CofactorClass::FoldingEssentialLigand
                        | CofactorClass::ReversibleCatalyticSubstrate
                )
            );
            if !is_bio_cofactor {
                continue;
            }
            let dist_ok = entry.chemistry.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN
                || entry.chemistry.min_dist_tenth_a <= MAX_COFACTOR_LOCK_DIST_TENTH_A;
            if dist_ok {
                atom_contacts.extend_from_slice(entry.contact_positions.as_ref());
            }
        }
    }

    if !used_cof2 {
        let has_bio = p3d.resolved_3d.bound_cofactors.iter().any(|c| {
            matches!(
                c.classify_cofactor(),
                Some(
                    CofactorClass::ProstheticMetalOrRedox
                        | CofactorClass::FoldingEssentialLigand
                        | CofactorClass::ReversibleCatalyticSubstrate
                )
            )
        });
        if has_bio {
            atom_contacts.extend_from_slice(&p3d.resolved_3d.cofactor_contact_positions);
        }
    }

    for atom_idx in atom_contacts {
        if let Some(pos0) = proj
            .atom_to_construct
            .get(usize::from(atom_idx))
            .copied()
            .flatten()
            .map(pvault_core::types::Pos0::as_usize)
            && pos0 < mask.len()
        {
            mask[pos0] |= bit;
        }
    }
}

fn stamp_oligomer_interface_locks(
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    tax_reader: Option<&TaxPvtaxView>,
    proj: &AtomConstructProjection,
    mask: &mut [u8],
) {
    let bit = FunctionalLockBits::OLIGOMER_INTERFACE.bits();
    if let Some(inline_mask) = p3d
        .inline_oligomer_context()
        .and_then(|c| c.interface_mask.as_deref())
    {
        project_atom_bool_mask_to_lock(inline_mask, proj, bit, mask);
        return;
    }
    if let (Some(reader), Some(cid)) = (p3d_reader, p3d.p3d_chain_id())
        && let Some(iface) = compute_pv3dasm2_oligomer_interface_mask_with_filter(
            reader,
            cid,
            &p3d.atoms0,
            AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
            tax_reader,
        )
    {
        project_atom_bool_mask_to_lock(&iface, proj, bit, mask);
    }
}

fn project_atom_bool_mask_to_lock(
    atom_flags: &[bool],
    proj: &AtomConstructProjection,
    bit: u8,
    mask: &mut [u8],
) {
    for (atom_idx, &flagged) in atom_flags.iter().enumerate() {
        if flagged
            && let Some(pos0) = proj
                .atom_to_construct
                .get(atom_idx)
                .copied()
                .flatten()
                .map(pvault_core::types::Pos0::as_usize)
            && pos0 < mask.len()
        {
            mask[pos0] |= bit;
        }
    }
}

// =============================================================================
// Shared Highlight Extraction (Stabilizing Singles + Hopfield-Inclusive Pairs)
// =============================================================================

#[inline]
fn clean_finite_f32(v: f32) -> f32 {
    if v.is_finite() {
        clean_zero_f32(v)
    } else {
        0.0
    }
}

#[inline]
fn f64_to_clean_f32(v: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "finite VEP log-odds energies in nats/bits fit in f32 without overflow"
    )]
    let out = v as f32;
    clean_finite_f32(out)
}

#[inline]
fn aa_char(aa: u8) -> char {
    Residue::from_u8(aa).map_or('X', Residue::to_char)
}

#[inline]
fn is_site_highlight_eligible(
    landscape: &PvvepProteinLandscape,
    lock_mask: &[u8],
    i: usize,
) -> bool {
    if i >= landscape.wt_aa.len() || usize::from(landscape.wt_aa[i]) >= NUM_AA_CHANNELS {
        return false;
    }
    if lock_mask.get(i).copied().unwrap_or(0) != 0 {
        return false;
    }
    if !landscape.can_score_site(i) {
        return false;
    }
    if landscape.is_site_cofactor_blind(i)
        && !(landscape.has_evo() && landscape.is_site_covered_by_msa(i))
    {
        return false;
    }
    true
}

#[inline]
fn single_site_tower_de_nats(
    cond_raw: &[[f32; NUM_AA_CHANNELS]],
    potts_temp: f32,
    i: usize,
    wt: usize,
    alt: usize,
) -> Option<f64> {
    let row = cond_raw.get(i)?;
    let v_wt = f64::from(row[wt]);
    let v_alt = f64::from(row[alt]);
    if !v_wt.is_finite() || !v_alt.is_finite() {
        return None;
    }
    let inv_t = 1.0_f64 / sanitize_potts_temp(potts_temp);
    let de = (v_alt - v_wt) * inv_t;
    de.is_finite().then_some(de)
}

/// Evaluates calibrated physical-nat `(fused_de, struct3d_de, evo_de)` for single mutation
/// `(i, alt)` respecting `INV-V82-POE-FUSION-1` physical coverage weight gating (`c_3d[i] > 0.0`,
/// `m_evo[i] > 0.0`), template-mismatch, and cofactor-blind safety guards.
fn eval_guarded_single_nats(
    landscape: &PvvepProteinLandscape,
    i: usize,
    alt: usize,
) -> Option<(f64, Option<f64>, Option<f64>)> {
    let wt = usize::from(landscape.wt_aa[i]);
    let fused = &landscape.fused;
    let c3d_pos = fused
        .c_3d
        .get(i)
        .copied()
        .is_some_and(|w| w.is_finite() && w > 0.0);
    let m_evo_pos = fused
        .m_evo
        .get(i)
        .copied()
        .is_some_and(|w| w.is_finite() && w > 0.0);
    let s3d_de = (landscape.has_3d()
        && landscape.is_site_covered_by_3d(i)
        && c3d_pos
        && !landscape.is_site_template_mismatch(i))
    .then(|| {
        fused
            .struct3d_cond_raw
            .as_deref()
            .and_then(|raw| single_site_tower_de_nats(raw, fused.s3d_potts_temp, i, wt, alt))
    })
    .flatten();
    let evo_de = (landscape.has_evo() && landscape.is_site_covered_by_msa(i) && m_evo_pos)
        .then(|| {
            fused
                .evo_cond_raw
                .as_deref()
                .and_then(|raw| single_site_tower_de_nats(raw, fused.evo_potts_temp, i, wt, alt))
        })
        .flatten();

    if landscape.is_site_template_mismatch(i) {
        let evo = evo_de?;
        return Some((evo, None, Some(evo)));
    }
    let raw_fused = fused.fused_single_de_nats[i][alt];
    if !raw_fused.is_finite() {
        return None;
    }
    let mut eff = raw_fused;
    let mut s3d_out = s3d_de;
    if landscape.is_site_cofactor_blind(i) {
        if let Some(s3) = s3d_out.as_mut()
            && *s3 > 0.0
        {
            *s3 = 0.0;
        }
        if let Some(evo) = evo_de {
            eff = eff.min(evo);
        } else {
            eff = eff.min(0.0);
        }
    }
    Some((eff, s3d_out, evo_de))
}

#[derive(Clone)]
struct RawStabilizingPick {
    pos0: usize,
    wt_aa: u8,
    mut_aa: u8,
    fused_nats: f64,
    struct3d_nats: Option<f64>,
    evo_nats: Option<f64>,
}

fn collect_top_stabilizing_raw(
    landscape: &PvvepProteinLandscape,
    lock_mask: &[u8],
    max_k: usize,
) -> Vec<RawStabilizingPick> {
    if max_k == 0 {
        return Vec::new();
    }
    let l = landscape.seq_len();
    let mut picks: Vec<RawStabilizingPick> = Vec::new();
    for i in 0..l {
        if !is_site_highlight_eligible(landscape, lock_mask, i) {
            continue;
        }
        let wt = usize::from(landscape.wt_aa[i]);
        for alt in 0..NUM_AA_CHANNELS {
            if alt == wt {
                continue;
            }
            let Some((fused_nats, struct3d_nats, evo_nats)) =
                eval_guarded_single_nats(landscape, i, alt)
            else {
                continue;
            };
            if fused_nats <= 0.0 {
                continue;
            }
            #[expect(clippy::cast_possible_truncation, reason = "alt is strictly in 0..20")]
            let mut_aa = alt as u8;
            picks.push(RawStabilizingPick {
                pos0: i,
                wt_aa: landscape.wt_aa[i],
                mut_aa,
                fused_nats,
                struct3d_nats,
                evo_nats,
            });
        }
    }
    picks.sort_by(|a, b| {
        b.fused_nats
            .total_cmp(&a.fused_nats)
            .then_with(|| a.pos0.cmp(&b.pos0))
            .then_with(|| a.mut_aa.cmp(&b.mut_aa))
    });
    picks.truncate(max_k);
    picks
}

#[derive(Clone)]
struct RawCompensatoryPair {
    pos_i0: usize,
    pos_j0: usize,
    wt_i: u8,
    wt_j: u8,
    mut_i: u8,
    mut_j: u8,
    epistatic_nats: f64,
    total_nats: f64,
    j_frob_norm: f32,
}

/// Scans a single tower's CSR edges in flat zero-allocation register arithmetic to collect
/// `(pos_i, pos_j, edge_frob_norm)` without materializing `[f32; 400]` matrices
/// (`INV-VEP-HOTPATH-AUDIT-5`).
fn collect_tower_edge_norms(
    tower: &pvault_core::biophysics::pvvep::Pvvep07TowerOutput,
    site_weights: &[f32],
    potts_temp: f32,
    eligible: &[bool],
    out: &mut Vec<(u16, u16, f32)>,
) {
    let l = tower.seq_len;
    let k = tower.k_neighbors;
    let inv_t = 1.0_f64 / sanitize_potts_temp(potts_temp);
    for i in 0..l {
        if !eligible[i] {
            continue;
        }
        let wi = site_weights.get(i).copied().unwrap_or(0.0);
        if !wi.is_finite() || wi <= 0.0 {
            continue;
        }
        let swi = f64::from(wi).sqrt();
        let row_e = i * k;
        for s in 0..k {
            let g_e = row_e + s;
            if !tower.graph.edge_mask[g_e] {
                continue;
            }
            let j = tower.graph.nbr_idx[g_e] as usize;
            if j <= i || j >= l || !eligible[j] {
                continue;
            }
            let wj = site_weights.get(j).copied().unwrap_or(0.0);
            if !wj.is_finite() || wj <= 0.0 {
                continue;
            }
            let scale = swi * f64::from(wj).sqrt() * inv_t;
            let base = g_e * 400;
            let Some(src) = tower.j_ij.get(base..base + 400) else {
                continue;
            };
            let mut sq = 0.0_f32;
            for &jv in src {
                sq = jv.mul_add(jv, sq);
            }
            if sq.is_finite() && sq > 0.0 {
                let frob = f64_to_clean_f32(f64::from(sq).sqrt() * scale);
                if frob > 0.0 {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "i < j < MAX_VEP_SEQ_LEN (2048) fit in u16"
                    )]
                    out.push((i as u16, j as u16, frob));
                }
            }
        }
    }
}

fn materialize_fused_edge_mat(fused: &Pvvep08FusedOutput, i: usize, j: usize) -> ([f32; 400], f32) {
    let mut mat = [0.0_f32; 400];
    let mut add_tower =
        |tower: &pvault_core::biophysics::pvvep::Pvvep07TowerOutput, weights: &[f32], temp: f32| {
            let wi = weights.get(i).copied().unwrap_or(0.0);
            let wj = weights.get(j).copied().unwrap_or(0.0);
            if !wi.is_finite() || !wj.is_finite() || wi <= 0.0 || wj <= 0.0 {
                return;
            }
            let scale = (f64::from(wi) * f64::from(wj)).sqrt() / sanitize_potts_temp(temp);
            let k = tower.k_neighbors;
            let row_e = i * k;
            for s in 0..k {
                let g_e = row_e + s;
                if tower.graph.edge_mask[g_e] && (tower.graph.nbr_idx[g_e] as usize) == j {
                    let base = g_e * 400;
                    if let Some(src) = tower.j_ij.get(base..base + 400) {
                        for (d, &jv) in mat.iter_mut().zip(src) {
                            if jv.is_finite() {
                                *d = f64_to_clean_f32(f64::from(*d) + scale * f64::from(jv));
                            }
                        }
                    }
                    break;
                }
            }
        };
    if let Some(s3d) = &fused.struct3d {
        add_tower(s3d, &fused.alpha_3d, fused.s3d_potts_temp);
    }
    if let Some(evo) = &fused.evo {
        add_tower(evo, &fused.beta_evo, fused.evo_potts_temp);
    }
    let mut sq = 0.0_f64;
    for &v in &mat {
        let vf = f64::from(v);
        sq = vf.mul_add(vf, sq);
    }
    (mat, f64_to_clean_f32(sq.sqrt()))
}

/// Evaluates the exact pairwise Hopfield cross-term
/// `(gamma_m / T_evo) * sqrt(beta_i * beta_j) * dW_{i,m}(a) * dW_{j,m}(b)`
/// precomputed for site pair `(i, j)`.
struct PairHopfieldScratch {
    rank: usize,
    scale_gamma: Vec<f64>,
    dw_i: Vec<f64>,
    dw_j: Vec<f64>,
}

impl PairHopfieldScratch {
    fn for_edge(fused: &Pvvep08FusedOutput, wt_aa: &[u8], i: usize, j: usize) -> Option<Self> {
        let evo = fused.evo.as_ref()?;
        let hop = evo.hopfield.as_ref()?;
        if hop.rank == 0 {
            return None;
        }
        let bi = fused.beta_evo.get(i).copied().unwrap_or(0.0);
        let bj = fused.beta_evo.get(j).copied().unwrap_or(0.0);
        if !bi.is_finite() || !bj.is_finite() || bi <= 0.0 || bj <= 0.0 {
            return None;
        }
        let rank = hop.rank;
        let coeff =
            (f64::from(bi) * f64::from(bj)).sqrt() / sanitize_potts_temp(fused.evo_potts_temp);
        let mut scale_gamma = Vec::with_capacity(rank);
        for &g in &hop.gamma_eff[..rank] {
            scale_gamma.push(if g.is_finite() {
                coeff * f64::from(g)
            } else {
                0.0
            });
        }
        let wt_i = usize::from(wt_aa[i]);
        let wt_j = usize::from(wt_aa[j]);
        let mut dw_i = vec![0.0_f64; NUM_AA_CHANNELS * rank];
        let mut dw_j = vec![0.0_f64; NUM_AA_CHANNELS * rank];
        let base_i = i * NUM_AA_CHANNELS * rank;
        let base_j = j * NUM_AA_CHANNELS * rank;
        for a in 0..NUM_AA_CHANNELS {
            for m in 0..rank {
                let wi_a = f64::from(hop.w[base_i + a * rank + m]);
                let wi_wt = f64::from(hop.w[base_i + wt_i * rank + m]);
                let wj_a = f64::from(hop.w[base_j + a * rank + m]);
                let wj_wt = f64::from(hop.w[base_j + wt_j * rank + m]);
                dw_i[a * rank + m] = if wi_a.is_finite() && wi_wt.is_finite() {
                    wi_a - wi_wt
                } else {
                    0.0
                };
                dw_j[a * rank + m] = if wj_a.is_finite() && wj_wt.is_finite() {
                    wj_a - wj_wt
                } else {
                    0.0
                };
            }
        }
        Some(Self {
            rank,
            scale_gamma,
            dw_i,
            dw_j,
        })
    }

    #[inline]
    fn cross_term(&self, a: usize, b: usize) -> f64 {
        let row_i = &self.dw_i[a * self.rank..(a + 1) * self.rank];
        let row_j = &self.dw_j[b * self.rank..(b + 1) * self.rank];
        let mut acc = 0.0_f64;
        for m in 0..self.rank {
            acc = (self.scale_gamma[m] * row_i[m]).mul_add(row_j[m], acc);
        }
        acc
    }
}

/// Minimum calibrated double-mutant fitness in physical nats (`-LN_2 ≈ -0.6931` nats, matching
/// [`pvault_core::epistasis::MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS`]) required for a
/// positively epistatic mutant pair to be surfaced as compensatory (`RCA-9a`).
const COMPENSATORY_PAIR_MIN_TOTAL_NATS: f64 = -core::f64::consts::LN_2;

fn best_compensatory_pair_for_edge(
    landscape: &PvvepProteinLandscape,
    i: usize,
    j: usize,
    frob_norm: f32,
    mat: &[f32; 400],
) -> Option<RawCompensatoryPair> {
    let wt_i = usize::from(landscape.wt_aa[i]);
    let wt_j = usize::from(landscape.wt_aa[j]);
    let add_i = &landscape.fused.fused_single_de_nats[i];
    let add_j = &landscape.fused.fused_single_de_nats[j];
    let hop = PairHopfieldScratch::for_edge(&landscape.fused, &landscape.wt_aa, i, j);
    let j_wt_wt = f64::from(mat[wt_i * NUM_AA_CHANNELS + wt_j]);
    let mut best: Option<RawCompensatoryPair> = None;

    for a in 0..NUM_AA_CHANNELS {
        if a == wt_i {
            continue;
        }
        let ai = add_i[a];
        if !ai.is_finite() {
            continue;
        }
        let j_a_wt = f64::from(mat[a * NUM_AA_CHANNELS + wt_j]);
        for b in 0..NUM_AA_CHANNELS {
            if b == wt_j {
                continue;
            }
            let bj = add_j[b];
            if !bj.is_finite() {
                continue;
            }
            let j_ab = f64::from(mat[a * NUM_AA_CHANNELS + b]);
            let j_wt_b = f64::from(mat[wt_i * NUM_AA_CHANNELS + b]);
            let epi_j = (j_ab - j_a_wt) - (j_wt_b - j_wt_wt);
            let epi_hop = hop.as_ref().map_or(0.0, |h| h.cross_term(a, b));
            let epi = epi_j + epi_hop;
            if !epi.is_finite() || epi <= 0.0 {
                continue;
            }
            let total = ai + bj + epi;
            if !total.is_finite() || total < COMPENSATORY_PAIR_MIN_TOTAL_NATS {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a and b are strictly in 0..20"
            )]
            let cand = RawCompensatoryPair {
                pos_i0: i,
                pos_j0: j,
                wt_i: landscape.wt_aa[i],
                wt_j: landscape.wt_aa[j],
                mut_i: a as u8,
                mut_j: b as u8,
                epistatic_nats: epi,
                total_nats: total,
                j_frob_norm: frob_norm,
            };
            let is_better = best.as_ref().is_none_or(|cur| {
                cand.epistatic_nats
                    .total_cmp(&cur.epistatic_nats)
                    .then_with(|| cand.total_nats.total_cmp(&cur.total_nats))
                    .then_with(|| cur.mut_i.cmp(&cand.mut_i))
                    .then_with(|| cur.mut_j.cmp(&cand.mut_j))
                    .is_gt()
            });
            if is_better {
                best = Some(cand);
            }
        }
    }
    best
}

fn collect_top_compensatory_raw(
    landscape: &PvvepProteinLandscape,
    lock_mask: &[u8],
    max_pairs: usize,
    edge_scan_limit: usize,
) -> Vec<RawCompensatoryPair> {
    if max_pairs == 0 || edge_scan_limit == 0 {
        return Vec::new();
    }
    let l = landscape.seq_len();
    let eligible: Vec<bool> = (0..l)
        .map(|i| {
            is_site_highlight_eligible(landscape, lock_mask, i)
                && !landscape.is_site_template_mismatch(i)
                && !landscape.is_site_cofactor_blind(i)
        })
        .collect();
    let mut raw_norms: Vec<(u16, u16, f32)> = Vec::new();
    if let Some(s3d) = &landscape.fused.struct3d {
        collect_tower_edge_norms(
            s3d,
            &landscape.fused.alpha_3d,
            landscape.fused.s3d_potts_temp,
            &eligible,
            &mut raw_norms,
        );
    }
    if let Some(evo) = &landscape.fused.evo {
        collect_tower_edge_norms(
            evo,
            &landscape.fused.beta_evo,
            landscape.fused.evo_potts_temp,
            &eligible,
            &mut raw_norms,
        );
    }
    if raw_norms.is_empty() {
        return Vec::new();
    }
    raw_norms.sort_unstable_by_key(|&(i, j, _)| (i, j));
    let mut merged: Vec<(u16, u16, f32)> = Vec::with_capacity(raw_norms.len());
    for (i, j, norm) in raw_norms {
        if let Some(last) = merged.last_mut()
            && last.0 == i
            && last.1 == j
        {
            last.2 += norm;
        } else {
            merged.push((i, j, norm));
        }
    }
    let shortlist = edge_scan_limit.saturating_mul(2).min(merged.len());
    merged.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    merged.truncate(shortlist);

    let mut ranked_edges: Vec<(usize, usize, f32, [f32; 400])> = Vec::with_capacity(merged.len());
    for (i16, j16, _) in merged {
        let i = usize::from(i16);
        let j = usize::from(j16);
        let (mat, frob) = materialize_fused_edge_mat(&landscape.fused, i, j);
        if frob > 0.0 {
            ranked_edges.push((i, j, frob, mat));
        }
    }
    ranked_edges.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    ranked_edges.truncate(edge_scan_limit);

    let mut pairs: Vec<RawCompensatoryPair> = Vec::with_capacity(ranked_edges.len());
    for (i, j, frob, mat) in ranked_edges {
        if let Some(best) = best_compensatory_pair_for_edge(landscape, i, j, frob, &mat) {
            pairs.push(best);
        }
    }
    pairs.sort_by(|a, b| {
        b.epistatic_nats
            .total_cmp(&a.epistatic_nats)
            .then_with(|| b.total_nats.total_cmp(&a.total_nats))
            .then_with(|| a.pos_i0.cmp(&b.pos_i0))
            .then_with(|| a.pos_j0.cmp(&b.pos_j0))
            .then_with(|| a.mut_i.cmp(&b.mut_i))
            .then_with(|| a.mut_j.cmp(&b.mut_j))
    });
    pairs.truncate(max_pairs);
    pairs
}

fn extract_landscape_highlights_nats(
    landscape: &PvvepProteinLandscape,
    lock_mask: &[u8],
    max_stabilizing: usize,
    max_pairs: usize,
    window_start_1: u32,
) -> (Vec<VepStabilizingMutationDto>, Vec<VepCompensatoryPairDto>) {
    let offset0 = usize::try_from(window_start_1.saturating_sub(1)).unwrap_or(0);
    let stab = collect_top_stabilizing_raw(landscape, lock_mask, max_stabilizing)
        .into_iter()
        .filter_map(|p| {
            let pos_1based =
                u16::try_from(offset0.saturating_add(p.pos0).saturating_add(1)).ok()?;
            let wt = aa_char(p.wt_aa);
            let mt = aa_char(p.mut_aa);
            Some(VepStabilizingMutationDto {
                pos_1based,
                wt_aa: wt.to_string(),
                mut_aa: mt.to_string(),
                mutation: format!("{wt}{pos_1based}{mt}"),
                fused_delta_e: f64_to_clean_f32(p.fused_nats),
                struct3d_delta_e: p.struct3d_nats.map(f64_to_clean_f32),
                evo_delta_e: p.evo_nats.map(f64_to_clean_f32),
            })
        })
        .collect();
    let pairs = collect_top_compensatory_raw(
        landscape,
        lock_mask,
        max_pairs,
        LANDSCAPE_HIGHLIGHT_EDGE_SCAN_LIMIT,
    )
    .into_iter()
    .filter_map(|p| {
        let pos_i = u16::try_from(offset0.saturating_add(p.pos_i0).saturating_add(1)).ok()?;
        let pos_j = u16::try_from(offset0.saturating_add(p.pos_j0).saturating_add(1)).ok()?;
        Some(VepCompensatoryPairDto {
            pos_i,
            pos_j,
            wt_i: aa_char(p.wt_i).to_string(),
            wt_j: aa_char(p.wt_j).to_string(),
            mut_i: aa_char(p.mut_i).to_string(),
            mut_j: aa_char(p.mut_j).to_string(),
            epistatic_delta_e: f64_to_clean_f32(p.epistatic_nats),
            total_delta_e: f64_to_clean_f32(p.total_nats),
            j_frob_norm: p.j_frob_norm,
        })
    })
    .collect();
    (stab, pairs)
}

fn build_landscape_matrices_dto(fused: &Pvvep08FusedOutput) -> VepLandscapeMatricesDto {
    let l = fused.seq_len;
    let mut fused_de = Vec::with_capacity(l * NUM_AA_CHANNELS);
    for row in &fused.fused_single_de_nats {
        for &v in row {
            fused_de.push(f64_to_clean_f32(v));
        }
    }
    let struct3d_de = fused.struct3d_cond_raw.as_deref().map(|raw| {
        flatten_pass1_tower_de(raw, &fused.cached_wt_aa, &fused.c_3d, fused.s3d_potts_temp)
    });
    let evo_de = fused.evo_cond_raw.as_deref().map(|raw| {
        flatten_pass1_tower_de(raw, &fused.cached_wt_aa, &fused.m_evo, fused.evo_potts_temp)
    });
    VepLandscapeMatricesDto {
        fused_delta_e: fused_de,
        struct3d_delta_e: struct3d_de,
        evo_delta_e: evo_de,
        alpha_3d: fused
            .alpha_3d
            .iter()
            .copied()
            .map(clean_finite_f32)
            .collect(),
        beta_evo: fused
            .beta_evo
            .iter()
            .copied()
            .map(clean_finite_f32)
            .collect(),
    }
}

fn flatten_pass1_tower_de(
    cond_raw: &[[f32; NUM_AA_CHANNELS]],
    wt_aa: &[u8],
    coverage: &[f32],
    potts_temp: f32,
) -> Vec<f32> {
    let l = cond_raw.len();
    let inv_t = 1.0_f64 / sanitize_potts_temp(potts_temp);
    let mut out = vec![0.0_f32; l * NUM_AA_CHANNELS];
    for i in 0..l {
        let cov = coverage.get(i).copied().unwrap_or(0.0);
        if !cov.is_finite() || cov <= 0.0 {
            continue;
        }
        let wt = usize::from(wt_aa.get(i).copied().unwrap_or(UNKNOWN_OR_GAP_AA_U8));
        if wt >= NUM_AA_CHANNELS {
            continue;
        }
        let wt_v = f64::from(cond_raw[i][wt]);
        if !wt_v.is_finite() {
            continue;
        }
        let row = &mut out[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
        for (a, dst) in row.iter_mut().enumerate() {
            if a == wt {
                *dst = 0.0;
            } else {
                *dst = f64_to_clean_f32((f64::from(cond_raw[i][a]) - wt_v) * inv_t);
            }
        }
    }
    out
}

// =============================================================================
// Target Resolution & Full-Backbone 3D Precomputation
// =============================================================================

struct ResolvedVepTarget {
    label: String,
    residues: Vec<Residue>,
    p3d: Option<Arc<PrecomputedCluster3d>>,
    primary_cluster_id: Option<ClusterId>,
    pinned_seq_id: Option<SeqId>,
}

fn load_precomputed_p3d_chain(
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    chain_id: P3dChainId,
) -> Option<PrecomputedCluster3d> {
    let chain = p3d_reader.load_chain(chain_id).ok()?;
    let atoms0 = chain
        .ensemble
        .state0
        .reconstruct_full(&chain.residues)
        .ok()?;
    let (bound_cofactors, cofactor_contact_positions) =
        filter_biological_cofactors(chain.bound_cofactors, chain.cofactor_contact_positions);
    let resolved_3d = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault {
            chain_id: chain.chain_id,
        },
        structure_source: Some(chain.source),
        license: Some(chain.license),
        chain_residues: chain.residues.clone(),
        ensemble: chain.ensemble,
        states_3di: Some(chain.states_3di),
        span: Some(chain.span),
        full_chain_len: Some(chain.full_chain_len),
        termini: chain.termini,
        ref_segments: chain.ref_segments,
        seqres_n_lead: chain.seqres_n_lead,
        seqres_c_tail: chain.seqres_c_tail,
        mean_plddt: chain.mean_plddt,
        mean_b_factor: chain.mean_b_factor,
        resolution_angstroms: chain
            .resolution
            .map(pvault_core::types::ExperimentalResolution::angstroms),
        primary_accession: Some(chain.accession),
        secondary_accession: chain.secondary_accession,
        bound_cofactors,
        cofactor_contact_positions,
        ligand_contacts: chain.ligand_contacts,
        disulfide_pairs: chain.disulfide_pairs,
        interchain_disulfide_positions: chain.interchain_disulfide_positions,
    };
    Some(PrecomputedCluster3d::new(
        chain.residues,
        resolved_3d,
        atoms0,
    ))
}

fn parse_single_sequence_or_fasta(raw: &str) -> anyhow::Result<(String, Vec<Residue>)> {
    let trimmed = trim_bom_and_whitespace(raw);
    if trimmed.is_empty() {
        anyhow::bail!("VEP target sequence is empty");
    }
    let (label, seq_lines): (String, String) = if trimmed.starts_with('>') {
        let mut lines = trimmed.lines();
        let header = lines
            .next()
            .unwrap_or(">target")
            .trim_start_matches('>')
            .split_whitespace()
            .next()
            .unwrap_or("target")
            .to_owned();
        let mut body = String::new();
        for line in lines {
            let l = line.trim();
            if l.starts_with('>') {
                anyhow::bail!(
                    "VEP landscape/batch target accepts a single polypeptide chain; received multi-record FASTA"
                );
            }
            body.push_str(l);
        }
        (header, body)
    } else {
        let body: String = trimmed
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        ("query".to_owned(), body)
    };
    if seq_lines.is_empty() {
        anyhow::bail!("VEP target sequence contains zero residues");
    }
    let mut residues = Vec::with_capacity(seq_lines.len());
    for (idx, ch) in seq_lines.chars().enumerate() {
        let upper = ch.to_ascii_uppercase();
        let Some(res) = Residue::from_ascii(upper as u8) else {
            anyhow::bail!(
                "Invalid amino-acid character '{}' at 1-based position {} in VEP target sequence",
                ch,
                idx + 1
            );
        };
        residues.push(res);
    }
    if residues.len() > usize::from(u16::MAX) {
        anyhow::bail!(
            "VEP target length {} exceeds maximum addressable u16 coordinate space ({})",
            residues.len(),
            u16::MAX
        );
    }
    Ok((label, residues))
}

/// Resolves the canonical experimental-PDB-preferred primary 3D template for a vault-backed
/// target via `evaluate_construct`'s single-source-of-truth [`AuditSvc::resolve_primary_3d_template_only`]
/// (`INV-3`, falling back to AFDB strictly when no qualifying experimental structure covers the
/// chain/domain, and honoring explicit PDB/AFDB header pins via `HeaderTemplatePin::classify`).
fn resolve_primary_p3d_template_for_vep_target<S: VaultStorage>(
    service: &VaultService<S>,
    header: &str,
    residues: &[Residue],
    cluster_id: Option<ClusterId>,
    pinned_seq_id: Option<SeqId>,
) -> Option<Arc<PrecomputedCluster3d>> {
    let exact_member_anchor = pinned_seq_id.map(|sid| {
        crate::search_seed::ExactMemberAnchor::in_primary(
            sid,
            crate::search_seed::ExactMemberMatchFrame::FullLengthVerbatim,
        )
    });
    crate::AuditSvc(service).resolve_primary_3d_template_only(
        &crate::surface_and_rescue::DualTrackTemplateResolveSpec {
            header,
            construct_slice: PolypeptideSlice::full_length(residues),
            sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
            leading_trim: pvault_query::service::colabfold::NeoNTermTrimProbe::None,
            target_cid: cluster_id,
            exact_member_anchor,
            structural_hits: &[],
            monomer_pref:
                pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
        },
    )
}

fn resolve_target_accession<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    raw_token: &str,
) -> anyhow::Result<ResolvedVepTarget> {
    let token = trim_bom_and_whitespace(raw_token);
    if token.is_empty() {
        anyhow::bail!("VEP target accession is empty");
    }
    if let Some(service) = ctx.service {
        let reader = service.reader();
        let meta = reader.metadata();
        let tenant_allows = |sid: SeqId| {
            service
                .universe_mask()
                .is_none_or(|u| u.contains(sid.get()))
        };
        let mut hit: Option<(SeqId, String)> = None;
        if let Some(sid) = meta.lookup_accession(token)
            && tenant_allows(sid)
        {
            let acc = meta.get_accession(sid).unwrap_or_else(|_| token.to_owned());
            hit = Some((sid, acc));
        }
        if hit.is_none()
            && let Some(lim) = std::num::NonZeroU32::new(16)
        {
            for (sid, acc) in meta.lookup_accession_stem_fast(token, lim) {
                if tenant_allows(sid) {
                    hit = Some((sid, acc));
                    break;
                }
            }
        }
        if let Some((sid, acc)) = hit {
            let residues = reader.decode_sequence(sid)?;
            let cluster_id = reader.index_view().cluster_id_for_seq(sid);
            let p3d = resolve_primary_p3d_template_for_vep_target(
                service,
                &acc,
                &residues,
                cluster_id,
                Some(sid),
            );
            return Ok(ResolvedVepTarget {
                label: acc,
                residues,
                p3d,
                primary_cluster_id: cluster_id,
                pinned_seq_id: Some(sid),
            });
        }
    }
    if let Some(p3d_reader) = ctx.p3d_reader.as_deref()
        && let Some(parent) = p3d_reader.resolve_canonical_parent_for_token(token)?
    {
        let p3d = load_precomputed_p3d_chain(p3d_reader, parent.chain_id).map(Arc::new);
        let (primary_cluster_id, pinned_seq_id) =
            resolve_target_cluster_for_sequence(ctx, &parent.residues);
        return Ok(ResolvedVepTarget {
            label: parent.accession,
            residues: parent.residues,
            p3d,
            primary_cluster_id,
            pinned_seq_id,
        });
    }
    anyhow::bail!("Could not resolve accession '{token}' in attached vault or .p3d structure store")
}

/// Resolves `(primary_cluster_id, pinned_seq_id)` for a sequence in the attached vault without
/// overwriting any caller-provided `.p3d`, staged, or inline 3D template
/// (`INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2`).
fn resolve_target_cluster_for_sequence<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    residues: &[Residue],
) -> (Option<ClusterId>, Option<SeqId>) {
    let Some(service) = ctx.service else {
        return (None, None);
    };
    if residues.is_empty() {
        return (None, None);
    }
    let reader = service.reader();
    if let (Some(p3d), Some(join_idx)) = (service.structure_vault(), service.p3d_join_bitmaps()) {
        let seq_hash = pvault_core::types::SeqHash64::compute(residues);
        for p3d_cid in p3d.resolve_join(pvault_storage::p3d::CrossTableJoinKey::BySeqHash(seq_hash))
        {
            if let Some(sid) = join_idx.chain_to_seq_id.seq_id_for_chain(p3d_cid)
                && service
                    .universe_mask()
                    .is_none_or(|m| m.contains(sid.get()))
                && let Some(cid) = reader.index_view().cluster_id_for_seq(sid)
            {
                return (Some(cid), Some(sid));
            }
        }
    }
    let search_slice = if residues.len() > MAX_VEP_SEQ_LEN {
        &residues[..MAX_VEP_SEQ_LEN]
    } else {
        residues
    };
    let query_str: String = search_slice.iter().map(|r| r.to_char()).collect();
    let Some(limit_one) = std::num::NonZeroU32::new(1) else {
        return (None, None);
    };
    let min_id = Percentage::new(20).unwrap_or(Percentage::ZERO);
    let Ok(hits) = service.search_homologs(
        &query_str,
        min_id,
        &MetadataFilterSpec::default(),
        limit_one,
    ) else {
        return (None, None);
    };
    let Some(top) = hits.clusters.first() else {
        return (None, None);
    };
    let cluster_id = ClusterId::new(top.cluster_id);
    (cluster_id, None)
}

fn resolve_single_cluster_neff_for_driver<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    primary_cluster_id: Option<ClusterId>,
) -> Option<f32> {
    let cid = primary_cluster_id?;
    let svc = ctx.service?;
    let reader = svc.reader();
    let meta = reader.index_view().cluster_meta(cid)?;
    if meta.member_count <= 1 {
        return Some(1.0);
    }
    reader
        .compute_filtered_column_profile(cid, svc.universe_mask())
        .ok()
        .map(|p| p.neff)
        .filter(|n| n.is_finite())
}

fn resolve_target_p3d_and_cluster_for_sequence<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    label: &str,
    residues: &[Residue],
) -> (
    Option<Arc<PrecomputedCluster3d>>,
    Option<ClusterId>,
    Option<SeqId>,
) {
    let (cluster_id, pinned_seq_id) = resolve_target_cluster_for_sequence(ctx, residues);
    let Some(service) = ctx.service else {
        return (None, cluster_id, pinned_seq_id);
    };
    let p3d = resolve_primary_p3d_template_for_vep_target(
        service,
        label,
        residues,
        cluster_id,
        pinned_seq_id,
    );
    (p3d, cluster_id, pinned_seq_id)
}

fn resolve_vep_target<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    target: VepTargetInput<'_>,
    staged_resolver: Option<&dyn StagedStructureResolver>,
) -> anyhow::Result<ResolvedVepTarget> {
    match target {
        VepTargetInput::SequenceOrFasta(raw) => {
            let (label, residues) = parse_single_sequence_or_fasta(raw)?;
            let (p3d, primary_cluster_id, pinned_seq_id) =
                resolve_target_p3d_and_cluster_for_sequence(ctx, &label, &residues);
            Ok(ResolvedVepTarget {
                label,
                residues,
                p3d,
                primary_cluster_id,
                pinned_seq_id,
            })
        }
        VepTargetInput::Accession(acc) => resolve_target_accession(ctx, acc),
        VepTargetInput::StagedHandle { handle, chain } => {
            let parsed_ref = parse_parent_staged_handle(trim_bom_and_whitespace(handle))?;
            let effective_chain = merge_chain_selectors(chain, parsed_ref.chain)?;
            let resolver = staged_resolver.ok_or_else(|| {
                anyhow::anyhow!(
                    "Staged handle '{}' cannot be resolved because no StagedStructureResolver is attached",
                    parsed_ref.handle
                )
            })?;
            let bundle = resolver.resolve_staged_structure(parsed_ref.handle)?;
            let chains = select_staged_structure_parent_chains(&bundle, effective_chain, &[])?;
            if chains.len() != 1 {
                anyhow::bail!(
                    "Staged structure '{}' resolved to {} chains; specify 'pdb_chain' or '#<chain>' to select one chain for VEP scoring",
                    parsed_ref.handle,
                    chains.len()
                );
            }
            let selected = chains.into_iter().next().ok_or_else(|| {
                anyhow::anyhow!(
                    "Staged structure '{}' contains no chains",
                    parsed_ref.handle
                )
            })?;
            let p3d = match selected.source {
                crate::dto::ResolvedParentSource::InlineStructure { precomputed_3d, .. } => {
                    Some(precomputed_3d)
                }
                _ => None,
            };
            let (primary_cluster_id, pinned_seq_id) =
                resolve_target_cluster_for_sequence(ctx, &selected.residues);
            Ok(ResolvedVepTarget {
                label: selected.label,
                residues: selected.residues,
                p3d,
                primary_cluster_id,
                pinned_seq_id,
            })
        }
        VepTargetInput::InlineStructure { text, chain } => {
            let clean_chain = merge_chain_selectors(chain, None)?;
            let parsed = pvault_3d::pdb_ingest::parse_inline_structure_chains(text, None)?;
            let chains = select_inline_structure_parent_chains(&parsed, clean_chain, &[])?;
            if chains.len() != 1 {
                anyhow::bail!(
                    "Inline structure contains {} chains; specify 'pdb_chain' to select a single chain for VEP scoring",
                    chains.len()
                );
            }
            let selected = chains.into_iter().next().ok_or_else(|| {
                anyhow::anyhow!("Inline structure contains no polypeptide chains")
            })?;
            let p3d = match selected.source {
                crate::dto::ResolvedParentSource::InlineStructure { precomputed_3d, .. } => {
                    Some(precomputed_3d)
                }
                _ => None,
            };
            let (primary_cluster_id, pinned_seq_id) =
                resolve_target_cluster_for_sequence(ctx, &selected.residues);
            Ok(ResolvedVepTarget {
                label: selected.label,
                residues: selected.residues,
                p3d,
                primary_cluster_id,
                pinned_seq_id,
            })
        }
    }
}

/// Full-backbone 3D precomputation bundle shared across windowed landscapes and giant-chain
/// batch streaming (`INV-VEP-GIANT-STREAM-3`), preserving full-backbone `cofactor_blind` and
/// `template_mismatch` atom masks for every projected window.
struct FullBackboneGiant3d {
    giant_3d: ResolvedGiantVep3d,
    cofactor_blind_atom_mask: Vec<bool>,
    template_mismatch_atom_mask: Vec<bool>,
}

/// Precomputes full-backbone 3D features (`DSSP`, `HSE`, closure, `State3Di`, `Indel3dAtomSite`,
/// cofactor pocket, oligomer partners, and full-backbone `cofactor_blind` / `template_mismatch`
/// masks) ONCE over the full backbone for $O(L_{\text{win}})$ giant-chain window projection
/// without cross-boundary neighbor amputation (`INV-VEP-GIANT-STREAM-3`).
fn build_full_backbone_giant_3d(
    full_wt: &[Residue],
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    tax_reader: Option<&TaxPvtaxView>,
    cache: &mut ChainVepCache,
    build_indel_3d: bool,
) -> Option<FullBackboneGiant3d> {
    let active_3d = p3d.active_3d_residues();
    if p3d.atoms0.is_empty() || active_3d.len() != p3d.atoms0.len() {
        return None;
    }
    let is_experimental = p3d
        .resolved_3d
        .structure_source
        .is_some_and(pvault_core::types::StructureSource::is_experimental);
    let quality_q: Vec<u8> = match p3d.quality_track() {
        PerResidue3dQuality::PredictedPlddt(q)
        | PerResidue3dQuality::ExperimentalHalfBFactor(q) => q.to_vec(),
        PerResidue3dQuality::Unannotated => Vec::new(),
    };
    let oligomer_ctx = p3d.inline_oligomer_context().cloned().or_else(|| {
        let reader = p3d_reader?;
        let cid = p3d.p3d_chain_id()?;
        resolve_pv3dasm2_oligomer_context_with_filter(
            reader,
            cid,
            &p3d.atoms0,
            p3d.atoms0.len().max(MAX_VEP_SEQ_LEN),
            AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
            tax_reader,
        )
        .map(Arc::new)
    });
    let cofactor_pocket = is_experimental
        .then(|| {
            let rebased = rebased_chain_ligand_entries(p3d_reader, p3d);
            if rebased.is_empty() {
                return None;
            }
            let chain_to_self: Vec<Option<usize>> = (0..p3d.atoms0.len()).map(Some).collect();
            let entries = rebased
                .iter()
                .map(|e| pvault_core::types::LigandContactEntry {
                    code: e.code,
                    chemistry: e.chemistry,
                    contact_positions: e.contact_positions.as_ref(),
                    direct_metal_contact_positions: e.direct_metal_contact_positions.as_ref(),
                });
            let track =
                extract_aa_agnostic_cofactor_pocket(p3d.atoms0.len(), entries, &chain_to_self);
            track.has_any_cofactor.then_some(track)
        })
        .flatten();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped resolution in [0.0, 600.0] Å * 100 fits strictly in 0..=60000 (u16)"
    )]
    let resolution_hundredths = p3d
        .resolved_3d
        .resolution_angstroms
        .filter(|r| r.is_finite() && *r >= 0.0)
        .map_or(0u16, |r| (r.clamp(0.0, 600.0) * 100.0).round() as u16);

    let resolved_vep_bb = ResolvedVepBackbone {
        backbone: ResolvedBackbone {
            residues: active_3d.to_vec(),
            atoms0: p3d.atoms0.clone(),
            gap_runs: p3d.resolved_3d.ensemble.state0.gap_runs.clone(),
            is_experimental,
            quality_q,
            oligomer_interface_mask: oligomer_ctx
                .as_deref()
                .and_then(|c| c.interface_mask.clone()),
            oligomer_partner_context: oligomer_ctx
                .as_deref()
                .and_then(|c| c.partner_context.clone()),
        },
        p3d_chain_id: p3d.p3d_chain_id(),
        states_3di: p3d.resolved_3d.states_3di.clone(),
        resolution_hundredths,
        cofactor_pocket,
    };
    let frag =
        build_resolved_vep_fragment_with_indel_3d(full_wt, &resolved_vep_bb, build_indel_3d)?;
    let full_ref_to_atom: Vec<Option<usize>> = frag
        .wt_to_frag_res
        .iter()
        .map(|opt| opt.map(|idx| idx as usize))
        .collect();
    let cofactor_blind_atom_mask = cache.cofactor_blind_atom_mask(p3d);
    let template_mismatch_atom_mask =
        build_mutant_backbone_atom_mask(active_3d, full_wt, &full_ref_to_atom);
    Some(FullBackboneGiant3d {
        giant_3d: ResolvedGiantVep3d {
            fragments: vec![frag],
        },
        cofactor_blind_atom_mask,
        template_mismatch_atom_mask,
    })
}

fn project_giant_window_3d(
    full_3d: &FullBackboneGiant3d,
    ws: usize,
    we: usize,
    win_wt: &[Residue],
) -> Option<PreprojectedWindow3dInput> {
    let projected = full_3d
        .giant_3d
        .project_window_struct_3d_and_indel(ws, we, win_wt)?;
    let analytical_3d = projected
        .indel_3d
        .map(|(sites, w2a)| OwnedAnalyticalIndel3d {
            sites: sites.to_vec(),
            wt_to_atom: w2a,
        });
    Some(PreprojectedWindow3dInput {
        struct_3d: projected.struct_3d,
        analytical_3d,
        ref_to_atom: projected.wt_to_frag_atom,
        cofactor_blind_atom_mask: full_3d.cofactor_blind_atom_mask.clone(),
        template_mismatch_atom_mask: full_3d.template_mismatch_atom_mask.clone(),
    })
}

// =============================================================================
// Variant Batch Parsing & Scoring Helpers
// =============================================================================

struct ParsedBatchVariant {
    index: usize,
    label: String,
    raw_spec: String,
    kind: VepVariantScoreKind,
    plan: VariantEvalPlan,
    lock_hits: Vec<FunctionalLockSpanDto>,
}

enum VariantEvalPlan {
    WildType,
    PureSubstitutions(Vec<(usize, u8)>),
    SingleIndelAndSubs {
        del_start0: usize,
        del_end0: usize,
        ins_residues: Vec<Residue>,
        extra_subs: Vec<(usize, u8)>,
    },
    Failed {
        status: VepVariantScoreStatus,
        error: String,
    },
}

fn parse_batch_variant_entry(
    idx: usize,
    raw: &str,
    wt_residues: &[Residue],
    locks: &FunctionalSiteLocks,
) -> ParsedBatchVariant {
    let trimmed = trim_bom_and_whitespace(raw);
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("WT") {
        return ParsedBatchVariant {
            index: idx,
            label: if trimmed.is_empty() {
                format!("V{:02}", idx + 1)
            } else {
                "WT".to_owned()
            },
            raw_spec: raw.to_owned(),
            kind: VepVariantScoreKind::WildType,
            plan: VariantEvalPlan::WildType,
            lock_hits: Vec::new(),
        };
    }

    let parsed = match parse_mutation_spec(trimmed, idx) {
        Ok(p) => p,
        Err(err) => {
            return ParsedBatchVariant {
                index: idx,
                label: format!("V{:02}", idx + 1),
                raw_spec: raw.to_owned(),
                kind: VepVariantScoreKind::Invalid,
                plan: VariantEvalPlan::Failed {
                    status: map_mutation_spec_err_status(&err),
                    error: err.to_string(),
                },
                lock_hits: Vec::new(),
            };
        }
    };

    if let Err(err) =
        validate_mutation_edits_against_wt(&parsed.edits, wt_residues, idx, usize::from(u16::MAX))
    {
        return ParsedBatchVariant {
            index: idx,
            label: parsed.label,
            raw_spec: raw.to_owned(),
            kind: VepVariantScoreKind::Invalid,
            plan: VariantEvalPlan::Failed {
                status: map_mutation_spec_err_status(&err),
                error: err.to_string(),
            },
            lock_hits: Vec::new(),
        };
    }

    classify_validated_edits(
        idx,
        parsed.label,
        raw.to_owned(),
        &parsed.edits,
        wt_residues,
        locks,
    )
}

fn map_mutation_spec_err_status(err: &MutationSpecError) -> VepVariantScoreStatus {
    match err {
        MutationSpecError::OutOfBounds { .. } => VepVariantScoreStatus::OutOfBounds,
        MutationSpecError::WtResidueMismatch { .. } => VepVariantScoreStatus::WtMismatch,
        _ => VepVariantScoreStatus::InvalidSpec,
    }
}

fn collect_edit_touched_positions0(edits: &[MutationEditOp], wt_len: usize) -> Vec<usize> {
    let mut pos0s = Vec::new();
    for edit in edits {
        match edit {
            MutationEditOp::Substitution { pos_1based, .. } => {
                pos0s.push(usize::from(pos_1based.saturating_sub(1)));
            }
            MutationEditOp::Deletion {
                start_1based,
                end_1based,
                ..
            } => {
                let s0 = usize::from(start_1based.saturating_sub(1));
                let e0 = usize::from(*end_1based).min(wt_len);
                pos0s.extend(s0..e0);
            }
            MutationEditOp::Insertion {
                after_pos_1based, ..
            } => {
                if *after_pos_1based > 0 {
                    pos0s.push(usize::from(after_pos_1based.saturating_sub(1)));
                }
                let right0 = usize::from(*after_pos_1based);
                if right0 < wt_len {
                    pos0s.push(right0);
                }
            }
            MutationEditOp::Truncation { pos_1based, .. } => {
                let s0 = usize::from(pos_1based.saturating_sub(1));
                pos0s.extend(s0..wt_len);
            }
        }
    }
    pos0s
}

fn extract_single_indel_span(
    op: &MutationEditOp,
    wt_len: usize,
) -> (usize, usize, Vec<Residue>, VepVariantScoreKind) {
    match op {
        MutationEditOp::Deletion {
            start_1based,
            end_1based,
            ..
        } => (
            usize::from(start_1based.saturating_sub(1)),
            usize::from(*end_1based).min(wt_len),
            Vec::new(),
            VepVariantScoreKind::Deletion,
        ),
        MutationEditOp::Insertion {
            after_pos_1based,
            inserted,
            ..
        } => {
            let p0 = usize::from(*after_pos_1based).min(wt_len);
            (p0, p0, inserted.clone(), VepVariantScoreKind::Insertion)
        }
        MutationEditOp::Truncation { pos_1based, .. } => (
            usize::from(pos_1based.saturating_sub(1)),
            wt_len,
            Vec::new(),
            VepVariantScoreKind::Truncation,
        ),
        MutationEditOp::Substitution { .. } => unreachable!("filtered out above"),
    }
}

fn classify_validated_edits(
    idx: usize,
    label: String,
    raw_spec: String,
    edits: &[MutationEditOp],
    wt_residues: &[Residue],
    locks: &FunctionalSiteLocks,
) -> ParsedBatchVariant {
    let touched = collect_edit_touched_positions0(edits, wt_residues.len());
    let lock_hits = locks.hits_for_positions0(&touched, wt_residues);
    let mut subs: Vec<(usize, u8)> = Vec::new();
    let mut indel_ops: Vec<&MutationEditOp> = Vec::new();
    for edit in edits {
        match edit {
            MutationEditOp::Substitution {
                pos_1based, alt, ..
            } => {
                let p0 = usize::from(pos_1based.saturating_sub(1));
                if wt_residues.get(p0) != Some(alt) {
                    subs.push((p0, alt.as_u8()));
                }
            }
            MutationEditOp::Deletion { .. }
            | MutationEditOp::Insertion { .. }
            | MutationEditOp::Truncation { .. } => indel_ops.push(edit),
        }
    }

    if indel_ops.is_empty() {
        let (kind, plan) = if subs.is_empty() {
            (VepVariantScoreKind::WildType, VariantEvalPlan::WildType)
        } else if subs.len() == 1 {
            (
                VepVariantScoreKind::SingleMissense,
                VariantEvalPlan::PureSubstitutions(subs),
            )
        } else {
            (
                VepVariantScoreKind::MultiMutant,
                VariantEvalPlan::PureSubstitutions(subs),
            )
        };
        return ParsedBatchVariant {
            index: idx,
            label,
            raw_spec,
            kind,
            plan,
            lock_hits,
        };
    }

    if indel_ops.len() > 1 {
        return ParsedBatchVariant {
            index: idx,
            label,
            raw_spec,
            kind: VepVariantScoreKind::Invalid,
            plan: VariantEvalPlan::Failed {
                status: VepVariantScoreStatus::InvalidSpec,
                error: format!(
                    "Compound variant with {} disjoint indels/truncations is outside single-indel UnifiedMdi scope; split into single-indel variants",
                    indel_ops.len()
                ),
            },
            lock_hits,
        };
    }

    let (del_start0, del_end0, ins_residues, base_kind) =
        extract_single_indel_span(indel_ops[0], wt_residues.len());
    let del_len = del_end0.saturating_sub(del_start0);
    if del_len > MAX_VEP_SEQ_LEN {
        return ParsedBatchVariant {
            index: idx,
            label,
            raw_spec,
            kind: base_kind,
            plan: VariantEvalPlan::Failed {
                status: VepVariantScoreStatus::OversizedEdit,
                error: format!(
                    "Deleted span length ({del_len} aa) exceeds MAX_VEP_SEQ_LEN ({MAX_VEP_SEQ_LEN})"
                ),
            },
            lock_hits,
        };
    }
    let kind = if !subs.is_empty() && base_kind != VepVariantScoreKind::Truncation {
        VepVariantScoreKind::Delins
    } else {
        base_kind
    };
    ParsedBatchVariant {
        index: idx,
        label,
        raw_spec,
        kind,
        plan: VariantEvalPlan::SingleIndelAndSubs {
            del_start0,
            del_end0,
            ins_residues,
            extra_subs: subs,
        },
        lock_hits,
    }
}

#[derive(Copy, Clone, Debug)]
struct LocalVariantNats {
    total: f64,
    additive: f64,
    epistatic: f64,
    struct3d: Option<f64>,
    evo: Option<f64>,
}

/// Evaluates a substitution list on `landscape` in calibrated physical **nats**
/// (`INV-VEP-UNITS-HOMOGENEITY-6`), enforcing `landscape`'s epistemic abstention,
/// template-mismatch, and cofactor-blind guards.
fn score_subs_on_landscape_nats(
    landscape: &PvvepProteinLandscape,
    local_subs: &[(usize, u8)],
) -> Option<LocalVariantNats> {
    let scored = landscape.score_substitutions(local_subs)?;
    let additive = f64::from(scored.delta_e_indep);
    let epistatic = f64::from(scored.delta_e_epistatic);
    let total = additive + epistatic;
    let evo = scored.evo_total_nats.map(f64::from);
    let struct3d = scored.struct3d_delta_e.map(f64::from);
    Some(LocalVariantNats {
        total,
        additive,
        epistatic,
        struct3d,
        evo,
    })
}

#[inline]
fn is_site_epistemically_reliable(landscape: &PvvepProteinLandscape, i: usize) -> bool {
    if !landscape.can_score_site(i) {
        return false;
    }
    !(landscape.is_site_template_mismatch(i)
        && !(landscape.has_evo() && landscape.is_site_covered_by_msa(i)))
}

/// Enforces epistemic abstention on indels & truncations prior to `UnifiedMdi` evaluation:
/// - Pure N/C-terminal insertions (`local_ds == 0 || local_ds >= l`) abstain (`false`).
/// - Internal pure insertions require at least one epistemically reliable flanking site.
/// - Deletions/truncations require at least one epistemically reliable residue inside the deleted
///   span `[local_ds..local_de)`.
fn indel_has_epistemic_coverage(
    landscape: &PvvepProteinLandscape,
    local_ds: usize,
    local_de: usize,
    ins_len: usize,
) -> bool {
    let l = landscape.seq_len();
    if l == 0 {
        return false;
    }
    if local_ds == local_de {
        if ins_len == 0 || local_ds == 0 || local_ds >= l {
            return false;
        }
        is_site_epistemically_reliable(landscape, local_ds - 1)
            || is_site_epistemically_reliable(landscape, local_ds)
    } else {
        let de = local_de.min(l);
        if local_ds >= de {
            return false;
        }
        (local_ds..de).any(|i| is_site_epistemically_reliable(landscape, i))
    }
}

fn score_indel_on_landscape_nats(
    landscape: &PvvepProteinLandscape,
    local_del_start0: usize,
    local_del_end0: usize,
    ins_residues: &[Residue],
) -> Option<f64> {
    if !indel_has_epistemic_coverage(
        landscape,
        local_del_start0,
        local_del_end0,
        ins_residues.len(),
    ) {
        return None;
    }
    let ins_ascii: Vec<u8> = ins_residues.iter().map(|r| r.to_char() as u8).collect();
    let bundle = landscape
        .analytical_3d
        .as_ref()
        .map(OwnedAnalyticalIndel3d::as_bundle);
    let nats = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        &landscape.fused,
        &landscape.wt_aa,
        (local_del_start0, local_del_end0),
        &ins_ascii,
        bundle
            .as_ref()
            .map(|b| (landscape.ref_residues.as_slice(), b)),
    );
    nats.is_finite().then_some(nats)
}

/// Builds the minimal contiguous differing `(span_start, span_end, mut_span_ascii)` for a
/// validated disjoint single indel + substitutions on a single landscape so `UnifiedMdi` evaluates
/// exact Site-6 `M×D` coupling removal, Site-4/5 `M×M` epistasis, and register-shift marginalization.
fn build_combined_indel_sub_span_ascii(
    wt_residues: &[Residue],
    local_ds: usize,
    local_de: usize,
    ins_residues: &[Residue],
    local_subs: &[(usize, u8)],
) -> (usize, usize, Vec<u8>) {
    let span_s = local_subs
        .iter()
        .map(|&(p, _)| p)
        .fold(local_ds, usize::min);
    let span_e = local_subs
        .iter()
        .map(|&(p, _)| p + 1)
        .fold(local_de, usize::max);
    let mut mut_ascii = Vec::with_capacity(
        span_e
            .saturating_sub(span_s)
            .saturating_sub(local_de.saturating_sub(local_ds))
            .saturating_add(ins_residues.len()),
    );
    for (pos, &wt_res) in wt_residues.iter().enumerate().take(span_e).skip(span_s) {
        if pos == local_ds {
            for r in ins_residues {
                mut_ascii.push(r.to_char() as u8);
            }
        }
        if pos >= local_ds && pos < local_de {
            continue;
        }
        if let Some(&(_, alt_u8)) = local_subs.iter().find(|&&(p, _)| p == pos) {
            mut_ascii.push(aa_char(alt_u8) as u8);
        } else {
            mut_ascii.push(wt_res.to_char() as u8);
        }
    }
    if local_ds == local_de && local_ds == span_e {
        for r in ins_residues {
            mut_ascii.push(r.to_char() as u8);
        }
    }
    (span_s, span_e, mut_ascii)
}

/// Evaluates a single indel (plus optional co-occurring substitutions on the same landscape) via
/// `PVVEP08` `UnifiedMdi` in calibrated physical nats, preserving exact Site-6 `M×D` coupling
/// removal, Site-4/5 `M×M` epistasis, and omitting substitution-only pillar fields
/// (`struct3d = None`, `evo = None`).
fn score_indel_and_subs_on_landscape_nats(
    landscape: &PvvepProteinLandscape,
    local_ds: usize,
    local_de: usize,
    ins_residues: &[Residue],
    local_subs: &[(usize, u8)],
) -> Option<LocalVariantNats> {
    let pure_indel_nats =
        score_indel_on_landscape_nats(landscape, local_ds, local_de, ins_residues)?;
    if local_subs.is_empty() {
        return Some(LocalVariantNats {
            total: pure_indel_nats,
            additive: pure_indel_nats,
            epistatic: 0.0,
            struct3d: None,
            evo: None,
        });
    }
    let any_sub_covered = local_subs
        .iter()
        .any(|&(pos, _)| is_site_epistemically_reliable(landscape, pos));
    let any_unbacked_mismatch = local_subs.iter().any(|&(pos, _)| {
        landscape.is_site_template_mismatch(pos)
            && !(landscape.has_evo() && landscape.is_site_covered_by_msa(pos))
    });
    if !any_sub_covered || any_unbacked_mismatch {
        return None;
    }

    let (span_s, span_e, mut_span_ascii) = build_combined_indel_sub_span_ascii(
        &landscape.ref_residues,
        local_ds,
        local_de,
        ins_residues,
        local_subs,
    );
    let bundle = landscape
        .analytical_3d
        .as_ref()
        .map(OwnedAnalyticalIndel3d::as_bundle);
    let total = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        &landscape.fused,
        &landscape.wt_aa,
        (span_s, span_e),
        &mut_span_ascii,
        bundle
            .as_ref()
            .map(|b| (landscape.ref_residues.as_slice(), b)),
    );
    if !total.is_finite() {
        return None;
    }
    let mut subs_indep_nats = 0.0_f64;
    for &(pos, alt) in local_subs {
        let de = landscape
            .fused
            .fused_single_de_nats
            .get(pos)
            .and_then(|row| row.get(usize::from(alt)))
            .copied()
            .unwrap_or(0.0);
        if de.is_finite() {
            subs_indep_nats += de;
        }
    }
    let additive = pure_indel_nats + subs_indep_nats;
    let epistatic = total - additive;
    Some(LocalVariantNats {
        total,
        additive,
        epistatic,
        struct3d: None,
        evo: None,
    })
}

fn scored_variant_dto(
    index: usize,
    label: String,
    raw_spec: String,
    variant_kind: VepVariantScoreKind,
    scores: LocalVariantNats,
    lock_hits: Vec<FunctionalLockSpanDto>,
) -> VepScoredVariantDto {
    VepScoredVariantDto {
        index,
        label,
        raw_spec,
        variant_kind,
        status: VepVariantScoreStatus::Scored,
        total_delta_e: Some(f64_to_clean_f32(scores.total)),
        additive_delta_e: Some(f64_to_clean_f32(scores.additive)),
        epistatic_delta_e: Some(f64_to_clean_f32(scores.epistatic)),
        struct3d_delta_e: scores.struct3d.map(f64_to_clean_f32),
        evo_delta_e: scores.evo.map(f64_to_clean_f32),
        lock_hits,
        error: None,
    }
}

fn score_variant_on_single_landscape(
    entry: ParsedBatchVariant,
    landscape: &PvvepProteinLandscape,
) -> VepScoredVariantDto {
    let ParsedBatchVariant {
        index,
        label,
        raw_spec,
        kind,
        plan,
        lock_hits,
    } = entry;
    match plan {
        VariantEvalPlan::WildType => scored_variant_dto(
            index,
            label,
            raw_spec,
            kind,
            LocalVariantNats {
                total: 0.0,
                additive: 0.0,
                epistatic: 0.0,
                struct3d: landscape.has_3d().then_some(0.0),
                evo: landscape.has_evo().then_some(0.0),
            },
            lock_hits,
        ),
        VariantEvalPlan::Failed { status, error } => VepScoredVariantDto {
            index,
            label,
            raw_spec,
            variant_kind: kind,
            status,
            total_delta_e: None,
            additive_delta_e: None,
            epistatic_delta_e: None,
            struct3d_delta_e: None,
            evo_delta_e: None,
            lock_hits,
            error: Some(error),
        },
        VariantEvalPlan::PureSubstitutions(subs) => {
            match score_subs_on_landscape_nats(landscape, &subs) {
                Some(sc) => scored_variant_dto(index, label, raw_spec, kind, sc, lock_hits),
                None => abstained_variant_dto(index, label, raw_spec, kind, lock_hits),
            }
        }
        VariantEvalPlan::SingleIndelAndSubs {
            del_start0,
            del_end0,
            ins_residues,
            extra_subs,
        } => match score_indel_and_subs_on_landscape_nats(
            landscape,
            del_start0,
            del_end0,
            &ins_residues,
            &extra_subs,
        ) {
            Some(sc) => scored_variant_dto(index, label, raw_spec, kind, sc, lock_hits),
            None => abstained_variant_dto(index, label, raw_spec, kind, lock_hits),
        },
    }
}

fn abstained_variant_dto(
    index: usize,
    label: String,
    raw_spec: String,
    kind: VepVariantScoreKind,
    lock_hits: Vec<FunctionalLockSpanDto>,
) -> VepScoredVariantDto {
    VepScoredVariantDto {
        index,
        label,
        raw_spec,
        variant_kind: kind,
        status: VepVariantScoreStatus::AbstainedUncovered,
        total_delta_e: None,
        additive_delta_e: None,
        epistatic_delta_e: None,
        struct3d_delta_e: None,
        evo_delta_e: None,
        lock_hits,
        error: Some(
            "Mutated sites lack MSA homolog and/or 3D structural coverage for reliable scoring"
                .to_owned(),
        ),
    }
}

/// Builds minimal covering windows (`<= MAX_VEP_SEQ_LEN`) for explicit indel/truncation spans
/// on giant chains (`L > MAX_VEP_SEQ_LEN`), preserving `<= 64 aa` bilateral flank context whenever
/// slack permits (`INV-VEP-GIANT-STREAM-3`).
fn build_giant_explicit_indel_windows(
    wt_len: usize,
    spans: &[(usize, usize, usize)],
) -> Vec<((usize, usize), Vec<usize>)> {
    let half = MAX_VEP_SEQ_LEN / 2;
    let mut windows: Vec<((usize, usize), Vec<usize>)> = Vec::new();
    for &(entry_idx, es, ee) in spans {
        let edit_len = ee.saturating_sub(es);
        if edit_len > MAX_VEP_SEQ_LEN {
            continue;
        }
        let slack = MAX_VEP_SEQ_LEN - edit_len;
        let pad = 64usize.min(slack / 2);
        let need_s = es.saturating_sub(pad);
        let need_e = (ee + pad).min(wt_len);
        if let Some((_, members)) = windows
            .iter_mut()
            .find(|((ws, we), _)| *ws <= need_s && need_e <= *we)
        {
            members.push(entry_idx);
            continue;
        }
        let center = usize::midpoint(es, ee);
        let mut ws = center.saturating_sub(half);
        let mut we = (ws + MAX_VEP_SEQ_LEN).min(wt_len);
        if we - ws < MAX_VEP_SEQ_LEN && wt_len >= MAX_VEP_SEQ_LEN {
            ws = we - MAX_VEP_SEQ_LEN;
        }
        if ws > es {
            ws = es;
            we = (ws + MAX_VEP_SEQ_LEN).min(wt_len);
        }
        if we < ee {
            we = ee;
            ws = we.saturating_sub(MAX_VEP_SEQ_LEN);
        }
        windows.push(((ws, we), vec![entry_idx]));
    }
    windows
}

fn rollup_giant_window_regime(saw_3d: bool, saw_evo: bool) -> Option<VepLandscapeRegime> {
    match (saw_3d, saw_evo) {
        (true, true) => Some(VepLandscapeRegime::Dual3dEvo),
        (false, true) => Some(VepLandscapeRegime::EvoOnly),
        (true, false) => Some(VepLandscapeRegime::Struct3dOnly),
        (false, false) => None,
    }
}

// =============================================================================
// VepLandscapeDriver
// =============================================================================

/// Canonical reusable single-pass `PVVEP08` landscape & batch variant scoring driver
/// (`RM-181`, `INV-PVVEP05-LANDSCAPE-API-1`).
pub struct VepLandscapeDriver;

fn resolve_quaternary_interface_mask(
    p3d: &PrecomputedCluster3d,
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    tax_reader: Option<&TaxPvtaxView>,
) -> Option<Vec<bool>> {
    if let Some(inline_mask) = p3d
        .inline_oligomer_context()
        .and_then(|c| c.interface_mask.as_deref())
    {
        return Some(inline_mask.to_vec());
    }
    let reader = p3d_reader?;
    let cid = p3d.p3d_chain_id()?;
    compute_pv3dasm2_oligomer_interface_mask_with_filter(
        reader,
        cid,
        &p3d.atoms0,
        AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
        tax_reader,
    )
}

impl VepLandscapeDriver {
    /// Runs a single `PVVEP08` pass on the requested target (or validated window on `L > 2048`)
    /// and returns [`VepLandscapeResult`] carrying fused outputs, lazy zero-duplicate GNM dynamics,
    /// reusable [`FunctionalSiteLocks`], and calibrated-nat stabilizing/compensatory highlights.
    pub fn compute_landscape<S: VaultStorage>(
        ctx: &VepDriverContext<'_, S>,
        req: &VepLandscapeRequest<'_>,
    ) -> anyhow::Result<VepLandscapeResult> {
        let resolved = resolve_vep_target(ctx, req.target, req.staged_resolver)?;
        let full_len = resolved.residues.len();
        let (ws, we) = resolve_landscape_window_bounds(full_len, req.window)?;
        let win_residues = &resolved.residues[ws..we];
        let quaternary_interface_mask = resolved.p3d.as_deref().and_then(|p3d| {
            resolve_quaternary_interface_mask(
                p3d,
                ctx.p3d_reader.as_deref(),
                ctx.tax_reader.as_deref(),
            )
        });
        let (full_locks, cluster_holo_pocket, holo_lock_source) =
            extract_functional_site_locks_with_cluster_holo(
                ctx,
                &resolved.residues,
                resolved.p3d.as_deref(),
                quaternary_interface_mask.as_deref(),
            );
        let win_locks = if ws == 0 && we == full_len {
            full_locks
        } else {
            full_locks.slice_window(ws, we, &resolved.residues)
        };

        let mut cache = ChainVepCache::with_p3d_and_policy(
            ctx.p3d_reader.clone(),
            ctx.tax_reader.clone(),
            AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
        );
        let landscape =
            build_window_landscape(ctx, &resolved, ws, we, win_residues, None, &mut cache)?;
        let regime =
            VepLandscapeRegime::from_fitness_source(landscape.fitness_source).ok_or_else(|| {
                anyhow::anyhow!(
                    "PVVEP08 produced unsupported analytical fallback regime for VEP landscape"
                )
            })?;
        let window_start_1 = u32::try_from(ws.saturating_add(1)).unwrap_or(u32::MAX);
        let full_seq_len = u32::try_from(full_len).unwrap_or(u32::MAX);
        let gnm = GnmDynamicsSummary::from_landscape(&landscape);
        let (top_stabilizing, top_couplings) = extract_landscape_highlights_nats(
            &landscape,
            &win_locks.per_residue_mask,
            req.top_k_stabilizing,
            req.top_k_couplings,
            window_start_1,
        );
        let seq_len = landscape.seq_len();
        let site_can_score = (0..seq_len).map(|i| landscape.can_score_site(i)).collect();
        let site_template_mismatch = (0..seq_len)
            .map(|i| landscape.is_site_template_mismatch(i))
            .collect();
        let site_cofactor_blind = (0..seq_len)
            .map(|i| {
                let cluster_pocket = cluster_holo_pocket
                    .as_deref()
                    .and_then(|m| m.get(ws.saturating_add(i)).copied())
                    .unwrap_or(false);
                landscape.is_site_cofactor_blind(i) || cluster_pocket
            })
            .collect();
        let cluster_neff = resolve_single_cluster_neff_for_driver(ctx, resolved.primary_cluster_id);
        let msa_neff = landscape.has_evo().then_some(landscape.neff);
        let msa_pool_rows = landscape
            .has_evo()
            .then_some(landscape.msa_pool_rows)
            .flatten();
        let msa_source = landscape.msa_source;
        Ok(VepLandscapeResult {
            target_label: resolved.label,
            wt_residues: landscape.ref_residues,
            wt_aa: landscape.wt_aa,
            window_start_1,
            full_seq_len,
            regime,
            neff: landscape.neff,
            msa_neff,
            msa_pool_rows,
            cluster_neff,
            msa_source,
            vep_model_label: landscape.vep_model_label,
            fused: landscape.fused,
            gnm,
            functional_locks: win_locks,
            holo_lock_source,
            top_stabilizing,
            top_couplings,
            resolved_p3d: resolved.p3d,
            ref_to_atom: landscape.ref_to_atom,
            site_can_score,
            site_template_mismatch,
            site_cofactor_blind,
            quaternary_interface_mask,
            primary_cluster_id: resolved.primary_cluster_id,
            pinned_seq_id: resolved.pinned_seq_id,
            struct3d_col_covered: landscape.struct3d_col_covered,
            msa_col_covered: landscape.msa_col_covered,
        })
    }

    /// Scores a batch of missense, multi-mutant, deletion, insertion, truncation (`Q150*`), and
    /// delins variants in calibrated physical nats, supporting both normal (`L <= 2048`) single-pass
    /// execution and giant-chain (`L > 2048`) full-backbone 3D windowed streaming
    /// (`INV-VEP-GIANT-STREAM-3`).
    pub fn score_variants_batch<S: VaultStorage>(
        ctx: &VepDriverContext<'_, S>,
        target: VepTargetInput<'_>,
        raw_variants: &[String],
        staged_resolver: Option<&dyn StagedStructureResolver>,
    ) -> anyhow::Result<VepScoreVariantsResponseDto> {
        if raw_variants.is_empty() {
            anyhow::bail!("Variant batch is empty; provide at least 1 variant specification");
        }
        let resolved = resolve_vep_target(ctx, target, staged_resolver)?;
        let full_len = resolved.residues.len();
        let (full_locks, _, _) = extract_functional_site_locks_with_cluster_holo(
            ctx,
            &resolved.residues,
            resolved.p3d.as_deref(),
            None,
        );
        let parsed: Vec<ParsedBatchVariant> = raw_variants
            .iter()
            .enumerate()
            .map(|(i, raw)| parse_batch_variant_entry(i, raw, &resolved.residues, &full_locks))
            .collect();

        if full_len <= MAX_VEP_SEQ_LEN {
            score_batch_normal_chain(ctx, &resolved, parsed)
        } else {
            score_batch_giant_chain(ctx, &resolved, parsed)
        }
    }
}

fn resolve_landscape_window_bounds(
    full_len: usize,
    window: Option<VepLandscapeWindow>,
) -> anyhow::Result<(usize, usize)> {
    if full_len == 0 {
        anyhow::bail!("VEP target protein has length 0");
    }
    if let Some(w) = window {
        if w.start_1based == 0 {
            anyhow::bail!("Invalid VEP window: window_start_1 must be >= 1");
        }
        if w.len == 0 || usize::try_from(w.len).unwrap_or(usize::MAX) > MAX_VEP_SEQ_LEN {
            anyhow::bail!(
                "Invalid VEP window: window_len ({}) must be in 1..={MAX_VEP_SEQ_LEN}",
                w.len
            );
        }
        let ws = usize::try_from(w.start_1based - 1).unwrap_or(usize::MAX);
        let we = ws.saturating_add(usize::try_from(w.len).unwrap_or(usize::MAX));
        if we > full_len {
            anyhow::bail!(
                "Invalid VEP window [{}, {}] exceeds target sequence length {full_len}",
                w.start_1based,
                we
            );
        }
        Ok((ws, we))
    } else if full_len > MAX_VEP_SEQ_LEN {
        anyhow::bail!(
            "Target length ({full_len} aa) exceeds MAX_VEP_SEQ_LEN ({MAX_VEP_SEQ_LEN}); pass 'window_start_1' and 'window_len' (<= {MAX_VEP_SEQ_LEN}) to compute a windowed VEP landscape, or use score-variants for automatic giant-chain windowing"
        )
    } else {
        Ok((0, full_len))
    }
}

fn build_window_landscape<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    resolved: &ResolvedVepTarget,
    ws: usize,
    we: usize,
    win_residues: &[Residue],
    full_3d_opt: Option<&FullBackboneGiant3d>,
    cache: &mut ChainVepCache,
) -> anyhow::Result<PvvepProteinLandscape> {
    let full_len = resolved.residues.len();
    let msa_ctx_owned = ctx.service.map(|svc| PvvepMsaStageCtx {
        reader: svc.reader().as_ref(),
        env_vaults: svc.env_vaults(),
        primary_cluster_id: (ws == 0 && we == full_len)
            .then_some(resolved.primary_cluster_id)
            .flatten(),
        filtered_seqs: svc.universe_mask().map(std::borrow::Cow::Borrowed),
        pinned_seq_id: (ws == 0 && we == full_len)
            .then_some(resolved.pinned_seq_id)
            .flatten(),
        pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
        precomputed_primary_hits: None,
        pool_scope: MsaPoolScope::MultiClusterPooled,
    });

    let needs_giant_proj = full_3d_opt.is_some()
        || (resolved.p3d.is_some()
            && (ws > 0
                || we < full_len
                || resolved
                    .p3d
                    .as_deref()
                    .is_some_and(|p| p.atoms0.len() > MAX_VEP_SEQ_LEN)));
    let owned_full_3d = if full_3d_opt.is_none() && needs_giant_proj {
        resolved.p3d.as_deref().and_then(|p3d| {
            build_full_backbone_giant_3d(
                &resolved.residues,
                p3d,
                ctx.p3d_reader.as_deref(),
                ctx.tax_reader.as_deref(),
                cache,
                true,
            )
        })
    } else {
        None
    };
    let effective_full_3d = full_3d_opt.or(owned_full_3d.as_ref());
    let preprojected =
        effective_full_3d.and_then(|f3d| project_giant_window_3d(f3d, ws, we, win_residues));

    let p3d_direct = if preprojected.is_some() {
        None
    } else {
        resolved.p3d.as_deref()
    };
    let allow_3d = preprojected.is_some() || p3d_direct.is_some();
    let req = PvvepLandscapeRequest {
        model: ctx.vep_model,
        ref_residues: win_residues,
        p3d: p3d_direct,
        msa_ctx: msa_ctx_owned.as_ref(),
        allow_msa: msa_ctx_owned.is_some(),
        allow_3d,
        crop_start: ws,
        orig_len: full_len,
    };

    cache
        .build_landscape_uncached_with_preprojected(&req, preprojected)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "PVVEP08 could not evaluate target '{}' (window {}..={}): neither 3D backbone nor MSA homolog coverage was resolved",
                resolved.label,
                ws + 1,
                we
            )
        })
}

fn score_batch_normal_chain<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    resolved: &ResolvedVepTarget,
    parsed: Vec<ParsedBatchVariant>,
) -> anyhow::Result<VepScoreVariantsResponseDto> {
    let full_len = resolved.residues.len();
    let mut cache = ChainVepCache::with_p3d_and_policy(
        ctx.p3d_reader.clone(),
        ctx.tax_reader.clone(),
        AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
    );
    let landscape = build_window_landscape(
        ctx,
        resolved,
        0,
        full_len,
        &resolved.residues,
        None,
        &mut cache,
    )?;
    let regime = VepLandscapeRegime::from_fitness_source(landscape.fitness_source)
        .ok_or_else(|| anyhow::anyhow!("PVVEP08 produced unsupported regime for batch scoring"))?;
    let sigma = f64_to_clean_f32(landscape.fused.sigma_fused_nats());
    let variants: Vec<VepScoredVariantDto> = parsed
        .into_iter()
        .map(|entry| score_variant_on_single_landscape(entry, &landscape))
        .collect();
    let scored_count = variants
        .iter()
        .filter(|v| v.status == VepVariantScoreStatus::Scored)
        .count();
    let failed_count = variants.len().saturating_sub(scored_count);
    Ok(VepScoreVariantsResponseDto {
        target_label: resolved.label.clone(),
        seq_len: full_len,
        regime,
        score_unit: VEP_SCORE_UNIT_CALIBRATED_NATS.to_owned(),
        sigma_fused_nats: Some(sigma),
        windowed_giant_chain: false,
        scored_count,
        failed_count,
        variants,
    })
}

#[derive(Default)]
struct GiantVariantAccum {
    additive_nats: f64,
    epistatic_nats: f64,
    struct3d_nats: Option<f64>,
    evo_nats: Option<f64>,
    abstained: bool,
    scored_parts: usize,
}

impl GiantVariantAccum {
    fn add_sub_score(&mut self, sc: LocalVariantNats) {
        self.additive_nats += sc.additive;
        self.epistatic_nats += sc.epistatic;
        if let Some(s3) = sc.struct3d {
            *self.struct3d_nats.get_or_insert(0.0) += s3;
        }
        if let Some(ev) = sc.evo {
            *self.evo_nats.get_or_insert(0.0) += ev;
        }
        self.scored_parts += 1;
    }

    fn add_indel_score(&mut self, sc: LocalVariantNats) {
        self.additive_nats += sc.additive;
        self.epistatic_nats += sc.epistatic;
        self.scored_parts += 1;
    }
}

struct GiantBatchWindowPlan {
    sub_windows: Vec<(usize, usize)>,
    indel_windows: Vec<((usize, usize), Vec<usize>)>,
    /// True for `SingleIndelAndSubs` variants whose indel + all `extra_subs` fit within a single
    /// `<= MAX_VEP_SEQ_LEN` window and are evaluated jointly in `stream_giant_indel_windows`.
    joint_indel_entry: Vec<bool>,
    /// Per-entry, per-substitution pre-assigned window index in `sub_windows` so every
    /// intra-window multi-mutant (`max_pos - min_pos < MAX_VEP_SEQ_LEN`) is evaluated jointly in
    /// one window preserving exact Potts `J_ij` + Hopfield epistasis.
    sub_window_assignments: Vec<Vec<Option<usize>>>,
}

fn best_covering_window(
    sub_windows: &[(usize, usize)],
    min_pos: usize,
    max_pos: usize,
) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    for (win_idx, &(ws, we)) in sub_windows.iter().enumerate() {
        if ws <= min_pos && max_pos < we {
            let margin = (min_pos - ws).min(we - 1 - max_pos);
            if best.is_none_or(|(_, best_margin)| margin > best_margin) {
                best = Some((win_idx, margin));
            }
        }
    }
    best.map(|(idx, _)| idx)
}

fn assign_subs_to_giant_windows(
    parsed: &[ParsedBatchVariant],
    joint_indel_entry: &[bool],
    sub_windows: &[(usize, usize)],
) -> Vec<Vec<Option<usize>>> {
    parsed
        .iter()
        .enumerate()
        .map(|(entry_idx, entry)| {
            let subs = match &entry.plan {
                VariantEvalPlan::PureSubstitutions(s) => s.as_slice(),
                VariantEvalPlan::SingleIndelAndSubs { extra_subs, .. }
                    if !joint_indel_entry[entry_idx] =>
                {
                    extra_subs.as_slice()
                }
                _ => return Vec::new(),
            };
            if subs.is_empty() {
                return Vec::new();
            }
            let min_pos = subs.iter().map(|&(p, _)| p).min().unwrap_or(0);
            let max_pos = subs.iter().map(|&(p, _)| p).max().unwrap_or(0);
            if max_pos.saturating_sub(min_pos) < MAX_VEP_SEQ_LEN
                && let Some(joint_win) = best_covering_window(sub_windows, min_pos, max_pos)
            {
                return vec![Some(joint_win); subs.len()];
            }
            subs.iter()
                .map(|&(pos0, _)| best_covering_window(sub_windows, pos0, pos0))
                .collect()
        })
        .collect()
}

fn plan_giant_batch_windows(
    full_len: usize,
    parsed: &[ParsedBatchVariant],
) -> GiantBatchWindowPlan {
    let mut sub_pos_sets: Vec<Vec<usize>> = Vec::new();
    let mut indel_spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut joint_indel_entry = vec![false; parsed.len()];
    for (entry_idx, entry) in parsed.iter().enumerate() {
        match &entry.plan {
            VariantEvalPlan::PureSubstitutions(subs) => {
                sub_pos_sets.push(subs.iter().map(|&(p, _)| p).collect());
            }
            VariantEvalPlan::SingleIndelAndSubs {
                del_start0,
                del_end0,
                extra_subs,
                ..
            } => {
                // Internal insertions evaluate the junction between `del_start0 - 1` and
                // `del_start0` in `UnifiedMdi`, so any covering window must contain both flanking
                // residues `[del_start0 - 1, del_start0 + 1)` (`1 <= local_ds <= win_len - 1`).
                let (indel_req_s, indel_req_e) =
                    if *del_start0 == *del_end0 && *del_start0 > 0 && *del_end0 < full_len {
                        (*del_start0 - 1, *del_end0 + 1)
                    } else {
                        (*del_start0, *del_end0)
                    };
                if extra_subs.is_empty() {
                    joint_indel_entry[entry_idx] = true;
                    indel_spans.push((entry_idx, indel_req_s, indel_req_e));
                } else {
                    let min_s = extra_subs
                        .iter()
                        .map(|&(p, _)| p)
                        .fold(indel_req_s, usize::min);
                    let max_e = extra_subs
                        .iter()
                        .map(|&(p, _)| p + 1)
                        .fold(indel_req_e, usize::max);
                    if max_e.saturating_sub(min_s) <= MAX_VEP_SEQ_LEN {
                        joint_indel_entry[entry_idx] = true;
                        indel_spans.push((entry_idx, min_s, max_e));
                    } else {
                        indel_spans.push((entry_idx, indel_req_s, indel_req_e));
                        sub_pos_sets.push(extra_subs.iter().map(|&(p, _)| p).collect());
                    }
                }
            }
            VariantEvalPlan::WildType | VariantEvalPlan::Failed { .. } => {}
        }
    }
    let sub_windows = build_giant_sub_windows_for_sets(full_len, &sub_pos_sets);
    let indel_windows = build_giant_explicit_indel_windows(full_len, &indel_spans);
    let sub_window_assignments =
        assign_subs_to_giant_windows(parsed, &joint_indel_entry, &sub_windows);
    GiantBatchWindowPlan {
        sub_windows,
        indel_windows,
        joint_indel_entry,
        sub_window_assignments,
    }
}

struct GiantStreamContext<'a, S: VaultStorage> {
    driver: &'a VepDriverContext<'a, S>,
    resolved: &'a ResolvedVepTarget,
    full_3d: Option<&'a FullBackboneGiant3d>,
    parsed: &'a [ParsedBatchVariant],
    plan: &'a GiantBatchWindowPlan,
}

fn stream_giant_sub_windows<S: VaultStorage>(
    stream: &GiantStreamContext<'_, S>,
    cache: &mut ChainVepCache,
    accums: &mut [GiantVariantAccum],
    sub_scored: &mut [Vec<bool>],
) -> (bool, bool) {
    let mut saw_3d = false;
    let mut saw_evo = false;
    for (win_idx, &(ws, we)) in stream.plan.sub_windows.iter().enumerate() {
        let win_res = &stream.resolved.residues[ws..we];
        let Ok(landscape) = build_window_landscape(
            stream.driver,
            stream.resolved,
            ws,
            we,
            win_res,
            stream.full_3d,
            cache,
        ) else {
            continue;
        };
        saw_3d |= landscape.has_3d();
        saw_evo |= landscape.has_evo();
        for (entry_idx, entry) in stream.parsed.iter().enumerate() {
            let subs = match &entry.plan {
                VariantEvalPlan::PureSubstitutions(s) => s.as_slice(),
                VariantEvalPlan::SingleIndelAndSubs { extra_subs, .. }
                    if !stream.plan.joint_indel_entry[entry_idx] =>
                {
                    extra_subs.as_slice()
                }
                _ => continue,
            };
            let assignments = &stream.plan.sub_window_assignments[entry_idx];
            let mut local_batch: Vec<(usize, u8)> = Vec::new();
            for (sub_i, &(pos0, alt)) in subs.iter().enumerate() {
                if assignments.get(sub_i).copied().flatten() == Some(win_idx) {
                    sub_scored[entry_idx][sub_i] = true;
                    local_batch.push((pos0 - ws, alt));
                }
            }
            if local_batch.is_empty() {
                continue;
            }
            if let Some(sc) = score_subs_on_landscape_nats(&landscape, &local_batch) {
                accums[entry_idx].add_sub_score(sc);
            } else {
                accums[entry_idx].abstained = true;
            }
        }
    }
    (saw_3d, saw_evo)
}

fn stream_giant_indel_windows<S: VaultStorage>(
    stream: &GiantStreamContext<'_, S>,
    cache: &mut ChainVepCache,
    accums: &mut [GiantVariantAccum],
) -> (bool, bool) {
    let mut saw_3d = false;
    let mut saw_evo = false;
    for ((ws, we), members) in &stream.plan.indel_windows {
        let win_res = &stream.resolved.residues[*ws..*we];
        let Ok(landscape) = build_window_landscape(
            stream.driver,
            stream.resolved,
            *ws,
            *we,
            win_res,
            stream.full_3d,
            cache,
        ) else {
            for &entry_idx in members {
                accums[entry_idx].abstained = true;
            }
            continue;
        };
        saw_3d |= landscape.has_3d();
        saw_evo |= landscape.has_evo();
        for &entry_idx in members {
            let VariantEvalPlan::SingleIndelAndSubs {
                del_start0,
                del_end0,
                ins_residues,
                extra_subs,
            } = &stream.parsed[entry_idx].plan
            else {
                continue;
            };
            let local_subs: Vec<(usize, u8)> = if stream.plan.joint_indel_entry[entry_idx] {
                extra_subs
                    .iter()
                    .map(|&(p, a)| (p.saturating_sub(*ws), a))
                    .collect()
            } else {
                Vec::new()
            };
            if let Some(sc) = score_indel_and_subs_on_landscape_nats(
                &landscape,
                del_start0.saturating_sub(*ws),
                del_end0.saturating_sub(*ws),
                ins_residues,
                &local_subs,
            ) {
                accums[entry_idx].add_indel_score(sc);
            } else {
                accums[entry_idx].abstained = true;
            }
        }
    }
    (saw_3d, saw_evo)
}

fn score_batch_giant_chain<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    resolved: &ResolvedVepTarget,
    parsed: Vec<ParsedBatchVariant>,
) -> anyhow::Result<VepScoreVariantsResponseDto> {
    let full_len = resolved.residues.len();
    let any_indels = parsed
        .iter()
        .any(|p| matches!(p.plan, VariantEvalPlan::SingleIndelAndSubs { .. }));
    let mut cache = ChainVepCache::with_p3d_and_policy(
        ctx.p3d_reader.clone(),
        ctx.tax_reader.clone(),
        AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
    );
    let full_3d = resolved.p3d.as_deref().and_then(|p3d| {
        build_full_backbone_giant_3d(
            &resolved.residues,
            p3d,
            ctx.p3d_reader.as_deref(),
            ctx.tax_reader.as_deref(),
            &mut cache,
            any_indels,
        )
    });
    let plan = plan_giant_batch_windows(full_len, &parsed);
    let mut accums: Vec<GiantVariantAccum> = (0..parsed.len())
        .map(|_| GiantVariantAccum::default())
        .collect();
    let mut sub_scored: Vec<Vec<bool>> = plan
        .sub_window_assignments
        .iter()
        .map(|a| vec![false; a.len()])
        .collect();
    let stream = GiantStreamContext {
        driver: ctx,
        resolved,
        full_3d: full_3d.as_ref(),
        parsed: &parsed,
        plan: &plan,
    };

    let (sub_3d, sub_evo) =
        stream_giant_sub_windows(&stream, &mut cache, &mut accums, &mut sub_scored);
    let (ind_3d, ind_evo) = stream_giant_indel_windows(&stream, &mut cache, &mut accums);
    let mut saw_3d = sub_3d || ind_3d;
    let mut saw_evo = sub_evo || ind_evo;
    if !saw_3d && !saw_evo {
        let probe_end = full_len.min(MAX_VEP_SEQ_LEN);
        if let Ok(probe) = build_window_landscape(
            ctx,
            resolved,
            0,
            probe_end,
            &resolved.residues[..probe_end],
            full_3d.as_ref(),
            &mut cache,
        ) {
            saw_3d = probe.has_3d();
            saw_evo = probe.has_evo();
        }
    }
    let regime = rollup_giant_window_regime(saw_3d, saw_evo).ok_or_else(|| {
        anyhow::anyhow!(
            "PVVEP08 could not evaluate giant chain '{}' ({full_len} aa): neither 3D backbone nor MSA homolog coverage resolved across any window",
            resolved.label
        )
    })?;

    let variants: Vec<VepScoredVariantDto> = parsed
        .into_iter()
        .enumerate()
        .map(|(entry_idx, entry)| {
            finalize_giant_variant_dto(
                entry,
                &accums[entry_idx],
                &sub_scored[entry_idx],
                saw_3d,
                saw_evo,
            )
        })
        .collect();
    let scored_count = variants
        .iter()
        .filter(|v| v.status == VepVariantScoreStatus::Scored)
        .count();
    let failed_count = variants.len().saturating_sub(scored_count);
    Ok(VepScoreVariantsResponseDto {
        target_label: resolved.label.clone(),
        seq_len: full_len,
        regime,
        score_unit: VEP_SCORE_UNIT_CALIBRATED_NATS.to_owned(),
        sigma_fused_nats: None,
        windowed_giant_chain: true,
        scored_count,
        failed_count,
        variants,
    })
}

fn finalize_giant_variant_dto(
    entry: ParsedBatchVariant,
    acc: &GiantVariantAccum,
    assigned: &[bool],
    saw_3d: bool,
    saw_evo: bool,
) -> VepScoredVariantDto {
    let ParsedBatchVariant {
        index,
        label,
        raw_spec,
        kind,
        plan,
        lock_hits,
    } = entry;
    match plan {
        VariantEvalPlan::WildType => VepScoredVariantDto {
            index,
            label,
            raw_spec,
            variant_kind: kind,
            status: VepVariantScoreStatus::Scored,
            total_delta_e: Some(0.0),
            additive_delta_e: Some(0.0),
            epistatic_delta_e: Some(0.0),
            struct3d_delta_e: saw_3d.then_some(0.0),
            evo_delta_e: saw_evo.then_some(0.0),
            lock_hits,
            error: None,
        },
        VariantEvalPlan::Failed { status, error } => VepScoredVariantDto {
            index,
            label,
            raw_spec,
            variant_kind: kind,
            status,
            total_delta_e: None,
            additive_delta_e: None,
            epistatic_delta_e: None,
            struct3d_delta_e: None,
            evo_delta_e: None,
            lock_hits,
            error: Some(error),
        },
        VariantEvalPlan::PureSubstitutions(_) => {
            if acc.abstained || acc.scored_parts == 0 || assigned.iter().any(|&a| !a) {
                return abstained_variant_dto(index, label, raw_spec, kind, lock_hits);
            }
            let total = acc.additive_nats + acc.epistatic_nats;
            VepScoredVariantDto {
                index,
                label,
                raw_spec,
                variant_kind: kind,
                status: VepVariantScoreStatus::Scored,
                total_delta_e: Some(f64_to_clean_f32(total)),
                additive_delta_e: Some(f64_to_clean_f32(acc.additive_nats)),
                epistatic_delta_e: Some(f64_to_clean_f32(acc.epistatic_nats)),
                struct3d_delta_e: acc.struct3d_nats.map(f64_to_clean_f32),
                evo_delta_e: acc.evo_nats.map(f64_to_clean_f32),
                lock_hits,
                error: None,
            }
        }
        VariantEvalPlan::SingleIndelAndSubs { .. } => {
            if acc.abstained || acc.scored_parts == 0 || assigned.iter().any(|&a| !a) {
                return abstained_variant_dto(index, label, raw_spec, kind, lock_hits);
            }
            let total = acc.additive_nats + acc.epistatic_nats;
            VepScoredVariantDto {
                index,
                label,
                raw_spec,
                variant_kind: kind,
                status: VepVariantScoreStatus::Scored,
                total_delta_e: Some(f64_to_clean_f32(total)),
                additive_delta_e: Some(f64_to_clean_f32(acc.additive_nats)),
                epistatic_delta_e: Some(f64_to_clean_f32(acc.epistatic_nats)),
                struct3d_delta_e: None,
                evo_delta_e: None,
                lock_hits,
                error: None,
            }
        }
    }
}

// =============================================================================
// Unit & Integration Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::BackboneResidueAtoms;
    use pvault_core::biophysics::pvvep::{
        PvvlLandscapeView, SyntheticPvvep08Spec, build_synthetic_pvvep08_buf,
    };
    use pvault_core::types::{CofactorCode, Residue, StructureSource};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::StoredEnsemble3D;

    fn load_synthetic_pvvep08_model(dir: &std::path::Path) -> Arc<MappedPvvepModel> {
        let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
            s3d_hidden_dim: 16,
            evo_hidden_dim: 16,
            s3d_num_layers: 1,
            evo_num_layers: 1,
            evo_hopfield_rank: 2,
            ..SyntheticPvvep08Spec::default()
        });
        let path = dir.join("test_rm181.pvvep");
        std::fs::write(&path, buf.as_bytes()).expect("write test model");
        Arc::new(MappedPvvepModel::open(&path).expect("open MappedPvvepModel"))
    }

    fn helical_pdb_text(seq: &str, chain: char) -> String {
        use std::fmt::Write as _;
        let mut out = String::from("EXPDTA    X-RAY DIFFRACTION\n");
        let mut serial = 1usize;
        for (i, ch) in seq.chars().enumerate() {
            let res3 = match ch {
                'C' => "CYS",
                'D' => "ASP",
                'E' => "GLU",
                'F' => "PHE",
                'G' => "GLY",
                'H' => "HIS",
                'I' => "ILE",
                'K' => "LYS",
                'L' => "LEU",
                'M' => "MET",
                'N' => "ASN",
                'P' => "PRO",
                'Q' => "GLN",
                'R' => "ARG",
                'S' => "SER",
                'T' => "THR",
                'V' => "VAL",
                'W' => "TRP",
                'Y' => "TYR",
                _ => "ALA",
            };
            #[expect(clippy::cast_precision_loss, reason = "small test residue index")]
            let t = i as f32;
            let angle = t * 1.745;
            let r = 2.3_f32;
            let z = t * 1.5;
            let ca_x = r * angle.cos();
            let ca_y = r * angle.sin();
            let atoms = [
                ("N  ", ca_x - 0.8, ca_y - 0.6, z - 0.5),
                ("CA ", ca_x, ca_y, z),
                ("C  ", ca_x + 0.8, ca_y + 0.5, z + 0.5),
                ("O  ", ca_x + 1.4, ca_y + 0.9, z + 0.8),
            ];
            for (name, x, y, az) in atoms {
                let _ = writeln!(
                    out,
                    "ATOM  {serial:5}  {name} {res3} {chain}{res_num:4}    {x:8.3}{y:8.3}{az:8.3}  1.00 20.00           C",
                    res_num = i + 1
                );
                serial += 1;
            }
        }
        out.push_str("END\n");
        out
    }

    fn make_synthetic_p3d_with_disulfide_and_zn(residues: &[Residue]) -> PrecomputedCluster3d {
        let l = residues.len();
        let mut atoms = Vec::with_capacity(l);
        for i in 0..l {
            #[expect(clippy::cast_precision_loss, reason = "test len")]
            let x = (i as f32) * 3.8;
            let (ca, cb) = if i == 4 {
                ([0.0, 0.0, 0.0], [1.5, 0.0, 0.0])
            } else if i == 20 {
                ([5.4, 0.0, 0.0], [3.9, 0.0, 0.0])
            } else {
                (
                    [
                        x + 10.0,
                        (i as f32 * 0.4).sin() * 2.5,
                        (i as f32 * 0.3).cos() * 2.5,
                    ],
                    [
                        x + 10.0,
                        (i as f32 * 0.4).sin() * 2.5 + 1.5,
                        (i as f32 * 0.3).cos() * 2.5,
                    ],
                )
            };
            atoms.push(BackboneResidueAtoms {
                n: [ca[0] - 1.2, ca[1], ca[2]],
                ca,
                c: [ca[0] + 1.2, ca[1], ca[2]],
                o: [ca[0] + 1.5, ca[1] + 1.0, ca[2]],
                cb,
            });
        }
        let state0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian_with_gaps(
            residues,
            &atoms,
            None,
            &[],
        )
        .expect("state0");
        let resolved = ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::InlineStructure,
            structure_source: Some(StructureSource::WwPdb),
            license: None,
            chain_residues: residues.to_vec(),
            ensemble: StoredEnsemble3D {
                state0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: None,
            full_chain_len: Some(u16::try_from(l).expect("u16 len")),
            termini: pvault_core::types::SequenceTermini::default(),
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: None,
            mean_b_factor: Some(20.0),
            resolution_angstroms: Some(1.8),
            primary_accession: Some("SYNTH_A".to_owned()),
            secondary_accession: None,
            bound_cofactors: vec![CofactorCode::from_ascii_const(b"ZN")],
            cofactor_contact_positions: vec![10, 12],
            ligand_contacts: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        };
        PrecomputedCluster3d::new(residues.to_vec(), resolved, atoms)
    }

    #[test]
    fn functional_site_locks_and_site_constraints_roundtrip() {
        let mut seq: Vec<Residue> =
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAA"
                .bytes()
                .map(|b| Residue::from_ascii(b).expect("canonical"))
                .collect();
        seq[4] = Residue::C;
        seq[20] = Residue::C;
        let p3d = make_synthetic_p3d_with_disulfide_and_zn(&seq);
        let locks = extract_functional_site_locks(&seq, Some(&p3d), None, None);

        assert_ne!(
            locks.per_residue_mask[4] & FunctionalLockBits::INTRACHAIN_DISULFIDE.bits(),
            0
        );
        assert_ne!(
            locks.per_residue_mask[20] & FunctionalLockBits::INTRACHAIN_DISULFIDE.bits(),
            0
        );
        assert_ne!(
            locks.per_residue_mask[10] & FunctionalLockBits::COFACTOR_METAL_CONTACT.bits(),
            0
        );
        assert_ne!(
            locks.per_residue_mask[12] & FunctionalLockBits::COFACTOR_METAL_CONTACT.bits(),
            0
        );

        let wt_aa: Vec<u8> = seq.iter().map(|r| r.as_u8()).collect();
        let constraints = locks.to_site_constraints(&wt_aa);
        assert_eq!(constraints[4], SiteConstraint::Locked);
        assert_eq!(constraints[10], SiteConstraint::Locked);
        assert_eq!(constraints[12], SiteConstraint::Locked);
        assert_eq!(constraints[20], SiteConstraint::Locked);
        assert_eq!(constraints[0], SiteConstraint::AnyCanonical);
    }

    #[test]
    fn standalone_inline_pdb_landscape_pvvl01_and_batch_scoring_work_end_to_end() {
        use VepVariantScoreKind as K;
        use VepVariantScoreStatus as S;
        let tmp = tempfile::tempdir().expect("tempdir");
        let model = load_synthetic_pvvep08_model(tmp.path());
        let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
        let pdb = helical_pdb_text(seq, 'A');
        let ctx = VepDriverContext::<LocalMmapStorage>::standalone(&model, None);

        let res = VepLandscapeDriver::compute_landscape(
            &ctx,
            &VepLandscapeRequest {
                target: VepTargetInput::InlineStructure {
                    text: &pdb,
                    chain: Some("A"),
                },
                window: None,
                top_k_stabilizing: 5,
                top_k_couplings: 5,
                intent: ConstructCompartmentIntent::Cytosolic,
                host: None,
                staged_resolver: None,
            },
        )
        .expect("standalone 3D landscape");

        assert_eq!(res.regime, VepLandscapeRegime::Struct3dOnly);
        assert_eq!(res.wt_residues.len(), seq.len());
        assert!(res.gnm.has_gnm);
        assert!(res.gnm.valid_components >= 1);
        assert_eq!(res.gnm.msf.len(), seq.len());

        // Encode PVVL01 binary frame and validate exact scoring parity.
        let wire = res
            .encode_pvvl01(PvvlEncodeOptions::default())
            .expect("encode PVVL01");
        let view = PvvlLandscapeView::validate_and_view(wire.as_bytes()).expect("decode PVVL01");
        assert_eq!(view.seq_len(), seq.len());
        assert!(view.flags().has_gnm());
        assert!(view.flags().has_indel_params());

        let dto = res.to_response_dto(true);
        assert_eq!(dto.score_unit, VEP_SCORE_UNIT_CALIBRATED_NATS);
        assert_eq!(
            dto.matrices.as_ref().expect("matrices").fused_delta_e.len(),
            seq.len() * 20
        );

        // Batch score single, multi, deletion, insertion, truncation, and compound-indel rejection.
        let batch = VepLandscapeDriver::score_variants_batch(
            &ctx,
            VepTargetInput::InlineStructure {
                text: &pdb,
                chain: Some("A"),
            },
            &[
                "WT".to_owned(),
                "A1V".to_owned(),
                "A1V:C2S".to_owned(),
                "del10-12".to_owned(),
                "ins10_GG".to_owned(),
                "Y40*".to_owned(),
                "del5-7:ins20_GG".to_owned(),
                "Z1V".to_owned(),
                "K1V".to_owned(),
                "A999V".to_owned(),
            ],
            None,
        )
        .expect("batch score");

        assert!(!batch.windowed_giant_chain && batch.sigma_fused_nats.is_some());
        assert_eq!(batch.variants[0].total_delta_e, Some(0.0));
        let got: Vec<_> = batch
            .variants
            .iter()
            .map(|v| (v.variant_kind, v.status))
            .collect();
        assert_eq!(
            got,
            vec![
                (K::WildType, S::Scored),
                (K::SingleMissense, S::Scored),
                (K::MultiMutant, S::Scored),
                (K::Deletion, S::Scored),
                (K::Insertion, S::Scored),
                (K::Truncation, S::Scored),
                (K::Invalid, S::InvalidSpec),
                (K::Invalid, S::InvalidSpec),
                (K::Invalid, S::WtMismatch),
                (K::Invalid, S::OutOfBounds),
            ]
        );

        // Verify exact batch single-mutant parity with PVVL01 view (both total and struct3d pillar
        // strictly in calibrated physical nats, `INV-VEP-UNITS-HOMOGENEITY-6`).
        let pvvl_a1v = view.score_single_nats(0, Residue::V.as_u8()).expect("A1V");
        let batch_a1v = f64::from(batch.variants[1].total_delta_e.expect("A1V score"));
        let batch_s3d_a1v = f64::from(
            batch.variants[1]
                .struct3d_delta_e
                .expect("A1V struct3d nats"),
        );
        assert!((pvvl_a1v - batch_a1v).abs() < 1e-3);
        assert!(
            (pvvl_a1v - batch_s3d_a1v).abs() < 1e-3,
            "Struct3dOnly batch struct3d_delta_e ({batch_s3d_a1v}) must match calibrated nats ({pvvl_a1v})"
        );
    }

    #[test]
    fn giant_chain_landscape_windowing_and_batch_streaming_work_with_3d() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model = load_synthetic_pvvep08_model(tmp.path());
        let unit = "ACDEFGHIKLMNPQRSTVWY";
        let giant_seq: String = unit.repeat(130); // 2,600 aa > MAX_VEP_SEQ_LEN (2048)
        assert_eq!(giant_seq.len(), 2600);
        let pdb = helical_pdb_text(&giant_seq, 'A');
        let ctx = VepDriverContext::<LocalMmapStorage>::standalone(&model, None);

        // Unwindowed giant landscape must fail closed citing 2048 & window option.
        let err = VepLandscapeDriver::compute_landscape(
            &ctx,
            &VepLandscapeRequest {
                target: VepTargetInput::InlineStructure {
                    text: &pdb,
                    chain: Some("A"),
                },
                window: None,
                top_k_stabilizing: 3,
                top_k_couplings: 3,
                intent: ConstructCompartmentIntent::Cytosolic,
                host: None,
                staged_resolver: None,
            },
        )
        .err()
        .expect("giant unwindowed must fail closed");
        let msg = err.to_string();
        assert!(
            msg.contains("2048") && msg.contains("window_start_1"),
            "msg={msg}"
        );

        // Windowed giant landscape succeeds with exact full_seq_len provenance.
        let win_res = VepLandscapeDriver::compute_landscape(
            &ctx,
            &VepLandscapeRequest {
                target: VepTargetInput::InlineStructure {
                    text: &pdb,
                    chain: Some("A"),
                },
                window: Some(VepLandscapeWindow {
                    start_1based: 501,
                    len: 200,
                }),
                top_k_stabilizing: 3,
                top_k_couplings: 3,
                intent: ConstructCompartmentIntent::Cytosolic,
                host: None,
                staged_resolver: None,
            },
        )
        .expect("windowed giant landscape");
        assert_eq!(win_res.seq_len_check(), (200, 501, 2600));

        // Giant-chain batch scoring streams windows with full-backbone 3D projection.
        let batch = VepLandscapeDriver::score_variants_batch(
            &ctx,
            VepTargetInput::InlineStructure {
                text: &pdb,
                chain: Some("A"),
            },
            &[
                "A1V".to_owned(),
                "A1V:A2501V".to_owned(),
                "del10-12:A2501V".to_owned(),
                "del10-2100".to_owned(),
                "A2581*".to_owned(),
                "del10-12:ins500_GG".to_owned(),
            ],
            None,
        )
        .expect("giant batch score");

        assert!(batch.windowed_giant_chain);
        assert!(batch.sigma_fused_nats.is_none());
        assert_eq!(batch.regime, VepLandscapeRegime::Struct3dOnly);
        assert_eq!(batch.variants[0].status, VepVariantScoreStatus::Scored);
        assert_eq!(batch.variants[1].status, VepVariantScoreStatus::Scored);
        assert_eq!(batch.variants[2].status, VepVariantScoreStatus::Scored);
        assert_eq!(
            batch.variants[3].status,
            VepVariantScoreStatus::OversizedEdit
        );
        assert_eq!(batch.variants[4].status, VepVariantScoreStatus::Scored);
        assert_eq!(batch.variants[5].status, VepVariantScoreStatus::InvalidSpec);
        assert!(
            batch.variants[2].struct3d_delta_e.is_none() && batch.variants[2].evo_delta_e.is_none(),
            "delins variant must not emit substitution-only pillar scores"
        );
    }

    #[test]
    fn giant_chain_intra_window_straddling_double_mutant_preserves_epistasis() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model = load_synthetic_pvvep08_model(tmp.path());
        let giant_seq: String = "ACDEFGHIKLMNPQRSTVWY".repeat(130); // 2,600 aa
        let pdb = helical_pdb_text(&giant_seq, 'A');
        let ctx = VepDriverContext::<LocalMmapStorage>::standalone(&model, None);

        // Regression test (Fix 3): Intra-window multi-mutant straddling index 2048 must stay in a
        // single covering window (preserving exact Potts J_ij epistasis) even when an N-terminal
        // variant creates Window 0 [0..2048).
        let aa_2047 = giant_seq.as_bytes()[2046] as char; // 1-based 2047 (inside [0..2048))
        let aa_2049 = giant_seq.as_bytes()[2048] as char; // 1-based 2049 (outside [0..2048))
        let alt_2047 = if aa_2047 == 'A' { 'V' } else { 'A' };
        let alt_2049 = if aa_2049 == 'A' { 'V' } else { 'A' };
        let straddling_double = format!("{aa_2047}2047{alt_2047}:{aa_2049}2049{alt_2049}");
        let straddle_batch = VepLandscapeDriver::score_variants_batch(
            &ctx,
            VepTargetInput::InlineStructure {
                text: &pdb,
                chain: Some("A"),
            },
            &[
                "A1V".to_owned(),
                straddling_double.clone(),
                format!("{aa_2047}2047{alt_2047}"),
                format!("{aa_2049}2049{alt_2049}"),
            ],
            None,
        )
        .expect("straddling giant batch");
        assert_eq!(
            straddle_batch.variants[1].status,
            VepVariantScoreStatus::Scored
        );
        // Verify pre-assignment placed both sites of straddling_double into the exact same window.
        let giant_res: Vec<Residue> = giant_seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("canonical"))
            .collect();
        let empty_locks = FunctionalSiteLocks::default();
        let parsed_check: Vec<ParsedBatchVariant> = [
            "A1V".to_owned(),
            straddling_double,
            format!("{aa_2047}2047{alt_2047}"),
            format!("{aa_2049}2049{alt_2049}"),
        ]
        .iter()
        .enumerate()
        .map(|(i, s)| parse_batch_variant_entry(i, s, &giant_res, &empty_locks))
        .collect();
        let win_plan = plan_giant_batch_windows(giant_res.len(), &parsed_check);
        assert_eq!(win_plan.sub_window_assignments[1].len(), 2);
        assert!(win_plan.sub_window_assignments[1][0].is_some());
        assert_eq!(
            win_plan.sub_window_assignments[1][0], win_plan.sub_window_assignments[1][1],
            "intra-window straddling double mutant must be assigned jointly to one window"
        );
        assert!(
            straddle_batch.variants[1]
                .epistatic_delta_e
                .expect("epistatic")
                .abs()
                > 1e-6,
            "straddling double mutant at 2047:2049 must preserve non-zero pairwise J_ij epistasis"
        );
    }

    #[test]
    fn giant_chain_internal_insertion_boundary_flanks_prevent_false_terminal_abstention() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model = load_synthetic_pvvep08_model(tmp.path());
        let giant_seq: String = "ACDEFGHIKLMNPQRSTVWY".repeat(130); // 2,600 aa
        let pdb = helical_pdb_text(&giant_seq, 'A');
        let ctx = VepDriverContext::<LocalMmapStorage>::standalone(&model, None);

        let aa_101 = giant_seq.as_bytes()[100] as char;
        let aa_102 = giant_seq.as_bytes()[101] as char;
        let aa_2148 = giant_seq.as_bytes()[2147] as char;
        let alt_for = |wt: char| if wt == 'A' { 'V' } else { 'A' };
        // `ins100_GG` + sub at 2148: flanks [99..101) + pos 2147 => span 2049 > 2048 -> splits cleanly.
        let v_split_left = format!("ins100_GG:{aa_2148}2148{}", alt_for(aa_2148));
        // sub at 101 + `ins2148_GG`: pos 100 + flanks [2147..2149) => span 2049 > 2048 -> splits cleanly.
        let v_split_right = format!("{aa_101}101{}:ins2148_GG", alt_for(aa_101));
        // sub at 102 + `ins2148_GG`: pos 101 + flanks [2147..2149) => span 2048 <= 2048 -> joint [101..2149), local_ds=2047.
        let v_joint_boundary = format!("{aa_102}102{}:ins2148_GG", alt_for(aa_102));

        let batch = VepLandscapeDriver::score_variants_batch(
            &ctx,
            VepTargetInput::InlineStructure {
                text: &pdb,
                chain: Some("A"),
            },
            &[v_split_left, v_split_right, v_joint_boundary],
            None,
        )
        .expect("giant internal insertion boundary batch");

        for (idx, v) in batch.variants.iter().enumerate() {
            assert_eq!(
                v.status,
                VepVariantScoreStatus::Scored,
                "variant {idx} ({}) must not falsely abstain as terminal insertion",
                v.raw_spec
            );
            assert!(v.total_delta_e.is_some());
            assert!(v.struct3d_delta_e.is_none() && v.evo_delta_e.is_none());
        }
    }

    #[test]
    fn indel_epistemic_abstention_and_delins_unified_mdi_parity() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model = load_synthetic_pvvep08_model(tmp.path());
        let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
        let pdb = helical_pdb_text(seq, 'A');
        let ctx = VepDriverContext::<LocalMmapStorage>::standalone(&model, None);

        // 1. Terminal insertions (`ins0_GG` / `ins50_GG`) must abstain (`AbstainedUncovered`),
        //    while `delins` (`I9V:del10-12`) must match direct `UnifiedMdi` parity and omit
        //    substitution-only pillar scores.
        let batch = VepLandscapeDriver::score_variants_batch(
            &ctx,
            VepTargetInput::InlineStructure {
                text: &pdb,
                chain: Some("A"),
            },
            &[
                "ins0_GG".to_owned(),
                "ins50_GG".to_owned(),
                "K9V:del10-12".to_owned(),
                "del10-12:P13V".to_owned(),
            ],
            None,
        )
        .expect("batch");
        assert_eq!(
            batch.variants[0].status,
            VepVariantScoreStatus::AbstainedUncovered
        );
        assert_eq!(
            batch.variants[1].status,
            VepVariantScoreStatus::AbstainedUncovered
        );
        for v in [&batch.variants[2], &batch.variants[3]] {
            assert_eq!(v.status, VepVariantScoreStatus::Scored);
            assert_eq!(v.variant_kind, VepVariantScoreKind::Delins);
            assert!(v.struct3d_delta_e.is_none());
            assert!(v.evo_delta_e.is_none());
        }

        // Verify exact UnifiedMdi parity for `I9V:del10-12` (`span = (8, 12)`, `mut_span = b"V"`).
        let landscape_res = VepLandscapeDriver::compute_landscape(
            &ctx,
            &VepLandscapeRequest {
                target: VepTargetInput::InlineStructure {
                    text: &pdb,
                    chain: Some("A"),
                },
                window: None,
                top_k_stabilizing: 3,
                top_k_couplings: 3,
                intent: ConstructCompartmentIntent::Cytosolic,
                host: None,
                staged_resolver: None,
            },
        )
        .expect("landscape");
        let resolved = resolve_vep_target(
            &ctx,
            VepTargetInput::InlineStructure {
                text: &pdb,
                chain: Some("A"),
            },
            None,
        )
        .expect("resolve");
        let mut cache = ChainVepCache::with_p3d_and_policy(
            None,
            None,
            AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
        );
        let full_landscape = build_window_landscape(
            &ctx,
            &resolved,
            0,
            resolved.residues.len(),
            &resolved.residues,
            None,
            &mut cache,
        )
        .expect("full landscape");
        let bundle = full_landscape
            .analytical_3d
            .as_ref()
            .map(OwnedAnalyticalIndel3d::as_bundle);
        let expected_delins = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
            &landscape_res.fused,
            &landscape_res.wt_aa,
            (8, 12),
            b"V",
            bundle
                .as_ref()
                .map(|b| (full_landscape.ref_residues.as_slice(), b)),
        );
        let actual_delins = f64::from(batch.variants[2].total_delta_e.expect("delins score"));
        assert!(
            (expected_delins - actual_delins).abs() < 1e-4,
            "delins UnifiedMdi parity mismatch: expected={expected_delins}, actual={actual_delins}"
        );
    }

    #[test]
    fn indel_wholly_inside_unmodeled_3d_gap_abstains() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model = load_synthetic_pvvep08_model(tmp.path());
        let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
        let ctx = VepDriverContext::<LocalMmapStorage>::standalone(&model, None);
        let mut cache = ChainVepCache::with_p3d_and_policy(
            None,
            None,
            AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
        );

        let mut gapped_wt: Vec<Residue> = seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("canonical"))
            .collect();
        let mut p3d_full = make_synthetic_p3d_with_disulfide_and_zn(&gapped_wt);
        // Zero out atoms 20..24 via NaN coords so `coord_mask[20..24] == false` while keeping length.
        for a in &mut p3d_full.atoms0[20..24] {
            a.ca = [f32::NAN; 3];
            a.n = [f32::NAN; 3];
            a.c = [f32::NAN; 3];
            a.o = [f32::NAN; 3];
        }
        let gapped_target = ResolvedVepTarget {
            label: "GAPPED".to_owned(),
            residues: std::mem::take(&mut gapped_wt),
            p3d: Some(Arc::new(p3d_full)),
            primary_cluster_id: None,
            pinned_seq_id: None,
        };
        let gapped_landscape = build_window_landscape(
            &ctx,
            &gapped_target,
            0,
            gapped_target.residues.len(),
            &gapped_target.residues,
            None,
            &mut cache,
        )
        .expect("gapped landscape");
        assert!(
            score_indel_on_landscape_nats(&gapped_landscape, 20, 24, &[]).is_none(),
            "deletion wholly inside an unmodeled 3D gap must abstain"
        );
    }

    #[test]
    fn windowed_3d_projection_propagates_cofactor_blind_and_template_mismatch_masks() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model = load_synthetic_pvvep08_model(tmp.path());
        let ctx = VepDriverContext::<LocalMmapStorage>::standalone(&model, None);
        let mut template_seq: Vec<Residue> =
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAA"
                .bytes()
                .map(|b| Residue::from_ascii(b).expect("canonical"))
                .collect();
        // Place a real tetrahedral Zn-coordinating C2H2 motif at full-chain indices 24..=27 inside
        // window [20..70) so `compute_cofactor_blind_atom_mask` marks them genuinely cofactor-blind.
        template_seq[24] = Residue::C;
        template_seq[25] = Residue::C;
        template_seq[26] = Residue::H;
        template_seq[27] = Residue::H;
        let mut p3d = make_synthetic_p3d_with_disulfide_and_zn(&template_seq);
        p3d.resolved_3d.cofactor_contact_positions = vec![24, 25, 26, 27];
        // Introduce a template mismatch at full-chain position 30 (1-based 31) in query vs template.
        let mut query_seq = template_seq.clone();
        query_seq[30] = if query_seq[30] == Residue::W {
            Residue::A
        } else {
            Residue::W
        };

        let mut cache = ChainVepCache::with_p3d_and_policy(
            None,
            None,
            AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
        );
        let full_cofactor_mask = cache.cofactor_blind_atom_mask(&p3d);
        assert!(
            full_cofactor_mask[25],
            "fixture must produce a real full-backbone cofactor_blind atom at index 25"
        );

        let target = ResolvedVepTarget {
            label: "WIN_MASK_TEST".to_owned(),
            residues: query_seq,
            p3d: Some(Arc::new(p3d)),
            primary_cluster_id: None,
            pinned_seq_id: None,
        };
        let ws = 20usize;
        let we = 70usize;
        let win_landscape = build_window_landscape(
            &ctx,
            &target,
            ws,
            we,
            &target.residues[ws..we],
            None,
            &mut cache,
        )
        .expect("windowed landscape");

        assert!(
            win_landscape.is_site_cofactor_blind(25 - ws),
            "windowed 3D projection must propagate full-backbone cofactor_blind mask"
        );
        assert!(
            win_landscape.is_site_template_mismatch(30 - ws),
            "windowed 3D projection must propagate full-backbone template_mismatch mask"
        );
        assert!(
            score_subs_on_landscape_nats(&win_landscape, &[(30 - ws, Residue::V.as_u8())])
                .is_none(),
            "unbacked template_mismatch site on windowed Struct3dOnly landscape must abstain"
        );
    }

    #[test]
    fn rca9a_compensatory_pair_viability_gate_rejects_lethal_and_selects_viable() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let model = load_synthetic_pvvep08_model(tmp.path());
        let ctx = VepDriverContext::<LocalMmapStorage>::standalone(&model, None);
        let seq: Vec<Residue> =
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAA"
                .bytes()
                .map(|b| Residue::from_ascii(b).expect("canonical"))
                .collect();
        let p3d = make_synthetic_p3d_with_disulfide_and_zn(&seq);
        let target = ResolvedVepTarget {
            label: "RCA9A".to_owned(),
            residues: seq.clone(),
            p3d: Some(Arc::new(p3d)),
            primary_cluster_id: None,
            pinned_seq_id: None,
        };
        let mut cache = ChainVepCache::with_p3d_and_policy(
            None,
            None,
            AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
        );
        let mut landscape =
            build_window_landscape(&ctx, &target, 0, seq.len(), &seq, None, &mut cache)
                .expect("landscape");

        // Clear Hopfield rank contributions and set deterministic single-mutant energies
        // at edge (0, 1) (wt_0 = M = 10, wt_1 = K = 8).
        landscape.fused.evo = None;
        landscape.fused.fused_single_de_nats[0] = [-10.0; NUM_AA_CHANNELS];
        landscape.fused.fused_single_de_nats[1] = [-10.0; NUM_AA_CHANNELS];
        let wt0 = usize::from(landscape.wt_aa[0]);
        let wt1 = usize::from(landscape.wt_aa[1]);
        landscape.fused.fused_single_de_nats[0][wt0] = 0.0;
        landscape.fused.fused_single_de_nats[1][wt1] = 0.0;

        // Pair (a=0, b=0): lethal double-mutant (~-13.0 bits) despite strong +4.0 nat epistasis.
        landscape.fused.fused_single_de_nats[0][0] = -6.5;
        landscape.fused.fused_single_de_nats[1][0] = -6.5;
        let mut mat_lethal_only = [0.0_f32; 400];
        mat_lethal_only[0] = 4.0; // epi = +4.0 nats, total = -9.0 nats = -12.98 bits < -1.0
        assert!(
            best_compensatory_pair_for_edge(&landscape, 0, 1, 4.0, &mat_lethal_only).is_none(),
            "lethal pair (-13.0 bits) with positive epistasis must be rejected"
        );

        // Add viable rescued pair (a=1, b=1): ai = -1.0, bj = -1.0, epi = +1.5 nats => total = -0.5 nats (~-0.72 bits >= -1.0).
        landscape.fused.fused_single_de_nats[0][1] = -1.0;
        landscape.fused.fused_single_de_nats[1][1] = -1.0;
        let mut mat_mixed = mat_lethal_only;
        mat_mixed[NUM_AA_CHANNELS + 1] = 1.5;
        let best = best_compensatory_pair_for_edge(&landscape, 0, 1, 4.0, &mat_mixed)
            .expect("viable compensatory pair must be selected");
        assert_eq!((best.mut_i, best.mut_j), (1, 1));
        assert!(best.epistatic_nats > 0.0);
        assert!(best.total_nats >= COMPENSATORY_PAIR_MIN_TOTAL_NATS);

        // Viable pair with non-positive epistasis (epi <= 0.0) must still be rejected.
        landscape.fused.fused_single_de_nats[0][2] = 1.0;
        landscape.fused.fused_single_de_nats[1][2] = 1.0;
        let mat_non_pos_epi = [0.0_f32; 400];
        assert!(
            best_compensatory_pair_for_edge(&landscape, 0, 1, 1.0, &mat_non_pos_epi).is_none(),
            "viable pair with epi <= 0.0 must be rejected"
        );
    }

    #[test]
    fn w2b_rle_lock_hits_touched_only_and_slice_window_clamps_wt_aa() {
        let wt_residues: Vec<Residue> = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSY"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("res"))
            .collect();
        let cof_bit = FunctionalLockBits::COFACTOR_METAL_CONTACT.bits();
        let mut mask = vec![0u8; wt_residues.len()];
        // Lock KRAS-like P-loop 1-based 10..=18 (0-based 9..=17).
        for slot in &mut mask[9..=17] {
            *slot = cof_bit;
        }
        let locks = build_functional_locks_from_mask(&wt_residues, mask);
        assert_eq!(locks.locked_sites.len(), 1);
        assert_eq!(locks.locked_sites[0].start, 10);
        assert_eq!(locks.locked_sites[0].end, 18);
        assert!(locks.locked_sites[0].wt_aa.is_none());

        // Single-site G12D (0-based 11) must emit strictly touched-only 12..=12 with wt_aa == Some('G'),
        // NOT the enclosing 10..=18 span!
        let g12_hits = locks.hits_for_positions0(&[11], &wt_residues);
        assert_eq!(g12_hits.len(), 1);
        assert_eq!(g12_hits[0].start, 12);
        assert_eq!(g12_hits[0].end, 12);
        assert_eq!(g12_hits[0].wt_aa, Some('G'));
        assert_eq!(g12_hits[0].residue_count(), 1);

        // Contiguous multi-residue deletion touching 11..=13 (0-based 10, 11, 12) merges into 11..=13.
        let del_hits = locks.hits_for_positions0(&[12, 10, 11, 11], &wt_residues);
        assert_eq!(del_hits.len(), 1);
        assert_eq!(del_hits[0].start, 11);
        assert_eq!(del_hits[0].end, 13);
        assert!(del_hits[0].wt_aa.is_none());
        assert_eq!(del_hits[0].residue_count(), 3);

        // Window slicing [17..30) clamps 10..=18 down to single-residue 18..=18 and recomputes wt_aa!
        let sliced = locks.slice_window(17, 30, &wt_residues);
        assert_eq!(sliced.locked_sites.len(), 1);
        assert_eq!(sliced.locked_sites[0].start, 18);
        assert_eq!(sliced.locked_sites[0].end, 18);
        assert_eq!(
            sliced.locked_sites[0].wt_aa,
            Some(wt_residues[17].to_char())
        );
    }

    impl VepLandscapeResult {
        fn seq_len_check(&self) -> (usize, u32, u32) {
            (
                self.wt_residues.len(),
                self.window_start_1,
                self.full_seq_len,
            )
        }
    }
}
