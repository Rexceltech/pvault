//! Public Domain ADTs, Biophysical Threshold Constants, Zero-Copy Input Descriptors,
//! and Wire/JSON Summary DTOs for `pvault_3d::hse`.

use crate::nerf::BackboneResidueAtoms;
use core::num::NonZeroU16;
use pvault_core::types::{Construct, ModelAtomPos1, PolymerGapRun, Pos1, Residue, Span1};
use serde::{Deserialize, Serialize};

/// Maximum number of surface hotspots emitted in `SpatialConservationSummaryDto` (`INV-5.1`).
pub const MAX_REPORTED_HOTSPOTS: usize = 8;

/// Maximum number of exposed free cysteines or disulfide pairs reported inline (`INV-5.1`).
pub const MAX_REPORTED_CYS_AUDIT_ENTRIES: usize = 16;

/// Clade Shannon entropy threshold (in bits) separating conserved (`<= 1.2`) from variable (`> 1.2`) columns.
pub const HOTSPOT_ENTROPY_THRESHOLD_BITS: f32 = 1.20;

/// Outward upper-hemisphere $10.0\text{ \AA}$ $C_\alpha$ neighbor count threshold separating
/// solvent-exposed (`<= 10`) from buried core (`> 10`) residues.
pub const HOTSPOT_HSE_UP_THRESHOLD: u8 = 10;

/// Outward upper-hemisphere $10.0\text{ \AA}$ $C_\alpha$ neighbor count threshold (`<= 12`)
/// for solvent-exposed free-thiol cysteines and surface aggregation patches (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
pub const SURFACE_LIABILITY_HSE_UP_MAX: u8 = 12;

/// Minimum $8.0\text{ \AA}$ Spatial Aggregation Propensity (`SAP-8Å`, shifted Black & Mould 1991 scale)
/// score to flag a surface hydrophobic aggregation patch (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
pub const SAP_8A_PATCH_THRESHOLD: f32 = 0.85;

/// Tight native $C_\beta - C_\beta$ distance cutoff (`4.50 Å`) for an unconditional 3D disulfide bridge (`|i - j| >= 4`).
pub const DISULFIDE_CB_CUTOFF_A: f32 = 4.50;

/// Maximum `NeRF` v2 idealized $C_\beta - C_\beta$ distance (`5.30 Å`) for an orientation-verified
/// 3D disulfide bridge (`|i - j| >= 4`, $d_{C_\beta} < d_{C_\alpha} + 0.30\text{ \AA}$, and convergent
/// $\overrightarrow{C_\alpha C_\beta}$ vectors, `INV-3D-DISULFIDE-VECTOR-GEOM-1`).
pub const DISULFIDE_CB_NERF_MAX_A: f32 = 5.30;

/// Strict $C_\beta - C_\beta$ distance cutoff (`4.20 Å`) required when sequence separation is short
/// (`2 <= |i - j| <= 3`), preventing false disulfide pairing of `CXXC` $\text{Zn}^{2+}$-coordination motifs.
pub const DISULFIDE_CB_SHORT_SEP_MAX_A: f32 = 4.20;

/// Maximum $C_\alpha - C_\alpha$ distance (`6.50 Å`) for a 3D disulfide bridge (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
pub const DISULFIDE_CA_CUTOFF_A: f32 = 6.50;

/// Closed 4-variant domain ADT representing the `HSE-up × Clade Entropy (H)` protein-engineering
/// quadrant (`INV-HOTSPOT-QUADRANT-ADT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotspotQuadrant {
    /// Conserved ($H \le 1.2\text{ bits}$) + Solvent-Exposed ($\text{HSE}_{\text{up}} \le 10$):
    /// active-site pocket, catalytic triad, or protein-protein interaction (PPI) binding patch (`#f43f5e`).
    SurfaceHotspot = 1,
    /// Conserved ($H \le 1.2\text{ bits}$) + Buried ($\text{HSE}_{\text{up}} > 10$):
    /// hydrophobic folding scaffold (`#6366f1`, unsafe to mutate).
    BuriedCore = 2,
    /// Variable ($H > 1.2\text{ bits}$) + Solvent-Exposed ($\text{HSE}_{\text{up}} \le 10$):
    /// safe surface target for affinity maturation, solubility, or de-immunization (`#10b981`).
    SurfaceMutable = 3,
    /// Variable ($H > 1.2\text{ bits}$) + Buried ($\text{HSE}_{\text{up}} > 10$):
    /// epistatically coupled interior packing site (`#f59e0b`).
    BuriedVariable = 4,
}

const _: () = assert!(core::mem::size_of::<HotspotQuadrant>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HotspotQuadrant>>() == 1);

impl HotspotQuadrant {
    /// Classifies a residue from its clade Shannon entropy $H$ (bits) and outward upper-hemisphere
    /// $10.0\text{ \AA}$ neighbor count $\text{HSE}_{\text{up}}$.
    #[inline]
    #[must_use]
    pub fn classify(shannon_entropy_bits: f32, hse_up: u8) -> Self {
        let is_conserved = shannon_entropy_bits <= HOTSPOT_ENTROPY_THRESHOLD_BITS;
        let is_exposed = hse_up <= HOTSPOT_HSE_UP_THRESHOLD;
        match (is_conserved, is_exposed) {
            (true, true) => Self::SurfaceHotspot,
            (true, false) => Self::BuriedCore,
            (false, true) => Self::SurfaceMutable,
            (false, false) => Self::BuriedVariable,
        }
    }

    /// Classifies a residue using its 3D-pooled $8.0\text{ \AA}$ spatial neighborhood entropy
    /// $\bar{H}_{8\text{\AA}}$ (`contact_entropy_8a`), falling back to 1D `shannon_entropy_bits`
    /// only when the residue has zero spatial neighbors in the $8.0\text{ \AA}$ sphere (`coord_8a == 0`).
    #[inline]
    #[must_use]
    pub fn classify_pooled(
        contact_entropy_8a: f32,
        shannon_entropy_bits: f32,
        coord_8a: u8,
        hse_up: u8,
    ) -> Self {
        let effective_entropy = if coord_8a > 0 && contact_entropy_8a.is_finite() {
            contact_entropy_8a
        } else {
            shannon_entropy_bits
        };
        Self::classify(effective_entropy, hse_up)
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn from_u8_lossy(raw: u8) -> Self {
        match raw {
            1 => Self::SurfaceHotspot,
            2 => Self::BuriedCore,
            4 => Self::BuriedVariable,
            _ => Self::SurfaceMutable,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SurfaceHotspot => "surface_hotspot",
            Self::BuriedCore => "buried_core",
            Self::SurfaceMutable => "surface_mutable",
            Self::BuriedVariable => "buried_variable",
        }
    }

    /// Returns the RGBA color (`[f32; 4]`) for `Mode 14: 3D Hotspot Quadrants (HSE × H)`.
    #[inline]
    #[must_use]
    pub const fn rgba(self) -> [f32; 4] {
        match self {
            // Crimson-Rose (#f43f5e)
            Self::SurfaceHotspot => [0.957, 0.247, 0.369, 1.0],
            // Royal Indigo (#6366f1)
            Self::BuriedCore => [0.388, 0.400, 0.945, 1.0],
            // Emerald-Teal (#10b981)
            Self::SurfaceMutable => [0.063, 0.725, 0.506, 1.0],
            // Warm Amber (#f59e0b)
            Self::BuriedVariable => [0.961, 0.620, 0.043, 1.0],
        }
    }
}

/// Closed 4-variant domain ADT classifying the 3D structural redox/coordination state of a Cysteine residue
/// (`1 byte`, non-zero niche, `INV-CYS-DISULFIDE-EXPOSED-3D-1`, `INV-WAVE3-METAL-COORD-3D-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CysRedoxState {
    /// Paired in a structural disulfide bridge ($d(C_{\beta,i}, C_{\beta,j}) \le 4.80\text{ \AA}$ and $d(C_{\alpha,i}, C_{\alpha,j}) \le 6.50\text{ \AA}$, $|i - j| \ge 2$).
    DisulfideBridged = 1,
    /// Unpaired free thiol buried inside the hydrophobic core ($\text{HSE}_{\text{up}} > 12$).
    BuriedFreeThiol = 2,
    /// Unpaired solvent-exposed free thiol ($\text{HSE}_{\text{up}} \le 12$): high intermolecular scrambling/oxidation risk.
    ExposedFreeThiol = 3,
    /// Coordinated in a tetrahedral 3- or 4-ligand `{Cys, His}` structural metal cluster ($\text{Zn}^{2+}$ / $\text{Fe}$-$\text{S}$).
    MetalCoordinated = 4,
}

const _: () = assert!(core::mem::size_of::<CysRedoxState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CysRedoxState>>() == 1);

impl CysRedoxState {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DisulfideBridged => "disulfide_bridged",
            Self::BuriedFreeThiol => "buried_free_thiol",
            Self::ExposedFreeThiol => "exposed_free_thiol",
            Self::MetalCoordinated => "metal_coordinated",
        }
    }
}

/// Verified 3D disulfide bridge pair (`Cys_i - Cys_j`, `INV-CYS-DISULFIDE-EXPOSED-3D-1`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct DisulfideCysPairDto<S = Construct> {
    pub res_i_1based: Pos1<S>,
    pub res_j_1based: Pos1<S>,
    pub cb_distance_a: f32,
    pub ca_distance_a: f32,
}

/// Unpaired, solvent-exposed free-thiol cysteine (`-SH`, `hse_up <= 12`, `INV-CYS-DISULFIDE-EXPOSED-3D-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct ExposedFreeCysDto<S = Construct> {
    pub residue_1based: Pos1<S>,
    pub hse_up: u8,
    pub coord_8a: u8,
}

/// Solvent-exposed hydrophobic patch residue with elevated $8.0\text{ \AA}$ Spatial Aggregation Propensity (`SAP-8Å >= 0.85`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct SurfaceAggregationPatchDto<S = Construct> {
    pub residue_1based: Pos1<S>,
    pub residue: char,
    pub sap_8a: f32,
    pub hse_up: u8,
}

/// Minimum magnitude of the $8.0\text{ \AA}$ Debye-Hückel screened electrostatic potential (`|\Phi_i| >= 1.50`)
/// required to flag a solvent-exposed (`HSE-up <= 12`) acidic or basic surface patch (`RM-116`).
pub const ELECTROSTATIC_PATCH_PHI_THRESHOLD: f32 = 1.50;

/// Closed 2-variant domain ADT representing the polarity of a 3D electrostatic surface patch
/// (`1 byte`, non-zero niche, `INV-NICHE-1B`, `RM-116`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElectrostaticPatchPolarity {
    /// Clustered basic patch (`Lys`/`Arg`/`His`, `Phi_i >= +1.50`): risk of non-specific polyanion/heparin/DNA binding.
    Positive = 1,
    /// Clustered acidic patch (`Asp`/`Glu`, `Phi_i <= -1.50`): localized negative surface potential.
    Negative = 2,
}

const _: () = assert!(core::mem::size_of::<ElectrostaticPatchPolarity>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ElectrostaticPatchPolarity>>() == 1);

impl ElectrostaticPatchPolarity {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Positive => "positive",
            Self::Negative => "negative",
        }
    }
}

/// Solvent-exposed 3D electrostatic surface patch residue (`|\Phi_i| >= 1.50`, `HSE-up <= 12`, `RM-116`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct ElectrostaticPatchDto<S = Construct> {
    pub residue_1based: Pos1<S>,
    pub residue: char,
    pub potential_phi: f32,
    pub polarity: ElectrostaticPatchPolarity,
    pub hse_up: u8,
}

/// Closed sum type specifying the `PROPKA-lite` titratable reference domain (`INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`).
#[derive(Copy, Clone, Debug, Default)]
pub enum PropkaDomainSpec<'a> {
    /// Titrates all residues across `0..atoms.len()` (default for standalone 3D callers).
    #[default]
    FullAtomChain,
    /// Suppresses `isoelectric_point_3d` (`None`) when modeled atoms cover $< 80\%$ of the
    /// construct's post-cleavage `mature_slice`.
    InsufficientCoverage,
    /// Titrates mapped `atom_in_mature_mask` positions (`0..atoms.len()`) together with any
    /// unmodeled `mature_slice` residues (`unmodeled_mature_residues`) at unshifted 1D baseline $\text{p}K_{a,0}$.
    MatureConstructSlice {
        atom_in_mature_mask: &'a [bool],
        unmodeled_mature_residues: &'a [Residue],
    },
}

/// Modality-pure per-residue 3D coordinate quality track (`RM-120`, `INV-P3D-PER-RESIDUE-CONFIDENCE`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PerResidue3dQuality<'a> {
    /// Unannotated structure (e.g. Solution NMR ensemble or coordinate-only model).
    #[default]
    Unannotated,
    /// Predicted structure per-residue `pLDDT` (`0..=100`, higher = more confident; `< 50` = disordered).
    PredictedPlddt(&'a [u8]),
    /// Experimental structure per-residue crystallographic / cryo-EM `0.5 Å²` half-step $B$-factor
    /// (`0` = unannotated/zero-occupancy residue; `1..=255` = `0.5..=127.5 Å²`, higher = more mobile).
    ExperimentalHalfBFactor(&'a [u8]),
}

impl<'a> PerResidue3dQuality<'a> {
    /// Constructs a modality-pure quality track directly from `AnchoredTorsionFrame::quality_q`
    /// (`Vec::new()` maps cleanly to [`Self::Unannotated`]).
    #[inline]
    #[must_use]
    pub const fn from_quality_q(is_experimental: bool, quality_q: &'a [u8]) -> Self {
        if quality_q.is_empty() {
            Self::Unannotated
        } else if is_experimental {
            Self::ExperimentalHalfBFactor(quality_q)
        } else {
            Self::PredictedPlddt(quality_q)
        }
    }

    /// Returns `true` when residue `idx` is explicitly annotated as low-confidence/disordered
    /// (`PredictedPlddt < 50`) or mobile crystal loop (`z > 3.5 && B >= 80.0 Å²`).
    #[inline]
    #[must_use]
    pub fn is_mobile_or_disordered_at(self, exp_z_scores: Option<&[f32]>, idx: usize) -> bool {
        match self {
            Self::Unannotated => false,
            Self::PredictedPlddt(ps) => ps.get(idx).copied().is_some_and(|p| p < 50),
            Self::ExperimentalHalfBFactor(qs) => {
                let q = qs.get(idx).copied().unwrap_or(0);
                if q == 0 {
                    false
                } else {
                    let b_ang = f32::from(q) * 0.5;
                    let z = exp_z_scores
                        .and_then(|zs| zs.get(idx).copied())
                        .unwrap_or(0.0);
                    z > 3.5 && b_ang >= 80.0
                }
            }
        }
    }

    /// Returns `true` when residue `idx` is structured (`PredictedPlddt >= 50`, non-mobile
    /// `ExperimentalHalfBFactor`, or `Unannotated`).
    #[inline]
    #[must_use]
    pub fn is_structured_at(self, exp_z_scores: Option<&[f32]>, idx: usize) -> bool {
        !self.is_mobile_or_disordered_at(exp_z_scores, idx)
    }

    /// Returns `true` when residue `idx` belongs to a high-confidence globular fold
    /// (`PredictedPlddt >= 70`, non-mobile `ExperimentalHalfBFactor` excluding `z > 3.5 && B >= 80.0 Å²`,
    /// or `Unannotated` experimental NMR backbone) for multi-globule DOMAK 3D segmentation.
    #[inline]
    #[must_use]
    pub fn is_globular_structured_at(self, exp_z_scores: Option<&[f32]>, idx: usize) -> bool {
        match self {
            Self::Unannotated => true,
            Self::PredictedPlddt(ps) => ps.get(idx).copied().is_none_or(|p| p >= 70),
            Self::ExperimentalHalfBFactor(_) => !self.is_mobile_or_disordered_at(exp_z_scores, idx),
        }
    }
}

/// Computes Carugo & Argos (1997) within-chain normalized $B'$-factor $z$-scores
/// (`z_i = (B_i - mu_B) / sigma_B`) strictly over the positive subset (`q_i >= 1`,
/// `B_i = 0.5 * q_i` in square angstroms).
///
/// Guards against short or artificially flat temperature-factor chains (`pos_count < 10` or
/// `sigma_B < 1.0` square angstroms) by returning `0.0` across all residues, and assigns `z_i = 0.0`
/// to unannotated/zero-occupancy `q_i == 0` residues.
#[must_use]
pub fn compute_experimental_bfactor_z_scores(half_bfactors: &[u8], len: usize) -> Vec<f32> {
    let mut z_scores = vec![0.0_f32; len];
    let limit = len.min(half_bfactors.len());
    let mut sum_b = 0.0_f64;
    let mut pos_count = 0usize;
    for &q in &half_bfactors[..limit] {
        if q >= 1 {
            sum_b += f64::from(q) * 0.5;
            pos_count += 1;
        }
    }
    if pos_count < 10 {
        return z_scores;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "Chain length pos_count <= 65535 < 2^53 is exact in IEEE-754 f64 mantissa"
    )]
    let inv_n = 1.0 / (pos_count as f64);
    let mean_b = sum_b * inv_n;
    let mut var_sum = 0.0_f64;
    for &q in &half_bfactors[..limit] {
        if q >= 1 {
            let diff = f64::from(q) * 0.5 - mean_b;
            var_sum += diff * diff;
        }
    }
    let std_b = (var_sum * inv_n).sqrt();
    if std_b < 1.0 {
        return z_scores;
    }
    let inv_std = 1.0 / std_b;
    for (z_out, &q) in z_scores[..limit].iter_mut().zip(&half_bfactors[..limit]) {
        if q >= 1 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "q in 1..=255 gives B_i in 0.5..=127.5 and std_b >= 1.0, so |z_i| <= 127.0 fits cleanly in finite f32"
            )]
            {
                *z_out = ((f64::from(q) * 0.5 - mean_b) * inv_std) as f32;
            }
        }
    }
    z_scores
}

/// Coordinate-frame projection mode for 1-based residue positions emitted inside
/// [`SpatialConservationSummaryDto`] (`INV-GEOM-COORD-PROJECTION-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HseCoordinateMode {
    /// Dense `1..=atoms.len()` `ModelAtomPos1` (`atom_idx0 + 1`), used by `evaluate_construct`
    /// so downstream construct-to-atom projections never double-step internal polymer gaps.
    #[default]
    DenseModelAtom1Based,
    /// Canonical polymer-rebased 1-based coordinate `origin_0based + polymer_offset_0based(gap_runs, atom_idx0) + 1`,
    /// used by `Geometry3dReportDto` so all 6 spatial conservation residue lists align with `canonical_span`.
    PolymerRebased { origin_0based: u16 },
}

impl HseCoordinateMode {
    /// Maps a `0-based` `ModelAtomIdx0` (`0..atoms.len()`) into the active 1-based output frame (`>= 1`).
    #[inline]
    #[must_use]
    pub fn atom_to_pos_1based(self, canon_gap_runs: &[PolymerGapRun], atom_idx0: usize) -> u16 {
        match self {
            Self::DenseModelAtom1Based => super::saturating_1based_u16(atom_idx0),
            Self::PolymerRebased { origin_0based } => {
                let poly_off =
                    pvault_core::types::polymer_offset_0based_slice(canon_gap_runs, atom_idx0);
                let poly_u16 = u16::try_from(poly_off).unwrap_or(u16::MAX);
                origin_0based.saturating_add(poly_u16).saturating_add(1)
            }
        }
    }

    /// Maps `atom_idx0` into a validated non-zero [`ModelAtomPos1`] witness (`>= 1`).
    #[inline]
    #[must_use]
    pub fn atom_to_pos1(self, canon_gap_runs: &[PolymerGapRun], atom_idx0: usize) -> ModelAtomPos1 {
        let raw = self.atom_to_pos_1based(canon_gap_runs, atom_idx0);
        Pos1::from_nonzero(NonZeroU16::new(raw).unwrap_or(NonZeroU16::MIN))
    }
}

/// Cohesive borrowed input descriptor for [`super::compute_spatial_conservation_hse_sap_with_input`] (`RM-116`,
/// `INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`, `INV-P3D-PER-RESIDUE-CONFIDENCE`, `INV-GEOM-COORD-PROJECTION-1`).
///
/// Every slice is strictly indexed in 3D atom coordinate space (`0..atoms.len()`).
#[derive(Copy, Clone, Debug)]
pub struct HseSapInput<'a> {
    pub atoms: &'a [BackboneResidueAtoms],
    pub residues: Option<&'a [Residue]>,
    pub col_entropies: Option<&'a [f32]>,
    pub quality_track: PerResidue3dQuality<'a>,
    pub quaternary_interface_mask: Option<&'a [bool]>,
    pub topology_exclude_mask: Option<&'a [bool]>,
    pub dipole_exclude_mask: Option<&'a [bool]>,
    pub motif_metal_ligand_mask: Option<&'a [bool]>,
    pub motif_binuclear_ligand_mask: Option<&'a [bool]>,
    pub propka_domain: PropkaDomainSpec<'a>,
    pub cropped_propka_domain: PropkaDomainSpec<'a>,
    pub polymer_gap_runs: &'a [PolymerGapRun],
    pub coord_mode: HseCoordinateMode,
}

impl<'a> HseSapInput<'a> {
    #[inline]
    #[must_use]
    pub const fn new(atoms: &'a [BackboneResidueAtoms]) -> Self {
        Self {
            atoms,
            residues: None,
            col_entropies: None,
            quality_track: PerResidue3dQuality::Unannotated,
            quaternary_interface_mask: None,
            topology_exclude_mask: None,
            dipole_exclude_mask: None,
            motif_metal_ligand_mask: None,
            motif_binuclear_ligand_mask: None,
            propka_domain: PropkaDomainSpec::FullAtomChain,
            cropped_propka_domain: PropkaDomainSpec::InsufficientCoverage,
            polymer_gap_runs: &[],
            coord_mode: HseCoordinateMode::DenseModelAtom1Based,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn atom_pos1(&self, atom_idx0: usize) -> ModelAtomPos1 {
        self.coord_mode
            .atom_to_pos1(self.polymer_gap_runs, atom_idx0)
    }
}

/// Maximum number of PROSS/FuncLib surface-solubilizing rescue mutations emitted inline (`INV-5.1`).
pub const MAX_REPORTED_PROSS_MUTATIONS: usize = 6;

/// Maximum number of SERP surface-entropy reduction crystallization patches emitted inline (`INV-5.1`).
pub const MAX_REPORTED_SERP_PATCHES: usize = 4;

/// Self-contained per-residue evolutionary conservation and protection prior passed from
/// `pvault-query` into `pvault-3d::hse` (`E16` PROSS & `E18` SERP) without creating a crate cycle.
#[derive(Copy, Clone, Debug)]
pub struct ResidueEvolutionaryPrior {
    /// 1-based residue index in the evaluated user construct (`None` if unmapped or cropped out;
    /// `size_of::<Option<ConstructPos1>>() == 2` via `NonZeroU16` niche).
    pub construct_pos: Option<pvault_core::types::ConstructPos1>,
    /// Wild-type amino acid at this position in the construct.
    pub wt_residue: Residue,
    /// Per-amino-acid evolutionary log-odds (`log2(p_mut / p_wt)`) indexed by canonical `Residue` (`0..20`).
    pub aa_log2_odds: [f32; 20],
    /// Rounded homolog frequency percentage (`0..=100%`) for each canonical `Residue` (`0..20`).
    pub aa_freq_pct: [u8; 20],
    /// MSA column Shannon entropy in bits (`0.0..=4.322`).
    pub shannon_entropy_bits: f32,
    /// Non-gap MSA column occupancy (`0.0..=1.0`; `1.0 - occupancy` is loop indel fraction).
    pub occupancy: f32,
    /// `true` if this residue is a catalytic active-site residue, disulfide cysteine, or ligand contact.
    pub is_protected_site: bool,
    /// `true` if backed by a multi-sequence homolog alignment column.
    pub has_msa_coverage: bool,
}

impl Default for ResidueEvolutionaryPrior {
    #[inline]
    fn default() -> Self {
        Self {
            construct_pos: None,
            wt_residue: Residue::A,
            aa_log2_odds: [0.0; 20],
            aa_freq_pct: [0; 20],
            shannon_entropy_bits: 0.0,
            occupancy: 1.0,
            is_protected_site: false,
            has_msa_coverage: false,
        }
    }
}

/// Evolutionarily tolerated surface-solubilizing point mutation (`E16`, Goldenzweig et al. 2016 PROSS)
/// targeting a solvent-exposed hydrophobic aggregation patch (`SAP-8Å >= 1.25`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct ProssRescueMutationDto<S = Construct> {
    /// 1-based position in coordinate frame `S` (`Construct` by default).
    pub position_1based: Pos1<S>,
    /// Wild-type hydrophobic surface residue (`L, I, V, F, Y, W, M`).
    pub wt_aa: char,
    /// Proposed evolutionarily permitted polar/charged substitution (`D, E, K, R, N, Q, S, T, H`).
    pub target_aa: char,
    /// Wild-type $8.0\text{ \AA}$ Spatial Aggregation Propensity (`SAP-8Å`).
    pub wt_sap_8a: f32,
    /// Predicted direct $\Delta\text{SAP}_{8\text{\AA}}$ reduction (`< 0.0`) upon substitution.
    pub predicted_delta_sap_8a: f32,
    /// Homolog PSSM log-odds (`log2(p_mut / p_wt) >= 0.0`).
    pub pssm_log2_odds: f32,
    /// Empirical homolog frequency (`0..=100%`) of `target_aa` at this MSA column.
    pub homolog_freq_pct: u8,
    /// MSA column Shannon entropy in bits.
    pub shannon_entropy_bits: f32,
}

/// Surface conformational-entropy reduction crystallization patch (`E18`, Derewenda 2004/2011 SERP)
/// with Trevino-Derewenda (2007) local `SAP-8Å` solubility guarding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct SerpPatchDto<S = Construct> {
    /// 1-based closed residue span in coordinate frame `S` (`Construct` by default).
    pub span: Span1<S>,
    /// Wild-type sequence motif across the window (e.g., `"KEQ"` or `"KPEQ"`).
    pub motif: String,
    /// Mean outward upper-hemisphere $10.0\text{ \AA}$ neighbor count across the window.
    pub mean_hse_up: f32,
    /// Mean $8.0\text{ \AA}$ Spatial Aggregation Propensity across the window.
    pub mean_sap_8a: f32,
    /// Mean MSA column Shannon entropy (bits) across the window.
    pub mean_shannon_entropy_bits: f32,
    /// `true` if local `SAP-8Å >= 0.80` triggered the Trevino-Derewenda solubility guard
    /// (retaining `Glu` negative charge and preferring `Lys/Gln -> Ser/Thr` over `-> Ala`).
    pub trevino_solubility_guarded: bool,
    /// Recommended point substitutions within this patch (e.g., `["K142A", "E143A"]` or `["K142S", "Q144T"]`).
    pub suggested_substitutions: Vec<String>,
}

/// Closed 4-variant domain ADT categorizing whole-structure 3D spatial conservation clustering
/// via Global Moran's $I_{8\text{\AA}}$ (`INV-HOTSPOT-QUADRANT-ADT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialConservationTier {
    /// Strong 3D spatial clustering ($I_{8\text{\AA}} \ge +0.35$): localized active-site pocket or core.
    ClusteredPocket = 1,
    /// Moderate 3D spatial clustering ($+0.15 \le I_{8\text{\AA}} < +0.35$).
    ModerateGradient = 2,
    /// Diffuse or unclustered 3D conservation ($I_{8\text{\AA}} < +0.15$).
    DiffuseConservation = 3,
    /// Insufficient mapped residues ($N < 3$) or zero clade entropy variance ($N_{\text{seqs}} = 1$).
    InsufficientData = 4,
}

const _: () = assert!(core::mem::size_of::<SpatialConservationTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SpatialConservationTier>>() == 1);

impl SpatialConservationTier {
    #[inline]
    #[must_use]
    pub fn from_morans_i(morans_i_8a: Option<f32>) -> Self {
        let Some(val) = morans_i_8a else {
            return Self::InsufficientData;
        };
        if !val.is_finite() {
            return Self::InsufficientData;
        }
        if val >= 0.35 {
            Self::ClusteredPocket
        } else if val >= 0.15 {
            Self::ModerateGradient
        } else {
            Self::DiffuseConservation
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClusteredPocket => "clustered_pocket",
            Self::ModerateGradient => "moderate_gradient",
            Self::DiffuseConservation => "diffuse_conservation",
            Self::InsufficientData => "insufficient_data",
        }
    }
}

/// Per-residue 3D Half-Sphere Exposure (`HSE`), $8.0\text{ \AA}$ contact-pooled conservation,
/// `SAP-8Å` surface aggregation score, and Cysteine redox state record.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidueSpatialHotspot {
    pub residue_idx: u16,
    pub hse_up: u8,
    pub hse_down: u8,
    pub coord_8a: u8,
    pub coord_10a: u8,
    pub shannon_entropy_bits: f32,
    pub contact_entropy_8a: f32,
    pub quadrant: HotspotQuadrant,
    pub sap_8a: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cys_redox_state: Option<CysRedoxState>,
}

/// Aggregate residue counts across the four `HotspotQuadrant` categories.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotspotQuadrantCounts {
    pub surface_hotspot: u16,
    pub buried_core: u16,
    pub surface_mutable: u16,
    pub buried_variable: u16,
}

/// Compact wire DTO for a top-ranked `SurfaceHotspot` residue (`INV-5.1`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct HotspotResidueDto<S = Construct> {
    pub residue_num: Pos1<S>,
    pub hse_up: u8,
    pub coord_8a: u8,
    pub shannon_entropy_bits: f32,
    pub contact_entropy_8a: f32,
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires fn(&T) -> bool signature"
)]
const fn is_zero_u16(val: &u16) -> bool {
    *val == 0
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires fn(&T) -> bool signature"
)]
fn is_zero_f32(val: &f32) -> bool {
    *val == 0.0
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires fn(&T) -> bool signature"
)]
const fn is_false(val: &bool) -> bool {
    !*val
}

/// Whole-structure 3D spatial conservation, `HSE × H` hotspot, `SAP-8Å` aggregation,
/// 3D electrostatics/dipole/`PROPKA-lite` $\text{pI}_{\text{3D}}$ (`RM-116`), and Cysteine disulfide/free-thiol summary DTO.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct SpatialConservationSummaryDto<S = Construct> {
    pub morans_i_8a: Option<f32>,
    pub spatial_tier: SpatialConservationTier,
    pub mean_coord_8a: f32,
    pub mean_hse_up: f32,
    pub quadrant_counts: HotspotQuadrantCounts,
    pub top_surface_hotspots: Vec<HotspotResidueDto<S>>,
    pub max_sap_8a: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub surface_aggregation_patches: Vec<SurfaceAggregationPatchDto<S>>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub surface_aggregation_patch_total_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub folded_surface_residues_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disulfide_pairs: Vec<DisulfideCysPairDto<S>>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub disulfide_pairs_total_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exposed_free_cysteines: Vec<ExposedFreeCysDto<S>>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub exposed_free_cysteines_total_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub buried_free_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub metal_coordinated_cysteines_count: u16,
    #[serde(skip)]
    pub metal_coordinated_residues: Vec<Pos1<S>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub electrostatic_patches: Vec<ElectrostaticPatchDto<S>>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub electrostatic_patch_total_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub dipole_moment_debye: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub dipole_per_100aa: f32,
    #[serde(default, skip_serializing_if = "is_false")]
    pub high_viscosity_dipole_risk: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isoelectric_point_3d: Option<f32>,
    #[serde(skip)]
    pub charge_curve_3d_ph55_95: Option<[f32; 17]>,
    #[serde(skip)]
    pub cropped_isoelectric_point_3d: Option<f32>,
    #[serde(skip)]
    pub cropped_charge_curve_3d_ph55_95: Option<[f32; 17]>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub protected_interface_residues_count: u16,
}

impl<S> SpatialConservationSummaryDto<S> {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            morans_i_8a: None,
            spatial_tier: SpatialConservationTier::InsufficientData,
            mean_coord_8a: 0.0,
            mean_hse_up: 0.0,
            quadrant_counts: HotspotQuadrantCounts {
                surface_hotspot: 0,
                buried_core: 0,
                surface_mutable: 0,
                buried_variable: 0,
            },
            top_surface_hotspots: Vec::new(),
            max_sap_8a: 0.0,
            surface_aggregation_patches: Vec::new(),
            surface_aggregation_patch_total_count: 0,
            folded_surface_residues_count: 0,
            disulfide_pairs: Vec::new(),
            disulfide_pairs_total_count: 0,
            exposed_free_cysteines: Vec::new(),
            exposed_free_cysteines_total_count: 0,
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: 0,
            metal_coordinated_residues: Vec::new(),
            electrostatic_patches: Vec::new(),
            electrostatic_patch_total_count: 0,
            dipole_moment_debye: 0.0,
            dipole_per_100aa: 0.0,
            high_viscosity_dipole_risk: false,
            isoelectric_point_3d: None,
            charge_curve_3d_ph55_95: None,
            cropped_isoelectric_point_3d: None,
            cropped_charge_curve_3d_ph55_95: None,
            protected_interface_residues_count: 0,
        }
    }

    #[must_use]
    pub fn filter_map_positions<Dst>(
        self,
        mut map_pos: impl FnMut(Pos1<S>) -> Option<Pos1<Dst>>,
    ) -> SpatialConservationSummaryDto<Dst> {
        let top_surface_hotspots = self
            .top_surface_hotspots
            .into_iter()
            .filter_map(|h| {
                Some(HotspotResidueDto {
                    residue_num: map_pos(h.residue_num)?,
                    hse_up: h.hse_up,
                    coord_8a: h.coord_8a,
                    shannon_entropy_bits: h.shannon_entropy_bits,
                    contact_entropy_8a: h.contact_entropy_8a,
                })
            })
            .collect();
        let surface_aggregation_patches = self
            .surface_aggregation_patches
            .into_iter()
            .filter_map(|p| {
                Some(SurfaceAggregationPatchDto {
                    residue_1based: map_pos(p.residue_1based)?,
                    residue: p.residue,
                    sap_8a: p.sap_8a,
                    hse_up: p.hse_up,
                })
            })
            .collect();
        let disulfide_pairs = self
            .disulfide_pairs
            .into_iter()
            .filter_map(|d| {
                let pi = map_pos(d.res_i_1based)?;
                let pj = map_pos(d.res_j_1based)?;
                let (lo, hi) = if pi <= pj { (pi, pj) } else { (pj, pi) };
                Some(DisulfideCysPairDto {
                    res_i_1based: lo,
                    res_j_1based: hi,
                    cb_distance_a: d.cb_distance_a,
                    ca_distance_a: d.ca_distance_a,
                })
            })
            .collect();
        let exposed_free_cysteines = self
            .exposed_free_cysteines
            .into_iter()
            .filter_map(|c| {
                Some(ExposedFreeCysDto {
                    residue_1based: map_pos(c.residue_1based)?,
                    hse_up: c.hse_up,
                    coord_8a: c.coord_8a,
                })
            })
            .collect();
        let metal_coordinated_residues = self
            .metal_coordinated_residues
            .into_iter()
            .filter_map(&mut map_pos)
            .collect();
        let electrostatic_patches = self
            .electrostatic_patches
            .into_iter()
            .filter_map(|e| {
                Some(ElectrostaticPatchDto {
                    residue_1based: map_pos(e.residue_1based)?,
                    residue: e.residue,
                    potential_phi: e.potential_phi,
                    polarity: e.polarity,
                    hse_up: e.hse_up,
                })
            })
            .collect();
        SpatialConservationSummaryDto {
            morans_i_8a: self.morans_i_8a,
            spatial_tier: self.spatial_tier,
            mean_coord_8a: self.mean_coord_8a,
            mean_hse_up: self.mean_hse_up,
            quadrant_counts: self.quadrant_counts,
            top_surface_hotspots,
            max_sap_8a: self.max_sap_8a,
            surface_aggregation_patches,
            surface_aggregation_patch_total_count: self.surface_aggregation_patch_total_count,
            folded_surface_residues_count: self.folded_surface_residues_count,
            disulfide_pairs,
            disulfide_pairs_total_count: self.disulfide_pairs_total_count,
            exposed_free_cysteines,
            exposed_free_cysteines_total_count: self.exposed_free_cysteines_total_count,
            buried_free_cysteines_count: self.buried_free_cysteines_count,
            metal_coordinated_cysteines_count: self.metal_coordinated_cysteines_count,
            metal_coordinated_residues,
            electrostatic_patches,
            electrostatic_patch_total_count: self.electrostatic_patch_total_count,
            dipole_moment_debye: self.dipole_moment_debye,
            dipole_per_100aa: self.dipole_per_100aa,
            high_viscosity_dipole_risk: self.high_viscosity_dipole_risk,
            isoelectric_point_3d: self.isoelectric_point_3d,
            charge_curve_3d_ph55_95: self.charge_curve_3d_ph55_95,
            cropped_isoelectric_point_3d: self.cropped_isoelectric_point_3d,
            cropped_charge_curve_3d_ph55_95: self.cropped_charge_curve_3d_ph55_95,
            protected_interface_residues_count: self.protected_interface_residues_count,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn reinterpret_coord_mode<Dst>(self) -> SpatialConservationSummaryDto<Dst> {
        self.filter_map_positions(|pos| Some(Pos1::from_nonzero(pos.as_nonzero())))
    }
}
