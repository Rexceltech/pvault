//! 3D Spatial Conservation Pooling ($\bar{H}_{8\text{\AA}}$ & Global Moran's $I_{8\text{\AA}}$),
//! Half-Sphere Exposure (`HSE-up` / `HSE-down`) × Clade Entropy 4-Quadrant Hotspot Discovery (`RM-44`),
//! Spatial Aggregation Propensity (`SAP-8Å`, Chennamsetty et al., 2009), and 3D Cysteine Disulfide vs.
//! Exposed Free-Thiol (`-SH`) Redox Audit (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
//!
//! Operates in a single fused upper-triangle $0 \le i < j < L$ distance pass over `BackboneResidueAtoms`
//! without `sqrt()` calls in the inner neighbor loop (`INV-CONTACT-ENTROPY-WELL-DEFINED`,
//! `INV-MORANS-I-FINITE-SYMMETRIC`, `INV-HSE-HEMISPHERE-ORTHONORMAL`).

use crate::nerf::{BackboneResidueAtoms, cross, dot, normalize, sub};
use crate::state3di::{
    CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb, calc_virtual_cb, resolve_residue_cb,
};
use pvault_core::KYTE_DOOLITTLE_HYDROPATHY;
use pvault_core::types::Residue;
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

/// Minimum $8.0\text{ \AA}$ Spatial Aggregation Propensity (`SAP-8Å`) score to flag a surface
/// hydrophobic aggregation patch (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
pub const SAP_8A_PATCH_THRESHOLD: f32 = 1.25;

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
pub struct DisulfideCysPairDto {
    pub res_i_1based: u16,
    pub res_j_1based: u16,
    pub cb_distance_a: f32,
    pub ca_distance_a: f32,
}

/// Unpaired, solvent-exposed free-thiol cysteine (`-SH`, `hse_up <= 12`, `INV-CYS-DISULFIDE-EXPOSED-3D-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExposedFreeCysDto {
    pub residue_1based: u16,
    pub hse_up: u8,
    pub coord_8a: u8,
}

/// Solvent-exposed hydrophobic patch residue with elevated $8.0\text{ \AA}$ Spatial Aggregation Propensity (`SAP-8Å >= 1.25`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceAggregationPatchDto {
    pub residue_1based: u16,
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
pub struct ElectrostaticPatchDto {
    pub residue_1based: u16,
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
        reason = "Positive residue count fits comfortably in f64"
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
                reason = "Normalized finite B-factor z-score fits in f32"
            )]
            {
                *z_out = ((f64::from(q) * 0.5 - mean_b) * inv_std) as f32;
            }
        }
    }
    z_scores
}

/// Cohesive borrowed input descriptor for [`compute_spatial_conservation_hse_sap_with_input`] (`RM-116`,
/// `INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`, `INV-P3D-PER-RESIDUE-CONFIDENCE`).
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
    pub propka_domain: PropkaDomainSpec<'a>,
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
            propka_domain: PropkaDomainSpec::FullAtomChain,
        }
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
    /// 1-based residue index in the evaluated user construct (`0` if unmapped or cropped out).
    pub construct_pos_1based: u16,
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
            construct_pos_1based: 0,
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
pub struct ProssRescueMutationDto {
    /// 1-based position in the evaluated construct.
    pub position_1based: u16,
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
pub struct SerpPatchDto {
    /// 1-based start residue in the evaluated construct.
    pub start_1based: u16,
    /// 1-based inclusive end residue in the evaluated construct.
    pub end_1based: u16,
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
pub struct HotspotResidueDto {
    pub residue_idx: u16,
    pub residue_num: u16,
    pub hse_up: u8,
    pub coord_8a: u8,
    pub shannon_entropy_bits: f32,
    pub contact_entropy_8a: f32,
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_zero_u16(val: &u16) -> bool {
    *val == 0
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
fn is_zero_f32(val: &f32) -> bool {
    *val == 0.0
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_false(val: &bool) -> bool {
    !*val
}

/// Whole-structure 3D spatial conservation, `HSE × H` hotspot, `SAP-8Å` aggregation,
/// 3D electrostatics/dipole/`PROPKA-lite` $\text{pI}_{\text{3D}}$ (`RM-116`), and Cysteine disulfide/free-thiol summary DTO.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialConservationSummaryDto {
    pub morans_i_8a: Option<f32>,
    pub spatial_tier: SpatialConservationTier,
    pub mean_coord_8a: f32,
    pub mean_hse_up: f32,
    pub quadrant_counts: HotspotQuadrantCounts,
    pub top_surface_hotspots: Vec<HotspotResidueDto>,
    pub max_sap_8a: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub surface_aggregation_patches: Vec<SurfaceAggregationPatchDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disulfide_pairs: Vec<DisulfideCysPairDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exposed_free_cysteines: Vec<ExposedFreeCysDto>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub buried_free_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub metal_coordinated_cysteines_count: u16,
    #[serde(skip)]
    pub metal_coordinated_residues: Vec<u16>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub electrostatic_patches: Vec<ElectrostaticPatchDto>,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub dipole_moment_debye: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub dipole_per_100aa: f32,
    #[serde(default, skip_serializing_if = "is_false")]
    pub high_viscosity_dipole_risk: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isoelectric_point_3d: Option<f32>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub protected_interface_residues_count: u16,
}

/// Computes the outward sidechain unit direction vector $\hat{\mathbf{u}}_i$ for residue $i$
/// (`INV-HSE-HEMISPHERE-ORTHONORMAL`, Hamelryck 2005).
///
/// Uses the explicit $\overrightarrow{C_{\alpha,i} C_{\beta,i}}$ vector when present; for Glycine
/// (`cb == ca`), reconstructs the tetrahedral virtual $C_\beta$ direction from `(N_i, Ca_i, C_i)`
/// via [`calc_virtual_cb`]; and for $C_\alpha$-only traces, uses the unit-vector bisector
/// $-(\hat{\mathbf{u}}_{i,i-1} + \hat{\mathbf{u}}_{i,i+1})$ at interior residues and an orthogonal
/// outward normal at chain termini (`3D-11`).
#[inline]
#[must_use]
pub fn compute_outward_sidechain_unit_vector(
    atoms: &[BackboneResidueAtoms],
    idx: usize,
) -> [f32; 3] {
    let n = atoms.len();
    if n == 0 || idx >= n {
        return [0.0, 1.0, 0.0];
    }
    let atom = &atoms[idx];
    let ca = atom.ca;
    let cb_vec = sub(atom.cb, ca);
    if dot(cb_vec, cb_vec) > 1e-6 {
        return normalize(cb_vec);
    }
    let virt_cb = calc_virtual_cb(atom.n, ca, atom.c);
    let virt_vec = sub(virt_cb, ca);
    if dot(virt_vec, virt_vec) > 1e-6 {
        return normalize(virt_vec);
    }
    if n == 1 {
        return [0.0, 1.0, 0.0];
    }
    if idx > 0 && idx + 1 < n {
        let u_prev = normalize(sub(atoms[idx - 1].ca, ca));
        let u_next = normalize(sub(atoms[idx + 1].ca, ca));
        let bisector = [
            -(u_prev[0] + u_next[0]),
            -(u_prev[1] + u_next[1]),
            -(u_prev[2] + u_next[2]),
        ];
        if dot(bisector, bisector) > 1e-6 {
            return normalize(bisector);
        }
    }
    let neighbor_idx = if idx == 0 { 1 } else { idx - 1 };
    let u_bond = normalize(sub(atoms[neighbor_idx].ca, ca));
    if n >= 3 {
        let v_adj = if idx == 0 {
            sub(atoms[2].ca, atoms[1].ca)
        } else if idx == n - 1 {
            sub(atoms[n - 3].ca, atoms[n - 2].ca)
        } else {
            [0.0, 0.0, 0.0]
        };
        let proj = dot(v_adj, u_bond);
        let perp = [
            proj.mul_add(u_bond[0], -v_adj[0]),
            proj.mul_add(u_bond[1], -v_adj[1]),
            proj.mul_add(u_bond[2], -v_adj[2]),
        ];
        if dot(perp, perp) > 1e-6 {
            return normalize(perp);
        }
    }
    let ref_axis = if u_bond[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let ortho = cross(u_bond, ref_axis);
    if dot(ortho, ortho) > 1e-6 {
        normalize(ortho)
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[derive(Copy, Clone)]
struct ResidueHseFrame {
    ca: [f32; 3],
    unit_dir: [f32; 3],
    up: u8,
    down: u8,
    c8: u8,
}

#[inline]
fn accumulate_hse_unmapped_span(frame_i: &mut ResidueHseFrame, tail_slice: &mut [ResidueHseFrame]) {
    let (mut up_i, mut down_i, mut c8_i) = (frame_i.up, frame_i.down, frame_i.c8);
    for frame_j in tail_slice {
        let d = sub(frame_j.ca, frame_i.ca);
        let d_sq = dot(d, d);
        if d_sq > 100.0 || d_sq <= 1e-8 {
            continue;
        }
        let up_i_inc = u8::from(dot(d, frame_i.unit_dir) >= 0.0);
        up_i = up_i.saturating_add(up_i_inc);
        down_i = down_i.saturating_add(1 - up_i_inc);
        let up_j_inc = u8::from(dot(d, frame_j.unit_dir) <= 0.0);
        frame_j.up = frame_j.up.saturating_add(up_j_inc);
        frame_j.down = frame_j.down.saturating_add(1 - up_j_inc);
        let is_8a = u8::from(d_sq <= 64.0);
        c8_i = c8_i.saturating_add(is_8a);
        frame_j.c8 = frame_j.c8.saturating_add(is_8a);
    }
    frame_i.up = up_i;
    frame_i.down = down_i;
    frame_i.c8 = c8_i;
}

#[inline]
fn accumulate_hse_and_coord_8a_unmapped(frames: &mut [ResidueHseFrame]) {
    let n = frames.len();
    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            let (head, tail) = frames.split_at_mut(i + 1);
            accumulate_hse_unmapped_span(&mut head[i], tail);
        }
        return;
    }

    let blocks = CaBlockAabb::from_points_with(frames, |f| f.ca);
    for i in 0..n {
        let (head, tail) = frames.split_at_mut(i + 1);
        let frame_i = &mut head[i];
        let start_blk = (i + 1) / CA_BLOCK_LEN;
        for (b, blk) in blocks.iter().enumerate().skip(start_blk) {
            if blk.min_dist_sq_to_point(frame_i.ca) > 100.0 {
                continue;
            }
            let j_start = (b * CA_BLOCK_LEN).max(i + 1);
            let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
            let rel_start = j_start - (i + 1);
            let rel_end = j_end - (i + 1);
            accumulate_hse_unmapped_span(frame_i, &mut tail[rel_start..rel_end]);
        }
    }
}

#[inline]
fn accumulate_hse_mapped_span(
    i: usize,
    j_start: usize,
    frame_i: &mut ResidueHseFrame,
    tail_slice: &mut [ResidueHseFrame],
    map_buf: &mut EntropyMappingBuffer,
    moran_acc: &mut (f32, f32),
) {
    let (h_i, dh_i, i_mapped) = (
        map_buf.entropies[i],
        map_buf.entropies[i] - map_buf.mean_h,
        map_buf.has_h[i],
    );
    let (mut up_i, mut down_i, mut c8_i) = (frame_i.up, frame_i.down, frame_i.c8);
    for (offset, frame_j) in tail_slice.iter_mut().enumerate() {
        let j = j_start + offset;
        let d = sub(frame_j.ca, frame_i.ca);
        let d_sq = dot(d, d);
        if d_sq > 100.0 || d_sq <= 1e-8 {
            continue;
        }
        let up_i_inc = u8::from(dot(d, frame_i.unit_dir) >= 0.0);
        up_i = up_i.saturating_add(up_i_inc);
        down_i = down_i.saturating_add(1 - up_i_inc);
        let up_j_inc = u8::from(dot(d, frame_j.unit_dir) <= 0.0);
        frame_j.up = frame_j.up.saturating_add(up_j_inc);
        frame_j.down = frame_j.down.saturating_add(1 - up_j_inc);
        if d_sq <= 64.0 {
            c8_i = c8_i.saturating_add(1);
            frame_j.c8 = frame_j.c8.saturating_add(1);
            let j_mapped = map_buf.has_h[j];
            if i_mapped || j_mapped {
                let w = (-d_sq / 36.0).exp();
                let h_j = map_buf.entropies[j];
                if j_mapped {
                    map_buf.weighted_h_sum[i] += w * h_j;
                    map_buf.weight_sum[i] += w;
                }
                if i_mapped {
                    map_buf.weighted_h_sum[j] += w * h_i;
                    map_buf.weight_sum[j] += w;
                }
                if i_mapped && j_mapped {
                    moran_acc.0 += 2.0 * w * dh_i * (h_j - map_buf.mean_h);
                    moran_acc.1 += 2.0 * w;
                }
            }
        }
    }
    frame_i.up = up_i;
    frame_i.down = down_i;
    frame_i.c8 = c8_i;
}

#[inline]
fn accumulate_hse_and_coord_8a_mapped(
    frames: &mut [ResidueHseFrame],
    map_buf: &mut EntropyMappingBuffer,
) -> (f32, f32) {
    let n = frames.len();
    let mut moran_acc = (0.0f32, 0.0f32);
    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            let (head, tail) = frames.split_at_mut(i + 1);
            accumulate_hse_mapped_span(i, i + 1, &mut head[i], tail, map_buf, &mut moran_acc);
        }
        return moran_acc;
    }

    let blocks = CaBlockAabb::from_points_with(frames, |f| f.ca);
    for i in 0..n {
        let (head, tail) = frames.split_at_mut(i + 1);
        let frame_i = &mut head[i];
        let start_blk = (i + 1) / CA_BLOCK_LEN;
        for (b, blk) in blocks.iter().enumerate().skip(start_blk) {
            if blk.min_dist_sq_to_point(frame_i.ca) > 100.0 {
                continue;
            }
            let j_start = (b * CA_BLOCK_LEN).max(i + 1);
            let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
            let rel_start = j_start - (i + 1);
            let rel_end = j_end - (i + 1);
            accumulate_hse_mapped_span(
                i,
                j_start,
                frame_i,
                &mut tail[rel_start..rel_end],
                map_buf,
                &mut moran_acc,
            );
        }
    }
    moran_acc
}

/// Evaluates per-residue $8.0\text{ \AA}$ contact-averaged Shannon entropy ($\bar{H}_{8\text{\AA}}$),
/// $10.0\text{ \AA}$ Half-Sphere Exposure (`hse_up`, `hse_down`), 4-quadrant `HotspotQuadrant` classification,
/// and whole-chain Global Moran's $I_{8\text{\AA}}$.
///
/// Equivalent to [`compute_spatial_conservation_hse_and_sap`] with `residues = None`.
#[must_use]
pub fn compute_spatial_conservation_and_hse(
    atoms: &[BackboneResidueAtoms],
    col_entropies: Option<&[f32]>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto) {
    compute_spatial_conservation_hse_and_sap(atoms, None, col_entropies)
}

/// Evaluates per-residue $8.0\text{ \AA}$ contact-averaged Shannon entropy ($\bar{H}_{8\text{\AA}}$),
/// $10.0\text{ \AA}$ Half-Sphere Exposure (`hse_up`, `hse_down`), `HotspotQuadrant`, $8.0\text{ \AA}$
/// Spatial Aggregation Propensity (`SAP-8Å`), and 3D Cysteine Disulfide vs. Exposed Free-Thiol (`-SH`)
/// redox classification (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
#[must_use]
pub fn compute_spatial_conservation_hse_and_sap(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
    col_entropies: Option<&[f32]>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto) {
    compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues,
        col_entropies,
        ..HseSapInput::new(atoms)
    })
}

/// Evaluates per-residue 3D spatial conservation, `HSE-up`/`HSE-down`, `SAP-8Å`, 3D Cysteine redox state,
/// Debye-Hückel electrostatic surface patches (`Phi_i`), 3D charge dipole moment (`mu_Debye`),
/// `PROPKA-lite` structure-shifted $\text{pI}_{\text{3D}}$, and quaternary interface masking (`RM-116`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Residue count L <= 65535 fits well within f32 mantissa precision"
)]
pub fn compute_spatial_conservation_hse_sap_with_input(
    input: &HseSapInput<'_>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto) {
    let atoms = input.atoms;
    let n = atoms.len();
    if n == 0 {
        return (
            Vec::new(),
            SpatialConservationSummaryDto {
                morans_i_8a: None,
                spatial_tier: SpatialConservationTier::InsufficientData,
                mean_coord_8a: 0.0,
                mean_hse_up: 0.0,
                quadrant_counts: HotspotQuadrantCounts::default(),
                top_surface_hotspots: Vec::new(),
                max_sap_8a: 0.0,
                surface_aggregation_patches: Vec::new(),
                disulfide_pairs: Vec::new(),
                exposed_free_cysteines: Vec::new(),
                buried_free_cysteines_count: 0,
                metal_coordinated_cysteines_count: 0,
                metal_coordinated_residues: Vec::new(),
                electrostatic_patches: Vec::new(),
                dipole_moment_debye: 0.0,
                dipole_per_100aa: 0.0,
                high_viscosity_dipole_risk: false,
                isoelectric_point_3d: None,
                protected_interface_residues_count: 0,
            },
        );
    }

    let mut frames: Vec<ResidueHseFrame> = (0..n)
        .map(|i| ResidueHseFrame {
            ca: atoms[i].ca,
            unit_dir: compute_outward_sidechain_unit_vector(atoms, i),
            up: 0,
            down: 0,
            c8: 0,
        })
        .collect();
    let mut map_buf = init_entropy_mapping(n, input.col_entropies);

    let (moran_num, moran_w_sum) = if map_buf.mapped_count == 0 {
        accumulate_hse_and_coord_8a_unmapped(&mut frames);
        (0.0f32, 0.0f32)
    } else {
        accumulate_hse_and_coord_8a_mapped(&mut frames, &mut map_buf)
    };

    let morans_i_8a = if map_buf.mapped_count >= 3 && moran_w_sum > 1e-6 && map_buf.var_sum > 1e-6 {
        let raw_i = ((map_buf.mapped_count as f32) / moran_w_sum) * (moran_num / map_buf.var_sum);
        Some(raw_i.clamp(-1.0, 1.0))
    } else {
        None
    };

    let cys_audit = audit_3d_cysteines(input, &frames);
    let sap_elec = compute_sap_and_electrostatics(
        input,
        &frames,
        &cys_audit.per_residue_state,
        cys_audit.metal_coordinated_cysteines_count > 0,
    );
    build_spatial_summary_and_hotspots(&frames, &map_buf, morans_i_8a, input, sap_elec, cys_audit)
}

struct SapAndElectrostaticsOutcome {
    sap_scores: Vec<f32>,
    electrostatic_patches: Vec<ElectrostaticPatchDto>,
    dipole_moment_debye: f32,
    dipole_per_100aa: f32,
    high_viscosity_dipole_risk: bool,
    isoelectric_point_3d: Option<f32>,
    protected_interface_residues_count: u16,
}

const DIPOLE_IDR_BREAK_MIN_LEN: usize = 30;
const DIPOLE_TM_BREAK_MIN_LEN: usize = 18;
const DIPOLE_MIN_DOMAIN_ACTIVE_RESIDUES: usize = 20;
const DOMAK_MIN_CONTACT_PAIRS: usize = 5;
const DOMAK_MIN_SEQ_SEP: usize = 5;
const DOMAK_CONTACT_DIST_SQ_MAX: f32 = 100.0;

#[inline]
fn is_mask_set(mask: Option<&[bool]>, idx: usize) -> bool {
    mask.and_then(|m| m.get(idx).copied()).unwrap_or(false)
}

#[inline]
const fn formal_charge_ph74(res: Residue) -> f32 {
    match res {
        Residue::K | Residue::R => 1.0,
        Residue::H => 0.10,
        Residue::D | Residue::E => -1.0,
        _ => 0.0,
    }
}

#[inline]
fn is_quality_track_structured(
    quality_track: PerResidue3dQuality<'_>,
    exp_z_scores: Option<&[f32]>,
    idx: usize,
) -> bool {
    match quality_track {
        PerResidue3dQuality::Unannotated => true,
        PerResidue3dQuality::PredictedPlddt(ps) => {
            ps.get(idx).copied().is_none_or(|p| p > 100 || p >= 50)
        }
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            let q = qs.get(idx).copied().unwrap_or(0);
            if q == 0 {
                true
            } else {
                let b_ang = f32::from(q) * 0.5;
                let z = exp_z_scores
                    .and_then(|zs| zs.get(idx).copied())
                    .unwrap_or(0.0);
                !(z > 3.5 && b_ang >= 80.0)
            }
        }
    }
}

#[inline]
fn exposed_hydro_for_residue(aa_idx: usize, hse_up: u8) -> f32 {
    if aa_idx >= 20 {
        return 0.0;
    }
    let kd = KYTE_DOOLITTLE_HYDROPATHY[aa_idx];
    let exposure = (1.0 - f32::from(hse_up) / 20.0).max(0.0);
    if kd > 0.0 {
        exposure * kd
    } else if kd < -0.4 {
        // Signed hydrophilic gatekeeper reduction (shifted so Gly = -0.4 -> 0.0; Chennamsetty et al., 2009)
        exposure * (kd + 0.4) * 0.15
    } else {
        0.0
    }
}

fn clear_masked_sap_scores(
    sap: &mut [f32],
    input: &HseSapInput<'_>,
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) {
    if input.topology_exclude_mask.is_none()
        && input.quaternary_interface_mask.is_none()
        && !has_metal_cys
    {
        return;
    }
    for (i, s) in sap.iter_mut().enumerate() {
        if is_mask_set(input.topology_exclude_mask, i)
            || is_mask_set(input.quaternary_interface_mask, i)
            || (has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated))
        {
            *s = 0.0;
        }
    }
}

fn compute_sap_and_electrostatics(
    input: &HseSapInput<'_>,
    frames: &[ResidueHseFrame],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) -> SapAndElectrostaticsOutcome {
    let n = frames.len();
    let mut sap = vec![0.0f32; n];
    let protected_interface_residues_count = input.quaternary_interface_mask.map_or(0u16, |m| {
        u16::try_from(m.iter().take(n).filter(|&&b| b).count()).unwrap_or(u16::MAX)
    });
    let Some(seq) = input.residues.filter(|s| !s.is_empty() && n > 0) else {
        return SapAndElectrostaticsOutcome {
            sap_scores: sap,
            electrostatic_patches: Vec::new(),
            dipole_moment_debye: 0.0,
            dipole_per_100aa: 0.0,
            high_viscosity_dipole_risk: false,
            isoelectric_point_3d: None,
            protected_interface_residues_count,
        };
    };
    let len = n.min(seq.len());

    let mut exposed_hydro = vec![0.0f32; len];
    let mut charges = vec![0.0f32; len];
    let mut phi = vec![0.0f32; len];
    let mut salt_bridges = vec![0u8; len];
    let mut structured_flags = vec![false; len];
    let mut resolved_cbs = Vec::with_capacity(len);
    let exp_z_scores = match input.quality_track {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, len))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };

    for i in 0..len {
        let is_topo_excluded = is_mask_set(input.topology_exclude_mask, i);
        let is_interface = is_mask_set(input.quaternary_interface_mask, i);
        let is_metal_cys = has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated);
        let is_dipole_excluded = is_topo_excluded || is_mask_set(input.dipole_exclude_mask, i);
        structured_flags[i] = !is_dipole_excluded
            && is_quality_track_structured(input.quality_track, exp_z_scores.as_deref(), i);
        if !is_topo_excluded && !is_interface && !is_metal_cys {
            exposed_hydro[i] = exposed_hydro_for_residue(seq[i].as_usize(), frames[i].up);
        }
        sap[i] = exposed_hydro[i];
        if !is_topo_excluded {
            let q = formal_charge_ph74(seq[i]);
            charges[i] = q;
            phi[i] = 0.60 * q;
        }
        resolved_cbs.push(resolve_residue_cb(&input.atoms[i]));
    }

    accumulate_sap_and_debye_pairs(&mut SapDebyePairBuffers {
        frames: &frames[..len],
        resolved_cbs: &resolved_cbs,
        structured_flags: &structured_flags,
        exposed_hydro: &exposed_hydro,
        charges: &charges,
        sap: &mut sap,
        phi: &mut phi,
        salt_bridges: &mut salt_bridges,
    });
    clear_masked_sap_scores(&mut sap[..len], input, cys_states, has_metal_cys);

    let (electrostatic_patches, dipole_moment_debye, dipole_per_100aa, high_viscosity_dipole_risk) =
        collect_electrostatic_patches_and_dipole(&ElectrostaticPatchDipoleInput {
            resolved_cbs: &resolved_cbs,
            frames: &frames[..len],
            seq: &seq[..len],
            charges: &charges,
            phi: &phi,
            structured_flags: &structured_flags,
            quaternary_interface_mask: input.quaternary_interface_mask,
            topology_exclude_mask: input.topology_exclude_mask,
        });
    let isoelectric_point_3d = compute_propka_lite_3d_pi(
        input,
        &frames[..len],
        &structured_flags,
        &salt_bridges,
        cys_states,
    );

    SapAndElectrostaticsOutcome {
        sap_scores: sap,
        electrostatic_patches,
        dipole_moment_debye,
        dipole_per_100aa,
        high_viscosity_dipole_risk,
        isoelectric_point_3d,
        protected_interface_residues_count,
    }
}

struct ElectrostaticPatchDipoleInput<'a> {
    resolved_cbs: &'a [[f32; 3]],
    frames: &'a [ResidueHseFrame],
    seq: &'a [Residue],
    charges: &'a [f32],
    phi: &'a [f32],
    structured_flags: &'a [bool],
    quaternary_interface_mask: Option<&'a [bool]>,
    topology_exclude_mask: Option<&'a [bool]>,
}

#[derive(Copy, Clone, Default)]
struct DomainDipoleAccumulator {
    domain_id: u16,
    start_idx: usize,
    active_count: usize,
    sum_ca: [f64; 3],
    sum_q_cb: [f64; 3],
    sum_q: f64,
    has_pos_patch: bool,
    has_neg_patch: bool,
}

#[derive(Copy, Clone)]
struct DipoleStructuredSegment {
    compartment_id: u16,
    start_idx: usize,
    end_idx: usize,
    acc: DomainDipoleAccumulator,
}

#[derive(Copy, Clone)]
struct FinalizedDomainDipole {
    domain_id: u16,
    start_idx: usize,
    dipole_moment_debye: f32,
    dipole_per_100aa: f32,
    high_viscosity_dipole_risk: bool,
}

impl DomainDipoleAccumulator {
    #[inline]
    const fn new(domain_id: u16) -> Self {
        Self {
            domain_id,
            start_idx: 0,
            active_count: 0,
            sum_ca: [0.0; 3],
            sum_q_cb: [0.0; 3],
            sum_q: 0.0,
            has_pos_patch: false,
            has_neg_patch: false,
        }
    }

    #[inline]
    fn record_residue(&mut self, idx: usize, ca: [f32; 3], cb: [f32; 3], q: f32) {
        if self.active_count == 0 {
            self.start_idx = idx;
        }
        self.active_count += 1;
        self.sum_ca[0] += f64::from(ca[0]);
        self.sum_ca[1] += f64::from(ca[1]);
        self.sum_ca[2] += f64::from(ca[2]);
        if q != 0.0 {
            let q64 = f64::from(q);
            self.sum_q += q64;
            self.sum_q_cb[0] += q64 * f64::from(cb[0]);
            self.sum_q_cb[1] += q64 * f64::from(cb[1]);
            self.sum_q_cb[2] += q64 * f64::from(cb[2]);
        }
    }

    #[inline]
    fn merge_from(&mut self, other: &Self) {
        if other.active_count > 0 {
            if self.active_count == 0 || other.start_idx < self.start_idx {
                self.start_idx = other.start_idx;
            }
            self.active_count += other.active_count;
            self.sum_ca[0] += other.sum_ca[0];
            self.sum_ca[1] += other.sum_ca[1];
            self.sum_ca[2] += other.sum_ca[2];
            self.sum_q_cb[0] += other.sum_q_cb[0];
            self.sum_q_cb[1] += other.sum_q_cb[1];
            self.sum_q_cb[2] += other.sum_q_cb[2];
            self.sum_q += other.sum_q;
        }
        self.has_pos_patch |= other.has_pos_patch;
        self.has_neg_patch |= other.has_neg_patch;
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "active_count <= 65535 is exact in f64 and rounded Debye outputs fit cleanly in f32"
    )]
    fn finalize(self) -> Option<FinalizedDomainDipole> {
        if self.active_count < DIPOLE_MIN_DOMAIN_ACTIVE_RESIDUES {
            return None;
        }
        let inv_n = 1.0 / (self.active_count as f64);
        let com = [
            self.sum_ca[0] * inv_n,
            self.sum_ca[1] * inv_n,
            self.sum_ca[2] * inv_n,
        ];
        let dx = self.sum_q_cb[0] - self.sum_q * com[0];
        let dy = self.sum_q_cb[1] - self.sum_q * com[1];
        let dz = self.sum_q_cb[2] - self.sum_q * com[2];
        let raw_debye = 4.803 * (dx * dx + dy * dy + dz * dz).sqrt();
        let dipole_moment_debye = ((raw_debye * 10.0).round() / 10.0) as f32;
        let dipole_per_100aa =
            (((f64::from(dipole_moment_debye) * 100.0 * inv_n) * 10.0).round() / 10.0) as f32;
        let high_viscosity_dipole_risk = (dipole_moment_debye >= 450.0
            || dipole_per_100aa >= 150.0)
            && self.has_pos_patch
            && self.has_neg_patch;
        Some(FinalizedDomainDipole {
            domain_id: self.domain_id,
            start_idx: self.start_idx,
            dipole_moment_debye,
            dipole_per_100aa,
            high_viscosity_dipole_risk,
        })
    }
}

#[derive(Copy, Clone, Default)]
struct DistinctCap3 {
    ids: [usize; 3],
    len: u8,
}

impl DistinctCap3 {
    #[inline]
    fn insert(&mut self, id: usize) {
        let n = usize::from(self.len);
        if n < 3 && !self.ids[..n].contains(&id) {
            self.ids[n] = id;
            self.len += 1;
        }
    }

    #[inline]
    const fn has_at_least_3(&self) -> bool {
        self.len >= 3
    }
}

#[inline]
fn aabb_min_dist_sq(a: &CaBlockAabb, b: &CaBlockAabb) -> f32 {
    let dx = (a.min_x - b.max_x).max(b.min_x - a.max_x).max(0.0);
    let dy = (a.min_y - b.max_y).max(b.min_y - a.max_y).max(0.0);
    let dz = (a.min_z - b.max_z).max(b.min_z - a.max_z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn find_uf_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn segments_share_domak_packing(
    seg_a: &DipoleStructuredSegment,
    seg_b: &DipoleStructuredSegment,
    frames: &[ResidueHseFrame],
    structured_flags: &[bool],
    blocks: &[CaBlockAabb],
) -> bool {
    let n = frames.len();
    let ba_start = seg_a.start_idx / CA_BLOCK_LEN;
    let ba_end = seg_a.end_idx / CA_BLOCK_LEN;
    let bb_start = seg_b.start_idx / CA_BLOCK_LEN;
    let bb_end = seg_b.end_idx / CA_BLOCK_LEN;

    let mut contact_pairs = 0usize;
    let mut dist_a = DistinctCap3::default();
    let mut dist_b = DistinctCap3::default();

    for (ba, blk_a) in blocks.iter().enumerate().take(ba_end + 1).skip(ba_start) {
        let ia_lo = (ba * CA_BLOCK_LEN).max(seg_a.start_idx);
        let ia_hi = ((ba + 1) * CA_BLOCK_LEN - 1).min(seg_a.end_idx).min(n - 1);
        for (bb, blk_b) in blocks.iter().enumerate().take(bb_end + 1).skip(bb_start) {
            if aabb_min_dist_sq(blk_a, blk_b) > DOMAK_CONTACT_DIST_SQ_MAX {
                continue;
            }
            let ib_lo = (bb * CA_BLOCK_LEN).max(seg_b.start_idx);
            let ib_hi = ((bb + 1) * CA_BLOCK_LEN - 1).min(seg_b.end_idx).min(n - 1);
            for i in ia_lo..=ia_hi {
                if !structured_flags[i] {
                    continue;
                }
                let ca_i = frames[i].ca;
                for j in ib_lo..=ib_hi {
                    if !structured_flags[j] || j.abs_diff(i) < DOMAK_MIN_SEQ_SEP {
                        continue;
                    }
                    let d = sub(frames[j].ca, ca_i);
                    if dot(d, d) <= DOMAK_CONTACT_DIST_SQ_MAX {
                        contact_pairs += 1;
                        dist_a.insert(i);
                        dist_b.insert(j);
                        if contact_pairs >= DOMAK_MIN_CONTACT_PAIRS
                            && dist_a.has_at_least_3()
                            && dist_b.has_at_least_3()
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Segment count <= 65535 fits in u16"
)]
fn merge_domak_packed_dipole_segments(
    segments: &mut [DipoleStructuredSegment],
    frames: &[ResidueHseFrame],
    structured_flags: &[bool],
    tagged_patches: &mut [(u16, ElectrostaticPatchDto)],
) {
    let k = segments.len();
    let has_same_compartment_pair = segments
        .windows(2)
        .any(|w| w[0].compartment_id == w[1].compartment_id);
    if !has_same_compartment_pair {
        return;
    }

    let blocks = CaBlockAabb::from_points_with(frames, |f| f.ca);
    let mut stack_parent = [0usize; 16];
    let mut heap_parent: Vec<usize> = Vec::new();
    let parent: &mut [usize] = if k <= stack_parent.len() {
        for (idx, slot) in stack_parent[..k].iter_mut().enumerate() {
            *slot = idx;
        }
        &mut stack_parent[..k]
    } else {
        heap_parent.extend(0..k);
        &mut heap_parent
    };

    for a in 0..k {
        for b in (a + 1)..k {
            if segments[a].compartment_id != segments[b].compartment_id {
                continue;
            }
            let ra = find_uf_root(parent, a);
            let rb = find_uf_root(parent, b);
            if ra == rb {
                continue;
            }
            if segments_share_domak_packing(
                &segments[a],
                &segments[b],
                frames,
                structured_flags,
                &blocks,
            ) {
                let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                parent[hi] = lo;
            }
        }
    }

    for s in 0..k {
        let r = find_uf_root(parent, s);
        if r != s {
            let child_acc = segments[s].acc;
            segments[r].acc.merge_from(&child_acc);
            segments[s].acc.active_count = 0;
        }
    }

    for (dom_id, _) in tagged_patches.iter_mut() {
        let idx = usize::from(*dom_id);
        if idx < k {
            *dom_id = find_uf_root(parent, idx) as u16;
        }
    }
}

fn update_best_domain_dipole(
    best: &mut Option<FinalizedDomainDipole>,
    cand: FinalizedDomainDipole,
) {
    let replace = best.is_none_or(|cur| {
        cand.high_viscosity_dipole_risk
            .cmp(&cur.high_viscosity_dipole_risk)
            .then_with(|| cand.dipole_per_100aa.total_cmp(&cur.dipole_per_100aa))
            .then_with(|| cand.dipole_moment_debye.total_cmp(&cur.dipole_moment_debye))
            .then_with(|| cur.start_idx.cmp(&cand.start_idx))
            .is_gt()
    });
    if replace {
        *best = Some(cand);
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue index i + 1 and segment count <= 65535 fit in u16"
)]
fn partition_structured_dipole_segments(
    input: &ElectrostaticPatchDipoleInput<'_>,
    tagged_patches: &mut Vec<(u16, ElectrostaticPatchDto)>,
) -> Vec<DipoleStructuredSegment> {
    let n = input.frames.len();
    let mut segments: Vec<DipoleStructuredSegment> = Vec::with_capacity(2);
    let mut cur_seg: Option<DipoleStructuredSegment> = None;
    let mut compartment_id = 0u16;
    let mut unstructured_run = 0usize;
    let mut topo_excluded_run = 0usize;
    let mut in_tm_barrier = false;

    for i in 0..n {
        if is_mask_set(input.topology_exclude_mask, i) {
            topo_excluded_run += 1;
            if topo_excluded_run >= DIPOLE_TM_BREAK_MIN_LEN && !in_tm_barrier {
                in_tm_barrier = true;
                if let Some(seg) = cur_seg.take() {
                    segments.push(seg);
                }
                compartment_id = compartment_id.saturating_add(1);
            }
        } else {
            topo_excluded_run = 0;
            in_tm_barrier = false;
        }

        if !input.structured_flags[i] {
            unstructured_run += 1;
            if unstructured_run >= DIPOLE_IDR_BREAK_MIN_LEN
                && let Some(seg) = cur_seg.take()
            {
                segments.push(seg);
            }
            continue;
        }

        unstructured_run = 0;
        let seg_id = segments.len() as u16;
        let seg = cur_seg.get_or_insert_with(|| DipoleStructuredSegment {
            compartment_id,
            start_idx: i,
            end_idx: i,
            acc: DomainDipoleAccumulator::new(seg_id),
        });
        seg.end_idx = i;

        if is_mask_set(input.quaternary_interface_mask, i) {
            continue;
        }

        seg.acc.record_residue(
            i,
            input.frames[i].ca,
            input.resolved_cbs[i],
            input.charges[i],
        );
        let up = input.frames[i].up;
        let phi_val = (input.phi[i] * 100.0).round() / 100.0;
        if input.charges[i] != 0.0
            && up <= SURFACE_LIABILITY_HSE_UP_MAX
            && phi_val.abs() >= ELECTROSTATIC_PATCH_PHI_THRESHOLD
        {
            let polarity = if phi_val > 0.0 {
                seg.acc.has_pos_patch = true;
                ElectrostaticPatchPolarity::Positive
            } else {
                seg.acc.has_neg_patch = true;
                ElectrostaticPatchPolarity::Negative
            };
            tagged_patches.push((
                seg_id,
                ElectrostaticPatchDto {
                    residue_1based: (i + 1) as u16,
                    residue: input.seq[i].to_char(),
                    potential_phi: phi_val,
                    polarity,
                    hse_up: up,
                },
            ));
        }
    }

    if let Some(seg) = cur_seg.take() {
        segments.push(seg);
    }

    segments
}

fn collect_electrostatic_patches_and_dipole(
    input: &ElectrostaticPatchDipoleInput<'_>,
) -> (Vec<ElectrostaticPatchDto>, f32, f32, bool) {
    let mut tagged_patches: Vec<(u16, ElectrostaticPatchDto)> = Vec::new();
    let mut segments = partition_structured_dipole_segments(input, &mut tagged_patches);

    merge_domak_packed_dipole_segments(
        &mut segments,
        input.frames,
        input.structured_flags,
        &mut tagged_patches,
    );

    let mut best_dom: Option<FinalizedDomainDipole> = None;
    for seg in &segments {
        if let Some(fin) = seg.acc.finalize() {
            update_best_domain_dipole(&mut best_dom, fin);
        }
    }

    let prioritized_dom = best_dom
        .filter(|d| d.high_viscosity_dipole_risk)
        .map(|d| d.domain_id);
    tagged_patches.sort_by(|a, b| {
        let a_prio = prioritized_dom.is_some_and(|id| a.0 == id);
        let b_prio = prioritized_dom.is_some_and(|id| b.0 == id);
        b_prio
            .cmp(&a_prio)
            .then_with(|| {
                a.1.potential_phi
                    .abs()
                    .total_cmp(&b.1.potential_phi.abs())
                    .reverse()
            })
            .then_with(|| a.1.residue_1based.cmp(&b.1.residue_1based))
    });
    tagged_patches.truncate(MAX_REPORTED_HOTSPOTS);
    let electrostatic_patches = tagged_patches.into_iter().map(|(_, p)| p).collect();

    if let Some(win) = best_dom {
        (
            electrostatic_patches,
            win.dipole_moment_debye,
            win.dipole_per_100aa,
            win.high_viscosity_dipole_risk,
        )
    } else {
        (electrostatic_patches, 0.0, 0.0, false)
    }
}

struct SapDebyePairBuffers<'a> {
    frames: &'a [ResidueHseFrame],
    resolved_cbs: &'a [[f32; 3]],
    structured_flags: &'a [bool],
    exposed_hydro: &'a [f32],
    charges: &'a [f32],
    sap: &'a mut [f32],
    phi: &'a mut [f32],
    salt_bridges: &'a mut [u8],
}

#[inline]
fn eval_sap_debye_span(
    i: usize,
    j_range: core::ops::Range<usize>,
    check_sap: bool,
    bufs: &mut SapDebyePairBuffers<'_>,
) {
    let ca_i = bufs.frames[i].ca;
    let cb_i = bufs.resolved_cbs[i];
    let eh_i = bufs.exposed_hydro[i];
    let q_i = bufs.charges[i];
    let struct_i = bufs.structured_flags[i];

    for j in j_range {
        if check_sap {
            let eh_j = bufs.exposed_hydro[j];
            if eh_i != 0.0 || eh_j != 0.0 {
                let d_ca = sub(bufs.frames[j].ca, ca_i);
                let d_ca_sq = dot(d_ca, d_ca);
                if d_ca_sq <= 64.0 {
                    let w = (-d_ca_sq / 36.0).exp();
                    bufs.sap[i] += w * eh_j;
                    bufs.sap[j] += w * eh_i;
                }
            }
        }
        let q_j = bufs.charges[j];
        if q_i != 0.0 || q_j != 0.0 {
            let d_cb = sub(bufs.resolved_cbs[j], cb_i);
            let d_cb_sq = dot(d_cb, d_cb);
            if d_cb_sq <= 225.0 {
                let dist = d_cb_sq.sqrt();
                let screened = 4.50 * (-dist / 7.80).exp() / dist.max(2.50);
                bufs.phi[i] += q_j * screened;
                bufs.phi[j] += q_i * screened;
                if d_cb_sq <= 36.0 && q_i * q_j < 0.0 && struct_i && bufs.structured_flags[j] {
                    bufs.salt_bridges[i] = bufs.salt_bridges[i].saturating_add(1);
                    bufs.salt_bridges[j] = bufs.salt_bridges[j].saturating_add(1);
                }
            }
        }
    }
}

#[inline]
fn accumulate_sap_and_debye_pairs(bufs: &mut SapDebyePairBuffers<'_>) {
    let len = bufs.exposed_hydro.len();
    if len < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..len {
            eval_sap_debye_span(i, (i + 1)..len, true, bufs);
        }
    } else {
        let ca_blocks = CaBlockAabb::from_points_with(bufs.frames, |f| f.ca);
        let cb_blocks = CaBlockAabb::from_points_with(bufs.resolved_cbs, |&cb| cb);
        for i in 0..len {
            let ca_i = bufs.frames[i].ca;
            let cb_i = bufs.resolved_cbs[i];
            let eh_i = bufs.exposed_hydro[i];
            let q_i = bufs.charges[i];
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for b in start_blk..ca_blocks.len() {
                let sap_close = ca_blocks[b].min_dist_sq_to_point(ca_i) <= 64.0;
                let debye_close = cb_blocks[b].min_dist_sq_to_point(cb_i) <= 225.0;
                if !sap_close && !debye_close {
                    continue;
                }
                let j_start = (b * CA_BLOCK_LEN).max(i + 1);
                let j_end = ((b + 1) * CA_BLOCK_LEN).min(len);
                if !sap_close
                    && q_i == 0.0
                    && bufs.charges[j_start..j_end].iter().all(|&q| q == 0.0)
                {
                    continue;
                }
                let _ = eh_i;
                eval_sap_debye_span(i, j_start..j_end, sap_close, bufs);
            }
        }
    }
    for s in bufs.sap.iter_mut() {
        *s = s.max(0.0);
    }
}

fn compute_propka_lite_3d_pi(
    input: &HseSapInput<'_>,
    frames: &[ResidueHseFrame],
    structured_flags: &[bool],
    salt_bridges: &[u8],
    cys_states: &[Option<CysRedoxState>],
) -> Option<f32> {
    let seq = input.residues?;
    let len = frames.len().min(seq.len());
    let (atom_in_mature_mask, unmodeled_mature_residues) = match input.propka_domain {
        PropkaDomainSpec::InsufficientCoverage => return None,
        PropkaDomainSpec::FullAtomChain => (None, &[][..]),
        PropkaDomainSpec::MatureConstructSlice {
            atom_in_mature_mask,
            unmodeled_mature_residues,
        } => (Some(atom_in_mature_mask), unmodeled_mature_residues),
    };
    if len == 0 && unmodeled_mature_residues.is_empty() {
        return None;
    }

    let mut unshifted_comp = pvault_core::biophysics::AaComposition::EMPTY;
    let mut shifted_acidic_pkas = Vec::new();
    let mut shifted_basic_pkas = Vec::new();
    let mut has_any_mature_residue = false;

    for &res in unmodeled_mature_residues {
        has_any_mature_residue = true;
        unshifted_comp.add_residue(res);
    }

    for (i, &res) in seq.iter().take(len).enumerate() {
        if let Some(mask) = atom_in_mature_mask
            && !mask.get(i).copied().unwrap_or(false)
        {
            continue;
        }
        has_any_mature_residue = true;
        if matches!(
            cys_states.get(i).copied().flatten(),
            Some(CysRedoxState::DisulfideBridged | CysRedoxState::MetalCoordinated)
        ) {
            continue;
        }
        let Some((pka0, is_acid)) = (match res {
            Residue::D => Some((4.05f32, true)),
            Residue::E => Some((4.45f32, true)),
            Residue::C => Some((9.00f32, true)),
            Residue::Y => Some((10.00f32, true)),
            Residue::H => Some((5.98f32, false)),
            Residue::K => Some((10.00f32, false)),
            Residue::R => Some((12.00f32, false)),
            _ => None,
        }) else {
            continue;
        };

        let apply_3d_shift = structured_flags.get(i).copied().unwrap_or(false)
            && !is_mask_set(input.quaternary_interface_mask, i);
        if apply_3d_shift {
            let burial_excess = frames[i].up.saturating_sub(12);
            let n_salt = salt_bridges.get(i).copied().unwrap_or(0).min(2);
            if burial_excess == 0 && n_salt == 0 {
                unshifted_comp.add_residue(res);
            } else {
                let sign_q = if is_acid { -1.0f32 } else { 1.0f32 };
                let delta_burial = -sign_q * 0.08 * f32::from(burial_excess);
                let delta_salt = sign_q * 0.40 * f32::from(n_salt);
                let pka = (pka0 + delta_burial + delta_salt).clamp(1.50, 13.50);
                if is_acid {
                    shifted_acidic_pkas.push(pka);
                } else {
                    shifted_basic_pkas.push(pka);
                }
            }
        } else {
            unshifted_comp.add_residue(res);
        }
    }

    if !has_any_mature_residue {
        return None;
    }

    let mut lo = 0.0f32;
    let mut hi = 14.0f32;
    for _ in 0..12 {
        let mid = f32::midpoint(lo, hi);
        let mut net_q = unshifted_comp.net_charge_at_ph_including_termini(mid);
        for &pka in &shifted_basic_pkas {
            net_q += 1.0 / (1.0 + 10.0f32.powf(mid - pka));
        }
        for &pka in &shifted_acidic_pkas {
            net_q -= 1.0 / (1.0 + 10.0f32.powf(pka - mid));
        }
        if net_q > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(((f32::midpoint(lo, hi)) * 100.0).round() / 100.0)
}

/// Marks inter-chain 3D quaternary contact residues (`d_Ca <= 10.0 Å` or `d_Cb <= 8.0 Å`)
/// between two chains `atoms_a` and `atoms_b` that share a co-crystallized complex coordinate frame (`RM-116`).
pub fn mark_interchain_3d_interface_pair(
    atoms_a: &[BackboneResidueAtoms],
    mask_a: &mut [bool],
    atoms_b: &[BackboneResidueAtoms],
    mask_b: &mut [bool],
) {
    let len_a = atoms_a.len().min(mask_a.len());
    let len_b = atoms_b.len().min(mask_b.len());
    if len_a == 0 || len_b == 0 {
        return;
    }

    let mut min_a = [f32::INFINITY; 3];
    let mut max_a = [f32::NEG_INFINITY; 3];
    for a in &atoms_a[..len_a] {
        for k in 0..3 {
            min_a[k] = min_a[k].min(a.ca[k]);
            max_a[k] = max_a[k].max(a.ca[k]);
        }
    }
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    for b in &atoms_b[..len_b] {
        for k in 0..3 {
            min_b[k] = min_b[k].min(b.ca[k]);
            max_b[k] = max_b[k].max(b.ca[k]);
        }
    }
    for k in 0..3 {
        if max_a[k] + 10.0 < min_b[k] || max_b[k] + 10.0 < min_a[k] {
            return;
        }
    }

    for i in 0..len_a {
        let ca_i = atoms_a[i].ca;
        let cb_i = atoms_a[i].cb;
        for j in 0..len_b {
            let d_ca = sub(atoms_b[j].ca, ca_i);
            let ca_sq = dot(d_ca, d_ca);
            if ca_sq <= 100.0 {
                mask_a[i] = true;
                mask_b[j] = true;
                continue;
            }
            let d_cb = sub(atoms_b[j].cb, cb_i);
            if dot(d_cb, d_cb) <= 64.0 {
                mask_a[i] = true;
                mask_b[j] = true;
            }
        }
    }
}

struct CysAuditOutcome {
    per_residue_state: Vec<Option<CysRedoxState>>,
    disulfide_pairs: Vec<DisulfideCysPairDto>,
    exposed_free_cysteines: Vec<ExposedFreeCysDto>,
    buried_free_cysteines_count: u16,
    metal_coordinated_cysteines_count: u16,
    metal_coordinated_residues: Vec<u16>,
}

#[derive(Copy, Clone)]
struct MetalLigandNode {
    seq_idx: usize,
    is_cys: bool,
    ca: [f32; 3],
    cb: [f32; 3],
    unit_dir: [f32; 3],
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum DonorShell {
    Cys,
    HisNd1,
    HisNe2,
}

impl DonorShell {
    #[inline]
    const fn target_radius(self) -> f32 {
        match self {
            Self::Cys => 3.40,
            Self::HisNd1 => 3.50,
            Self::HisNe2 => 5.55,
        }
    }

    #[inline]
    fn accepts_geometry(self, r_cb: f32, r_ca: f32, cos_u: f32) -> bool {
        match self {
            Self::Cys => (2.80..=4.25).contains(&r_cb) && r_ca >= 2.95 && cos_u >= -0.40,
            Self::HisNd1 => (3.00..=4.10).contains(&r_cb) && r_ca >= 3.10 && cos_u >= -0.35,
            Self::HisNe2 => {
                (4.65..=6.15).contains(&r_cb) && r_ca >= 4.50 && (0.05..=0.85).contains(&cos_u)
            }
        }
    }
}

#[inline]
fn passes_metal_backbone_prefilter(a: &MetalLigandNode, b: &MetalLigandNode) -> bool {
    let d_ca = sub(b.ca, a.ca);
    if dot(d_ca, d_ca) > 13.80 * 13.80 {
        return false;
    }
    let d_cb = sub(b.cb, a.cb);
    let cb_sq = dot(d_cb, d_cb);
    if cb_sq < 3.00 * 3.00 {
        return false;
    }
    let max_cb = match (a.is_cys, b.is_cys) {
        (true, true) => 8.00,
        (true, false) | (false, true) => 9.80,
        (false, false) => 11.00,
    };
    cb_sq <= max_cb * max_cb
}

#[inline]
fn is_non_local_covalent_disulfide(a: &MetalLigandNode, b: &MetalLigandNode) -> bool {
    if !a.is_cys || !b.is_cys || a.seq_idx.abs_diff(b.seq_idx) < 7 {
        return false;
    }
    let d_ca = sub(b.ca, a.ca);
    let d_cb = sub(b.cb, a.cb);
    dot(d_ca, d_ca) <= DISULFIDE_CA_CUTOFF_A * DISULFIDE_CA_CUTOFF_A
        && dot(d_cb, d_cb) <= DISULFIDE_CB_CUTOFF_A * DISULFIDE_CB_CUTOFF_A
}

fn trilaterate_three_spheres(
    p0: [f32; 3],
    r0: f32,
    p1: [f32; 3],
    r1: f32,
    p2: [f32; 3],
    r2: f32,
    seeds: &mut Vec<[f32; 3]>,
) {
    let v01 = sub(p1, p0);
    let d_sq = dot(v01, v01);
    if d_sq <= 1e-6 {
        return;
    }
    let d = d_sq.sqrt();
    let ex = [v01[0] / d, v01[1] / d, v01[2] / d];
    let v02 = sub(p2, p0);
    let ix = dot(ex, v02);
    let v_perp = [
        ix.mul_add(-ex[0], v02[0]),
        ix.mul_add(-ex[1], v02[1]),
        ix.mul_add(-ex[2], v02[2]),
    ];
    let jy_sq = dot(v_perp, v_perp);
    if jy_sq <= 1e-6 {
        return;
    }
    let jy = jy_sq.sqrt();
    let ey = [v_perp[0] / jy, v_perp[1] / jy, v_perp[2] / jy];
    let ez = cross(ex, ey);
    let x = (r0 * r0 - r1 * r1 + d_sq) / (2.0 * d);
    let y = (r0 * r0 - r2 * r2 + ix * ix + jy_sq - 2.0 * ix * x) / (2.0 * jy);
    let base = [
        p0[0] + x * ex[0] + y * ey[0],
        p0[1] + x * ex[1] + y * ey[1],
        p0[2] + x * ex[2] + y * ey[2],
    ];
    let z_sq = r0 * r0 - x * x - y * y;
    if z_sq > 1e-6 {
        let z = z_sq.sqrt();
        seeds.push([
            base[0] + z * ez[0],
            base[1] + z * ez[1],
            base[2] + z * ez[2],
        ]);
        seeds.push([
            base[0] - z * ez[0],
            base[1] - z * ez[1],
            base[2] - z * ez[2],
        ]);
    } else {
        seeds.push(base);
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Clique size k is 3 or 4, exact in f32"
)]
fn project_onto_donor_shells(
    nodes: &[&MetalLigandNode],
    shells: &[DonorShell],
    mut z: [f32; 3],
) -> [f32; 3] {
    let inv_k = 1.0 / (nodes.len() as f32);
    for _ in 0..12 {
        let mut acc = [0.0f32; 3];
        for (node, shell) in nodes.iter().zip(shells.iter()) {
            let dir = sub(z, node.cb);
            let dir_sq = dot(dir, dir);
            let unit = if dir_sq > 1e-8 {
                let inv = 1.0 / dir_sq.sqrt();
                [dir[0] * inv, dir[1] * inv, dir[2] * inv]
            } else {
                node.unit_dir
            };
            let r = shell.target_radius();
            acc[0] += node.cb[0] + r * unit[0];
            acc[1] += node.cb[1] + r * unit[1];
            acc[2] += node.cb[2] + r * unit[2];
        }
        z = [acc[0] * inv_k, acc[1] * inv_k, acc[2] * inv_k];
    }
    z
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Clique size k is 3 or 4, exact in f32"
)]
fn validate_metal_center(
    nodes: &[&MetalLigandNode],
    shells: &[DonorShell],
    z: [f32; 3],
) -> Option<f32> {
    let k = nodes.len();
    let mut radial_w = [[0.0f32; 3]; 4];
    let mut sum_w = [0.0f32; 3];
    let mut err_sq = 0.0f32;

    for (m, (&node, &shell)) in nodes.iter().zip(shells.iter()).enumerate() {
        let v_cb = sub(z, node.cb);
        let r_cb_sq = dot(v_cb, v_cb);
        if r_cb_sq <= 1e-6 {
            return None;
        }
        let r_cb = r_cb_sq.sqrt();
        let v_ca = sub(z, node.ca);
        let r_ca = dot(v_ca, v_ca).sqrt();
        let inv_rcb = 1.0 / r_cb;
        let cos_u = dot(node.unit_dir, v_cb) * inv_rcb;
        if !shell.accepts_geometry(r_cb, r_ca, cos_u) {
            return None;
        }
        let w = [-v_cb[0] * inv_rcb, -v_cb[1] * inv_rcb, -v_cb[2] * inv_rcb];
        for prev in radial_w.iter().take(m) {
            if dot(*prev, w) > 0.55 {
                return None;
            }
        }
        radial_w[m] = w;
        sum_w[0] += w[0];
        sum_w[1] += w[1];
        sum_w[2] += w[2];
        let dr = r_cb - shell.target_radius();
        err_sq += dr * dr;
    }

    let inv_k = 1.0 / (k as f32);
    let mean_w_norm = dot(sum_w, sum_w).sqrt() * inv_k;
    let max_resultant = if k == 4 { 0.55 } else { 0.60 };
    if mean_w_norm > max_resultant {
        return None;
    }
    Some(err_sq * inv_k)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Clique size k is 3 or 4, exact in f32"
)]
fn solve_clique_metal_center(nodes: &[&MetalLigandNode]) -> Option<f32> {
    let k = nodes.len();
    if !nodes.iter().any(|n| n.is_cys) {
        return None;
    }
    let mut has_local_chelation = false;
    for a in 0..k {
        for b in (a + 1)..k {
            let sep = nodes[a].seq_idx.abs_diff(nodes[b].seq_idx);
            if (1..=6).contains(&sep) {
                has_local_chelation = true;
            }
            if k == 3 && is_non_local_covalent_disulfide(nodes[a], nodes[b]) {
                return None;
            }
        }
    }
    if !has_local_chelation {
        return None;
    }

    let his_count = nodes.iter().filter(|n| !n.is_cys).count();
    let combos = 1usize << his_count;
    let inv_k = 1.0 / (k as f32);
    let centroid = nodes.iter().fold([0.0f32; 3], |acc, n| {
        [
            acc[0] + n.cb[0] * inv_k,
            acc[1] + n.cb[1] * inv_k,
            acc[2] + n.cb[2] * inv_k,
        ]
    });

    let mut best_err: Option<f32> = None;
    let mut shells = [DonorShell::Cys; 4];
    let mut seeds = Vec::with_capacity(10);
    for mask in 0..combos {
        let mut his_bit = 0usize;
        for (slot, node) in shells.iter_mut().zip(nodes.iter()) {
            if node.is_cys {
                *slot = DonorShell::Cys;
            } else {
                *slot = if ((mask >> his_bit) & 1) == 0 {
                    DonorShell::HisNd1
                } else {
                    DonorShell::HisNe2
                };
                his_bit += 1;
            }
        }
        let active_shells = &shells[..k];
        seeds.clear();
        seeds.push(centroid);
        trilaterate_three_spheres(
            nodes[0].cb,
            active_shells[0].target_radius(),
            nodes[1].cb,
            active_shells[1].target_radius(),
            nodes[2].cb,
            active_shells[2].target_radius(),
            &mut seeds,
        );
        if k == 4 {
            trilaterate_three_spheres(
                nodes[0].cb,
                active_shells[0].target_radius(),
                nodes[1].cb,
                active_shells[1].target_radius(),
                nodes[3].cb,
                active_shells[3].target_radius(),
                &mut seeds,
            );
        }
        for &seed in &seeds {
            for z in [seed, project_onto_donor_shells(nodes, active_shells, seed)] {
                if let Some(err) = validate_metal_center(nodes, active_shells, z)
                    && best_err.is_none_or(|b| err < b)
                {
                    best_err = Some(err);
                }
            }
        }
    }
    best_err
}

struct MetalCliqueCommitState<'a> {
    nodes: &'a [MetalLigandNode],
    assigned: &'a mut [bool],
    per_residue_state: &'a mut [Option<CysRedoxState>],
    coordinated_1based: &'a mut Vec<u16>,
    clique_spans_1based: &'a mut Vec<[u16; 2]>,
    metal_cys_count: &'a mut u16,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "1-based residue positions <= 65535 fit in u16"
)]
fn commit_disjoint_metal_cliques<const K: usize>(
    mut candidates: Vec<(f32, [usize; K])>,
    state: &mut MetalCliqueCommitState<'_>,
) {
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, group) in candidates {
        if group.iter().all(|&u| !state.assigned[u]) {
            let mut min_pos = u16::MAX;
            let mut max_pos = 0u16;
            for u in group {
                state.assigned[u] = true;
                let idx = state.nodes[u].seq_idx;
                let pos_1based = (idx + 1) as u16;
                min_pos = min_pos.min(pos_1based);
                max_pos = max_pos.max(pos_1based);
                state.coordinated_1based.push(pos_1based);
                if state.nodes[u].is_cys {
                    state.per_residue_state[idx] = Some(CysRedoxState::MetalCoordinated);
                    *state.metal_cys_count = state.metal_cys_count.saturating_add(1);
                }
            }
            if min_pos <= max_pos {
                state.clique_spans_1based.push([min_pos, max_pos]);
            }
        }
    }
}

fn detect_metal_coordination_cliques(
    atoms: &[BackboneResidueAtoms],
    frames: Option<&[ResidueHseFrame]>,
    seq: &[Residue],
    topology_exclude_mask: Option<&[bool]>,
    per_residue_state: &mut [Option<CysRedoxState>],
    clique_spans_1based: &mut Vec<[u16; 2]>,
) -> (u16, Vec<u16>) {
    let len = atoms
        .len()
        .min(seq.len())
        .min(frames.map_or(usize::MAX, <[ResidueHseFrame]>::len));
    let nodes: Vec<MetalLigandNode> = (0..len)
        .filter(|&i| {
            matches!(seq[i], Residue::C | Residue::H) && !is_mask_set(topology_exclude_mask, i)
        })
        .map(|i| MetalLigandNode {
            seq_idx: i,
            is_cys: seq[i] == Residue::C,
            ca: atoms[i].ca,
            cb: resolve_residue_cb(&atoms[i]),
            unit_dir: frames.map_or_else(
                || compute_outward_sidechain_unit_vector(atoms, i),
                |fs| fs[i].unit_dir,
            ),
        })
        .collect();
    let m = nodes.len();
    if m < 3 {
        return (0, Vec::new());
    }

    let mut adj = vec![Vec::<usize>::new(); m];
    let mut edge_mat = vec![false; m * m];
    for u in 0..m {
        for v in (u + 1)..m {
            if passes_metal_backbone_prefilter(&nodes[u], &nodes[v]) {
                adj[u].push(v);
                edge_mat[u * m + v] = true;
                edge_mat[v * m + u] = true;
            }
        }
    }

    let mut assigned = vec![false; m];
    let mut coordinated_1based = Vec::new();
    let mut metal_cys_count = 0u16;

    // Pass 1: disjoint 4-ligand cliques (`|K| = 4`) prioritized over 3-ligand cliques
    let mut cliques4: Vec<(f32, [usize; 4])> = Vec::new();
    for u0 in 0..m {
        for (p1, &u1) in adj[u0].iter().enumerate() {
            for (p2, &u2) in adj[u0].iter().enumerate().skip(p1 + 1) {
                if !edge_mat[u1 * m + u2] {
                    continue;
                }
                for &u3 in adj[u0].iter().skip(p2 + 1) {
                    if edge_mat[u1 * m + u3]
                        && edge_mat[u2 * m + u3]
                        && let Some(err) = solve_clique_metal_center(&[
                            &nodes[u0], &nodes[u1], &nodes[u2], &nodes[u3],
                        ])
                    {
                        cliques4.push((err, [u0, u1, u2, u3]));
                    }
                }
            }
        }
    }
    let mut commit_state = MetalCliqueCommitState {
        nodes: &nodes,
        assigned: &mut assigned,
        per_residue_state,
        coordinated_1based: &mut coordinated_1based,
        clique_spans_1based,
        metal_cys_count: &mut metal_cys_count,
    };
    commit_disjoint_metal_cliques(cliques4, &mut commit_state);

    // Pass 2: disjoint 3-ligand cliques (`|K| = 3`) over remaining unassigned `{Cys, His}` ligands
    let mut cliques3: Vec<(f32, [usize; 3])> = Vec::new();
    for u0 in 0..m {
        if commit_state.assigned[u0] {
            continue;
        }
        for (p1, &u1) in adj[u0].iter().enumerate() {
            if commit_state.assigned[u1] {
                continue;
            }
            for &u2 in adj[u0].iter().skip(p1 + 1) {
                if !commit_state.assigned[u2]
                    && edge_mat[u1 * m + u2]
                    && let Some(err) =
                        solve_clique_metal_center(&[&nodes[u0], &nodes[u1], &nodes[u2]])
                {
                    cliques3.push((err, [u0, u1, u2]));
                }
            }
        }
    }
    commit_disjoint_metal_cliques(cliques3, &mut commit_state);

    coordinated_1based.sort_unstable();
    coordinated_1based.dedup();
    (metal_cys_count, coordinated_1based)
}

/// Fast $O(|C + H|)$ Stage-2 helper extracting 1-based `(holo_metal_spans, disulfide_bridge_spans)`
/// on `atoms` without running full $O(N^2)$ hemisphere neighbor counts (`INV-WAVE4-CORE-ANCHOR-UNION-1`,
/// `INV-WAVE4-SPINE-DAG-6`).
#[must_use]
pub fn detect_3d_metal_and_disulfide_anchor_spans(
    atoms: &[BackboneResidueAtoms],
    seq: &[Residue],
    motif_metal_ligand_mask: Option<&[bool]>,
) -> (Vec<[u16; 2]>, Vec<[u16; 2]>) {
    let len = atoms.len().min(seq.len());
    if len == 0 {
        return (Vec::new(), Vec::new());
    }
    let cys_positions: Vec<usize> = (0..len).filter(|&i| seq[i] == Residue::C).collect();
    if cys_positions.is_empty() && !seq[..len].contains(&Residue::H) {
        return (Vec::new(), Vec::new());
    }
    let mut per_residue_state = vec![None; len];
    let mut holo_metal_spans = Vec::new();
    let _ = detect_metal_coordination_cliques(
        atoms,
        None,
        seq,
        None,
        &mut per_residue_state,
        &mut holo_metal_spans,
    );
    if let Some(mask) = motif_metal_ligand_mask {
        for i in 0..len.min(mask.len()) {
            if mask[i] && seq[i] == Residue::C {
                per_residue_state[i] = Some(CysRedoxState::MetalCoordinated);
            }
        }
    }
    let disulfide_spans = pair_remaining_disulfide_cysteines(
        atoms,
        &cys_positions,
        &mut per_residue_state,
        usize::MAX,
    )
    .into_iter()
    .map(|p| [p.res_i_1based, p.res_j_1based])
    .collect();
    (holo_metal_spans, disulfide_spans)
}

#[inline]
fn evaluate_disulfide_pair_candidate(
    atoms: &[BackboneResidueAtoms],
    i: usize,
    j: usize,
) -> Option<(f32, f32)> {
    let sep = j.saturating_sub(i);
    if sep < 2 {
        return None;
    }
    let d_ca = sub(atoms[j].ca, atoms[i].ca);
    let ca_sq = dot(d_ca, d_ca);
    if ca_sq > DISULFIDE_CA_CUTOFF_A * DISULFIDE_CA_CUTOFF_A {
        return None;
    }
    let d_cb = sub(atoms[j].cb, atoms[i].cb);
    let cb_sq = dot(d_cb, d_cb);
    if sep <= 3 {
        if cb_sq <= DISULFIDE_CB_SHORT_SEP_MAX_A * DISULFIDE_CB_SHORT_SEP_MAX_A {
            return Some((cb_sq.sqrt(), ca_sq.sqrt()));
        }
        return None;
    }
    if cb_sq <= DISULFIDE_CB_CUTOFF_A * DISULFIDE_CB_CUTOFF_A {
        return Some((cb_sq.sqrt(), ca_sq.sqrt()));
    }
    if cb_sq <= DISULFIDE_CB_NERF_MAX_A * DISULFIDE_CB_NERF_MAX_A {
        let cb_dist = cb_sq.sqrt();
        let ca_dist = ca_sq.sqrt();
        let cb_vec_i = sub(atoms[i].cb, atoms[i].ca);
        let cb_vec_j = sub(atoms[j].cb, atoms[j].ca);
        if cb_dist < ca_dist + 0.30 && dot(d_ca, cb_vec_i) > 0.0 && dot(d_ca, cb_vec_j) < 0.0 {
            return Some((cb_dist, ca_dist));
        }
    }
    None
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue 1-based positions <= 65535 fit in u16"
)]
fn apply_motif_metal_ligand_mask(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    len: usize,
    per_residue_state: &mut [Option<CysRedoxState>],
    metal_cys_count: &mut u16,
    metal_coordinated_residues: &mut Vec<u16>,
) {
    let Some(mask) = input.motif_metal_ligand_mask else {
        return;
    };
    for i in 0..len.min(mask.len()) {
        if !mask[i] || is_mask_set(input.topology_exclude_mask, i) {
            continue;
        }
        if matches!(seq[i], Residue::C | Residue::H) {
            metal_coordinated_residues.push((i + 1) as u16);
            if seq[i] == Residue::C && per_residue_state[i].is_none() {
                per_residue_state[i] = Some(CysRedoxState::MetalCoordinated);
                *metal_cys_count = metal_cys_count.saturating_add(1);
            }
        }
    }
    metal_coordinated_residues.sort_unstable();
    metal_coordinated_residues.dedup();
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue 1-based positions <= 65535 fit in u16"
)]
fn pair_remaining_disulfide_cysteines(
    atoms: &[BackboneResidueAtoms],
    cys_positions: &[usize],
    per_residue_state: &mut [Option<CysRedoxState>],
    max_reported: usize,
) -> Vec<DisulfideCysPairDto> {
    let mut candidates: Vec<(f32, f32, usize, usize)> = Vec::new();
    for (idx_a, &i) in cys_positions.iter().enumerate() {
        if per_residue_state[i].is_some() {
            continue;
        }
        for &j in cys_positions.iter().skip(idx_a + 1) {
            if per_residue_state[j].is_none()
                && let Some((cb_dist, ca_dist)) = evaluate_disulfide_pair_candidate(atoms, i, j)
            {
                candidates.push((cb_dist, ca_dist, i, j));
            }
        }
    }

    candidates.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    let mut disulfide_pairs = Vec::new();
    for (cb_dist, ca_dist, i, j) in candidates {
        if per_residue_state[i].is_none() && per_residue_state[j].is_none() {
            per_residue_state[i] = Some(CysRedoxState::DisulfideBridged);
            per_residue_state[j] = Some(CysRedoxState::DisulfideBridged);
            if disulfide_pairs.len() < max_reported {
                disulfide_pairs.push(DisulfideCysPairDto {
                    res_i_1based: (i + 1) as u16,
                    res_j_1based: (j + 1) as u16,
                    cb_distance_a: (cb_dist * 100.0).round() / 100.0,
                    ca_distance_a: (ca_dist * 100.0).round() / 100.0,
                });
            }
        }
    }
    disulfide_pairs
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue 1-based positions <= 65535 fit in u16"
)]
fn audit_3d_cysteines(input: &HseSapInput<'_>, frames: &[ResidueHseFrame]) -> CysAuditOutcome {
    let n = frames.len();
    let mut per_residue_state = vec![None; n];
    let Some(seq) = input.residues else {
        return CysAuditOutcome {
            per_residue_state,
            disulfide_pairs: Vec::new(),
            exposed_free_cysteines: Vec::new(),
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: 0,
            metal_coordinated_residues: Vec::new(),
        };
    };
    let len = n.min(seq.len());
    let cys_positions: Vec<usize> = (0..len)
        .filter(|&i| seq[i] == Residue::C && !is_mask_set(input.topology_exclude_mask, i))
        .collect();
    if cys_positions.is_empty() {
        let mut metal_cys_count = 0u16;
        let mut metal_coordinated_residues = Vec::new();
        apply_motif_metal_ligand_mask(
            input,
            seq,
            len,
            &mut per_residue_state,
            &mut metal_cys_count,
            &mut metal_coordinated_residues,
        );
        return CysAuditOutcome {
            per_residue_state,
            disulfide_pairs: Vec::new(),
            exposed_free_cysteines: Vec::new(),
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: metal_cys_count,
            metal_coordinated_residues,
        };
    }

    let mut unused_clique_spans = Vec::new();
    let (mut metal_coordinated_cysteines_count, mut metal_coordinated_residues) =
        detect_metal_coordination_cliques(
            input.atoms,
            Some(frames),
            seq,
            input.topology_exclude_mask,
            &mut per_residue_state,
            &mut unused_clique_spans,
        );
    apply_motif_metal_ligand_mask(
        input,
        seq,
        len,
        &mut per_residue_state,
        &mut metal_coordinated_cysteines_count,
        &mut metal_coordinated_residues,
    );

    let disulfide_pairs = pair_remaining_disulfide_cysteines(
        input.atoms,
        &cys_positions,
        &mut per_residue_state,
        MAX_REPORTED_CYS_AUDIT_ENTRIES,
    );

    let mut exposed_free_cysteines = Vec::new();
    let mut buried_free_cysteines_count = 0u16;
    for &i in &cys_positions {
        if per_residue_state[i].is_some() {
            continue;
        }
        let is_masked = input
            .quaternary_interface_mask
            .and_then(|m| m.get(i).copied())
            .unwrap_or(false);
        let up = frames[i].up;
        if !is_masked && up <= SURFACE_LIABILITY_HSE_UP_MAX {
            per_residue_state[i] = Some(CysRedoxState::ExposedFreeThiol);
            if exposed_free_cysteines.len() < MAX_REPORTED_CYS_AUDIT_ENTRIES {
                exposed_free_cysteines.push(ExposedFreeCysDto {
                    residue_1based: (i + 1) as u16,
                    hse_up: up,
                    coord_8a: frames[i].c8,
                });
            }
        } else {
            per_residue_state[i] = Some(CysRedoxState::BuriedFreeThiol);
            buried_free_cysteines_count = buried_free_cysteines_count.saturating_add(1);
        }
    }

    CysAuditOutcome {
        per_residue_state,
        disulfide_pairs,
        exposed_free_cysteines,
        buried_free_cysteines_count,
        metal_coordinated_cysteines_count,
        metal_coordinated_residues,
    }
}

struct EntropyMappingBuffer {
    entropies: Vec<f32>,
    has_h: Vec<bool>,
    weighted_h_sum: Vec<f32>,
    weight_sum: Vec<f32>,
    mapped_count: usize,
    mean_h: f32,
    var_sum: f32,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Residue count L <= 65535 fits well within f32 mantissa precision"
)]
fn init_entropy_mapping(n: usize, col_entropies: Option<&[f32]>) -> EntropyMappingBuffer {
    let Some(col_slice) = col_entropies else {
        return EntropyMappingBuffer {
            entropies: Vec::new(),
            has_h: Vec::new(),
            weighted_h_sum: Vec::new(),
            weight_sum: Vec::new(),
            mapped_count: 0,
            mean_h: 0.0,
            var_sum: 0.0,
        };
    };
    let mut entropies = Vec::with_capacity(n);
    let mut has_h = Vec::with_capacity(n);
    let mut weighted_h_sum = Vec::with_capacity(n);
    let mut weight_sum = Vec::with_capacity(n);
    let mut mapped_count = 0usize;
    let mut sum_h = 0.0f32;

    for i in 0..n {
        if let Some(raw) = col_slice.get(i).copied().filter(|h| h.is_finite()) {
            let h = raw.clamp(0.0, 4.321_928);
            entropies.push(h);
            has_h.push(true);
            weighted_h_sum.push(h);
            weight_sum.push(1.0);
            mapped_count += 1;
            sum_h += h;
        } else {
            entropies.push(2.30);
            has_h.push(false);
            weighted_h_sum.push(0.0);
            weight_sum.push(0.0);
        }
    }
    let mean_h = if mapped_count > 0 {
        sum_h / (mapped_count as f32)
    } else {
        0.0
    };
    let var_sum: f32 = (0..n)
        .filter(|&i| has_h[i])
        .map(|i| (entropies[i] - mean_h).powi(2))
        .sum();
    EntropyMappingBuffer {
        entropies,
        has_h,
        weighted_h_sum,
        weight_sum,
        mapped_count,
        mean_h,
        var_sum,
    }
}

#[inline]
fn resolve_residue_entropies(map_buf: &EntropyMappingBuffer, i: usize) -> (f32, f32, bool) {
    if map_buf.mapped_count == 0 {
        (2.30, 2.30, false)
    } else {
        let h8 = if map_buf.weight_sum[i] > 0.0 {
            (map_buf.weighted_h_sum[i] / map_buf.weight_sum[i]).clamp(0.0, 4.321_928)
        } else {
            2.30
        };
        let mapped = map_buf.has_h[i];
        let h1 = if mapped { map_buf.entropies[i] } else { h8 };
        (h8, h1, mapped)
    }
}

fn record_hotspot_quadrant_and_candidate(
    quadrant: HotspotQuadrant,
    is_mapped: bool,
    metrics: (u16, u8, u8, f32, f32),
    quadrant_counts: &mut HotspotQuadrantCounts,
    surface_hotspot_candidates: &mut Vec<HotspotResidueDto>,
) {
    let (residue_idx, up, c8, h_1d, h_8a) = metrics;
    match quadrant {
        HotspotQuadrant::SurfaceHotspot => {
            quadrant_counts.surface_hotspot = quadrant_counts.surface_hotspot.saturating_add(1);
            if is_mapped {
                surface_hotspot_candidates.push(HotspotResidueDto {
                    residue_idx,
                    residue_num: residue_idx.saturating_add(1),
                    hse_up: up,
                    coord_8a: c8,
                    shannon_entropy_bits: (h_1d * 1000.0).round() / 1000.0,
                    contact_entropy_8a: (h_8a * 1000.0).round() / 1000.0,
                });
            }
        }
        HotspotQuadrant::BuriedCore => {
            quadrant_counts.buried_core = quadrant_counts.buried_core.saturating_add(1);
        }
        HotspotQuadrant::SurfaceMutable => {
            quadrant_counts.surface_mutable = quadrant_counts.surface_mutable.saturating_add(1);
        }
        HotspotQuadrant::BuriedVariable => {
            quadrant_counts.buried_variable = quadrant_counts.buried_variable.saturating_add(1);
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Residue count L <= 65535 fits well within f32 mantissa precision"
)]
fn build_spatial_summary_and_hotspots(
    frames: &[ResidueHseFrame],
    map_buf: &EntropyMappingBuffer,
    morans_i_8a: Option<f32>,
    input: &HseSapInput<'_>,
    sap_elec: SapAndElectrostaticsOutcome,
    cys_audit: CysAuditOutcome,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto) {
    let n = frames.len();
    let spatial_tier = SpatialConservationTier::from_morans_i(morans_i_8a);
    let mut residues = Vec::with_capacity(n);
    let mut quadrant_counts = HotspotQuadrantCounts::default();
    let mut surface_hotspot_candidates = Vec::new();
    let mut sap_patch_candidates = Vec::new();
    let mut max_sap_8a = 0.0f32;
    let mut sum_coord_8a = 0u32;
    let mut sum_hse_up = 0u32;

    for (i, frame) in frames.iter().enumerate() {
        let residue_idx = u16::try_from(i).unwrap_or(u16::MAX);
        let up = frame.up;
        let down = frame.down;
        let c8 = frame.c8;
        let c10 = up.saturating_add(down);
        let (h_8a, h_1d, is_mapped) = resolve_residue_entropies(map_buf, i);
        let quadrant = HotspotQuadrant::classify_pooled(h_8a, h_1d, c8, up);
        record_hotspot_quadrant_and_candidate(
            quadrant,
            is_mapped,
            (residue_idx, up, c8, h_1d, h_8a),
            &mut quadrant_counts,
            &mut surface_hotspot_candidates,
        );

        let is_excluded_from_sap = is_mask_set(input.quaternary_interface_mask, i)
            || is_mask_set(input.topology_exclude_mask, i);
        let sap_val =
            (sap_elec.sap_scores.get(i).copied().unwrap_or(0.0) * 1000.0).round() / 1000.0;
        if !is_excluded_from_sap && sap_val > max_sap_8a {
            max_sap_8a = sap_val;
        }
        if !is_excluded_from_sap
            && sap_val >= SAP_8A_PATCH_THRESHOLD
            && up <= SURFACE_LIABILITY_HSE_UP_MAX
            && let Some(aa) = input.residues.and_then(|s| s.get(i).copied())
        {
            sap_patch_candidates.push(SurfaceAggregationPatchDto {
                residue_1based: residue_idx.saturating_add(1),
                residue: aa.to_char(),
                sap_8a: sap_val,
                hse_up: up,
            });
        }

        sum_coord_8a += u32::from(c8);
        sum_hse_up += u32::from(up);

        residues.push(ResidueSpatialHotspot {
            residue_idx,
            hse_up: up,
            hse_down: down,
            coord_8a: c8,
            coord_10a: c10,
            shannon_entropy_bits: h_1d,
            contact_entropy_8a: h_8a,
            quadrant,
            sap_8a: sap_val,
            cys_redox_state: cys_audit.per_residue_state.get(i).copied().flatten(),
        });
    }

    surface_hotspot_candidates.sort_by(|a, b| {
        a.contact_entropy_8a
            .total_cmp(&b.contact_entropy_8a)
            .then_with(|| a.shannon_entropy_bits.total_cmp(&b.shannon_entropy_bits))
            .then_with(|| a.residue_idx.cmp(&b.residue_idx))
    });
    surface_hotspot_candidates.truncate(MAX_REPORTED_HOTSPOTS);

    sap_patch_candidates.sort_by(|a, b| {
        b.sap_8a
            .total_cmp(&a.sap_8a)
            .then_with(|| a.residue_1based.cmp(&b.residue_1based))
    });
    sap_patch_candidates.truncate(MAX_REPORTED_HOTSPOTS);

    let inv_n = 1.0 / (n as f32);
    let summary = SpatialConservationSummaryDto {
        morans_i_8a: morans_i_8a.map(|v| (v * 1000.0).round() / 1000.0),
        spatial_tier,
        mean_coord_8a: ((sum_coord_8a as f32) * inv_n * 100.0).round() / 100.0,
        mean_hse_up: ((sum_hse_up as f32) * inv_n * 100.0).round() / 100.0,
        quadrant_counts,
        top_surface_hotspots: surface_hotspot_candidates,
        max_sap_8a,
        surface_aggregation_patches: sap_patch_candidates,
        disulfide_pairs: cys_audit.disulfide_pairs,
        exposed_free_cysteines: cys_audit.exposed_free_cysteines,
        buried_free_cysteines_count: cys_audit.buried_free_cysteines_count,
        metal_coordinated_cysteines_count: cys_audit.metal_coordinated_cysteines_count,
        metal_coordinated_residues: cys_audit.metal_coordinated_residues,
        electrostatic_patches: sap_elec.electrostatic_patches,
        dipole_moment_debye: sap_elec.dipole_moment_debye,
        dipole_per_100aa: sap_elec.dipole_per_100aa,
        high_viscosity_dipole_risk: sap_elec.high_viscosity_dipole_risk,
        isoelectric_point_3d: sap_elec.isoelectric_point_3d,
        protected_interface_residues_count: sap_elec.protected_interface_residues_count,
    };

    (residues, summary)
}

/// Candidate polar/charged solubilizing target amino acids (`D, E, K, R, N, Q, S, T, H`) for
/// `E16` PROSS surface aggregation patch rescue.
const PROSS_SOLUBILIZING_TARGETS: [Residue; 9] = [
    Residue::D,
    Residue::E,
    Residue::K,
    Residue::R,
    Residue::N,
    Residue::Q,
    Residue::S,
    Residue::T,
    Residue::H,
];

#[inline]
const fn is_surface_hydrophobic_wt(res: Residue) -> bool {
    matches!(
        res,
        Residue::L | Residue::I | Residue::V | Residue::F | Residue::Y | Residue::W | Residue::M
    )
}

/// Proposes evolutionarily tolerated surface-solubilizing point mutations (`E16`, Goldenzweig et al.
/// 2016 PROSS) at solvent-exposed hydrophobic aggregation patches (`SAP-8Å >= 1.25`, `HSE-up <= 12`).
///
/// Enforces all 5 safety guards:
/// 1. Mapped to an active construct position (`construct_pos_1based > 0`) with multi-sequence MSA coverage.
/// 2. Not a protected catalytic, active-site, disulfide-bridged, or ligand-contact residue.
/// 3. Non-gap MSA column occupancy $\ge 0.75$ (excludes indel-variable loops).
/// 4. Wild-type residue is a surface-exposed hydrophobic (`L, I, V, F, Y, W, M`) with `SAP-8Å >= 1.25` and `HSE-up <= 12`.
/// 5. Target polar/charged substitution (`D, E, K, R, N, Q, S, T, H`) has positive evolutionary log-odds
///    ($\Delta\text{PSSM} \ge 0.0$), homolog frequency $\ge 5\%$, and predicted $\Delta\text{SAP}_{8\text{\AA}} \le -0.25$.
#[must_use]
pub fn propose_pross_surface_rescue(
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
) -> Vec<ProssRescueMutationDto> {
    let n = hotspots.len().min(priors.len());
    let mut proposals = Vec::new();

    for i in 0..n {
        let spot = &hotspots[i];
        let prior = &priors[i];
        if prior.construct_pos_1based == 0
            || !prior.has_msa_coverage
            || prior.is_protected_site
            || prior.occupancy < 0.75
            || spot.hse_up > SURFACE_LIABILITY_HSE_UP_MAX
            || spot.sap_8a < SAP_8A_PATCH_THRESHOLD
            || matches!(
                spot.cys_redox_state,
                Some(CysRedoxState::DisulfideBridged | CysRedoxState::MetalCoordinated)
            )
            || !is_surface_hydrophobic_wt(prior.wt_residue)
        {
            continue;
        }

        let wt_idx = prior.wt_residue.as_usize();
        if wt_idx >= 20 {
            continue;
        }
        let kd_wt = KYTE_DOOLITTLE_HYDROPATHY[wt_idx].max(0.0);
        let exposure = (1.0 - f32::from(spot.hse_up) / 20.0).max(0.0);
        let direct_delta_sap = -((exposure * kd_wt * 1000.0).round() / 1000.0);
        if direct_delta_sap > -0.25 {
            continue;
        }

        let mut best_target: Option<(Residue, f32, u8)> = None;
        for &target_res in &PROSS_SOLUBILIZING_TARGETS {
            let t_idx = target_res.as_usize();
            let log2_odds = prior.aa_log2_odds[t_idx];
            let freq_pct = prior.aa_freq_pct[t_idx];
            if log2_odds >= 0.0 && freq_pct >= 5 {
                let is_better = best_target.is_none_or(|(_, best_odds, best_freq)| {
                    log2_odds
                        .total_cmp(&best_odds)
                        .then_with(|| freq_pct.cmp(&best_freq))
                        .is_gt()
                });
                if is_better {
                    best_target = Some((target_res, log2_odds, freq_pct));
                }
            }
        }

        if let Some((target_res, log2_odds, freq_pct)) = best_target {
            proposals.push(ProssRescueMutationDto {
                position_1based: prior.construct_pos_1based,
                wt_aa: prior.wt_residue.to_char(),
                target_aa: target_res.to_char(),
                wt_sap_8a: spot.sap_8a,
                predicted_delta_sap_8a: direct_delta_sap,
                pssm_log2_odds: (log2_odds * 100.0).round() / 100.0,
                homolog_freq_pct: freq_pct,
                shannon_entropy_bits: (prior.shannon_entropy_bits * 100.0).round() / 100.0,
            });
        }
    }

    proposals.sort_by(|a, b| {
        a.predicted_delta_sap_8a
            .total_cmp(&b.predicted_delta_sap_8a)
            .then_with(|| b.pssm_log2_odds.total_cmp(&a.pssm_log2_odds))
            .then_with(|| a.position_1based.cmp(&b.position_1based))
    });
    proposals.truncate(MAX_REPORTED_PROSS_MUTATIONS);
    proposals
}

#[inline]
const fn is_serp_high_entropy_residue(res: Residue) -> bool {
    matches!(res, Residue::K | Residue::E | Residue::Q)
}

/// Returns `true` if the 5-residue segment `start_idx ..= start_idx + 4` has canonical
/// $\alpha$-helical backbone $C_\alpha$ geometry ($d_{C_\alpha}(i, i+3)^2 \in [20.25, 33.64]\text{ \AA}^2$
/// and $d_{C_\alpha}(i, i+4)^2 \in [25.00, 46.24]\text{ \AA}^2$, i.e. $4.5..5.8\text{ \AA}$ and $5.0..6.8\text{ \AA}$),
/// rejecting extended $\beta$-strand or coil `H-x(3)-H` occurrences (`INV-COFACTOR-3D-HELIX-GATE-1`).
#[inline]
#[must_use]
pub fn is_alpha_helical_i_i4_segment(atoms: &[BackboneResidueAtoms], start_idx: usize) -> bool {
    if start_idx + 4 >= atoms.len() {
        return false;
    }
    let d3 = sub(atoms[start_idx + 3].ca, atoms[start_idx].ca);
    let d3_sq = dot(d3, d3);
    let d4 = sub(atoms[start_idx + 4].ca, atoms[start_idx].ca);
    let d4_sq = dot(d4, d4);
    (20.25..=33.64).contains(&d3_sq) && (25.00..=46.24).contains(&d4_sq)
}

/// Returns `true` if 0-based `idx` belongs to any overlapping 5-residue $\alpha$-helical segment.
#[inline]
#[must_use]
pub fn is_residue_in_alpha_helix_3d(atoms: &[BackboneResidueAtoms], idx: usize) -> bool {
    if idx >= atoms.len() {
        return false;
    }
    (idx.saturating_sub(4)..=idx).any(|h| is_alpha_helical_i_i4_segment(atoms, h))
}

/// Returns `true` if `start_idx ..= start_idx + 4` is an $\alpha$-helical `H-x(3)-H` dyad **and**
/// at least one 3rd divalent metal-coordinating residue (`Cys, His, Asp, Glu`) lies within
/// $d(C_\beta) \le 8.50\text{ \AA}$ of the `H_i..H_{i+4}` $C_\beta$ midpoint (`INV-WAVE3-METAL-COORD-3D-1`).
#[must_use]
pub fn has_3d_third_metal_ligand_near_hx3h(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
) -> bool {
    let n = atoms.len().min(residues.len());
    if start_idx + 4 >= n || !is_alpha_helical_i_i4_segment(atoms, start_idx) {
        return false;
    }
    let cb0 = resolve_residue_cb(&atoms[start_idx]);
    let cb4 = resolve_residue_cb(&atoms[start_idx + 4]);
    let mid = [
        f32::midpoint(cb0[0], cb4[0]),
        f32::midpoint(cb0[1], cb4[1]),
        f32::midpoint(cb0[2], cb4[2]),
    ];
    for (k, &res) in residues.iter().take(n).enumerate() {
        if k == start_idx || k == start_idx + 4 {
            continue;
        }
        if matches!(res, Residue::C | Residue::H | Residue::D | Residue::E) {
            let cb_k = resolve_residue_cb(&atoms[k]);
            let d = sub(cb_k, mid);
            if dot(d, d) <= 8.50 * 8.50 {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if residue `idx` belongs to an $\alpha$-helix or paired $\beta$-sheet secondary-structure
/// core that must be protected from `SERp` surface-entropy reduction mutagenesis (`3D-15`, Derewenda 2004/2011).
///
/// Checks both:
/// 1. Overlapping $\alpha$-helical windows $h \in [\max(0, \text{idx}-4) ..= \text{idx}]$ where
///    $d_{C_\alpha}(h, h+3)^2 \in [22.0, 31.5]\text{ \AA}^2$ and $d_{C_\alpha}(h, h+4)^2 \in [33.5, 42.5]\text{ \AA}^2$
///    (protecting the full helix including its C-terminal 4 residues), and
/// 2. Paired $\beta$-sheet strands where the local 3-residue segment around `idx` is extended
///    ($d_{C_\alpha}^2 \in [36.0, 54.0]\text{ \AA}^2$, i.e. $6.0..7.35\text{ \AA}$) **and** residue `idx` forms at least
///    one non-local inter-strand backbone $C_\alpha$ contact ($d_{C_\alpha}(\text{idx}, j)^2 \le 33.64\text{ \AA}^2$,
///    i.e. $\le 5.8\text{ \AA}$ at $|i - j| \ge 3$).
#[inline]
#[must_use]
pub fn is_helical_or_sheet_core(atoms: &[BackboneResidueAtoms], idx: usize) -> bool {
    let n = atoms.len();
    if idx >= n {
        return false;
    }
    let h_start = idx.saturating_sub(4);
    for h in h_start..=idx {
        if h + 4 < n {
            let d3 = sub(atoms[h + 3].ca, atoms[h].ca);
            let d3_sq = dot(d3, d3);
            let d4 = sub(atoms[h + 4].ca, atoms[h].ca);
            let d4_sq = dot(d4, d4);
            if (22.0..=31.5).contains(&d3_sq) && (33.5..=42.5).contains(&d4_sq) {
                return true;
            }
        }
    }

    if n >= 3 {
        let w_start = idx.saturating_sub(2);
        for w in w_start..=idx {
            if w + 2 < n {
                let d_ext = sub(atoms[w + 2].ca, atoms[w].ca);
                let d_ext_sq = dot(d_ext, d_ext);
                if (36.0..=54.0).contains(&d_ext_sq) {
                    for r in w..=w + 2 {
                        let ca_r = atoms[r].ca;
                        for (j, atom_j) in atoms.iter().enumerate() {
                            if r.abs_diff(j) >= 3 {
                                let d_rj = sub(atom_j.ca, ca_r);
                                if dot(d_rj, d_rj) <= 33.64 {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Window length win_len is in 3..=6, exact in f32"
)]
fn evaluate_serp_window(
    atoms: &[BackboneResidueAtoms],
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    exp_z_scores: Option<&[f32]>,
    start: usize,
    win_len: usize,
) -> Option<(f32, SerpPatchDto)> {
    let end = start + win_len;
    let first_pos = priors[start].construct_pos_1based;
    if first_pos == 0 {
        return None;
    }

    let mut sum_hse = 0.0f32;
    let mut sum_sap = 0.0f32;
    let mut max_sap = 0.0f32;
    let mut sum_entropy = 0.0f32;
    let mut sum_mobility_bonus = 0.0f32;
    let mut any_msa = false;
    let mut keq_indices = Vec::new();
    let mut motif = String::with_capacity(win_len);

    for idx in start..end {
        let spot = &hotspots[idx];
        let prior = &priors[idx];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "idx - start <= 6 fits in u16"
        )]
        let expected_pos = first_pos.saturating_add((idx - start) as u16);
        if prior.construct_pos_1based != expected_pos
            || prior.is_protected_site
            || spot.hse_up > HOTSPOT_HSE_UP_THRESHOLD
            || spot.quadrant == HotspotQuadrant::SurfaceHotspot
            || is_helical_or_sheet_core(atoms, idx)
        {
            return None;
        }
        motif.push(prior.wt_residue.to_char());
        sum_hse += f32::from(spot.hse_up);
        sum_sap += spot.sap_8a;
        if spot.sap_8a > max_sap {
            max_sap = spot.sap_8a;
        }
        if let Some(z) = exp_z_scores.and_then(|zs| zs.get(idx).copied()) {
            sum_mobility_bonus += 0.5 * z.clamp(0.0, 3.0);
        }
        if prior.has_msa_coverage {
            any_msa = true;
            sum_entropy += prior.shannon_entropy_bits;
        }
        if is_serp_high_entropy_residue(prior.wt_residue)
            && spot.hse_up <= 8
            && (!prior.has_msa_coverage || prior.shannon_entropy_bits >= 0.80)
        {
            keq_indices.push(idx);
        }
    }

    if keq_indices.len() < 2 {
        return None;
    }
    let inv_w = 1.0 / (win_len as f32);
    let mean_entropy = if any_msa { sum_entropy * inv_w } else { 0.0 };
    if any_msa && mean_entropy < 0.80 {
        return None;
    }

    let mean_hse = (sum_hse * inv_w * 100.0).round() / 100.0;
    let mean_sap = (sum_sap * inv_w * 1000.0).round() / 1000.0;
    let mean_mobility_bonus = sum_mobility_bonus * inv_w;
    // Trevino-Derewenda (2007) solubility guard: when the local neighborhood is already
    // moderately hydrophobic (`max_sap >= 0.80` or `mean_sap >= 0.65`), preserve solubilizing
    // Glu (`E`) negative charges and mutate Lys/Gln (`K/Q`) to polar Ser/Thr instead of Ala.
    let solubility_guarded = max_sap >= 0.80 || mean_sap >= 0.65;
    let mut suggested_substitutions = Vec::new();
    for &k_idx in &keq_indices {
        let p = &priors[k_idx];
        let pos = p.construct_pos_1based;
        let wt_ch = p.wt_residue.to_char();
        if solubility_guarded {
            match p.wt_residue {
                Residue::K => suggested_substitutions.push(format!("{wt_ch}{pos}S")),
                Residue::Q => suggested_substitutions.push(format!("{wt_ch}{pos}T")),
                _ => {} // Retain Glu (E) negative charge to prevent aggregation
            }
        } else {
            suggested_substitutions.push(format!("{wt_ch}{pos}A"));
        }
        if suggested_substitutions.len() >= 3 {
            break;
        }
    }
    if suggested_substitutions.is_empty() {
        return None;
    }

    let score =
        (keq_indices.len() as f32) * 10.0 + (10.0 - mean_hse) + mean_entropy + mean_mobility_bonus;
    Some((
        score,
        SerpPatchDto {
            start_1based: first_pos,
            end_1based: priors[end - 1].construct_pos_1based,
            motif,
            mean_hse_up: mean_hse,
            mean_sap_8a: mean_sap,
            mean_shannon_entropy_bits: (mean_entropy * 100.0).round() / 100.0,
            trevino_solubility_guarded: solubility_guarded,
            suggested_substitutions,
        },
    ))
}

/// Detects surface conformational-entropy reduction (`SERP`, Derewenda 2004/2011) patches (`E18`)
/// across exposed non-helical loops (`HSE-up <= 10`, $\ge 2$ `Lys`/`Glu`/`Gln` residues in a 3–5 aa window),
/// enforcing the Trevino-Derewenda (2007) solubility guard when local `SAP-8Å >= 0.80` and weighting
/// experimental loop mobility via Carugo-Argos normalized $B'$-factor $z$-scores (`RM-120`).
#[must_use]
pub fn detect_serp_crystallization_patches(
    atoms: &[BackboneResidueAtoms],
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    quality_track: PerResidue3dQuality<'_>,
) -> Vec<SerpPatchDto> {
    let n = atoms.len().min(hotspots.len()).min(priors.len());
    if n < 3 {
        return Vec::new();
    }
    let exp_z_scores = match quality_track {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };

    let mut candidates: Vec<(usize, usize, f32, SerpPatchDto)> = Vec::new();
    for start in 0..(n - 2) {
        let mut best_for_start: Option<(usize, f32, SerpPatchDto)> = None;
        for win_len in 3..=5 {
            if start + win_len > n {
                break;
            }
            if let Some((score, patch)) = evaluate_serp_window(
                atoms,
                hotspots,
                priors,
                exp_z_scores.as_deref(),
                start,
                win_len,
            ) && best_for_start
                .as_ref()
                .is_none_or(|(_, b_score, _)| score > *b_score)
            {
                best_for_start = Some((start + win_len, score, patch));
            }
        }
        if let Some((end, score, patch)) = best_for_start {
            candidates.push((start, end, score, patch));
        }
    }

    candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut chosen: Vec<(usize, usize, SerpPatchDto)> = Vec::new();
    for (start, end, _, patch) in candidates {
        if chosen.iter().all(|&(cs, ce, _)| end <= cs || start >= ce) {
            chosen.push((start, end, patch));
            if chosen.len() >= MAX_REPORTED_SERP_PATCHES {
                break;
            }
        }
    }
    chosen.sort_by_key(|c| c.0);
    chosen.into_iter().map(|(_, _, p)| p).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nerf::synthesize_ideal_backbone;
    use std::f32::consts::PI;

    #[test]
    fn test_hotspot_quadrant_uses_3d_pooled_8a_with_isolated_1d_fallback() {
        let len = 24usize;
        let seq = vec![Residue::A; len];
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); len];
        let mut atoms = synthesize_ideal_backbone(&seq, &angles);

        let last = &mut atoms[len - 1];
        for pt in [
            &mut last.n,
            &mut last.ca,
            &mut last.c,
            &mut last.o,
            &mut last.cb,
        ] {
            pt[0] += 100.0;
            pt[1] += 100.0;
            pt[2] += 100.0;
        }

        let mut entropies = vec![0.20f32; len];
        entropies[5] = 1.65;
        entropies[len - 1] = 0.40;

        let (hotspots, _) = compute_spatial_conservation_and_hse(&atoms, Some(&entropies));
        let res5 = &hotspots[5];
        assert!(res5.coord_8a > 0);
        assert!(res5.shannon_entropy_bits > HOTSPOT_ENTROPY_THRESHOLD_BITS);
        assert!(res5.contact_entropy_8a <= HOTSPOT_ENTROPY_THRESHOLD_BITS);
        assert_eq!(res5.quadrant, HotspotQuadrant::SurfaceHotspot);

        let isolated = &hotspots[len - 1];
        assert_eq!(isolated.coord_8a, 0);
        assert_eq!(isolated.quadrant, HotspotQuadrant::SurfaceHotspot);
    }

    #[test]
    fn test_disulfide_vs_exposed_free_cys_and_sap8a_patches() {
        let mut seq = vec![Residue::I; 12];
        seq[1] = Residue::C;
        seq[6] = Residue::C;
        seq[10] = Residue::C;
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 12];
        let mut atoms = synthesize_ideal_backbone(&seq, &angles);
        // Bring Cys 2 (idx 1) and Cys 7 (idx 6) within 3.8 A C_beta distance to form a disulfide bridge
        atoms[6].cb = [atoms[1].cb[0] + 3.6, atoms[1].cb[1], atoms[1].cb[2]];
        atoms[6].ca = [atoms[1].ca[0] + 5.2, atoms[1].ca[1], atoms[1].ca[2]];

        let (hotspots, summary) =
            compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
        assert_eq!(summary.disulfide_pairs.len(), 1);
        assert_eq!(summary.disulfide_pairs[0].res_i_1based, 2);
        assert_eq!(summary.disulfide_pairs[0].res_j_1based, 7);
        assert_eq!(
            hotspots[1].cys_redox_state,
            Some(CysRedoxState::DisulfideBridged)
        );
        assert_eq!(
            hotspots[6].cys_redox_state,
            Some(CysRedoxState::DisulfideBridged)
        );
        assert_eq!(summary.exposed_free_cysteines.len(), 1);
        assert_eq!(summary.exposed_free_cysteines[0].residue_1based, 11);
        assert_eq!(
            hotspots[10].cys_redox_state,
            Some(CysRedoxState::ExposedFreeThiol)
        );
        assert!(summary.max_sap_8a > SAP_8A_PATCH_THRESHOLD);
        assert!(!summary.surface_aggregation_patches.is_empty());
    }

    #[test]
    fn test_hse_block_aabb_bit_exact_equivalence_across_lengths() {
        for len in [0usize, 1, 15, 16, 17, 47, 48, 49, 128, 393] {
            let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
            let angles: Vec<(f32, f32, f32)> = (0..len)
                .map(|i| {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "test length <= 393 fits in f32"
                    )]
                    let fi = i as f32;
                    (
                        -1.05 + (fi * 0.03).sin() * 0.25,
                        -0.78 + (fi * 0.03).cos() * 0.25,
                        PI,
                    )
                })
                .collect();
            let atoms = synthesize_ideal_backbone(&seq, &angles);
            let entropies: Vec<f32> = (0..len)
                .map(|i| {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "test length <= 393 fits in f32"
                    )]
                    let fi = i as f32;
                    0.35 + (fi * 0.17).sin().abs() * 2.2
                })
                .collect();

            // Unmapped path equivalence against full-span reference
            let mut frames_pruned: Vec<ResidueHseFrame> = (0..len)
                .map(|i| ResidueHseFrame {
                    ca: atoms[i].ca,
                    unit_dir: compute_outward_sidechain_unit_vector(&atoms, i),
                    up: 0,
                    down: 0,
                    c8: 0,
                })
                .collect();
            let mut frames_ref = frames_pruned.clone();
            accumulate_hse_and_coord_8a_unmapped(&mut frames_pruned);
            for i in 0..len {
                let (head, tail) = frames_ref.split_at_mut(i + 1);
                accumulate_hse_unmapped_span(&mut head[i], tail);
            }
            for i in 0..len {
                assert_eq!(frames_pruned[i].up, frames_ref[i].up);
                assert_eq!(frames_pruned[i].down, frames_ref[i].down);
                assert_eq!(frames_pruned[i].c8, frames_ref[i].c8);
            }

            // Mapped path bit-for-bit IEEE-754 equivalence
            let mut frames_mapped_pruned: Vec<ResidueHseFrame> = (0..len)
                .map(|i| ResidueHseFrame {
                    ca: atoms[i].ca,
                    unit_dir: compute_outward_sidechain_unit_vector(&atoms, i),
                    up: 0,
                    down: 0,
                    c8: 0,
                })
                .collect();
            let mut frames_mapped_ref = frames_mapped_pruned.clone();
            let mut map_pruned = init_entropy_mapping(len, Some(&entropies));
            let mut map_ref = init_entropy_mapping(len, Some(&entropies));
            let (m_num_p, m_w_p) =
                accumulate_hse_and_coord_8a_mapped(&mut frames_mapped_pruned, &mut map_pruned);
            let mut moran_ref = (0.0f32, 0.0f32);
            for i in 0..len {
                let (head, tail) = frames_mapped_ref.split_at_mut(i + 1);
                accumulate_hse_mapped_span(
                    i,
                    i + 1,
                    &mut head[i],
                    tail,
                    &mut map_ref,
                    &mut moran_ref,
                );
            }
            assert_eq!(m_num_p.to_bits(), moran_ref.0.to_bits());
            assert_eq!(m_w_p.to_bits(), moran_ref.1.to_bits());
            for i in 0..len {
                assert_eq!(frames_mapped_pruned[i].up, frames_mapped_ref[i].up);
                assert_eq!(frames_mapped_pruned[i].down, frames_mapped_ref[i].down);
                assert_eq!(frames_mapped_pruned[i].c8, frames_mapped_ref[i].c8);
                assert_eq!(
                    map_pruned.weighted_h_sum[i].to_bits(),
                    map_ref.weighted_h_sum[i].to_bits()
                );
                assert_eq!(
                    map_pruned.weight_sum[i].to_bits(),
                    map_ref.weight_sum[i].to_bits()
                );
            }
        }
    }

    #[test]
    fn test_e16_pross_surface_rescue_guards() {
        // E16 PROSS surface solubilization: exposed hydrophobic cluster (Ile) with polar homolog tolerance
        let seq_pross = vec![Residue::I; 10];
        let angles_pross = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 10];
        let atoms_pross = synthesize_ideal_backbone(&seq_pross, &angles_pross);
        let (hotspots, _) =
            compute_spatial_conservation_hse_and_sap(&atoms_pross, Some(&seq_pross), None);

        let mut priors: Vec<ResidueEvolutionaryPrior> = (0..10)
            .map(|i| {
                let mut aa_log2_odds = [-2.0f32; 20];
                let mut aa_freq_pct = [0u8; 20];
                aa_log2_odds[Residue::E.as_usize()] = 1.45;
                aa_freq_pct[Residue::E.as_usize()] = 28;
                aa_log2_odds[Residue::K.as_usize()] = 0.85;
                aa_freq_pct[Residue::K.as_usize()] = 14;
                ResidueEvolutionaryPrior {
                    construct_pos_1based: u16::try_from(i + 1).expect("pos fits u16"),
                    wt_residue: Residue::I,
                    aa_log2_odds,
                    aa_freq_pct,
                    shannon_entropy_bits: 1.65,
                    occupancy: 0.92,
                    is_protected_site: false,
                    has_msa_coverage: true,
                }
            })
            .collect();
        priors[0].is_protected_site = true;
        priors[1].occupancy = 0.50;

        let mutations = propose_pross_surface_rescue(&hotspots, &priors);
        assert!(!mutations.is_empty());
        assert!(mutations.len() <= MAX_REPORTED_PROSS_MUTATIONS);
        for m in &mutations {
            assert!(
                m.position_1based >= 3,
                "protected or low-occupancy sites must be excluded"
            );
            assert_eq!(m.wt_aa, 'I');
            assert_eq!(m.target_aa, 'E');
            assert!(m.predicted_delta_sap_8a <= -0.25);
            assert!(m.pssm_log2_odds >= 0.0);
            assert!(m.homolog_freq_pct >= 5);
        }
    }

    #[test]
    fn test_e18_serp_crystallization_patches_guards() {
        // E18 SERP surface-entropy reduction: extended coil with K/E/Q motif at surface-exposed loop
        let seq_serp = vec![
            Residue::G,
            Residue::K,
            Residue::E,
            Residue::K,
            Residue::Q,
            Residue::G,
            Residue::A,
            Residue::G,
        ];
        // Extended coil angles (phi = -120 deg, psi = +120 deg) so C_alpha(i)..C_alpha(i+3) > 8 A (not an alpha-helix)
        let angles_serp = vec![(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); seq_serp.len()];
        let atoms_serp = synthesize_ideal_backbone(&seq_serp, &angles_serp);
        let (hotspots_serp, _) =
            compute_spatial_conservation_hse_and_sap(&atoms_serp, Some(&seq_serp), None);
        let priors_serp: Vec<ResidueEvolutionaryPrior> = seq_serp
            .iter()
            .enumerate()
            .map(|(i, &wt)| ResidueEvolutionaryPrior {
                construct_pos_1based: u16::try_from(i + 1).expect("pos fits u16"),
                wt_residue: wt,
                aa_log2_odds: [0.5; 20],
                aa_freq_pct: [12; 20],
                shannon_entropy_bits: 1.85,
                occupancy: 0.90,
                is_protected_site: false,
                has_msa_coverage: true,
            })
            .collect();

        let patches = detect_serp_crystallization_patches(
            &atoms_serp,
            &hotspots_serp,
            &priors_serp,
            PerResidue3dQuality::Unannotated,
        );
        assert_eq!(patches.len(), 1);
        assert!(!patches[0].trevino_solubility_guarded);
        assert!(
            patches[0]
                .suggested_substitutions
                .iter()
                .all(|s| s.ends_with('A'))
        );

        // Now test Trevino-Derewenda solubility guard when local SAP-8A is elevated (>= 0.80):
        // Glu (E) is preserved and Lys/Gln (K/Q) are mutated to polar Ser/Thr instead of Ala
        let mut hotspots_hydro = hotspots_serp.clone();
        for h in &mut hotspots_hydro {
            h.sap_8a = 0.95;
        }
        let guarded_patches = detect_serp_crystallization_patches(
            &atoms_serp,
            &hotspots_hydro,
            &priors_serp,
            PerResidue3dQuality::Unannotated,
        );
        assert_eq!(guarded_patches.len(), 1);
        assert!(guarded_patches[0].trevino_solubility_guarded);
        for mut_code in &guarded_patches[0].suggested_substitutions {
            assert!(
                !mut_code.starts_with('E'),
                "Solubilizing Glu must be preserved when trevino_solubility_guarded is true: {mut_code}"
            );
            assert!(
                mut_code.ends_with('S') || mut_code.ends_with('T'),
                "Guarded K/Q substitutions must use polar S/T instead of A: {mut_code}"
            );
        }
    }

    #[test]
    fn test_rm116_electrostatic_patches_dipole_propka_3d_and_interface_masking() {
        assert_eq!(std::mem::size_of::<ElectrostaticPatchPolarity>(), 1);
        assert_eq!(std::mem::size_of::<Option<ElectrostaticPatchPolarity>>(), 1);

        // Build a 24-residue alpha-helix with an N-terminal basic cluster (KKKK) and a C-terminal acidic cluster (EEEE)
        let mut seq = vec![Residue::I; 24];
        for r in &mut seq[0..5] {
            *r = Residue::K;
        }
        for r in &mut seq[19..24] {
            *r = Residue::E;
        }
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
        let atoms = synthesize_ideal_backbone(&seq, &angles);

        let (_, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&seq),
            ..HseSapInput::new(&atoms)
        });
        assert!(
            !summary.electrostatic_patches.is_empty(),
            "Clustered K/E ends should produce electrostatic surface patches"
        );
        assert!(
            summary
                .electrostatic_patches
                .iter()
                .any(|p| p.polarity == ElectrostaticPatchPolarity::Positive)
        );
        assert!(
            summary
                .electrostatic_patches
                .iter()
                .any(|p| p.polarity == ElectrostaticPatchPolarity::Negative)
        );
        assert!(
            summary.dipole_moment_debye > 100.0,
            "Opposite charge clusters at helix termini must produce a large 3D dipole: {}",
            summary.dipole_moment_debye
        );
        assert!(summary.high_viscosity_dipole_risk);
        assert!(summary.isoelectric_point_3d.is_some());

        // Verify quaternary interface mask suppresses SAP-8A patches on masked residues
        let mut mask = vec![false; seq.len()];
        for m in &mut mask[5..19] {
            *m = true;
        }
        let (_, masked_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&seq),
            quaternary_interface_mask: Some(&mask),
            ..HseSapInput::new(&atoms)
        });
        assert_eq!(masked_summary.protected_interface_residues_count, 14);
        assert!(
            masked_summary.surface_aggregation_patches.is_empty(),
            "All hydrophobic Ile residues were masked as quaternary interface, so 0 SAP patches should be emitted"
        );

        // Verify mark_interchain_3d_interface_pair marks close inter-chain contacts
        let mut mask_a = vec![false; atoms.len()];
        let mut mask_b = vec![false; atoms.len()];
        let mut atoms_b = atoms.clone();
        for a in &mut atoms_b {
            a.ca[0] += 6.0;
            a.cb[0] += 6.0;
        }
        mark_interchain_3d_interface_pair(&atoms, &mut mask_a, &atoms_b, &mut mask_b);
        assert!(mask_a.iter().any(|&b| b));
        assert!(mask_b.iter().any(|&b| b));
    }

    #[test]
    fn test_nerf_orientation_gated_disulfide_vs_diverging_strands_cxxc_and_tm_mask() {
        let mut seq = vec![Residue::A; 16];
        seq[1] = Residue::C;
        seq[8] = Residue::C;
        seq[11] = Residue::C;
        seq[14] = Residue::C;
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
        let mut atoms = synthesize_ideal_backbone(&seq, &angles);

        // Case 1: Convergent NeRF-reconstructed disulfide at |i - j| = 7 (idx 1 & 8),
        // d(CA) = 5.60 A, d(CB) = 5.19 A (< d(CA) + 0.30 A), with C_alpha->C_beta vectors pointing toward each other
        atoms[1].ca = [0.0, 0.0, 0.0];
        atoms[1].cb = [0.205, 1.50, 0.0];
        atoms[8].ca = [5.60, 0.0, 0.0];
        atoms[8].cb = [5.395, 1.50, 0.0];

        // Case 2: CXXC metal motif (|11 - 14| = 3) with d(CB) = 4.45 A (> 4.20 A short-sep cutoff) must NOT pair
        atoms[11].ca = [20.0, 0.0, 0.0];
        atoms[11].cb = [20.2, 1.50, 0.0];
        atoms[14].ca = [24.85, 0.0, 0.0];
        atoms[14].cb = [24.65, 1.50, 0.0];

        let mut interface_mask = vec![false; seq.len()];
        interface_mask[14] = true; // Mask Cys15 as quaternary interface residue

        let (hotspots, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&seq),
            quaternary_interface_mask: Some(&interface_mask),
            ..HseSapInput::new(&atoms)
        });
        assert_eq!(summary.disulfide_pairs.len(), 1);
        assert_eq!(summary.disulfide_pairs[0].res_i_1based, 2);
        assert_eq!(summary.disulfide_pairs[0].res_j_1based, 9);
        assert_eq!(
            hotspots[1].cys_redox_state,
            Some(CysRedoxState::DisulfideBridged)
        );
        assert_eq!(
            hotspots[8].cys_redox_state,
            Some(CysRedoxState::DisulfideBridged)
        );
        assert_eq!(
            hotspots[14].cys_redox_state,
            Some(CysRedoxState::BuriedFreeThiol),
            "Quaternary-interface-masked cysteine must be classified as BuriedFreeThiol, not ExposedFreeThiol"
        );
        assert!(
            !summary
                .exposed_free_cysteines
                .iter()
                .any(|c| c.residue_1based == 15)
        );

        // Case 2b: topology_exclude_mask excludes Cys BEFORE pairing, leaves cys_redox_state = None,
        // does not increment buried_free_cysteines_count or protected_interface_residues_count
        let mut topo_mask = vec![false; seq.len()];
        topo_mask[8] = true; // Exclude partner Cys9 into excised compartment/TM
        topo_mask[14] = true; // Exclude Cys15 into excised compartment/TM
        let (topo_hotspots, topo_summary) =
            compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
                residues: Some(&seq),
                topology_exclude_mask: Some(&topo_mask),
                ..HseSapInput::new(&atoms)
            });
        assert_eq!(topo_summary.protected_interface_residues_count, 0);
        assert!(
            topo_summary.disulfide_pairs.is_empty(),
            "Excluded Cys9 must not pair across compartments with active Cys2"
        );
        assert_eq!(topo_hotspots[8].cys_redox_state, None);
        assert_eq!(topo_hotspots[14].cys_redox_state, None);
        assert!(
            !topo_summary
                .exposed_free_cysteines
                .iter()
                .any(|c| c.residue_1based == 9 || c.residue_1based == 15)
        );

        // Case 3: Diverging antiparallel beta-strand cysteines at d(CA) = 4.70 A, d(CB) = 5.10 A must be rejected
        atoms[1].ca = [0.0, 0.0, 0.0];
        atoms[1].cb = [-0.20, 1.50, 0.0];
        atoms[8].ca = [4.70, 0.0, 0.0];
        atoms[8].cb = [4.90, 1.50, 0.0];
        let (_, summary_diverging) =
            compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
        assert!(
            summary_diverging.disulfide_pairs.is_empty(),
            "Diverging beta-strand cysteines with d(CB) > d(CA) + 0.30 A must not pair as a disulfide"
        );

        // Verify is_alpha_helical_i_i4_segment accepts alpha-helix and rejects extended beta-strand
        let helix_atoms = synthesize_ideal_backbone(
            &[Residue::A; 8],
            &[(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 8],
        );
        let sheet_atoms = synthesize_ideal_backbone(
            &[Residue::A; 8],
            &[(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); 8],
        );
        assert!(is_alpha_helical_i_i4_segment(&helix_atoms, 0));
        assert!(!is_alpha_helical_i_i4_segment(&sheet_atoms, 0));
    }

    #[test]
    fn test_per_domain_dipole_linker_partition_sparse_guard_and_propka_domain_identity() {
        // Two 25-aa globular domains separated by a 35-aa flexible linker (total 85 aa).
        // Domain 1 (0..25) is net neutral locally (+2 K, -2 E close together).
        // Domain 2 (60..85) is also net neutral locally (+2 K, -2 E close together),
        // translated +200 A away along X so any global COM lever arm if unsplit or charged would be huge;
        // even stronger: give Domain 1 net +3 (K) and Domain 2 net -3 (E) separated by 200 A!
        // Unsplit global dipole = 3 * 200 * 4.803 = ~2881.8 D (~5763 D/100 aa)!
        // Per-domain independent COM dipole on each neutral-charge-distribution domain is tiny (< 80 D/100 aa)!
        let mut seq = vec![Residue::A; 85];
        seq[10] = Residue::K;
        seq[11] = Residue::K;
        seq[12] = Residue::K;
        seq[70] = Residue::E;
        seq[71] = Residue::E;
        seq[72] = Residue::E;

        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
        let mut atoms = synthesize_ideal_backbone(&seq, &angles);
        for atom in &mut atoms[60..85] {
            atom.n[0] += 200.0;
            atom.ca[0] += 200.0;
            atom.c[0] += 200.0;
            atom.cb[0] += 200.0;
        }

        let (_, unsplit_summary) =
            compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
        assert!(
            unsplit_summary.dipole_per_100aa > 1000.0,
            "Without linker mask, cross-domain lever arm inflates dipole_per_100aa: {}",
            unsplit_summary.dipole_per_100aa
        );

        let mut linker_mask = vec![false; seq.len()];
        for m in &mut linker_mask[25..60] {
            *m = true;
        }
        let (_, split_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&seq),
            dipole_exclude_mask: Some(&linker_mask),
            ..HseSapInput::new(&atoms)
        });
        assert!(
            split_summary.dipole_per_100aa < 150.0,
            "35-aa dipole_exclude_mask linker must split rigid-body domains independently: {}",
            split_summary.dipole_per_100aa
        );
        assert!(!split_summary.high_viscosity_dipole_risk);

        // Sparse < 20-aa domain guard -> (0.0, 0.0, false)
        let short_seq = vec![Residue::K; 19];
        let short_angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 19];
        let short_atoms = synthesize_ideal_backbone(&short_seq, &short_angles);
        let (_, short_summary) =
            compute_spatial_conservation_hse_and_sap(&short_atoms, Some(&short_seq), None);
        assert_eq!(short_summary.dipole_moment_debye, 0.0);
        assert_eq!(short_summary.dipole_per_100aa, 0.0);
        assert!(!short_summary.high_viscosity_dipole_risk);
    }

    #[test]
    fn test_propka_domain_spec_insufficient_coverage_and_zero_perturbation_identity() {
        let short_seq = vec![Residue::K; 19];
        let short_angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 19];
        let short_atoms = synthesize_ideal_backbone(&short_seq, &short_angles);
        // PropkaDomainSpec InsufficientCoverage -> None
        let (_, insuff_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&short_seq),
            propka_domain: PropkaDomainSpec::InsufficientCoverage,
            ..HseSapInput::new(&short_atoms)
        });
        assert_eq!(insuff_summary.isoelectric_point_3d, None);

        // Zero-perturbation PropkaDomainSpec::MatureConstructSlice bit-exact identity vs AaComposition::isoelectric_point
        // Construct an exposed extended chain (HSE_up == 0 -> burial_excess == 0) without opposite charges (n_salt == 0)
        // and with unmodeled mature tail residues + excluded N-terminal signal peptide.
        let sp_and_core = [
            Residue::M,
            Residue::K,
            Residue::R, // 0..3 cleaved SP (excluded from mature_slice)
            Residue::A,
            Residue::G,
            Residue::K,
            Residue::G,
            Residue::A,
            Residue::H,
            Residue::G,
            Residue::A,
            Residue::Y,
            Residue::G,
        ];
        let unmodeled_tail = [Residue::D, Residue::E, Residue::K];
        let mut full_mature = sp_and_core[3..].to_vec();
        full_mature.extend_from_slice(&unmodeled_tail);
        let expected_pi_1d = (pvault_core::biophysics::AaComposition::from_residues(&full_mature)
            .isoelectric_point()
            * 100.0)
            .round()
            / 100.0;

        // Space CA/CB 20 A apart so HSE_up = 0 (zero burial shift) and zero salt bridges
        let mut spaced_atoms = Vec::with_capacity(sp_and_core.len());
        for idx in 0..sp_and_core.len() {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test index <= 13 fits exactly in f32"
            )]
            let x = (idx as f32) * 20.0;
            spaced_atoms.push(BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            });
        }
        let mut atom_in_mature = vec![true; sp_and_core.len()];
        atom_in_mature[0] = false;
        atom_in_mature[1] = false;
        atom_in_mature[2] = false;
        let mut topo_sp = vec![false; sp_and_core.len()];
        topo_sp[0] = true;
        topo_sp[1] = true;
        topo_sp[2] = true;

        let (_, mature_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&sp_and_core),
            topology_exclude_mask: Some(&topo_sp),
            propka_domain: PropkaDomainSpec::MatureConstructSlice {
                atom_in_mature_mask: &atom_in_mature,
                unmodeled_mature_residues: &unmodeled_tail,
            },
            ..HseSapInput::new(&spaced_atoms)
        });
        assert_eq!(
            mature_summary.isoelectric_point_3d,
            Some(expected_pi_1d),
            "Zero-perturbation PropkaDomainSpec::MatureConstructSlice must match 1D active_pi bit-for-bit"
        );
    }
}
