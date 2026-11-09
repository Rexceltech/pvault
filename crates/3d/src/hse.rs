//! 3D Spatial Conservation Pooling ($\bar{H}_{8\text{\AA}}$ & Global Moran's $I_{8\text{\AA}}$),
//! Half-Sphere Exposure (`HSE-up` / `HSE-down`) × Clade Entropy 4-Quadrant Hotspot Discovery (`RM-44`),
//! Spatial Aggregation Propensity (`SAP-8Å`, Chennamsetty et al., 2009), and 3D Cysteine Disulfide vs.
//! Exposed Free-Thiol (`-SH`) Redox Audit (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
//!
//! Operates in a single fused upper-triangle $0 \le i < j < L$ distance pass over `BackboneResidueAtoms`
//! without `sqrt()` calls in the inner neighbor loop (`INV-CONTACT-ENTROPY-WELL-DEFINED`,
//! `INV-MORANS-I-FINITE-SYMMETRIC`, `INV-HSE-HEMISPHERE-ORTHONORMAL`).

use crate::nerf::{BackboneResidueAtoms, dot, normalize, sub};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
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

/// Maximum $C_\beta - C_\beta$ distance (`4.80 Å`) for a 3D disulfide bridge (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
pub const DISULFIDE_CB_CUTOFF_A: f32 = 4.80;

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

/// Closed 3-variant domain ADT classifying the 3D structural redox state of a Cysteine residue
/// (`1 byte`, non-zero niche, `INV-CYS-DISULFIDE-EXPOSED-3D-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CysRedoxState {
    /// Paired in a structural disulfide bridge ($d(C_{\beta,i}, C_{\beta,j}) \le 4.80\text{ \AA}$ or $d(C_{\alpha,i}, C_{\alpha,j}) \le 6.50\text{ \AA}$, $|i - j| \ge 3$).
    DisulfideBridged = 1,
    /// Unpaired free thiol buried inside the hydrophobic core ($\text{HSE}_{\text{up}} > 12$).
    BuriedFreeThiol = 2,
    /// Unpaired solvent-exposed free thiol ($\text{HSE}_{\text{up}} \le 12$): high intermolecular scrambling/oxidation risk.
    ExposedFreeThiol = 3,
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

/// Whole-structure 3D spatial conservation, `HSE × H` hotspot, `SAP-8Å` aggregation,
/// and Cysteine disulfide/free-thiol summary DTO.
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
}

/// Computes the outward sidechain unit direction vector $\hat{\mathbf{u}}_i$ for residue $i$
/// (`INV-HSE-HEMISPHERE-ORTHONORMAL`).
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
    let ca = atoms[idx].ca;
    let cb_vec = sub(atoms[idx].cb, ca);
    if dot(cb_vec, cb_vec) > 1e-4 {
        return normalize(cb_vec);
    }
    if n == 1 {
        return [0.0, 1.0, 0.0];
    }
    let prev_ca = atoms[idx.saturating_sub(1)].ca;
    let next_ca = atoms[(idx + 1).min(n - 1)].ca;
    let v_prev = sub(prev_ca, ca);
    let v_next = sub(next_ca, ca);
    let bisector = [
        -(v_prev[0] + v_next[0]),
        -(v_prev[1] + v_next[1]),
        -(v_prev[2] + v_next[2]),
    ];
    if dot(bisector, bisector) > 1e-6 {
        normalize(bisector)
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
#[expect(
    clippy::cast_precision_loss,
    reason = "Residue count L <= 65535 fits well within f32 mantissa precision"
)]
pub fn compute_spatial_conservation_hse_and_sap(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
    col_entropies: Option<&[f32]>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto) {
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
    let mut map_buf = init_entropy_mapping(n, col_entropies);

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

    let sap_scores = compute_sap_8a_scores(&frames, residues);
    let cys_audit = audit_3d_cysteines(atoms, &frames, residues);
    build_spatial_summary_and_hotspots(
        &frames,
        &map_buf,
        morans_i_8a,
        residues,
        &sap_scores,
        cys_audit,
    )
}

fn compute_sap_8a_scores(frames: &[ResidueHseFrame], residues: Option<&[Residue]>) -> Vec<f32> {
    let n = frames.len();
    let mut sap = vec![0.0f32; n];
    let Some(seq) = residues else {
        return sap;
    };
    let len = n.min(seq.len());
    if len == 0 {
        return sap;
    }

    let mut exposed_hydro = vec![0.0f32; len];
    for i in 0..len {
        let aa_idx = seq[i].as_usize();
        if aa_idx < 20 {
            let kd_pos = KYTE_DOOLITTLE_HYDROPATHY[aa_idx].max(0.0);
            if kd_pos > 0.0 {
                let exposure = (1.0 - f32::from(frames[i].up) / 20.0).max(0.0);
                exposed_hydro[i] = exposure * kd_pos;
            }
        }
        sap[i] = exposed_hydro[i];
    }

    for i in 0..len {
        let ca_i = frames[i].ca;
        let eh_i = exposed_hydro[i];
        for j in (i + 1)..len {
            let eh_j = exposed_hydro[j];
            if eh_i == 0.0 && eh_j == 0.0 {
                continue;
            }
            let d = sub(frames[j].ca, ca_i);
            let d_sq = dot(d, d);
            if d_sq <= 64.0 {
                let w = (-d_sq / 36.0).exp();
                sap[i] += w * eh_j;
                sap[j] += w * eh_i;
            }
        }
    }
    sap
}

struct CysAuditOutcome {
    per_residue_state: Vec<Option<CysRedoxState>>,
    disulfide_pairs: Vec<DisulfideCysPairDto>,
    exposed_free_cysteines: Vec<ExposedFreeCysDto>,
    buried_free_cysteines_count: u16,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue 1-based positions <= 65535 fit in u16"
)]
fn audit_3d_cysteines(
    atoms: &[BackboneResidueAtoms],
    frames: &[ResidueHseFrame],
    residues: Option<&[Residue]>,
) -> CysAuditOutcome {
    let n = frames.len();
    let mut per_residue_state = vec![None; n];
    let Some(seq) = residues else {
        return CysAuditOutcome {
            per_residue_state,
            disulfide_pairs: Vec::new(),
            exposed_free_cysteines: Vec::new(),
            buried_free_cysteines_count: 0,
        };
    };
    let len = n.min(seq.len());
    let cys_positions: Vec<usize> = (0..len).filter(|&i| seq[i] == Residue::C).collect();
    if cys_positions.is_empty() {
        return CysAuditOutcome {
            per_residue_state,
            disulfide_pairs: Vec::new(),
            exposed_free_cysteines: Vec::new(),
            buried_free_cysteines_count: 0,
        };
    }

    let cb_cut_sq = DISULFIDE_CB_CUTOFF_A * DISULFIDE_CB_CUTOFF_A;
    let ca_cut_sq = DISULFIDE_CA_CUTOFF_A * DISULFIDE_CA_CUTOFF_A;
    let mut candidates: Vec<(f32, f32, usize, usize)> = Vec::new();
    for (idx_a, &i) in cys_positions.iter().enumerate() {
        for &j in cys_positions.iter().skip(idx_a + 1) {
            if j.saturating_sub(i) < 3 {
                continue;
            }
            let d_cb = sub(atoms[j].cb, atoms[i].cb);
            let cb_sq = dot(d_cb, d_cb);
            let d_ca = sub(atoms[j].ca, atoms[i].ca);
            let ca_sq = dot(d_ca, d_ca);
            if cb_sq <= cb_cut_sq || ca_sq <= ca_cut_sq {
                candidates.push((cb_sq.sqrt(), ca_sq.sqrt(), i, j));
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
            if disulfide_pairs.len() < MAX_REPORTED_CYS_AUDIT_ENTRIES {
                disulfide_pairs.push(DisulfideCysPairDto {
                    res_i_1based: (i + 1) as u16,
                    res_j_1based: (j + 1) as u16,
                    cb_distance_a: (cb_dist * 100.0).round() / 100.0,
                    ca_distance_a: (ca_dist * 100.0).round() / 100.0,
                });
            }
        }
    }

    let mut exposed_free_cysteines = Vec::new();
    let mut buried_free_cysteines_count = 0u16;
    for &i in &cys_positions {
        if per_residue_state[i].is_some() {
            continue;
        }
        let up = frames[i].up;
        if up <= SURFACE_LIABILITY_HSE_UP_MAX {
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

#[expect(
    clippy::cast_precision_loss,
    reason = "Residue count L <= 65535 fits well within f32 mantissa precision"
)]
fn build_spatial_summary_and_hotspots(
    frames: &[ResidueHseFrame],
    map_buf: &EntropyMappingBuffer,
    morans_i_8a: Option<f32>,
    residues_seq: Option<&[Residue]>,
    sap_scores: &[f32],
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

        let sap_val = (sap_scores.get(i).copied().unwrap_or(0.0) * 1000.0).round() / 1000.0;
        if sap_val > max_sap_8a {
            max_sap_8a = sap_val;
        }
        if sap_val >= SAP_8A_PATCH_THRESHOLD
            && up <= SURFACE_LIABILITY_HSE_UP_MAX
            && let Some(aa) = residues_seq.and_then(|s| s.get(i).copied())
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
            || spot.cys_redox_state == Some(CysRedoxState::DisulfideBridged)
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

#[inline]
fn is_helical_or_sheet_core(atoms: &[BackboneResidueAtoms], idx: usize) -> bool {
    // Canonical alpha-helices have C_alpha(i) - C_alpha(i+3) distance in [4.7, 5.6] Å
    // and C_alpha(i) - C_alpha(i+4) in [5.8, 6.5] Å.
    if idx + 4 < atoms.len() {
        let d3 = sub(atoms[idx + 3].ca, atoms[idx].ca);
        let d3_sq = dot(d3, d3);
        let d4 = sub(atoms[idx + 4].ca, atoms[idx].ca);
        let d4_sq = dot(d4, d4);
        if (22.0..=31.5).contains(&d3_sq) && (33.5..=42.5).contains(&d4_sq) {
            return true;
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

    let score = (keq_indices.len() as f32) * 10.0 + (10.0 - mean_hse) + mean_entropy;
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
/// enforcing the Trevino-Derewenda (2007) solubility guard when local `SAP-8Å >= 0.80`.
#[must_use]
pub fn detect_serp_crystallization_patches(
    atoms: &[BackboneResidueAtoms],
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
) -> Vec<SerpPatchDto> {
    let n = atoms.len().min(hotspots.len()).min(priors.len());
    if n < 3 {
        return Vec::new();
    }

    let mut candidates: Vec<(usize, usize, f32, SerpPatchDto)> = Vec::new();
    for start in 0..(n - 2) {
        let mut best_for_start: Option<(usize, f32, SerpPatchDto)> = None;
        for win_len in 3..=5 {
            if start + win_len > n {
                break;
            }
            if let Some((score, patch)) =
                evaluate_serp_window(atoms, hotspots, priors, start, win_len)
                && best_for_start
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
    fn test_e16_pross_surface_rescue_and_e18_serp_crystallization_patches_guards() {
        // 1. E16 PROSS surface solubilization: exposed hydrophobic cluster (Ile) with polar homolog tolerance
        let seq_pross = vec![Residue::I; 10];
        let angles_pross = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 10];
        let atoms_pross = synthesize_ideal_backbone(&seq_pross, &angles_pross);
        let (hotspots, _) =
            compute_spatial_conservation_hse_and_sap(&atoms_pross, Some(&seq_pross), None);

        let mut priors: Vec<ResidueEvolutionaryPrior> = (0..10)
            .map(|i| {
                let mut aa_log2_odds = [-2.0f32; 20];
                let mut aa_freq_pct = [0u8; 20];
                // Allow Glu (E) and Lys (K) as evolutionarily tolerated polar substitutions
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
        // Mark position 1 (index 0) as protected active-site residue; verify it is never mutated
        priors[0].is_protected_site = true;
        // Mark position 2 (index 1) as low-occupancy indel loop (< 0.75); verify it is never mutated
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

        // 2. E18 SERP surface-entropy reduction: extended coil (beta/coil dihedral angles, non-helical)
        // with K/E/Q motif at surface-exposed loop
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

        let patches =
            detect_serp_crystallization_patches(&atoms_serp, &hotspots_serp, &priors_serp);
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
        let guarded_patches =
            detect_serp_crystallization_patches(&atoms_serp, &hotspots_hydro, &priors_serp);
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
}
