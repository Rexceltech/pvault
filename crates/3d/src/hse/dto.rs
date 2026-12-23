//! Public Domain ADTs, Biophysical Threshold Constants, Zero-Copy Input Descriptors,
//! and Wire/JSON Summary DTOs for `pvault_3d::hse`.

pub(super) use super::coord_mode::HseCoordinateMode;
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_core::types::{
    CentroidCol1, CofactorCode, Construct, ModelAtomPos1, PolymerGapRun, Pos1, Residue,
};
use serde::{Deserialize, Serialize};

/// Maximum number of surface hotspots emitted in `SpatialConservationSummaryDto` (`INV-5.1`).
pub const MAX_REPORTED_HOTSPOTS: usize = 8;
/// Maximum number of exposed free cysteines or disulfide pairs reported inline (`INV-5.1`, `INV-W8-10`).
pub const MAX_REPORTED_CYS_AUDIT_ENTRIES: usize = 32;

/// Closed 1-byte list-truncation policy for 3D cysteine/disulfide audit vectors (`INV-W8-3`, `INV-W8-10`).
///
/// Defaults to [`Self::WireCapped`] (`<= MAX_REPORTED_CYS_AUDIT_ENTRIES`) so all non-audit 3D wire
/// surfaces (`pvault_measure_3d_geometry`, cluster inspection, WASM) remain bounded under `INV-5.1`.
/// `pvault-audit` opts into [`Self::Untruncated`] to populate untruncated per-residue disulfide
/// partner links before invoking [`truncate_cys_audit_lists`] at wire DTO finalization.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CysAuditListLimit {
    #[default]
    WireCapped = 0,
    Untruncated = 1,
}

const _: () = assert!(core::mem::size_of::<CysAuditListLimit>() == 1);

impl CysAuditListLimit {
    #[inline]
    #[must_use]
    pub const fn max_entries(self) -> usize {
        match self {
            Self::WireCapped => MAX_REPORTED_CYS_AUDIT_ENTRIES,
            Self::Untruncated => usize::MAX,
        }
    }
}

/// Serializes a sorted slice of metal-coordinated residue positions capped strictly to
/// [`MAX_REPORTED_CYS_AUDIT_ENTRIES`] (`32`) on wire DTOs while preserving the complete
/// untruncated `Vec<Pos1<S>>` in Rust memory for internal scientific consumers (`INV-MCP-FID-4`).
pub fn serialize_capped_metal_residues<S, Ser>(
    residues: &[Pos1<S>],
    serializer: Ser,
) -> Result<Ser::Ok, Ser::Error>
where
    Ser: serde::Serializer,
{
    let capped = &residues[..residues.len().min(MAX_REPORTED_CYS_AUDIT_ENTRIES)];
    capped.serialize(serializer)
}

/// Shared single-authority wire truncation helper capping `disulfide_pairs` and
/// `exposed_free_cysteines` to [`MAX_REPORTED_CYS_AUDIT_ENTRIES`] (`32`) while preserving exact
/// `*_total_count` totals (`INV-W8-10`).
#[inline]
pub fn truncate_cys_audit_lists<S>(
    disulfide_pairs: &mut Vec<DisulfideCysPairDto<S>>,
    exposed_free_cysteines: &mut Vec<ExposedFreeCysDto<S>>,
) {
    disulfide_pairs.truncate(MAX_REPORTED_CYS_AUDIT_ENTRIES);
    exposed_free_cysteines.truncate(MAX_REPORTED_CYS_AUDIT_ENTRIES);
}
/// Clade Shannon entropy threshold (in bits) separating conserved (`<= 1.2`) from variable (`> 1.2`) columns.
pub const HOTSPOT_ENTROPY_THRESHOLD_BITS: f32 = 1.20;
/// Outward upper-hemisphere $10.0\text{ \AA}$ $C_\alpha$ neighbor count threshold separating
/// solvent-exposed (`<= 10`) from buried core (`> 10`) residues.
pub const HOTSPOT_HSE_UP_THRESHOLD: u8 = 10;

/// Resolved 3D-pooled and 1D Shannon entropies plus alignment mapping flag for a single residue.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct ResidueExposure {
    pub(super) contact_entropy_8a: f32,
    pub(super) shannon_entropy_1d: f32,
    pub(super) is_mapped: bool,
}

/// Outward upper-hemisphere $10.0\text{ \AA}$ $C_\alpha$ neighbor count threshold (`<= 12`)
/// for solvent-exposed free-thiol cysteines and surface aggregation patches
/// (`INV-CYS-DISULFIDE-EXPOSED-3D-1`, unified with `ResidueBurialClass::BOUNDARY_MAX_HSE_UP`).
pub const SURFACE_LIABILITY_HSE_UP_MAX: u8 =
    pvault_core::epistasis::ResidueBurialClass::BOUNDARY_MAX_HSE_UP;
/// Minimum $8.0\text{ \AA}$ canonical Chennamsetty et al. (2009) all-atom Shrake–Rupley
/// Spatial Aggregation Propensity (`SAP-8Å`, Black & Mould 1991 shifted scale) score to flag
/// a surface hydrophobic aggregation patch (`INV-CYS-DISULFIDE-EXPOSED-3D-1`, `INV-WD-SAP-2`).
pub const SAP_8A_PATCH_THRESHOLD: f32 = 0.50;
/// Tight native $C_\beta - C_\beta$ distance cutoff (`4.50 Å`) for an unconditional 3D disulfide bridge (`|i - j| >= 4`).
pub const DISULFIDE_CB_CUTOFF_A: f32 = 4.50;
/// Maximum `NeRF` v2 idealized backbone-only $C_\beta - C_\beta$ distance (`4.50 Å`, Engh & Huber 1991;
/// Petersen et al. 1999) for a non-$\chi$-verified 3D disulfide bridge (`|i - j| >= 4`,
/// `INV-D2-DISULFIDE-METAL-PRECEDENCE-1`, `INV-3D-DISULFIDE-NON-DIVERGENT-4`).
pub const DISULFIDE_CB_NERF_MAX_A: f32 = 4.50;
/// Strict $C_\beta - C_\beta$ distance cutoff (`4.20 Å`) required when sequence separation is short
/// (`2 <= |i - j| <= 3`), preventing false disulfide pairing of `CXXC` $\text{Zn}^{2+}$-coordination motifs.
pub const DISULFIDE_CB_SHORT_SEP_MAX_A: f32 = 4.20;
/// Maximum $C_\alpha - C_\alpha$ distance (`6.50 Å`) for a backbone-only ($C_\beta$-fallback) 3D disulfide bridge (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
pub const DISULFIDE_CA_CUTOFF_A: f32 = 6.50;
/// Minimum reconstructed $S_\gamma - S_\gamma$ bond distance (`1.70 Å`) for direct
/// `SgHeavyAtomVerified` acceptance (Petersen et al. 1999 $2.033 \pm 0.05\text{ \AA}$ minus
/// `~0.33 Å` ideal-angle `NeRF` `CA–CB–SG` / virtual `CA–CB` reconstruction uncertainty).
pub const DISULFIDE_SG_MIN_A: f32 = 1.70;
/// Maximum reconstructed $S_\gamma - S_\gamma$ bond distance (`2.55 Å`) for a covalent disulfide bridge
/// (Petersen et al. 1999 $2.033 \pm 0.017\text{ \AA}$ + `NeRF` v2 / Engh-Huber idealization budget $\le 0.50\text{ \AA}$,
/// safely below non-bonded thiol vdW contact $3.60\text{ \AA}$ and $\text{Zn}^{2+}$ thiolate edge $3.84\text{ \AA}$).
pub const DISULFIDE_SG_MAX_A: f32 = 2.55;
/// Generous backbone $C_\alpha - C_\alpha$ sanity ceiling (`7.50 Å`) when exact `SG` atoms verify a covalent disulfide
/// (capturing extended / `RHStaple` disulfides with $d_{C_\alpha} \in (6.50, 7.50]\text{ \AA}$, Petersen et al. 1999).
pub const DISULFIDE_SG_CA_MAX_A: f32 = 7.50;
/// Generous $C_\beta - C_\beta$ sanity ceiling (`5.50 Å`) when exact `SG` atoms verify a covalent disulfide.
pub const DISULFIDE_SG_CB_MAX_A: f32 = 5.50;
/// Minimum clade effective depth (`Neff >= 20.0`) required to activate the MSA `{Cys, His}` conservation gate
/// on geometry-only (`Geometry3d`) metal cliques.
pub const MSA_METAL_CONSERVATION_MIN_NEFF: f32 = 20.0;
/// Minimum conditional non-gap `{Cys, His}` frequency (`>= 0.80`) on statistically powered MSA columns
/// required for every ligand in a geometry-only (`Geometry3d`) metal clique.
pub const MSA_METAL_CONSERVATION_MIN_FREQ: f32 = 0.80;
/// Minimum column non-gap occupancy (`>= 0.50`) required before gating a column on conditional `{Cys, His}` frequency.
pub const MSA_METAL_CONSERVATION_MIN_COL_OCC: f32 = 0.50;
/// Minimum effective column depth (`M_eff_i = neff * occupancy >= 10.0`) required before gating a column.
pub const MSA_METAL_CONSERVATION_MIN_COL_MEFF: f32 = 10.0;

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

pub use super::quality::{PerResidue3dQuality, compute_experimental_bfactor_z_scores};

/// Borrowed clade `{Cys, His}` conservation descriptor gating geometry-only (`Geometry3d`)
/// metal-coordination cliques without penalizing unaligned or low-coverage columns (`INV-A2-4`).
#[derive(Copy, Clone, Debug)]
pub struct MsaMetalLigandConservation<'a> {
    /// Clade effective sequence depth (`Neff`); gate activates strictly when `neff >= 20.0`.
    pub neff: f32,
    /// Per-atom (`0..atoms.len()`) conditional non-gap `{Cys, His}` frequency in `[0.0, 1.0]`
    /// on statistically powered columns (`non_gap_count >= 5`, `occupancy >= 0.50`, `M_eff >= 10.0`),
    /// or `f32::NAN` to abstain on unaligned / low-coverage columns.
    pub cys_his_freq_per_atom: &'a [f32],
}

impl MsaMetalLigandConservation<'_> {
    /// Returns `true` when `atom_idx` passes the clade `{Cys, His}` conservation gate or abstains
    /// due to shallow depth (`neff < 20.0`), unaligned column, or non-finite sentinel (`NaN`).
    #[inline]
    #[must_use]
    pub fn accepts_geometry3d_ligand(&self, atom_idx: usize) -> bool {
        if !self.neff.is_finite() || self.neff < MSA_METAL_CONSERVATION_MIN_NEFF {
            return true;
        }
        match self.cys_his_freq_per_atom.get(atom_idx).copied() {
            Some(freq) if freq.is_finite() => freq >= MSA_METAL_CONSERVATION_MIN_FREQ,
            _ => true,
        }
    }
}

/// Controls whether geometry-only apo metal-shell trilateration and polynuclear thiolate-cluster
/// inference (`cys_metal.rs` Steps 3a–3d) are permitted on a 3D template
/// (`INV-S3B-COFACTOR-STEREOCHEM-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ApoMetalTrilaterationMode {
    /// Active on predicted structures (AFDB/ESMFold) and experimental structures lacking observed
    /// metal/metalloporphyrin/Fe-S `PV3DCOF1` cofactors (including apo crystals and crystals
    /// containing only non-metal organic cofactors such as `FAD`, `PLP`, `TPP`, `NAD`, or glycans).
    #[default]
    Enabled = 1,
    /// Active on experimental structures carrying an observed metal, metalloporphyrin heme, or
    /// polynuclear Fe-S `PV3DCOF1`/`PV3DCOF2` cofactor (e.g., P450cam `2CPP` with `HEM`).
    /// Strictly suppresses ALL speculative apo-metal heuristics (Step 3a 4-ligand cliques, Step 3b
    /// 3-ligand cliques, and Step 3c dense thiolate cages) so verified experimental holo-ligand
    /// masks (Step 1b) and covalent disulfides (Steps 1a, 2a, 2b) remain strictly authoritative
    /// (`INV-S3B-COFACTOR-STEREOCHEM-2`, `INV-W1B-CARBONYL-AND-HOLO-GATE-3`).
    DisabledExperimentalHolo = 2,
}

const _: () = assert!(core::mem::size_of::<ApoMetalTrilaterationMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ApoMetalTrilaterationMode>>() == 1);

impl ApoMetalTrilaterationMode {
    /// Derives the canonical trilateration policy from experimental provenance and `PV3DCOF1`
    /// `bound_cofactors`.
    ///
    /// Activates [`Self::DisabledExperimentalHolo`] strictly on experimental structures carrying an
    /// observed **metal, metalloporphyrin heme, or polynuclear Fe-S** holo cofactor
    /// (`is_porphyrin_heme() || is_polynuclear_fe_s_cluster() || is_structural_transition_metal()`,
    /// i.e. `HEM`/`HEC`/`FES`/`SF4`/`F3S`/`ZN`/`FE`/`FE2`/`CU`/`CU1`/`CUA`/`CO`/`3CO`/`CD`/`HG`/`MO`/`W`/`V`),
    /// while keeping non-metal organic cofactor crystals (`FAD`, `FMN`, `PLP`, `TPP`, `BTN`, `PQQ`,
    /// `H4B`, `NAD`, `NAG`), hard alkaline-earth/non-thiolate ions (`CA`, `MG`, `MN`, `MN3`),
    /// crystallization artifacts (`NI`), apo crystals, and predicted AFDB structures in
    /// [`Self::Enabled`].
    #[inline]
    #[must_use]
    pub fn from_experimental_and_cofactors(
        is_experimental: bool,
        bound_cofactors: &[CofactorCode],
    ) -> Self {
        let has_metal_holo = is_experimental
            && bound_cofactors.iter().any(|c| {
                c.is_porphyrin_heme()
                    || c.is_polynuclear_fe_s_cluster()
                    || c.is_structural_transition_metal()
            });
        if has_metal_holo {
            Self::DisabledExperimentalHolo
        } else {
            Self::Enabled
        }
    }
}

/// Closed 1-byte opt-in switch for canonical Chennamsetty (2009) all-atom Shrake–Rupley `SAP-8Å`
/// evaluation (`size_of == 1`, `size_of::<Option<_>>() == 1`, `INV-WD-SAP-1`).
///
/// Non-SAP callers (e.g. cysteine redox/metal auditing, non-SAP 3D ribbon modes, VEP site context)
/// pass [`SapComputeMode::Disabled`] to avoid all-atom Shrake–Rupley SASA overhead.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SapComputeMode {
    /// Skip all-atom Shrake–Rupley `SAP-8Å` evaluation (zero SASA compute overhead).
    Disabled = 0,
    /// Evaluate canonical Chennamsetty (2009) all-atom Shrake–Rupley `SAP-8Å`.
    #[default]
    Enabled = 1,
}

const _: () = assert!(core::mem::size_of::<SapComputeMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SapComputeMode>>() == 1);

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
    /// Excised/non-physical atoms (cleaved signal peptides, excised tags/cropped flanks, or
    /// unmapped template atoms) excluded **before** disulfide pairing, metal coordination,
    /// cysteine redox accounting, SAP, and dipole scoring.
    pub excised_atom_mask: Option<&'a [bool]>,
    /// Modeled lipid-bilayer transmembrane helix atoms excluded from aqueous surface alerts
    /// (`max_sap_8a`, globular SAP, and aqueous `ExposedFreeThiol` flagging), while
    /// remaining included in disulfide pairing, metal coordination, and `buried_free_cysteines_count`.
    pub membrane_tm_atom_mask: Option<&'a [bool]>,
    pub motif_metal_ligand_mask: Option<&'a [bool]>,
    pub motif_binuclear_ligand_mask: Option<&'a [bool]>,
    pub polymer_gap_runs: &'a [PolymerGapRun],
    pub coord_mode: HseCoordinateMode<'a>,
    /// Optional `.p3d` torsion frame supplying quantized `chi_slab` for heavy-atom `SG`/`ND1`/`NE2` reconstruction.
    pub chi_frame: Option<&'a AnchoredTorsionFrame>,
    /// Optional native template residues aligned to `chi_frame`; when `Some(native)`, `chi_frame` is only
    /// consulted at positions where `native[i] == residues[i]` so engineered mutations fall back to $C_\beta$.
    pub native_residues: Option<&'a [Residue]>,
    /// Optional clade `{Cys, His}` conservation track gating geometry-only (`Geometry3d`) metal cliques.
    pub msa_metal_ligand_conservation: Option<MsaMetalLigandConservation<'a>>,
    /// Optional per-atom mask (`0..atoms.len()`) of cysteines verified to form a covalent
    /// inter-chain disulfide bond on an experimental co-complex (`INV-D3-INTERCHAIN-DISULFIDE-1`).
    pub interchain_disulfide_mask: Option<&'a [bool]>,
    /// Optional per-atom mask (`0..atoms.len()`) of cysteines failing local-register confidence
    /// (`< 40%` flanking sequence identity or adjacent alignment indel on a non-identity template).
    /// Marked cysteines abstain cleanly across disulfide pairing (Steps 2a–2b), geometry-only apo
    /// metal trilateration (Steps 3a–3c), and Step 4 free-thiol classification without disturbing
    /// Step 1a inter-chain disulfides or Step 1b verified holo/motif metal ligands.
    pub disulfide_register_untrusted_mask: Option<&'a [bool]>,
    /// Policy gating geometry-only apo metal-shell trilateration (`INV-S3B-COFACTOR-STEREOCHEM-2`).
    pub apo_metal_trilateration_mode: ApoMetalTrilaterationMode,
    /// Minimum predicted-structure `pLDDT` required for cysteine 3D auditing (`50` on globular
    /// folds, `70` on `NonGlobularExtended` AFDB models matching `unmodeled_3d_spans`; `INV-W7-2`).
    pub min_predicted_plddt: u8,
    /// Reporting list cap policy (`WireCapped` default for bounded non-audit wire DTOs;
    /// `Untruncated` opt-in for `pvault-audit` partner tracking prior to final DTO truncation;
    /// `INV-W8-3`, `INV-W8-10`).
    pub cys_list_limit: CysAuditListLimit,
    /// Policy gating cryo-EM / moderate-resolution (`> 2.20 Å` finite experimental resolution)
    /// disulfide twilight-zone abstention (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
    pub cryo_em_twilight_policy: super::disulfide_geom::CryoEmTwilightPolicy,
    /// Opt-in gate controlling whether canonical all-atom Shrake–Rupley `SAP-8Å` runs (`INV-WD-SAP-1`).
    pub sap_mode: SapComputeMode,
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
            excised_atom_mask: None,
            membrane_tm_atom_mask: None,
            motif_metal_ligand_mask: None,
            motif_binuclear_ligand_mask: None,
            polymer_gap_runs: &[],
            coord_mode: HseCoordinateMode::DenseModelAtom1Based,
            chi_frame: None,
            native_residues: None,
            msa_metal_ligand_conservation: None,
            interchain_disulfide_mask: None,
            disulfide_register_untrusted_mask: None,
            apo_metal_trilateration_mode: ApoMetalTrilaterationMode::Enabled,
            min_predicted_plddt: 50,
            cys_list_limit: CysAuditListLimit::WireCapped,
            cryo_em_twilight_policy: super::disulfide_geom::CryoEmTwilightPolicy::StrictCutoffOnly,
            sap_mode: SapComputeMode::Enabled,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn includes_atom(&self, atom_idx0: usize) -> bool {
        self.coord_mode.includes_atom(self.atoms.len(), atom_idx0)
    }

    #[inline]
    #[must_use]
    pub(super) fn is_surface_excluded_atom(&self, atom_idx0: usize) -> bool {
        !self.includes_atom(atom_idx0)
            || super::is_mask_set(self.excised_atom_mask, atom_idx0)
            || super::is_mask_set(self.membrane_tm_atom_mask, atom_idx0)
    }

    #[inline]
    #[must_use]
    pub(super) fn atom_pos1_opt(&self, atom_idx0: usize) -> Option<ModelAtomPos1> {
        self.coord_mode
            .atom_to_pos1_opt(self.polymer_gap_runs, self.atoms.len(), atom_idx0)
    }
}

/// Self-contained per-residue evolutionary conservation and protection prior passed from
/// `pvault-query` into `pvault-3d::hse` without creating a crate cycle.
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
    /// Optional hoisted `GEMME` / `JET` evolutionary trace conservation $T_{\text{JET}} \in [0, 1]$
    /// (`1 B`, fits inside existing tail padding with `0 B` struct-size growth,
    /// `INV-3D-ESCOTT-PATCH-CV-1`).
    pub t_jet: pvault_core::epistasis::OptionalUnitQ8,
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
            t_jet: pvault_core::epistasis::OptionalUnitQ8::NONE,
        }
    }
}

/// Closed 4-variant domain ADT categorizing whole-structure 3D spatial conservation clustering
/// via Global Moran's $I_{8\text{\AA}}$ (`INV-HOTSPOT-QUADRANT-ADT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "HotspotQuadrantCountsDto")
)]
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centroid_col_1based: Option<CentroidCol1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aa: Option<char>,
    pub hse_up: u8,
    pub coord_8a: u8,
    pub shannon_entropy_bits: f32,
    pub contact_entropy_8a: f32,
}

use pvault_core::wire::serde_skip::{is_false, is_zero_u16};

/// Whole-structure 3D spatial conservation, `HSE × H` hotspot, continuous `SAP-8Å` peak
/// (for 3D ribbon coloring & PROSS rescue), and Cysteine disulfide/free-thiol/metal summary DTO.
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
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub folded_surface_residues_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disulfide_pairs: Vec<DisulfideCysPairDto<S>>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub disulfide_pairs_total_count: u16,
    #[serde(default, skip_serializing_if = "is_false")]
    pub disulfide_pairs_truncated: bool,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub interchain_disulfide_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exposed_free_cysteines: Vec<ExposedFreeCysDto<S>>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub exposed_free_cysteines_total_count: u16,
    #[serde(default, skip_serializing_if = "is_false")]
    pub exposed_free_cysteines_truncated: bool,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub buried_free_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub metal_coordinated_cysteines_count: u16,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "serialize_capped_metal_residues"
    )]
    pub metal_coordinated_residues: Vec<Pos1<S>>,
    /// Unmatched non-metal cysteine pairs on finite `> 2.20 Å` experimental templates falling inside
    /// the monotone cryo-EM disulfide twilight-zone envelope (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`,
    /// `INV-W1-CYS-SE3-WIRE-5`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ambiguous_cryoem_disulfide_pairs: Vec<DisulfideCysPairDto<S>>,
    /// Exact untruncated count of cysteines abstained inside `ambiguous_cryoem_disulfide_pairs`
    /// (`2 * pairs_before_truncation`; `INV-W1-CYS-SE3-WIRE-5`).
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub ambiguous_cryoem_disulfide_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub protected_interface_residues_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structure_accession: Option<String>,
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
            folded_surface_residues_count: 0,
            disulfide_pairs: Vec::new(),
            disulfide_pairs_total_count: 0,
            disulfide_pairs_truncated: false,
            interchain_disulfide_cysteines_count: 0,
            exposed_free_cysteines: Vec::new(),
            exposed_free_cysteines_total_count: 0,
            exposed_free_cysteines_truncated: false,
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: 0,
            metal_coordinated_residues: Vec::new(),
            ambiguous_cryoem_disulfide_pairs: Vec::new(),
            ambiguous_cryoem_disulfide_cysteines_count: 0,
            protected_interface_residues_count: 0,
            structure_accession: None,
        }
    }

    /// Truncates `disulfide_pairs` to `max_len` while preserving
    /// `disulfide_pairs_total_count` and synchronizing `disulfide_pairs_truncated`
    /// (`INV-3DI-RECALL-DISULFIDE-TRUNC-4`).
    #[inline]
    pub fn truncate_disulfide_pairs(&mut self, max_len: usize) {
        self.disulfide_pairs.truncate(max_len);
        self.disulfide_pairs_truncated =
            self.disulfide_pairs.len() < usize::from(self.disulfide_pairs_total_count);
    }

    /// Truncates `exposed_free_cysteines` to `max_len` while preserving
    /// `exposed_free_cysteines_total_count` and synchronizing `exposed_free_cysteines_truncated`
    /// (`INV-LANE-A-3`).
    #[inline]
    pub fn truncate_exposed_free_cysteines(&mut self, max_len: usize) {
        self.exposed_free_cysteines.truncate(max_len);
        self.exposed_free_cysteines_truncated = self.exposed_free_cysteines.len()
            < usize::from(self.exposed_free_cysteines_total_count);
    }

    /// Clears cysteine/surface-audit detail fields (used on compact cluster inspection responses)
    /// while keeping `disulfide_pairs_truncated == false` and
    /// `exposed_free_cysteines_truncated == false` (`INV-LANE-A-3`,
    /// `INV-3DI-RECALL-DISULFIDE-TRUNC-4`).
    #[inline]
    pub fn clear_cysteine_and_surface_details(&mut self) {
        self.folded_surface_residues_count = 0;
        self.disulfide_pairs.clear();
        self.disulfide_pairs_total_count = 0;
        self.disulfide_pairs_truncated = false;
        self.exposed_free_cysteines.clear();
        self.exposed_free_cysteines_total_count = 0;
        self.exposed_free_cysteines_truncated = false;
        self.buried_free_cysteines_count = 0;
        self.metal_coordinated_cysteines_count = 0;
        self.metal_coordinated_residues.clear();
        self.ambiguous_cryoem_disulfide_pairs.clear();
        self.ambiguous_cryoem_disulfide_cysteines_count = 0;
        self.protected_interface_residues_count = 0;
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
                    centroid_col_1based: h.centroid_col_1based,
                    aa: h.aa,
                    hse_up: h.hse_up,
                    coord_8a: h.coord_8a,
                    shannon_entropy_bits: h.shannon_entropy_bits,
                    contact_entropy_8a: h.contact_entropy_8a,
                })
            })
            .collect();
        let disulfide_pairs: Vec<DisulfideCysPairDto<Dst>> = self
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
        let exposed_free_cysteines: Vec<ExposedFreeCysDto<Dst>> = self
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
        let ambiguous_cryoem_disulfide_pairs: Vec<DisulfideCysPairDto<_>> = self
            .ambiguous_cryoem_disulfide_pairs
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
        let ambiguous_cryoem_disulfide_cysteines_count =
            u16::try_from(ambiguous_cryoem_disulfide_pairs.len().saturating_mul(2))
                .unwrap_or(u16::MAX);
        let disulfide_pairs_truncated =
            disulfide_pairs.len() < usize::from(self.disulfide_pairs_total_count);
        let exposed_free_cysteines_truncated =
            exposed_free_cysteines.len() < usize::from(self.exposed_free_cysteines_total_count);
        SpatialConservationSummaryDto {
            morans_i_8a: self.morans_i_8a,
            spatial_tier: self.spatial_tier,
            mean_coord_8a: self.mean_coord_8a,
            mean_hse_up: self.mean_hse_up,
            quadrant_counts: self.quadrant_counts,
            top_surface_hotspots,
            max_sap_8a: self.max_sap_8a,
            folded_surface_residues_count: self.folded_surface_residues_count,
            disulfide_pairs,
            disulfide_pairs_total_count: self.disulfide_pairs_total_count,
            disulfide_pairs_truncated,
            interchain_disulfide_cysteines_count: self.interchain_disulfide_cysteines_count,
            exposed_free_cysteines,
            exposed_free_cysteines_total_count: self.exposed_free_cysteines_total_count,
            exposed_free_cysteines_truncated,
            buried_free_cysteines_count: self.buried_free_cysteines_count,
            metal_coordinated_cysteines_count: self.metal_coordinated_cysteines_count,
            metal_coordinated_residues,
            ambiguous_cryoem_disulfide_pairs,
            ambiguous_cryoem_disulfide_cysteines_count: ambiguous_cryoem_disulfide_cysteines_count
                .max(self.ambiguous_cryoem_disulfide_cysteines_count),
            protected_interface_residues_count: self.protected_interface_residues_count,
            structure_accession: self.structure_accession,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn reinterpret_coord_mode<Dst>(self) -> SpatialConservationSummaryDto<Dst> {
        self.filter_map_positions(|pos| Some(Pos1::from_nonzero(pos.as_nonzero())))
    }
}

#[cfg(test)]
mod metal_wire_tests {
    use super::*;
    use pvault_core::types::CanonicalPos1;

    #[test]
    fn clear_cysteine_and_surface_details_clears_metal_coordinated_residues() {
        let mut dto = SpatialConservationSummaryDto::<pvault_core::types::Canonical>::empty();
        dto.metal_coordinated_residues = (1u16..=40)
            .map(|p| CanonicalPos1::new(p).expect("nonzero"))
            .collect();
        dto.metal_coordinated_cysteines_count = 40;

        // In-memory vector remains 100% untruncated for internal scientific consumers.
        assert_eq!(dto.metal_coordinated_residues.len(), 40);

        // clear_cysteine_and_surface_details clears metal_coordinated_residues alongside count (INV-MCP-FID-4).
        dto.clear_cysteine_and_surface_details();
        assert!(dto.metal_coordinated_residues.is_empty());
        assert_eq!(dto.metal_coordinated_cysteines_count, 0);
    }
}
