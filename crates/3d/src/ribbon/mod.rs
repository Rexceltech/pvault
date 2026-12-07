//! Unified 4-Representation Molecular Scene Mesher & 15-Mode In-Place Vertex Recoloring Engine
//! (`pvault_3d::ribbon`, `INV-WASM-CANONICAL-3D-REPS`).
//!
//! Tessellates `Cartoon`, `Stick`, `Sphere`, and `Surface` representations into a single
//! zero-copy 44-byte `RibbonVertex` + `u32` index buffer with $O(V)$ role-aware recoloring.

mod coloring;
mod primitives;
#[cfg(test)]
mod tests;

pub use self::coloring::{
    PrecomputedChain3dColoring, ResidueTargetFlags, UNANNOTATED_QUALITY_RGBA,
    apply_heteroatom_cpk_accent, b_factor_rgba, clade_entropy_bits_rgba, conservation_entropy_rgba,
    contact_entropy_8a_rgba, dms_sensitivity_rgba, electrostatic_charge_rgba,
    hotspot_quadrant_rgba, hydropathy_window_19_rgba, hydrophobicity_kd_rgba, lddt_rgba,
    plddt_rgba, resolve_residue_color_with_mode, resolve_residue_color_with_target,
    sap_score_with_ao_to_rgb, surface_sap_rgba,
};

use self::coloring::{
    ResolvedResidueStyle, RibbonStyleContext, build_active_residue_vec, has_surface_flag,
    resolve_styled_vertex_rgba,
};
pub use self::primitives::{
    CaTraceEndpoint, MAX_CONTIGUOUS_CA_BOND_SQ_ANG, SURFACE_INNER_TRACE_RADIUS,
    append_ca_trace_cylinder,
};
use self::primitives::{
    append_bspline_cartoon_ribbon, append_licorice_sticks_for_chain, append_vdw_spheres_for_chain,
    build_impostor_buffers, build_surface_with_inner_trace,
};
use crate::hse::WorkbenchSpatialProfileReport;
use crate::math::{dist, dot, normalize, orthogonal_unit_axis, sub};
use crate::nerf::{
    AnchoredTorsionFrame, BOND_ANGLE_CA_C_O, BOND_ANGLE_N_C_CA_CB, BOND_ANGLE_N_CA_C, BOND_LEN_C_O,
    BOND_LEN_CA_C, BOND_LEN_CA_CB, BOND_LEN_CA_CB_PRO, BOND_LEN_N_CA, BackboneResidueAtoms,
    DIHEDRAL_N_C_CA_CB, DIHEDRAL_N_C_CA_CB_PRO, NerfBondGeometry, nerf_place_atom_with_sincos,
};
use crate::sidechain::{VertexHeteroatomTag, reconstruct_chain_heavy_atoms_with_native};
use pvault_core::types::{ModelAtomIdx0, Residue, SecondaryStructure, State3Di};
use pvault_core::wire::WireColumnStat;
use serde::{Deserialize, Serialize};

/// 44-byte interleaved GPU vertex shared across `Cartoon`, `Stick`, `Sphere`, and `Surface`
/// (`#[repr(C)]`, `bytemuck::Pod`, `Zeroable`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize,
)]
pub struct RibbonVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color_rgba: [f32; 4],
    /// 0-based `Domain 3` model residue/atom index (`0..atoms.len()`).
    pub model_atom_idx: u16,
    /// Ambient Occlusion byte (`0` = unoccluded `1.0`; `1..=255` = `[0.35, 1.0]`).
    pub ao_byte: u8,
    /// Packed low-nibble dynamic flags (`0x01` violated, `0x02` gap, `0x04` surface, `0x08` sub)
    /// and upper-nibble `VertexHeteroatomTag` (`0xF0`).
    pub flags: u8,
}

const _: () = assert!(core::mem::size_of::<RibbonVertex>() == 44);

/// 32-byte GPU instance attribute for a ray-marched analytical sphere impostor (`#[repr(C)]`, `bytemuck::Pod`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize,
)]
pub struct AtomImpostorInstance {
    pub center: [f32; 3],
    pub radius: f32,
    pub color_rgba: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<AtomImpostorInstance>() == 32);

/// 48-byte GPU instance attribute for a ray-marched analytical cylinder/capsule impostor (`#[repr(C)]`, `bytemuck::Pod`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize,
)]
pub struct BondImpostorInstance {
    pub start: [f32; 3],
    pub radius: f32,
    pub end: [f32; 3],
    pub flags: u32,
    pub color_rgba: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<BondImpostorInstance>() == 48);

/// Vertex flag bit (`0x01`) indicating a conserved clade mismatch ($H \le 0.25\text{ bits}$).
pub const VERTEX_FLAG_VIOLATED: u8 = 0x01;
/// Vertex flag bit (`0x02`) indicating a deletion gap (`'-'` or `'.'`) in the active target sequence.
pub const VERTEX_FLAG_TARGET_GAP: u8 = 0x02;
/// Vertex flag bit (`0x04`) indicating a translucent Gaussian molecular surface vertex (`alpha = 0.86`).
pub const VERTEX_FLAG_SURFACE: u8 = 0x04;
/// Vertex flag bit (`0x08`) indicating a residue substitution (`target_aa != centroid_aa`).
pub const VERTEX_FLAG_TARGET_SUB: u8 = 0x08;
/// Bitmask preserving static vertex metadata (`VERTEX_FLAG_SURFACE` + `VertexHeteroatomTag`) across recolors.
pub const VERTEX_STATIC_FLAGS_MASK: u8 = 0xF4;

/// Closed 4-variant domain ADT governing 3D molecular geometry tessellation (`INV-WASM-CANONICAL-3D-REPS`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StructureRepMode {
    #[default]
    Cartoon = 0,
    Stick = 1,
    Sphere = 2,
    Surface = 3,
}

const _: () = assert!(core::mem::size_of::<StructureRepMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<StructureRepMode>>() == 1);

impl StructureRepMode {
    #[inline]
    #[must_use]
    pub const fn from_u8_lossy(raw: u8) -> Self {
        match raw {
            1 => Self::Stick,
            2 => Self::Sphere,
            3 => Self::Surface,
            _ => Self::Cartoon,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Closed 15-variant domain ADT governing 3D vertex coloring (`INV-RIBBON-COLOR-ADT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RibbonColorMode {
    #[default]
    ConservationEntropy = 0,
    SecondaryStructure = 1,
    RainbowNToC = 2,
    TargetSequenceMatch = 3,
    AiConfidencePlddt = 4,
    StructuralState3Di = 5,
    HydrophobicityKd = 6,
    ShapelyAminoAcid = 7,
    HydropathyWindow19 = 8,
    ElectrostaticChargePh74 = 9,
    SurfaceAggregationPropensity = 10,
    MutationalSensitivityDms = 11,
    LocalSuperpositionLddt = 12,
    ContactEntropy8A = 13,
    HotspotQuadrantHse = 14,
}

const _: () = assert!(core::mem::size_of::<RibbonColorMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<RibbonColorMode>>() == 1);

impl RibbonColorMode {
    #[inline]
    #[must_use]
    pub const fn from_u8_lossy(raw: u8) -> Self {
        match raw {
            1 => Self::SecondaryStructure,
            2 => Self::RainbowNToC,
            3 => Self::TargetSequenceMatch,
            4 => Self::AiConfidencePlddt,
            5 => Self::StructuralState3Di,
            6 => Self::HydrophobicityKd,
            7 => Self::ShapelyAminoAcid,
            8 => Self::HydropathyWindow19,
            9 => Self::ElectrostaticChargePh74,
            10 => Self::SurfaceAggregationPropensity,
            11 => Self::MutationalSensitivityDms,
            12 => Self::LocalSuperpositionLddt,
            13 => Self::ContactEntropy8A,
            14 => Self::HotspotQuadrantHse,
            _ => Self::ConservationEntropy,
        }
    }

    #[inline]
    #[must_use]
    pub const fn requires_3d_context(self) -> bool {
        matches!(
            self,
            Self::StructuralState3Di
                | Self::SurfaceAggregationPropensity
                | Self::LocalSuperpositionLddt
                | Self::ContactEntropy8A
                | Self::HotspotQuadrantHse
        )
    }

    #[inline]
    #[must_use]
    pub const fn is_spatial_poolable(self) -> bool {
        matches!(
            self,
            Self::ConservationEntropy
                | Self::HydrophobicityKd
                | Self::SurfaceAggregationPropensity
                | Self::MutationalSensitivityDms
                | Self::ContactEntropy8A
                | Self::HotspotQuadrantHse
        )
    }

    #[inline]
    #[must_use]
    pub const fn is_property_scale(self) -> bool {
        !matches!(
            self,
            Self::SecondaryStructure
                | Self::RainbowNToC
                | Self::StructuralState3Di
                | Self::ShapelyAminoAcid
        )
    }
}

/// Cohesive borrowed specification for 3D scene representation meshing and $O(V)$ recoloring.
#[derive(Copy, Clone, Debug)]
pub struct RibbonMeshSpec<'a> {
    pub seq: &'a [Residue],
    pub atoms: &'a [BackboneResidueAtoms],
    pub ss_per_res: &'a [SecondaryStructure],
    pub rep_mode: StructureRepMode,
    pub extrude_cartoon_focus_sticks: bool,
    pub color_mode: RibbonColorMode,
    pub spatial_pooling_3d: bool,
    pub chi_frame: Option<&'a AnchoredTorsionFrame>,
    pub col_stats: Option<&'a [WireColumnStat]>,
    pub mapped_col_mask: Option<&'a [bool]>,
    pub dms_scores: Option<&'a [f32]>,
    pub violated_atoms: &'a [ModelAtomIdx0],
    pub focus_atoms: &'a [ModelAtomIdx0],
    pub target_aligned_ascii: Option<&'a [u8]>,
    pub plddt_per_res: Option<&'a [f32]>,
    pub b_factor_per_res: Option<&'a [f32]>,
    pub lddt_per_res: Option<&'a [f32]>,
    pub states_3di_override: Option<&'a [State3Di]>,
    pub spatial_profile_override: Option<&'a WorkbenchSpatialProfileReport>,
}

/// Alias emphasizing multi-representation scene construction (`Cartoon`, `Stick`, `Sphere`, `Surface`).
pub type SceneMeshSpec<'a> = RibbonMeshSpec<'a>;

impl<'a> RibbonMeshSpec<'a> {
    #[inline]
    #[must_use]
    pub const fn new(
        seq: &'a [Residue],
        atoms: &'a [BackboneResidueAtoms],
        ss_per_res: &'a [SecondaryStructure],
    ) -> Self {
        Self {
            seq,
            atoms,
            ss_per_res,
            rep_mode: StructureRepMode::Cartoon,
            extrude_cartoon_focus_sticks: false,
            color_mode: RibbonColorMode::ConservationEntropy,
            spatial_pooling_3d: false,
            chi_frame: None,
            col_stats: None,
            mapped_col_mask: None,
            dms_scores: None,
            violated_atoms: &[],
            focus_atoms: &[],
            target_aligned_ascii: None,
            plddt_per_res: None,
            b_factor_per_res: None,
            lddt_per_res: None,
            states_3di_override: None,
            spatial_profile_override: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_rep_mode(mut self, rep_mode: StructureRepMode) -> Self {
        self.rep_mode = rep_mode;
        self.extrude_cartoon_focus_sticks = true;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_cartoon_focus_sticks(mut self, enabled: bool) -> Self {
        self.extrude_cartoon_focus_sticks = enabled;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_color_mode(mut self, color_mode: RibbonColorMode) -> Self {
        self.color_mode = color_mode;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_spatial_pooling_3d(mut self, spatial_pooling_3d: bool) -> Self {
        self.spatial_pooling_3d = spatial_pooling_3d;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_chi_frame(mut self, chi_frame: &'a AnchoredTorsionFrame) -> Self {
        self.chi_frame = Some(chi_frame);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_col_stats(mut self, col_stats: &'a [WireColumnStat]) -> Self {
        self.col_stats = Some(col_stats);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_mapped_col_mask(mut self, mapped_col_mask: &'a [bool]) -> Self {
        self.mapped_col_mask = Some(mapped_col_mask);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_dms_scores(mut self, dms_scores: &'a [f32]) -> Self {
        self.dms_scores = Some(dms_scores);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_violated_atoms(mut self, violated_atoms: &'a [ModelAtomIdx0]) -> Self {
        self.violated_atoms = violated_atoms;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_focus_atoms(mut self, focus_atoms: &'a [ModelAtomIdx0]) -> Self {
        self.focus_atoms = focus_atoms;
        self.extrude_cartoon_focus_sticks = true;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_target_aligned_ascii(mut self, target_aligned_ascii: &'a [u8]) -> Self {
        self.target_aligned_ascii = Some(target_aligned_ascii);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_plddt_per_res(mut self, plddt_per_res: &'a [f32]) -> Self {
        self.plddt_per_res = Some(plddt_per_res);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_b_factor_per_res(mut self, b_factor_per_res: &'a [f32]) -> Self {
        self.b_factor_per_res = Some(b_factor_per_res);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_lddt_per_res(mut self, lddt_per_res: &'a [f32]) -> Self {
        self.lddt_per_res = Some(lddt_per_res);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_states_3di(mut self, states_3di: &'a [State3Di]) -> Self {
        self.states_3di_override = Some(states_3di);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_spatial_profile(
        mut self,
        spatial_profile: &'a WorkbenchSpatialProfileReport,
    ) -> Self {
        self.spatial_profile_override = Some(spatial_profile);
        self
    }
}

/// Complete contiguous GPU geometry payload for a 3D molecular scene.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RibbonMesh {
    pub vertices: Vec<RibbonVertex>,
    pub indices: Vec<u32>,
    /// Number of opaque indices at the front of `indices` (`0..opaque_index_count`), followed by
    /// translucent surface triangles (`opaque_index_count..indices.len()`).
    pub opaque_index_count: u32,
    pub atom_impostors: Vec<AtomImpostorInstance>,
    pub bond_impostors: Vec<BondImpostorInstance>,
}

impl RibbonMesh {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
            && self.indices.is_empty()
            && self.atom_impostors.is_empty()
            && self.bond_impostors.is_empty()
    }
}

/// Classification of a residue against an aligned target sequence.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TargetColumnClass {
    #[default]
    Absent,
    Match,
    Substitution,
    Gap,
}

#[inline]
pub(super) fn classify_target_column(
    centroid_seq: &[Residue],
    target_aligned_ascii: Option<&[u8]>,
    col_idx: usize,
) -> TargetColumnClass {
    let Some(target) = target_aligned_ascii else {
        return TargetColumnClass::Absent;
    };
    let Some(&tb) = target.get(col_idx) else {
        return TargetColumnClass::Gap;
    };
    if tb == b'-' || tb == b'.' {
        return TargetColumnClass::Gap;
    }
    let centroid_upper = centroid_seq
        .get(col_idx)
        .map_or(b'X', |r| r.to_ascii_upper());
    if tb.to_ascii_uppercase() == centroid_upper {
        TargetColumnClass::Match
    } else {
        TargetColumnClass::Substitution
    }
}

#[inline]
pub(super) const fn encode_dynamic_vertex_flags(
    is_violated: bool,
    target_class: TargetColumnClass,
) -> u8 {
    let mut f = if is_violated {
        VERTEX_FLAG_VIOLATED
    } else {
        0u8
    };
    match target_class {
        TargetColumnClass::Absent | TargetColumnClass::Match => {}
        TargetColumnClass::Gap => f |= VERTEX_FLAG_TARGET_GAP,
        TargetColumnClass::Substitution => f |= VERTEX_FLAG_TARGET_SUB,
    }
    f
}

/// Classifies per-residue secondary structure from $C_\alpha$ distance geometry (`i..i+2`, `i..i+3`, `i..i+4`)
/// in $O(N)$ time when explicit torsion secondary structure is unavailable.
#[must_use]
pub fn classify_ca_secondary_structure(atoms: &[BackboneResidueAtoms]) -> Vec<SecondaryStructure> {
    let n = atoms.len();
    let mut raw = vec![SecondaryStructure::Loop; n];
    if n < 4 {
        return raw;
    }
    for (i, slot) in raw.iter_mut().enumerate() {
        let i0 = i.saturating_sub(1).min(n - 4);
        let p0 = atoms[i0].ca;
        let d2 = dist(p0, atoms[(i0 + 2).min(n - 1)].ca);
        let d3 = dist(p0, atoms[(i0 + 3).min(n - 1)].ca);
        let d4 = if i0 + 4 < n {
            dist(p0, atoms[i0 + 4].ca)
        } else {
            d3 + 1.0
        };
        if (4.7..=5.95).contains(&d2) && (4.4..=6.1).contains(&d3) && (5.1..=7.2).contains(&d4) {
            *slot = SecondaryStructure::Helix;
        } else if d2 >= 6.0 && d3 >= 8.4 {
            *slot = SecondaryStructure::Sheet;
        }
    }
    let mut smoothed = raw.clone();
    for i in 1..(n - 1) {
        if raw[i - 1] == raw[i + 1] && raw[i] != raw[i - 1] {
            smoothed[i] = raw[i - 1];
        }
    }
    // Enforce minimum contiguous run lengths (Helix >= 3, Sheet >= 2) to prevent 1-2 residue
    // cartoon ribbon blips on noisy Cα-only traces.
    let mut i = 0usize;
    while i < n {
        let state = smoothed[i];
        let mut end = i + 1;
        while end < n && smoothed[end] == state {
            end += 1;
        }
        let min_len = match state {
            SecondaryStructure::Helix => 3,
            SecondaryStructure::Sheet => 2,
            SecondaryStructure::Loop | SecondaryStructure::Turn => 1,
        };
        if end - i < min_len {
            smoothed[i..end].fill(SecondaryStructure::Loop);
        }
        i = end;
    }
    smoothed
}

#[inline]
fn local_ca_orthonormal_axes(ca_coords: &[[f32; 3]], i: usize) -> ([f32; 3], [f32; 3]) {
    let n_res = ca_coords.len();
    let ca = ca_coords[i];
    let raw_fwd = if i + 1 < n_res {
        sub(ca_coords[i + 1], ca)
    } else if i > 0 {
        sub(ca, ca_coords[i - 1])
    } else {
        [1.0, 0.0, 0.0]
    };
    let u_fwd = if dot(raw_fwd, raw_fwd) > 1e-8 {
        normalize(raw_fwd)
    } else {
        [1.0, 0.0, 0.0]
    };
    let raw_bwd = if i > 0 {
        sub(ca, ca_coords[i - 1])
    } else {
        raw_fwd
    };
    let u_bwd = if dot(raw_bwd, raw_bwd) > 1e-8 {
        normalize(raw_bwd)
    } else {
        u_fwd
    };

    let sum_u = [
        u_fwd[0] + u_bwd[0],
        u_fwd[1] + u_bwd[1],
        u_fwd[2] + u_bwd[2],
    ];
    let e1 = if dot(sum_u, sum_u) > 1e-8 {
        normalize(sum_u)
    } else {
        u_fwd
    };
    let diff_u = sub(u_fwd, u_bwd);
    let proj = dot(diff_u, e1);
    let diff_ortho = [
        diff_u[0] - proj * e1[0],
        diff_u[1] - proj * e1[1],
        diff_u[2] - proj * e1[2],
    ];
    let e2 = if dot(diff_ortho, diff_ortho) > 1e-8 {
        normalize(diff_ortho)
    } else {
        orthogonal_unit_axis(e1)
    };
    (e1, e2)
}

/// Reconstructs heavy backbone + `(2S)` L-amino acid $C_\beta$ atoms (`N, Cα, C, O, Cβ`) from a
/// $C_\alpha$-only coordinate trace (`INV-ORTHONORMAL-CA-RECON-4`).
#[must_use]
pub fn synthesize_backbone_from_ca_trace(
    seq: &[Residue],
    ca_coords: &[[f32; 3]],
) -> Vec<BackboneResidueAtoms> {
    let n_res = ca_coords.len();
    if n_res == 0 {
        return Vec::new();
    }
    let geom_c_o = NerfBondGeometry::from_bond(BOND_LEN_C_O, BOND_ANGLE_CA_C_O);
    let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
    let geom_ca_cb_pro = NerfBondGeometry::from_bond(BOND_LEN_CA_CB_PRO, BOND_ANGLE_N_C_CA_CB);
    let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();
    let (cb_pro_sin, cb_pro_cos) = DIHEDRAL_N_C_CA_CB_PRO.sin_cos();
    let (sin_half_ncac, cos_half_ncac) = (0.5 * BOND_ANGLE_N_CA_C).sin_cos();
    let mut atoms = Vec::with_capacity(n_res);

    for i in 0..n_res {
        let ca = ca_coords[i];
        let (e1, e2) = local_ca_orthonormal_axes(ca_coords, i);

        let d_n = [
            (-sin_half_ncac).mul_add(e1[0], cos_half_ncac * e2[0]),
            (-sin_half_ncac).mul_add(e1[1], cos_half_ncac * e2[1]),
            (-sin_half_ncac).mul_add(e1[2], cos_half_ncac * e2[2]),
        ];
        let d_c = [
            sin_half_ncac.mul_add(e1[0], cos_half_ncac * e2[0]),
            sin_half_ncac.mul_add(e1[1], cos_half_ncac * e2[1]),
            sin_half_ncac.mul_add(e1[2], cos_half_ncac * e2[2]),
        ];

        let n_pos = [
            BOND_LEN_N_CA.mul_add(d_n[0], ca[0]),
            BOND_LEN_N_CA.mul_add(d_n[1], ca[1]),
            BOND_LEN_N_CA.mul_add(d_n[2], ca[2]),
        ];
        let c_pos = [
            BOND_LEN_CA_C.mul_add(d_c[0], ca[0]),
            BOND_LEN_CA_C.mul_add(d_c[1], ca[1]),
            BOND_LEN_CA_C.mul_add(d_c[2], ca[2]),
        ];
        let o_pos = nerf_place_atom_with_sincos(n_pos, ca, c_pos, geom_c_o, 0.0, -1.0);
        let res = seq.get(i).copied().unwrap_or(Residue::A);
        let cb_pos = match res {
            Residue::G => ca,
            Residue::P => nerf_place_atom_with_sincos(
                n_pos,
                c_pos,
                ca,
                geom_ca_cb_pro,
                cb_pro_sin,
                cb_pro_cos,
            ),
            _ => nerf_place_atom_with_sincos(n_pos, c_pos, ca, geom_ca_cb, cb_sin, cb_cos),
        };
        atoms.push(BackboneResidueAtoms {
            n: n_pos,
            ca,
            c: c_pos,
            o: o_pos,
            cb: cb_pos,
        });
    }
    atoms
}

/// Analytical evaluation of a 3D uniform cubic B-spline at parameter `t` in `[0, 1]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SplineSample {
    pub position: [f32; 3],
    pub first_deriv: [f32; 3],
    pub second_deriv: [f32; 3],
}

/// Evaluates a 3D uniform cubic B-spline position, first derivative (`B'(t)`), and second
/// derivative (`B''(t)`) at parameter `t` in `[0, 1]` across control points `p0..=p3`.
#[inline]
#[must_use]
pub fn cubic_bspline_sample(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    t: f32,
) -> SplineSample {
    const INV_6: f32 = 1.0 / 6.0;
    let t2 = t * t;
    let t3 = t2 * t;
    let omt = 1.0 - t;

    let b0 = (omt * omt * omt) * INV_6;
    let b1 = (3.0 * t3 - 6.0 * t2 + 4.0) * INV_6;
    let b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * INV_6;
    let b3 = t3 * INV_6;

    let d0 = -0.5 * omt * omt;
    let d1 = 1.5 * t2 - 2.0 * t;
    let d2 = -1.5 * t2 + t + 0.5;
    let d3 = 0.5 * t2;

    let dd0 = omt;
    let dd1 = 3.0 * t - 2.0;
    let dd2 = 1.0 - 3.0 * t;
    let dd3 = t;

    let mut position = [0.0f32; 3];
    let mut first_deriv = [0.0f32; 3];
    let mut second_deriv = [0.0f32; 3];
    for i in 0..3 {
        position[i] = b0 * p0[i] + b1 * p1[i] + b2 * p2[i] + b3 * p3[i];
        first_deriv[i] = d0 * p0[i] + d1 * p1[i] + d2 * p2[i] + d3 * p3[i];
        second_deriv[i] = dd0 * p0[i] + dd1 * p1[i] + dd2 * p2[i] + dd3 * p3[i];
    }
    SplineSample {
        position,
        first_deriv,
        second_deriv,
    }
}

/// Builds a complete 3D `RibbonMesh` (uniform cubic B-spline cartoon ribbon + Ca/Cb atom & bond impostors).
#[must_use]
pub fn build_cartoon_ribbon_mesh(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    ss_per_res: &[SecondaryStructure],
    col_stats: Option<&[WireColumnStat]>,
    violated_atoms: &[ModelAtomIdx0],
) -> RibbonMesh {
    build_cartoon_ribbon_mesh_with_target(seq, atoms, ss_per_res, col_stats, violated_atoms, None)
}

/// Builds a complete 3D `RibbonMesh` with optional target alignment projection (`target_aligned_ascii`).
#[must_use]
pub fn build_cartoon_ribbon_mesh_with_target(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    ss_per_res: &[SecondaryStructure],
    col_stats: Option<&[WireColumnStat]>,
    violated_atoms: &[ModelAtomIdx0],
    target_aligned_ascii: Option<&[u8]>,
) -> RibbonMesh {
    let mut spec = RibbonMeshSpec::new(seq, atoms, ss_per_res);
    if let Some(stats) = col_stats {
        spec = spec.with_col_stats(stats);
    }
    if !violated_atoms.is_empty() {
        spec = spec.with_violated_atoms(violated_atoms);
    }
    if let Some(target) = target_aligned_ascii {
        spec = spec.with_target_aligned_ascii(target);
    }
    build_ribbon_mesh(&spec)
}

/// Alias for [`build_ribbon_mesh`] emphasizing 4-representation scene construction.
#[inline]
#[must_use]
pub fn build_scene_representation_mesh(spec: &SceneMeshSpec<'_>) -> RibbonMesh {
    build_ribbon_mesh(spec)
}

fn build_cartoon_rep_mesh(
    spec: &RibbonMeshSpec<'_>,
    active_seq: &[Residue],
    style_ctx: &RibbonStyleContext<'_>,
    n: usize,
) -> RibbonMesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let residue_styles: Vec<ResolvedResidueStyle> = (0..n)
        .map(|r| ResolvedResidueStyle::resolve(r, style_ctx))
        .collect();
    let (atom_impostors, bond_impostors) = build_impostor_buffers(
        &spec.seq[..n],
        &spec.atoms[..n],
        &residue_styles,
        spec.col_stats,
        n,
    );
    append_bspline_cartoon_ribbon(
        &spec.atoms[..n],
        &residue_styles,
        &mut vertices,
        &mut indices,
    );

    if spec.extrude_cartoon_focus_sticks
        && (!spec.focus_atoms.is_empty() || !spec.violated_atoms.is_empty())
    {
        let mut focus_mask = vec![false; n];
        let mut any_focus = false;
        for &atom_idx in spec.focus_atoms.iter().chain(spec.violated_atoms.iter()) {
            let idx = atom_idx.as_usize();
            if idx < n {
                focus_mask[idx] = true;
                any_focus = true;
            }
        }
        if any_focus {
            let chain_atoms = reconstruct_chain_heavy_atoms_with_native(
                active_seq,
                Some(&spec.seq[..n]),
                &spec.atoms[..n],
                spec.chi_frame,
            );
            append_licorice_sticks_for_chain(
                &chain_atoms,
                Some(&focus_mask),
                false,
                style_ctx,
                &mut vertices,
                &mut indices,
            );
        }
    }

    let opaque_index_count = u32::try_from(indices.len()).unwrap_or(u32::MAX);
    RibbonMesh {
        vertices,
        indices,
        opaque_index_count,
        atom_impostors,
        bond_impostors,
    }
}

/// Builds a complete 3D `RibbonMesh` (`Cartoon`, `Stick`, `Sphere`, or `Surface`) from a [`RibbonMeshSpec`].
#[must_use]
pub fn build_ribbon_mesh(spec: &RibbonMeshSpec<'_>) -> RibbonMesh {
    let n = spec.atoms.len().min(spec.seq.len());
    if n < 2 {
        return RibbonMesh::default();
    }

    let valid_target = spec
        .target_aligned_ascii
        .filter(|t| !t.is_empty() && t.len() <= spec.seq.len());
    let active_seq = build_active_residue_vec(
        &spec.seq[..n],
        valid_target,
        spec.mapped_col_mask,
        spec.col_stats,
        n,
    );
    let fallback_ss: Vec<SecondaryStructure>;
    let ss_slice: &[SecondaryStructure] = if spec.ss_per_res.len() >= n {
        &spec.ss_per_res[..n]
    } else {
        fallback_ss = classify_ca_secondary_structure(&spec.atoms[..n]);
        &fallback_ss
    };

    let precomputed_3d = PrecomputedChain3dColoring::for_spec(spec, &active_seq);
    let style_ctx = RibbonStyleContext::from_spec(spec, &active_seq, ss_slice, &precomputed_3d);

    if spec.rep_mode == StructureRepMode::Cartoon {
        return build_cartoon_rep_mesh(spec, &active_seq, &style_ctx, n);
    }

    let chain_atoms = reconstruct_chain_heavy_atoms_with_native(
        &active_seq,
        Some(&spec.seq[..n]),
        &spec.atoms[..n],
        spec.chi_frame,
    );
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let opaque_index_count = match spec.rep_mode {
        StructureRepMode::Cartoon => 0,
        StructureRepMode::Stick => {
            append_licorice_sticks_for_chain(
                &chain_atoms,
                None,
                true,
                &style_ctx,
                &mut vertices,
                &mut indices,
            );
            u32::try_from(indices.len()).unwrap_or(u32::MAX)
        }
        StructureRepMode::Sphere => {
            append_vdw_spheres_for_chain(&chain_atoms, &style_ctx, &mut vertices, &mut indices);
            u32::try_from(indices.len()).unwrap_or(u32::MAX)
        }
        StructureRepMode::Surface => build_surface_with_inner_trace(
            &spec.atoms[..n],
            &chain_atoms,
            &style_ctx,
            &mut vertices,
            &mut indices,
        ),
    };

    RibbonMesh {
        vertices,
        indices,
        opaque_index_count,
        atom_impostors: Vec::new(),
        bond_impostors: Vec::new(),
    }
}

fn extract_atoms_from_mesh_impostors(
    impostors: &[AtomImpostorInstance],
    seq: &[Residue],
    seq_len: usize,
) -> Vec<BackboneResidueAtoms> {
    let n = seq.len().min(seq_len);
    if n == 0 || impostors.is_empty() {
        return Vec::new();
    }
    let mut ca_coords = Vec::with_capacity(n);
    let mut cb_overrides = Vec::with_capacity(n);
    let mut idx = 0usize;
    for &res in seq.iter().take(n) {
        let Some(ca_imp) = impostors.get(idx) else {
            break;
        };
        ca_coords.push(ca_imp.center);
        idx += 1;
        if res != Residue::G
            && let Some(cb_imp) = impostors.get(idx)
        {
            cb_overrides.push(Some(cb_imp.center));
            idx += 1;
        } else {
            cb_overrides.push(None);
        }
    }
    let mut atoms = synthesize_backbone_from_ca_trace(&seq[..ca_coords.len()], &ca_coords);
    for (atom, cb_opt) in atoms.iter_mut().zip(cb_overrides) {
        if let Some(cb) = cb_opt {
            atom.cb = cb;
        }
    }
    atoms
}

/// Recolors an existing `RibbonMesh` (`Cartoon`, `Stick`, `Sphere`, or `Surface`) in-place in $O(V)$
/// time while preserving `v.ao_byte`, `VERTEX_FLAG_SURFACE` (`0.86` alpha), and `VertexHeteroatomTag`
/// role-aware CPK accents (`INV-HETEROATOM-PROPERTY-PRESERVE`).
pub fn recolor_ribbon_mesh_in_place(mesh: &mut RibbonMesh, spec: &RibbonMeshSpec<'_>) {
    if mesh.vertices.is_empty() {
        return;
    }
    let n = spec.seq.len().max(spec.atoms.len()).max(1);
    let valid_target = spec
        .target_aligned_ascii
        .filter(|t| !t.is_empty() && t.len() <= spec.seq.len());
    let active_seq = build_active_residue_vec(
        spec.seq,
        valid_target,
        spec.mapped_col_mask,
        spec.col_stats,
        n,
    );
    let fallback_ss: Vec<SecondaryStructure>;
    let ss_slice: &[SecondaryStructure] = if !spec.ss_per_res.is_empty() {
        spec.ss_per_res
    } else if !spec.atoms.is_empty() {
        fallback_ss = classify_ca_secondary_structure(spec.atoms);
        &fallback_ss
    } else {
        &[]
    };

    let precomputed_3d = PrecomputedChain3dColoring::for_spec(spec, &active_seq);
    let style_ctx = RibbonStyleContext::from_spec(spec, &active_seq, ss_slice, &precomputed_3d);
    let is_sap_mode = spec.color_mode == RibbonColorMode::SurfaceAggregationPropensity;

    // Cache key: (model_atom_idx, static_bits, sap_ao_key) -> (final_flags, final_rgba)
    let mut cached: Option<(u16, u8, u8, u8, [f32; 4])> = None;

    for v in &mut mesh.vertices {
        let static_bits = v.flags & VERTEX_STATIC_FLAGS_MASK;
        let sap_ao_key = if is_sap_mode { v.ao_byte } else { 0 };
        if let Some((c_atom, c_stat, c_ao, c_flags, c_rgba)) = cached
            && c_atom == v.model_atom_idx
            && c_stat == static_bits
            && c_ao == sap_ao_key
        {
            v.flags = c_flags;
            v.color_rgba = c_rgba;
            continue;
        }

        let r = usize::from(v.model_atom_idx);
        let is_violated = style_ctx.is_atom_violated(v.model_atom_idx);
        let target_class = style_ctx.classify_target_at(r);
        let dyn_flags = encode_dynamic_vertex_flags(is_violated, target_class);
        let final_flags = dyn_flags | static_bits;
        let hetero_tag = VertexHeteroatomTag::from_flags_byte(static_bits);
        let is_surface = has_surface_flag(static_bits);
        let final_rgba = resolve_styled_vertex_rgba(
            r,
            v.ao_byte,
            hetero_tag,
            is_surface,
            is_violated,
            target_class,
            &style_ctx,
        );
        v.flags = final_flags;
        v.color_rgba = final_rgba;
        cached = Some((
            v.model_atom_idx,
            static_bits,
            sap_ao_key,
            final_flags,
            final_rgba,
        ));
    }
}

/// Legacy positional helper wrapping [`recolor_ribbon_mesh_in_place`].
pub fn recolor_ribbon_mesh_with_target_in_place(
    mesh: &mut RibbonMesh,
    centroid_seq: &[Residue],
    seq_len: usize,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    violated_atoms: &[ModelAtomIdx0],
    target_aligned_ascii: Option<&[u8]>,
) {
    let needs_atoms = mode.requires_3d_context() || mode == RibbonColorMode::SecondaryStructure;
    let fallback_atoms = if needs_atoms {
        extract_atoms_from_mesh_impostors(&mesh.atom_impostors, centroid_seq, seq_len)
    } else {
        Vec::new()
    };
    let mut spec = RibbonMeshSpec::new(centroid_seq, &fallback_atoms, &[]).with_color_mode(mode);
    if let Some(stats) = col_stats {
        spec = spec.with_col_stats(stats);
    }
    if !violated_atoms.is_empty() {
        spec = spec.with_violated_atoms(violated_atoms);
    }
    if let Some(target) = target_aligned_ascii {
        spec = spec.with_target_aligned_ascii(target);
    }
    recolor_ribbon_mesh_in_place(mesh, &spec);
}
