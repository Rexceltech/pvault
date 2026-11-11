//! Pass 1 & Pass 2 of the In-Tree 3D `NeRF` Molecular Renderer (`pvault_3d::ribbon`).
//!
//! - **Pass 1:** Smooth Catmull-Rom 3D Cartoon Ribbon tessellator over `BackboneResidueAtoms`, oriented by
//!   the peptide plane normal `cross(ca - n, o - c)` and modulated by `SecondaryStructure` (`Helix`, `Sheet`,
//!   `Turn`, `Loop`) with zero DSSP recalculation.
//! - **Pass 2:** Ray-Marched Shader Impostor instance generators (`AtomImpostorInstance`, `BondImpostorInstance`)
//!   for backbone/sidechain ball-and-stick and spatial contact capsules.

use crate::hse::{
    HotspotQuadrant, ResidueSpatialHotspot, compute_spatial_conservation_hse_and_sap,
};
use crate::nerf::{
    BOND_ANGLE_CA_C_O, BOND_ANGLE_N_C_CA_CB, BOND_ANGLE_N_CA_C, BOND_LEN_C_O, BOND_LEN_CA_C,
    BOND_LEN_CA_CB, BOND_LEN_N_CA, BackboneResidueAtoms, DIHEDRAL_N_C_CA_CB, NerfBondGeometry,
    cross, dot, nerf_place_atom_with_sincos, normalize, sub,
};
use crate::state3di::extract_3di_sequence;
use crate::wire::WireColumnStat;
use pvault_core::biophysics::{
    KYTE_DOOLITTLE_HYDROPATHY, hydropathy_window_19_at, residue_charge_ph74,
};
use pvault_core::types::{CentroidPos, Residue, SecondaryStructure, State3Di};
use serde::{Deserialize, Serialize};

/// 40-byte interleaved GPU vertex for the 3D Cartoon Ribbon (`#[repr(C)]`, `bytemuck::Pod`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize,
)]
pub struct RibbonVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color_rgba: [f32; 4],
    pub centroid_col: u16,
    pub secondary_structure: u8,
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

/// Vertex flag bit indicating a conserved clade mismatch ($H \le 0.25\text{ bits}$).
pub const VERTEX_FLAG_VIOLATED: u8 = 0x01;
/// Vertex flag bit indicating a deletion gap (`'-'`) in the active target sequence.
pub const VERTEX_FLAG_TARGET_GAP: u8 = 0x02;
/// Vertex flag bit indicating a residue substitution (`target_aa != centroid_aa`) in the active target sequence.
pub const VERTEX_FLAG_TARGET_SUB: u8 = 0x04;

/// Closed 15-variant domain ADT governing 3D Cartoon Ribbon vertex coloring (`INV-RIBBON-COLOR-ADT`).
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
}

/// Cohesive borrowed specification for 3D `RibbonMesh` construction and in-place vertex recoloring.
#[derive(Copy, Clone, Debug)]
pub struct RibbonMeshSpec<'a> {
    pub seq: &'a [Residue],
    pub atoms: &'a [BackboneResidueAtoms],
    pub ss_per_res: &'a [SecondaryStructure],
    pub color_mode: RibbonColorMode,
    pub col_stats: Option<&'a [WireColumnStat]>,
    pub violated_cols: &'a [CentroidPos],
    pub target_aligned_ascii: Option<&'a [u8]>,
    pub plddt_per_res: Option<&'a [f32]>,
    pub b_factor_per_res: Option<&'a [f32]>,
    pub lddt_per_res: Option<&'a [f32]>,
}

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
            color_mode: RibbonColorMode::ConservationEntropy,
            col_stats: None,
            violated_cols: &[],
            target_aligned_ascii: None,
            plddt_per_res: None,
            b_factor_per_res: None,
            lddt_per_res: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_color_mode(mut self, color_mode: RibbonColorMode) -> Self {
        self.color_mode = color_mode;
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
    pub const fn with_violated_cols(mut self, violated_cols: &'a [CentroidPos]) -> Self {
        self.violated_cols = violated_cols;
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
}

/// Reconstructs heavy backbone + $C_\beta$ atoms (`N, Cα, C, O, Cβ`) from a $C_\alpha$-only coordinate trace
/// using a right-handed orthonormal local triad `(e1, e2, e3)` at each $C_\alpha$ (`INV-ORTHONORMAL-CA-RECON-4`).
///
/// Preserves exact Engh & Huber equilibrium bond lengths (`||N - CA|| = 1.458 Å`,
/// `||C - CA|| = 1.525 Å`, `||O - C|| = 1.231 Å`, `||CB - CA|| = 1.521 Å`)
/// and `angle(N-CA-C) = 111.2 deg` regardless of the `CA-CA-CA` bend angle.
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
    let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();
    let (sin_half_ncac, cos_half_ncac) = (0.5 * BOND_ANGLE_N_CA_C).sin_cos();
    let mut atoms = Vec::with_capacity(n_res);

    for i in 0..n_res {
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
            let ref_axis = if e1[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            normalize(cross(e1, ref_axis))
        };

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
        let cb_pos = if res == Residue::G {
            ca
        } else {
            nerf_place_atom_with_sincos(n_pos, c_pos, ca, geom_ca_cb, cb_sin, cb_cos)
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

/// Complete contiguous GPU geometry payload for a 3D molecular scene.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RibbonMesh {
    pub vertices: Vec<RibbonVertex>,
    pub indices: Vec<u32>,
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

/// Maps Shannon entropy $H(c) \in [0.0, 4.322]\text{ bits}$ and clade occupancy $\in [0.0, 1.0]$
/// to a vivid conservation color ramp:
/// - High conservation ($H \to 0$): Deep Magenta / Royal Violet (`[0.88, 0.18, 0.52, 1.0]`)
/// - Moderate conservation ($H \approx 1.8$): Cyan / Teal (`[0.16, 0.74, 0.85, 1.0]`)
/// - Hypervariable ($H \ge 3.2$): Muted Slate (`[0.42, 0.48, 0.58, 1.0]`)
#[inline]
#[must_use]
pub fn conservation_entropy_rgba(shannon_entropy_bits: f32, occupancy: f32) -> [f32; 4] {
    let max_h = 4.321_928_f32;
    let conserved_ratio =
        ((max_h - shannon_entropy_bits) / max_h).clamp(0.0, 1.0) * occupancy.clamp(0.25, 1.0);
    if conserved_ratio >= 0.5 {
        let t = (conserved_ratio - 0.5) * 2.0;
        [
            0.16 + t * (0.92 - 0.16),
            0.74 + t * (0.20 - 0.74),
            0.85 + t * (0.56 - 0.85),
            1.0,
        ]
    } else {
        let t = conserved_ratio * 2.0;
        [
            0.42 + t * (0.16 - 0.42),
            0.48 + t * (0.74 - 0.48),
            0.58 + t * (0.85 - 0.58),
            1.0,
        ]
    }
}

/// Evaluates a 3D Catmull-Rom spline at parameter `t` in `[0, 1]` across control points `p0`, `p1`, `p2`, `p3`.
#[inline]
#[must_use]
pub fn catmull_rom_point(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    t: f32,
) -> [f32; 3] {
    let t2 = t * t;
    let t3 = t2 * t;
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        out[i] = 0.5
            * ((2.0 * p1[i])
                + (-p0[i] + p2[i]) * t
                + (2.0 * p0[i] - 5.0 * p1[i] + 4.0 * p2[i] - p3[i]) * t2
                + (-p0[i] + 3.0 * p1[i] - 3.0 * p2[i] + p3[i]) * t3);
    }
    out
}

const RING_SIDES: usize = 6;
const HEX_COS_SIN: [(f32, f32); RING_SIDES] = [
    (1.0, 0.0),
    (0.5, 0.866_025_4),
    (-0.5, 0.866_025_4),
    (-1.0, 0.0),
    (-0.5, -0.866_025_4),
    (0.5, -0.866_025_4),
];

/// Cross-sectional basis for a 3D cartoon ribbon ring.
#[derive(Copy, Clone, Debug)]
enum RibbonCrossSectionBasis {
    /// Standard non-degenerate frame where `binormal` and `normal` are unit-length and mutually orthogonal.
    Orthonormal {
        binormal: [f32; 3],
        normal: [f32; 3],
    },
    /// Rare degenerate fallback when `tangent` and `normal` are collinear (`cross(tangent, normal) == [0, 0, 0]`).
    DegenerateCollinear { normal: [f32; 3] },
}

impl RibbonCrossSectionBasis {
    #[inline]
    fn from_tangent_and_normal(tangent: [f32; 3], normal: [f32; 3]) -> Self {
        let raw_binormal = cross(tangent, normal);
        let len_sq = dot(raw_binormal, raw_binormal);
        if len_sq > 1e-24 {
            let inv_len = 1.0 / len_sq.sqrt();
            Self::Orthonormal {
                binormal: [
                    raw_binormal[0] * inv_len,
                    raw_binormal[1] * inv_len,
                    raw_binormal[2] * inv_len,
                ],
                normal,
            }
        } else {
            Self::DegenerateCollinear { normal }
        }
    }

    #[inline]
    fn emit_ring_vertices(
        self,
        center: [f32; 3],
        cs: &RibbonRingCrossSection,
        style: &ResolvedResidueStyle,
        vertices: &mut Vec<RibbonVertex>,
    ) {
        let v_ss_u8 = style.secondary_structure.as_u8();
        match self {
            Self::Orthonormal { binormal, normal } => {
                for (&(cos_a, sin_a), &(w_norm, h_norm)) in
                    HEX_COS_SIN.iter().zip(cs.normal_weights.iter())
                {
                    let w_off = cos_a * cs.half_width;
                    let h_off = sin_a * cs.half_thickness;
                    let pos = [
                        center[0] + binormal[0] * w_off + normal[0] * h_off,
                        center[1] + binormal[1] * w_off + normal[1] * h_off,
                        center[2] + binormal[2] * w_off + normal[2] * h_off,
                    ];
                    let norm = [
                        binormal[0] * w_norm + normal[0] * h_norm,
                        binormal[1] * w_norm + normal[1] * h_norm,
                        binormal[2] * w_norm + normal[2] * h_norm,
                    ];
                    vertices.push(RibbonVertex {
                        position: pos,
                        normal: norm,
                        color_rgba: style.ribbon_color_rgba,
                        centroid_col: style.centroid_col,
                        secondary_structure: v_ss_u8,
                        flags: style.flags,
                    });
                }
            }
            Self::DegenerateCollinear { normal } => {
                for &(_cos_a, sin_a) in &HEX_COS_SIN {
                    let h_off = sin_a * cs.half_thickness;
                    let pos = [
                        center[0] + normal[0] * h_off,
                        center[1] + normal[1] * h_off,
                        center[2] + normal[2] * h_off,
                    ];
                    let norm = normalize([
                        normal[0] * (sin_a * cs.half_width),
                        normal[1] * (sin_a * cs.half_width),
                        normal[2] * (sin_a * cs.half_width),
                    ]);
                    vertices.push(RibbonVertex {
                        position: pos,
                        normal: norm,
                        color_rgba: style.ribbon_color_rgba,
                        centroid_col: style.centroid_col,
                        secondary_structure: v_ss_u8,
                        flags: style.flags,
                    });
                }
            }
        }
    }
}

/// Precomputed cross-section geometry and unit-ellipse normal weights (`(w_norm, h_norm)`) for a 6-sided ribbon ring.
///
/// Because `binormal` and `n_interp` form an orthonormal basis in `RibbonCrossSectionBasis::Orthonormal`,
/// $\|\hat{\mathbf{b}} w_{\text{norm}} + \hat{\mathbf{n}} h_{\text{norm}}\|_2 = \sqrt{w_{\text{norm}}^2 + h_{\text{norm}}^2} \equiv 1.0$,
/// eliminating all 6 per-vertex `normalize()` (`sqrt` + 3 divisions) calls per ring.
#[derive(Copy, Clone, Debug)]
struct RibbonRingCrossSection {
    half_width: f32,
    half_thickness: f32,
    normal_weights: [(f32, f32); RING_SIDES],
}

impl RibbonRingCrossSection {
    #[inline]
    fn from_dimensions(half_width: f32, half_thickness: f32) -> Self {
        if (half_width - half_thickness).abs() <= 1e-6 {
            return Self {
                half_width,
                half_thickness,
                normal_weights: HEX_COS_SIN,
            };
        }
        let mut normal_weights = [(0.0f32, 0.0f32); RING_SIDES];
        for (i, &(cos_a, sin_a)) in HEX_COS_SIN.iter().enumerate() {
            let wx = cos_a * half_thickness;
            let hy = sin_a * half_width;
            let inv_len = 1.0 / wx.mul_add(wx, hy * hy).sqrt().max(1e-12);
            normal_weights[i] = (wx * inv_len, hy * inv_len);
        }
        Self {
            half_width,
            half_thickness,
            normal_weights,
        }
    }
}

/// Lazily precomputed 3D spatial coloring context for a chain.
///
/// Only populated when [`RibbonColorMode::requires_3d_context`] is `true` (Modes 4, 5, 10, 12, 13, 14),
/// ensuring zero allocation and zero overhead for default `ConservationEntropy`, `SecondaryStructure`,
/// `TargetSequenceMatch`, and 1D biophysical color modes.
#[derive(Clone, Debug, Default)]
pub struct PrecomputedChain3dColoring {
    states_3di: Option<Vec<State3Di>>,
    spatial_hotspots: Option<Vec<ResidueSpatialHotspot>>,
}

impl PrecomputedChain3dColoring {
    /// Lazily computes 3D coloring signals required by `mode`.
    #[must_use]
    pub fn for_spec(spec: &RibbonMeshSpec<'_>) -> Self {
        if !spec.color_mode.requires_3d_context() || spec.atoms.is_empty() {
            return Self::default();
        }
        match spec.color_mode {
            RibbonColorMode::StructuralState3Di => Self {
                states_3di: Some(extract_3di_sequence(spec.atoms)),
                spatial_hotspots: None,
            },
            RibbonColorMode::LocalSuperpositionLddt
                if spec
                    .lddt_per_res
                    .is_some_and(|s| s.len() >= spec.atoms.len()) =>
            {
                Self::default()
            }
            RibbonColorMode::SurfaceAggregationPropensity
            | RibbonColorMode::LocalSuperpositionLddt
            | RibbonColorMode::ContactEntropy8A
            | RibbonColorMode::HotspotQuadrantHse => {
                let col_entropies: Option<Vec<f32>> = spec
                    .col_stats
                    .map(|stats| stats.iter().map(|s| s.shannon_entropy_bits).collect());
                let res_opt = (!spec.seq.is_empty()).then_some(spec.seq);
                let (hotspots, _summary) = compute_spatial_conservation_hse_and_sap(
                    spec.atoms,
                    res_opt,
                    col_entropies.as_deref(),
                );
                Self {
                    states_3di: None,
                    spatial_hotspots: Some(hotspots),
                }
            }
            _ => Self::default(),
        }
    }

    #[inline]
    #[must_use]
    fn state_3di_code(&self, r: usize) -> Option<usize> {
        self.states_3di
            .as_ref()
            .and_then(|states| states.get(r))
            .map(|s| usize::from(s.as_u8()))
    }

    #[inline]
    #[must_use]
    fn hotspot(&self, r: usize) -> Option<&ResidueSpatialHotspot> {
        self.spatial_hotspots
            .as_ref()
            .and_then(|spots| spots.get(r))
    }
}

/// Shared styling context across all residues in a ribbon mesh.
#[derive(Copy, Clone)]
struct RibbonStyleContext<'a> {
    seq_len: usize,
    mode: RibbonColorMode,
    centroid_seq: &'a [Residue],
    col_stats: Option<&'a [WireColumnStat]>,
    violated_cols: &'a [CentroidPos],
    valid_target: Option<&'a [u8]>,
    precomputed_3d: Option<&'a PrecomputedChain3dColoring>,
    plddt_per_res: Option<&'a [f32]>,
    b_factor_per_res: Option<&'a [f32]>,
    lddt_per_res: Option<&'a [f32]>,
}

/// Pre-resolved piecewise-constant visual attributes for a single residue column.
#[derive(Copy, Clone, Debug)]
struct ResolvedResidueStyle {
    centroid_col: u16,
    secondary_structure: SecondaryStructure,
    is_violated: bool,
    is_target_gap: bool,
    flags: u8,
    ribbon_color_rgba: [f32; 4],
}

impl ResolvedResidueStyle {
    #[inline]
    fn resolve(r: usize, ss: SecondaryStructure, ctx: &RibbonStyleContext<'_>) -> Self {
        let centroid_col = u16::try_from(r).unwrap_or(u16::MAX);
        let is_violated = ctx
            .violated_cols
            .binary_search(&CentroidPos(centroid_col))
            .is_ok();
        let target_class = classify_target_column(ctx.centroid_seq, ctx.valid_target, r);
        let is_target_gap = target_class == TargetColumnClass::Gap;
        let flags = encode_vertex_flags(is_violated, target_class);
        let active_res =
            resolve_active_residue(ctx.centroid_seq, ctx.valid_target, ctx.col_stats, r);
        let ribbon_color_rgba = resolve_residue_color_with_context(
            r,
            ctx.seq_len,
            ss,
            ctx.mode,
            &ResidueColorContext {
                active_res,
                centroid_seq: ctx.centroid_seq,
                col_stats: ctx.col_stats,
                flags: ResidueTargetFlags::from_parts(is_violated, target_class),
                precomputed_3d: ctx.precomputed_3d,
                plddt_per_res: ctx.plddt_per_res,
                b_factor_per_res: ctx.b_factor_per_res,
                lddt_per_res: ctx.lddt_per_res,
            },
        );
        Self {
            centroid_col,
            secondary_structure: ss,
            is_violated,
            is_target_gap,
            flags,
            ribbon_color_rgba,
        }
    }
}

/// Builds a complete 3D `RibbonMesh` (Catmull-Rom cartoon ribbon + Ca/Cb atom & bond impostors)
/// in a single linear pass over `atoms`.
#[must_use]
pub fn build_cartoon_ribbon_mesh(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    ss_per_res: &[SecondaryStructure],
    col_stats: Option<&[WireColumnStat]>,
    violated_cols: &[CentroidPos],
) -> RibbonMesh {
    build_cartoon_ribbon_mesh_with_target(seq, atoms, ss_per_res, col_stats, violated_cols, None)
}

/// Builds a complete 3D `RibbonMesh` with optional target alignment projection (`target_aligned_ascii` of length `seq.len()`).
///
/// Columns where `target_aligned_ascii[col] == b'-'` are attenuated to thin ghost coils (`0.20 Å`) and tagged with
/// [`VERTEX_FLAG_TARGET_GAP`].
#[must_use]
pub fn build_cartoon_ribbon_mesh_with_target(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    ss_per_res: &[SecondaryStructure],
    col_stats: Option<&[WireColumnStat]>,
    violated_cols: &[CentroidPos],
    target_aligned_ascii: Option<&[u8]>,
) -> RibbonMesh {
    let mut spec = RibbonMeshSpec::new(seq, atoms, ss_per_res);
    if let Some(stats) = col_stats {
        spec = spec.with_col_stats(stats);
    }
    if !violated_cols.is_empty() {
        spec = spec.with_violated_cols(violated_cols);
    }
    if let Some(target) = target_aligned_ascii {
        spec = spec.with_target_aligned_ascii(target);
    }
    build_ribbon_mesh(&spec)
}

/// Builds a complete 3D `RibbonMesh` from a [`RibbonMeshSpec`], lazily computing 3D structural signals
/// (`State3Di`, 8 Å / 10 Å `HSE`, 8 Å `SAP`, and 8 Å pooled contact entropy) only when `spec.color_mode`
/// requires 3D context.
#[must_use]
pub fn build_ribbon_mesh(spec: &RibbonMeshSpec<'_>) -> RibbonMesh {
    let seq = spec.seq;
    let atoms = spec.atoms;
    let ss_per_res = spec.ss_per_res;
    let col_stats = spec.col_stats;
    let violated_cols = spec.violated_cols;
    let n = atoms.len().min(seq.len());
    if n < 2 {
        return RibbonMesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            atom_impostors: Vec::new(),
            bond_impostors: Vec::new(),
        };
    }

    let precomputed_3d = PrecomputedChain3dColoring::for_spec(spec);
    let style_ctx = RibbonStyleContext {
        seq_len: n,
        mode: spec.color_mode,
        centroid_seq: seq,
        col_stats,
        violated_cols,
        valid_target: spec.target_aligned_ascii.filter(|t| t.len() == seq.len()),
        precomputed_3d: Some(&precomputed_3d),
        plddt_per_res: spec.plddt_per_res,
        b_factor_per_res: spec.b_factor_per_res,
        lddt_per_res: spec.lddt_per_res,
    };
    let subdivs = 4usize;
    let total_samples = (n - 1) * subdivs + 1;
    let mut vertices = Vec::with_capacity(total_samples * RING_SIDES);

    // Pre-resolve piecewise-constant per-residue styles once for all r in 0..n.
    let residue_styles: Vec<ResolvedResidueStyle> = (0..n)
        .map(|r| {
            let ss = ss_per_res
                .get(r)
                .copied()
                .unwrap_or(SecondaryStructure::Loop);
            ResolvedResidueStyle::resolve(r, ss, &style_ctx)
        })
        .collect();

    let (atom_impostors, bond_impostors) =
        build_impostor_buffers(seq, atoms, &residue_styles, col_stats, n);

    // Precompute peptide-plane Guide Normals with sign-flip continuity so ribbon never twists 180 deg
    let normals = compute_smooth_peptide_normals(atoms);

    // Precompute constant cross-sections for Helix, Sheet, Turn/Loop, and Target-Gap rings.
    let helix_cs = RibbonRingCrossSection::from_dimensions(1.22, 0.30);
    let sheet_cs = RibbonRingCrossSection::from_dimensions(1.42, 0.32);
    let coil_cs = RibbonRingCrossSection::from_dimensions(0.36, 0.36);
    let gap_cs = RibbonRingCrossSection::from_dimensions(0.20, 0.20);

    for r in 0..(n - 1) {
        let p0 = atoms[r.saturating_sub(1)].ca;
        let p1 = atoms[r].ca;
        let p2 = atoms[r + 1].ca;
        let p3 = atoms[(r + 2).min(n - 1)].ca;

        let style_r = residue_styles[r];
        let style_next = residue_styles[r + 1];
        let ss = style_r.secondary_structure;
        let next_ss = style_next.secondary_structure;
        let is_sheet_arrow =
            ss == SecondaryStructure::Sheet && next_ss != SecondaryStructure::Sheet;
        let base_cs = match ss {
            SecondaryStructure::Helix => helix_cs,
            SecondaryStructure::Sheet => sheet_cs,
            SecondaryStructure::Turn | SecondaryStructure::Loop => coil_cs,
        };

        // Hoist chord tangent outside the subdivision loop.
        let tangent = normalize(sub(p2, p1));
        let steps = if r + 2 == n { subdivs + 1 } else { subdivs };
        for s in 0..steps {
            let t = (s as f32) / (subdivs as f32);
            let style = if t < 0.5 { style_r } else { style_next };
            let cs = if style.is_target_gap {
                gap_cs
            } else if is_sheet_arrow {
                let arrow_hw = (base_cs.half_width * 1.55) * (1.0 - t * 0.78);
                RibbonRingCrossSection::from_dimensions(arrow_hw, base_cs.half_thickness)
            } else {
                base_cs
            };

            let center = catmull_rom_point(p0, p1, p2, p3, t);
            let n_interp = normalize(lerp3(normals[r], normals[r + 1], t));
            RibbonCrossSectionBasis::from_tangent_and_normal(tangent, n_interp).emit_ring_vertices(
                center,
                &cs,
                &style,
                &mut vertices,
            );
        }
    }

    let indices = build_ribbon_ring_indices(vertices.len() / RING_SIDES);

    RibbonMesh {
        vertices,
        indices,
        atom_impostors,
        bond_impostors,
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
fn classify_target_column(
    centroid_seq: &[Residue],
    target_aligned_ascii: Option<&[u8]>,
    col_idx: usize,
) -> TargetColumnClass {
    let Some(target) = target_aligned_ascii else {
        return TargetColumnClass::Absent;
    };
    let Some(&tb) = target.get(col_idx) else {
        return TargetColumnClass::Absent;
    };
    if tb == b'-' {
        return TargetColumnClass::Gap;
    }
    let centroid_upper = centroid_seq
        .get(col_idx)
        .map_or(b'X', |r| r.to_ascii_upper());
    let target_upper = tb.to_ascii_uppercase();
    if target_upper == centroid_upper {
        TargetColumnClass::Match
    } else {
        TargetColumnClass::Substitution
    }
}

#[inline]
const fn encode_vertex_flags(is_violated: bool, target_class: TargetColumnClass) -> u8 {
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

fn build_ribbon_ring_indices(ring_count: usize) -> Vec<u32> {
    let sides_u32 = 6u32;
    let mut indices = Vec::with_capacity(ring_count.saturating_sub(1) * RING_SIDES * 6);
    for i in 0..ring_count.saturating_sub(1) {
        let base = u32::try_from(i * RING_SIDES).unwrap_or(0);
        let next = u32::try_from((i + 1) * RING_SIDES).unwrap_or(0);
        for k in 0..sides_u32 {
            let k_next = (k + 1) % sides_u32;
            indices.extend_from_slice(&[
                base + k,
                next + k,
                next + k_next,
                base + k,
                next + k_next,
                base + k_next,
            ]);
        }
    }
    indices
}

fn build_impostor_buffers(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    residue_styles: &[ResolvedResidueStyle],
    col_stats: Option<&[WireColumnStat]>,
    n: usize,
) -> (Vec<AtomImpostorInstance>, Vec<BondImpostorInstance>) {
    let mut atom_impostors = Vec::with_capacity(n * 2);
    let mut bond_impostors = Vec::with_capacity(n * 2);
    for (r, style) in residue_styles.iter().enumerate().take(n) {
        let is_violated = style.is_violated;
        let base_color =
            resolve_residue_color(r, style.secondary_structure, col_stats, is_violated);

        atom_impostors.push(AtomImpostorInstance {
            center: atoms[r].ca,
            radius: if is_violated { 0.85 } else { 0.52 },
            color_rgba: base_color,
        });
        if seq[r] != Residue::G {
            atom_impostors.push(AtomImpostorInstance {
                center: atoms[r].cb,
                radius: 0.44,
                color_rgba: base_color,
            });
            bond_impostors.push(BondImpostorInstance {
                start: atoms[r].ca,
                radius: 0.22,
                end: atoms[r].cb,
                flags: u32::from(is_violated),
                color_rgba: base_color,
            });
        }
        if r + 1 < n {
            bond_impostors.push(BondImpostorInstance {
                start: atoms[r].ca,
                radius: 0.28,
                end: atoms[r + 1].ca,
                flags: 0,
                color_rgba: base_color,
            });
        }
    }
    (atom_impostors, bond_impostors)
}

fn compute_smooth_peptide_normals(atoms: &[BackboneResidueAtoms]) -> Vec<[f32; 3]> {
    let mut normals = Vec::with_capacity(atoms.len());
    let mut prev = [0.0f32, 1.0, 0.0];
    for a in atoms {
        let v1 = sub(a.c, a.ca);
        let v2 = sub(a.o, a.c);
        let mut n = normalize(cross(v1, v2));
        if n[0] * prev[0] + n[1] * prev[1] + n[2] * prev[2] < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        prev = n;
        normals.push(n);
    }
    normals
}

/// Reconstructs `BackboneResidueAtoms` from `mesh.atom_impostors` when an explicit `atoms` slice
/// is not supplied to legacy `recolor_ribbon_mesh_with_target_in_place`.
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

/// Recolors an existing `RibbonMesh` in-place using a [`RibbonMeshSpec`], sharing the exact same
/// lazy 3D precomputation (`State3Di`, `HSE`, `SAP`, 8 Å pooled contact entropy) as [`build_ribbon_mesh`].
pub fn recolor_ribbon_mesh_in_place(mesh: &mut RibbonMesh, spec: &RibbonMeshSpec<'_>) {
    let seq_len = spec.seq.len().max(spec.atoms.len()).max(1);
    let precomputed_3d = PrecomputedChain3dColoring::for_spec(spec);
    let style_ctx = RibbonStyleContext {
        seq_len,
        mode: spec.color_mode,
        centroid_seq: spec.seq,
        col_stats: spec.col_stats,
        violated_cols: spec.violated_cols,
        valid_target: spec
            .target_aligned_ascii
            .filter(|t| t.len() == spec.seq.len()),
        precomputed_3d: Some(&precomputed_3d),
        plddt_per_res: spec.plddt_per_res,
        b_factor_per_res: spec.b_factor_per_res,
        lddt_per_res: spec.lddt_per_res,
    };
    let mut cached: Option<(u16, u8, u8, [f32; 4])> = None;

    for v in &mut mesh.vertices {
        let ss_u2 = v.secondary_structure & 0x03;
        if let Some((c_col, c_ss, c_flags, c_rgba)) = cached
            && c_col == v.centroid_col
            && c_ss == ss_u2
        {
            v.flags = c_flags;
            v.color_rgba = c_rgba;
            continue;
        }

        let r = v.centroid_col as usize;
        let ss = SecondaryStructure::from_u2(ss_u2);
        let style = ResolvedResidueStyle::resolve(r, ss, &style_ctx);
        v.flags = style.flags;
        v.color_rgba = style.ribbon_color_rgba;
        cached = Some((v.centroid_col, ss_u2, style.flags, style.ribbon_color_rgba));
    }
}

/// Updates `color_rgba` and target-aware `flags` (`VERTEX_FLAG_VIOLATED`, `VERTEX_FLAG_TARGET_GAP`,
/// `VERTEX_FLAG_TARGET_SUB`) across an existing `RibbonMesh` in a single $O(V)$ linear pass.
///
/// Exploits piecewise-constant 24-vertex residue runs by caching the last resolved
/// `(centroid_col, secondary_structure)` style across consecutive vertices.
pub fn recolor_ribbon_mesh_with_target_in_place(
    mesh: &mut RibbonMesh,
    centroid_seq: &[Residue],
    seq_len: usize,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    violated_cols: &[CentroidPos],
    target_aligned_ascii: Option<&[u8]>,
) {
    let fallback_atoms = if mode.requires_3d_context() {
        extract_atoms_from_mesh_impostors(&mesh.atom_impostors, centroid_seq, seq_len)
    } else {
        Vec::new()
    };
    let mut spec = RibbonMeshSpec::new(centroid_seq, &fallback_atoms, &[]).with_color_mode(mode);
    if let Some(stats) = col_stats {
        spec = spec.with_col_stats(stats);
    }
    if !violated_cols.is_empty() {
        spec = spec.with_violated_cols(violated_cols);
    }
    if let Some(target) = target_aligned_ascii {
        spec = spec.with_target_aligned_ascii(target);
    }
    recolor_ribbon_mesh_in_place(mesh, &spec);
}

#[inline]
fn resolve_residue_color(
    r: usize,
    ss: SecondaryStructure,
    col_stats: Option<&[WireColumnStat]>,
    is_violated: bool,
) -> [f32; 4] {
    let n = col_stats.map_or(r + 1, <[WireColumnStat]>::len).max(1);
    resolve_residue_color_with_mode(
        r,
        n,
        ss,
        RibbonColorMode::ConservationEntropy,
        col_stats,
        is_violated,
    )
}

#[inline]
fn resolve_active_residue(
    centroid_seq: &[Residue],
    target_aligned_ascii: Option<&[u8]>,
    col_stats: Option<&[WireColumnStat]>,
    col_idx: usize,
) -> Residue {
    if let Some(target) = target_aligned_ascii
        && let Some(&tb) = target.get(col_idx)
        && tb != b'-'
        && tb != b'.'
        && let Some(r) = Residue::from_ascii(tb)
    {
        return r;
    }
    if let Some(&r) = centroid_seq.get(col_idx) {
        return r;
    }
    if let Some(stats) = col_stats
        && let Some(stat) = stats.get(col_idx)
    {
        return stat.dominant_residue;
    }
    Residue::A
}

/// Packed 1-byte bitfield encoding per-residue target comparison and SDP violation flags.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ResidueTargetFlags(u8);

impl ResidueTargetFlags {
    pub const NONE: Self = Self(0);
    const VIOLATED: u8 = 1 << 0;
    const TARGET_GAP: u8 = 1 << 1;
    const TARGET_SUB: u8 = 1 << 2;
    const HAS_TARGET: u8 = 1 << 3;

    #[inline]
    #[must_use]
    pub const fn from_parts(is_violated: bool, target_class: TargetColumnClass) -> Self {
        let mut bits = if is_violated { Self::VIOLATED } else { 0 };
        match target_class {
            TargetColumnClass::Absent => {}
            TargetColumnClass::Match => bits |= Self::HAS_TARGET,
            TargetColumnClass::Substitution => bits |= Self::HAS_TARGET | Self::TARGET_SUB,
            TargetColumnClass::Gap => bits |= Self::HAS_TARGET | Self::TARGET_GAP,
        }
        Self(bits)
    }

    #[inline]
    #[must_use]
    pub const fn from_violated(is_violated: bool) -> Self {
        Self::from_parts(is_violated, TargetColumnClass::Absent)
    }

    #[inline]
    #[must_use]
    pub const fn is_violated(self) -> bool {
        (self.0 & Self::VIOLATED) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_target_gap(self) -> bool {
        (self.0 & Self::TARGET_GAP) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_target_sub(self) -> bool {
        (self.0 & Self::TARGET_SUB) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_target(self) -> bool {
        (self.0 & Self::HAS_TARGET) != 0
    }
}

#[derive(Copy, Clone)]
struct ResidueColorContext<'a> {
    active_res: Residue,
    centroid_seq: &'a [Residue],
    col_stats: Option<&'a [WireColumnStat]>,
    flags: ResidueTargetFlags,
    precomputed_3d: Option<&'a PrecomputedChain3dColoring>,
    plddt_per_res: Option<&'a [f32]>,
    b_factor_per_res: Option<&'a [f32]>,
    lddt_per_res: Option<&'a [f32]>,
}

#[inline]
#[must_use]
pub fn resolve_residue_color_with_mode(
    r: usize,
    seq_len: usize,
    ss: SecondaryStructure,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    is_violated: bool,
) -> [f32; 4] {
    resolve_residue_color_with_target(
        r,
        seq_len,
        ss,
        mode,
        col_stats,
        ResidueTargetFlags::from_violated(is_violated),
    )
}

#[inline]
#[must_use]
pub fn resolve_residue_color_with_target(
    r: usize,
    seq_len: usize,
    ss: SecondaryStructure,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    flags: ResidueTargetFlags,
) -> [f32; 4] {
    let active_res = resolve_active_residue(&[], None, col_stats, r);
    resolve_residue_color_with_context(
        r,
        seq_len,
        ss,
        mode,
        &ResidueColorContext {
            active_res,
            centroid_seq: &[],
            col_stats,
            flags,
            precomputed_3d: None,
            plddt_per_res: None,
            b_factor_per_res: None,
            lddt_per_res: None,
        },
    )
}

#[inline]
fn resolve_residue_color_with_context(
    r: usize,
    seq_len: usize,
    ss: SecondaryStructure,
    mode: RibbonColorMode,
    ctx: &ResidueColorContext<'_>,
) -> [f32; 4] {
    if ctx.flags.is_violated() {
        return [1.0, 0.22, 0.18, 1.0];
    }
    if mode == RibbonColorMode::TargetSequenceMatch {
        if !ctx.flags.has_target() {
            return UNANNOTATED_QUALITY_RGBA;
        }
        if ctx.flags.is_target_gap() {
            return [0.32, 0.38, 0.48, 1.0];
        }
        if ctx.flags.is_target_sub() {
            return [0.96, 0.68, 0.16, 1.0];
        }
        return [0.12, 0.76, 0.70, 1.0];
    }
    let active_res = ctx.active_res;
    let centroid_seq = ctx.centroid_seq;
    let col_stats = ctx.col_stats;
    let is_target_gap = ctx.flags.is_target_gap();
    let res_idx = active_res.as_usize();
    let kd = if res_idx < 20 {
        KYTE_DOOLITTLE_HYDROPATHY[res_idx]
    } else {
        0.0
    };
    let base = match mode {
        RibbonColorMode::ConservationEntropy => {
            if let Some(stats) = col_stats
                && let Some(stat) = stats.get(r)
            {
                conservation_entropy_rgba(stat.shannon_entropy_bits, stat.occupancy)
            } else {
                UNANNOTATED_QUALITY_RGBA
            }
        }
        RibbonColorMode::SecondaryStructure => secondary_structure_rgba(ss),
        RibbonColorMode::RainbowNToC => rainbow_n_to_c_rgba(r, seq_len),
        RibbonColorMode::TargetSequenceMatch => UNANNOTATED_QUALITY_RGBA,
        RibbonColorMode::AiConfidencePlddt => resolve_plddt_color(r, ctx),
        RibbonColorMode::StructuralState3Di => {
            if let Some(code) = ctx.precomputed_3d.and_then(|p| p.state_3di_code(r)) {
                state_3di_rgba(code)
            } else {
                UNANNOTATED_QUALITY_RGBA
            }
        }
        RibbonColorMode::HydrophobicityKd => hydrophobicity_kd_rgba(kd),
        RibbonColorMode::ShapelyAminoAcid => shapely_residue_rgba(active_res),
        RibbonColorMode::HydropathyWindow19 => {
            let kd19 = if centroid_seq.is_empty() {
                kd
            } else {
                hydropathy_window_19_at(centroid_seq, r)
            };
            hydropathy_window_19_rgba(kd19)
        }
        RibbonColorMode::ElectrostaticChargePh74 => {
            let q = residue_charge_ph74(active_res, r == 0, r + 1 == seq_len.max(1));
            electrostatic_charge_rgba(q)
        }
        RibbonColorMode::SurfaceAggregationPropensity => {
            let sap = ctx
                .precomputed_3d
                .and_then(|p| p.hotspot(r))
                .map_or(kd * 0.5, |spot| spot.sap_8a);
            surface_sap_rgba(sap)
        }
        RibbonColorMode::MutationalSensitivityDms => {
            if let Some(stats) = col_stats
                && let Some(stat) = stats.get(r)
            {
                let h = stat.shannon_entropy_bits.clamp(0.0, 4.321_928);
                let delta_e_proxy = -((4.321_928 - h) * 1.4) * stat.occupancy.clamp(0.0, 1.0);
                dms_sensitivity_rgba(delta_e_proxy)
            } else {
                UNANNOTATED_QUALITY_RGBA
            }
        }
        RibbonColorMode::LocalSuperpositionLddt => resolve_lddt_color(r, ctx),
        RibbonColorMode::ContactEntropy8A => resolve_contact_entropy_8a_color(r, ctx),
        RibbonColorMode::HotspotQuadrantHse => resolve_hotspot_quadrant_hse_color(r, kd, ctx),
    };
    if is_target_gap {
        [
            base[0] * 0.42 + 0.32 * 0.58,
            base[1] * 0.42 + 0.38 * 0.58,
            base[2] * 0.42 + 0.48 * 0.58,
            1.0,
        ]
    } else {
        base
    }
}

/// Neutral unannotated slate-gray RGBA (`#94a3b8`) emitted when 3D coordinate quality is absent
/// (e.g. Solution NMR ensembles, coordinate-only `.pdb` uploads, or zero-occupancy `0.00` residues
/// on partially unrefined X-ray chains).
pub const UNANNOTATED_QUALITY_RGBA: [f32; 4] = [0.580, 0.639, 0.722, 1.0];

#[inline]
fn resolve_plddt_color(r: usize, ctx: &ResidueColorContext<'_>) -> [f32; 4] {
    if let Some(val) = ctx.plddt_per_res.and_then(|s| s.get(r)).copied() {
        if val.is_finite() && (0.0..=100.0).contains(&val) {
            return plddt_rgba(val);
        }
        return UNANNOTATED_QUALITY_RGBA;
    }
    if let Some(b_val) = ctx.b_factor_per_res.and_then(|s| s.get(r)).copied() {
        return b_factor_rgba(b_val);
    }
    UNANNOTATED_QUALITY_RGBA
}

#[inline]
fn resolve_lddt_color(r: usize, ctx: &ResidueColorContext<'_>) -> [f32; 4] {
    if let Some(val) = ctx.lddt_per_res.and_then(|s| s.get(r)).copied() {
        return lddt_rgba(val);
    }
    UNANNOTATED_QUALITY_RGBA
}

#[inline]
fn resolve_contact_entropy_8a_color(r: usize, ctx: &ResidueColorContext<'_>) -> [f32; 4] {
    if let Some(spot) = ctx.precomputed_3d.and_then(|p| p.hotspot(r)) {
        return contact_entropy_8a_rgba(spot.contact_entropy_8a);
    }
    if let Some(stats) = ctx.col_stats
        && let Some(stat) = stats.get(r)
    {
        contact_entropy_8a_rgba(stat.shannon_entropy_bits)
    } else {
        UNANNOTATED_QUALITY_RGBA
    }
}

#[inline]
fn resolve_hotspot_quadrant_hse_color(
    r: usize,
    kd: f32,
    ctx: &ResidueColorContext<'_>,
) -> [f32; 4] {
    if let Some(spot) = ctx.precomputed_3d.and_then(|p| p.hotspot(r)) {
        let quad = HotspotQuadrant::classify_pooled(
            spot.contact_entropy_8a,
            spot.shannon_entropy_bits,
            spot.coord_8a,
            spot.hse_up,
        );
        return hotspot_quadrant_rgba(quad);
    }
    if let Some(stats) = ctx.col_stats
        && let Some(stat) = stats.get(r)
    {
        let hse_proxy = if kd >= 0.8 { 14 } else { 6 };
        let quad = HotspotQuadrant::classify(stat.shannon_entropy_bits, hse_proxy);
        hotspot_quadrant_rgba(quad)
    } else {
        UNANNOTATED_QUALITY_RGBA
    }
}

/// Maps `AlphaFold` / `ESMFold` per-residue pLDDT (`[0.0, 100.0]`) to the canonical 4-band confidence palette:
/// - `< 50`: Very low (`#ff7d45` orange)
/// - `[50, 70)`: Low (`#ffdb13` yellow)
/// - `[70, 90)`: Confident (`#65cbf3` sky blue)
/// - `>= 90`: Very high (`#0053d6` royal blue)
#[inline]
#[must_use]
pub fn plddt_rgba(plddt: f32) -> [f32; 4] {
    if !plddt.is_finite() {
        return UNANNOTATED_QUALITY_RGBA;
    }
    let score = plddt.clamp(0.0, 100.0);
    if score >= 90.0 {
        [0.0, 0.325, 0.839, 1.0]
    } else if score >= 70.0 {
        [0.396, 0.796, 0.953, 1.0]
    } else if score >= 50.0 {
        [1.0, 0.859, 0.075, 1.0]
    } else {
        [1.0, 0.490, 0.271, 1.0]
    }
}

/// Maps crystallographic / cryo-EM isotropic $B$-factors ($B = 8\pi^2 \langle u^2 \rangle$ in $\text{\AA}^2$)
/// to a continuous 4-segment thermal mobility ramp (lower $B$ = rigid blue, higher $B$ = mobile crimson):
/// - `<= 0.0` or non-finite: [`UNANNOTATED_QUALITY_RGBA`] (`#94a3b8` neutral slate-gray, never coloring
///   unrefined/zero-occupancy `0.00` coordinates as rigid blue!)
/// - `(0.0, 15.0]`: Rigid royal blue (`#0053d6`) $\to$ sky cyan (`#06b6d4`)
/// - `(15.0, 30.0]`: Sky cyan (`#06b6d4`) $\to$ ordered teal (`#10b981`)
/// - `(30.0, 50.0]`: Ordered teal (`#10b981`) $\to$ mobile loop amber (`#f59e0b`)
/// - `(50.0, 80.0+]`: Mobile loop amber (`#f59e0b`) $\to$ disordered crimson-orange (`#ef4444`)
#[inline]
#[must_use]
pub fn b_factor_rgba(b_ang_sq: f32) -> [f32; 4] {
    if !b_ang_sq.is_finite() || b_ang_sq <= 0.0 {
        return UNANNOTATED_QUALITY_RGBA;
    }
    if b_ang_sq < 15.0 {
        let t = (b_ang_sq / 15.0).clamp(0.0, 1.0);
        [
            0.0 + (0.024 - 0.0) * t,
            0.325 + (0.714 - 0.325) * t,
            0.839 + (0.831 - 0.839) * t,
            1.0,
        ]
    } else if b_ang_sq < 30.0 {
        let t = ((b_ang_sq - 15.0) / 15.0).clamp(0.0, 1.0);
        [
            0.024 + (0.063 - 0.024) * t,
            0.714 + (0.725 - 0.714) * t,
            0.831 + (0.506 - 0.831) * t,
            1.0,
        ]
    } else if b_ang_sq < 50.0 {
        let t = ((b_ang_sq - 30.0) / 20.0).clamp(0.0, 1.0);
        [
            0.063 + (0.961 - 0.063) * t,
            0.725 + (0.620 - 0.725) * t,
            0.506 + (0.043 - 0.506) * t,
            1.0,
        ]
    } else if b_ang_sq < 80.0 {
        let t = ((b_ang_sq - 50.0) / 30.0).clamp(0.0, 1.0);
        [
            0.961 + (0.937 - 0.961) * t,
            0.620 + (0.267 - 0.620) * t,
            0.043 + (0.267 - 0.043) * t,
            1.0,
        ]
    } else {
        [0.937, 0.267, 0.267, 1.0]
    }
}

/// Maps per-residue local distance difference test (`lDDT` in `[0.0, 1.0]`) to a continuous
/// diverged-to-conserved structural agreement ramp.
#[inline]
#[must_use]
pub fn lddt_rgba(lddt: f32) -> [f32; 4] {
    let score = if lddt.is_finite() {
        lddt.clamp(0.0, 1.0)
    } else {
        0.5
    };
    if score < 0.5 {
        let t = (score / 0.5).clamp(0.0, 1.0);
        [
            0.937 + (0.980 - 0.937) * t,
            0.267 + (0.800 - 0.267) * t,
            0.267 + (0.082 - 0.267) * t,
            1.0,
        ]
    } else {
        let t = ((score - 0.5) / 0.5).clamp(0.0, 1.0);
        [
            0.980 + (0.145 - 0.980) * t,
            0.800 + (0.451 - 0.800) * t,
            0.082 + (0.965 - 0.082) * t,
            1.0,
        ]
    }
}

/// Maps $8.0\text{ \AA}$ contact-averaged Shannon entropy $\bar{H}_{8\text{\AA}} \in [0.35, 2.35]\text{ bits}$
/// to a 5-stop high-contrast color ramp (`INV-CONTACT-ENTROPY-WELL-DEFINED`):
/// - $\le 0.45\text{ bits}$: Deep conserved magenta-rose (`#e11d48`)
/// - $0.85\text{ bits}$: Vivid violet (`#7c3aed`)
/// - $1.30\text{ bits}$: Cyan-teal (`#06b6d4`)
/// - $1.80\text{ bits}$: Slate-blue (`#64748b`)
/// - $\ge 2.30\text{ bits}$: Muted hypervariable slate (`#475569`)
#[inline]
#[must_use]
pub fn contact_entropy_8a_rgba(h_8a: f32) -> [f32; 4] {
    let h = if h_8a.is_finite() { h_8a } else { 2.30 };
    if h <= 0.45 {
        [0.882, 0.114, 0.282, 1.0]
    } else if h <= 0.85 {
        let t = ((h - 0.45) / 0.40).clamp(0.0, 1.0);
        [
            0.882 + (0.486 - 0.882) * t,
            0.114 + (0.227 - 0.114) * t,
            0.282 + (0.929 - 0.282) * t,
            1.0,
        ]
    } else if h <= 1.30 {
        let t = ((h - 0.85) / 0.45).clamp(0.0, 1.0);
        [
            0.486 + (0.024 - 0.486) * t,
            0.227 + (0.714 - 0.227) * t,
            0.929 + (0.831 - 0.929) * t,
            1.0,
        ]
    } else if h <= 1.80 {
        let t = ((h - 1.30) / 0.50).clamp(0.0, 1.0);
        [
            0.024 + (0.392 - 0.024) * t,
            0.714 + (0.455 - 0.714) * t,
            0.831 + (0.545 - 0.831) * t,
            1.0,
        ]
    } else {
        let t = ((h - 1.80) / 0.50).clamp(0.0, 1.0);
        [
            0.392 + (0.278 - 0.392) * t,
            0.455 + (0.333 - 0.455) * t,
            0.545 + (0.412 - 0.545) * t,
            1.0,
        ]
    }
}

/// Maps a 4-quadrant `HotspotQuadrant` (`HSE × H`) classification to its discrete RGBA color (`Mode 14`).
#[inline]
#[must_use]
pub const fn hotspot_quadrant_rgba(quadrant: HotspotQuadrant) -> [f32; 4] {
    quadrant.rgba()
}

/// Maps Kyte-Doolittle hydropathy (`[-4.5, +4.5]`) to RGBA:
/// hydrophilic blue (`#3498db`) at `-4.5` -> neutral white (`#f8fafc`) at `0.0` -> hydrophobic crimson (`#e74c3c`) at `+4.5`.
#[inline]
#[must_use]
pub fn hydrophobicity_kd_rgba(kd: f32) -> [f32; 4] {
    let norm = (kd / 4.5).clamp(-1.0, 1.0);
    if norm < 0.0 {
        let t = 1.0 + norm;
        [
            0.204 + (0.973 - 0.204) * t,
            0.596 + (0.980 - 0.596) * t,
            0.859 + (0.988 - 0.859) * t,
            1.0,
        ]
    } else {
        let t = norm;
        [
            0.973 + (0.906 - 0.973) * t,
            0.980 + (0.298 - 0.980) * t,
            0.988 + (0.235 - 0.988) * t,
            1.0,
        ]
    }
}

/// Maps 19-residue sliding-window Kyte-Doolittle hydropathy (`[-1.6, +1.6]`) to high-contrast RGBA:
/// soluble hydrophilic deep blue (`#1e5dec`) at `<= -1.4` -> sky cyan (`#38a8f5`) at `-0.5` ->
/// amphipathic slate-teal (`#8cb8d1`) at `0.0` -> hydrophobic core amber (`#f59e0b`) at `+0.6` ->
/// transmembrane helix crimson-orange (`#e83625`) at `>= +1.6`.
#[inline]
#[must_use]
pub fn hydropathy_window_19_rgba(kd19: f32) -> [f32; 4] {
    if kd19 <= -0.5 {
        let t = ((kd19 + 1.4) / 0.9).clamp(0.0, 1.0);
        [
            0.118 + (0.220 - 0.118) * t,
            0.365 + (0.659 - 0.365) * t,
            0.925 + (0.961 - 0.925) * t,
            1.0,
        ]
    } else if kd19 < 0.0 {
        let t = ((kd19 + 0.5) / 0.5).clamp(0.0, 1.0);
        [
            0.220 + (0.549 - 0.220) * t,
            0.659 + (0.722 - 0.659) * t,
            0.961 + (0.820 - 0.961) * t,
            1.0,
        ]
    } else if kd19 < 0.6 {
        let t = (kd19 / 0.6).clamp(0.0, 1.0);
        [
            0.549 + (0.961 - 0.549) * t,
            0.722 + (0.620 - 0.722) * t,
            0.820 + (0.043 - 0.820) * t,
            1.0,
        ]
    } else {
        let t = ((kd19 - 0.6) / 1.0).clamp(0.0, 1.0);
        [
            0.961 + (0.910 - 0.961) * t,
            0.620 + (0.212 - 0.620) * t,
            0.043 + (0.145 - 0.043) * t,
            1.0,
        ]
    }
}

/// Maps Henderson-Hasselbalch partial charge at pH 7.4 (`[-1.0, +1.0]`) to Poisson-Boltzmann RGBA:
/// acidic red (`#ef4444`) at `-1.0` -> neutral white (`#f8fafc`) at `0.0` -> basic blue (`#2563eb`) at `+1.0`.
#[inline]
#[must_use]
pub fn electrostatic_charge_rgba(charge: f32) -> [f32; 4] {
    let norm = charge.clamp(-1.0, 1.0);
    if norm < 0.0 {
        let t = 1.0 + norm;
        [
            0.937 + (0.973 - 0.937) * t,
            0.267 + (0.980 - 0.267) * t,
            0.267 + (0.988 - 0.267) * t,
            1.0,
        ]
    } else {
        let t = norm;
        [
            0.973 + (0.145 - 0.973) * t,
            0.980 + (0.388 - 0.980) * t,
            0.988 + (0.922 - 0.988) * t,
            1.0,
        ]
    }
}

/// Maps 3D Spatial Aggregation Propensity (`SAP = exposure * KD` in `[-2.5, +2.5]`) to RGBA:
/// exposed hydrophilic sky-blue (`#0ea5e9`) -> buried/neutral slate-white (`#f8fafc`) -> exposed hydrophobic amber-red (`#ea580c`).
#[inline]
#[must_use]
pub fn surface_sap_rgba(sap: f32) -> [f32; 4] {
    let norm = (sap / 2.5).clamp(-1.0, 1.0);
    if norm < 0.0 {
        let t = 1.0 + norm;
        [
            0.055 + (0.973 - 0.055) * t,
            0.647 + (0.980 - 0.647) * t,
            0.914 + (0.988 - 0.914) * t,
            1.0,
        ]
    } else {
        let t = norm;
        [
            0.973 + (0.918 - 0.973) * t,
            0.980 + (0.345 - 0.980) * t,
            0.988 + (0.047 - 0.988) * t,
            1.0,
        ]
    }
}

/// Maps mutational log-odds sensitivity (`ΔE` in `[-6.0, +1.0]`) to RGBA:
/// deleterious/intolerant crimson (`#e11d48`) at `<= -4.5` -> neutral white (`#f8fafc`) at `0.0` -> tolerant teal (`#14b8a6`) at `>= +0.5`.
#[inline]
#[must_use]
pub fn dms_sensitivity_rgba(delta_e: f32) -> [f32; 4] {
    if delta_e < 0.0 {
        let t = (-delta_e / 4.5).clamp(0.0, 1.0);
        [
            0.973 + (0.882 - 0.973) * t,
            0.980 + (0.114 - 0.980) * t,
            0.988 + (0.282 - 0.988) * t,
            1.0,
        ]
    } else {
        let t = (delta_e / 1.5).clamp(0.0, 1.0);
        [
            0.973 + (0.078 - 0.973) * t,
            0.980 + (0.722 - 0.980) * t,
            0.988 + (0.651 - 0.988) * t,
            1.0,
        ]
    }
}

#[inline]
const fn shapely_residue_rgba(res: Residue) -> [f32; 4] {
    match res {
        Residue::D | Residue::E => [0.902, 0.039, 0.039, 1.0],
        Residue::C | Residue::M => [0.902, 0.902, 0.0, 1.0],
        Residue::K | Residue::R => [0.078, 0.353, 1.0, 1.0],
        Residue::S | Residue::T => [0.980, 0.588, 0.0, 1.0],
        Residue::F | Residue::Y => [0.196, 0.196, 0.667, 1.0],
        Residue::N | Residue::Q => [0.0, 0.863, 0.863, 1.0],
        Residue::G => [0.922, 0.922, 0.922, 1.0],
        Residue::L | Residue::V | Residue::I => [0.059, 0.510, 0.059, 1.0],
        Residue::A => [0.784, 0.784, 0.784, 1.0],
        Residue::W => [0.706, 0.353, 0.706, 1.0],
        Residue::H => [0.510, 0.510, 0.824, 1.0],
        Residue::P => [0.863, 0.588, 0.510, 1.0],
        _ => [0.650, 0.720, 0.820, 1.0],
    }
}

#[inline]
fn state_3di_rgba(code: usize) -> [f32; 4] {
    let hue = ((code % 20) * 18) as f32;
    let sector = hue / 60.0;
    let chroma = 0.76_f32;
    let mid = chroma * (1.0 - ((sector % 2.0) - 1.0).abs());
    let (red, green, blue) = if sector < 1.0 {
        (chroma, mid, 0.0)
    } else if sector < 2.0 {
        (mid, chroma, 0.0)
    } else if sector < 3.0 {
        (0.0, chroma, mid)
    } else if sector < 4.0 {
        (0.0, mid, chroma)
    } else if sector < 5.0 {
        (mid, 0.0, chroma)
    } else {
        (chroma, 0.0, mid)
    };
    [red + 0.2, green + 0.2, blue + 0.2, 1.0]
}

#[inline]
const fn secondary_structure_rgba(ss: SecondaryStructure) -> [f32; 4] {
    match ss {
        SecondaryStructure::Helix => [0.90, 0.28, 0.55, 1.0],
        SecondaryStructure::Sheet => [0.95, 0.78, 0.20, 1.0],
        SecondaryStructure::Turn => [0.25, 0.78, 0.65, 1.0],
        SecondaryStructure::Loop => [0.62, 0.68, 0.76, 1.0],
    }
}

#[inline]
fn rainbow_n_to_c_rgba(r: usize, seq_len: usize) -> [f32; 4] {
    let denom = seq_len.saturating_sub(1).max(1) as f32;
    let t = (r as f32 / denom).clamp(0.0, 1.0);
    if t < 0.25 {
        let u = t * 4.0;
        [0.18, 0.35 + u * 0.55, 0.95, 1.0]
    } else if t < 0.50 {
        let u = (t - 0.25) * 4.0;
        [0.18 + u * 0.20, 0.90, 0.95 - u * 0.65, 1.0]
    } else if t < 0.75 {
        let u = (t - 0.50) * 4.0;
        [0.38 + u * 0.58, 0.90 - u * 0.12, 0.30 - u * 0.15, 1.0]
    } else {
        let u = (t - 0.75) * 4.0;
        [0.96, 0.78 - u * 0.54, 0.15 + u * 0.10, 1.0]
    }
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_helix_ca_trace(n: usize) -> Vec<[f32; 3]> {
        (0..n)
            .map(|i| {
                let theta = (i as f32) * 1.745_329_3;
                [2.3 * theta.cos(), 2.3 * theta.sin(), (i as f32) * 1.5]
            })
            .collect()
    }

    fn make_sheet_ca_trace(n: usize) -> Vec<[f32; 3]> {
        (0..n)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                [(i as f32) * 3.3, 0.7 * sign, 0.0]
            })
            .collect()
    }

    #[test]
    fn synthesize_backbone_preserves_engh_huber_bond_lengths_and_angle() {
        let seq = [
            Residue::M,
            Residue::K,
            Residue::G,
            Residue::W,
            Residue::P,
            Residue::E,
            Residue::R,
            Residue::V,
        ];
        // Include sharp bend, helical turn, and nearly collinear step.
        let ca = [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [3.8, 3.8, 0.0],
            [3.8, 3.8, 3.8],
            [7.59, 3.81, 3.8],
            [11.38, 3.82, 3.8],
            [13.0, 7.1, 2.9],
            [16.5, 6.2, 1.8],
        ];
        let atoms = synthesize_backbone_from_ca_trace(&seq, &ca);
        assert_eq!(atoms.len(), seq.len());

        for (i, a) in atoms.iter().enumerate() {
            let v_n = sub(a.n, a.ca);
            let v_c = sub(a.c, a.ca);
            let v_o = sub(a.o, a.c);
            let d_n = (v_n[0] * v_n[0] + v_n[1] * v_n[1] + v_n[2] * v_n[2]).sqrt();
            let d_c = (v_c[0] * v_c[0] + v_c[1] * v_c[1] + v_c[2] * v_c[2]).sqrt();
            let d_o = (v_o[0] * v_o[0] + v_o[1] * v_o[1] + v_o[2] * v_o[2]).sqrt();
            assert!(
                (d_n - 1.458).abs() < 1e-4,
                "residue {i}: ||N - CA|| = {d_n} != 1.458"
            );
            assert!(
                (d_c - 1.525).abs() < 1e-4,
                "residue {i}: ||C - CA|| = {d_c} != 1.525"
            );
            assert!(
                (d_o - 1.231).abs() < 1e-4,
                "residue {i}: ||O - C|| = {d_o} != 1.231"
            );
            let cos_ncac = (v_n[0] * v_c[0] + v_n[1] * v_c[1] + v_n[2] * v_c[2]) / (d_n * d_c);
            let angle_deg = cos_ncac.clamp(-1.0, 1.0).acos().to_degrees();
            assert!(
                (angle_deg - 111.2).abs() < 1e-2,
                "residue {i}: angle(N-CA-C) = {angle_deg} deg != 111.2 deg"
            );
            let v_cb = sub(a.cb, a.ca);
            let d_cb = (v_cb[0] * v_cb[0] + v_cb[1] * v_cb[1] + v_cb[2] * v_cb[2]).sqrt();
            if seq[i] == Residue::G {
                assert!(d_cb < 1e-6, "Glycine {i} should have CB == CA");
            } else {
                assert!(
                    (d_cb - 1.521).abs() < 1e-4,
                    "residue {i}: ||CB - CA|| = {d_cb} != 1.521"
                );
            }
        }
    }

    #[test]
    fn mode5_structural_state_3di_uses_3d_geometry_not_1d_residue_index() {
        let n = 16usize;
        let seq = vec![Residue::A; n];
        let ss_helix = vec![SecondaryStructure::Helix; n];
        let ss_sheet = vec![SecondaryStructure::Sheet; n];
        let helix_atoms = synthesize_backbone_from_ca_trace(&seq, &make_helix_ca_trace(n));
        let sheet_atoms = synthesize_backbone_from_ca_trace(&seq, &make_sheet_ca_trace(n));

        let helix_mesh = build_ribbon_mesh(
            &RibbonMeshSpec::new(&seq, &helix_atoms, &ss_helix)
                .with_color_mode(RibbonColorMode::StructuralState3Di),
        );
        let sheet_mesh = build_ribbon_mesh(
            &RibbonMeshSpec::new(&seq, &sheet_atoms, &ss_sheet)
                .with_color_mode(RibbonColorMode::StructuralState3Di),
        );

        let helix_colors: Vec<[f32; 4]> = (2..n - 2)
            .map(|r| {
                helix_mesh
                    .vertices
                    .iter()
                    .find(|v| usize::from(v.centroid_col) == r)
                    .map_or([0.0; 4], |v| v.color_rgba)
            })
            .collect();
        let sheet_colors: Vec<[f32; 4]> = (2..n - 2)
            .map(|r| {
                sheet_mesh
                    .vertices
                    .iter()
                    .find(|v| usize::from(v.centroid_col) == r)
                    .map_or([0.0; 4], |v| v.color_rgba)
            })
            .collect();

        assert_ne!(
            helix_colors, sheet_colors,
            "Identical poly-Ala sequence in helix vs sheet must produce different 3Di colors"
        );
    }

    #[test]
    fn modes_4_10_12_13_14_use_authentic_3d_context_and_match_in_place_recolor() {
        let n = 12usize;
        let seq = [
            Residue::I,
            Residue::L,
            Residue::V,
            Residue::F,
            Residue::D,
            Residue::K,
            Residue::I,
            Residue::L,
            Residue::V,
            Residue::F,
            Residue::E,
            Residue::R,
        ];
        let ss = vec![SecondaryStructure::Helix; n];
        let atoms = synthesize_backbone_from_ca_trace(&seq, &make_helix_ca_trace(n));
        let stats: Vec<WireColumnStat> = (0..n)
            .map(|i| {
                let h = if i < 6 { 0.15 } else { 2.10 };
                WireColumnStat {
                    col_idx: CentroidPos(u16::try_from(i).unwrap_or(0)),
                    dominant_residue: seq[i],
                    occupancy: 1.0,
                    shannon_entropy_bits: h,
                    info_content_bits: 4.321_928 - h,
                    top_residues: [pvault_core::types::LogoResidueCount {
                        residue: seq[i],
                        count: 10,
                    }; 4],
                }
            })
            .collect();
        let plddt: Vec<f32> = (0..n).map(|i| 45.0 + (i as f32) * 5.0).collect();
        let lddt: Vec<f32> = (0..n).map(|i| 0.30 + (i as f32) * 0.06).collect();

        for mode in [
            RibbonColorMode::AiConfidencePlddt,
            RibbonColorMode::StructuralState3Di,
            RibbonColorMode::SurfaceAggregationPropensity,
            RibbonColorMode::LocalSuperpositionLddt,
            RibbonColorMode::ContactEntropy8A,
            RibbonColorMode::HotspotQuadrantHse,
        ] {
            let spec = RibbonMeshSpec::new(&seq, &atoms, &ss)
                .with_color_mode(mode)
                .with_col_stats(&stats)
                .with_plddt_per_res(&plddt)
                .with_lddt_per_res(&lddt);
            let direct_mesh = build_ribbon_mesh(&spec);

            let mut recolored_mesh =
                build_cartoon_ribbon_mesh(&seq, &atoms, &ss, Some(&stats), &[]);
            recolor_ribbon_mesh_in_place(&mut recolored_mesh, &spec);

            for (v_direct, v_recol) in direct_mesh.vertices.iter().zip(&recolored_mesh.vertices) {
                assert_eq!(
                    v_direct.color_rgba, v_recol.color_rgba,
                    "build_ribbon_mesh and recolor_ribbon_mesh_in_place diverged for {mode:?}"
                );
            }
        }

        // Verify Mode 10 (SAP) distinguishes isolated vs hydrophilic-packed identical Ala (KD = 1.8) residues
        let sap_seq = [
            Residue::A,
            Residue::D,
            Residue::D,
            Residue::D,
            Residue::D,
            Residue::D,
            Residue::A,
            Residue::D,
            Residue::D,
            Residue::D,
            Residue::D,
            Residue::D,
        ];
        let mut cluster_ca = make_helix_ca_trace(n);
        // Pull residue 0 far away so it has 0 neighbors (fully exposed, SAP = 1.8 * 18/16 = 2.025),
        // while residue 6 is surrounded by hydrophilic Asp neighbors within 8 Å
        cluster_ca[0] = [-50.0, -50.0, -50.0];
        let cluster_atoms = synthesize_backbone_from_ca_trace(&sap_seq, &cluster_ca);
        let sap_mesh = build_ribbon_mesh(
            &RibbonMeshSpec::new(&sap_seq, &cluster_atoms, &ss)
                .with_color_mode(RibbonColorMode::SurfaceAggregationPropensity),
        );
        let color_res0 = sap_mesh
            .vertices
            .iter()
            .find(|v| v.centroid_col == 0)
            .map_or([0.0; 4], |v| v.color_rgba);
        let color_res6 = sap_mesh
            .vertices
            .iter()
            .find(|v| v.centroid_col == 6)
            .map_or([0.0; 4], |v| v.color_rgba);
        assert_ne!(
            color_res0, color_res6,
            "Mode 10 SAP must depend on 3D neighborhood burial, not 1D KD alone"
        );
    }
}
