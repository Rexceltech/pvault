//! 15-Mode HUD-Parity Per-Residue & Per-Atom Color Transfer Functions, `1D`/`3D` Spatial
//! Pooling Resolution, and Role-Aware CPK Heteroatom Accents (`pvault_3d::ribbon::coloring`,
//! `INV-RIBBON-COLOR-ADT`, `INV-HETEROATOM-PROPERTY-PRESERVE`).

use super::{
    RibbonColorMode, RibbonMeshSpec, StructureRepMode, TargetColumnClass, VERTEX_FLAG_SURFACE,
    classify_target_column, encode_dynamic_vertex_flags,
};
use crate::hse::{
    HotspotQuadrant, SAP_8A_PATCH_THRESHOLD, SapComputeMode, WorkbenchSpatialProfileInput,
    WorkbenchSpatialProfileReport, compute_workbench_spatial_profile, conservation_dms_proxy,
};
use crate::sidechain::{VertexHeteroatomTag, decode_ao_byte};
use crate::state3di::extract_3di_sequence;
use crate::surface::SURFACE_SHELL_ALPHA;
use pvault_core::biophysics::{
    BLACK_MOULD_SHIFTED_HYDROPHOBICITY, KYTE_DOOLITTLE_HYDROPATHY, hydropathy_window_19_at,
    residue_charge_ph74,
};
use pvault_core::types::{ModelAtomIdx0, Residue, SecondaryStructure, State3Di};
use pvault_core::wire::WireColumnStat;

/// Neutral unannotated slate-gray RGBA (`#94a3b8`) emitted when 3D coordinate quality or
/// aligned MSA profile data is absent.
pub const UNANNOTATED_QUALITY_RGBA: [f32; 4] = [0.580, 0.639, 0.722, 1.0];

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

/// Lazily precomputed 3D spatial coloring context for a chain.
#[derive(Clone, Debug, Default)]
pub struct PrecomputedChain3dColoring {
    owned_states_3di: Option<Vec<State3Di>>,
    owned_spatial: Option<WorkbenchSpatialProfileReport>,
}

impl PrecomputedChain3dColoring {
    #[must_use]
    pub fn for_spec(spec: &RibbonMeshSpec<'_>, active_seq: &[Residue]) -> Self {
        let needs_3d = spec.color_mode.requires_3d_context()
            || (spec.spatial_pooling_3d && spec.color_mode.is_spatial_poolable());
        if !needs_3d || spec.atoms.is_empty() {
            return Self::default();
        }
        if spec.color_mode == RibbonColorMode::StructuralState3Di {
            if spec.states_3di_override.is_some() {
                return Self::default();
            }
            return Self {
                owned_states_3di: Some(extract_3di_sequence(spec.atoms)),
                owned_spatial: None,
            };
        }
        if spec.color_mode == RibbonColorMode::LocalSuperpositionLddt {
            return Self::default();
        }
        if spec.spatial_profile_override.is_some() {
            return Self::default();
        }

        let entropies: Option<Vec<f32>> = spec
            .col_stats
            .map(|stats| stats.iter().map(|s| s.shannon_entropy_bits).collect());
        let fallback_dms: Option<Vec<f32>> = if spec.dms_scores.is_none() {
            spec.col_stats.map(|stats| {
                stats
                    .iter()
                    .map(|s| conservation_dms_proxy(s.shannon_entropy_bits, s.occupancy))
                    .collect()
            })
        } else {
            None
        };
        let sap_mode = if spec.color_mode == RibbonColorMode::SurfaceAggregationPropensity {
            SapComputeMode::Enabled
        } else {
            SapComputeMode::Disabled
        };
        let mut sp_in =
            WorkbenchSpatialProfileInput::new(spec.atoms, active_seq).with_sap_mode(sap_mode);
        if let Some(ref hs) = entropies {
            sp_in = sp_in.with_entropies(hs);
        }
        if let Some(mask) = spec.mapped_col_mask {
            sp_in = sp_in.with_mapped_mask(mask);
        }
        if let Some(dms) = spec.dms_scores.or(fallback_dms.as_deref()) {
            sp_in = sp_in.with_dms_scores(dms);
        }
        Self {
            owned_states_3di: None,
            owned_spatial: Some(compute_workbench_spatial_profile(&sp_in)),
        }
    }
}

#[derive(Copy, Clone)]
pub(super) enum SecondaryStructureSource<'a> {
    Slice(&'a [SecondaryStructure]),
    Uniform(SecondaryStructure),
}

#[derive(Copy, Clone)]
pub(super) struct RibbonStyleContext<'a> {
    pub(super) seq_len: usize,
    pub(super) mode: RibbonColorMode,
    pub(super) rep_mode: StructureRepMode,
    pub(super) spatial_pooling_3d: bool,
    pub(super) centroid_seq: &'a [Residue],
    pub(super) active_seq: &'a [Residue],
    pub(super) ss_source: SecondaryStructureSource<'a>,
    pub(super) col_stats: Option<&'a [WireColumnStat]>,
    pub(super) mapped_col_mask: Option<&'a [bool]>,
    pub(super) dms_scores: Option<&'a [f32]>,
    pub(super) violated_atoms: &'a [ModelAtomIdx0],
    pub(super) valid_target: Option<&'a [u8]>,
    pub(super) states_3di: Option<&'a [State3Di]>,
    pub(super) spatial_report: Option<&'a WorkbenchSpatialProfileReport>,
    pub(super) col_entropy_mean_std: Option<(f64, f64)>,
    pub(super) plddt_per_res: Option<&'a [f32]>,
    pub(super) b_factor_per_res: Option<&'a [f32]>,
    pub(super) lddt_per_res: Option<&'a [f32]>,
}

/// Computes `f64` `(mean_h, std_h)` over finite clamped mapped `col_stats` for the 1D fallback
/// path of `Mode 14` (`INV-HOTSPOT-GETIS-ORD-GSTAR-1`), returning `None` on degenerate/monomorphic
/// clades (`mapped_count < 3` or `std_h <= 1e-6`).
#[expect(
    clippy::cast_precision_loss,
    reason = "mapped_count <= 65535 < 2^53 is exact in IEEE-754 f64 mantissa"
)]
fn compute_col_entropy_mean_std(
    col_stats: Option<&[WireColumnStat]>,
    mapped_col_mask: Option<&[bool]>,
) -> Option<(f64, f64)> {
    let stats = col_stats?;
    let mut count = 0usize;
    let mut sum_h = 0.0f64;
    for (i, s) in stats.iter().enumerate() {
        let mask_ok = mapped_col_mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
        if mask_ok && s.shannon_entropy_bits.is_finite() {
            sum_h += f64::from(s.shannon_entropy_bits.clamp(0.0, 4.321_928));
            count += 1;
        }
    }
    if count < 3 {
        return None;
    }
    let n_f64 = count as f64;
    let mean_h = sum_h / n_f64;
    let mut var_sum = 0.0f64;
    for (i, s) in stats.iter().enumerate() {
        let mask_ok = mapped_col_mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
        if mask_ok && s.shannon_entropy_bits.is_finite() {
            let diff = f64::from(s.shannon_entropy_bits.clamp(0.0, 4.321_928)) - mean_h;
            var_sum += diff * diff;
        }
    }
    let std_h = (var_sum / n_f64).sqrt();
    (std_h.is_finite() && std_h > 1e-6).then_some((mean_h, std_h))
}

impl<'a> RibbonStyleContext<'a> {
    pub(super) fn from_spec(
        spec: &'a RibbonMeshSpec<'a>,
        active_seq: &'a [Residue],
        ss_slice: &'a [SecondaryStructure],
        precomputed: &'a PrecomputedChain3dColoring,
    ) -> Self {
        let seq_len = spec.seq.len().max(spec.atoms.len()).max(1);
        let states_3di = spec
            .states_3di_override
            .or(precomputed.owned_states_3di.as_deref());
        let spatial_report = spec
            .spatial_profile_override
            .or(precomputed.owned_spatial.as_ref());
        let col_entropy_mean_std =
            if spatial_report.is_none() && spec.color_mode == RibbonColorMode::HotspotQuadrantHse {
                compute_col_entropy_mean_std(spec.col_stats, spec.mapped_col_mask)
            } else {
                None
            };
        Self {
            seq_len,
            mode: spec.color_mode,
            rep_mode: spec.rep_mode,
            spatial_pooling_3d: spec.spatial_pooling_3d,
            centroid_seq: spec.seq,
            active_seq,
            ss_source: SecondaryStructureSource::Slice(ss_slice),
            col_stats: spec.col_stats,
            mapped_col_mask: spec.mapped_col_mask,
            dms_scores: spec.dms_scores,
            violated_atoms: spec.violated_atoms,
            valid_target: spec
                .target_aligned_ascii
                .filter(|t| !t.is_empty() && t.len() <= spec.seq.len()),
            states_3di,
            spatial_report,
            col_entropy_mean_std,
            plddt_per_res: spec.plddt_per_res,
            b_factor_per_res: spec.b_factor_per_res,
            lddt_per_res: spec.lddt_per_res,
        }
    }

    #[inline]
    pub(super) fn is_atom_violated(&self, atom_idx_u16: u16) -> bool {
        ModelAtomIdx0::new(atom_idx_u16)
            .is_some_and(|idx| self.violated_atoms.binary_search(&idx).is_ok())
    }

    #[inline]
    pub(super) fn is_col_mapped(&self, r: usize) -> bool {
        self.mapped_col_mask
            .is_none_or(|m| m.get(r).copied().unwrap_or(false))
    }

    #[inline]
    pub(super) fn classify_target_at(&self, r: usize) -> TargetColumnClass {
        if self.is_col_mapped(r) {
            classify_target_column(self.centroid_seq, self.valid_target, r)
        } else {
            TargetColumnClass::Absent
        }
    }

    #[inline]
    pub(super) fn active_residue_at(&self, r: usize) -> Residue {
        self.active_seq.get(r).copied().unwrap_or_else(|| {
            let target_for_col = if self.is_col_mapped(r) {
                self.valid_target
            } else {
                None
            };
            resolve_active_residue(self.centroid_seq, target_for_col, self.col_stats, r)
        })
    }

    #[inline]
    pub(super) fn secondary_structure_at(&self, r: usize) -> SecondaryStructure {
        match self.ss_source {
            SecondaryStructureSource::Slice(slice) => {
                slice.get(r).copied().unwrap_or(SecondaryStructure::Loop)
            }
            SecondaryStructureSource::Uniform(ss) => ss,
        }
    }

    #[inline]
    pub(super) fn sap_ao_bm_basis(&self, r: usize) -> f32 {
        if self.spatial_pooling_3d
            && let Some(sp) = self.spatial_report
            && let Some(&sap_8a) = sp.surface_sap_8a.get(r)
        {
            sap_8a
        } else {
            residue_bm(self.active_residue_at(r))
        }
    }
}

/// Pre-resolved piecewise-constant visual attributes for a single residue (`ao_byte == 0`).
#[derive(Copy, Clone, Debug)]
pub(super) struct ResolvedResidueStyle {
    pub(super) model_atom_idx: u16,
    pub(super) secondary_structure: SecondaryStructure,
    pub(super) is_violated: bool,
    pub(super) is_target_gap: bool,
    pub(super) dynamic_flags: u8,
    pub(super) ribbon_color_rgba: [f32; 4],
}

impl ResolvedResidueStyle {
    #[inline]
    pub(super) fn resolve(r: usize, ctx: &RibbonStyleContext<'_>) -> Self {
        let ss = ctx.secondary_structure_at(r);
        let model_atom_idx = u16::try_from(r).unwrap_or(u16::MAX);
        let is_violated = ctx.is_atom_violated(model_atom_idx);
        let target_class = ctx.classify_target_at(r);
        let is_target_gap = target_class == TargetColumnClass::Gap;
        let dynamic_flags = encode_dynamic_vertex_flags(is_violated, target_class);
        let ribbon_color_rgba = resolve_styled_vertex_rgba(
            r,
            0,
            VertexHeteroatomTag::NoneOrCarbon,
            false,
            is_violated,
            target_class,
            ctx,
        );
        Self {
            model_atom_idx,
            secondary_structure: ss,
            is_violated,
            is_target_gap,
            dynamic_flags,
            ribbon_color_rgba,
        }
    }
}

#[inline]
pub(super) fn build_active_residue_vec(
    centroid_seq: &[Residue],
    valid_target: Option<&[u8]>,
    mapped_col_mask: Option<&[bool]>,
    col_stats: Option<&[WireColumnStat]>,
    n: usize,
) -> Vec<Residue> {
    (0..n)
        .map(|r| {
            let is_mapped = mapped_col_mask.is_none_or(|m| m.get(r).copied().unwrap_or(false));
            let target_for_col = if is_mapped { valid_target } else { None };
            resolve_active_residue(centroid_seq, target_for_col, col_stats, r)
        })
        .collect()
}

#[inline]
pub(super) fn resolve_active_residue(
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

#[inline]
const fn residue_kd(res: Residue) -> f32 {
    let idx = res.as_usize();
    if idx < 20 {
        KYTE_DOOLITTLE_HYDROPATHY[idx]
    } else {
        0.0
    }
}

#[inline]
const fn residue_bm(res: Residue) -> f32 {
    let idx = res.as_usize();
    if idx < 20 {
        BLACK_MOULD_SHIFTED_HYDROPHOBICITY[idx]
    } else {
        0.0
    }
}

/// Resolves complete vertex RGBA (including `ao_byte` SAP modulation, CPK heteroatom accents,
/// gap attenuation, violation highlight, and surface translucency alpha).
#[inline]
pub(super) fn resolve_styled_vertex_rgba(
    r: usize,
    ao_byte: u8,
    hetero_tag: VertexHeteroatomTag,
    is_surface_shell: bool,
    is_violated: bool,
    target_class: TargetColumnClass,
    ctx: &RibbonStyleContext<'_>,
) -> [f32; 4] {
    let alpha = if is_surface_shell {
        SURFACE_SHELL_ALPHA
    } else {
        1.0
    };
    if is_violated {
        return [1.0, 0.22, 0.18, alpha];
    }

    let flags = ResidueTargetFlags::from_parts(is_violated, target_class);
    let base = resolve_base_residue_rgba(r, ao_byte, flags, ctx);
    let gap_adjusted = if flags.is_target_gap() && ctx.mode != RibbonColorMode::TargetSequenceMatch
    {
        [
            base[0].mul_add(0.42, 0.32 * 0.58),
            base[1].mul_add(0.42, 0.38 * 0.58),
            base[2].mul_add(0.42, 0.48 * 0.58),
            alpha,
        ]
    } else {
        [base[0], base[1], base[2], alpha]
    };

    if is_surface_shell || flags.is_target_gap() {
        gap_adjusted
    } else {
        apply_heteroatom_cpk_accent(gap_adjusted, hetero_tag, ctx.mode, ctx.rep_mode)
    }
}

#[inline]
fn resolve_target_match_rgba(flags: ResidueTargetFlags) -> [f32; 4] {
    if !flags.has_target() {
        UNANNOTATED_QUALITY_RGBA
    } else if flags.is_target_gap() {
        [0.34, 0.40, 0.50, 1.0]
    } else if flags.is_target_sub() {
        [0.98, 0.68, 0.16, 1.0]
    } else {
        [0.14, 0.82, 0.74, 1.0]
    }
}

#[inline]
fn resolve_conservation_rgba(r: usize, mapped: bool, ctx: &RibbonStyleContext<'_>) -> [f32; 4] {
    if ctx.spatial_pooling_3d
        && ctx.col_stats.is_some()
        && let Some(h8) = ctx
            .spatial_report
            .and_then(|sp| sp.contact_entropy_8a.get(r).copied())
    {
        return contact_entropy_8a_rgba(h8);
    }
    if mapped && let Some(stat) = ctx.col_stats.and_then(|s| s.get(r)) {
        clade_entropy_bits_rgba(stat.shannon_entropy_bits)
    } else {
        UNANNOTATED_QUALITY_RGBA
    }
}

#[inline]
fn resolve_state_3di_rgba(r: usize, ctx: &RibbonStyleContext<'_>) -> [f32; 4] {
    if let Some(st) = ctx.states_3di.and_then(|s| s.get(r)).copied()
        && st != State3Di::Unknown
    {
        state_3di_rgba(usize::from(st.as_u8()))
    } else {
        UNANNOTATED_QUALITY_RGBA
    }
}

#[inline]
fn resolve_contact_entropy_mode_rgba(
    r: usize,
    mapped: bool,
    ctx: &RibbonStyleContext<'_>,
) -> [f32; 4] {
    if ctx.col_stats.is_none() {
        return UNANNOTATED_QUALITY_RGBA;
    }
    if let Some(h8) = ctx
        .spatial_report
        .and_then(|sp| sp.contact_entropy_8a.get(r).copied())
    {
        contact_entropy_8a_rgba(h8)
    } else if mapped && let Some(stat) = ctx.col_stats.and_then(|s| s.get(r)) {
        contact_entropy_8a_rgba(stat.shannon_entropy_bits)
    } else {
        UNANNOTATED_QUALITY_RGBA
    }
}

#[inline]
fn resolve_base_residue_rgba(
    r: usize,
    ao_byte: u8,
    flags: ResidueTargetFlags,
    ctx: &RibbonStyleContext<'_>,
) -> [f32; 4] {
    if ctx.mode == RibbonColorMode::TargetSequenceMatch {
        return resolve_target_match_rgba(flags);
    }

    let mapped = ctx.is_col_mapped(r);
    let active_res = ctx.active_residue_at(r);
    let kd = residue_kd(active_res);
    let ss = ctx.secondary_structure_at(r);

    match ctx.mode {
        RibbonColorMode::ConservationEntropy => resolve_conservation_rgba(r, mapped, ctx),
        RibbonColorMode::SecondaryStructure => secondary_structure_rgba(ss),
        RibbonColorMode::RainbowNToC => rainbow_n_to_c_rgba(r, ctx.seq_len),
        RibbonColorMode::TargetSequenceMatch => UNANNOTATED_QUALITY_RGBA,
        RibbonColorMode::AiConfidencePlddt => resolve_plddt_or_bfactor_rgba(r, ctx),
        RibbonColorMode::StructuralState3Di => resolve_state_3di_rgba(r, ctx),
        RibbonColorMode::HydrophobicityKd => {
            let val = if ctx.spatial_pooling_3d {
                ctx.spatial_report
                    .and_then(|sp| sp.sphere_kd_8a.get(r).copied())
                    .unwrap_or(kd)
            } else {
                kd
            };
            hydrophobicity_kd_rgba(val)
        }
        RibbonColorMode::ShapelyAminoAcid => shapely_residue_rgba(active_res),
        RibbonColorMode::HydropathyWindow19 => {
            let kd19 = if !ctx.active_seq.is_empty() {
                hydropathy_window_19_at(ctx.active_seq, r)
            } else if !ctx.centroid_seq.is_empty() {
                hydropathy_window_19_at(ctx.centroid_seq, r)
            } else {
                kd
            };
            hydropathy_window_19_rgba(kd19)
        }
        RibbonColorMode::ElectrostaticChargePh74 => {
            let val = residue_charge_ph74(active_res, r == 0, r + 1 >= ctx.seq_len.max(1));
            electrostatic_charge_rgba(val)
        }
        RibbonColorMode::SurfaceAggregationPropensity => {
            resolve_sap_mode_rgba(r, ao_byte, active_res, ctx)
        }
        RibbonColorMode::MutationalSensitivityDms => resolve_dms_mode_rgba(r, mapped, ctx),
        RibbonColorMode::LocalSuperpositionLddt => {
            if let Some(val) = ctx.lddt_per_res.and_then(|s| s.get(r)).copied()
                && val.is_finite()
                && val > 0.0
            {
                lddt_rgba(val)
            } else {
                UNANNOTATED_QUALITY_RGBA
            }
        }
        RibbonColorMode::ContactEntropy8A => resolve_contact_entropy_mode_rgba(r, mapped, ctx),
        RibbonColorMode::HotspotQuadrantHse => resolve_hotspot_mode_rgba(r, kd, mapped, ctx),
    }
}

#[inline]
fn resolve_plddt_or_bfactor_rgba(r: usize, ctx: &RibbonStyleContext<'_>) -> [f32; 4] {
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
fn resolve_sap_mode_rgba(
    r: usize,
    ao_byte: u8,
    active_res: Residue,
    ctx: &RibbonStyleContext<'_>,
) -> [f32; 4] {
    let bm = residue_bm(active_res);
    if ao_byte > 0 {
        let basis = ctx.sap_ao_bm_basis(r);
        let rgb = sap_score_with_ao_to_rgb(basis, ao_byte);
        return [rgb[0], rgb[1], rgb[2], 1.0];
    }
    if let Some(sp) = ctx.spatial_report {
        let sap = if ctx.spatial_pooling_3d {
            sp.surface_sap_8a.get(r).copied().unwrap_or(bm)
        } else {
            sp.surface_sap_1d.get(r).copied().unwrap_or(bm)
        };
        surface_sap_rgba(sap)
    } else {
        surface_sap_rgba(bm)
    }
}

#[inline]
fn resolve_dms_mode_rgba(r: usize, mapped: bool, ctx: &RibbonStyleContext<'_>) -> [f32; 4] {
    if !mapped {
        return UNANNOTATED_QUALITY_RGBA;
    }
    if ctx.spatial_pooling_3d
        && (ctx.col_stats.is_some() || ctx.dms_scores.is_some())
        && let Some(dms8) = ctx
            .spatial_report
            .and_then(|sp| sp.dms_delta_e_8a.get(r).copied())
    {
        return dms_sensitivity_rgba(dms8);
    }
    if let Some(dms) = ctx
        .dms_scores
        .and_then(|ds| ds.get(r).copied())
        .filter(|v| v.is_finite())
    {
        return dms_sensitivity_rgba(dms);
    }
    if let Some(stat) = ctx.col_stats.and_then(|s| s.get(r)) {
        let delta_e_proxy = conservation_dms_proxy(stat.shannon_entropy_bits, stat.occupancy);
        dms_sensitivity_rgba(delta_e_proxy)
    } else {
        UNANNOTATED_QUALITY_RGBA
    }
}

#[inline]
fn resolve_hotspot_mode_rgba(
    r: usize,
    kd: f32,
    mapped: bool,
    ctx: &RibbonStyleContext<'_>,
) -> [f32; 4] {
    if ctx.col_stats.is_none() {
        return UNANNOTATED_QUALITY_RGBA;
    }
    if let Some(sp) = ctx.spatial_report {
        let q_slice = if ctx.spatial_pooling_3d {
            &sp.quadrant
        } else {
            &sp.quadrant_1d
        };
        if let Some(&q_code) = q_slice.get(r) {
            return hotspot_quadrant_rgba(HotspotQuadrant::from_u8_lossy(q_code));
        }
    }
    if mapped && let Some(stat) = ctx.col_stats.and_then(|s| s.get(r)) {
        let hse_proxy = if kd >= 0.8 { 14 } else { 6 };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Standardized z-score narrows safely to finite f32"
        )]
        let g_star_1d = ctx
            .col_entropy_mean_std
            .filter(|_| stat.shannon_entropy_bits.is_finite())
            .map_or(0.0_f32, |(mean_h, std_h)| {
                let h = f64::from(stat.shannon_entropy_bits.clamp(0.0, 4.321_928));
                ((mean_h - h) / std_h) as f32
            });
        hotspot_quadrant_rgba(HotspotQuadrant::classify_getis_ord_g_star(
            g_star_1d, hse_proxy,
        ))
    } else {
        UNANNOTATED_QUALITY_RGBA
    }
}

/// Applies role-aware CPK heteroatom accents while preserving quantitative legend fidelity on
/// sidechain atoms in property-scale modes (`INV-HETEROATOM-PROPERTY-PRESERVE`).
#[inline]
#[must_use]
pub fn apply_heteroatom_cpk_accent(
    base_rgba: [f32; 4],
    hetero_tag: VertexHeteroatomTag,
    mode: RibbonColorMode,
    rep_mode: StructureRepMode,
) -> [f32; 4] {
    let Some(cpk_rgb) = hetero_tag.cpk_rgb() else {
        return base_rgba;
    };
    let raw_blend = if rep_mode == StructureRepMode::Sphere {
        0.85_f32
    } else {
        0.88_f32
    };
    let effective_blend = if mode.is_property_scale() {
        if !hetero_tag.is_main_chain_heteroatom() {
            return base_rgba;
        }
        raw_blend.min(0.12)
    } else {
        raw_blend
    };
    let keep = 1.0 - effective_blend;
    [
        base_rgba[0].mul_add(keep, cpk_rgb[0] * effective_blend),
        base_rgba[1].mul_add(keep, cpk_rgb[1] * effective_blend),
        base_rgba[2].mul_add(keep, cpk_rgb[2] * effective_blend),
        base_rgba[3],
    ]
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
    if flags.is_violated() {
        return [1.0, 0.22, 0.18, 1.0];
    }
    let active_res = resolve_active_residue(&[], None, col_stats, r);
    let single_res = [active_res];
    let col_entropy_mean_std = if mode == RibbonColorMode::HotspotQuadrantHse {
        compute_col_entropy_mean_std(col_stats, None)
    } else {
        None
    };
    let ctx = RibbonStyleContext {
        seq_len: seq_len.max(1),
        mode,
        rep_mode: StructureRepMode::Cartoon,
        spatial_pooling_3d: false,
        centroid_seq: &[],
        active_seq: if r == 0 { &single_res } else { &[] },
        ss_source: SecondaryStructureSource::Uniform(ss),
        col_stats,
        mapped_col_mask: None,
        dms_scores: None,
        violated_atoms: &[],
        valid_target: None,
        states_3di: None,
        spatial_report: None,
        col_entropy_mean_std,
        plddt_per_res: None,
        b_factor_per_res: None,
        lddt_per_res: None,
    };
    let base = resolve_base_residue_rgba(r, 0, flags, &ctx);
    if flags.is_target_gap() && mode != RibbonColorMode::TargetSequenceMatch {
        [
            base[0].mul_add(0.42, 0.32 * 0.58),
            base[1].mul_add(0.42, 0.38 * 0.58),
            base[2].mul_add(0.42, 0.48 * 0.58),
            1.0,
        ]
    } else {
        base
    }
}

/// Maps 1D clade Shannon entropy $H(c)$ to the 3-tier HUD legend (`<0.8b` `#ec4899`,
/// `0.8-2.0b` `#22d3ee`, `>=2.0b` `#7587a3`).
#[inline]
#[must_use]
pub fn clade_entropy_bits_rgba(h_bits: f32) -> [f32; 4] {
    if h_bits < 0.8 {
        [0.925, 0.282, 0.600, 1.0]
    } else if h_bits < 2.0 {
        [0.133, 0.827, 0.933, 1.0]
    } else {
        [0.460, 0.530, 0.640, 1.0]
    }
}

/// Continuous occupancy-weighted Shannon entropy conservation ramp.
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

/// Maps `AlphaFold` / `ESMFold` per-residue pLDDT (`[0.0, 100.0]`) to the canonical 4-band confidence palette.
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

/// Maps crystallographic / cryo-EM isotropic $B$-factors ($\text{\AA}^2$) to a 4-segment thermal mobility ramp.
#[inline]
#[must_use]
pub fn b_factor_rgba(b_ang_sq: f32) -> [f32; 4] {
    if !b_ang_sq.is_finite() || b_ang_sq <= 0.0 {
        return UNANNOTATED_QUALITY_RGBA;
    }
    if b_ang_sq < 15.0 {
        let t = (b_ang_sq / 15.0).clamp(0.0, 1.0);
        [
            0.024 * t,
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

/// Maps per-residue `lDDT` (`[0.0, 1.0]` or `[0.0, 100.0]`) to the canonical 4-band AFDB confidence palette.
#[inline]
#[must_use]
pub fn lddt_rgba(lddt: f32) -> [f32; 4] {
    if !lddt.is_finite() {
        return UNANNOTATED_QUALITY_RGBA;
    }
    let scaled = if lddt <= 1.0001 { lddt * 100.0 } else { lddt };
    plddt_rgba(scaled)
}

/// Maps $8.0\text{ \AA}$ contact-averaged Shannon entropy $\bar{H}_{8\text{\AA}}$ to a 5-stop color ramp.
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

/// Maps Kyte-Doolittle hydropathy (`kd / 3.5` in `[-1.0, +1.0]`) to the 4-stop HUD color ramp.
#[inline]
#[must_use]
pub fn hydrophobicity_kd_rgba(kd: f32) -> [f32; 4] {
    let norm = (kd / 3.5).clamp(-1.0, 1.0);
    if norm <= -0.5 {
        let t = ((norm + 1.0) / 0.5).clamp(0.0, 1.0);
        [
            0.114 + (0.055 - 0.114) * t,
            0.306 + (0.647 - 0.306) * t,
            0.847 + (0.914 - 0.847) * t,
            1.0,
        ]
    } else if norm < 0.0 {
        let t = ((norm + 0.5) / 0.5).clamp(0.0, 1.0);
        [
            0.055 + (0.392 - 0.055) * t,
            0.647 + (0.455 - 0.647) * t,
            0.914 + (0.545 - 0.914) * t,
            1.0,
        ]
    } else if norm < 0.5 {
        let t = (norm / 0.5).clamp(0.0, 1.0);
        [
            0.392 + (0.961 - 0.392) * t,
            0.455 + (0.620 - 0.455) * t,
            0.545 + (0.043 - 0.545) * t,
            1.0,
        ]
    } else {
        let t = ((norm - 0.5) / 0.5).clamp(0.0, 1.0);
        [
            0.961 + (0.882 - 0.961) * t,
            0.620 + (0.114 - 0.620) * t,
            0.043 + (0.282 - 0.043) * t,
            1.0,
        ]
    }
}

/// Maps 19-residue sliding-window Kyte-Doolittle hydropathy (`[-1.6, +1.6]`) to high-contrast RGBA.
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

/// Maps pH 7.4 formal sidechain charge (`[-1.0, +1.0]`) to RGBA.
#[inline]
#[must_use]
pub fn electrostatic_charge_rgba(charge: f32) -> [f32; 4] {
    let norm = charge.clamp(-1.0, 1.0);
    if norm <= -0.45 {
        let t = ((norm + 1.0) / 0.55).clamp(0.0, 1.0);
        [
            0.863 + (0.957 - 0.863) * t,
            0.149 + (0.247 - 0.149) * t,
            0.149 + (0.369 - 0.149) * t,
            1.0,
        ]
    } else if norm < 0.0 {
        let t = ((norm + 0.45) / 0.45).clamp(0.0, 1.0);
        [
            0.957 + (0.392 - 0.957) * t,
            0.247 + (0.455 - 0.247) * t,
            0.369 + (0.545 - 0.369) * t,
            1.0,
        ]
    } else if norm < 0.45 {
        let t = (norm / 0.45).clamp(0.0, 1.0);
        [
            0.392 + (0.055 - 0.392) * t,
            0.455 + (0.647 - 0.455) * t,
            0.545 + (0.914 - 0.545) * t,
            1.0,
        ]
    } else {
        let t = ((norm - 0.45) / 0.55).clamp(0.0, 1.0);
        [
            0.055 + (0.145 - 0.055) * t,
            0.647 + (0.388 - 0.647) * t,
            0.914 + (0.922 - 0.914) * t,
            1.0,
        ]
    }
}

/// Maps signed canonical Chennamsetty (2009) all-atom `SAP-8Å` (`sap / SAP_8A_PATCH_THRESHOLD`
/// in `[-1.0, +1.0]`, i.e. `[-0.50, +0.50]` on the shifted Black & Mould 1991 scale) to the 4-stop HUD ramp.
#[inline]
#[must_use]
pub fn surface_sap_rgba(sap: f32) -> [f32; 4] {
    let norm = (sap / SAP_8A_PATCH_THRESHOLD).clamp(-1.0, 1.0);
    if norm <= -0.45 {
        let t = ((norm + 1.0) / 0.55).clamp(0.0, 1.0);
        [
            0.114 + (0.024 - 0.114) * t,
            0.306 + (0.714 - 0.306) * t,
            0.847 + (0.831 - 0.847) * t,
            1.0,
        ]
    } else if norm < 0.0 {
        let t = ((norm + 0.45) / 0.45).clamp(0.0, 1.0);
        [
            0.024 + (0.278 - 0.024) * t,
            0.714 + (0.333 - 0.714) * t,
            0.831 + (0.412 - 0.831) * t,
            1.0,
        ]
    } else if norm < 0.45 {
        let t = (norm / 0.45).clamp(0.0, 1.0);
        [
            0.278 + (0.961 - 0.278) * t,
            0.333 + (0.620 - 0.333) * t,
            0.412 + (0.043 - 0.412) * t,
            1.0,
        ]
    } else {
        let t = ((norm - 0.45) / 0.55).clamp(0.0, 1.0);
        [
            0.961 + (0.882 - 0.961) * t,
            0.620 + (0.114 - 0.620) * t,
            0.043 + (0.282 - 0.043) * t,
            1.0,
        ]
    }
}

/// Evaluates `ao_byte`-modulated `SAP` RGB (`ao_exp * kd_basis`) for heavy-atom & surface vertices.
#[inline]
#[must_use]
pub fn sap_score_with_ao_to_rgb(kd_basis: f32, ao_byte: u8) -> [f32; 3] {
    let ao_exp = ((decode_ao_byte(ao_byte) - 0.35) / 0.65).clamp(0.0, 1.0);
    let rgba = surface_sap_rgba(ao_exp * kd_basis);
    [rgba[0], rgba[1], rgba[2]]
}

/// Maps mutational log-odds sensitivity (`ΔE`) to the 4-stop HUD emerald -> cyan -> slate -> violet -> crimson ramp.
#[inline]
#[must_use]
pub fn dms_sensitivity_rgba(delta_e: f32) -> [f32; 4] {
    if delta_e >= -1.0 {
        let t = ((delta_e + 1.0) / 1.0).clamp(0.0, 1.0);
        [
            0.031 + (0.063 - 0.031) * t,
            0.569 + (0.725 - 0.569) * t,
            0.698 + (0.506 - 0.698) * t,
            1.0,
        ]
    } else if delta_e >= -2.2 {
        let t = ((delta_e + 2.2) / 1.2).clamp(0.0, 1.0);
        [
            0.200 + (0.031 - 0.200) * t,
            0.400 + (0.569 - 0.400) * t,
            0.502 + (0.698 - 0.502) * t,
            1.0,
        ]
    } else if delta_e >= -3.1 {
        let t = ((delta_e + 3.1) / 0.9).clamp(0.0, 1.0);
        [
            0.576 + (0.200 - 0.576) * t,
            0.200 + (0.400 - 0.200) * t,
            0.918 + (0.502 - 0.918) * t,
            1.0,
        ]
    } else {
        let t = ((-3.1 - delta_e) / 0.9).clamp(0.0, 1.0);
        [
            0.576 + (0.882 - 0.576) * t,
            0.200 + (0.114 - 0.200) * t,
            0.918 + (0.282 - 0.918) * t,
            1.0,
        ]
    }
}

#[inline]
pub(super) const fn shapely_residue_rgba(res: Residue) -> [f32; 4] {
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
#[expect(
    clippy::cast_precision_loss,
    reason = "(code % 20) * 18 <= 342 is exact in f32"
)]
pub(super) fn state_3di_rgba(code: usize) -> [f32; 4] {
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
pub(super) const fn secondary_structure_rgba(ss: SecondaryStructure) -> [f32; 4] {
    match ss {
        SecondaryStructure::Helix => [0.95, 0.27, 0.58, 1.0],
        SecondaryStructure::Sheet => [0.98, 0.78, 0.15, 1.0],
        SecondaryStructure::Turn | SecondaryStructure::Loop => [0.18, 0.84, 0.76, 1.0],
    }
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Residue index <= 65535 < 2^24 is exact in IEEE-754 f32"
)]
pub(super) fn rainbow_n_to_c_rgba(r: usize, seq_len: usize) -> [f32; 4] {
    let denom = seq_len.saturating_sub(1).max(1) as f32;
    let t = ((r as f32) / denom).clamp(0.0, 1.0);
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

/// Decodes static surface bit from `RibbonVertex.flags`.
#[inline]
pub(super) const fn has_surface_flag(flags: u8) -> bool {
    (flags & VERTEX_FLAG_SURFACE) != 0
}

#[cfg(test)]
mod tests {
    use super::{
        ResidueTargetFlags, RibbonColorMode, RibbonStyleContext, SecondaryStructureSource,
        StructureRepMode, resolve_base_residue_rgba, resolve_residue_color_with_target,
    };
    use pvault_core::types::{CentroidCol0, LogoResidueCount, Residue, SecondaryStructure};
    use pvault_core::wire::WireColumnStat;

    fn sample_stat(
        col: u16,
        shannon_entropy_bits: f32,
        occupancy: f32,
        res: Residue,
    ) -> WireColumnStat {
        WireColumnStat {
            col_idx: CentroidCol0::new(col).unwrap_or(CentroidCol0::ZERO),
            dominant_residue: res,
            occupancy,
            shannon_entropy_bits,
            info_content_bits: 4.321_928 - shannon_entropy_bits,
            top_residues: [LogoResidueCount {
                residue: res,
                count: 10,
            }; 4],
        }
    }

    #[test]
    fn resolve_residue_color_uniform_ss_matches_slice_context_across_all_modes() {
        let stats = [
            sample_stat(0, 0.4, 0.95, Residue::W),
            sample_stat(1, 1.5, 0.70, Residue::D),
            sample_stat(2, 3.1, 0.50, Residue::K),
        ];
        let modes = [
            RibbonColorMode::ConservationEntropy,
            RibbonColorMode::SecondaryStructure,
            RibbonColorMode::RainbowNToC,
            RibbonColorMode::TargetSequenceMatch,
            RibbonColorMode::AiConfidencePlddt,
            RibbonColorMode::StructuralState3Di,
            RibbonColorMode::HydrophobicityKd,
            RibbonColorMode::ShapelyAminoAcid,
            RibbonColorMode::HydropathyWindow19,
            RibbonColorMode::ElectrostaticChargePh74,
            RibbonColorMode::SurfaceAggregationPropensity,
            RibbonColorMode::MutationalSensitivityDms,
            RibbonColorMode::LocalSuperpositionLddt,
            RibbonColorMode::ContactEntropy8A,
            RibbonColorMode::HotspotQuadrantHse,
        ];
        let ss_variants = [
            SecondaryStructure::Helix,
            SecondaryStructure::Sheet,
            SecondaryStructure::Turn,
            SecondaryStructure::Loop,
        ];
        let flag_variants = [
            ResidueTargetFlags::default(),
            ResidueTargetFlags::from_violated(true),
            ResidueTargetFlags::from_parts(false, super::super::TargetColumnClass::Gap),
            ResidueTargetFlags::from_parts(false, super::super::TargetColumnClass::Substitution),
        ];

        for &mode in &modes {
            for &ss in &ss_variants {
                for &flags in &flag_variants {
                    for &r in &[0usize, 1, 2, 250, 2000] {
                        let actual = resolve_residue_color_with_target(
                            r,
                            2001,
                            ss,
                            mode,
                            Some(&stats),
                            flags,
                        );
                        if flags.is_violated() {
                            assert_eq!(actual, [1.0, 0.22, 0.18, 1.0]);
                            continue;
                        }
                        let active_res = super::resolve_active_residue(&[], None, Some(&stats), r);
                        let single_res = [active_res];
                        let ss_slice = vec![ss; r + 1];
                        let col_entropy_mean_std = if mode == RibbonColorMode::HotspotQuadrantHse {
                            super::compute_col_entropy_mean_std(Some(&stats), None)
                        } else {
                            None
                        };
                        let slice_ctx = RibbonStyleContext {
                            seq_len: 2001,
                            mode,
                            rep_mode: StructureRepMode::Cartoon,
                            spatial_pooling_3d: false,
                            centroid_seq: &[],
                            active_seq: if r == 0 { &single_res } else { &[] },
                            ss_source: SecondaryStructureSource::Slice(&ss_slice),
                            col_stats: Some(&stats),
                            mapped_col_mask: None,
                            dms_scores: None,
                            violated_atoms: &[],
                            valid_target: None,
                            states_3di: None,
                            spatial_report: None,
                            col_entropy_mean_std,
                            plddt_per_res: None,
                            b_factor_per_res: None,
                            lddt_per_res: None,
                        };
                        let mut expected = resolve_base_residue_rgba(r, 0, flags, &slice_ctx);
                        if flags.is_target_gap() && mode != RibbonColorMode::TargetSequenceMatch {
                            expected = [
                                expected[0].mul_add(0.42, 0.32 * 0.58),
                                expected[1].mul_add(0.42, 0.38 * 0.58),
                                expected[2].mul_add(0.42, 0.48 * 0.58),
                                1.0,
                            ];
                        }
                        assert_eq!(actual, expected, "color mismatch for {mode:?} {ss:?} r={r}");
                    }
                }
            }
        }
    }
}
