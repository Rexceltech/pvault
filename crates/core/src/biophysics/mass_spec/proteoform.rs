//! `E30` Exact Intact-Mass Proteoform Matcher, ESI `m/z` Charge-State Ladder, and
//! Fernández de la Mora (2000) Native-MS Holo-Complex Stoichiometry
//! (`pvault_core::biophysics::mass_spec::proteoform`, `INV-MS-PROTEOFORM-1..3`).

use super::{
    MassBasis, MassSpecError, NativeMsCofactorBindingSpec, ProteoformFormula, ProteoformModKind,
    positive_ion_mz,
};
use crate::biophysics::AaComposition;
use crate::biophysics::exact_mass::{
    ATOMIC_AVG_C_DA, ATOMIC_AVG_H_DA, ATOMIC_AVG_N_DA, ATOMIC_AVG_O_DA, ATOMIC_AVG_P_DA,
    ATOMIC_AVG_S_DA, ATOMIC_MONO_C_DA, ATOMIC_MONO_H_DA, ATOMIC_MONO_N_DA, ATOMIC_MONO_O_DA,
    ATOMIC_MONO_P_DA, ATOMIC_MONO_S_DA, DISULFIDE_BOND_H2_AVERAGE_DA, DISULFIDE_BOND_H2_MONO_DA,
    ElementalFormula, residue_dehydrated_atoms, round_mass_da_4dp,
};
use crate::types::{ConstructSpan1, Residue};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt::Write as _;

/// Maximum ranked proteoform matches returned on full REST / CLI / SDK / WASM surfaces.
pub const MAX_PROTEOFORM_MATCHES: usize = 16;
/// Maximum ranked proteoform matches retained on compacted MCP Buffer-2 inline responses.
pub const MAX_PROTEOFORM_MATCHES_MCP_INLINE: usize = 8;
/// Maximum denatured ESI `m/z` peaks emitted per ladder.
const MAX_DENATURED_ESI_PEAKS: usize = 32;
/// Maximum native ESI `m/z` peaks emitted per ladder.
const MAX_NATIVE_ESI_PEAKS: usize = 16;
/// Fernández de la Mora (2000) globular Rayleigh scaling prefactor: `z_R = 0.0778 * sqrt(M)`.
const RAYLEIGH_Z_PREFACTOR: f64 = 0.0778;
/// Canonical `delta_da` comparison tie-break epsilon (`1e-9 Da`).
const DELTA_TIE_EPS_DA: f64 = 1e-9;
/// Maximum sequence-bounded Met oxidation sites evaluated per proteoform state (`D6-H3`).
const MAX_PTM_OX_SITES: u16 = 32;
/// Maximum sequence-bounded Asn/Gln deamidation sites evaluated per unclipped state (`D6-H3`).
const MAX_PTM_DEAM_SITES: u16 = 16;

/// Single modification component entry inside a matched proteoform.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProteoformModEntryDto {
    pub kind: ProteoformModKind,
    pub count: u16,
}

/// Ranked intact-mass proteoform match returned by [`match_observed_intact_mass`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProteoformMatchDto {
    pub variant_code: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modifications: Vec<ProteoformModEntryDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clipped_span: Option<ConstructSpan1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_span: Option<ConstructSpan1>,
    pub theoretical_mass_da: f64,
    pub delta_da: f64,
    pub delta_ppm: f64,
    pub formula_hill: String,
}

/// Cohesive parameter struct for [`match_observed_intact_mass`] (`INV-MS-PROTEOFORM-2`).
#[derive(Copy, Clone, Debug)]
pub struct ProteoformMatchParams {
    pub observed_mass_da: f64,
    pub mass_basis: MassBasis,
    pub tolerance_da: f64,
    pub max_disulfides: u16,
    pub has_his_tag: bool,
    pub allow_met1_excision: bool,
}

/// Single positive-ion ESI `[M + zH]^(z+)` peak.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EsiPeakDto {
    pub charge_z: u16,
    pub mz: f64,
}

/// Denatured and native (Fernández de la Mora 2000 Rayleigh) ESI `m/z` charge-state envelopes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EsiChargeLadderDto {
    pub basic_site_count: u16,
    pub rayleigh_z_max: f64,
    pub denatured_peaks: Vec<EsiPeakDto>,
    pub native_peaks: Vec<EsiPeakDto>,
}

/// Single row in the Native-MS apo/holo complex stoichiometry table (`INV-MS-PROTEOFORM-3`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NativeMsComplexRowDto {
    pub label: String,
    pub oligomer_copies: u8,
    pub is_holo: bool,
    pub monoisotopic_mass_da: f64,
    pub average_mass_da: f64,
    pub native_z_center: u16,
    pub native_mz_center: f64,
}

/// Mutually exclusive N-terminal $\alpha$-amine modification state (`INV-MS-PROTEOFORM-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NTermAmineMod {
    None = 0,
    Acetyl = 1,
    Gluconoyl = 2,
    Phosphogluconoyl = 3,
    PyroGluQ = 4,
    PyroGluE = 5,
}

/// Compact internal survivor record stored inside the fixed-capacity top-`16` buffer so Hill
/// strings and `variant_code`s are allocated strictly for final winners (`INV-MS-PROTEOFORM-2`).
#[derive(Clone, Debug)]
struct RawProteoformCandidate {
    abs_delta_da: f64,
    delta_da: f64,
    theoretical_mass_da: f64,
    total_mod_count: u16,
    mods: [(ProteoformModKind, u16); 6],
    mod_len: usize,
    clipped_span: Option<ConstructSpan1>,
    retained_span: Option<ConstructSpan1>,
    formula: ProteoformFormula,
}

impl RawProteoformCandidate {
    fn mod_slice(&self) -> &[(ProteoformModKind, u16)] {
        &self.mods[..self.mod_len]
    }

    fn cmp_rank(&self, other: &Self) -> Ordering {
        let diff = self.abs_delta_da - other.abs_delta_da;
        if diff.abs() > DELTA_TIE_EPS_DA {
            return diff.total_cmp(&0.0);
        }
        self.total_mod_count
            .cmp(&other.total_mod_count)
            .then_with(|| self.mod_slice().cmp(other.mod_slice()))
            .then_with(|| self.clipped_span.cmp(&other.clipped_span))
    }

    fn same_identity(&self, other: &Self) -> bool {
        self.mod_slice() == other.mod_slice() && self.clipped_span == other.clipped_span
    }
}

/// Fixed-capacity (`<= MAX_PROTEOFORM_MATCHES`) sorted survivor table guaranteeing $O(1)$ heap.
struct TopKProteoformBuffer {
    items: Vec<RawProteoformCandidate>,
    cap: usize,
}

impl TopKProteoformBuffer {
    fn new(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap + 1),
            cap,
        }
    }

    fn worst_abs_delta(&self) -> f64 {
        if self.items.len() < self.cap {
            f64::INFINITY
        } else {
            self.items
                .last()
                .map_or(f64::INFINITY, |c| c.abs_delta_da + DELTA_TIE_EPS_DA)
        }
    }

    fn push(&mut self, cand: RawProteoformCandidate) {
        if self.items.iter().any(|e| e.same_identity(&cand)) {
            return;
        }
        let pos = self
            .items
            .binary_search_by(|probe| probe.cmp_rank(&cand))
            .unwrap_or_else(|i| i);
        if pos >= self.cap {
            return;
        }
        self.items.insert(pos, cand);
        if self.items.len() > self.cap {
            self.items.truncate(self.cap);
        }
    }
}

#[inline]
fn h2_delta_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => DISULFIDE_BOND_H2_AVERAGE_DA,
        MassBasis::Monoisotopic => DISULFIDE_BOND_H2_MONO_DA,
    }
}

#[inline]
fn ox_delta_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => ATOMIC_AVG_O_DA,
        MassBasis::Monoisotopic => ATOMIC_MONO_O_DA,
    }
}

#[inline]
fn deam_delta_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => ATOMIC_AVG_O_DA - ATOMIC_AVG_N_DA - ATOMIC_AVG_H_DA,
        MassBasis::Monoisotopic => ATOMIC_MONO_O_DA - ATOMIC_MONO_N_DA - ATOMIC_MONO_H_DA,
    }
}

#[inline]
fn acetyl_delta_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => 2.0 * ATOMIC_AVG_C_DA + 2.0 * ATOMIC_AVG_H_DA + ATOMIC_AVG_O_DA,
        MassBasis::Monoisotopic => {
            2.0 * ATOMIC_MONO_C_DA + 2.0 * ATOMIC_MONO_H_DA + ATOMIC_MONO_O_DA
        }
    }
}

#[inline]
fn pgluc_delta_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => {
            6.0 * ATOMIC_AVG_C_DA + 11.0 * ATOMIC_AVG_H_DA + 9.0 * ATOMIC_AVG_O_DA + ATOMIC_AVG_P_DA
        }
        MassBasis::Monoisotopic => {
            6.0 * ATOMIC_MONO_C_DA
                + 11.0 * ATOMIC_MONO_H_DA
                + 9.0 * ATOMIC_MONO_O_DA
                + ATOMIC_MONO_P_DA
        }
    }
}

#[inline]
fn pyro_max_loss_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => 2.0 * ATOMIC_AVG_H_DA + ATOMIC_AVG_O_DA,
        MassBasis::Monoisotopic => 2.0 * ATOMIC_MONO_H_DA + ATOMIC_MONO_O_DA,
    }
}

#[inline]
fn gluconoyl_delta_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => {
            6.0 * ATOMIC_AVG_C_DA + 10.0 * ATOMIC_AVG_H_DA + 6.0 * ATOMIC_AVG_O_DA
        }
        MassBasis::Monoisotopic => {
            6.0 * ATOMIC_MONO_C_DA + 10.0 * ATOMIC_MONO_H_DA + 6.0 * ATOMIC_MONO_O_DA
        }
    }
}

#[inline]
fn pyro_q_delta_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => -(3.0 * ATOMIC_AVG_H_DA + ATOMIC_AVG_N_DA),
        MassBasis::Monoisotopic => -(3.0 * ATOMIC_MONO_H_DA + ATOMIC_MONO_N_DA),
    }
}

#[inline]
fn n_term_mod_delta_for_basis(mode: NTermAmineMod, basis: MassBasis) -> f64 {
    match mode {
        NTermAmineMod::None => 0.0,
        NTermAmineMod::Acetyl => acetyl_delta_for_basis(basis),
        NTermAmineMod::Gluconoyl => gluconoyl_delta_for_basis(basis),
        NTermAmineMod::Phosphogluconoyl => pgluc_delta_for_basis(basis),
        NTermAmineMod::PyroGluQ => pyro_q_delta_for_basis(basis),
        NTermAmineMod::PyroGluE => -pyro_max_loss_for_basis(basis),
    }
}

#[inline]
fn lys_residue_mass_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => {
            6.0 * ATOMIC_AVG_C_DA + 12.0 * ATOMIC_AVG_H_DA + 2.0 * ATOMIC_AVG_N_DA + ATOMIC_AVG_O_DA
        }
        MassBasis::Monoisotopic => {
            6.0 * ATOMIC_MONO_C_DA
                + 12.0 * ATOMIC_MONO_H_DA
                + 2.0 * ATOMIC_MONO_N_DA
                + ATOMIC_MONO_O_DA
        }
    }
}

#[inline]
fn met_residue_mass_for_basis(basis: MassBasis) -> f64 {
    match basis {
        MassBasis::Average => {
            5.0 * ATOMIC_AVG_C_DA
                + 9.0 * ATOMIC_AVG_H_DA
                + ATOMIC_AVG_N_DA
                + ATOMIC_AVG_O_DA
                + ATOMIC_AVG_S_DA
        }
        MassBasis::Monoisotopic => {
            5.0 * ATOMIC_MONO_C_DA
                + 9.0 * ATOMIC_MONO_H_DA
                + ATOMIC_MONO_N_DA
                + ATOMIC_MONO_O_DA
                + ATOMIC_MONO_S_DA
        }
    }
}

/// Clamps continuous integer PTM bounds `[ceil(lo_f), floor(hi_f)]` into `[0, cap]`.
#[inline]
fn bounded_ptm_count_window(lo_f: f64, hi_f: f64, cap: u16) -> Option<(u16, u16)> {
    let cap_f = f64::from(cap);
    if !lo_f.is_finite() || !hi_f.is_finite() || hi_f < 0.0 || lo_f > cap_f {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "lo_f.ceil() is explicitly clamped into [0.0, cap <= 32] before casting to u16"
    )]
    let lo = lo_f.ceil().clamp(0.0, cap_f) as u16;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "hi_f.floor() is explicitly clamped into [0.0, cap <= 32] before casting to u16"
    )]
    let hi = hi_f.floor().clamp(0.0, cap_f) as u16;
    (lo <= hi).then_some((lo, hi))
}

/// Evaluates up to `MAX_PROTEOFORM_MATCHES` closest disulfide counts `n_ss` in `0..=cap_ss`
/// around `n_center = round((base_mass - obs) / delta_h2)` within `tolerance_da`, enforcing true
/// $O(1)$ work per base state (`INV-MS-PROTEOFORM-2`).
fn eval_bounded_disulfide_window<F>(
    base_formula: ProteoformFormula,
    cap_ss: u16,
    params: ProteoformMatchParams,
    buf: &mut TopKProteoformBuffer,
    mut build_candidate: F,
) where
    F: FnMut(u16, ProteoformFormula, f64, f64) -> RawProteoformCandidate,
{
    let base_mass = base_formula.mass_da(params.mass_basis);
    let delta_h2 = h2_delta_for_basis(params.mass_basis);
    let obs = params.observed_mass_da;
    let tol = params.tolerance_da.min(buf.worst_abs_delta());

    // M(n_ss) = base_mass - n_ss * delta_h2 in [obs - tol, obs + tol]
    // <=> n_ss in [(base_mass - obs - tol) / delta_h2, (base_mass - obs + tol) / delta_h2]
    let lo_f = ((base_mass - obs - tol) / delta_h2).ceil();
    let hi_f = ((base_mass - obs + tol) / delta_h2).floor();
    let cap_i64 = i64::from(cap_ss);
    if hi_f < 0.0 || lo_f > cap_i64 as f64 {
        return;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "lo_f/hi_f are explicitly clamped into [0, cap_ss <= 32767] before casting to i64"
    )]
    let lo = (lo_f.max(0.0) as i64).min(cap_i64);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "hi_f is explicitly clamped into [0, cap_ss <= 32767] before casting to i64"
    )]
    let hi = (hi_f.min(cap_i64 as f64) as i64).max(0);
    if lo > hi {
        return;
    }

    let center_f = ((base_mass - obs) / delta_h2).round();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "center_f is clamped to [lo, hi] subset of [0, 32767]"
    )]
    let center = (center_f.clamp(lo as f64, hi as f64)) as i64;

    // Expand symmetrically around `center` for at most `MAX_PROTEOFORM_MATCHES` integer offsets.
    let mut evaluated = 0usize;
    let mut offset = 0i64;
    while evaluated < MAX_PROTEOFORM_MATCHES {
        let mut any_in_range = false;
        let candidates = if offset == 0 {
            [Some(center), None]
        } else {
            [
                (center - offset >= lo).then_some(center - offset),
                (center + offset <= hi).then_some(center + offset),
            ]
        };
        for cand_i64 in candidates.into_iter().flatten() {
            any_in_range = true;
            if evaluated >= MAX_PROTEOFORM_MATCHES {
                break;
            }
            let Ok(n_ss) = u16::try_from(cand_i64) else {
                continue;
            };
            let h_loss = u32::from(n_ss) * 2;
            let Some(new_h) = base_formula.h.checked_sub(h_loss) else {
                continue;
            };
            let f = ProteoformFormula {
                h: new_h,
                ..base_formula
            };
            let theo = f.mass_da(params.mass_basis);
            let delta = obs - theo;
            if delta.abs() <= params.tolerance_da {
                let cand = build_candidate(n_ss, f, theo, delta);
                buf.push(cand);
            }
            evaluated += 1;
        }
        if !any_in_range {
            break;
        }
        offset += 1;
    }
}

fn apply_n_term_mod(f: ProteoformFormula, mode: NTermAmineMod) -> Option<ProteoformFormula> {
    match mode {
        NTermAmineMod::None => Some(f),
        // +C2H2O
        NTermAmineMod::Acetyl => Some(ProteoformFormula {
            c: f.c.checked_add(2)?,
            h: f.h.checked_add(2)?,
            o: f.o.checked_add(1)?,
            ..f
        }),
        // +C6H10O6 (Geoghegan et al., 1999)
        NTermAmineMod::Gluconoyl => Some(ProteoformFormula {
            c: f.c.checked_add(6)?,
            h: f.h.checked_add(10)?,
            o: f.o.checked_add(6)?,
            ..f
        }),
        // +C6H11O9P (Geoghegan et al., 1999)
        NTermAmineMod::Phosphogluconoyl => Some(ProteoformFormula {
            c: f.c.checked_add(6)?,
            h: f.h.checked_add(11)?,
            o: f.o.checked_add(9)?,
            p: f.p.checked_add(1)?,
            ..f
        }),
        // -NH3
        NTermAmineMod::PyroGluQ => Some(ProteoformFormula {
            h: f.h.checked_sub(3)?,
            n: f.n.checked_sub(1)?,
            ..f
        }),
        // -H2O
        NTermAmineMod::PyroGluE => Some(ProteoformFormula {
            h: f.h.checked_sub(2)?,
            o: f.o.checked_sub(1)?,
            ..f
        }),
    }
}

fn build_ptm_mod_array(
    met1: bool,
    n_mod: NTermAmineMod,
    c_lys: bool,
    n_ss: u16,
    n_ox: u16,
    n_deam: u16,
) -> ([(ProteoformModKind, u16); 6], usize, u16) {
    let mut mods = [(ProteoformModKind::Unmodified, 0u16); 6];
    let mut len = 0usize;
    let mut total = 0u16;
    if met1 {
        mods[len] = (ProteoformModKind::Met1Excision, 1);
        len += 1;
        total += 1;
    }
    let n_kind = match n_mod {
        NTermAmineMod::None => None,
        NTermAmineMod::Acetyl => Some(ProteoformModKind::NTermAcetylation),
        NTermAmineMod::Gluconoyl => Some(ProteoformModKind::HisTagGluconoylation),
        NTermAmineMod::Phosphogluconoyl => Some(ProteoformModKind::HisTagPhosphogluconoylation),
        NTermAmineMod::PyroGluQ => Some(ProteoformModKind::NTermPyroGluFromQ),
        NTermAmineMod::PyroGluE => Some(ProteoformModKind::NTermPyroGluFromE),
    };
    if let Some(k) = n_kind {
        mods[len] = (k, 1);
        len += 1;
        total += 1;
    }
    if c_lys {
        mods[len] = (ProteoformModKind::CTermLysClip, 1);
        len += 1;
        total += 1;
    }
    if n_ss > 0 {
        mods[len] = (ProteoformModKind::DisulfideOxidation, n_ss);
        len += 1;
        total = total.saturating_add(n_ss);
    }
    if n_ox > 0 {
        mods[len] = (ProteoformModKind::MetOxidation, n_ox);
        len += 1;
        total = total.saturating_add(n_ox);
    }
    if n_deam > 0 {
        mods[len] = (ProteoformModKind::AsnGlnDeamidation, n_deam);
        len += 1;
        total = total.saturating_add(n_deam);
    }
    if len == 0 {
        mods[0] = (ProteoformModKind::Unmodified, 1);
        len = 1;
    }
    (mods, len, total)
}

fn collect_allowed_n_term_mods(
    eff_n_term: Residue,
    has_his_tag: bool,
) -> ([NTermAmineMod; 5], usize) {
    let mut n_mods = [NTermAmineMod::None; 5];
    let mut n_mod_cnt = 2usize;
    n_mods[0] = NTermAmineMod::None;
    n_mods[1] = NTermAmineMod::Acetyl;
    if has_his_tag {
        n_mods[n_mod_cnt] = NTermAmineMod::Gluconoyl;
        n_mod_cnt += 1;
        n_mods[n_mod_cnt] = NTermAmineMod::Phosphogluconoyl;
        n_mod_cnt += 1;
    }
    if eff_n_term == Residue::Q {
        n_mods[n_mod_cnt] = NTermAmineMod::PyroGluQ;
        n_mod_cnt += 1;
    } else if eff_n_term == Residue::E {
        n_mods[n_mod_cnt] = NTermAmineMod::PyroGluE;
        n_mod_cnt += 1;
    }
    (n_mods, n_mod_cnt)
}

fn apply_c_term_lys_clip(f_n: ProteoformFormula) -> Option<ProteoformFormula> {
    let ka = residue_dehydrated_atoms(Residue::K)?;
    let c = f_n.c.checked_sub(ka[0])?;
    if c == 0 {
        return None;
    }
    Some(ProteoformFormula {
        c,
        h: f_n.h.checked_sub(ka[1])?,
        n: f_n.n.checked_sub(ka[2])?,
        o: f_n.o.checked_sub(ka[3])?,
        ..f_n
    })
}

struct PtmSweepContext {
    met1: bool,
    n_mod: NTermAmineMod,
    c_lys: bool,
    cap_ss: u16,
    max_ox: u16,
    max_deam: u16,
}

fn sweep_ox_deam_disulfides(
    f_nc: ProteoformFormula,
    ctx: &PtmSweepContext,
    params: ProteoformMatchParams,
    buf: &mut TopKProteoformBuffer,
) {
    let base_mass = f_nc.mass_da(params.mass_basis);
    let d_ox = ox_delta_for_basis(params.mass_basis);
    let d_deam = deam_delta_for_basis(params.mass_basis);
    let max_ss_loss = f64::from(ctx.cap_ss) * h2_delta_for_basis(params.mass_basis);
    let obs = params.observed_mass_da;
    let tol = params.tolerance_da.min(buf.worst_abs_delta());
    // Exact integer window for n_ox in [0, ctx.max_ox] accounting for n_deam in [0, max_deam]
    // and n_ss in [0, cap_ss] (lossless completeness over the bounded <= 33 x 17 grid).
    let ox_lo_f = (obs - tol - base_mass - f64::from(ctx.max_deam) * d_deam) / d_ox;
    let ox_hi_f = (obs + tol - base_mass + max_ss_loss) / d_ox;
    let Some((ox_lo, ox_hi)) = bounded_ptm_count_window(ox_lo_f, ox_hi_f, ctx.max_ox) else {
        return;
    };

    for n_ox in ox_lo..=ox_hi {
        let Some(o_ox) = f_nc.o.checked_add(u32::from(n_ox)) else {
            continue;
        };
        let mass_ox = base_mass + f64::from(n_ox) * d_ox;
        let cur_tol = params.tolerance_da.min(buf.worst_abs_delta());
        let deam_lo_f = (obs - cur_tol - mass_ox) / d_deam;
        let deam_hi_f = (obs + cur_tol - mass_ox + max_ss_loss) / d_deam;
        let Some((deam_lo, deam_hi)) = bounded_ptm_count_window(deam_lo_f, deam_hi_f, ctx.max_deam)
        else {
            continue;
        };
        for n_deam in deam_lo..=deam_hi {
            // Deamidation: -NH3 + H2O = -N - H + O per site
            let (Some(h_d), Some(n_d), Some(o_d)) = (
                f_nc.h.checked_sub(u32::from(n_deam)),
                f_nc.n.checked_sub(u32::from(n_deam)),
                o_ox.checked_add(u32::from(n_deam)),
            ) else {
                continue;
            };
            let f_base = ProteoformFormula {
                h: h_d,
                n: n_d,
                o: o_d,
                ..f_nc
            };
            eval_bounded_disulfide_window(
                f_base,
                ctx.cap_ss,
                params,
                buf,
                |n_ss, f_final, theo, delta| {
                    let (mods, mod_len, total_mod_count) =
                        build_ptm_mod_array(ctx.met1, ctx.n_mod, ctx.c_lys, n_ss, n_ox, n_deam);
                    RawProteoformCandidate {
                        abs_delta_da: delta.abs(),
                        delta_da: delta,
                        theoretical_mass_da: theo,
                        total_mod_count,
                        mods,
                        mod_len,
                        clipped_span: None,
                        retained_span: None,
                        formula: f_final,
                    }
                },
            );
        }
    }
}

fn search_named_ptm_states(
    residues: &[Residue],
    comp: &AaComposition,
    full_formula: ElementalFormula,
    params: ProteoformMatchParams,
    buf: &mut TopKProteoformBuffer,
) {
    let seq_len = residues.len();
    let can_met1 = params.allow_met1_excision && seq_len > 1 && residues[0] == Residue::M;
    let met_total = comp.counts[Residue::M.as_usize()];
    let nq_total =
        comp.counts[Residue::N.as_usize()].saturating_add(comp.counts[Residue::Q.as_usize()]);
    let cap_ss = params
        .max_disulfides
        .min(comp.counts[Residue::C.as_usize()] / 2);
    let full_mass = ProteoformFormula::from(full_formula).mass_da(params.mass_basis);
    let met_mass = met_residue_mass_for_basis(params.mass_basis);
    let lys_mass = lys_residue_mass_for_basis(params.mass_basis);
    let d_ox = ox_delta_for_basis(params.mass_basis);
    let d_deam = deam_delta_for_basis(params.mass_basis);
    let max_ss_loss = f64::from(cap_ss) * h2_delta_for_basis(params.mass_basis);
    let obs = params.observed_mass_da;

    let met1_options: &[bool] = if can_met1 { &[false, true] } else { &[false] };
    for &met1 in met1_options {
        let rem_len = seq_len - usize::from(met1);
        let eff_n_term = residues[usize::from(met1)];
        let eff_met = met_total.saturating_sub(u16::from(met1));
        let max_ox = eff_met.min(MAX_PTM_OX_SITES);
        let can_c_lys = rem_len > 1 && residues[seq_len - 1] == Residue::K;
        let (n_mods, n_mod_cnt) = collect_allowed_n_term_mods(eff_n_term, params.has_his_tag);
        let c_lys_options: &[bool] = if can_c_lys { &[false, true] } else { &[false] };
        let mass_after_met1 = if met1 {
            full_mass - met_mass
        } else {
            full_mass
        };
        let mut base_after_met1_cache: Option<ProteoformFormula> = None;

        for &n_mod in &n_mods[..n_mod_cnt] {
            let eff_nq = nq_total.saturating_sub(u16::from(n_mod == NTermAmineMod::PyroGluQ));
            let max_deam = eff_nq.min(MAX_PTM_DEAM_SITES);
            let mass_after_n =
                mass_after_met1 + n_term_mod_delta_for_basis(n_mod, params.mass_basis);
            for &c_lys in c_lys_options {
                let approx_base_mass = if c_lys {
                    mass_after_n - lys_mass
                } else {
                    mass_after_n
                };
                // Lossless scalar pre-check (with 1e-6 Da FP associativity slack) before formula
                // materialization so unreachable (met1, n_mod, c_lys) branches cost zero struct work.
                let pre_tol = params.tolerance_da.min(buf.worst_abs_delta()) + 1e-6;
                let ox_lo_f =
                    (obs - pre_tol - approx_base_mass - f64::from(max_deam) * d_deam) / d_ox;
                let ox_hi_f = (obs + pre_tol - approx_base_mass + max_ss_loss) / d_ox;
                if bounded_ptm_count_window(ox_lo_f, ox_hi_f, max_ox).is_none() {
                    continue;
                }
                let base_after_met1 = if let Some(f) = base_after_met1_cache {
                    f
                } else {
                    let f = if met1 {
                        let Some(exc) = full_formula.with_met1_excised() else {
                            break;
                        };
                        ProteoformFormula::from(exc)
                    } else {
                        ProteoformFormula::from(full_formula)
                    };
                    base_after_met1_cache = Some(f);
                    f
                };
                let Some(f_n) = apply_n_term_mod(base_after_met1, n_mod) else {
                    continue;
                };
                let Some(f_nc) = (if c_lys {
                    apply_c_term_lys_clip(f_n)
                } else {
                    Some(f_n)
                }) else {
                    continue;
                };
                let ctx = PtmSweepContext {
                    met1,
                    n_mod,
                    c_lys,
                    cap_ss,
                    max_ox,
                    max_deam,
                };
                sweep_ox_deam_disulfides(f_nc, &ctx, params, buf);
            }
        }
    }
}

fn subtract_residue_from_formula(
    running: ProteoformFormula,
    removed: Residue,
) -> Option<ProteoformFormula> {
    let atoms = residue_dehydrated_atoms(removed)?;
    let carbon = running.c.checked_sub(atoms[0])?;
    if carbon == 0 {
        return None;
    }
    Some(ProteoformFormula {
        c: carbon,
        h: running.h.checked_sub(atoms[1])?,
        n: running.n.checked_sub(atoms[2])?,
        o: running.o.checked_sub(atoms[3])?,
        p: 0,
        s: running.s.checked_sub(atoms[4])?,
        se: running.se.checked_sub(atoms[5])?,
    })
}

fn clip_step_spans(
    seq_len: usize,
    clip_len: usize,
    from_n_term: bool,
) -> Option<(ConstructSpan1, ConstructSpan1, ProteoformModKind, u16)> {
    let (cs, ce, rs, re, kind) = if from_n_term {
        (
            1usize,
            clip_len,
            clip_len + 1,
            seq_len,
            ProteoformModKind::NTermProteolyticClip,
        )
    } else {
        (
            seq_len - clip_len + 1,
            seq_len,
            1usize,
            seq_len - clip_len,
            ProteoformModKind::CTermProteolyticClip,
        )
    };
    let clipped_span =
        ConstructSpan1::from_raw_1based(u16::try_from(cs).ok()?, u16::try_from(ce).ok()?)?;
    let retained_span =
        ConstructSpan1::from_raw_1based(u16::try_from(rs).ok()?, u16::try_from(re).ok()?)?;
    let k_u16 = u16::try_from(clip_len).ok()?;
    Some((clipped_span, retained_span, kind, k_u16))
}

fn build_clipped_ptm_mod_array(
    clip_kind: ProteoformModKind,
    clip_len: u16,
    met1: bool,
    n_mod: NTermAmineMod,
    n_ss: u16,
    n_ox: u16,
) -> ([(ProteoformModKind, u16); 6], usize, u16) {
    let mut mods = [(ProteoformModKind::Unmodified, 0u16); 6];
    let mut len = 0usize;
    let mut total = 1u16; // The proteolytic clip counts as 1 modification event
    mods[len] = (clip_kind, clip_len);
    len += 1;
    if met1 {
        mods[len] = (ProteoformModKind::Met1Excision, 1);
        len += 1;
        total = total.saturating_add(1);
    }
    let n_kind = match n_mod {
        NTermAmineMod::None => None,
        NTermAmineMod::Acetyl => Some(ProteoformModKind::NTermAcetylation),
        NTermAmineMod::Gluconoyl => Some(ProteoformModKind::HisTagGluconoylation),
        NTermAmineMod::Phosphogluconoyl => Some(ProteoformModKind::HisTagPhosphogluconoylation),
        NTermAmineMod::PyroGluQ => Some(ProteoformModKind::NTermPyroGluFromQ),
        NTermAmineMod::PyroGluE => Some(ProteoformModKind::NTermPyroGluFromE),
    };
    if let Some(k) = n_kind {
        mods[len] = (k, 1);
        len += 1;
        total = total.saturating_add(1);
    }
    if n_ss > 0 {
        mods[len] = (ProteoformModKind::DisulfideOxidation, n_ss);
        len += 1;
        total = total.saturating_add(n_ss);
    }
    if n_ox > 0 {
        mods[len] = (ProteoformModKind::MetOxidation, n_ox);
        len += 1;
        total = total.saturating_add(n_ox);
    }
    (mods, len, total)
}

#[derive(Copy, Clone)]
struct ClipStepEval {
    clipped_span: ConstructSpan1,
    retained_span: ConstructSpan1,
    clip_kind: ProteoformModKind,
    clip_len: u16,
    from_n_term: bool,
    rem_len: usize,
    cap_ss: u16,
    met_rem: u16,
}

fn evaluate_clipped_ptm_variants(
    residues: &[Residue],
    running: ProteoformFormula,
    running_mass: f64,
    step: ClipStepEval,
    params: ProteoformMatchParams,
    buf: &mut TopKProteoformBuffer,
) {
    let can_met1 = !step.from_n_term
        && params.allow_met1_excision
        && step.rem_len > 1
        && residues[0] == Residue::M;
    let met1_opts: &[bool] = if can_met1 { &[false, true] } else { &[false] };
    let d_ox = ox_delta_for_basis(params.mass_basis);
    let max_ss_loss = f64::from(step.cap_ss) * h2_delta_for_basis(params.mass_basis);
    let met_mass = met_residue_mass_for_basis(params.mass_basis);
    let obs = params.observed_mass_da;

    for &met1 in met1_opts {
        let base_m_mass = if met1 {
            running_mass - met_mass
        } else {
            running_mass
        };
        let eff_met = step.met_rem.saturating_sub(u16::from(met1));
        let max_ox = eff_met.min(MAX_PTM_OX_SITES);
        let eff_n_term = if step.from_n_term {
            residues[usize::from(step.clip_len)]
        } else {
            residues[usize::from(met1)]
        };
        let allow_his = !step.from_n_term && params.has_his_tag;
        let (n_mods, n_mod_cnt) = collect_allowed_n_term_mods(eff_n_term, allow_his);
        let mut base_m_cache: Option<ProteoformFormula> = None;

        for &n_mod in &n_mods[..n_mod_cnt] {
            let approx_base_mass =
                base_m_mass + n_term_mod_delta_for_basis(n_mod, params.mass_basis);
            let pre_tol = params.tolerance_da.min(buf.worst_abs_delta()) + 1e-6;
            let pre_ox_lo_f = (obs - pre_tol - approx_base_mass) / d_ox;
            let pre_ox_hi_f = (obs + pre_tol - approx_base_mass + max_ss_loss) / d_ox;
            if bounded_ptm_count_window(pre_ox_lo_f, pre_ox_hi_f, max_ox).is_none() {
                continue;
            }
            let base_m = if let Some(f) = base_m_cache {
                f
            } else {
                let f = if met1 {
                    let Some(sub) = subtract_residue_from_formula(running, Residue::M) else {
                        break;
                    };
                    sub
                } else {
                    running
                };
                base_m_cache = Some(f);
                f
            };
            let Some(f_n) = apply_n_term_mod(base_m, n_mod) else {
                continue;
            };
            let base_mass = f_n.mass_da(params.mass_basis);
            let cur_tol = params.tolerance_da.min(buf.worst_abs_delta());
            let ox_lo_f = (obs - cur_tol - base_mass) / d_ox;
            let ox_hi_f = (obs + cur_tol - base_mass + max_ss_loss) / d_ox;
            let Some((ox_lo, ox_hi)) = bounded_ptm_count_window(ox_lo_f, ox_hi_f, max_ox) else {
                continue;
            };
            for n_ox in ox_lo..=ox_hi {
                let Some(o_ox) = f_n.o.checked_add(u32::from(n_ox)) else {
                    continue;
                };
                let f_ox = ProteoformFormula { o: o_ox, ..f_n };
                eval_bounded_disulfide_window(
                    f_ox,
                    step.cap_ss,
                    params,
                    buf,
                    |n_ss, f_final, theo, delta| {
                        let (mods, mod_len, total_mod_count) = build_clipped_ptm_mod_array(
                            step.clip_kind,
                            step.clip_len,
                            met1,
                            n_mod,
                            n_ss,
                            n_ox,
                        );
                        RawProteoformCandidate {
                            abs_delta_da: delta.abs(),
                            delta_da: delta,
                            theoretical_mass_da: theo,
                            total_mod_count,
                            mods,
                            mod_len,
                            clipped_span: Some(step.clipped_span),
                            retained_span: Some(step.retained_span),
                            formula: f_final,
                        }
                    },
                );
            }
        }
    }
}

/// Runs a single $O(L)$ exact integer-decrement clipping sweep from either the N-terminus or
/// C-terminus, combining biologically compatible N-terminal PTMs (`-Met1` on C-clip, N-Ac,
/// His-tag gluconoylation on C-clip, pyroGlu) and Met oxidation under strict widened mass-envelope
/// bounds (`INV-MS-PROTEOFORM-2`, `D6-H3`).
fn scan_terminal_clipping(
    residues: &[Residue],
    full_formula: ElementalFormula,
    cys_total: u16,
    met_total: u16,
    from_n_term: bool,
    params: ProteoformMatchParams,
    buf: &mut TopKProteoformBuffer,
) {
    let seq_len = residues.len();
    if seq_len <= 1 {
        return;
    }
    let mut running = ProteoformFormula::from(full_formula);
    let mut cys_rem = cys_total;
    let mut met_rem = met_total;
    let delta_h2 = h2_delta_for_basis(params.mass_basis);
    let delta_ox = ox_delta_for_basis(params.mass_basis);
    let max_n_pos_da = if !from_n_term && params.has_his_tag {
        pgluc_delta_for_basis(params.mass_basis)
    } else {
        acetyl_delta_for_basis(params.mass_basis)
    };
    let pyro_loss_da = pyro_max_loss_for_basis(params.mass_basis);
    let met_mass_da = met_residue_mass_for_basis(params.mass_basis);

    for k in 1..seq_len {
        let removed_idx = if from_n_term { k - 1 } else { seq_len - k };
        let removed = residues[removed_idx];
        let Some(next_formula) = subtract_residue_from_formula(running, removed) else {
            break;
        };
        running = next_formula;
        if removed == Residue::C {
            cys_rem = cys_rem.saturating_sub(1);
        } else if removed == Residue::M {
            met_rem = met_rem.saturating_sub(1);
        }

        // Skip k == 1 when identical to named -Met1 or -LysC already evaluated.
        if k == 1
            && ((from_n_term && params.allow_met1_excision && removed == Residue::M)
                || (!from_n_term && removed == Residue::K))
        {
            continue;
        }

        let rem_len = seq_len - k;
        let running_mass = running.mass_da(params.mass_basis);
        let cur_tol = params.tolerance_da.min(buf.worst_abs_delta());
        let max_pos_ptm_da = max_n_pos_da + f64::from(met_rem.min(MAX_PTM_OX_SITES)) * delta_ox;
        if running_mass + max_pos_ptm_da < params.observed_mass_da - cur_tol {
            break;
        }

        let cap_ss = params.max_disulfides.min(cys_rem / 2);
        let can_met1_here =
            !from_n_term && params.allow_met1_excision && rem_len > 1 && residues[0] == Residue::M;
        let can_pyro_here = if from_n_term {
            matches!(residues[k], Residue::Q | Residue::E)
        } else {
            matches!(residues[0], Residue::Q | Residue::E)
                || (can_met1_here && matches!(residues[1], Residue::Q | Residue::E))
        };
        let max_neg_ptm_da = if can_met1_here { met_mass_da } else { 0.0 }
            + if can_pyro_here { pyro_loss_da } else { 0.0 }
            + f64::from(cap_ss) * delta_h2;
        if running_mass - max_neg_ptm_da > params.observed_mass_da + cur_tol {
            continue;
        }

        let Some((clipped_span, retained_span, clip_kind, clip_len)) =
            clip_step_spans(seq_len, k, from_n_term)
        else {
            continue;
        };

        let step = ClipStepEval {
            clipped_span,
            retained_span,
            clip_kind,
            clip_len,
            from_n_term,
            rem_len,
            cap_ss,
            met_rem,
        };
        evaluate_clipped_ptm_variants(residues, running, running_mass, step, params, buf);
    }
}

#[inline]
fn push_u16_decimal(out: &mut String, mut val: u16) {
    let mut digits = [0u8; 5];
    let mut idx = digits.len();
    loop {
        idx -= 1;
        digits[idx] = b'0' + u8::try_from(val % 10).unwrap_or(0);
        val /= 10;
        if val == 0 {
            break;
        }
    }
    for &b in &digits[idx..] {
        out.push(char::from(b));
    }
}

fn format_variant_code(cand: &RawProteoformCandidate) -> String {
    let mut out = String::with_capacity(48);
    for (idx, &(kind, count)) in cand.mod_slice().iter().enumerate() {
        if idx > 0 {
            out.push('/');
        }
        match kind {
            ProteoformModKind::NTermProteolyticClip | ProteoformModKind::CTermProteolyticClip => {
                out.push_str(kind.short_code());
                if let Some(span) = cand.clipped_span {
                    out.push('(');
                    push_u16_decimal(&mut out, span.start_1based());
                    out.push_str("..");
                    push_u16_decimal(&mut out, span.end_1based());
                    out.push(')');
                }
            }
            ProteoformModKind::DisulfideOxidation => {
                out.push('-');
                push_u16_decimal(&mut out, count);
                out.push_str("SS");
            }
            ProteoformModKind::MetOxidation => {
                if count == 1 {
                    out.push_str("+Ox");
                } else {
                    out.push('+');
                    push_u16_decimal(&mut out, count);
                    out.push_str("Ox");
                }
            }
            ProteoformModKind::AsnGlnDeamidation => {
                if count == 1 {
                    out.push_str("+Deam");
                } else {
                    out.push('+');
                    push_u16_decimal(&mut out, count);
                    out.push_str("Deam");
                }
            }
            _ => out.push_str(kind.short_code()),
        }
    }
    out
}

/// Deterministic inverse intact-mass proteoform matcher (`INV-MS-PROTEOFORM-1`, `INV-MS-PROTEOFORM-2`).
///
/// Searches exact stoichiometric PTM combinations and $O(L)$ N-/C-terminal proteolytic truncations
/// in bounded $O(L)$ worst-case time and $O(1)$ heap, returning `<= 16` matches ranked by
/// `|delta_da|` ascending, then fewest modifications, then canonical modification tuple order.
pub fn match_observed_intact_mass(
    residues: &[Residue],
    params: ProteoformMatchParams,
) -> Result<Vec<ProteoformMatchDto>, MassSpecError> {
    if residues.is_empty() {
        return Err(MassSpecError::EmptySequence);
    }
    let comp = AaComposition::from_residues(residues);
    let full_formula =
        ElementalFormula::from_composition(&comp).ok_or(MassSpecError::FormulaOverflow)?;
    let cys_total = comp.counts[Residue::C.as_usize()];
    let met_total = comp.counts[Residue::M.as_usize()];

    let mut buf = TopKProteoformBuffer::new(MAX_PROTEOFORM_MATCHES);
    search_named_ptm_states(residues, &comp, full_formula, params, &mut buf);
    scan_terminal_clipping(
        residues,
        full_formula,
        cys_total,
        met_total,
        true,
        params,
        &mut buf,
    );
    scan_terminal_clipping(
        residues,
        full_formula,
        cys_total,
        met_total,
        false,
        params,
        &mut buf,
    );

    let out = buf
        .items
        .into_iter()
        .map(|cand| {
            let variant_code = format_variant_code(&cand);
            let modifications = cand
                .mod_slice()
                .iter()
                .map(|&(kind, count)| ProteoformModEntryDto { kind, count })
                .collect();
            let delta_ppm = if cand.theoretical_mass_da > 0.0 {
                let raw_ppm = (cand.delta_da / cand.theoretical_mass_da) * 1e6;
                let rounded = (raw_ppm * 100.0).round() / 100.0;
                if rounded == 0.0 { 0.0 } else { rounded }
            } else {
                0.0
            };
            ProteoformMatchDto {
                variant_code,
                modifications,
                clipped_span: cand.clipped_span,
                retained_span: cand.retained_span,
                theoretical_mass_da: round_mass_da_4dp(cand.theoretical_mass_da),
                delta_da: round_mass_da_4dp(cand.delta_da),
                delta_ppm,
                formula_hill: cand.formula.to_hill_string(),
            }
        })
        .collect();
    Ok(out)
}

/// Computes Fernández de la Mora (2000) Rayleigh maximum folded charge `z_R = 0.0778 * sqrt(M)`.
#[inline]
#[must_use]
pub(super) fn rayleigh_z_max(neutral_mass_da: f64) -> f64 {
    if !neutral_mass_da.is_finite() || neutral_mass_da <= 0.0 {
        return 1.0;
    }
    (RAYLEIGH_Z_PREFACTOR * neutral_mass_da.sqrt()).max(1.0)
}

/// Computes bounded denatured and native positive-ion ESI `[M + zH]^(z+)` charge-state envelopes
/// (`INV-MS-PROTEOFORM-3`).
#[must_use]
pub fn compute_esi_charge_ladder(neutral_mass_da: f64, comp: &AaComposition) -> EsiChargeLadderDto {
    let basic_sites = 1u16
        .saturating_add(comp.counts[Residue::K.as_usize()])
        .saturating_add(comp.counts[Residue::R.as_usize()])
        .saturating_add(comp.counts[Residue::H.as_usize()]);

    // Denatured envelope: bounded window over 1..=z_max_denatured centered near 0.70 * basic_sites
    // and targeting detector range (~400..4000 m/z) for proteins.
    let z_max_raw = basic_sites.max(1);
    let z_min_raw = if neutral_mass_da <= 4_000.0 {
        1u16
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "neutral_mass_da / 4000.0 is positive and clamped to u16::MAX"
        )]
        let by_mz = (neutral_mass_da / 4_000.0)
            .ceil()
            .clamp(1.0, f64::from(u16::MAX)) as u16;
        let by_basic = (basic_sites / 4).max(1);
        by_mz.max(by_basic).min(z_max_raw)
    };
    let (den_lo, den_hi) = bound_charge_window(
        z_min_raw,
        z_max_raw,
        ((u32::from(basic_sites) * 7) / 10).max(1),
        MAX_DENATURED_ESI_PEAKS,
    );
    let denatured_peaks: Vec<EsiPeakDto> = (den_lo..=den_hi)
        .map(|z| EsiPeakDto {
            charge_z: z,
            mz: positive_ion_mz(neutral_mass_da, z),
        })
        .collect();

    // Native folded envelope: Fernández de la Mora (2000) z_R = 0.0778 * sqrt(M), spanning
    // [max(1, floor(0.65 * z_R)), max(1, ceil(z_R))].
    let zr = rayleigh_z_max(neutral_mass_da);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Rayleigh charge z_R for <=16,384 aa is <= 160 and clamped into [1, u16::MAX]"
    )]
    let nat_lo_raw = (0.65 * zr).floor().clamp(1.0, f64::from(u16::MAX)) as u16;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Rayleigh charge z_R for <=16,384 aa is <= 160 and clamped into [1, u16::MAX]"
    )]
    let nat_hi_raw = zr.ceil().clamp(1.0, f64::from(u16::MAX)) as u16;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0.82 * z_R is positive and clamped into [1, u16::MAX]"
    )]
    let nat_center = u32::from((0.82 * zr).round().clamp(1.0, f64::from(u16::MAX)) as u16);
    let (nat_lo, nat_hi) = bound_charge_window(
        nat_lo_raw.min(nat_hi_raw),
        nat_hi_raw,
        nat_center,
        MAX_NATIVE_ESI_PEAKS,
    );
    let native_peaks: Vec<EsiPeakDto> = (nat_lo..=nat_hi)
        .map(|z| EsiPeakDto {
            charge_z: z,
            mz: positive_ion_mz(neutral_mass_da, z),
        })
        .collect();

    let zr_rounded = (zr * 100.0).round() / 100.0;
    EsiChargeLadderDto {
        basic_site_count: basic_sites,
        rayleigh_z_max: zr_rounded,
        denatured_peaks,
        native_peaks,
    }
}

fn bound_charge_window(lo: u16, hi: u16, center: u32, max_count: usize) -> (u16, u16) {
    let span = usize::from(hi.saturating_sub(lo)) + 1;
    if span <= max_count {
        return (lo, hi);
    }
    let half = u32::try_from(max_count / 2).unwrap_or(8);
    let max_span = u32::try_from(max_count.saturating_sub(1)).unwrap_or(15);
    let c = center.clamp(u32::from(lo), u32::from(hi));
    let mut start = c.saturating_sub(half).max(u32::from(lo));
    let mut end = start.saturating_add(max_span).min(u32::from(hi));
    if end.saturating_sub(start) < max_span {
        start = end.saturating_sub(max_span).max(u32::from(lo));
        end = start.saturating_add(max_span).min(u32::from(hi));
    }
    (
        u16::try_from(start).unwrap_or(lo),
        u16::try_from(end).unwrap_or(hi),
    )
}

/// Computes the Native-MS apo and holo oligomer stoichiometry table (`1x` monomer plus `kx`
/// oligomer when `oligomer_copies > 1`, each with apo and optional holo complex mass + Rayleigh
/// center `m/z`; `INV-MS-PROTEOFORM-3`).
#[must_use]
pub fn compute_native_ms_stoichiometry(
    monomer_formula: ElementalFormula,
    oligomer_copies: u8,
    cofactors: &[NativeMsCofactorBindingSpec],
) -> Vec<NativeMsComplexRowDto> {
    let copies = oligomer_copies.clamp(1, super::MAX_MS_OLIGOMER_COPIES);
    let mono_1 = monomer_formula.monoisotopic_mass_da();
    let avg_1 = monomer_formula.average_mass_da();

    let (cof_mono_per_monomer, cof_avg_per_monomer, cof_label) = if cofactors.is_empty() {
        (0.0, 0.0, String::new())
    } else {
        let mut cm = 0.0;
        let mut ca = 0.0;
        let mut desc = String::new();
        for (i, spec) in cofactors.iter().enumerate() {
            let n = f64::from(spec.copies_per_monomer);
            cm += n * spec.kind.monoisotopic_mass_da();
            ca += n * spec.kind.average_mass_da();
            if i > 0 {
                desc.push('+');
            }
            if spec.copies_per_monomer > 1 {
                let _ = write!(
                    desc,
                    "{}{}",
                    spec.copies_per_monomer,
                    spec.kind.display_label()
                );
            } else {
                desc.push_str(spec.kind.display_label());
            }
        }
        (cm, ca, desc)
    };

    let build_row = |label: String, n_copies: u8, is_holo: bool, mono: f64, avg: f64| {
        let zr = rayleigh_z_max(avg);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Native Rayleigh center charge is positive and clamped to [1, u16::MAX]"
        )]
        let z_center = (0.82 * zr).round().clamp(1.0, f64::from(u16::MAX)) as u16;
        NativeMsComplexRowDto {
            label,
            oligomer_copies: n_copies,
            is_holo,
            monoisotopic_mass_da: round_mass_da_4dp(mono),
            average_mass_da: round_mass_da_4dp(avg),
            native_z_center: z_center,
            native_mz_center: positive_ion_mz(avg, z_center),
        }
    };

    let mut rows = Vec::with_capacity(4);
    rows.push(build_row(
        "Apo Monomer (1x)".to_owned(),
        1,
        false,
        mono_1,
        avg_1,
    ));
    if !cofactors.is_empty() {
        rows.push(build_row(
            format!("Holo Monomer (1x + {cof_label})"),
            1,
            true,
            mono_1 + cof_mono_per_monomer,
            avg_1 + cof_avg_per_monomer,
        ));
    }
    if copies > 1 {
        let k = f64::from(copies);
        let oligo_name = oligomer_name(copies);
        rows.push(build_row(
            format!("Apo {oligo_name} ({copies}x)"),
            copies,
            false,
            k * mono_1,
            k * avg_1,
        ));
        if !cofactors.is_empty() {
            rows.push(build_row(
                format!("Holo {oligo_name} ({copies}x + {copies}x[{cof_label}])"),
                copies,
                true,
                k * (mono_1 + cof_mono_per_monomer),
                k * (avg_1 + cof_avg_per_monomer),
            ));
        }
    }
    rows
}

const fn oligomer_name(copies: u8) -> &'static str {
    match copies {
        1 => "Monomer",
        2 => "Dimer",
        3 => "Trimer",
        4 => "Tetramer",
        5 => "Pentamer",
        6 => "Hexamer",
        7 => "Heptamer",
        8 => "Octamer",
        9 => "Nonamer",
        10 => "Decamer",
        11 => "Undecamer",
        12 => "Dodecamer",
        _ => "Oligomer",
    }
}
