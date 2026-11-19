//! `PROPKA-lite` 3D Desolvation & Coulombic Salt-Bridge `Delta pKa` Henderson-Hasselbalch
//! Isoelectric Point ($\text{pI}_{\text{3D}}$) Bisection Solver and Exact 17-Knot 3D Titration
//! Curve (`RM-116`, `INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`, `INV-PROPKA-EXACT-3D-CURVE-1`).

use super::dto::{CysRedoxState, HseSapInput, PropkaDomainSpec};
use super::exposure::ResidueHseFrame;
use super::is_mask_set;
use pvault_core::biophysics::AaComposition;
use pvault_core::types::Residue;

const TEN_POW_PLUS_025: f64 = 1.778_279_410_038_922_8;
const TEN_POW_MINUS_025: f64 = 0.562_341_325_190_349_1;
const TEN_POW_550: f64 = 3.162_277_660_168_379_5e5;
const TEN_POW_MINUS_550: f64 = 3.162_277_660_168_379e-6;

/// Exact `PROPKA-lite` 3D titration summary pairing the bisected 3D isoelectric point
/// (`pi_3d`, rounded to 2 decimal places) with the exact per-residue 17-knot Henderson-Hasselbalch
/// net charge curve across `pH 5.50..=9.50` (`step = 0.25 pH`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct Propka3dTitration {
    pub(super) pi_3d: f32,
    pub(super) charge_curve_ph55_95: [f32; 17],
}

fn eval_propka_3d_charge_curve_ph55_95(
    unshifted_comp: &AaComposition,
    shifted_acidic_ten_pkas: &[f64],
    shifted_basic_inv_ten_pkas: &[f64],
) -> [f32; 17] {
    let mut curve = unshifted_comp.compute_charge_curve_ph55_95_f64_including_termini();
    for &inv_ten_pka in shifted_basic_inv_ten_pkas {
        let mut ratio = TEN_POW_550 * inv_ten_pka;
        for q in &mut curve {
            *q += 1.0 / (1.0 + ratio);
            ratio *= TEN_POW_PLUS_025;
        }
    }
    for &ten_pka in shifted_acidic_ten_pkas {
        let mut ratio = ten_pka * TEN_POW_MINUS_550;
        for q in &mut curve {
            *q -= 1.0 / (1.0 + ratio);
            ratio *= TEN_POW_MINUS_025;
        }
    }
    core::array::from_fn(|k| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Bounded polypeptide net charge (|Z| <= 65,536) fits finite IEEE-754 f32"
        )]
        {
            curve[k] as f32
        }
    })
}

fn bisect_propka_3d_pi(
    unshifted_comp: &AaComposition,
    shifted_acidic_ten_pkas: &[f64],
    shifted_basic_inv_ten_pkas: &[f64],
) -> f32 {
    let mut lo = 0.0_f64;
    let mut hi = 14.0_f64;
    for _ in 0..14 {
        let mid = f64::midpoint(lo, hi);
        let ten_mid = 10.0_f64.powf(mid);
        let inv_ten_mid = 1.0 / ten_mid;
        let mut net_q =
            unshifted_comp.net_charge_from_ten_ph_f64_including_termini(ten_mid, inv_ten_mid);
        for &inv_ten_pka in shifted_basic_inv_ten_pkas {
            net_q += 1.0 / (1.0 + ten_mid * inv_ten_pka);
        }
        for &ten_pka in shifted_acidic_ten_pkas {
            net_q -= 1.0 / (1.0 + inv_ten_mid * ten_pka);
        }
        if net_q > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Isoelectric point in [0.0, 14.0] rounded to 2 decimal places fits finite IEEE-754 f32"
    )]
    {
        ((f64::midpoint(lo, hi) * 100.0).round() / 100.0) as f32
    }
}

/// Returns the canonical `ExPASy` / Bjellqvist et al. (1993) model sidechain `(pKa0, is_acid)`
/// for the 7 ionizable amino acids (`D, E, C, Y, H, K, R`), or `None` for non-ionizable residues.
#[inline]
#[must_use]
pub const fn bjellqvist_model_pka(res: Residue) -> Option<(f64, bool)> {
    match res {
        Residue::D => Some((4.05_f64, true)),
        Residue::E => Some((4.45_f64, true)),
        Residue::C => Some((9.00_f64, true)),
        Residue::Y => Some((10.00_f64, true)),
        Residue::H => Some((5.98_f64, false)),
        Residue::K => Some((10.00_f64, false)),
        Residue::R => Some((12.00_f64, false)),
        _ => None,
    }
}

/// Evaluates the exact `PROPKA-lite` per-residue sidechain `(pKa, is_acid, was_shifted)`
/// shared identically between [`compute_propka_lite_3d_titration`] and
/// [`super::exposure::compute_propka_lite_per_residue_pkas`].
#[inline]
pub(super) fn propka_lite_residue_pka(
    res: Residue,
    hse_up: u8,
    salt_bridges: u8,
    apply_3d_shift: bool,
    cys_state: Option<CysRedoxState>,
) -> Option<(f64, bool, bool)> {
    if matches!(
        cys_state,
        Some(CysRedoxState::DisulfideBridged | CysRedoxState::MetalCoordinated)
    ) {
        return None;
    }
    let (pka0, is_acid) = bjellqvist_model_pka(res)?;
    if !apply_3d_shift {
        return Some((pka0, is_acid, false));
    }
    let burial_excess = hse_up.saturating_sub(12);
    let n_salt = salt_bridges.min(2);
    if burial_excess == 0 && n_salt == 0 {
        return Some((pka0, is_acid, false));
    }
    let sign_q = if is_acid { -1.0_f64 } else { 1.0_f64 };
    let delta_burial = -sign_q * 0.08 * f64::from(burial_excess);
    let delta_salt = sign_q * 0.40 * f64::from(n_salt);
    let pka = (pka0 + delta_burial + delta_salt).clamp(1.50, 13.50);
    Some((pka, is_acid, true))
}

pub(super) fn compute_propka_lite_3d_titration(
    input: &HseSapInput<'_>,
    domain: PropkaDomainSpec<'_>,
    frames: &[ResidueHseFrame],
    structured_flags: &[bool],
    salt_bridges: &[u8],
    cys_states: &[Option<CysRedoxState>],
) -> Option<Propka3dTitration> {
    let seq = input.residues?;
    let len = frames.len().min(seq.len());
    let (atom_in_mature_mask, unmodeled_mature_residues) = match domain {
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

    let mut unshifted_comp = AaComposition::EMPTY;
    let mut shifted_acidic_ten_pkas = Vec::new();
    let mut shifted_basic_inv_ten_pkas = Vec::new();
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
        let apply_3d_shift = structured_flags.get(i).copied().unwrap_or(false)
            && !is_mask_set(input.quaternary_interface_mask, i);
        let Some((pka, is_acid, was_shifted)) = propka_lite_residue_pka(
            res,
            frames[i].up,
            salt_bridges.get(i).copied().unwrap_or(0),
            apply_3d_shift,
            cys_states.get(i).copied().flatten(),
        ) else {
            continue;
        };
        if was_shifted {
            if is_acid {
                shifted_acidic_ten_pkas.push(10.0_f64.powf(pka));
            } else {
                shifted_basic_inv_ten_pkas.push(10.0_f64.powf(-pka));
            }
        } else {
            unshifted_comp.add_residue(res);
        }
    }

    if !has_any_mature_residue {
        return None;
    }

    let pi_3d = bisect_propka_3d_pi(
        &unshifted_comp,
        &shifted_acidic_ten_pkas,
        &shifted_basic_inv_ten_pkas,
    );
    let charge_curve_ph55_95 = eval_propka_3d_charge_curve_ph55_95(
        &unshifted_comp,
        &shifted_acidic_ten_pkas,
        &shifted_basic_inv_ten_pkas,
    );
    Some(Propka3dTitration {
        pi_3d,
        charge_curve_ph55_95,
    })
}

/// Untruncated per-residue 3D `SAP-8Å`, Debye-Hückel `phi_15a`, `HSE-up`, and
/// `PROPKA-lite` per-residue `pKa` profile sharing the exact production `HSE` / `SAP` /
/// `PROPKA-lite` kernels without `MAX_REPORTED_HOTSPOTS` truncation or `1.50`-threshold censoring.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SurfaceSapPhiProfile {
    pub sap_scores: Vec<f32>,
    pub phi_15a: Vec<f32>,
    pub hse_up: Vec<u8>,
    pub structured_flags: Vec<bool>,
    pub sap_globular_flags: Vec<bool>,
    pub cys_states: Vec<Option<CysRedoxState>>,
    pub propka_lite_pkas: Vec<Option<f64>>,
}

/// Evaluates the untruncated per-residue `SAP-8Å`, `phi_15a`, `HSE-up`, cysteine redox
/// state, and `PROPKA-lite` `pKa` profile using the exact production `HseSapInput` pipeline.
#[must_use]
pub fn compute_surface_sap_and_phi_profile(input: &HseSapInput<'_>) -> SurfaceSapPhiProfile {
    let n = input.atoms.len();
    let Some(seq) = input.residues.filter(|s| !s.is_empty() && n > 0) else {
        return SurfaceSapPhiProfile::default();
    };
    let canon_gaps = pvault_core::types::canonicalize_polymer_gap_runs(input.polymer_gap_runs, n);
    let canon_input = HseSapInput {
        polymer_gap_runs: canon_gaps.as_ref(),
        ..*input
    };
    let input = &canon_input;
    let mut frames = super::exposure::build_hse_frames(input.atoms);
    super::exposure::accumulate_hse_and_coord_8a_unmapped(&mut frames);
    let cys_audit = super::cys_metal::audit_3d_cysteines(input, &frames);
    let has_metal_cys = cys_audit.metal_coordinated_cysteines_count > 0;
    let sap_phi = super::sap_electrostatics::compute_sap_and_phi_profile(
        input,
        seq,
        &frames,
        &cys_audit.per_residue_state,
        has_metal_cys,
    );
    let len = frames.len().min(seq.len());
    let mut propka_lite_pkas = Vec::with_capacity(len);
    for (i, &res) in seq.iter().take(len).enumerate() {
        let apply_3d_shift = sap_phi.structured_flags.get(i).copied().unwrap_or(false)
            && !is_mask_set(input.quaternary_interface_mask, i);
        let pka = propka_lite_residue_pka(
            res,
            frames[i].up,
            sap_phi.salt_bridges.get(i).copied().unwrap_or(0),
            apply_3d_shift,
            cys_audit.per_residue_state.get(i).copied().flatten(),
        )
        .map(|(v, _, _)| v);
        propka_lite_pkas.push(pka);
    }
    let hse_up = frames.iter().take(len).map(|f| f.up).collect();
    SurfaceSapPhiProfile {
        sap_scores: sap_phi.sap_scores[..len].to_vec(),
        phi_15a: sap_phi.phi_15a,
        hse_up,
        structured_flags: sap_phi.structured_flags,
        sap_globular_flags: sap_phi.sap_globular_flags,
        cys_states: cys_audit.per_residue_state,
        propka_lite_pkas,
    }
}

/// Convenience wrapper returning solely the per-residue `PROPKA-lite` predicted `pKa`
/// vector (`None` for non-ionizable residues or disulfide/metal-coordinated cysteines).
#[must_use]
pub fn compute_propka_lite_per_residue_pkas(input: &HseSapInput<'_>) -> Vec<Option<f64>> {
    compute_surface_sap_and_phi_profile(input).propka_lite_pkas
}
