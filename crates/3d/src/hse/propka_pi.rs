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
        if matches!(
            cys_states.get(i).copied().flatten(),
            Some(CysRedoxState::DisulfideBridged | CysRedoxState::MetalCoordinated)
        ) {
            continue;
        }
        let Some((pka0, is_acid)) = (match res {
            Residue::D => Some((4.05_f64, true)),
            Residue::E => Some((4.45_f64, true)),
            Residue::C => Some((9.00_f64, true)),
            Residue::Y => Some((10.00_f64, true)),
            Residue::H => Some((5.98_f64, false)),
            Residue::K => Some((10.00_f64, false)),
            Residue::R => Some((12.00_f64, false)),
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
                let sign_q = if is_acid { -1.0_f64 } else { 1.0_f64 };
                let delta_burial = -sign_q * 0.08 * f64::from(burial_excess);
                let delta_salt = sign_q * 0.40 * f64::from(n_salt);
                let pka = (pka0 + delta_burial + delta_salt).clamp(1.50, 13.50);
                if is_acid {
                    shifted_acidic_ten_pkas.push(10.0_f64.powf(pka));
                } else {
                    shifted_basic_inv_ten_pkas.push(10.0_f64.powf(-pka));
                }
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
