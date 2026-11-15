//! `PROPKA-lite` 3D Desolvation & Coulombic Salt-Bridge `Delta pKa` Henderson-Hasselbalch
//! Isoelectric Point ($\text{pI}_{\text{3D}}$) Bisection Solver (`RM-116`,
//! `INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`).

use super::dto::{CysRedoxState, HseSapInput, PropkaDomainSpec};
use super::exposure::ResidueHseFrame;
use super::is_mask_set;
use pvault_core::types::Residue;

pub(super) fn compute_propka_lite_3d_pi(
    input: &HseSapInput<'_>,
    domain: PropkaDomainSpec<'_>,
    frames: &[ResidueHseFrame],
    structured_flags: &[bool],
    salt_bridges: &[u8],
    cys_states: &[Option<CysRedoxState>],
) -> Option<f32> {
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
