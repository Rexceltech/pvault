//! Read-only `PROPKA-lite` per-residue `pKa` and `SAP-8Å` / Debye-Hückel `phi_15a` profile helpers
//! retained strictly for external scientific oracle evaluation (`pkad` and `jain2017`).

use super::dto::{CysRedoxState, HseSapInput};
use super::is_mask_set;
use pvault_core::types::Residue;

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

/// Evaluates the burial/salt-bridge `PROPKA-lite` per-residue sidechain `(pKa, is_acid, was_shifted)`
/// strictly for read-only `PKAD-2` external oracle benchmarking.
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

/// Untruncated per-residue 3D `SAP-8Å`, Debye-Hückel `phi_15a`, `HSE-up`, and
/// `PROPKA-lite` per-residue `pKa` profile retained strictly for read-only scientific oracles.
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
/// state, and `PROPKA-lite` `pKa` profile strictly for external scientific oracle evaluation
/// (`jain2017` and `pkad`). Never invoked on the production `pvault-audit` hot path.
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
/// vector (`None` for non-ionizable residues or disulfide/metal-coordinated cysteines)
/// strictly for read-only `PKAD-2` oracle evaluation.
#[must_use]
pub fn compute_propka_lite_per_residue_pkas(input: &HseSapInput<'_>) -> Vec<Option<f64>> {
    compute_surface_sap_and_phi_profile(input).propka_lite_pkas
}
