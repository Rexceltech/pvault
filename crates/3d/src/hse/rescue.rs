//! 3D Surface Solubilization & Crystallization Rescue (`INV-CONSTRUCT-RESCUE-3D-1`):
//! `E16` `PROSS` Evolutionarily Tolerated Surface-Solubilizing Mutations (Goldenzweig et al., 2016)
//! and `E18` `SERp` Surface-Entropy Reduction Crystallization Patches (Derewenda 2004/2011;
//! Trevino & Derewenda 2007).

use super::dto::{
    CysRedoxState, HOTSPOT_HSE_UP_THRESHOLD, HotspotQuadrant, MAX_REPORTED_PROSS_MUTATIONS,
    MAX_REPORTED_SERP_PATCHES, PerResidue3dQuality, ProssRescueMutationDto,
    ResidueEvolutionaryPrior, ResidueSpatialHotspot, SAP_8A_PATCH_THRESHOLD,
    SERP_MAX_EXP_BFACTOR_Z, SERP_MAX_EXP_HALF_BFACTOR, SERP_MIN_PLDDT,
    SURFACE_LIABILITY_HSE_UP_MAX, SerpPatchDto, compute_experimental_bfactor_z_scores,
};
use super::exposure::is_peptide_window_contiguous;
use crate::dssp::compute_dssp_secondary_structure_with_gaps;
use crate::math::{cross, dist_sq, dot, sub};
use crate::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX, dihedral_angle};
use pvault_core::BLACK_MOULD_SHIFTED_HYDROPHOBICITY;
use pvault_core::types::{
    PolymerGapRun, Residue, canonicalize_polymer_gap_runs, has_gap_run_at_slice,
};

/// Closed domain filter enabling Goldenzweig et al. (2016) `PROSS` backbone-strain protection
/// (protecting positive-$\phi$ Glycine residues whose left-handed backbone conformation is
/// sterically forbidden to $C_\beta$-bearing L-amino acids; `INV-LANE1-PROSS-SAP-4`).
#[derive(Copy, Clone, Debug, Default)]
pub enum ProssBackboneFilter<'a> {
    /// Legacy callers without backbone coordinates; positive-$\phi$ Glycine check is skipped.
    #[default]
    Unconstrained,
    /// Backbone coordinates and polymer gap descriptors for exact `phi_i = dihedral(C[i-1], N[i], CA[i], C[i])` evaluation.
    BackboneAtoms {
        atoms: &'a [BackboneResidueAtoms],
        gap_runs: &'a [PolymerGapRun],
    },
}

#[inline]
const fn is_finite_xyz(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn is_positive_phi_glycine_canonical(
    atoms: &[BackboneResidueAtoms],
    idx: usize,
    residue: Residue,
    canon_gaps: &[PolymerGapRun],
) -> bool {
    if residue != Residue::G || idx == 0 || idx >= atoms.len() {
        return false;
    }
    if has_gap_run_at_slice(canon_gaps, idx) {
        return false;
    }
    let prev = &atoms[idx - 1];
    let curr = &atoms[idx];
    if !is_finite_xyz(prev.c)
        || !is_finite_xyz(curr.n)
        || !is_finite_xyz(curr.ca)
        || !is_finite_xyz(curr.c)
    {
        return false;
    }
    if dist_sq(prev.c, curr.n) > PEPTIDE_BREAK_C_N_DIST_SQ_MAX {
        return false;
    }
    let b1 = sub(curr.ca, curr.n);
    let b0 = sub(prev.c, curr.n);
    let b2 = sub(curr.c, curr.ca);
    let n1 = cross(b0, b1);
    let n2 = cross(b1, b2);
    if dot(n1, n1) <= 1e-6 || dot(n2, n2) <= 1e-6 {
        return false;
    }
    let phi = dihedral_angle(prev.c, curr.n, curr.ca, curr.c);
    phi.is_finite() && phi > 0.0
}

/// Returns `true` iff `residue == Residue::G` at 0-based `idx` occupies a positive-$\phi$
/// left-handed Ramachandran conformation (`phi_i = dihedral(C[i-1], N[i], CA[i], C[i]) > 0`)
/// on a peptide-contiguous finite backbone triad (`Goldenzweig et al. 2016`; `INV-LANE1-PROSS-SAP-4`).
///
/// Canonicalizes `gap_runs` at the public boundary (zero-allocation when already canonical) and
/// fails closed (`false`) at chain termini (`idx == 0`), across `PolymerGapRun` or physical peptide
/// breaks, or on non-finite/collinear coordinates.
#[inline]
#[must_use]
pub fn is_positive_phi_glycine(
    atoms: &[BackboneResidueAtoms],
    idx: usize,
    residue: Residue,
    gap_runs: &[PolymerGapRun],
) -> bool {
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, atoms.len());
    is_positive_phi_glycine_canonical(atoms, idx, residue, canon_gaps.as_ref())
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

/// Proposes all ranked evolutionarily tolerated surface-solubilizing point mutations (`E16`,
/// Goldenzweig et al. 2016 PROSS) without applying the [`MAX_REPORTED_PROSS_MUTATIONS`] cap,
/// enforcing [`ProssBackboneFilter`] (positive-$\phi$ Glycine backbone-strain protection) when
/// backbone coordinates are provided (`INV-LANE1-PROSS-SAP-4`).
#[must_use]
pub fn propose_pross_surface_rescue_ranked_with_filter(
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    backbone_filter: ProssBackboneFilter<'_>,
) -> Vec<ProssRescueMutationDto> {
    let n = hotspots.len().min(priors.len());
    let canon_gaps = match backbone_filter {
        ProssBackboneFilter::Unconstrained => None,
        ProssBackboneFilter::BackboneAtoms { atoms, gap_runs } => {
            Some(canonicalize_polymer_gap_runs(gap_runs, atoms.len()))
        }
    };
    let mut proposals = Vec::new();

    for i in 0..n {
        let spot = &hotspots[i];
        let prior = &priors[i];
        let Some(construct_pos) = prior.construct_pos else {
            continue;
        };
        let is_pos_phi_gly = match (backbone_filter, canon_gaps.as_deref()) {
            (ProssBackboneFilter::BackboneAtoms { atoms, .. }, Some(gaps)) => {
                is_positive_phi_glycine_canonical(
                    atoms,
                    usize::from(spot.residue_idx),
                    prior.wt_residue,
                    gaps,
                )
            }
            _ => false,
        };
        let qualifies_sap = spot.sap_8a >= SAP_8A_PATCH_THRESHOLD
            || (is_surface_hydrophobic_wt(prior.wt_residue) && spot.sap_8a >= 0.45);
        if !prior.has_msa_coverage
            || prior.is_protected_site
            || is_pos_phi_gly
            || prior.occupancy < 0.75
            || spot.hse_up > SURFACE_LIABILITY_HSE_UP_MAX
            || !qualifies_sap
            || matches!(
                spot.cys_redox_state,
                Some(CysRedoxState::DisulfideBridged | CysRedoxState::MetalCoordinated)
            )
        {
            continue;
        }

        let wt_idx = prior.wt_residue.as_usize();
        if wt_idx >= 20 {
            continue;
        }
        let bm_wt = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[wt_idx];
        let exposure = (1.0 - f32::from(spot.hse_up) / 14.0).max(0.0);
        if exposure <= 0.0 {
            continue;
        }

        let mut best_target: Option<(Residue, f32, u8, f32)> = None;
        for &target_res in &PROSS_SOLUBILIZING_TARGETS {
            if target_res == prior.wt_residue {
                continue;
            }
            let t_idx = target_res.as_usize();
            let log2_odds = prior.aa_log2_odds[t_idx];
            let freq_pct = prior.aa_freq_pct[t_idx];
            if !log2_odds.is_finite() || log2_odds < 0.0 || freq_pct < 5 {
                continue;
            }
            let bm_target = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[t_idx];
            let delta_sap = ((exposure * (bm_target - bm_wt)) * 1000.0).round() / 1000.0;
            if delta_sap > -0.15 {
                continue;
            }
            let is_better = best_target.is_none_or(|(_, best_odds, best_freq, best_delta)| {
                log2_odds
                    .total_cmp(&best_odds)
                    .then_with(|| freq_pct.cmp(&best_freq))
                    .then_with(|| best_delta.total_cmp(&delta_sap))
                    .is_gt()
            });
            if is_better {
                best_target = Some((target_res, log2_odds, freq_pct, delta_sap));
            }
        }

        if let Some((target_res, log2_odds, freq_pct, direct_delta_sap)) = best_target {
            proposals.push(ProssRescueMutationDto {
                position_1based: construct_pos,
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
    proposals
}

/// Proposes all ranked evolutionarily tolerated surface-solubilizing point mutations (`E16`,
/// Goldenzweig et al. 2016 PROSS) without applying the [`MAX_REPORTED_PROSS_MUTATIONS`] cap,
/// enabling downstream cumulative Bjellqvist colloidal charge/`pI` filtering
/// (`INV-D2-PROSS-COLLOIDAL-GUARD-6`) to evaluate the complete ranked pool before truncation.
#[must_use]
pub fn propose_pross_surface_rescue_ranked(
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
) -> Vec<ProssRescueMutationDto> {
    propose_pross_surface_rescue_ranked_with_filter(
        hotspots,
        priors,
        ProssBackboneFilter::Unconstrained,
    )
}

/// Proposes evolutionarily tolerated surface-solubilizing point mutations (`E16`, Goldenzweig et al.
/// 2016 PROSS) with explicit [`ProssBackboneFilter`] protection, truncated to
/// [`MAX_REPORTED_PROSS_MUTATIONS`] (`6`).
#[must_use]
pub fn propose_pross_surface_rescue_with_filter(
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    backbone_filter: ProssBackboneFilter<'_>,
) -> Vec<ProssRescueMutationDto> {
    let mut proposals =
        propose_pross_surface_rescue_ranked_with_filter(hotspots, priors, backbone_filter);
    proposals.truncate(MAX_REPORTED_PROSS_MUTATIONS);
    proposals
}

/// Proposes evolutionarily tolerated surface-solubilizing point mutations (`E16`, Goldenzweig et al.
/// 2016 PROSS) at solvent-exposed hydrophobic aggregation patches (`SAP-8Å >= 1.25`, `HSE-up <= 12`),
/// truncated to [`MAX_REPORTED_PROSS_MUTATIONS`] (`6`).
#[must_use]
pub fn propose_pross_surface_rescue(
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
) -> Vec<ProssRescueMutationDto> {
    propose_pross_surface_rescue_with_filter(hotspots, priors, ProssBackboneFilter::Unconstrained)
}

#[inline]
const fn is_serp_high_entropy_residue(res: Residue) -> bool {
    matches!(res, Residue::K | Residue::E | Residue::Q)
}

/// Conserved Muyldermans (2013) *Annu. Rev. Biochem.* 82:775–797 camelid VHH FR2 hallmark motif
/// length (`W[FYV]RQ.PG[KQ][EQ]R.[FGLW]`, anchored on conserved Ig-VH `Trp36` at offset `0`).
const VHH_FR2_MOTIF_LEN: usize = 12;
/// 0-based offsets from `Trp36` for the 4 camelid VHH FR2 hydrophilic hallmark residues
/// (Kabat positions `37`, `44`, `45`, `47`; `INV-S3A-VHH-FR2-2`).
const VHH_FR2_HALLMARK_OFFSETS: [usize; 4] = [1, 8, 9, 11];

#[inline]
fn matches_camelid_vhh_fr2_motif(win: &[Residue]) -> bool {
    win.len() >= VHH_FR2_MOTIF_LEN
        && win[0] == Residue::W
        && matches!(win[1], Residue::F | Residue::Y | Residue::V)
        && win[2] == Residue::R
        && win[3] == Residue::Q
        && win[5] == Residue::P
        && win[6] == Residue::G
        && matches!(win[7], Residue::K | Residue::Q)
        && matches!(win[8], Residue::E | Residue::Q)
        && win[9] == Residue::R
        && matches!(win[11], Residue::F | Residue::G | Residue::L | Residue::W)
}

/// Builds a residue-level protection mask for all Muyldermans (2013) camelid VHH FR2 hallmark
/// tetrads (`F/Y/V37, E/Q44, R45, F/G/L/W47`) in `residues`, allocating nothing on non-VHH chains.
fn build_camelid_vhh_fr2_protected_mask(residues: &[Residue]) -> Option<Vec<bool>> {
    if residues.len() < VHH_FR2_MOTIF_LEN {
        return None;
    }
    let mut mask: Option<Vec<bool>> = None;
    for i in 0..=(residues.len() - VHH_FR2_MOTIF_LEN) {
        if matches_camelid_vhh_fr2_motif(&residues[i..i + VHH_FR2_MOTIF_LEN]) {
            let m = mask.get_or_insert_with(|| vec![false; residues.len()]);
            for off in VHH_FR2_HALLMARK_OFFSETS {
                m[i + off] = true;
            }
        }
    }
    mask
}

struct SerpEvalInputs<'a> {
    atoms: &'a [BackboneResidueAtoms],
    gap_runs: &'a [PolymerGapRun],
    core_mask: &'a [bool],
    vhh_fr2_protected: Option<&'a [bool]>,
    hotspots: &'a [ResidueSpatialHotspot],
    priors: &'a [ResidueEvolutionaryPrior],
    quality_track: PerResidue3dQuality<'a>,
    exp_z_scores: Option<&'a [f32]>,
}

fn build_serp_substitutions(
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    keq_indices: &[usize],
    window_solubility_guarded: bool,
) -> (Vec<String>, bool) {
    let bm_ala = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[Residue::A.as_usize()];
    // INV-S3A-TREVINO-3: apply the Trevino-Derewenda (2007) solubility guard uniformly across the
    // entire patch whenever the window OR any candidate substitution breaches the SAP-8Å ceiling,
    // preventing mixed `K->S` + `E->A` patches when `trevino_solubility_guarded == true`.
    let any_post_ala_guarded = keq_indices.iter().any(|&k_idx| {
        let p = &priors[k_idx];
        let spot = &hotspots[k_idx];
        let wt_idx = p.wt_residue.as_usize();
        let bm_wt = if wt_idx < 20 {
            BLACK_MOULD_SHIFTED_HYDROPHOBICITY[wt_idx]
        } else {
            0.0
        };
        let e_k = (1.0 - f32::from(spot.hse_up) / 14.0).max(0.0);
        let post_ala_sap = spot.sap_8a + e_k * (bm_ala - bm_wt);
        post_ala_sap >= SAP_8A_PATCH_THRESHOLD
    });
    let patch_guarded = window_solubility_guarded || any_post_ala_guarded;
    let mut suggested_substitutions = Vec::new();
    for &k_idx in keq_indices {
        let p = &priors[k_idx];
        let Some(pos_typed) = p.construct_pos else {
            continue;
        };
        let pos = pos_typed.get();
        let wt_ch = p.wt_residue.to_char();
        if patch_guarded {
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
    (suggested_substitutions, patch_guarded)
}

/// Rejects any candidate `SERp` window touching or immediately flanking (`±1`) a verified
/// disulfide bridge, metal ligand, camelid VHH FR2 hallmark, or protected interface/pocket residue
/// (Goldschmidt et al. 2007; Muyldermans 2013; `INV-D2-SERP-APPLICABILITY-5`, `INV-S3A-VHH-FR2-2`).
#[inline]
fn serp_window_touches_protected_or_cys_bond(
    inp: &SerpEvalInputs<'_>,
    start: usize,
    end: usize,
) -> bool {
    let n = inp.hotspots.len().min(inp.priors.len());
    let guard_lo = start.saturating_sub(1);
    let guard_hi = end.min(n.saturating_sub(1));
    (guard_lo..=guard_hi).any(|g_idx| {
        inp.priors[g_idx].is_protected_site
            || inp
                .vhh_fr2_protected
                .and_then(|m| m.get(g_idx).copied())
                .unwrap_or(false)
            || matches!(
                inp.hotspots[g_idx].cys_redox_state,
                Some(CysRedoxState::DisulfideBridged | CysRedoxState::MetalCoordinated)
            )
    })
}

/// Returns `true` when residue `idx` fails the Goldschmidt (2007) / Piovesan (2022) `SERp`
/// folded-loop confidence floor (`pLDDT < 70` on predicted models, or hyper-mobile `B >= 80 Å²`
/// with `z > 3.5` on experimental models; `INV-D2-SERP-APPLICABILITY-5`).
#[inline]
fn serp_residue_fails_quality_guard(inp: &SerpEvalInputs<'_>, idx: usize) -> bool {
    match inp.quality_track {
        PerResidue3dQuality::PredictedPlddt(ps) => {
            ps.get(idx).copied().is_some_and(|p| p < SERP_MIN_PLDDT)
        }
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            qs.get(idx)
                .copied()
                .is_some_and(|q| q >= SERP_MAX_EXP_HALF_BFACTOR)
                && inp
                    .exp_z_scores
                    .and_then(|zs| zs.get(idx).copied())
                    .is_some_and(|z| z > SERP_MAX_EXP_BFACTOR_Z)
        }
        PerResidue3dQuality::Unannotated => false,
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Window length win_len in 3..=5 and keq_len <= 5 (< 2^24) are exact in IEEE-754 f32 mantissa"
)]
fn evaluate_serp_window(
    inp: &SerpEvalInputs<'_>,
    start: usize,
    win_len: usize,
) -> Option<(f32, SerpPatchDto)> {
    let end = start + win_len;
    let first_pos_typed = inp.priors[start].construct_pos?;
    let first_pos = first_pos_typed.get();
    if !is_peptide_window_contiguous(inp.atoms, start, end - 1, inp.gap_runs)
        || serp_window_touches_protected_or_cys_bond(inp, start, end)
    {
        return None;
    }

    let mut sum_hse = 0.0f32;
    let mut sum_sap = 0.0f32;
    let mut max_sap = 0.0f32;
    let mut sum_entropy = 0.0f32;
    let mut sum_mobility_bonus = 0.0f32;
    let mut any_msa = false;
    let mut keq_indices = [0usize; 5];
    let mut keq_len = 0usize;

    for idx in start..end {
        if serp_residue_fails_quality_guard(inp, idx) {
            return None;
        }
        let spot = &inp.hotspots[idx];
        let prior = &inp.priors[idx];
        let rel_offset = u16::try_from(idx - start).unwrap_or(u16::MAX);
        let expected_pos = first_pos.saturating_add(rel_offset);
        if prior.construct_pos.map(pvault_core::types::Pos1::get) != Some(expected_pos)
            || prior.is_protected_site
            || spot.hse_up > HOTSPOT_HSE_UP_THRESHOLD
            || spot.quadrant == HotspotQuadrant::SurfaceHotspot
            || inp.core_mask[idx]
        {
            return None;
        }
        sum_hse += f32::from(spot.hse_up);
        sum_sap += spot.sap_8a;
        if spot.sap_8a > max_sap {
            max_sap = spot.sap_8a;
        }
        if let Some(z) = inp.exp_z_scores.and_then(|zs| zs.get(idx).copied()) {
            sum_mobility_bonus += 0.5 * z.clamp(0.0, 3.0);
        }
        if prior.has_msa_coverage {
            any_msa = true;
            sum_entropy += prior.shannon_entropy_bits;
        }
        if is_serp_high_entropy_residue(prior.wt_residue)
            && spot.hse_up <= 8
            && (!prior.has_msa_coverage || prior.shannon_entropy_bits >= 0.80)
        {
            keq_indices[keq_len] = idx;
            keq_len += 1;
        }
    }

    if keq_len < 2 {
        return None;
    }
    let inv_w = 1.0 / (win_len as f32);
    let mean_entropy = if any_msa { sum_entropy * inv_w } else { 0.0 };
    if any_msa && mean_entropy < 0.80 {
        return None;
    }

    let mean_hse = (sum_hse * inv_w * 100.0).round() / 100.0;
    let mean_sap = (sum_sap * inv_w * 1000.0).round() / 1000.0;
    let mean_mobility_bonus = sum_mobility_bonus * inv_w;
    // Trevino-Derewenda (2007) solubility guard: when the local neighborhood is already
    // moderately hydrophobic (`max_sap >= 0.80` or `mean_sap >= 0.65`), preserve solubilizing
    // Glu (`E`) negative charges and mutate Lys/Gln (`K/Q`) to polar Ser/Thr instead of Ala.
    let window_solubility_guarded = max_sap >= 0.80 || mean_sap >= 0.65;
    let (suggested_substitutions, solubility_guarded) = build_serp_substitutions(
        inp.hotspots,
        inp.priors,
        &keq_indices[..keq_len],
        window_solubility_guarded,
    );
    if suggested_substitutions.is_empty() {
        return None;
    }

    let mut motif = String::with_capacity(win_len);
    for idx in start..end {
        motif.push(inp.priors[idx].wt_residue.to_char());
    }

    let end_pos_typed = inp.priors[end - 1].construct_pos?;
    let span = pvault_core::types::ConstructSpan1::try_new(first_pos_typed, end_pos_typed)?;
    let score = (keq_len as f32) * 10.0 + (10.0 - mean_hse) + mean_entropy + mean_mobility_bonus;
    Some((
        score,
        SerpPatchDto {
            span,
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
/// enforcing the Trevino-Derewenda (2007) solubility guard when local `SAP-8Å >= 0.80` and weighting
/// experimental loop mobility via Carugo-Argos normalized $B'$-factor $z$-scores (`RM-120`).
#[inline]
#[must_use]
pub fn detect_serp_crystallization_patches(
    atoms: &[BackboneResidueAtoms],
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    quality_track: PerResidue3dQuality<'_>,
) -> Vec<SerpPatchDto> {
    detect_serp_crystallization_patches_with_gaps(atoms, hotspots, priors, quality_track, &[])
}

/// Polymer-gap-aware canonical scored `SERp` crystallization patch detector
/// (`INV-D2-SERP-APPLICABILITY-5`, `INV-D3-MULTIDOMAIN-3D-PROJECTION-4`), returning surviving
/// non-overlapping `(canonical_derewenda_carugo_argos_score, SerpPatchDto)` tuples sorted
/// descending by score (tie-broken ascending by `span.start_1based()`).
#[must_use]
pub fn detect_serp_crystallization_patches_scored(
    atoms: &[BackboneResidueAtoms],
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    quality_track: PerResidue3dQuality<'_>,
    gap_runs: &[PolymerGapRun],
) -> Vec<(f32, SerpPatchDto)> {
    let n = atoms.len().min(hotspots.len()).min(priors.len());
    if n < 3 {
        return Vec::new();
    }
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, n);
    let gap_runs = canon_gaps.as_ref();
    let exp_z_scores = match quality_track {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let wt_residues: Vec<Residue> = priors[..n].iter().map(|p| p.wt_residue).collect();
    let vhh_fr2_protected = build_camelid_vhh_fr2_protected_mask(&wt_residues);
    let dssp =
        compute_dssp_secondary_structure_with_gaps(&atoms[..n], Some(&wt_residues), gap_runs);
    let core_mask: Vec<bool> = (0..n).map(|idx| dssp.is_core(idx)).collect();
    let eval_inp = SerpEvalInputs {
        atoms: &atoms[..n],
        gap_runs,
        core_mask: &core_mask,
        vhh_fr2_protected: vhh_fr2_protected.as_deref(),
        hotspots,
        priors,
        quality_track,
        exp_z_scores: exp_z_scores.as_deref(),
    };

    let mut candidates: Vec<(usize, usize, f32, SerpPatchDto)> = Vec::new();
    for start in 0..(n - 2) {
        let mut best_for_start: Option<(usize, f32, SerpPatchDto)> = None;
        for win_len in 3..=5 {
            if start + win_len > n {
                break;
            }
            if let Some((score, patch)) = evaluate_serp_window(&eval_inp, start, win_len)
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

    let mut chosen: Vec<(usize, usize, f32, SerpPatchDto)> = Vec::new();
    for (start, end, score, patch) in candidates {
        if chosen
            .iter()
            .all(|&(cs, ce, _, _)| end <= cs || start >= ce)
        {
            chosen.push((start, end, score, patch));
            if chosen.len() >= MAX_REPORTED_SERP_PATCHES {
                break;
            }
        }
    }
    chosen.into_iter().map(|(_, _, s, p)| (s, p)).collect()
}

/// Polymer-gap-aware variant of [`detect_serp_crystallization_patches`]
/// (`INV-POLYMER-SEP-AND-3DI-BREAK-BIJECTION-3`).
#[must_use]
pub fn detect_serp_crystallization_patches_with_gaps(
    atoms: &[BackboneResidueAtoms],
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    quality_track: PerResidue3dQuality<'_>,
    gap_runs: &[PolymerGapRun],
) -> Vec<SerpPatchDto> {
    let mut chosen: Vec<SerpPatchDto> = detect_serp_crystallization_patches_scored(
        atoms,
        hotspots,
        priors,
        quality_track,
        gap_runs,
    )
    .into_iter()
    .map(|(_, p)| p)
    .collect();
    chosen.sort_by_key(|p| p.span.start_1based());
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    fn residues_from_str(s: &str) -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("canonical residue"))
            .collect()
    }

    #[test]
    fn camelid_vhh_fr2_hallmark_mask_protects_single_and_tandem_vhh_but_not_human_vh() {
        // Camelid VHH (6Y0E-like FR2 `WFRQAPGKEREF` starting at index 5)
        let vhh = residues_from_str("AASGFWFRQAPGKEREFVAAIS");
        let mask =
            build_camelid_vhh_fr2_protected_mask(&vhh).expect("VHH must produce protection mask");
        // W36 at idx 5 -> hallmarks at idx 6 (F37), 13 (E44), 14 (R45), 16 (F47)
        for &idx in &[6usize, 13, 14, 16] {
            assert!(mask[idx], "VHH hallmark index {idx} must be protected");
        }
        assert!(!mask[5], "W36 anchor itself is not in the 4-site tetrad");
        assert!(!mask[12], "K43 outside tetrad remains unprotected");

        // Tandem bivalent VHH: both FR2 tetrads must be protected
        let mut tandem = vhh.clone();
        tandem.extend_from_slice(&vhh);
        let tmask = build_camelid_vhh_fr2_protected_mask(&tandem)
            .expect("Tandem VHH must produce protection mask");
        let offset = vhh.len();
        for &idx in &[
            6usize,
            13,
            14,
            16,
            offset + 6,
            offset + 13,
            offset + 14,
            offset + 16,
        ] {
            assert!(
                tmask[idx],
                "Tandem VHH hallmark index {idx} must be protected"
            );
        }

        // Classical human VH (`WVRQAPGKGLEW` — G44, L45) must NOT match
        let human_vh = residues_from_str("AASGFWVRQAPGKGLEWVAAIS");
        assert!(
            build_camelid_vhh_fr2_protected_mask(&human_vh).is_none(),
            "Classical human VH FR2 must not trigger camelid VHH hallmark mask"
        );
    }

    #[test]
    fn serp_substitutions_enforce_patch_uniform_trevino_guard() {
        let residues = residues_from_str("AKQEKK");
        let hotspots: Vec<ResidueSpatialHotspot> = residues
            .iter()
            .enumerate()
            .map(|(i, _)| ResidueSpatialHotspot {
                residue_idx: u16::try_from(i).expect("idx"),
                hse_up: 3,
                hse_down: 3,
                coord_8a: 4,
                coord_10a: 6,
                shannon_entropy_bits: 2.0,
                contact_entropy_8a: 2.0,
                quadrant: HotspotQuadrant::SurfaceMutable,
                sap_8a: if i == 1 { 0.40 } else { 0.20 },
                cys_redox_state: None,
            })
            .collect();
        let priors: Vec<ResidueEvolutionaryPrior> = residues
            .iter()
            .enumerate()
            .map(|(i, &r)| ResidueEvolutionaryPrior {
                construct_pos: pvault_core::types::ConstructPos1::new(
                    u16::try_from(i + 1).expect("pos"),
                ),
                wt_residue: r,
                ..ResidueEvolutionaryPrior::default()
            })
            .collect();
        let keq_indices = [1usize, 2, 3];
        // Hydrophilic unguarded patch permits canonical Derewenda K/Q/E -> A
        let (subs_hydro, guarded_hydro) =
            build_serp_substitutions(&hotspots, &priors, &keq_indices, false);
        assert!(!guarded_hydro);
        assert_eq!(subs_hydro, vec!["K2A", "Q3A", "E4A"]);

        // Hydrophobic guarded patch forbids E mutations and uses K->S / Q->T uniformly
        let (subs_guarded, guarded_flag) =
            build_serp_substitutions(&hotspots, &priors, &keq_indices, true);
        assert!(guarded_flag);
        assert_eq!(subs_guarded, vec!["K2S", "Q3T"]);
    }
}
