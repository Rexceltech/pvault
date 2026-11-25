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
use serde::{Deserialize, Serialize};

/// Closed 4-variant provenance ADT identifying the scoring source backing a `PROSS` surface
/// solubilization rescue proposal (`1 byte`, non-zero niche, `INV-MPNN-WAVE2-PROSS-DUAL-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ProssRescueSource {
    /// MSA PSSM log-odds + homolog frequency only (`SolubleMPNN`/`ProteinMPNN` weights absent or skipped).
    #[serde(rename = "msa_only")]
    MsaOnly = 1,
    /// Deep MSA (`Neff >= 20`) combined with `SolubleMPNN` / `ProteinMPNN` 3D structural clash veto (`ddg >= 0.0` nats).
    #[serde(rename = "msa_plus_soluble_mpnn")]
    MsaPlusSolubleMpnn = 2,
    /// Shallow MSA (`Neff < 20`) or orphan construct rescued via pure 3D `SolubleMPNN` / `ProteinMPNN` (`ddg >= +1.00` nats)
    /// under strict folded-globular (`pLDDT >= 70`), `HSE <= 12`, `SAP-8Å`, protection, and Bjellqvist colloidal guards.
    #[serde(rename = "soluble_mpnn_3d_only")]
    SolubleMpnn3dOnly = 3,
    /// Composite multi-domain construct combining Mode A (`MsaPlusSolubleMpnn` or `MsaOnly`) and
    /// Mode B (`SolubleMpnn3dOnly`) surviving proposals across distinct domains.
    #[serde(rename = "mixed_msa_and_soluble_mpnn_3d")]
    MixedMsaAndSolubleMpnn3d = 4,
}

const _: () = assert!(core::mem::size_of::<ProssRescueSource>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ProssRescueSource>>() == 1);

impl ProssRescueSource {
    /// Returns the canonical lowercase `snake_case` wire label for this PROSS rescue source.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MsaOnly => "msa_only",
            Self::MsaPlusSolubleMpnn => "msa_plus_soluble_mpnn",
            Self::SolubleMpnn3dOnly => "soluble_mpnn_3d_only",
            Self::MixedMsaAndSolubleMpnn3d => "mixed_msa_and_soluble_mpnn_3d",
        }
    }
}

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

/// Minimum Dutton (2024) `SolubleMPNN` / `ProteinMPNN` log-odds (nats) required to clear the
/// 3D steric/electrostatic clash veto in Mode A (`MsaPlusSolubleMpnn`, `INV-MPNN-WAVE2-PROSS-DUAL-5`).
pub const PROSS_MPNN_MODE_A_MIN_DDG_NATS: f32 = 0.0;

/// Minimum Dutton (2024) `SolubleMPNN` / `ProteinMPNN` log-odds margin (`1.00 nat`, i.e.,
/// $P(\text{alt})/P(\text{WT}) \ge e \approx 2.72\times$) required for pure 3D-only Mode B
/// rescue (`SolubleMpnn3dOnly`) on shallow-MSA / orphan globular constructs
/// (`Goverde et al., 2024`; `INV-MPNN-WAVE2-PROSS-DUAL-5`).
pub const PROSS_MPNN_MODE_B_MIN_DDG_NATS: f32 = 1.00;

/// Minimum partial-MSA effective depth (`Neff >= 5.0`) activating the ultraconserved column veto
/// (`shannon_entropy_bits <= 0.50 && occupancy >= 0.50`) in Mode B 3D-only rescue.
pub const PROSS_MPNN_MODE_B_PARTIAL_MSA_MIN_NEFF: f32 = 5.0;

/// Minimum partial-MSA column occupancy (`>= 0.50`) for the Mode B ultraconserved column veto.
pub const PROSS_MPNN_MODE_B_PARTIAL_MSA_MIN_OCC: f32 = 0.50;

/// Maximum Shannon entropy (`<= 0.50` bits) defining an ultraconserved column vetoed in Mode B.
pub const PROSS_MPNN_MODE_B_PARTIAL_MSA_MAX_ENTROPY_BITS: f32 = 0.50;

/// Dual-mode `SolubleMPNN` / `ProteinMPNN` 3D structural guidance attached to
/// [`ProssRescueOptions`] (`INV-MPNN-WAVE2-PROSS-DUAL-5`).
#[derive(Copy, Clone, Debug)]
pub enum ProssMpnnGuidance<'a> {
    /// Mode A (`Neff >= 20`): MSA PSSM + 3D structural clash veto (`mpnn_ddg >= 0.0` nats),
    /// selecting per-position targets by bit-homogeneous `pssm_log2_odds + mpnn_ddg / LN_2`.
    MsaPlusMpnn { ddg_log_odds: &'a [[f32; 20]] },
    /// Mode B (`Neff < 20` or orphan): pure 3D `SolubleMPNN` rescue (`mpnn_ddg >= +1.00` nats)
    /// under strict folded-globular quality (`pLDDT >= 70` / non-mobile B-factor), `HSE <= 12`,
    /// `SAP-8Å`, protection, and partial-MSA ultraconserved guards.
    Mpnn3dOnly {
        ddg_log_odds: &'a [[f32; 20]],
        clade_neff: f32,
    },
}

/// Cohesive domain options for [`propose_pross_surface_rescue_ranked_with_options`]
/// (`INV-LANE1-PROSS-SAP-4`, `INV-MPNN-WAVE2-PROSS-DUAL-5`).
#[derive(Copy, Clone, Debug, Default)]
pub struct ProssRescueOptions<'a> {
    pub backbone_filter: ProssBackboneFilter<'a>,
    pub quality_track: PerResidue3dQuality<'a>,
    pub mpnn_guidance: Option<ProssMpnnGuidance<'a>>,
}

#[derive(Copy, Clone)]
struct ProssCandidateScore {
    target_res: Residue,
    combined_bits: f32,
    pssm_log2_odds: Option<f32>,
    homolog_freq_pct: Option<u8>,
    mpnn_ddg_nats: Option<f32>,
    delta_sap: f32,
}

#[inline]
fn round_2dp(val: f32) -> f32 {
    (val * 100.0).round() / 100.0
}

#[inline]
fn is_better_pross_candidate(cand: ProssCandidateScore, best: ProssCandidateScore) -> bool {
    cand.combined_bits
        .total_cmp(&best.combined_bits)
        .then_with(|| {
            cand.homolog_freq_pct
                .unwrap_or(0)
                .cmp(&best.homolog_freq_pct.unwrap_or(0))
        })
        .then_with(|| best.delta_sap.total_cmp(&cand.delta_sap))
        .then_with(|| best.target_res.as_u8().cmp(&cand.target_res.as_u8()))
        .is_gt()
}

fn select_pross_mode_a_target(
    prior: &ResidueEvolutionaryPrior,
    bm_wt: f32,
    exposure: f32,
    mpnn_row: Option<&[f32; 20]>,
) -> Option<ProssCandidateScore> {
    let mut best: Option<ProssCandidateScore> = None;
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
        let mpnn_ddg_nats = match mpnn_row {
            Some(row) => {
                let ddg = row[t_idx];
                if !ddg.is_finite() || ddg < PROSS_MPNN_MODE_A_MIN_DDG_NATS {
                    continue;
                }
                Some(ddg)
            }
            None => None,
        };
        let bm_target = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[t_idx];
        let delta_sap = ((exposure * (bm_target - bm_wt)) * 1000.0).round() / 1000.0;
        if delta_sap > -0.15 {
            continue;
        }
        let combined_bits = log2_odds + mpnn_ddg_nats.unwrap_or(0.0) / core::f32::consts::LN_2;
        let cand = ProssCandidateScore {
            target_res,
            combined_bits,
            pssm_log2_odds: Some(log2_odds),
            homolog_freq_pct: Some(freq_pct),
            mpnn_ddg_nats,
            delta_sap,
        };
        if best.is_none_or(|b| is_better_pross_candidate(cand, b)) {
            best = Some(cand);
        }
    }
    best
}

fn select_pross_mode_b_target(
    prior: &ResidueEvolutionaryPrior,
    bm_wt: f32,
    exposure: f32,
    mpnn_row: &[f32; 20],
) -> Option<ProssCandidateScore> {
    let mut best: Option<ProssCandidateScore> = None;
    for &target_res in &PROSS_SOLUBILIZING_TARGETS {
        if target_res == prior.wt_residue {
            continue;
        }
        let t_idx = target_res.as_usize();
        let ddg = mpnn_row[t_idx];
        if !ddg.is_finite() || ddg < PROSS_MPNN_MODE_B_MIN_DDG_NATS {
            continue;
        }
        let bm_target = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[t_idx];
        let delta_sap = ((exposure * (bm_target - bm_wt)) * 1000.0).round() / 1000.0;
        if delta_sap > -0.15 {
            continue;
        }
        let combined_bits = ddg / core::f32::consts::LN_2;
        let cand = ProssCandidateScore {
            target_res,
            combined_bits,
            pssm_log2_odds: prior
                .has_msa_coverage
                .then_some(prior.aa_log2_odds[t_idx])
                .filter(|v| v.is_finite()),
            homolog_freq_pct: prior.has_msa_coverage.then_some(prior.aa_freq_pct[t_idx]),
            mpnn_ddg_nats: Some(ddg),
            delta_sap,
        };
        if best.is_none_or(|b| is_better_pross_candidate(cand, b)) {
            best = Some(cand);
        }
    }
    best
}

fn select_pross_site_target(
    prior: &ResidueEvolutionaryPrior,
    atom_idx: usize,
    bm_wt: f32,
    exposure: f32,
    options: &ProssRescueOptions<'_>,
    exp_z_scores: Option<&[f32]>,
) -> Option<ProssCandidateScore> {
    match options.mpnn_guidance {
        None => {
            if !prior.has_msa_coverage || prior.occupancy < 0.75 {
                return None;
            }
            select_pross_mode_a_target(prior, bm_wt, exposure, None)
        }
        Some(ProssMpnnGuidance::MsaPlusMpnn { ddg_log_odds }) => {
            if !prior.has_msa_coverage || prior.occupancy < 0.75 {
                return None;
            }
            select_pross_mode_a_target(prior, bm_wt, exposure, ddg_log_odds.get(atom_idx))
        }
        Some(ProssMpnnGuidance::Mpnn3dOnly {
            ddg_log_odds,
            clade_neff,
        }) => {
            if !options
                .quality_track
                .is_globular_structured_at(exp_z_scores, atom_idx)
            {
                return None;
            }
            let partial_msa_ultraconserved = prior.has_msa_coverage
                && prior.occupancy >= PROSS_MPNN_MODE_B_PARTIAL_MSA_MIN_OCC
                && clade_neff.is_finite()
                && clade_neff >= PROSS_MPNN_MODE_B_PARTIAL_MSA_MIN_NEFF
                && prior.shannon_entropy_bits.is_finite()
                && prior.shannon_entropy_bits <= PROSS_MPNN_MODE_B_PARTIAL_MSA_MAX_ENTROPY_BITS;
            if partial_msa_ultraconserved {
                return None;
            }
            let mpnn_row = ddg_log_odds.get(atom_idx)?;
            select_pross_mode_b_target(prior, bm_wt, exposure, mpnn_row)
        }
    }
}

/// Proposes all ranked evolutionarily and/or structurally tolerated surface-solubilizing point
/// mutations (`E16`, Goldenzweig et al. 2016 PROSS + Goverde et al. 2024 `SolubleMPNN`) without
/// applying [`MAX_REPORTED_PROSS_MUTATIONS`], enforcing [`ProssBackboneFilter`], globular quality,
/// partial-MSA ultraconserved vetoes, and unified bit-homogeneous cross-position ranking
/// (`INV-LANE1-PROSS-SAP-4`, `INV-MPNN-WAVE2-PROSS-DUAL-5`).
#[must_use]
pub fn propose_pross_surface_rescue_ranked_with_options(
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    options: ProssRescueOptions<'_>,
) -> Vec<ProssRescueMutationDto> {
    let n = hotspots.len().min(priors.len());
    let canon_gaps = match options.backbone_filter {
        ProssBackboneFilter::Unconstrained => None,
        ProssBackboneFilter::BackboneAtoms { atoms, gap_runs } => {
            Some(canonicalize_polymer_gap_runs(gap_runs, atoms.len()))
        }
    };
    let exp_z_scores = match (options.mpnn_guidance, options.quality_track) {
        (
            Some(ProssMpnnGuidance::Mpnn3dOnly { .. }),
            PerResidue3dQuality::ExperimentalHalfBFactor(qs),
        ) => Some(compute_experimental_bfactor_z_scores(qs, qs.len().max(n))),
        _ => None,
    };
    let mut proposals = Vec::new();

    for i in 0..n {
        let spot = &hotspots[i];
        let prior = &priors[i];
        let Some(construct_pos) = prior.construct_pos else {
            continue;
        };
        let atom_idx = usize::from(spot.residue_idx);
        let is_pos_phi_gly = match (options.backbone_filter, canon_gaps.as_deref()) {
            (ProssBackboneFilter::BackboneAtoms { atoms, .. }, Some(gaps)) => {
                is_positive_phi_glycine_canonical(atoms, atom_idx, prior.wt_residue, gaps)
            }
            _ => false,
        };
        let qualifies_sap = spot.sap_8a >= SAP_8A_PATCH_THRESHOLD
            || (is_surface_hydrophobic_wt(prior.wt_residue) && spot.sap_8a >= 0.45);
        if prior.is_protected_site
            || is_pos_phi_gly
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

        if let Some(chosen) = select_pross_site_target(
            prior,
            atom_idx,
            bm_wt,
            exposure,
            &options,
            exp_z_scores.as_deref(),
        ) {
            proposals.push(ProssRescueMutationDto {
                position_1based: construct_pos,
                wt_aa: prior.wt_residue.to_char(),
                target_aa: chosen.target_res.to_char(),
                wt_sap_8a: spot.sap_8a,
                predicted_delta_sap_8a: chosen.delta_sap,
                pssm_log2_odds: chosen.pssm_log2_odds.map(round_2dp),
                homolog_freq_pct: chosen.homolog_freq_pct,
                shannon_entropy_bits: prior
                    .has_msa_coverage
                    .then_some(prior.shannon_entropy_bits)
                    .filter(|v| v.is_finite())
                    .map(round_2dp),
                mpnn_ddg_log_odds: chosen.mpnn_ddg_nats.map(round_2dp),
            });
        }
    }

    proposals.sort_by(|a, b| {
        a.predicted_delta_sap_8a
            .total_cmp(&b.predicted_delta_sap_8a)
            .then_with(|| {
                b.combined_favorability_bits()
                    .total_cmp(&a.combined_favorability_bits())
            })
            .then_with(|| a.position_1based.cmp(&b.position_1based))
    });
    proposals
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
    propose_pross_surface_rescue_ranked_with_options(
        hotspots,
        priors,
        ProssRescueOptions {
            backbone_filter,
            quality_track: PerResidue3dQuality::Unannotated,
            mpnn_guidance: None,
        },
    )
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

struct SerpEvalInputs<'a> {
    atoms: &'a [BackboneResidueAtoms],
    gap_runs: &'a [PolymerGapRun],
    core_mask: &'a [bool],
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
    let mut suggested_substitutions = Vec::new();
    let mut any_guarded = window_solubility_guarded;
    for &k_idx in keq_indices {
        let p = &priors[k_idx];
        let spot = &hotspots[k_idx];
        let Some(pos_typed) = p.construct_pos else {
            continue;
        };
        let pos = pos_typed.get();
        let wt_ch = p.wt_residue.to_char();
        let wt_idx = p.wt_residue.as_usize();
        let bm_wt = if wt_idx < 20 {
            BLACK_MOULD_SHIFTED_HYDROPHOBICITY[wt_idx]
        } else {
            0.0
        };
        let e_k = (1.0 - f32::from(spot.hse_up) / 14.0).max(0.0);
        let post_ala_sap = spot.sap_8a + e_k * (bm_ala - bm_wt);
        let guarded = window_solubility_guarded || post_ala_sap >= SAP_8A_PATCH_THRESHOLD;
        any_guarded |= guarded;
        if guarded {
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
    (suggested_substitutions, any_guarded)
}

/// Rejects any candidate `SERp` window touching or immediately flanking (`±1`) a verified
/// disulfide bridge, metal ligand, or protected interface/pocket residue (Goldschmidt et al. 2007;
/// `INV-D2-SERP-APPLICABILITY-5`).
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
    let dssp =
        compute_dssp_secondary_structure_with_gaps(&atoms[..n], Some(&wt_residues), gap_runs);
    let core_mask: Vec<bool> = (0..n).map(|idx| dssp.is_core(idx)).collect();
    let eval_inp = SerpEvalInputs {
        atoms: &atoms[..n],
        gap_runs,
        core_mask: &core_mask,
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
