//! 3D Surface Solubilization Rescue (`INV-CONSTRUCT-RESCUE-3D-1`, `INV-MPNN-WAVE2-PROSS-DUAL-5`):
//! `E16` `PROSS` Evolutionarily Tolerated & `SolubleMPNN`-Guided Surface-Solubilizing Mutations
//! (Goldenzweig et al., 2016; Goverde et al., 2024).

use super::dto::{
    CysRedoxState, HOTSPOT_ENTROPY_THRESHOLD_BITS, MAX_REPORTED_PROSS_MUTATIONS,
    PerResidue3dQuality, ProssRescueMutationDto, ResidueEvolutionaryPrior, ResidueSpatialHotspot,
    SAP_8A_PATCH_THRESHOLD, SURFACE_LIABILITY_HSE_UP_MAX, compute_experimental_bfactor_z_scores,
};
use crate::math::{cross, dist_sq, dot, sub};
use crate::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX, dihedral_angle};
use crate::state3di::{compute_virtual_center, resolve_residue_cb};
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

/// Minimum partial-MSA effective depth (`Neff >= 2.0`) activating the ultraconserved / JET
/// site-level conservation veto in Mode B 3D-only rescue (while retaining pure 3D rescue on true
/// singletons `Neff = 1.0` / `has_msa_coverage == false`).
pub const PROSS_MPNN_MODE_B_PARTIAL_MSA_MIN_NEFF: f32 = 2.0;

/// Minimum partial-MSA effective depth (`Neff >= 5.0`) activating target-level evolutionary
/// compatibility checks on moderately conserved Mode B columns (`0.50 < H <= 1.20` bits).
const PROSS_MPNN_MODE_B_CONDITIONAL_TARGET_MIN_NEFF: f32 = 5.0;

/// Minimum partial-MSA column occupancy (`>= 0.50`) for Mode B conservation vetoes.
pub const PROSS_MPNN_MODE_B_PARTIAL_MSA_MIN_OCC: f32 = 0.50;

/// Maximum Shannon entropy (`<= 0.50` bits) defining an ultraconserved column vetoed in Mode B.
pub const PROSS_MPNN_MODE_B_PARTIAL_MSA_MAX_ENTROPY_BITS: f32 = 0.50;

/// Top-20% JET evolutionary trace conservation threshold (`t_jet >= 0.80`) vetoed in Mode B.
const PROSS_MPNN_MODE_B_MAX_T_JET: f32 = 0.80;

/// Minimum spatial separation (`4.0 Å`) between co-proposed same-sign charged PROSS substitutions
/// (`D/E`–`D/E` or `K/R`–`K/R`) measured across both `C_beta` and `State3Di-v2` virtual centers.
const PROSS_SAME_SIGN_CLASH_CUTOFF_A: f32 = 4.0;
const PROSS_SAME_SIGN_CLASH_CUTOFF_SQ: f32 =
    PROSS_SAME_SIGN_CLASH_CUTOFF_A * PROSS_SAME_SIGN_CLASH_CUTOFF_A;

/// Closed formal charge sign for PROSS multi-site electrostatic clash suppression (`1 byte`, niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum ProssFormalChargeSign {
    Negative = 1,
    Positive = 2,
}

const _: () = assert!(core::mem::size_of::<ProssFormalChargeSign>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ProssFormalChargeSign>>() == 1);

impl ProssFormalChargeSign {
    #[inline]
    const fn from_residue(res: Residue) -> Option<Self> {
        match res {
            Residue::D | Residue::E => Some(Self::Negative),
            Residue::K | Residue::R => Some(Self::Positive),
            _ => None,
        }
    }
}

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
    require_moderate_conservation_compat: bool,
) -> Option<ProssCandidateScore> {
    let mut best: Option<ProssCandidateScore> = None;
    for &target_res in &PROSS_SOLUBILIZING_TARGETS {
        if target_res == prior.wt_residue {
            continue;
        }
        let t_idx = target_res.as_usize();
        if require_moderate_conservation_compat {
            let log2_odds = prior.aa_log2_odds[t_idx];
            let evo_compat = if log2_odds.is_finite() {
                log2_odds >= 0.0
            } else if log2_odds == f32::NEG_INFINITY {
                // Production `projection.rs` populates `[f32::NEG_INFINITY; 20]` when
                // `eff_depth < 20.0` while still populating empirical `aa_freq_pct`.
                prior.aa_freq_pct[t_idx] >= 5
            } else {
                false
            };
            if !evo_compat {
                continue;
            }
        }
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
            if !prior.has_msa_coverage || !prior.occupancy.is_finite() || prior.occupancy < 0.75 {
                return None;
            }
            select_pross_mode_a_target(prior, bm_wt, exposure, None)
        }
        Some(ProssMpnnGuidance::MsaPlusMpnn { ddg_log_odds }) => {
            if !prior.has_msa_coverage || !prior.occupancy.is_finite() || prior.occupancy < 0.75 {
                return None;
            }
            select_pross_mode_a_target(prior, bm_wt, exposure, ddg_log_odds.get(atom_idx))
        }
        Some(ProssMpnnGuidance::Mpnn3dOnly {
            ddg_log_odds,
            clade_neff,
        }) => {
            if !clade_neff.is_finite()
                || !options
                    .quality_track
                    .is_globular_structured_at(exp_z_scores, atom_idx)
            {
                return None;
            }
            let mut require_moderate_conservation_compat = false;
            if prior.has_msa_coverage {
                if !prior.occupancy.is_finite() {
                    return None;
                }
                if prior.occupancy >= PROSS_MPNN_MODE_B_PARTIAL_MSA_MIN_OCC
                    && clade_neff >= PROSS_MPNN_MODE_B_PARTIAL_MSA_MIN_NEFF
                {
                    let site_conserved_veto = !prior.shannon_entropy_bits.is_finite()
                        || prior.shannon_entropy_bits
                            <= PROSS_MPNN_MODE_B_PARTIAL_MSA_MAX_ENTROPY_BITS
                        || prior
                            .t_jet
                            .get()
                            .is_some_and(|t| t >= PROSS_MPNN_MODE_B_MAX_T_JET);
                    if site_conserved_veto {
                        return None;
                    }
                    require_moderate_conservation_compat = clade_neff
                        >= PROSS_MPNN_MODE_B_CONDITIONAL_TARGET_MIN_NEFF
                        && prior.shannon_entropy_bits <= HOTSPOT_ENTROPY_THRESHOLD_BITS;
                }
            }
            let mpnn_row = ddg_log_odds.get(atom_idx)?;
            select_pross_mode_b_target(
                prior,
                bm_wt,
                exposure,
                mpnn_row,
                require_moderate_conservation_compat,
            )
        }
    }
}

struct RankedProssProposal {
    dto: ProssRescueMutationDto,
    atom_idx: usize,
    charge_sign: Option<ProssFormalChargeSign>,
}

fn filter_same_sign_electrostatic_clashes(
    ranked: Vec<RankedProssProposal>,
    backbone_filter: ProssBackboneFilter<'_>,
) -> Vec<ProssRescueMutationDto> {
    let ProssBackboneFilter::BackboneAtoms { atoms, .. } = backbone_filter else {
        return ranked.into_iter().map(|p| p.dto).collect();
    };
    let mut accepted = Vec::with_capacity(ranked.len());
    let mut accepted_charged: Vec<(ProssFormalChargeSign, [f32; 3], [f32; 3])> = Vec::new();
    for prop in ranked {
        if let Some(sign) = prop.charge_sign
            && let Some(atom) = atoms.get(prop.atom_idx)
        {
            let cb = resolve_residue_cb(atom);
            let vc = compute_virtual_center(atom);
            if is_finite_xyz(cb) && is_finite_xyz(vc) {
                let clashes = accepted_charged
                    .iter()
                    .any(|&(prev_sign, prev_cb, prev_vc)| {
                        prev_sign == sign
                            && (dist_sq(cb, prev_cb) <= PROSS_SAME_SIGN_CLASH_CUTOFF_SQ
                                || dist_sq(vc, prev_vc) <= PROSS_SAME_SIGN_CLASH_CUTOFF_SQ)
                    });
                if clashes {
                    continue;
                }
                accepted_charged.push((sign, cb, vc));
            }
        }
        accepted.push(prop.dto);
    }
    accepted
}

/// Proposes all ranked evolutionarily and/or structurally tolerated surface-solubilizing point
/// mutations (`E16`, Goldenzweig et al. 2016 PROSS + Goverde et al. 2024 `SolubleMPNN`) without
/// applying [`MAX_REPORTED_PROSS_MUTATIONS`], enforcing [`ProssBackboneFilter`], structural
/// Proline exclusion, multi-site same-sign electrostatic clash suppression (`<= 4.0 Å`), globular
/// quality, partial-MSA conservation vetoes, and unified bit-homogeneous cross-position ranking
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
    let mut proposals: Vec<RankedProssProposal> = Vec::new();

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
            || prior.wt_residue == Residue::P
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
            proposals.push(RankedProssProposal {
                dto: ProssRescueMutationDto {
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
                },
                atom_idx,
                charge_sign: ProssFormalChargeSign::from_residue(chosen.target_res),
            });
        }
    }

    proposals.sort_by(|a, b| {
        a.dto
            .predicted_delta_sap_8a
            .total_cmp(&b.dto.predicted_delta_sap_8a)
            .then_with(|| {
                b.dto
                    .combined_favorability_bits()
                    .total_cmp(&a.dto.combined_favorability_bits())
            })
            .then_with(|| a.dto.position_1based.cmp(&b.dto.position_1based))
    });
    filter_same_sign_electrostatic_clashes(proposals, options.backbone_filter)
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
