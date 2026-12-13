//! 3D Surface Solubilization Rescue (`INV-CONSTRUCT-RESCUE-3D-1`, `INV-VEP-PROSS-DUAL-5`):
//! `E16` `PROSS` Evolutionarily Tolerated & `PVVEP05`-Guided Surface-Solubilizing Mutations
//! (Goldenzweig et al., 2016).

use super::dto::{
    CysRedoxState, HOTSPOT_ENTROPY_THRESHOLD_BITS, MAX_REPORTED_PROSS_MUTATIONS,
    PerResidue3dQuality, ProssEvidenceTier, ProssRescueMutationDto, ResidueEvolutionaryPrior,
    ResidueSpatialHotspot, SAP_8A_PATCH_THRESHOLD, SURFACE_LIABILITY_HSE_UP_MAX,
    compute_experimental_bfactor_z_scores,
};
use crate::math::{cross, dist_sq, dot, is_finite_xyz, sub};
use crate::nerf::{BackboneResidueAtoms, dihedral_angle, has_peptide_bond_continuity};
use crate::state3di::{compute_virtual_center, resolve_residue_cb};
use pvault_core::BLACK_MOULD_SHIFTED_HYDROPHOBICITY;
use pvault_core::types::{
    PolymerGapRun, Residue, canonicalize_polymer_gap_runs, has_gap_run_at_slice,
};
use serde::{Deserialize, Serialize};

/// Closed 4-variant provenance ADT identifying the scoring source backing a `PROSS` surface
/// solubilization rescue proposal (`1 byte`, non-zero niche, `INV-VEP-PROSS-DUAL-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ProssRescueSource {
    /// MSA PSSM log-odds + homolog frequency only (`PVVEP05` weights absent or skipped).
    #[serde(rename = "msa_only")]
    MsaOnly = 1,
    /// Deep MSA (`Neff >= 20`) combined with `PVVEP05` 3D structural clash veto (`ddg >= 0.0` nats).
    #[serde(rename = "msa_plus_vep")]
    MsaPlusVep = 2,
    /// Shallow MSA (`Neff < 20`) or orphan construct rescued via pure 3D `PVVEP05` (`ddg >= +1.00` nats)
    /// under strict folded-globular (`pLDDT >= 70`), `HSE <= 12`, `SAP-8Å`, protection, and Bjellqvist colloidal guards.
    #[serde(rename = "vep_3d_only")]
    Vep3dOnly = 3,
    /// Composite multi-domain construct combining Mode A (`MsaPlusVep` or `MsaOnly`) and
    /// Mode B (`Vep3dOnly`) surviving proposals across distinct domains.
    #[serde(rename = "mixed_msa_and_vep_3d")]
    MixedMsaAndVep3d = 4,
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
            Self::MsaPlusVep => "msa_plus_vep",
            Self::Vep3dOnly => "vep_3d_only",
            Self::MixedMsaAndVep3d => "mixed_msa_and_vep_3d",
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
    if !has_peptide_bond_continuity(prev, curr) || !is_finite_xyz(curr.ca) || !is_finite_xyz(curr.c)
    {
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

/// Minimum `PVVEP05` `Struct3dTowerV3` ΔΔG (nats) required to clear the 3D steric/electrostatic
/// clash veto in Mode A (`MsaPlusVep`, `INV-VEP-PROSS-DUAL-5`).
pub const PROSS_VEP_MODE_A_MIN_DDG_NATS: f32 = 0.0;

/// Minimum `PVVEP05` `Struct3dTowerV3` ΔΔG margin (`1.00 nat`, i.e., $P(\text{alt})/P(\text{WT})
/// \ge e \approx 2.72\times$) required for pure 3D-only Mode B rescue (`Vep3dOnly`) on
/// shallow-MSA / orphan globular constructs (`INV-VEP-PROSS-DUAL-5`).
pub const PROSS_VEP_MODE_B_MIN_DDG_NATS: f32 = 1.00;

/// Minimum partial-MSA effective depth (`Neff >= 2.0`) activating the ultraconserved / JET
/// site-level conservation veto in Mode B 3D-only rescue (while retaining pure 3D rescue on true
/// singletons `Neff = 1.0` / `has_msa_coverage == false`).
pub const PROSS_VEP_MODE_B_PARTIAL_MSA_MIN_NEFF: f32 = 2.0;

/// Minimum partial-MSA effective depth (`Neff >= 5.0`) activating target-level evolutionary
/// compatibility checks on moderately conserved Mode B columns (`0.50 < H <= 1.20` bits).
const PROSS_VEP_MODE_B_CONDITIONAL_TARGET_MIN_NEFF: f32 = 5.0;

/// Minimum partial-MSA column occupancy (`>= 0.50`) for Mode B conservation vetoes.
pub const PROSS_VEP_MODE_B_PARTIAL_MSA_MIN_OCC: f32 = 0.50;

/// Maximum Shannon entropy (`<= 0.50` bits) defining an ultraconserved column vetoed in Mode B.
pub const PROSS_VEP_MODE_B_PARTIAL_MSA_MAX_ENTROPY_BITS: f32 = 0.50;

/// Top-20% JET evolutionary trace conservation threshold (`t_jet >= 0.80`) vetoed in Mode B.
const PROSS_VEP_MODE_B_MAX_T_JET: f32 = 0.80;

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

/// Optional Bjellqvist pH 7.40 colloidal charge-sign exclusion applied during per-site `PROSS`
/// target selection (`INV-PROSS-COLLOIDAL-TARGET-FALLBACK-1`, `1 byte`, niche-optimized).
///
/// Evaluated strictly after `evo -> vep -> delta_sap <= -0.15` so qualifying hydrophobic sites
/// fall back to their highest-scoring colloidally-safe target (`N/Q/S/T` or stabilizing opposite
/// charge `K/R` / `D/E`) while preserving `INV-T1-2` mutually-exclusive per-gate accounting and
/// cumulative post-hoc colloidal safety.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProssColloidalChargeSignPolicy {
    /// Construct is safely away from the pH 7.40 precipitation zone; all targets allowed.
    #[default]
    AllowAll = 0,
    /// Exclude net-acidic targets (`D`, `E`) that push positive low-`|Z|` constructs toward `pI ≈ 7.40`.
    ExcludeAcidic = 1,
    /// Exclude net-basic targets (`K`, `R`) that push negative low-`|Z|` constructs toward `pI ≈ 7.40`.
    ExcludeBasic = 2,
    /// Exclude both acidic (`D`, `E`) and basic (`K`, `R`) targets, allowing only neutral polar `N/Q/S/T`.
    ExcludeAllCharged = 3,
}

const _: () = assert!(core::mem::size_of::<ProssColloidalChargeSignPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ProssColloidalChargeSignPolicy>>() == 1);

impl ProssColloidalChargeSignPolicy {
    #[inline]
    #[must_use]
    pub const fn allows_target(self, target_res: Residue) -> bool {
        match self {
            Self::AllowAll => true,
            Self::ExcludeAcidic => !matches!(target_res, Residue::D | Residue::E),
            Self::ExcludeBasic => !matches!(target_res, Residue::K | Residue::R),
            Self::ExcludeAllCharged => !matches!(
                target_res,
                Residue::D | Residue::E | Residue::K | Residue::R
            ),
        }
    }
}

/// Dual-mode `PVVEP05` `Struct3dTowerV3` 3D structural guidance attached to
/// [`ProssRescueOptions`] (`INV-VEP-PROSS-DUAL-5`, `INV-W3-PROSS-DUAL-3`).
#[derive(Copy, Clone, Debug)]
pub enum ProssVepGuidance<'a> {
    /// Mode A (`Neff >= 20`): Goldenzweig et al. (2016) PROSS independent dual-gate admission
    /// (`pssm_log2_odds >= 0.0 && homolog_freq_pct >= 5` AND `vep_ddg >= 0.0` nats; both must
    /// individually pass), selecting per-position targets by structural stability (`vep_ddg_nats`
    /// descending, then `pssm_log2_odds` descending) without uncalibrated additive log-odds blending.
    MsaPlusVep { ddg_log_odds: &'a [[f32; 20]] },
    /// Mode B (`Neff < 20` or orphan): pure 3D `PVVEP05` rescue (`vep_ddg >= +1.00` nats)
    /// under strict folded-globular quality (`pLDDT >= 70` / non-mobile B-factor), `HSE <= 12`,
    /// `SAP-8Å`, protection, and partial-MSA ultraconserved guards.
    Vep3dOnly {
        ddg_log_odds: &'a [[f32; 20]],
        clade_neff: f32,
    },
}

/// Cohesive domain options for [`propose_pross_surface_rescue_ranked_with_options`]
/// (`INV-LANE1-PROSS-SAP-4`, `INV-VEP-PROSS-DUAL-5`, `INV-PROSS-COLLOIDAL-TARGET-FALLBACK-1`).
#[derive(Copy, Clone, Debug, Default)]
pub struct ProssRescueOptions<'a> {
    pub backbone_filter: ProssBackboneFilter<'a>,
    pub quality_track: PerResidue3dQuality<'a>,
    pub vep_guidance: Option<ProssVepGuidance<'a>>,
    pub colloidal_charge_policy: ProssColloidalChargeSignPolicy,
}

/// Mutually-exclusive per-gate site accounting for 3D `PROSS` surface solubilization rescue
/// (`INV-T1-2`). Every exposed `SAP-8Å`-qualifying site (`sap_qualifying_sites`) is accounted for
/// either as an accepted proposal or under its exact rejecting gate so downstream diagnostics
/// never misreport gated hydrophobic patches as already-hydrophilic surfaces.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProssGateRejectionCounts {
    /// Exposed sites (`hse_up <= 12`) satisfying the `SAP-8Å` hydrophobic patch criterion.
    pub sap_qualifying_sites: u16,
    /// Exposed sites below the `SAP-8Å` hydrophobic patch threshold.
    pub sap_below_threshold: u16,
    /// Sites excluded by `hse_up > SURFACE_LIABILITY_HSE_UP_MAX` (`12`).
    pub buried_hse: u16,
    /// `SAP`-qualifying sites protected as active/cofactor/interface/conserved-patch residues.
    pub protected_site: u16,
    /// `SAP`-qualifying sites excluded as structural Proline or positive-$\phi$ Glycine.
    pub backbone_pro_or_pos_phi_gly: u16,
    /// `SAP`-qualifying sites excluded as disulfide-bridged or metal-coordinated Cysteine.
    pub cys_redox_locked: u16,
    /// `SAP`-qualifying sites rejected by MSA coverage, occupancy, conservation, or PSSM compatibility.
    pub msa_conserved_or_low_occ: u16,
    /// `SAP`-qualifying sites rejected by `PVVEP05` 3D clash veto or globular quality gate.
    pub vep_vetoed: u16,
    /// `SAP`-qualifying sites where no solubilizing target cleared `delta_sap <= -0.15` (or non-canonical WT).
    pub insufficient_delta_sap: u16,
    /// `SAP`-qualifying sites where every passing biophysical target was excluded by Bjellqvist
    /// pH 7.40 colloidal charge-sign or cumulative isoelectric safety (`INV-PROSS-COLLOIDAL-TARGET-FALLBACK-1`).
    pub colloidal_charge_blocked: u16,
    /// Ranked proposals suppressed by the `<= 4.0 Å` same-sign electrostatic clash filter.
    pub electrostatic_clash: u16,
}

impl ProssGateRejectionCounts {
    /// Accumulates per-domain rejection counts across a multi-domain construct without overflow.
    pub fn saturating_add_assign(&mut self, other: Self) {
        self.sap_qualifying_sites = self
            .sap_qualifying_sites
            .saturating_add(other.sap_qualifying_sites);
        self.sap_below_threshold = self
            .sap_below_threshold
            .saturating_add(other.sap_below_threshold);
        self.buried_hse = self.buried_hse.saturating_add(other.buried_hse);
        self.protected_site = self.protected_site.saturating_add(other.protected_site);
        self.backbone_pro_or_pos_phi_gly = self
            .backbone_pro_or_pos_phi_gly
            .saturating_add(other.backbone_pro_or_pos_phi_gly);
        self.cys_redox_locked = self.cys_redox_locked.saturating_add(other.cys_redox_locked);
        self.msa_conserved_or_low_occ = self
            .msa_conserved_or_low_occ
            .saturating_add(other.msa_conserved_or_low_occ);
        self.vep_vetoed = self.vep_vetoed.saturating_add(other.vep_vetoed);
        self.insufficient_delta_sap = self
            .insufficient_delta_sap
            .saturating_add(other.insufficient_delta_sap);
        self.colloidal_charge_blocked = self
            .colloidal_charge_blocked
            .saturating_add(other.colloidal_charge_blocked);
        self.electrostatic_clash = self
            .electrostatic_clash
            .saturating_add(other.electrostatic_clash);
    }

    /// Formats a concise human- and agent-legible non-zero rejection breakdown string.
    #[must_use]
    pub fn format_non_zero_breakdown(&self) -> String {
        let mut parts = Vec::with_capacity(8);
        for (label, count) in [
            ("protected_site", self.protected_site),
            ("msa_conserved_or_low_occ", self.msa_conserved_or_low_occ),
            ("vep_vetoed", self.vep_vetoed),
            (
                "backbone_pro_or_pos_phi_gly",
                self.backbone_pro_or_pos_phi_gly,
            ),
            ("cys_redox_locked", self.cys_redox_locked),
            ("insufficient_delta_sap", self.insufficient_delta_sap),
            ("colloidal_charge_blocked", self.colloidal_charge_blocked),
            ("electrostatic_clash", self.electrostatic_clash),
        ] {
            if count > 0 {
                parts.push(format!("{label}={count}"));
            }
        }
        parts.join(", ")
    }
}

/// Typed outcome of [`propose_pross_surface_rescue_ranked_with_options`] replacing bare `Vec` returns
/// so callers distinguish clean surfaces from fully gated hydrophobic patches (`INV-T1-2`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProssRescueOutcome {
    pub proposals: Vec<ProssRescueMutationDto>,
    pub gate_rejections: ProssGateRejectionCounts,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum ProssSiteGateReject {
    MsaConservedOrLowOcc,
    VepVetoed,
    InsufficientDeltaSap,
    ColloidalChargeBlocked,
}

#[derive(Copy, Clone)]
struct ProssCandidateScore {
    target_res: Residue,
    evidence_tier: ProssEvidenceTier,
    pssm_log2_odds: Option<f32>,
    homolog_freq_pct: Option<u8>,
    vep_ddg_nats: Option<f32>,
    delta_sap: f32,
}

impl ProssCandidateScore {
    /// Non-additive primary/secondary margins (`FilterScan` hierarchy: 3D stability first, then PSSM).
    #[inline]
    fn non_additive_margins(self) -> (f32, f32) {
        match self.evidence_tier {
            ProssEvidenceTier::MsaPlusVep => (
                self.vep_ddg_nats.unwrap_or(f32::NEG_INFINITY),
                self.pssm_log2_odds.unwrap_or(f32::NEG_INFINITY),
            ),
            ProssEvidenceTier::MsaOnly => (self.pssm_log2_odds.unwrap_or(f32::NEG_INFINITY), 0.0),
            ProssEvidenceTier::Vep3dOnly => (self.vep_ddg_nats.unwrap_or(f32::NEG_INFINITY), 0.0),
            ProssEvidenceTier::Unscored => (f32::NEG_INFINITY, f32::NEG_INFINITY),
        }
    }
}

#[inline]
fn round_2dp(val: f32) -> f32 {
    (val * 100.0).round() / 100.0
}

#[inline]
fn is_better_pross_candidate(cand: ProssCandidateScore, best: ProssCandidateScore) -> bool {
    let (cand_primary, cand_secondary) = cand.non_additive_margins();
    let (best_primary, best_secondary) = best.non_additive_margins();
    cand.evidence_tier
        .cmp(&best.evidence_tier)
        .then_with(|| cand_primary.total_cmp(&best_primary))
        .then_with(|| cand_secondary.total_cmp(&best_secondary))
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
    vep_row: Option<&[f32; 20]>,
    colloidal_policy: ProssColloidalChargeSignPolicy,
) -> Result<ProssCandidateScore, ProssSiteGateReject> {
    let mut best: Option<ProssCandidateScore> = None;
    let mut any_evo_passed = false;
    let mut any_vep_passed = false;
    let mut any_delta_sap_passed = false;
    for &target_res in &PROSS_SOLUBILIZING_TARGETS {
        if target_res == prior.wt_residue {
            continue;
        }
        let t_idx = target_res.as_usize();
        // Independent Gate 1 (Goldenzweig et al. 2016): evolutionary PSSM tolerance + homolog freq.
        let log2_odds = prior.aa_log2_odds[t_idx];
        let freq_pct = prior.aa_freq_pct[t_idx];
        if !log2_odds.is_finite() || log2_odds < 0.0 || freq_pct < 5 {
            continue;
        }
        any_evo_passed = true;
        // Independent Gate 2 (Goldenzweig et al. 2016): structural stability margin when 3D VEP is
        // available; a favorable PSSM score can never rescue a destabilizing 3D term (or vice versa).
        let vep_ddg_nats = match vep_row {
            Some(row) => {
                let ddg = row[t_idx];
                if !ddg.is_finite() || ddg < PROSS_VEP_MODE_A_MIN_DDG_NATS {
                    continue;
                }
                Some(ddg)
            }
            None => None,
        };
        any_vep_passed = true;
        let bm_target = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[t_idx];
        let delta_sap = ((exposure * (bm_target - bm_wt)) * 1000.0).round() / 1000.0;
        if delta_sap > -0.15 {
            continue;
        }
        any_delta_sap_passed = true;
        if !colloidal_policy.allows_target(target_res) {
            continue;
        }
        let evidence_tier = if vep_ddg_nats.is_some() {
            ProssEvidenceTier::MsaPlusVep
        } else {
            ProssEvidenceTier::MsaOnly
        };
        let cand = ProssCandidateScore {
            target_res,
            evidence_tier,
            pssm_log2_odds: Some(log2_odds),
            homolog_freq_pct: Some(freq_pct),
            vep_ddg_nats,
            delta_sap,
        };
        if best.is_none_or(|b| is_better_pross_candidate(cand, b)) {
            best = Some(cand);
        }
    }
    best.ok_or(if !any_evo_passed {
        ProssSiteGateReject::MsaConservedOrLowOcc
    } else if !any_vep_passed {
        ProssSiteGateReject::VepVetoed
    } else if !any_delta_sap_passed {
        ProssSiteGateReject::InsufficientDeltaSap
    } else {
        ProssSiteGateReject::ColloidalChargeBlocked
    })
}

fn select_pross_mode_b_target(
    prior: &ResidueEvolutionaryPrior,
    bm_wt: f32,
    exposure: f32,
    vep_row: &[f32; 20],
    require_moderate_conservation_compat: bool,
    colloidal_policy: ProssColloidalChargeSignPolicy,
) -> Result<ProssCandidateScore, ProssSiteGateReject> {
    let mut best: Option<ProssCandidateScore> = None;
    let mut any_evo_passed = false;
    let mut any_vep_passed = false;
    let mut any_delta_sap_passed = false;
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
        any_evo_passed = true;
        let ddg = vep_row[t_idx];
        if !ddg.is_finite() || ddg < PROSS_VEP_MODE_B_MIN_DDG_NATS {
            continue;
        }
        any_vep_passed = true;
        let bm_target = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[t_idx];
        let delta_sap = ((exposure * (bm_target - bm_wt)) * 1000.0).round() / 1000.0;
        if delta_sap > -0.15 {
            continue;
        }
        any_delta_sap_passed = true;
        if !colloidal_policy.allows_target(target_res) {
            continue;
        }
        let cand = ProssCandidateScore {
            target_res,
            evidence_tier: ProssEvidenceTier::Vep3dOnly,
            pssm_log2_odds: prior
                .has_msa_coverage
                .then_some(prior.aa_log2_odds[t_idx])
                .filter(|v| v.is_finite()),
            homolog_freq_pct: prior.has_msa_coverage.then_some(prior.aa_freq_pct[t_idx]),
            vep_ddg_nats: Some(ddg),
            delta_sap,
        };
        if best.is_none_or(|b| is_better_pross_candidate(cand, b)) {
            best = Some(cand);
        }
    }
    best.ok_or(if !any_evo_passed {
        ProssSiteGateReject::MsaConservedOrLowOcc
    } else if !any_vep_passed {
        ProssSiteGateReject::VepVetoed
    } else if !any_delta_sap_passed {
        ProssSiteGateReject::InsufficientDeltaSap
    } else {
        ProssSiteGateReject::ColloidalChargeBlocked
    })
}

fn select_pross_site_target(
    prior: &ResidueEvolutionaryPrior,
    atom_idx: usize,
    bm_wt: f32,
    exposure: f32,
    options: &ProssRescueOptions<'_>,
    exp_z_scores: Option<&[f32]>,
) -> Result<ProssCandidateScore, ProssSiteGateReject> {
    let colloidal_policy = options.colloidal_charge_policy;
    match options.vep_guidance {
        None => {
            if !prior.has_msa_coverage || !prior.occupancy.is_finite() || prior.occupancy < 0.75 {
                return Err(ProssSiteGateReject::MsaConservedOrLowOcc);
            }
            select_pross_mode_a_target(prior, bm_wt, exposure, None, colloidal_policy)
        }
        Some(ProssVepGuidance::MsaPlusVep { ddg_log_odds }) => {
            if !prior.has_msa_coverage || !prior.occupancy.is_finite() || prior.occupancy < 0.75 {
                return Err(ProssSiteGateReject::MsaConservedOrLowOcc);
            }
            select_pross_mode_a_target(
                prior,
                bm_wt,
                exposure,
                ddg_log_odds.get(atom_idx),
                colloidal_policy,
            )
        }
        Some(ProssVepGuidance::Vep3dOnly {
            ddg_log_odds,
            clade_neff,
        }) => {
            if !clade_neff.is_finite()
                || !options
                    .quality_track
                    .is_globular_structured_at(exp_z_scores, atom_idx)
            {
                return Err(ProssSiteGateReject::VepVetoed);
            }
            let mut require_moderate_conservation_compat = false;
            if prior.has_msa_coverage {
                if !prior.occupancy.is_finite() {
                    return Err(ProssSiteGateReject::MsaConservedOrLowOcc);
                }
                if prior.occupancy >= PROSS_VEP_MODE_B_PARTIAL_MSA_MIN_OCC
                    && clade_neff >= PROSS_VEP_MODE_B_PARTIAL_MSA_MIN_NEFF
                {
                    let site_conserved_veto = !prior.shannon_entropy_bits.is_finite()
                        || prior.shannon_entropy_bits
                            <= PROSS_VEP_MODE_B_PARTIAL_MSA_MAX_ENTROPY_BITS
                        || prior
                            .t_jet
                            .get()
                            .is_some_and(|t| t >= PROSS_VEP_MODE_B_MAX_T_JET);
                    if site_conserved_veto {
                        return Err(ProssSiteGateReject::MsaConservedOrLowOcc);
                    }
                    require_moderate_conservation_compat = clade_neff
                        >= PROSS_VEP_MODE_B_CONDITIONAL_TARGET_MIN_NEFF
                        && prior.shannon_entropy_bits <= HOTSPOT_ENTROPY_THRESHOLD_BITS;
                }
            }
            let Some(vep_row) = ddg_log_odds.get(atom_idx) else {
                return Err(ProssSiteGateReject::VepVetoed);
            };
            select_pross_mode_b_target(
                prior,
                bm_wt,
                exposure,
                vep_row,
                require_moderate_conservation_compat,
                colloidal_policy,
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
    electrostatic_clash_count: &mut u16,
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
                    *electrostatic_clash_count = electrostatic_clash_count.saturating_add(1);
                    continue;
                }
                accepted_charged.push((sign, cb, vc));
            }
        }
        accepted.push(prop.dto);
    }
    accepted
}

fn evaluate_pross_site_with_gates(
    spot: &ResidueSpatialHotspot,
    prior: &ResidueEvolutionaryPrior,
    options: &ProssRescueOptions<'_>,
    canon_gaps: Option<&[PolymerGapRun]>,
    exp_z_scores: Option<&[f32]>,
    rejects: &mut ProssGateRejectionCounts,
) -> Option<RankedProssProposal> {
    let construct_pos = prior.construct_pos?;
    if spot.hse_up > SURFACE_LIABILITY_HSE_UP_MAX {
        rejects.buried_hse = rejects.buried_hse.saturating_add(1);
        return None;
    }
    let qualifies_sap = spot.sap_8a >= SAP_8A_PATCH_THRESHOLD
        || (is_surface_hydrophobic_wt(prior.wt_residue) && spot.sap_8a >= 0.45);
    if !qualifies_sap {
        rejects.sap_below_threshold = rejects.sap_below_threshold.saturating_add(1);
        return None;
    }
    rejects.sap_qualifying_sites = rejects.sap_qualifying_sites.saturating_add(1);
    if prior.is_protected_site {
        rejects.protected_site = rejects.protected_site.saturating_add(1);
        return None;
    }
    let atom_idx = usize::from(spot.residue_idx);
    let is_pos_phi_gly = match (options.backbone_filter, canon_gaps) {
        (ProssBackboneFilter::BackboneAtoms { atoms, .. }, Some(gaps)) => {
            is_positive_phi_glycine_canonical(atoms, atom_idx, prior.wt_residue, gaps)
        }
        _ => false,
    };
    if prior.wt_residue == Residue::P || is_pos_phi_gly {
        rejects.backbone_pro_or_pos_phi_gly = rejects.backbone_pro_or_pos_phi_gly.saturating_add(1);
        return None;
    }
    if matches!(
        spot.cys_redox_state,
        Some(CysRedoxState::DisulfideBridged | CysRedoxState::MetalCoordinated)
    ) {
        rejects.cys_redox_locked = rejects.cys_redox_locked.saturating_add(1);
        return None;
    }
    let wt_idx = prior.wt_residue.as_usize();
    let exposure = (1.0 - f32::from(spot.hse_up) / 14.0).max(0.0);
    if wt_idx >= 20 || exposure <= 0.0 {
        rejects.insufficient_delta_sap = rejects.insufficient_delta_sap.saturating_add(1);
        return None;
    }
    let bm_wt = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[wt_idx];
    match select_pross_site_target(prior, atom_idx, bm_wt, exposure, options, exp_z_scores) {
        Ok(chosen) => Some(RankedProssProposal {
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
                vep_ddg_log_odds: chosen.vep_ddg_nats.map(round_2dp),
            },
            atom_idx,
            charge_sign: ProssFormalChargeSign::from_residue(chosen.target_res),
        }),
        Err(ProssSiteGateReject::MsaConservedOrLowOcc) => {
            rejects.msa_conserved_or_low_occ = rejects.msa_conserved_or_low_occ.saturating_add(1);
            None
        }
        Err(ProssSiteGateReject::VepVetoed) => {
            rejects.vep_vetoed = rejects.vep_vetoed.saturating_add(1);
            None
        }
        Err(ProssSiteGateReject::InsufficientDeltaSap) => {
            rejects.insufficient_delta_sap = rejects.insufficient_delta_sap.saturating_add(1);
            None
        }
        Err(ProssSiteGateReject::ColloidalChargeBlocked) => {
            rejects.colloidal_charge_blocked = rejects.colloidal_charge_blocked.saturating_add(1);
            None
        }
    }
}

/// Proposes all ranked evolutionarily and/or structurally tolerated surface-solubilizing point
/// mutations (`E16`, Goldenzweig et al. 2016 PROSS + `PVVEP05` 3D guidance) without
/// applying [`MAX_REPORTED_PROSS_MUTATIONS`], returning a typed [`ProssRescueOutcome`] with
/// mutually-exclusive per-gate site accounting (`INV-LANE1-PROSS-SAP-4`,
/// `INV-VEP-PROSS-DUAL-5`, `INV-T1-2`).
#[must_use]
pub fn propose_pross_surface_rescue_ranked_with_options(
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    options: ProssRescueOptions<'_>,
) -> ProssRescueOutcome {
    let n = hotspots.len().min(priors.len());
    let canon_gaps = match options.backbone_filter {
        ProssBackboneFilter::Unconstrained => None,
        ProssBackboneFilter::BackboneAtoms { atoms, gap_runs } => {
            Some(canonicalize_polymer_gap_runs(gap_runs, atoms.len()))
        }
    };
    let exp_z_scores = match (options.vep_guidance, options.quality_track) {
        (
            Some(ProssVepGuidance::Vep3dOnly { .. }),
            PerResidue3dQuality::ExperimentalHalfBFactor(qs),
        ) => Some(compute_experimental_bfactor_z_scores(qs, qs.len().max(n))),
        _ => None,
    };
    let mut proposals: Vec<RankedProssProposal> = Vec::new();
    let mut gate_rejections = ProssGateRejectionCounts::default();

    for i in 0..n {
        if let Some(prop) = evaluate_pross_site_with_gates(
            &hotspots[i],
            &priors[i],
            &options,
            canon_gaps.as_deref(),
            exp_z_scores.as_deref(),
            &mut gate_rejections,
        ) {
            proposals.push(prop);
        }
    }

    proposals.sort_by(|a, b| {
        let (a_tier, a_pri, a_sec) = a.dto.independent_evidence_rank_key();
        let (b_tier, b_pri, b_sec) = b.dto.independent_evidence_rank_key();
        a.dto
            .predicted_delta_sap_8a
            .total_cmp(&b.dto.predicted_delta_sap_8a)
            .then_with(|| b_tier.cmp(&a_tier))
            .then_with(|| b_pri.total_cmp(&a_pri))
            .then_with(|| b_sec.total_cmp(&a_sec))
            .then_with(|| a.dto.position_1based.cmp(&b.dto.position_1based))
    });
    let accepted = filter_same_sign_electrostatic_clashes(
        proposals,
        options.backbone_filter,
        &mut gate_rejections.electrostatic_clash,
    );
    ProssRescueOutcome {
        proposals: accepted,
        gate_rejections,
    }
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
            vep_guidance: None,
            colloidal_charge_policy: ProssColloidalChargeSignPolicy::AllowAll,
        },
    )
    .proposals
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
