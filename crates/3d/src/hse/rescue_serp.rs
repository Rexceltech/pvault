//! 3D Surface-Entropy Reduction (`SERp`) Crystallization Patch Detection (`E18`,
//! `INV-CONSTRUCT-RESCUE-3D-1`, `INV-D2-SERP-APPLICABILITY-5`, `INV-S3A-VHH-FR2-2`,
//! `INV-S3A-TREVINO-3`): Derewenda (2004/2011) `K/E/Q -> Ala/Thr/Tyr` surface-entropy reduction,
//! Goldschmidt et al. (2007) `SERp`-inspired dimensionless composite ranking, Trevino, Scholtz &
//! Pace (2007) solubility preservation, Carugo & Argos (1997) normalized $B'$-factor $z$-scores
//! (`RM-120`), and Muyldermans (2013) camelid VHH FR2 hallmark protection.

use super::dto::{
    CysRedoxState, HOTSPOT_HSE_UP_THRESHOLD, HotspotQuadrant, MAX_REPORTED_SERP_PATCHES,
    PerResidue3dQuality, ResidueEvolutionaryPrior, ResidueSpatialHotspot, SAP_8A_PATCH_THRESHOLD,
    SerpPatchDto,
};
use super::exposure::is_peptide_window_contiguous;
use crate::dssp::compute_dssp_secondary_structure_with_gaps;
use crate::nerf::BackboneResidueAtoms;
use pvault_core::BLACK_MOULD_SHIFTED_HYDROPHOBICITY;
use pvault_core::types::{PolymerGapRun, Pos1, Residue, canonicalize_polymer_gap_runs};

/// Minimum `AlphaFold2` predicted `pLDDT` confident-backbone threshold (`>= 70`, Jumper et al. 2021
/// *Nature* 596:583–589; Piovesan et al. 2022 *Protein Sci.* 31:e4466) required on every residue
/// of a `SERp` crystallization patch (`INV-D2-SERP-APPLICABILITY-5`).
pub const SERP_MIN_PLDDT: u8 = 70;

/// Maximum Carugo–Argos normalized experimental B-factor $z$-score (`3.5`) paired with high
/// absolute $B \ge 80.0\text{ \AA}^2$ (`half_b >= 160`) before rejecting hyper-mobile experimental
/// loops from `SERp` patch proposals (`INV-D2-SERP-APPLICABILITY-5`).
pub const SERP_MAX_EXP_BFACTOR_Z: f32 = 3.5;

/// Half-B-factor threshold (`160` = `80.0 Å²`) paired with [`SERP_MAX_EXP_BFACTOR_Z`] to reject
/// hyper-mobile unanchored experimental loops from `SERp` (`INV-D2-SERP-APPLICABILITY-5`).
pub const SERP_MAX_EXP_HALF_BFACTOR: u8 = 160;

/// Window-level Trevino, Scholtz & Pace (2007) solubility-guard mean `SAP-8Å` hydrophobicity
/// threshold (`0.65`) triggering polar `K->S`/`Q->T` and `Glu`-retention guarding across `SERp`
/// patch proposal, variant synthesis, and coherence verification (`INV-S3A-TREVINO-3`).
pub const SERP_TREVINO_GUARD_MEAN_SAP_THRESHOLD: f32 = 0.65;

/// Returns `true` iff mutating `wt -> alt` violates the Trevino, Scholtz & Pace (2007) solubility
/// guard under the guarded regime (`INV-S3A-TREVINO-3`): forbids any `Glu -> *` substitution
/// (retaining solubilizing negative charge) and any `Lys/Gln -> Ala` substitution (permitting polar
/// `K -> S` and `Q -> T`).
#[inline]
#[must_use]
pub const fn is_trevino_forbidden_mutation(wt: Residue, alt: Residue) -> bool {
    matches!(wt, Residue::E) || (matches!(wt, Residue::K | Residue::Q) && matches!(alt, Residue::A))
}

/// Parses a single canonical `SERp` substitution token (e.g., `"K142S"`, `"E143A"`) into
/// `(wt_residue, pos_1based, target_residue)`.
///
/// Operates strictly on trimmed ASCII bytes with zero heap allocation, rejecting tokens with
/// `len < 3`, non-ASCII or non-digit position characters (including leading `+`), `pos == 0`,
/// `u16` overflow, non-canonical residue symbols, or no-op substitutions (`tgt == wt`).
#[inline]
#[must_use]
pub fn parse_serp_substitution_token<S>(token: &str) -> Option<(Residue, Pos1<S>, Residue)> {
    let bytes = token.trim().as_bytes();
    if bytes.len() < 3 {
        return None;
    }
    let mid = &bytes[1..bytes.len() - 1];
    if !mid.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let wt_res = Residue::from_ascii(bytes[0])?;
    let tgt_res = Residue::from_ascii(bytes[bytes.len() - 1])?;
    let pos1 = core::str::from_utf8(mid).ok()?.parse::<u16>().ok()?;
    let typed_pos = Pos1::<S>::new(pos1)?;
    (tgt_res != wt_res).then_some((wt_res, typed_pos, tgt_res))
}

impl<S> SerpPatchDto<S> {
    /// Lazily parses every token in [`Self::suggested_substitutions`] via
    /// [`parse_serp_substitution_token`] with zero heap allocation, yielding `None` for any
    /// malformed or no-op entry so callers can fail closed without truncation.
    #[inline]
    pub fn parse_substitutions(
        &self,
    ) -> impl Iterator<Item = Option<(Residue, Pos1<S>, Residue)>> + '_ {
        self.suggested_substitutions
            .iter()
            .map(|tok| parse_serp_substitution_token::<S>(tok))
    }
}

#[inline]
const fn is_serp_high_entropy_residue(res: Residue) -> bool {
    matches!(res, Residue::K | Residue::E | Residue::Q)
}

/// Number of rotatable heavy-atom side-chain torsion angles ($n_\chi$) for `SERp` wild-type and
/// substitution residues (`K=4`, `E/Q=3`, `S/T=1`, `A=0`). Under an independent 3-state staggered
/// rotamer model ($S_{\text{conf}} / (R \ln 3) = n_\chi$), $\max(0, n_\chi(w) - n_\chi(t))$ gives
/// exact dimensionless conformational-entropy reduction units matching Pickett & Sternberg (1993)
/// ordering ($K > E \approx Q > S \approx T > A$).
#[inline]
const fn serp_rotatable_chi_count(res: Residue) -> u8 {
    match res {
        Residue::K => 4,
        Residue::E | Residue::Q => 3,
        Residue::S | Residue::T => 1,
        _ => 0,
    }
}

/// Maximum conformational-entropy reduction across a 3-substitution `SERp` patch (`3 × 4 = 12`
/// heavy-atom torsions frozen for `KKK -> AAA`).
const SERP_MAX_PATCH_DELTA_CHI: f32 = 12.0;

/// Convex dimensionless weights for [`compute_serp_dimensionless_score`] (sum = `1.00`).
const SERP_WEIGHT_ENTROPY_REDUCTION: f32 = 0.55;
const SERP_WEIGHT_EXPOSURE: f32 = 0.15;
const SERP_WEIGHT_VARIABILITY: f32 = 0.15;
const SERP_WEIGHT_MOBILITY: f32 = 0.15;

/// Computes the Goldschmidt et al. (2007) `SERp`-inspired **dimensionless composite ranking score**
/// in `[0.0, 1.0]` (`INV-W3-SERP-DIMLESS-2`):
///
/// $$R_{\text{SERp}} = 0.55\,\hat{S}_{\text{red}} + 0.15\,\hat{E}_{\text{exp}} + 0.15\,\hat{M}_{\text{evo}} + 0.15\,\hat{B}_{\text{mob}}$$
///
/// where every component is strictly dimensionless in `[0, 1]`:
/// - $\hat{S}_{\text{red}} = \text{clamp}(\Delta n_\chi / 12, 0, 1)$ (Derewenda 2004/2011 K/E/Q conformational entropy reduction capacity),
/// - $\hat{E}_{\text{exp}} = \text{clamp}(1 - \overline{\text{HSE}}_{\text{up}} / 10, 0, 1)$ (normalized outward solvent exposure),
/// - `M_evo = clamp(mean_H_bits / log2(20), 0, 1)` (normalized evolutionary variability = `1 - C_Shannon`),
/// - `B_mob` in `[0, 1]` (mean clamped Carugo & Argos 1997 positive `z_B / 3.0`; `0.0` on unannotated/predicted models).
///
/// Note: This is a local dimensionless composite heuristic inspired by Goldschmidt et al. (2007),
/// Derewenda (2004/2011), and Carugo & Argos (1997), not a verbatim formula from Derewenda (2011).
#[inline]
#[must_use]
fn compute_serp_dimensionless_score(
    delta_chi_total: u8,
    mean_hse: f32,
    mean_entropy_bits: f32,
    mean_norm_mobility: f32,
) -> f32 {
    let s_red = (f32::from(delta_chi_total) / SERP_MAX_PATCH_DELTA_CHI).clamp(0.0, 1.0);
    let e_exp = if mean_hse.is_finite() {
        (1.0 - mean_hse / f32::from(HOTSPOT_HSE_UP_THRESHOLD)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let m_evo = if mean_entropy_bits.is_finite() {
        (mean_entropy_bits / pvault_core::blosum::LOG2_20_BITS).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let b_mob = if mean_norm_mobility.is_finite() {
        mean_norm_mobility.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (SERP_WEIGHT_ENTROPY_REDUCTION * s_red
        + SERP_WEIGHT_EXPOSURE * e_exp
        + SERP_WEIGHT_VARIABILITY * m_evo
        + SERP_WEIGHT_MOBILITY * b_mob)
        .clamp(0.0, 1.0)
}

pub use pvault_core::biophysics::immunoglobulin::build_camelid_vhh_fr2_protected_mask;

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

struct SerpPatchSubstitutions {
    suggested_substitutions: Vec<String>,
    patch_guarded: bool,
    delta_chi_total: u8,
}

fn build_serp_substitutions(
    hotspots: &[ResidueSpatialHotspot],
    priors: &[ResidueEvolutionaryPrior],
    keq_indices: &[usize],
    window_solubility_guarded: bool,
) -> SerpPatchSubstitutions {
    let bm_ala = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[Residue::A.as_usize()];
    // INV-S3A-TREVINO-3: apply the Trevino, Scholtz & Pace (2007) solubility guard uniformly across
    // the entire patch whenever the window OR any candidate substitution breaches the SAP-8Å
    // ceiling, preventing mixed `K->S` + `E->A` patches when `trevino_solubility_guarded == true`.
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
    let mut delta_chi_total = 0u8;
    for &k_idx in keq_indices {
        let p = &priors[k_idx];
        let Some(pos_typed) = p.construct_pos else {
            continue;
        };
        let pos = pos_typed.get();
        let wt_ch = p.wt_residue.to_char();
        let target_res = if patch_guarded {
            match p.wt_residue {
                Residue::K => Some(Residue::S),
                Residue::Q => Some(Residue::T),
                _ => None, // Retain Glu (E) negative charge to prevent aggregation
            }
        } else {
            Some(Residue::A)
        };
        if let Some(tgt) = target_res {
            let tgt_ch = tgt.to_char();
            suggested_substitutions.push(format!("{wt_ch}{pos}{tgt_ch}"));
            let dchi = serp_rotatable_chi_count(p.wt_residue)
                .saturating_sub(serp_rotatable_chi_count(tgt));
            delta_chi_total = delta_chi_total.saturating_add(dchi);
        }
        if suggested_substitutions.len() >= 3 {
            break;
        }
    }
    SerpPatchSubstitutions {
        suggested_substitutions,
        patch_guarded,
        delta_chi_total,
    }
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

/// Returns `true` when residue `idx` fails the folded-loop confidence floor (`pLDDT < 70` on
/// predicted models per Jumper et al. 2021 / Piovesan et al. 2022, or hyper-mobile `B >= 80 Å²`
/// with `z > 3.5` on experimental models per Carugo & Argos 1997; `INV-D2-SERP-APPLICABILITY-5`).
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

struct SerpWindowAccum {
    sum_hse: f32,
    sum_sap: f32,
    max_sap: f32,
    sum_entropy: f32,
    sum_norm_mobility: f32,
    msa_count: usize,
    keq_indices: [usize; 5],
    keq_len: usize,
}

fn accumulate_serp_window(
    inp: &SerpEvalInputs<'_>,
    start: usize,
    end: usize,
    first_pos: u16,
) -> Option<SerpWindowAccum> {
    let mut acc = SerpWindowAccum {
        sum_hse: 0.0,
        sum_sap: 0.0,
        max_sap: 0.0,
        sum_entropy: 0.0,
        sum_norm_mobility: 0.0,
        msa_count: 0,
        keq_indices: [0; 5],
        keq_len: 0,
    };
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
        acc.sum_hse += f32::from(spot.hse_up);
        acc.sum_sap += spot.sap_8a;
        acc.max_sap = acc.max_sap.max(spot.sap_8a);
        if let Some(z) = inp.exp_z_scores.and_then(|zs| zs.get(idx).copied())
            && z.is_finite()
        {
            acc.sum_norm_mobility += z.clamp(0.0, 3.0) / 3.0;
        }
        if prior.has_msa_coverage {
            if !prior.shannon_entropy_bits.is_finite() {
                return None;
            }
            acc.msa_count += 1;
            acc.sum_entropy += prior.shannon_entropy_bits;
        }
        if is_serp_high_entropy_residue(prior.wt_residue)
            && spot.hse_up <= 8
            && prior.has_msa_coverage
            && prior.shannon_entropy_bits.is_finite()
            && prior.shannon_entropy_bits >= 0.80
        {
            acc.keq_indices[acc.keq_len] = idx;
            acc.keq_len += 1;
        }
    }
    Some(acc)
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

    let acc = accumulate_serp_window(inp, start, end, first_pos)?;
    if acc.keq_len < 2 || acc.msa_count < 2 {
        return None;
    }
    let inv_w = 1.0 / (win_len as f32);
    let mean_entropy = acc.sum_entropy / (acc.msa_count as f32);
    if !mean_entropy.is_finite() || mean_entropy < 0.80 {
        return None;
    }

    let mean_hse = (acc.sum_hse * inv_w * 100.0).round() / 100.0;
    let mean_sap = (acc.sum_sap * inv_w * 1000.0).round() / 1000.0;
    let mean_norm_mobility = acc.sum_norm_mobility * inv_w;
    // Trevino, Scholtz & Pace (2007) solubility guard: when the local neighborhood is already
    // moderately hydrophobic (`max_sap >= 0.80` or `mean_sap >= 0.65`), preserve solubilizing
    // Glu (`E`) negative charges and mutate Lys/Gln (`K/Q`) to polar Ser/Thr instead of Ala.
    let window_solubility_guarded =
        acc.max_sap >= 0.80 || mean_sap >= SERP_TREVINO_GUARD_MEAN_SAP_THRESHOLD;
    let subs = build_serp_substitutions(
        inp.hotspots,
        inp.priors,
        &acc.keq_indices[..acc.keq_len],
        window_solubility_guarded,
    );
    if subs.suggested_substitutions.len() < 2 {
        return None;
    }

    let motif: String = inp.priors[start..end]
        .iter()
        .map(|p| p.wt_residue.to_char())
        .collect();

    let end_pos_typed = inp.priors[end - 1].construct_pos?;
    let span = pvault_core::types::ConstructSpan1::try_new(first_pos_typed, end_pos_typed)?;
    let score = compute_serp_dimensionless_score(
        subs.delta_chi_total,
        mean_hse,
        mean_entropy,
        mean_norm_mobility,
    );
    Some((
        score,
        SerpPatchDto {
            span,
            motif,
            mean_hse_up: mean_hse,
            mean_sap_8a: mean_sap,
            mean_shannon_entropy_bits: (mean_entropy * 100.0).round() / 100.0,
            trevino_solubility_guarded: subs.patch_guarded,
            suggested_substitutions: subs.suggested_substitutions,
        },
    ))
}

/// Detects surface conformational-entropy reduction (`SERp`, Derewenda 2004/2011; Goldschmidt
/// et al. 2007) patches (`E18`) across exposed non-helical loops (`HSE-up <= 10`, $\ge 2$
/// `Lys`/`Glu`/`Gln` residues in a 3–5 aa window), enforcing the Trevino, Scholtz & Pace (2007)
/// solubility guard when local `SAP-8Å >= 0.80` (or mean `>= 0.65`) and weighting experimental
/// loop mobility via normalized Carugo & Argos (1997) $B'$-factor $z$-scores (`RM-120`).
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

/// Polymer-gap-aware `SERp` crystallization patch detector (`INV-D2-SERP-APPLICABILITY-5`,
/// `INV-D3-MULTIDOMAIN-3D-PROJECTION-4`, `INV-W3-SERP-DIMLESS-2`), returning **all** surviving
/// non-overlapping `(dimensionless_serp_score, SerpPatchDto)` tuples (`score in [0.0, 1.0]`)
/// sorted descending by score (tie-broken ascending by `span.start_1based()`) without prematurely
/// truncating to [`MAX_REPORTED_SERP_PATCHES`], so downstream colloidal charge guards can filter
/// before applying the reporting cap.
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
    let exp_z_scores = quality_track.exp_bfactor_z_scores(n);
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
    .take(MAX_REPORTED_SERP_PATCHES)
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
        // Full-length camelid VHH (6Y0E-like FR2 `WFRQAPGKEREF`, Trp41 at 0-based index 35)
        let vhh = residues_from_str(concat!(
            "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYY",
            "ADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAADRGSYYSDYWGQGTQVTVSS"
        ));
        let mask =
            build_camelid_vhh_fr2_protected_mask(&vhh).expect("VHH must produce protection mask");
        let w = 35usize;
        assert_eq!(vhh[w], Residue::W);
        // W36/IMGT41 at idx 35 -> hallmarks at idx 36 (F37), 43 (E44), 44 (R45), 46 (F47)
        for &idx in &[w + 1, w + 8, w + 9, w + 11] {
            assert!(mask[idx], "VHH hallmark index {idx} must be protected");
        }
        assert!(!mask[w], "W36 anchor itself is not in the 4-site tetrad");
        assert!(!mask[w + 7], "K43 outside tetrad remains unprotected");

        // Tandem bivalent VHH: both FR2 tetrads must be protected
        let mut tandem = vhh.clone();
        tandem.extend_from_slice(&vhh);
        let tmask = build_camelid_vhh_fr2_protected_mask(&tandem)
            .expect("Tandem VHH must produce protection mask");
        let offset = vhh.len();
        for &idx in &[
            w + 1,
            w + 8,
            w + 9,
            w + 11,
            offset + w + 1,
            offset + w + 8,
            offset + w + 9,
            offset + w + 11,
        ] {
            assert!(
                tmask[idx],
                "Tandem VHH hallmark index {idx} must be protected"
            );
        }

        // Classical human VH (`WVRQAPGKGLEW` — G44, L45) must NOT match
        let human_vh = residues_from_str(concat!(
            "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRY",
            "ADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
        ));
        assert!(
            build_camelid_vhh_fr2_protected_mask(&human_vh).is_none(),
            "Classical human VH FR2 must not trigger camelid VHH hallmark mask"
        );

        // Non-Ig short fragment with stray FR2 12-mer must NOT falsely trigger protection
        let stray_decoy = residues_from_str("AASGFWFRQAPGKEREFVAAIS");
        assert!(
            build_camelid_vhh_fr2_protected_mask(&stray_decoy).is_none(),
            "Non-Ig 22-aa decoy without IMGT triad must not trigger camelid VHH hallmark mask"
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
        let hydro = build_serp_substitutions(&hotspots, &priors, &keq_indices, false);
        assert!(!hydro.patch_guarded);
        assert_eq!(hydro.suggested_substitutions, vec!["K2A", "Q3A", "E4A"]);
        assert_eq!(hydro.delta_chi_total, 4 + 3 + 3);

        // Hydrophobic guarded patch forbids E mutations and uses K->S / Q->T uniformly
        let guarded = build_serp_substitutions(&hotspots, &priors, &keq_indices, true);
        assert!(guarded.patch_guarded);
        assert_eq!(guarded.suggested_substitutions, vec!["K2S", "Q3T"]);
        assert_eq!(guarded.delta_chi_total, 3 + 2);
    }

    #[test]
    fn serp_dimensionless_score_is_bounded_and_monotone_in_all_components() {
        let base = compute_serp_dimensionless_score(6, 5.0, 2.0, 0.2);
        assert!((0.0..=1.0).contains(&base));
        // Higher conformational entropy reduction -> strictly higher score
        assert!(compute_serp_dimensionless_score(10, 5.0, 2.0, 0.2) > base);
        // More exposed (lower mean_hse) -> strictly higher score
        assert!(compute_serp_dimensionless_score(6, 2.0, 2.0, 0.2) > base);
        // Higher evolutionary variability (lower conservation penalty) -> strictly higher score
        assert!(compute_serp_dimensionless_score(6, 5.0, 3.5, 0.2) > base);
        // Higher crystallographic B-factor mobility -> strictly higher score
        assert!(compute_serp_dimensionless_score(6, 5.0, 2.0, 0.8) > base);
        // Extremes stay within [0.0, 1.0] and non-finite inputs fail closed without NaN
        assert!((compute_serp_dimensionless_score(12, 0.0, 10.0, 1.0) - 1.0).abs() < 1e-6);
        assert!(compute_serp_dimensionless_score(0, 12.0, 0.0, 0.0).abs() < 1e-6);
        let nan_safe = compute_serp_dimensionless_score(6, f32::NAN, f32::INFINITY, f32::NAN);
        assert!(nan_safe.is_finite() && (0.0..=1.0).contains(&nan_safe));
    }

    fn build_six_serp_patch_fixture(
        has_msa: bool,
    ) -> (
        Vec<BackboneResidueAtoms>,
        Vec<ResidueSpatialHotspot>,
        Vec<ResidueEvolutionaryPrior>,
    ) {
        let mut seq_str = String::new();
        for patch_idx in 0..6 {
            seq_str.push_str("AAAAA");
            if patch_idx == 5 {
                seq_str.push_str("KEE");
            } else {
                seq_str.push_str("KEK");
            }
        }
        seq_str.push_str("AAAAA");
        let residues = residues_from_str(&seq_str);
        let n = residues.len();
        let atoms = (0..n)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "n < 100 fits exactly in f32")]
                let x = (i as f32) * 3.8;
                BackboneResidueAtoms {
                    n: [x - 1.2, 0.0, 0.0],
                    ca: [x, 0.0, 0.0],
                    c: [x + 1.2, 0.0, 0.0],
                    o: [x + 1.2, 1.2, 0.0],
                    cb: [x, -1.5, 0.0],
                }
            })
            .collect();
        let hotspots = (0..n)
            .map(|i| ResidueSpatialHotspot {
                residue_idx: u16::try_from(i).expect("idx"),
                hse_up: 3,
                hse_down: 2,
                coord_8a: 3,
                coord_10a: 5,
                shannon_entropy_bits: 2.0,
                contact_entropy_8a: 2.0,
                quadrant: HotspotQuadrant::SurfaceMutable,
                sap_8a: 0.25,
                cys_redox_state: None,
            })
            .collect();
        let priors = residues
            .iter()
            .enumerate()
            .map(|(i, &wt)| ResidueEvolutionaryPrior {
                construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
                wt_residue: wt,
                shannon_entropy_bits: 2.2,
                occupancy: 0.90,
                has_msa_coverage: has_msa,
                ..ResidueEvolutionaryPrior::default()
            })
            .collect();
        (atoms, hotspots, priors)
    }

    #[test]
    fn serp_enforces_unaligned_loop_conservation_and_untruncated_scored_pool() {
        let (atoms, hotspots, unaligned_priors) = build_six_serp_patch_fixture(false);
        assert!(
            detect_serp_crystallization_patches_scored(
                &atoms,
                &hotspots,
                &unaligned_priors,
                PerResidue3dQuality::Unannotated,
                &[],
            )
            .is_empty(),
            "Unaligned loop residues lacking MSA coverage must never bypass SERp conservation"
        );

        let (atoms, hotspots, aligned_priors) = build_six_serp_patch_fixture(true);
        let scored = detect_serp_crystallization_patches_scored(
            &atoms,
            &hotspots,
            &aligned_priors,
            PerResidue3dQuality::Unannotated,
            &[],
        );
        assert_eq!(
            scored.len(),
            6,
            "detect_serp_crystallization_patches_scored must return all 6 non-overlapping patches untruncated"
        );
        let capped = detect_serp_crystallization_patches_with_gaps(
            &atoms,
            &hotspots,
            &aligned_priors,
            PerResidue3dQuality::Unannotated,
            &[],
        );
        assert_eq!(capped.len(), MAX_REPORTED_SERP_PATCHES);
    }

    #[test]
    fn serp_enforces_post_trevino_minimum_two_substitutions() {
        let (atoms, mut guarded_spots, mut priors) = build_six_serp_patch_fixture(true);
        let kee_start = 5 * 8 + 5;
        for spot in &mut guarded_spots[kee_start..kee_start + 3] {
            spot.sap_8a = 0.95;
        }
        let scored_guarded = detect_serp_crystallization_patches_scored(
            &atoms,
            &guarded_spots,
            &priors,
            PerResidue3dQuality::Unannotated,
            &[],
        );
        assert_eq!(
            scored_guarded.len(),
            5,
            "Trevino-guarded KEE patch reduced to 1 substitution (K->S) must be rejected"
        );
        assert!(
            scored_guarded
                .iter()
                .all(|(_, p)| p.suggested_substitutions.len() >= 2),
            "Every surviving SERp patch must retain >= 2 substitutions post-Trevino"
        );

        priors[kee_start + 1].wt_residue = Residue::Q;
        let scored_kqe = detect_serp_crystallization_patches_scored(
            &atoms,
            &guarded_spots,
            &priors,
            PerResidue3dQuality::Unannotated,
            &[],
        );
        assert_eq!(
            scored_kqe.len(),
            6,
            "Trevino-guarded KQE patch retaining 2 substitutions (K->S, Q->T) must survive"
        );
    }
}
