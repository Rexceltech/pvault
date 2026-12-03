//! 3D Surface-Entropy Reduction (`SERp`) Crystallization Patch Detection (`E18`,
//! `INV-CONSTRUCT-RESCUE-3D-1`, `INV-D2-SERP-APPLICABILITY-5`, `INV-S3A-VHH-FR2-2`,
//! `INV-S3A-TREVINO-3`): Derewenda (2004/2011), Goldschmidt et al. (2007), Trevino & Derewenda
//! (2007), Carugo-Argos normalized $B'$-factor $z$-scores (`RM-120`), and Muyldermans (2013)
//! camelid VHH FR2 hallmark protection.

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

/// Minimum predicted `pLDDT` confidence (`>= 70`, Goldschmidt et al. 2007; Piovesan et al. 2022)
/// required on every residue of a `SERp` crystallization patch (`INV-D2-SERP-APPLICABILITY-5`).
pub const SERP_MIN_PLDDT: u8 = 70;

/// Maximum Carugo–Argos normalized experimental B-factor $z$-score (`3.5`) paired with high
/// absolute $B \ge 80.0\text{ \AA}^2$ (`half_b >= 160`) before rejecting hyper-mobile experimental
/// loops from `SERp` patch proposals (`INV-D2-SERP-APPLICABILITY-5`).
pub const SERP_MAX_EXP_BFACTOR_Z: f32 = 3.5;

/// Half-B-factor threshold (`160` = `80.0 Å²`) paired with [`SERP_MAX_EXP_BFACTOR_Z`] to reject
/// hyper-mobile unanchored experimental loops from `SERp` (`INV-D2-SERP-APPLICABILITY-5`).
pub const SERP_MAX_EXP_HALF_BFACTOR: u8 = 160;

/// Window-level Trevino–Derewenda (2007) mean `SAP-8Å` hydrophobicity threshold (`0.65`)
/// triggering the solubility guard across `SERp` patch proposal, variant synthesis, and coherence
/// verification (`INV-S3A-TREVINO-3`).
pub const SERP_TREVINO_GUARD_MEAN_SAP_THRESHOLD: f32 = 0.65;

/// Returns `true` iff mutating `wt -> alt` violates the Trevino–Derewenda (2007) solubility guard
/// under the guarded regime (`INV-S3A-TREVINO-3`): forbids any `Glu -> *` substitution (retaining
/// solubilizing negative charge) and any `Lys/Gln -> Ala` substitution (permitting polar `K -> S`
/// and `Q -> T`).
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
#[must_use]
pub fn build_camelid_vhh_fr2_protected_mask(residues: &[Residue]) -> Option<Vec<bool>> {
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

struct SerpWindowAccum {
    sum_hse: f32,
    sum_sap: f32,
    max_sap: f32,
    sum_entropy: f32,
    sum_mobility_bonus: f32,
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
        sum_mobility_bonus: 0.0,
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
        if let Some(z) = inp.exp_z_scores.and_then(|zs| zs.get(idx).copied()) {
            acc.sum_mobility_bonus += 0.5 * z.clamp(0.0, 3.0);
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
    let mean_mobility_bonus = acc.sum_mobility_bonus * inv_w;
    // Trevino-Derewenda (2007) solubility guard: when the local neighborhood is already
    // moderately hydrophobic (`max_sap >= 0.80` or `mean_sap >= 0.65`), preserve solubilizing
    // Glu (`E`) negative charges and mutate Lys/Gln (`K/Q`) to polar Ser/Thr instead of Ala.
    let window_solubility_guarded =
        acc.max_sap >= 0.80 || mean_sap >= SERP_TREVINO_GUARD_MEAN_SAP_THRESHOLD;
    let (suggested_substitutions, solubility_guarded) = build_serp_substitutions(
        inp.hotspots,
        inp.priors,
        &acc.keq_indices[..acc.keq_len],
        window_solubility_guarded,
    );
    if suggested_substitutions.len() < 2 {
        return None;
    }

    let motif: String = inp.priors[start..end]
        .iter()
        .map(|p| p.wt_residue.to_char())
        .collect();

    let end_pos_typed = inp.priors[end - 1].construct_pos?;
    let span = pvault_core::types::ConstructSpan1::try_new(first_pos_typed, end_pos_typed)?;
    let score = (suggested_substitutions.len() as f32) * 10.0
        + (10.0 - mean_hse)
        + mean_entropy
        + mean_mobility_bonus;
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
/// (`INV-D2-SERP-APPLICABILITY-5`, `INV-D3-MULTIDOMAIN-3D-PROJECTION-4`), returning **all**
/// surviving non-overlapping `(canonical_derewenda_carugo_argos_score, SerpPatchDto)` tuples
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
