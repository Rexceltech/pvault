//! `E31` Deterministic Multi-Protease Digest, Merged LC-MS Blind-Spot Auditor, and Bounded-$O(L)$
//! Chemical-Identity Variant-Panel Diagnostic Peptide Diff
//! (`pvault_core::biophysics::mass_spec::digest`, `INV-MS-DIGEST-1`, `INV-MS-DIGEST-2`).

use super::{
    BlindSpotReason, DigestProteaseKind, MAX_MS_SEQUENCE_LEN, MassSpecError,
    VariantMsResolutionClass, positive_ion_mz,
};
use crate::biophysics::exact_mass::{
    ATOMIC_AVG_C_DA, ATOMIC_AVG_H_DA, ATOMIC_AVG_N_DA, ATOMIC_AVG_O_DA, ATOMIC_AVG_S_DA,
    ATOMIC_AVG_SE_DA, ATOMIC_MONO_C_DA, ATOMIC_MONO_H_DA, ATOMIC_MONO_N_DA, ATOMIC_MONO_O_DA,
    ATOMIC_MONO_S_DA, ATOMIC_MONO_SE_DA, ElementalFormula, residue_dehydrated_atoms,
    round_mass_da_4dp,
};
use crate::epistasis::{
    MutationEditOp, apply_mutation_edits_with_max_len, parse_mutation_spec, trim_bom_and_whitespace,
};
use crate::types::{ConstructSpan1, Residue};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt::Write as _;

/// Maximum individual peptide rows returned in `ProteolyticDigestReportDto::peptides`.
pub const MAX_RETURNED_PEPTIDES: usize = 2_048;
/// Maximum contiguous merged blind-spot spans returned in `ProteolyticDigestReportDto::blind_spot_spans`.
pub const MAX_BLIND_SPOT_SPANS: usize = 256;
/// Maximum altered peptide groups returned per variant in `VariantDiagnosticPeptideDiffDto`.
pub const MAX_DIAGNOSTIC_GROUPS_PER_VARIANT: usize = 32;
/// Maximum flat DP cell budget (`mid_wt * mid_mut`) for unequal-length raw-sequence LCS splitting.
const MAX_LCS_CELL_BUDGET: usize = 65_536;
/// Maximum sequence preview length (`aa`) emitted on individual peptide rows.
const MAX_PEPTIDE_PREVIEW_LEN: usize = 32;
/// Exact monoisotopic mass difference `|m(K) - m(Q)| = 0.0363855 Da`.
const NEAR_ISOBARIC_KQ_DA: f64 = 0.036_386;
/// Exact monoisotopic mass difference `|m(D) - m(N)| = |m(E) - m(Q)| = 0.9840156 Da`.
const NEAR_ISOBARIC_DEAM_DA: f64 = 0.984_016;
/// Exact isobaric equality cutoff (`1e-4 Da`).
const ISOBARIC_EPS_DA: f64 = 1e-4;
/// Tolerance band around canonical near-isobaric mass shifts (`1e-3 Da`).
const NEAR_ISOBARIC_BAND_DA: f64 = 1e-3;

/// Single proteolytic peptide row with exact monoisotopic/average neutral mass and `z = 1, 2, 3` `m/z`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DigestPeptideDto {
    pub span: ConstructSpan1,
    pub missed_cleavages: u8,
    pub seq_len: u16,
    pub sequence_preview: String,
    pub cys_count: u16,
    #[serde(default, skip_serializing_if = "is_false")]
    pub homoserine_lactone: bool,
    /// Aqueous hydrolysis equilibrium doublet monoisotopic mass (`Hsl + H2O = +18.010565 Da`)
    /// for CNBr-cleaved internal `Met` peptides (`homoserine_lactone == true`); `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hse_monoisotopic_da: Option<f64>,
    /// Aqueous hydrolysis equilibrium doublet average mass (`Hsl + H2O = +18.01528 Da`)
    /// for CNBr-cleaved internal `Met` peptides (`homoserine_lactone == true`); `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hse_average_da: Option<f64>,
    pub monoisotopic_mass_da: f64,
    pub average_mass_da: f64,
    pub mz_z1: f64,
    pub mz_z2: f64,
    pub mz_z3: f64,
    pub observable: bool,
}

/// Maximal contiguous same-reason LC-MS blind-spot span over primary (`mc == 0`) peptides.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BlindSpotSpanDto {
    pub span: ConstructSpan1,
    pub reason: BlindSpotReason,
    pub peptide_count: u16,
}

/// Target mutation or tag-junction residue falling inside an LC-MS blind spot.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TargetSiteBlindSpotDto {
    pub position_1based: u16,
    pub peptide_span: ConstructSpan1,
    pub peptide_len: u16,
    pub reason: BlindSpotReason,
}

/// Ranked alternate protease recommendation scored across all 7 [`DigestProteaseKind`] enzymes.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProteaseRecommendationDto {
    pub protease: DigestProteaseKind,
    pub observable_coverage_pct: f32,
    pub rescued_target_sites: u16,
    pub total_target_blind_spots: u16,
}

/// Compact diagnostic peptide reference inside a WT-vs-variant peptide diff group.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DiagnosticPeptideRefDto {
    pub span: ConstructSpan1,
    pub seq_len: u16,
    pub monoisotopic_mass_da: f64,
    pub mz_z2: f64,
    pub observable: bool,
}

/// Lossless altered peptide interval group comparing WT and mutant primary cleavage partitions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VariantDiagnosticPeptideGroupDto {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wt_peptides: Vec<DiagnosticPeptideRefDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mut_peptides: Vec<DiagnosticPeptideRefDto>,
    pub cleavage_site_altered: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peptide_delta_mass_da: Option<f64>,
    pub resolution_class: VariantMsResolutionClass,
}

/// Per-variant intact + multi-peptide diagnostic LC-MS diff (`INV-MS-DIGEST-2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VariantDiagnosticPeptideDiffDto {
    pub variant_label: String,
    pub mutation_summary: String,
    pub intact_delta_mass_da: f64,
    pub cleavage_site_altered: bool,
    pub resolution_class: VariantMsResolutionClass,
    pub in_blind_spot: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostic_groups: Vec<VariantDiagnosticPeptideGroupDto>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub diagnostic_groups_truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Complete `E31` proteolytic digest, blind-spot audit, protease recommendation, and variant diff report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProteolyticDigestReportDto {
    pub seq_len: usize,
    pub protease: DigestProteaseKind,
    pub missed_cleavages: u8,
    pub carbamidomethyl_cys: bool,
    pub detectable_window: [u16; 2],
    pub total_peptides: usize,
    pub observable_coverage_pct: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peptides: Vec<DigestPeptideDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blind_spot_spans: Vec<BlindSpotSpanDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_site_blind_spots: Vec<TargetSiteBlindSpotDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recommended_proteases: Vec<ProteaseRecommendationDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variant_diffs: Vec<VariantDiagnosticPeptideDiffDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_variants: Vec<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub peptides_truncated: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub blind_spot_spans_truncated: bool,
}

/// Cohesive input specification for [`compute_proteolytic_digest`].
#[derive(Copy, Clone, Debug)]
pub struct VariantPanelDigestInput<'a> {
    pub protease: DigestProteaseKind,
    pub missed_cleavages: u8,
    pub carbamidomethyl_cys: bool,
    pub detectable_min_aa: u16,
    pub detectable_max_aa: u16,
    pub target_positions_1based: &'a [u16],
    pub variants: &'a [String],
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires fn(&bool) -> bool signature"
)]
const fn is_false(b: &bool) -> bool {
    !*b
}

/// Flat 1D prefix-sum atom and Cys accumulator enabling $O(1)$ exact peptide mass evaluation
/// (`INV-MS-DIGEST-1`).
struct PrefixAtomTable {
    atoms: Vec<[u32; 6]>,
    cys: Vec<u16>,
}

impl PrefixAtomTable {
    fn build(residues: &[Residue]) -> Result<Self, MassSpecError> {
        let len = residues.len();
        let mut atoms = Vec::with_capacity(len + 1);
        let mut cys = Vec::with_capacity(len + 1);
        atoms.push([0u32; 6]);
        cys.push(0u16);
        let mut cur = [0u32; 6];
        let mut cur_cys = 0u16;
        for (idx, &r) in residues.iter().enumerate() {
            let Some(a) = residue_dehydrated_atoms(r) else {
                return Err(MassSpecError::AmbiguousResidue {
                    ch: char::from(r.to_ascii_upper()),
                    position_1based: idx + 1,
                });
            };
            for lane in 0..6 {
                cur[lane] = cur[lane]
                    .checked_add(a[lane])
                    .ok_or(MassSpecError::FormulaOverflow)?;
            }
            if r == Residue::C {
                cur_cys = cur_cys.saturating_add(1);
            }
            atoms.push(cur);
            cys.push(cur_cys);
        }
        Ok(Self { atoms, cys })
    }

    fn peptide_masses(
        &self,
        start: usize,
        end: usize,
        cam_cys: bool,
        homoserine_lactone: bool,
    ) -> Result<(f64, f64, u16), MassSpecError> {
        let lo = self.atoms[start];
        let hi = self.atoms[end];
        let mut carbon = hi[0] - lo[0];
        let mut hydrogen = (hi[1] - lo[1]) + 2; // +H2O
        let mut nitrogen = hi[2] - lo[2];
        let mut oxygen = (hi[3] - lo[3]) + 1;
        let mut sulfur = hi[4] - lo[4];
        let selenium = hi[5] - lo[5];
        let cys_cnt = self.cys[end] - self.cys[start];

        if cam_cys && cys_cnt > 0 {
            let cam_count = u32::from(cys_cnt);
            // Carbamidomethyl (+C2H3NO) per Cys residue
            carbon = carbon
                .checked_add(cam_count * 2)
                .ok_or(MassSpecError::FormulaOverflow)?;
            hydrogen = hydrogen
                .checked_add(cam_count * 3)
                .ok_or(MassSpecError::FormulaOverflow)?;
            nitrogen = nitrogen
                .checked_add(cam_count)
                .ok_or(MassSpecError::FormulaOverflow)?;
            oxygen = oxygen
                .checked_add(cam_count)
                .ok_or(MassSpecError::FormulaOverflow)?;
        }
        if homoserine_lactone {
            // CNBr internal cleaved Met -> homoserine lactone (-CH4S, Gross & Witkop 1962)
            carbon = carbon
                .checked_sub(1)
                .ok_or(MassSpecError::FormulaOverflow)?;
            hydrogen = hydrogen
                .checked_sub(4)
                .ok_or(MassSpecError::FormulaOverflow)?;
            sulfur = sulfur
                .checked_sub(1)
                .ok_or(MassSpecError::FormulaOverflow)?;
        }

        let mono = f64::from(carbon) * ATOMIC_MONO_C_DA
            + f64::from(hydrogen) * ATOMIC_MONO_H_DA
            + f64::from(nitrogen) * ATOMIC_MONO_N_DA
            + f64::from(oxygen) * ATOMIC_MONO_O_DA
            + f64::from(sulfur) * ATOMIC_MONO_S_DA
            + f64::from(selenium) * ATOMIC_MONO_SE_DA;
        let avg = f64::from(carbon) * ATOMIC_AVG_C_DA
            + f64::from(hydrogen) * ATOMIC_AVG_H_DA
            + f64::from(nitrogen) * ATOMIC_AVG_N_DA
            + f64::from(oxygen) * ATOMIC_AVG_O_DA
            + f64::from(sulfur) * ATOMIC_AVG_S_DA
            + f64::from(selenium) * ATOMIC_AVG_SE_DA;
        Ok((mono, avg, cys_cnt))
    }
}

/// Evaluates canonical `ExPASy` `PeptideCutter` / Keil (1992) (*Specificity of Proteolysis*,
/// Springer-Verlag) Trypsin cleavage C-terminal to `residues[i]` (`i + 1 < residues.len()`):
/// - Primary site: `P1 in {K, R}`.
/// - Proline rule (`P1' == P`): blocked UNLESS `(P2, P1) == (W, K)` (`WK|P`) or `(M, R)` (`MR|P`).
/// - Keil flanking blocking rules: blocked at `CK|D`, `DK|D`, `CK|H`, `CK|Y`, `CR|K`, `RR|H`, `RR|R`.
#[inline]
fn trypsin_cleaves_after(residues: &[Residue], i: usize) -> bool {
    let p1 = residues[i];
    if !matches!(p1, Residue::K | Residue::R) {
        return false;
    }
    let p2 = (i > 0).then(|| residues[i - 1]);
    let p1_prime = residues[i + 1];
    if p1_prime == Residue::P {
        return matches!(
            (p2, p1),
            (Some(Residue::W), Residue::K) | (Some(Residue::M), Residue::R)
        );
    }
    let blocked = match p1 {
        Residue::K => {
            (matches!(p2, Some(Residue::C | Residue::D)) && p1_prime == Residue::D)
                || (p2 == Some(Residue::C) && matches!(p1_prime, Residue::H | Residue::Y))
        }
        Residue::R => {
            (p2 == Some(Residue::C) && p1_prime == Residue::K)
                || (p2 == Some(Residue::R) && matches!(p1_prime, Residue::H | Residue::R))
        }
        _ => false,
    };
    !blocked
}

/// Collects sorted 0-based cleavage boundary indices (`[0, ..., L]`) for `protease` in a single
/// $O(L)$ pass (`INV-MS-DIGEST-1`).
pub(crate) fn collect_cleavage_boundaries(
    residues: &[Residue],
    protease: DigestProteaseKind,
) -> Vec<usize> {
    let len = residues.len();
    let mut cuts = Vec::with_capacity((len / 8).max(4) + 2);
    cuts.push(0);
    if len == 0 {
        return cuts;
    }
    match protease {
        DigestProteaseKind::Trypsin => {
            for i in 0..len.saturating_sub(1) {
                if trypsin_cleaves_after(residues, i) {
                    cuts.push(i + 1);
                }
            }
        }
        DigestProteaseKind::LysC => {
            for (i, &r) in residues.iter().enumerate().take(len.saturating_sub(1)) {
                if r == Residue::K {
                    cuts.push(i + 1);
                }
            }
        }
        DigestProteaseKind::Chymotrypsin => {
            for i in 0..len.saturating_sub(1) {
                if matches!(
                    residues[i],
                    Residue::F | Residue::W | Residue::Y | Residue::L
                ) && residues[i + 1] != Residue::P
                {
                    cuts.push(i + 1);
                }
            }
        }
        DigestProteaseKind::GluC => {
            for i in 0..len.saturating_sub(1) {
                if residues[i] == Residue::E && residues[i + 1] != Residue::P {
                    cuts.push(i + 1);
                }
            }
        }
        DigestProteaseKind::AspN => {
            for (i, &r) in residues.iter().enumerate().skip(1) {
                if r == Residue::D {
                    cuts.push(i);
                }
            }
        }
        DigestProteaseKind::ArgC => {
            for i in 0..len.saturating_sub(1) {
                if residues[i] == Residue::R && residues[i + 1] != Residue::P {
                    cuts.push(i + 1);
                }
            }
        }
        DigestProteaseKind::CnBr => {
            // Kaiser & Metzka (1999), Anal. Biochem. 266:1-8: Met-Ser and Met-Thr undergo
            // intramolecular O-acyl rearrangement rather than peptide bond cleavage.
            for i in 0..len.saturating_sub(1) {
                if residues[i] == Residue::M && !matches!(residues[i + 1], Residue::S | Residue::T)
                {
                    cuts.push(i + 1);
                }
            }
        }
    }
    if cuts.last().copied() != Some(len) {
        cuts.push(len);
    }
    cuts
}

#[inline]
fn is_cnbr_hsl_terminus(residues: &[Residue], protease: DigestProteaseKind, end0: usize) -> bool {
    protease == DigestProteaseKind::CnBr
        && end0 > 0
        && end0 < residues.len()
        && residues[end0 - 1] == Residue::M
}

fn format_peptide_preview(slice: &[Residue]) -> String {
    if slice.len() <= MAX_PEPTIDE_PREVIEW_LEN {
        slice
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect()
    } else {
        let mut out = String::with_capacity(MAX_PEPTIDE_PREVIEW_LEN + 8);
        for &r in &slice[..12] {
            out.push(char::from(r.to_ascii_upper()));
        }
        let _ = write!(out, "..({}aa)..", slice.len());
        for &r in &slice[slice.len() - 8..] {
            out.push(char::from(r.to_ascii_upper()));
        }
        out
    }
}

#[inline]
fn classify_detectability(len: usize, min_aa: u16, max_aa: u16) -> Option<BlindSpotReason> {
    if len < usize::from(min_aa) {
        Some(BlindSpotReason::TooShort)
    } else if len > usize::from(max_aa) {
        Some(BlindSpotReason::TooLong)
    } else {
        None
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Sequence length <= 16,384 converts losslessly to f64 and coverage % in [0, 100] rounds cleanly to f32"
)]
fn coverage_pct(observable_residues: usize, seq_len: usize) -> f32 {
    if seq_len == 0 {
        return 0.0;
    }
    let pct = (observable_residues as f64) * 100.0 / (seq_len as f64);
    ((pct * 100.0).round() / 100.0) as f32
}

fn audit_primary_blind_spots(
    cuts: &[usize],
    seq_len: usize,
    min_aa: u16,
    max_aa: u16,
    target_positions_1based: &[u16],
) -> (
    f32,
    Vec<BlindSpotSpanDto>,
    bool,
    Vec<TargetSiteBlindSpotDto>,
) {
    let mut observable_aa = 0usize;
    let mut blind_spots: Vec<BlindSpotSpanDto> = Vec::new();
    let mut blind_spots_truncated = false;

    for pair in cuts.windows(2) {
        let s0 = pair[0];
        let e0 = pair[1];
        let plen = e0 - s0;
        let Some(reason) = classify_detectability(plen, min_aa, max_aa) else {
            observable_aa += plen;
            continue;
        };
        let (Ok(s1), Ok(e1)) = (u16::try_from(s0 + 1), u16::try_from(e0)) else {
            continue;
        };
        let Some(span) = ConstructSpan1::from_raw_1based(s1, e1) else {
            continue;
        };
        if let Some(last) = blind_spots.last_mut()
            && last.reason == reason
            && usize::from(last.span.end_1based()) + 1 == s0 + 1
            && let Some(merged) = ConstructSpan1::from_raw_1based(last.span.start_1based(), e1)
        {
            last.span = merged;
            last.peptide_count = last.peptide_count.saturating_add(1);
        } else if blind_spots.len() < MAX_BLIND_SPOT_SPANS {
            blind_spots.push(BlindSpotSpanDto {
                span,
                reason,
                peptide_count: 1,
            });
        } else {
            blind_spots_truncated = true;
        }
    }

    let mut unique_targets: Vec<u16> = target_positions_1based.to_vec();
    unique_targets.sort_unstable();
    unique_targets.dedup();
    let mut target_blind_spots = Vec::new();
    for pos1 in unique_targets {
        let pos0 = usize::from(pos1).saturating_sub(1);
        let idx = cuts.partition_point(|&c| c <= pos0).saturating_sub(1);
        if idx + 1 >= cuts.len() {
            continue;
        }
        let s0 = cuts[idx];
        let e0 = cuts[idx + 1];
        let plen = e0 - s0;
        if let Some(reason) = classify_detectability(plen, min_aa, max_aa)
            && let (Ok(s1), Ok(e1), Ok(plen_u16)) = (
                u16::try_from(s0 + 1),
                u16::try_from(e0),
                u16::try_from(plen),
            )
            && let Some(peptide_span) = ConstructSpan1::from_raw_1based(s1, e1)
        {
            target_blind_spots.push(TargetSiteBlindSpotDto {
                position_1based: pos1,
                peptide_span,
                peptide_len: plen_u16,
                reason,
            });
        }
    }

    (
        coverage_pct(observable_aa, seq_len),
        blind_spots,
        blind_spots_truncated,
        target_blind_spots,
    )
}

fn recommend_alternate_proteases(
    residues: &[Residue],
    primary_protease: DigestProteaseKind,
    min_aa: u16,
    max_aa: u16,
    target_blind_spots: &[TargetSiteBlindSpotDto],
) -> Vec<ProteaseRecommendationDto> {
    let total_bs = u16::try_from(target_blind_spots.len()).unwrap_or(u16::MAX);
    let mut recs = Vec::with_capacity(DigestProteaseKind::ALL.len());
    for protease in DigestProteaseKind::ALL {
        let cuts = collect_cleavage_boundaries(residues, protease);
        let mut obs_aa = 0usize;
        for pair in cuts.windows(2) {
            let plen = pair[1] - pair[0];
            if classify_detectability(plen, min_aa, max_aa).is_none() {
                obs_aa += plen;
            }
        }
        let mut rescued = 0u16;
        for tb in target_blind_spots {
            let pos0 = usize::from(tb.position_1based).saturating_sub(1);
            let idx = cuts.partition_point(|&c| c <= pos0).saturating_sub(1);
            if idx + 1 < cuts.len()
                && classify_detectability(cuts[idx + 1] - cuts[idx], min_aa, max_aa).is_none()
            {
                rescued = rescued.saturating_add(1);
            }
        }
        recs.push(ProteaseRecommendationDto {
            protease,
            observable_coverage_pct: coverage_pct(obs_aa, residues.len()),
            rescued_target_sites: rescued,
            total_target_blind_spots: total_bs,
        });
    }
    recs.sort_by(|a, b| {
        b.rescued_target_sites
            .cmp(&a.rescued_target_sites)
            .then_with(|| {
                b.observable_coverage_pct
                    .total_cmp(&a.observable_coverage_pct)
            })
            .then_with(|| a.protease.cmp(&b.protease))
    });
    // Retain top alternate proteases (excluding the primary protease unless it is the sole best).
    let mut alternates: Vec<ProteaseRecommendationDto> = recs
        .into_iter()
        .filter(|r| r.protease != primary_protease)
        .take(3)
        .collect();
    if alternates.len() > 3 {
        alternates.truncate(3);
    }
    alternates
}

/// Internal representation of a primary (`mc == 0`) cleavage peptide for fast chemical-identity diffs.
#[derive(Copy, Clone, Debug)]
struct PrimaryPeptideMeta {
    start: usize,
    end: usize,
    homoserine_lactone: bool,
    mono_da: f64,
    observable: bool,
}

impl PrimaryPeptideMeta {
    fn to_ref_dto(self) -> Option<DiagnosticPeptideRefDto> {
        let s1 = u16::try_from(self.start + 1).ok()?;
        let e1 = u16::try_from(self.end).ok()?;
        let span = ConstructSpan1::from_raw_1based(s1, e1)?;
        let seq_len = u16::try_from(self.end - self.start).ok()?;
        Some(DiagnosticPeptideRefDto {
            span,
            seq_len,
            monoisotopic_mass_da: round_mass_da_4dp(self.mono_da),
            mz_z2: positive_ion_mz(self.mono_da, 2),
            observable: self.observable,
        })
    }
}

fn build_primary_peptides(
    residues: &[Residue],
    prefix: &PrefixAtomTable,
    cuts: &[usize],
    protease: DigestProteaseKind,
    cam_cys: bool,
    min_aa: u16,
    max_aa: u16,
) -> Result<Vec<PrimaryPeptideMeta>, MassSpecError> {
    let mut out = Vec::with_capacity(cuts.len().saturating_sub(1));
    for pair in cuts.windows(2) {
        let start = pair[0];
        let end = pair[1];
        let hsl = is_cnbr_hsl_terminus(residues, protease, end);
        let (mono, _, _) = prefix.peptide_masses(start, end, cam_cys, hsl)?;
        out.push(PrimaryPeptideMeta {
            start,
            end,
            homoserine_lactone: hsl,
            mono_da: mono,
            observable: classify_detectability(end - start, min_aa, max_aa).is_none(),
        });
    }
    Ok(out)
}

#[inline]
fn peptides_chemically_equal(
    wt_seq: &[Residue],
    wt_p: PrimaryPeptideMeta,
    mut_seq: &[Residue],
    mut_p: PrimaryPeptideMeta,
) -> bool {
    wt_p.homoserine_lactone == mut_p.homoserine_lactone
        && (wt_p.end - wt_p.start) == (mut_p.end - mut_p.start)
        && wt_seq[wt_p.start..wt_p.end] == mut_seq[mut_p.start..mut_p.end]
}

fn parse_strict_unambiguous_body(raw: &str) -> Result<Vec<Residue>, String> {
    let mut out = Vec::with_capacity(raw.len().min(MAX_MS_SEQUENCE_LEN));
    for b in raw.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let Some(r) = Residue::from_ascii(b) else {
            return Err(format!(
                "invalid non-amino-acid character '{}' in variant sequence body",
                char::from(b)
            ));
        };
        if residue_dehydrated_atoms(r).is_none() {
            return Err(format!(
                "ambiguous amino acid '{}' in variant sequence body",
                char::from(b.to_ascii_uppercase())
            ));
        }
        if out.len() >= MAX_MS_SEQUENCE_LEN {
            return Err(format!(
                "variant sequence exceeds maximum length ({MAX_MS_SEQUENCE_LEN} aa)"
            ));
        }
        out.push(r);
    }
    if out.is_empty() {
        return Err("variant sequence body must not be empty".to_owned());
    }
    Ok(out)
}

enum ParsedVariantOrigin {
    StructuredEdits(Vec<MutationEditOp>),
    RawSequence,
}

struct ParsedVariantSpec {
    label: String,
    mutation_summary: String,
    residues: Vec<Residue>,
    origin: ParsedVariantOrigin,
}

fn parse_polymorphic_variant_fail_closed(
    raw: &str,
    idx: usize,
    wt: &[Residue],
) -> Result<ParsedVariantSpec, String> {
    let trimmed = trim_bom_and_whitespace(raw);
    if trimmed.is_empty() {
        return Err("variant entry must not be empty".to_owned());
    }
    // 1. FASTA `>label\nSEQ` branch: strictly validate every non-whitespace byte as unambiguous AA.
    if let Some(after_gt) = trimmed.strip_prefix('>') {
        let mut lines = after_gt.lines();
        let header = lines
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("variant");
        let body: String = lines.collect::<Vec<_>>().join("\n");
        let residues = parse_strict_unambiguous_body(&body)?;
        return Ok(ParsedVariantSpec {
            label: header.to_owned(),
            mutation_summary: format!("FASTA ({} aa)", residues.len()),
            residues,
            origin: ParsedVariantOrigin::RawSequence,
        });
    }

    // 2. Entries containing '=' route EXCLUSIVELY to `parse_mutation_spec` (never fall back to
    // sequence parsing on failure).
    if trimmed.contains('=') {
        let spec = parse_mutation_spec(trimmed, idx).map_err(|e| e.to_string())?;
        let residues = apply_mutation_edits_with_max_len(&spec.edits, wt, idx, MAX_MS_SEQUENCE_LEN)
            .map_err(|e| e.to_string())?;
        let summary = format_edit_summary(&spec.edits);
        return Ok(ParsedVariantSpec {
            label: spec.label,
            mutation_summary: summary,
            residues,
            origin: ParsedVariantOrigin::StructuredEdits(spec.edits),
        });
    }

    // 3. Unlabeled or `:`-delimited entries: try `parse_mutation_spec` first; if syntax matches a
    // mutation spec, fail closed on edit-application errors (never strip non-AA chars).
    if let Ok(spec) = parse_mutation_spec(trimmed, idx) {
        let residues = apply_mutation_edits_with_max_len(&spec.edits, wt, idx, MAX_MS_SEQUENCE_LEN)
            .map_err(|e| e.to_string())?;
        let summary = format_edit_summary(&spec.edits);
        return Ok(ParsedVariantSpec {
            label: spec.label,
            mutation_summary: summary,
            residues,
            origin: ParsedVariantOrigin::StructuredEdits(spec.edits),
        });
    }

    // 4. Strict `label:SEQ` or bare `SEQ` branch: every non-whitespace byte in body must be one of
    // the 22 unambiguous IUPAC amino acids.
    if let Some((raw_label, raw_body)) = trimmed.split_once(':') {
        let label = raw_label.trim();
        let label = if label.is_empty() {
            format!("variant_{}", idx + 1)
        } else {
            label.to_owned()
        };
        let residues = parse_strict_unambiguous_body(raw_body)?;
        return Ok(ParsedVariantSpec {
            label,
            mutation_summary: format!("sequence ({} aa)", residues.len()),
            residues,
            origin: ParsedVariantOrigin::RawSequence,
        });
    }

    let residues = parse_strict_unambiguous_body(trimmed)?;
    Ok(ParsedVariantSpec {
        label: format!("variant_{}", idx + 1),
        mutation_summary: format!("sequence ({} aa)", residues.len()),
        residues,
        origin: ParsedVariantOrigin::RawSequence,
    })
}

fn format_edit_summary(edits: &[MutationEditOp]) -> String {
    let mut out = String::new();
    for (i, edit) in edits.iter().enumerate() {
        if i > 0 {
            out.push(':');
        }
        match edit {
            MutationEditOp::Substitution {
                pos_1based,
                wt,
                alt,
            } => {
                let _ = write!(
                    out,
                    "{}{pos_1based}{}",
                    char::from(wt.to_ascii_upper()),
                    char::from(alt.to_ascii_upper())
                );
            }
            MutationEditOp::Deletion {
                start_1based,
                end_1based,
                ..
            } => {
                if start_1based == end_1based {
                    let _ = write!(out, "del{start_1based}");
                } else {
                    let _ = write!(out, "del{start_1based}-{end_1based}");
                }
            }
            MutationEditOp::Insertion {
                after_pos_1based,
                inserted,
                ..
            } => {
                let ins: String = inserted
                    .iter()
                    .map(|r| char::from(r.to_ascii_upper()))
                    .collect();
                let _ = write!(out, "ins{after_pos_1based}{ins}");
            }
            MutationEditOp::Truncation {
                pos_1based,
                expected_wt,
            } => {
                let _ = write!(
                    out,
                    "{}{pos_1based}*",
                    char::from(expected_wt.to_ascii_upper())
                );
            }
        }
    }
    out
}

/// Maps 0-based WT residue coordinates to 0-based mutant coordinates via sorted non-overlapping
/// edit intervals so unchanged cleavage boundaries can be synchronized in $O(1)$ per peptide.
#[derive(Copy, Clone, Debug)]
struct CoordEditInterval {
    wt_start: usize,
    wt_end: usize,
    mut_start: usize,
    mut_end: usize,
}

fn build_edit_intervals(edits: &[MutationEditOp], wt_len: usize) -> Vec<CoordEditInterval> {
    let mut sorted: Vec<&MutationEditOp> = edits.iter().collect();
    sorted.sort_by_key(|e| match e {
        MutationEditOp::Substitution { pos_1based, .. } => (usize::from(*pos_1based) - 1, 1u8),
        MutationEditOp::Deletion { start_1based, .. } => (usize::from(*start_1based) - 1, 1u8),
        MutationEditOp::Insertion {
            after_pos_1based, ..
        } => (usize::from(*after_pos_1based), 0u8),
        MutationEditOp::Truncation { pos_1based, .. } => (usize::from(*pos_1based) - 1, 2u8),
    });

    let mut intervals = Vec::with_capacity(sorted.len());
    let mut shift: isize = 0;
    for edit in sorted {
        let (ws, we, new_len) = match edit {
            MutationEditOp::Substitution { pos_1based, .. } => {
                let s = usize::from(*pos_1based) - 1;
                (s, s + 1, 1usize)
            }
            MutationEditOp::Deletion {
                start_1based,
                end_1based,
                ..
            } => (
                usize::from(*start_1based) - 1,
                usize::from(*end_1based),
                0usize,
            ),
            MutationEditOp::Insertion {
                after_pos_1based,
                inserted,
                ..
            } => {
                let at = usize::from(*after_pos_1based);
                (at, at, inserted.len())
            }
            MutationEditOp::Truncation { pos_1based, .. } => {
                let cut = usize::from(*pos_1based) - 1;
                (cut, wt_len, 0usize)
            }
        };
        let ms = usize::try_from(isize::try_from(ws).unwrap_or(0) + shift).unwrap_or(0);
        let me = ms + new_len;
        intervals.push(CoordEditInterval {
            wt_start: ws,
            wt_end: we,
            mut_start: ms,
            mut_end: me,
        });
        let delta = isize::try_from(new_len).unwrap_or(0) - isize::try_from(we - ws).unwrap_or(0);
        shift += delta;
    }
    intervals
}

/// Maps a 0-based inclusive WT peptide start boundary to its mutant coordinate (placing it
/// AFTER any pure insertion right at `wt_pos`).
fn map_wt_start_to_mut(wt_pos: usize, intervals: &[CoordEditInterval]) -> Option<usize> {
    let mut shift: isize = 0;
    for iv in intervals {
        if wt_pos < iv.wt_start {
            break;
        }
        if iv.wt_start < iv.wt_end {
            if wt_pos > iv.wt_start && wt_pos < iv.wt_end {
                return None;
            }
            if wt_pos == iv.wt_start {
                break;
            }
        }
        let delta = isize::try_from(iv.mut_end - iv.mut_start).unwrap_or(0)
            - isize::try_from(iv.wt_end - iv.wt_start).unwrap_or(0);
        shift += delta;
    }
    usize::try_from(isize::try_from(wt_pos).unwrap_or(0) + shift).ok()
}

/// Maps a 0-based exclusive WT peptide end boundary to its mutant coordinate (placing it BEFORE
/// any pure insertion right at `wt_pos`).
fn map_wt_end_to_mut(wt_pos: usize, intervals: &[CoordEditInterval]) -> Option<usize> {
    let mut shift: isize = 0;
    for iv in intervals {
        if wt_pos <= iv.wt_start {
            break;
        }
        if wt_pos < iv.wt_end {
            return None;
        }
        let delta = isize::try_from(iv.mut_end - iv.mut_start).unwrap_or(0)
            - isize::try_from(iv.wt_end - iv.wt_start).unwrap_or(0);
        shift += delta;
    }
    usize::try_from(isize::try_from(wt_pos).unwrap_or(0) + shift).ok()
}

fn peptide_pair_is_synced(
    wt_seq: &[Residue],
    wt_p: PrimaryPeptideMeta,
    mut_seq: &[Residue],
    mut_p: PrimaryPeptideMeta,
    intervals: &[CoordEditInterval],
) -> bool {
    if !peptides_chemically_equal(wt_seq, wt_p, mut_seq, mut_p) {
        return false;
    }
    // Verify no edit touches the interior of wt_p.
    for iv in intervals {
        if iv.wt_start >= wt_p.end {
            break;
        }
        if (iv.wt_start < iv.wt_end && iv.wt_end > wt_p.start)
            || (iv.wt_start == iv.wt_end && iv.wt_start > wt_p.start && iv.wt_start < wt_p.end)
        {
            return false;
        }
    }
    map_wt_start_to_mut(wt_p.start, intervals) == Some(mut_p.start)
        && map_wt_end_to_mut(wt_p.end, intervals) == Some(mut_p.end)
}

fn diff_partitions_two_pointer(
    wt_seq: &[Residue],
    wt_peps: &[PrimaryPeptideMeta],
    mut_seq: &[Residue],
    mut_peps: &[PrimaryPeptideMeta],
    intervals: &[CoordEditInterval],
) -> Vec<VariantDiagnosticPeptideGroupDto> {
    let mut groups = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);

    while i < wt_peps.len() || j < mut_peps.len() {
        if i < wt_peps.len()
            && j < mut_peps.len()
            && peptide_pair_is_synced(wt_seq, wt_peps[i], mut_seq, mut_peps[j], intervals)
        {
            i += 1;
            j += 1;
            continue;
        }

        let i0 = i;
        let j0 = j;
        while i < wt_peps.len() || j < mut_peps.len() {
            if (i > i0 || j > j0)
                && i < wt_peps.len()
                && j < mut_peps.len()
                && peptide_pair_is_synced(wt_seq, wt_peps[i], mut_seq, mut_peps[j], intervals)
            {
                break;
            }
            if i >= wt_peps.len() {
                j += 1;
            } else if j >= mut_peps.len() {
                i += 1;
            } else {
                let mapped_wt_end =
                    map_wt_end_to_mut(wt_peps[i].end, intervals).unwrap_or_else(|| {
                        intervals
                            .iter()
                            .find(|iv| wt_peps[i].end >= iv.wt_start && wt_peps[i].end <= iv.wt_end)
                            .map_or(mut_peps[j].end, |iv| iv.mut_end)
                    });
                match mapped_wt_end.cmp(&mut_peps[j].end) {
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                    Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                }
            }
        }
        if let Some(group) = build_diagnostic_group(&wt_peps[i0..i], &mut_peps[j0..j]) {
            groups.push(group);
        }
    }
    groups
}

fn diff_partitions_unequal_raw(
    wt_seq: &[Residue],
    wt_peps: &[PrimaryPeptideMeta],
    mut_seq: &[Residue],
    mut_peps: &[PrimaryPeptideMeta],
) -> Vec<VariantDiagnosticPeptideGroupDto> {
    let mut prefix = 0usize;
    while prefix < wt_peps.len()
        && prefix < mut_peps.len()
        && peptides_chemically_equal(wt_seq, wt_peps[prefix], mut_seq, mut_peps[prefix])
    {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while prefix + suffix < wt_peps.len()
        && prefix + suffix < mut_peps.len()
        && peptides_chemically_equal(
            wt_seq,
            wt_peps[wt_peps.len() - 1 - suffix],
            mut_seq,
            mut_peps[mut_peps.len() - 1 - suffix],
        )
    {
        suffix += 1;
    }

    let wt_mid = &wt_peps[prefix..wt_peps.len() - suffix];
    let mut_mid = &mut_peps[prefix..mut_peps.len() - suffix];
    if wt_mid.is_empty() && mut_mid.is_empty() {
        return Vec::new();
    }

    let rows = wt_mid.len();
    let cols = mut_mid.len();
    if rows == 0 || cols == 0 || rows.saturating_mul(cols) > MAX_LCS_CELL_BUDGET {
        return build_diagnostic_group(wt_mid, mut_mid)
            .into_iter()
            .collect();
    }

    // Bounded flat 1D LCS DP (<= 65,536 cells) on exact `(residue_slice, homoserine_lactone)`.
    let stride = cols + 1;
    let mut dp = vec![0u16; (rows + 1) * stride];
    for r in (0..rows).rev() {
        for c in (0..cols).rev() {
            dp[r * stride + c] =
                if peptides_chemically_equal(wt_seq, wt_mid[r], mut_seq, mut_mid[c]) {
                    dp[(r + 1) * stride + (c + 1)].saturating_add(1)
                } else {
                    dp[(r + 1) * stride + c].max(dp[r * stride + (c + 1)])
                };
        }
    }

    let mut anchors = Vec::new();
    let (mut r, mut c) = (0usize, 0usize);
    while r < rows && c < cols {
        if peptides_chemically_equal(wt_seq, wt_mid[r], mut_seq, mut_mid[c]) {
            anchors.push((r, c));
            r += 1;
            c += 1;
        } else if dp[(r + 1) * stride + c] >= dp[r * stride + (c + 1)] {
            r += 1;
        } else {
            c += 1;
        }
    }
    anchors.push((rows, cols));

    let mut groups = Vec::new();
    let (mut prev_r, mut prev_c) = (0usize, 0usize);
    for (ar, ac) in anchors {
        if (prev_r < ar || prev_c < ac)
            && let Some(g) = build_diagnostic_group(&wt_mid[prev_r..ar], &mut_mid[prev_c..ac])
        {
            groups.push(g);
        }
        prev_r = ar + 1;
        prev_c = ac + 1;
    }
    groups
}

fn classify_preserved_pair_delta(delta_da: f64) -> VariantMsResolutionClass {
    let abs_d = delta_da.abs();
    if abs_d < ISOBARIC_EPS_DA {
        VariantMsResolutionClass::IsobaricExact
    } else if (abs_d - NEAR_ISOBARIC_KQ_DA).abs() < NEAR_ISOBARIC_BAND_DA {
        VariantMsResolutionClass::NearIsobaricQVsK
    } else if (abs_d - NEAR_ISOBARIC_DEAM_DA).abs() < NEAR_ISOBARIC_BAND_DA {
        VariantMsResolutionClass::NearIsobaricDeamidationOverlap
    } else {
        VariantMsResolutionClass::Resolvable
    }
}

/// Classifies an altered group symmetrically (`INV-MS-DIGEST-2`):
/// - For `cleavage_site_altered == true`: `Resolvable` iff symmetric mass difference is non-empty
///   at `>= 1e-4 Da` (covering both gain-of-peptide and pure whole-peptide deletions); else
///   `IsobaricExact`.
/// - For 1-to-1 preserved-cleavage pairs: classifies from exact monoisotopic `|mut - wt|`.
fn build_diagnostic_group(
    wt_slice: &[PrimaryPeptideMeta],
    mut_slice: &[PrimaryPeptideMeta],
) -> Option<VariantDiagnosticPeptideGroupDto> {
    if wt_slice.is_empty() && mut_slice.is_empty() {
        return None;
    }
    let wt_refs: Vec<DiagnosticPeptideRefDto> =
        wt_slice.iter().filter_map(|p| p.to_ref_dto()).collect();
    let mut_refs: Vec<DiagnosticPeptideRefDto> =
        mut_slice.iter().filter_map(|p| p.to_ref_dto()).collect();

    let cleavage_site_altered = wt_slice.len() != 1 || mut_slice.len() != 1;
    let (peptide_delta_mass_da, resolution_class) = if cleavage_site_altered {
        let has_unique_mut = mut_slice.iter().any(|mp| {
            wt_slice
                .iter()
                .all(|wp| (mp.mono_da - wp.mono_da).abs() >= ISOBARIC_EPS_DA)
        });
        let has_unique_wt = wt_slice.iter().any(|wp| {
            mut_slice
                .iter()
                .all(|mp| (wp.mono_da - mp.mono_da).abs() >= ISOBARIC_EPS_DA)
        });
        let class = if has_unique_mut || has_unique_wt {
            VariantMsResolutionClass::Resolvable
        } else {
            VariantMsResolutionClass::IsobaricExact
        };
        (None, class)
    } else {
        let delta = round_mass_da_4dp(mut_slice[0].mono_da - wt_slice[0].mono_da);
        (Some(delta), classify_preserved_pair_delta(delta))
    };

    Some(VariantDiagnosticPeptideGroupDto {
        wt_peptides: wt_refs,
        mut_peptides: mut_refs,
        cleavage_site_altered,
        peptide_delta_mass_da,
        resolution_class,
    })
}

fn group_sort_key(g: &VariantDiagnosticPeptideGroupDto) -> (u16, u16) {
    let wt_start = g.wt_peptides.first().map_or(0, |p| p.span.start_1based());
    let mut_start = g
        .mut_peptides
        .first()
        .map_or(wt_start, |p| p.span.start_1based());
    (mut_start, wt_start)
}

fn group_is_observable(g: &VariantDiagnosticPeptideGroupDto) -> bool {
    g.mut_peptides.iter().any(|p| p.observable)
        || (g.mut_peptides.is_empty() && g.wt_peptides.iter().any(|p| p.observable))
}

fn variant_resolution_note(
    resolution_class: VariantMsResolutionClass,
    pure_deletion_loss_of_signal: bool,
) -> Option<String> {
    match resolution_class {
        VariantMsResolutionClass::IsobaricExact => Some(
            "Isobaric diagnostic peptide (0.000 Da shift, e.g. I<->L or composition isomer); requires ETD/w-ion or orthogonal verification."
                .to_owned(),
        ),
        VariantMsResolutionClass::NearIsobaricQVsK => Some(
            "Near-isobaric K<->Q shift (0.0364 Da); requires high-resolution mass analyzer (R > 30,000)."
                .to_owned(),
        ),
        VariantMsResolutionClass::NearIsobaricDeamidationOverlap => Some(
            "Near-isobaric N<->D / Q<->E shift (+0.9840 Da); overlaps spontaneous deamidation and 13C M+1 isotope."
                .to_owned(),
        ),
        VariantMsResolutionClass::Resolvable if pure_deletion_loss_of_signal => {
            Some("Whole-peptide deletion detected via loss-of-signal of observable WT peptide.".to_owned())
        }
        VariantMsResolutionClass::Resolvable => None,
    }
}

fn equal_length_diff_intervals(wt: &[Residue], alt: &[Residue]) -> Vec<CoordEditInterval> {
    let mut intervals = Vec::new();
    let mut k = 0usize;
    while k < wt.len() {
        if wt[k] == alt[k] {
            k += 1;
        } else {
            let s = k;
            while k < wt.len() && wt[k] != alt[k] {
                k += 1;
            }
            intervals.push(CoordEditInterval {
                wt_start: s,
                wt_end: k,
                mut_start: s,
                mut_end: k,
            });
        }
    }
    intervals
}

fn compute_single_variant_diff(
    wt_seq: &[Residue],
    wt_mono_intact: f64,
    wt_primary: &[PrimaryPeptideMeta],
    spec: &ParsedVariantSpec,
    input: &VariantPanelDigestInput<'_>,
) -> Result<VariantDiagnosticPeptideDiffDto, MassSpecError> {
    let mut_formula =
        ElementalFormula::from_residues(&spec.residues).ok_or(MassSpecError::FormulaOverflow)?;
    let intact_delta = round_mass_da_4dp(mut_formula.monoisotopic_mass_da() - wt_mono_intact);
    let mut_prefix = PrefixAtomTable::build(&spec.residues)?;
    let mut_cuts = collect_cleavage_boundaries(&spec.residues, input.protease);
    let mut_primary = build_primary_peptides(
        &spec.residues,
        &mut_prefix,
        &mut_cuts,
        input.protease,
        input.carbamidomethyl_cys,
        input.detectable_min_aa,
        input.detectable_max_aa,
    )?;

    let mut groups = match &spec.origin {
        ParsedVariantOrigin::StructuredEdits(edits) => {
            let intervals = build_edit_intervals(edits, wt_seq.len());
            diff_partitions_two_pointer(
                wt_seq,
                wt_primary,
                &spec.residues,
                &mut_primary,
                &intervals,
            )
        }
        ParsedVariantOrigin::RawSequence if spec.residues.len() == wt_seq.len() => {
            let intervals = equal_length_diff_intervals(wt_seq, &spec.residues);
            diff_partitions_two_pointer(
                wt_seq,
                wt_primary,
                &spec.residues,
                &mut_primary,
                &intervals,
            )
        }
        ParsedVariantOrigin::RawSequence => {
            diff_partitions_unequal_raw(wt_seq, wt_primary, &spec.residues, &mut_primary)
        }
    };

    groups.sort_by_key(group_sort_key);
    let truncated = groups.len() > MAX_DIAGNOSTIC_GROUPS_PER_VARIANT;
    if truncated {
        groups.truncate(MAX_DIAGNOSTIC_GROUPS_PER_VARIANT);
    }

    let cleavage_site_altered = groups.iter().any(|g| g.cleavage_site_altered);
    let any_observable = groups.iter().any(group_is_observable);
    let in_blind_spot = !groups.is_empty() && !any_observable;
    let pure_deletion_loss_of_signal = groups
        .iter()
        .any(|g| g.mut_peptides.is_empty() && g.wt_peptides.iter().any(|p| p.observable));

    let resolution_class = if groups.is_empty() {
        VariantMsResolutionClass::IsobaricExact
    } else if any_observable {
        groups
            .iter()
            .filter(|g| group_is_observable(g))
            .map(|g| g.resolution_class)
            .min()
            .unwrap_or(VariantMsResolutionClass::IsobaricExact)
    } else {
        groups
            .iter()
            .map(|g| g.resolution_class)
            .min()
            .unwrap_or(VariantMsResolutionClass::IsobaricExact)
    };

    Ok(VariantDiagnosticPeptideDiffDto {
        variant_label: spec.label.clone(),
        mutation_summary: spec.mutation_summary.clone(),
        intact_delta_mass_da: intact_delta,
        cleavage_site_altered,
        resolution_class,
        in_blind_spot,
        diagnostic_groups: groups,
        diagnostic_groups_truncated: truncated,
        note: variant_resolution_note(resolution_class, pure_deletion_loss_of_signal),
    })
}

fn materialize_digest_peptides(
    residues: &[Residue],
    prefix: &PrefixAtomTable,
    cuts: &[usize],
    input: &VariantPanelDigestInput<'_>,
) -> Result<(usize, Vec<DigestPeptideDto>, bool), MassSpecError> {
    let num_primary = cuts.len().saturating_sub(1);
    let max_mc = usize::from(input.missed_cleavages.min(super::MAX_MS_MISSED_CLEAVAGES));
    let mut total_peptides = 0usize;
    let mut peptides = Vec::with_capacity(num_primary.min(MAX_RETURNED_PEPTIDES));
    let mut peptides_truncated = false;

    for mc in 0..=max_mc {
        if num_primary <= mc {
            break;
        }
        for i in 0..(num_primary - mc) {
            total_peptides += 1;
            if peptides.len() >= MAX_RETURNED_PEPTIDES {
                peptides_truncated = true;
                continue;
            }
            let start = cuts[i];
            let end = cuts[i + 1 + mc];
            let hsl = is_cnbr_hsl_terminus(residues, input.protease, end);
            let (mono, avg, cys_count) =
                prefix.peptide_masses(start, end, input.carbamidomethyl_cys, hsl)?;
            let plen = end - start;
            let (Ok(s1), Ok(e1), Ok(plen_u16), Ok(mc_u8)) = (
                u16::try_from(start + 1),
                u16::try_from(end),
                u16::try_from(plen),
                u8::try_from(mc),
            ) else {
                continue;
            };
            let Some(span) = ConstructSpan1::from_raw_1based(s1, e1) else {
                continue;
            };
            let (hse_monoisotopic_da, hse_average_da) = if hsl {
                (
                    Some(round_mass_da_4dp(
                        mono + ElementalFormula::WATER.monoisotopic_mass_da(),
                    )),
                    Some(round_mass_da_4dp(
                        avg + ElementalFormula::WATER.average_mass_da(),
                    )),
                )
            } else {
                (None, None)
            };
            peptides.push(DigestPeptideDto {
                span,
                missed_cleavages: mc_u8,
                seq_len: plen_u16,
                sequence_preview: format_peptide_preview(&residues[start..end]),
                cys_count,
                homoserine_lactone: hsl,
                hse_monoisotopic_da,
                hse_average_da,
                monoisotopic_mass_da: round_mass_da_4dp(mono),
                average_mass_da: round_mass_da_4dp(avg),
                mz_z1: positive_ion_mz(mono, 1),
                mz_z2: positive_ion_mz(mono, 2),
                mz_z3: positive_ion_mz(mono, 3),
                observable: classify_detectability(
                    plen,
                    input.detectable_min_aa,
                    input.detectable_max_aa,
                )
                .is_none(),
            });
        }
    }
    Ok((total_peptides, peptides, peptides_truncated))
}

fn evaluate_variant_panel(
    residues: &[Residue],
    prefix: &PrefixAtomTable,
    cuts: &[usize],
    input: &VariantPanelDigestInput<'_>,
    isolate_invalid_variants: bool,
) -> Result<(Vec<VariantDiagnosticPeptideDiffDto>, Vec<String>), MassSpecError> {
    let mut variant_diffs = Vec::new();
    let mut skipped_variants = Vec::new();
    if input.variants.is_empty() {
        return Ok((variant_diffs, skipped_variants));
    }
    let wt_formula =
        ElementalFormula::from_residues(residues).ok_or(MassSpecError::FormulaOverflow)?;
    let wt_mono_intact = wt_formula.monoisotopic_mass_da();
    let wt_primary = build_primary_peptides(
        residues,
        prefix,
        cuts,
        input.protease,
        input.carbamidomethyl_cys,
        input.detectable_min_aa,
        input.detectable_max_aa,
    )?;
    for (idx, raw_var) in input.variants.iter().enumerate() {
        match parse_polymorphic_variant_fail_closed(raw_var, idx, residues) {
            Ok(spec) => {
                match compute_single_variant_diff(
                    residues,
                    wt_mono_intact,
                    &wt_primary,
                    &spec,
                    input,
                ) {
                    Ok(diff) => variant_diffs.push(diff),
                    Err(e) if isolate_invalid_variants => {
                        skipped_variants.push(format!("variant[{}]: {e}", idx + 1));
                    }
                    Err(e) => return Err(e),
                }
            }
            Err(msg) if isolate_invalid_variants => {
                skipped_variants.push(format!("variant[{}]: {msg}", idx + 1));
            }
            Err(message) => {
                return Err(MassSpecError::InvalidVariant {
                    index: idx,
                    message,
                });
            }
        }
    }
    Ok((variant_diffs, skipped_variants))
}

/// Runs deterministic `E31` proteolytic digest, blind-spot audit, alternate-protease
/// recommendations, and fail-closed variant-panel diagnostic peptide diff (`INV-MS-DIGEST-1`,
/// `INV-MS-DIGEST-2`).
pub fn compute_proteolytic_digest(
    residues: &[Residue],
    input: &VariantPanelDigestInput<'_>,
) -> Result<ProteolyticDigestReportDto, MassSpecError> {
    compute_proteolytic_digest_with_isolation(residues, input, false)
}

/// Runs `E31` proteolytic digest with optional per-variant fault isolation (`isolate_invalid_variants`:
/// `true` in `pvault-audit` batch mode so a single Stage-0-invalid or ambiguous batch entry is
/// recorded in `skipped_variants` without aborting WT mass-spec or valid sibling variants).
pub fn compute_proteolytic_digest_with_isolation(
    residues: &[Residue],
    input: &VariantPanelDigestInput<'_>,
    isolate_invalid_variants: bool,
) -> Result<ProteolyticDigestReportDto, MassSpecError> {
    if residues.is_empty() {
        return Err(MassSpecError::EmptySequence);
    }
    let prefix = PrefixAtomTable::build(residues)?;
    let cuts = collect_cleavage_boundaries(residues, input.protease);
    let (total_peptides, peptides, peptides_truncated) =
        materialize_digest_peptides(residues, &prefix, &cuts, input)?;
    let (
        observable_coverage_pct,
        blind_spot_spans,
        blind_spot_spans_truncated,
        target_site_blind_spots,
    ) = audit_primary_blind_spots(
        &cuts,
        residues.len(),
        input.detectable_min_aa,
        input.detectable_max_aa,
        input.target_positions_1based,
    );
    let recommended_proteases = recommend_alternate_proteases(
        residues,
        input.protease,
        input.detectable_min_aa,
        input.detectable_max_aa,
        &target_site_blind_spots,
    );
    let (variant_diffs, skipped_variants) =
        evaluate_variant_panel(residues, &prefix, &cuts, input, isolate_invalid_variants)?;

    Ok(ProteolyticDigestReportDto {
        seq_len: residues.len(),
        protease: input.protease,
        missed_cleavages: input.missed_cleavages,
        carbamidomethyl_cys: input.carbamidomethyl_cys,
        detectable_window: [input.detectable_min_aa, input.detectable_max_aa],
        total_peptides,
        observable_coverage_pct,
        peptides,
        blind_spot_spans,
        target_site_blind_spots,
        recommended_proteases,
        variant_diffs,
        skipped_variants,
        peptides_truncated,
        blind_spot_spans_truncated,
    })
}
