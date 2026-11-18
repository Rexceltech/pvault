//! Coil-Gated Chemical Degradation, Coiled-Coil Heptad Core Masks, and Inter-Domain Linker Audits.

use super::{AaComposition, MAX_CHEMICAL_LIABILITY_SITES, round_2dp};
use crate::types::{ConstructPos1, ConstructSpan1, Residue};
use serde::{Deserialize, Serialize};

/// Robinson & Robinson (*PNAS* 2001) empirical $\text{Asn-Xaa}$ deamidation half-lives $t_{1/2}$ (in days)
/// at $\text{pH } 7.4$, $37^\circ\text{C}$ in unstructured pentapeptides (`Gly-Xaa-Asn-Yaa-Gly`),
/// indexed by canonical `Residue` (`0..20`, `A..=Y`, `80 B` in `.rodata`, `RM-116`).
pub const ROBINSON_ASN_XAA_HALF_LIFE_DAYS: [f32; 20] = [
    22.5,  // A (0): Asn-Ala
    14.0,  // C (1): Asn-Cys
    32.0,  // D (2): Asn-Asp
    38.0,  // E (3): Asn-Glu
    62.0,  // F (4): Asn-Phe
    1.15,  // G (5): Asn-Gly (fastest succinimide ring closure)
    9.8,   // H (6): Asn-His (imidazole general-base catalysis)
    295.0, // I (7): Asn-Ile (beta-branched steric shield)
    56.0,  // K (8): Asn-Lys
    118.0, // L (9): Asn-Leu
    52.0,  // M (10): Asn-Met
    36.0,  // N (11): Asn-Asn
    450.0, // P (12): Asn-Pro (lacks backbone amide NH)
    58.0,  // Q (13): Asn-Gln
    44.0,  // R (14): Asn-Arg
    15.8,  // S (15): Asn-Ser (beta-hydroxyl nucleophilic assistance)
    47.0,  // T (16): Asn-Thr
    245.0, // V (17): Asn-Val (beta-branched steric shield)
    84.0,  // W (18): Asn-Trp
    74.0,  // Y (19): Asn-Tyr
];

/// Coil/exposure-gated chemical degradation hotspot (`Asn-Xaa` deamidation, `Asp-Xaa` isomerization, `DP` acid cleavage)
/// with Robinson & Robinson (*PNAS* 2001) quantitative half-life estimation at pH 7.4, 37°C (`RM-116`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChemicalDegradationSiteDto {
    pub pos_1based: ConstructPos1,
    pub motif: String,
    pub mechanism: &'static str,
    pub local_coil_score: f32,
    pub solvent_exposed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_half_life_days_ph74_37c: Option<f32>,
}

/// Multi-domain fusion linker geometry, protease susceptibility, and 3D Euclidean strain audit (`RM-116`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterDomainLinkerAuditDto {
    pub span: ConstructSpan1,
    pub sequence: String,
    pub linker_class: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protease_liability: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_to_end_distance_a: Option<f32>,
    pub is_geometrically_strained: bool,
}

/// Chou-Fasman coil/turn propensity weight (scaled $\times 100$) indexed by canonical `Residue` (`0..20`).
const COIL_TURN_PROPENSITY_X100: [u16; 20] = [
    66,  // A
    119, // C
    146, // D
    74,  // E
    60,  // F
    156, // G
    95,  // H
    47,  // I
    101, // K
    59,  // L
    60,  // M
    156, // N
    152, // P
    98,  // Q
    95,  // R
    143, // S
    96,  // T
    50,  // V
    96,  // W
    114, // Y
];

#[inline]
fn local_coil_score_7aa(residues: &[Residue], center_idx: usize) -> f32 {
    let lo = center_idx.saturating_sub(3);
    let hi = (center_idx + 3).min(residues.len().saturating_sub(1));
    if lo > hi {
        return 1.0;
    }
    let mut sum = 0u32;
    let mut count = 0u32;
    for &r in &residues[lo..=hi] {
        let idx = r.as_usize();
        let w = if idx < 20 {
            u32::from(COIL_TURN_PROPENSITY_X100[idx])
        } else {
            100
        };
        sum += w;
        count += 1;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "sum <= 1200 and count <= 7 fit exactly in f32"
    )]
    {
        round_2dp((sum as f32) / ((count * 100) as f32))
    }
}

#[inline]
fn estimate_robinson_half_life_days(
    r0: Residue,
    r1: Residue,
    coil_score: f32,
    is_exposed: bool,
    in_3d_secondary_struct: bool,
    hse_up: Option<u8>,
) -> Option<(&'static str, Option<f32>)> {
    if r0 == Residue::D && r1 == Residue::P {
        return Some(("Acid-labile Asp-Pro peptide bond cleavage", None));
    }
    if !matches!(r0, Residue::N | Residue::D) || r1 == Residue::P {
        return None;
    }
    let base_days = ROBINSON_ASN_XAA_HALF_LIFE_DAYS
        .get(r1.as_usize())
        .copied()
        .unwrap_or(45.0);
    let iso_mult = if r0 == Residue::D { 3.20 } else { 1.0 };
    let coil_norm = (coil_score / 1.28).clamp(0.0, 1.0);
    let f_conf = (2.20 * (1.0 - coil_norm)).exp();
    let f_ss_3d = if in_3d_secondary_struct { 10.0 } else { 1.0 };
    let f_burial = if !is_exposed {
        8.0
    } else if let Some(up) = hse_up
        && up >= 10
    {
        let clamped_up = f32::from(up.min(16));
        let ratio = 20.0 / (20.0 - clamped_up);
        ratio * ratio
    } else {
        1.0
    };
    let t_half = round_2dp(base_days * iso_mult * f_conf * f_ss_3d * f_burial);
    if t_half > 35.0 && !matches!((r0, r1), (Residue::N | Residue::D, Residue::G | Residue::S)) {
        return None;
    }
    let mech = match (r0, r1) {
        (Residue::N, Residue::G) => "Asn deamidation (fast succinimide hotspot)",
        (Residue::N, Residue::H) => "Asn deamidation (His imidazole general-base catalysis)",
        (Residue::N, Residue::S) => "Asn deamidation (polar Ser catalysis)",
        (Residue::N, _) => "Asn deamidation (Robinson sequence-modulated succinimide)",
        (Residue::D, Residue::G) => "Asp isomerization (isoAsp succinimide hotspot)",
        _ => "Asp isomerization (Robinson sequence-modulated isoAsp)",
    };
    Some((mech, Some(t_half)))
}

/// Scans `residues` for chemical degradation hotspots (`Asn-Xaa` deamidation, `Asp-Xaa` isomerization,
/// `DP` acid cleavage) gated by local coil/turn propensity ($\ge 1.08$), optional 3D solvent exposure,
/// and Robinson & Robinson (*PNAS* 2001) quantitative half-life estimation (`RM-116`).
#[must_use]
pub fn scan_coil_gated_chemical_liabilities(
    residues: &[Residue],
    exposed_mask: Option<&[bool]>,
) -> Vec<ChemicalDegradationSiteDto> {
    scan_coil_gated_chemical_liabilities_with_3d(residues, exposed_mask, None, None)
}

/// Scans `residues` for chemical degradation hotspots (`Asn-Xaa` deamidation, `Asp-Xaa` isomerization,
/// `DP` acid cleavage) incorporating 3D $\alpha$-helix / paired $\beta$-sheet secondary-structure
/// protection ($10\times$ multiplier) and continuous $\text{HSE}_{\text{up}}$ burial scaling
/// (`INV-DEAMIDATION-3D-PROTECTION-1`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue index is clamped to u16::MAX"
)]
pub fn scan_coil_gated_chemical_liabilities_with_3d(
    residues: &[Residue],
    exposed_mask: Option<&[bool]>,
    structured_3d_core_mask: Option<&[bool]>,
    hse_up_per_residue: Option<&[u8]>,
) -> Vec<ChemicalDegradationSiteDto> {
    let len = residues.len().min(usize::from(u16::MAX));
    if len < 2 {
        return Vec::new();
    }
    let mut sites = Vec::new();
    for i in 0..(len - 1) {
        let coil_score = local_coil_score_7aa(residues, i);
        if coil_score < 1.08 {
            continue;
        }
        let is_exposed = exposed_mask.is_none_or(|mask| {
            mask.get(i).copied().unwrap_or(true) || mask.get(i + 1).copied().unwrap_or(true)
        });
        if !is_exposed {
            continue;
        }
        let in_3d_ss = structured_3d_core_mask.is_some_and(|mask| {
            mask.get(i).copied().unwrap_or(false) || mask.get(i + 1).copied().unwrap_or(false)
        });
        let hse_up = hse_up_per_residue.and_then(|s| s.get(i).copied());
        let r0 = residues[i];
        let r1 = residues[i + 1];
        let Some((mech, half_life)) =
            estimate_robinson_half_life_days(r0, r1, coil_score, is_exposed, in_3d_ss, hse_up)
        else {
            continue;
        };
        if half_life.is_some_and(|t| t > 35.0) {
            continue;
        }
        let Some(pos_1based) = ConstructPos1::new((i + 1) as u16) else {
            continue;
        };
        sites.push(ChemicalDegradationSiteDto {
            pos_1based,
            motif: format!("{}{}", r0.to_char(), r1.to_char()),
            mechanism: mech,
            local_coil_score: coil_score,
            solvent_exposed: is_exposed,
            estimated_half_life_days_ph74_37c: half_life,
        });
        if sites.len() >= MAX_CHEMICAL_LIABILITY_SITES {
            break;
        }
    }
    sites
}

#[inline]
const fn is_coiled_coil_core_hydrophobic(r: Residue) -> bool {
    matches!(
        r,
        Residue::I | Residue::L | Residue::V | Residue::M | Residue::F | Residue::Y
    )
}

/// Identifies 1D Lupas/Harbury coiled-coil heptad repeat (`a-b-c-d-e-f-g`) windows (`>= 21 aa`)
/// and marks hydrophobic `a` and `d` core register positions (`I, L, V, M, F, Y`) in `mask` as `true`
/// so oligomerization interfaces are protected from `SAP-8Å` warnings and `PROSS`/`SERp` mutations (`RM-116`).
pub fn mark_coiled_coil_heptad_core_mask(residues: &[Residue], mask: &mut [bool]) {
    const WINDOW: usize = 21;
    let n = residues.len().min(mask.len());
    if n < WINDOW {
        return;
    }
    for start in 0..=(n - WINDOW) {
        let win = &residues[start..(start + WINDOW)];
        if win.contains(&Residue::P) {
            continue;
        }
        let charged_cnt = win
            .iter()
            .filter(|&&r| matches!(r, Residue::K | Residue::R | Residue::E | Residue::D))
            .count();
        if charged_cnt < 5 {
            continue;
        }
        let mut best_phase = None;
        let mut best_ad_hydro = 0usize;
        for phase in 0..7 {
            let mut ad_hydro = 0usize;
            for (offset, &res) in win.iter().enumerate() {
                let reg = (offset + phase) % 7;
                if (reg == 0 || reg == 3) && is_coiled_coil_core_hydrophobic(res) {
                    ad_hydro += 1;
                }
            }
            if ad_hydro >= 4 && ad_hydro > best_ad_hydro {
                best_ad_hydro = ad_hydro;
                best_phase = Some(phase);
            }
        }
        if let Some(phase) = best_phase {
            for (offset, &res) in win.iter().enumerate() {
                let reg = (offset + phase) % 7;
                if (reg == 0 || reg == 3) && is_coiled_coil_core_hydrophobic(res) {
                    mask[start + offset] = true;
                }
            }
        }
    }
}

const SYNTHETIC_LINKER_MOTIFS: [(&str, &[Residue]); 5] = [
    (
        "flexible_gs",
        &[Residue::G, Residue::G, Residue::G, Residue::G, Residue::S],
    ),
    (
        "rigid_helical_eaaak",
        &[Residue::E, Residue::A, Residue::A, Residue::A, Residue::K],
    ),
    (
        "flexible_gs",
        &[
            Residue::G,
            Residue::S,
            Residue::A,
            Residue::G,
            Residue::S,
            Residue::A,
        ],
    ),
    (
        "rigid_proline_papap",
        &[Residue::P, Residue::A, Residue::P, Residue::A, Residue::P],
    ),
    (
        "flexible_gs",
        &[
            Residue::K,
            Residue::E,
            Residue::S,
            Residue::G,
            Residue::S,
            Residue::V,
            Residue::S,
            Residue::S,
            Residue::E,
            Residue::Q,
            Residue::L,
            Residue::A,
            Residue::Q,
            Residue::F,
            Residue::R,
            Residue::S,
            Residue::L,
            Residue::D,
        ],
    ),
];

fn detect_linker_protease_liability(slice: &[Residue]) -> Option<String> {
    for i in 0..slice.len() {
        if i + 3 < slice.len()
            && slice[i] == Residue::R
            && matches!(slice[i + 2], Residue::K | Residue::R)
            && slice[i + 3] == Residue::R
        {
            return Some("Furin/Kex2 endoprotease cleavage site (R-X-K/R-R)".to_owned());
        }
        if i + 1 < slice.len()
            && matches!(
                (slice[i], slice[i + 1]),
                (Residue::R | Residue::K, Residue::R | Residue::K)
            )
        {
            return Some(format!(
                "Dibasic OmpT/Kex2 protease susceptibility ({}{})",
                slice[i].to_char(),
                slice[i + 1].to_char()
            ));
        }
    }
    None
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Linker coordinates and 1-based spans fit in u16 and f32"
)]
fn build_linker_audit_entry_resolved_anchors(
    residues: &[Residue],
    start_0: usize,
    end_0_excl: usize,
    base_class: &str,
    anchor_ca_pair: Option<([f32; 3], [f32; 3])>,
) -> Option<InterDomainLinkerAuditDto> {
    let slice = &residues[start_0..end_0_excl];
    let seq_str: String = slice.iter().map(|r| r.to_char()).collect();
    let comp = AaComposition::from_residues(slice);
    let linker_class = if slice.len() >= 8 && comp.gravy() > 0.50 {
        "hydrophobic_collapse_risk".to_owned()
    } else {
        base_class.to_owned()
    };
    let protease_liability = detect_linker_protease_liability(slice);
    let end_to_end_distance_a = anchor_ca_pair.map(|(ca_a, ca_b)| {
        let dx = ca_b[0] - ca_a[0];
        let dy = ca_b[1] - ca_a[1];
        let dz = ca_b[2] - ca_a[2];
        round_2dp((dx * dx + dy * dy + dz * dz).sqrt())
    });
    let max_relaxed_reach = 3.20 * (slice.len() as f32);
    let is_geometrically_strained =
        end_to_end_distance_a.is_some_and(|dist| dist > max_relaxed_reach);

    let span = ConstructSpan1::from_raw_1based((start_0 + 1) as u16, end_0_excl as u16)?;
    Some(InterDomainLinkerAuditDto {
        span,
        sequence: seq_str,
        linker_class,
        protease_liability,
        end_to_end_distance_a,
        is_geometrically_strained,
    })
}

#[inline]
fn resolve_dense_anchor_pair(
    ca_coords: Option<&[[f32; 3]]>,
    anchor_a: usize,
    anchor_b: usize,
) -> Option<([f32; 3], [f32; 3])> {
    let coords = ca_coords?;
    Some((*coords.get(anchor_a)?, *coords.get(anchor_b)?))
}

#[inline]
fn resolve_optional_anchor_pair(
    ca_coords: Option<&[Option<[f32; 3]>]>,
    anchor_a: usize,
    anchor_b: usize,
) -> Option<([f32; 3], [f32; 3])> {
    let coords = ca_coords?;
    Some(((*coords.get(anchor_a)?)?, (*coords.get(anchor_b)?)?))
}

fn scan_inter_domain_linkers_with_anchor_lookup<F>(
    residues: &[Residue],
    domain_spans: &[ConstructSpan1],
    lookup_anchors: F,
) -> Vec<InterDomainLinkerAuditDto>
where
    F: Fn(usize, usize) -> Option<([f32; 3], [f32; 3])>,
{
    let n = residues.len().min(usize::from(u16::MAX));
    if n < 10 {
        return Vec::new();
    }
    let mut results = Vec::new();

    if domain_spans.len() >= 2 {
        let mut sorted_spans = domain_spans.to_vec();
        sorted_spans.sort_unstable();
        for pair in sorted_spans.windows(2) {
            let prev_end_1 = usize::from(pair[0].end_1based());
            let next_start_1 = usize::from(pair[1].start_1based());
            if next_start_1 > prev_end_1 + 1 {
                let gap_start_0 = prev_end_1.min(n);
                let gap_end_0 = next_start_1.saturating_sub(1).min(n);
                let gap_len = gap_end_0.saturating_sub(gap_start_0);
                if (4..=60).contains(&gap_len) {
                    let anchor_a = gap_start_0.saturating_sub(1);
                    let anchor_b = gap_end_0.min(n.saturating_sub(1));
                    if let Some(entry) = build_linker_audit_entry_resolved_anchors(
                        residues,
                        gap_start_0,
                        gap_end_0,
                        "natural_interdomain",
                        lookup_anchors(anchor_a, anchor_b),
                    ) {
                        results.push(entry);
                    }
                }
            }
        }
    }

    let mut idx = 4usize;
    while idx + 5 <= n.saturating_sub(4) {
        let mut matched: Option<(&str, usize)> = None;
        for (cls, motif) in SYNTHETIC_LINKER_MOTIFS {
            if residues[idx..].starts_with(motif) {
                let mut end_idx = idx + motif.len();
                while end_idx + motif.len() <= n && residues[end_idx..].starts_with(motif) {
                    end_idx += motif.len();
                }
                matched = Some((cls, end_idx));
                break;
            }
        }
        if let Some((cls, mut end_idx)) = matched {
            while end_idx < n.saturating_sub(2)
                && matches!(
                    residues[end_idx],
                    Residue::R | Residue::K | Residue::G | Residue::S
                )
                && end_idx.saturating_sub(idx) < 35
            {
                end_idx += 1;
            }
            let start_1 = u16::try_from(idx + 1).unwrap_or(u16::MAX);
            let end_1 = u16::try_from(end_idx).unwrap_or(u16::MAX);
            if let Some(cand_span) = ConstructSpan1::from_raw_1based(start_1, end_1)
                && !results.iter().any(|r| r.span.overlaps(cand_span))
            {
                let anchor_a = idx.saturating_sub(1);
                let anchor_b = end_idx.min(n.saturating_sub(1));
                if let Some(entry) = build_linker_audit_entry_resolved_anchors(
                    residues,
                    idx,
                    end_idx,
                    cls,
                    lookup_anchors(anchor_a, anchor_b),
                ) {
                    results.push(entry);
                }
            }
            idx = end_idx;
        } else {
            idx += 1;
        }
    }

    results
}

/// Scans `residues` and optional multi-domain `domain_spans` + dense 3D `ca_coords` for synthetic
/// fusion linkers (`GGGGS`, `EAAAK`, `GSAGSA`, `PAPAP`) and natural inter-domain connectors (`4..=60 aa`),
/// auditing protease cleavage liabilities, hydrophobic collapse, and 3D Euclidean distance strain (`RM-116`).
#[must_use]
pub fn audit_inter_domain_linkers(
    residues: &[Residue],
    domain_spans: &[ConstructSpan1],
    ca_coords: Option<&[[f32; 3]]>,
) -> Vec<InterDomainLinkerAuditDto> {
    scan_inter_domain_linkers_with_anchor_lookup(residues, domain_spans, |a, b| {
        resolve_dense_anchor_pair(ca_coords, a, b)
    })
}

/// Scans `residues` and optional multi-domain `domain_spans` + per-residue optional `ca_coords`
/// (`None` on unmodeled terminal tags/loops, `Some([x, y, z])` on resolved 3D core residues) so 3D linker
/// Euclidean strain remains active across tagged constructs without fabricating `[0.0, 0.0, 0.0]` (`[CRITICAL-5]`).
#[must_use]
pub fn audit_inter_domain_linkers_with_optional_ca(
    residues: &[Residue],
    domain_spans: &[ConstructSpan1],
    ca_coords: Option<&[Option<[f32; 3]>]>,
) -> Vec<InterDomainLinkerAuditDto> {
    scan_inter_domain_linkers_with_anchor_lookup(residues, domain_spans, |a, b| {
        resolve_optional_anchor_pair(ca_coords, a, b)
    })
}
