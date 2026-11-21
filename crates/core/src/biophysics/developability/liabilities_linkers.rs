//! Coiled-Coil Heptad Core Masks and Inter-Domain Linker Audits.

use super::{AaComposition, ConstructCompartmentIntent, round_2dp};
use crate::types::{ConstructSpan1, Residue};
use serde::{Deserialize, Serialize};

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

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LinkerOrigin {
    NaturalInterdomain = 1,
    EngineeredSynthetic = 2,
}

const _: () = assert!(core::mem::size_of::<Option<LinkerOrigin>>() == 1);

#[derive(Copy, Clone)]
struct LinkerSliceSpec {
    start_0: usize,
    end_0_excl: usize,
    base_class: &'static str,
    origin: LinkerOrigin,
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

#[inline]
fn classify_synthetic_linker_subsequence(slice: &[Residue]) -> Option<&'static str> {
    for (cls, motif) in SYNTHETIC_LINKER_MOTIFS {
        if slice.len() >= motif.len() && slice.windows(motif.len()).any(|w| w == motif) {
            return Some(cls);
        }
    }
    None
}

/// Checks an engineered synthetic linker for secretory Furin/PCSK cleavage (`R-x-[RK]-R-{P}`,
/// Duckert et al. 2004 `P1' != P` exclusion) strictly under `ConstructCompartmentIntent::Secreted`.
fn detect_linker_protease_liability(
    slice: &[Residue],
    intent: ConstructCompartmentIntent,
) -> Option<String> {
    if intent != ConstructCompartmentIntent::Secreted {
        return None;
    }
    for i in 0..slice.len().saturating_sub(4) {
        if slice[i] == Residue::R
            && matches!(slice[i + 2], Residue::K | Residue::R)
            && slice[i + 3] == Residue::R
            && slice[i + 4] != Residue::P
        {
            return Some("Furin/PCSK endoprotease cleavage site (R-x-[RK]-R-{P})".to_owned());
        }
    }
    None
}

/// Maximum physically extended trans-peptide contour reach per residue (`3.50 Å/aa`) used to
/// detect taut/over-stretched synthetic fusion linkers (`d_ee / L >= 3.50 Å/aa`).
const MAX_EXTENDED_CONTOUR_A_PER_AA: f32 = 3.50;

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Linker coordinates and 1-based spans fit in u16 and f32"
)]
fn build_linker_audit_entry_resolved_anchors(
    residues: &[Residue],
    spec: LinkerSliceSpec,
    intent: ConstructCompartmentIntent,
    anchor_ca_pair: Option<([f32; 3], [f32; 3])>,
) -> Option<InterDomainLinkerAuditDto> {
    let slice = &residues[spec.start_0..spec.end_0_excl];
    let seq_str: String = slice.iter().map(|r| r.to_char()).collect();
    let comp = AaComposition::from_residues(slice);
    let linker_class = if slice.len() >= 8 && comp.gravy() > 0.50 {
        "hydrophobic_collapse_risk".to_owned()
    } else {
        spec.base_class.to_owned()
    };
    let raw_dist_a = anchor_ca_pair.and_then(|(ca_a, ca_b)| {
        let dx = ca_b[0] - ca_a[0];
        let dy = ca_b[1] - ca_a[1];
        let dz = ca_b[2] - ca_a[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        dist.is_finite().then_some(dist)
    });
    let end_to_end_distance_a = raw_dist_a.map(round_2dp);
    let (protease_liability, is_geometrically_strained) = match spec.origin {
        // Native folded 3D inter-domain linkers cannot physically exceed peptide contour length
        // and are exempt from engineered-linker geometric strain and protease liability warnings.
        LinkerOrigin::NaturalInterdomain => (None, false),
        LinkerOrigin::EngineeredSynthetic => {
            let max_extended_contour = MAX_EXTENDED_CONTOUR_A_PER_AA * (slice.len() as f32);
            (
                detect_linker_protease_liability(slice, intent),
                raw_dist_a.is_some_and(|dist| dist >= max_extended_contour),
            )
        }
    };

    let span = ConstructSpan1::from_raw_1based((spec.start_0 + 1) as u16, spec.end_0_excl as u16)?;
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
    intent: ConstructCompartmentIntent,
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
                    let (base_class, origin) =
                        classify_synthetic_linker_subsequence(&residues[gap_start_0..gap_end_0])
                            .map_or(
                                ("natural_interdomain", LinkerOrigin::NaturalInterdomain),
                                |cls| (cls, LinkerOrigin::EngineeredSynthetic),
                            );
                    let anchor_a = gap_start_0.saturating_sub(1);
                    let anchor_b = gap_end_0.min(n.saturating_sub(1));
                    if let Some(entry) = build_linker_audit_entry_resolved_anchors(
                        residues,
                        LinkerSliceSpec {
                            start_0: gap_start_0,
                            end_0_excl: gap_end_0,
                            base_class,
                            origin,
                        },
                        intent,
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
                    LinkerSliceSpec {
                        start_0: idx,
                        end_0_excl: end_idx,
                        base_class: cls,
                        origin: LinkerOrigin::EngineeredSynthetic,
                    },
                    intent,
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
/// auditing secretory Furin cleavage liabilities (`R-x-[RK]-R-{P}`), hydrophobic collapse, and
/// 3D Euclidean tautness (`d_ee / L >= 3.50 Å/aa`, strictly on engineered synthetic linkers).
#[must_use]
pub fn audit_inter_domain_linkers(
    residues: &[Residue],
    domain_spans: &[ConstructSpan1],
    ca_coords: Option<&[[f32; 3]]>,
    intent: ConstructCompartmentIntent,
) -> Vec<InterDomainLinkerAuditDto> {
    scan_inter_domain_linkers_with_anchor_lookup(residues, domain_spans, intent, |a, b| {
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
    intent: ConstructCompartmentIntent,
) -> Vec<InterDomainLinkerAuditDto> {
    scan_inter_domain_linkers_with_anchor_lookup(residues, domain_spans, intent, |a, b| {
        resolve_optional_anchor_pair(ca_coords, a, b)
    })
}

#[cfg(test)]
mod non_finite_anchor_tests {
    use super::*;

    #[test]
    fn non_finite_anchor_coords_yield_none_distance_and_unstrained() {
        let seq: Vec<Residue> = b"AAAAAGGGGSGGGGSAAAAA"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("valid aa"))
            .collect();
        let n = seq.len();
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut coords = vec![[0.0f32, 0.0, 0.0]; n];
            coords[n - 5] = [bad, 0.0, 0.0];
            let audited = audit_inter_domain_linkers(
                &seq,
                &[],
                Some(&coords),
                ConstructCompartmentIntent::Cytosolic,
            );
            assert_eq!(
                audited.len(),
                1,
                "expected single engineered (G4S)2 linker match for {bad}"
            );
            assert_eq!(
                audited[0].end_to_end_distance_a, None,
                "non-finite anchor coord ({bad}) must yield end_to_end_distance_a == None"
            );
            assert!(
                !audited[0].is_geometrically_strained,
                "non-finite anchor coord ({bad}) must never trigger is_geometrically_strained"
            );
        }
    }
}
