//! Coiled-Coil Heptad Core Masks and Inter-Domain Linker Audits.

use super::{AaComposition, ConstructCompartmentIntent, round_2dp};
use crate::types::{ConstructSpan1, Residue};
use serde::{Deserialize, Serialize};

/// Pathological poly-glutamine polar-zipper amyloidogenesis threshold (`>= 36` consecutive `Q`,
/// Perutz et al. 1994 *PNAS* 91:5355; Scherzinger et al. 1997 *Cell* 90:549; `INV-W4B-SEG-GATE-5`).
pub const POLY_GLN_AMYLOID_THRESHOLD_AA: u16 = 36;

/// Returns the 1-based closed [`ConstructSpan1`] of the longest contiguous poly-glutamine (`Q`)
/// tract of length `>= POLY_GLN_AMYLOID_THRESHOLD_AA` (`36 aa`), breaking ties by earliest start,
/// in a single $O(L)$ zero-allocation pass (`INV-W4B-SEG-GATE-5`).
#[must_use]
pub fn find_longest_poly_gln_tract(residues: &[Residue]) -> Option<ConstructSpan1> {
    let threshold = usize::from(POLY_GLN_AMYLOID_THRESHOLD_AA);
    if residues.len() < threshold {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    let mut run_start: Option<usize> = None;
    for (idx, &res) in residues.iter().enumerate() {
        if res == Residue::Q {
            if run_start.is_none() {
                run_start = Some(idx);
            }
        } else if let Some(s) = run_start.take() {
            let len = idx - s;
            if len >= threshold && best.is_none_or(|(_, blen)| len > blen) {
                best = Some((s, len));
            }
        }
    }
    if let Some(s) = run_start {
        let len = residues.len() - s;
        if len >= threshold && best.is_none_or(|(_, blen)| len > blen) {
            best = Some((s, len));
        }
    }
    let (s0, len) = best?;
    let start_1b = u16::try_from(s0.saturating_add(1)).ok()?;
    let end_1b = u16::try_from(s0.saturating_add(len)).ok()?;
    ConstructSpan1::from_raw_1based(start_1b, end_1b)
}

/// Closed 1-byte classification of an inter-domain fusion or natural connector linker
/// (`size_of::<Option<LinkerClass>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum LinkerClass {
    /// Flexible glycine-serine / polar engineered spacer (`GGGGS`, `GSAGSA`, `KESGSVSSEQLAQFRSLD`, or short synthetic GS).
    FlexibleGs = 1,
    /// Rigid $\alpha$-helical salt-bridged spacer (`EAAAK` repeat).
    RigidHelicalEaaak = 2,
    /// Rigid proline-alanine steric spacer (`PAPAP` repeat).
    RigidProlinePapap = 3,
    /// Long hydrophobic inter-domain span (`len >= 8` and `GRAVY > 0.50`) prone to hydrophobic collapse.
    HydrophobicCollapseRisk = 4,
    /// Native non-engineered inter-domain connector between annotated structural domains.
    NaturalInterdomain = 5,
}

const _: () = assert!(core::mem::size_of::<LinkerClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<LinkerClass>>() == 1);

impl LinkerClass {
    /// Canonical lowercase `snake_case` wire string for this linker class.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FlexibleGs => "flexible_gs",
            Self::RigidHelicalEaaak => "rigid_helical_eaaak",
            Self::RigidProlinePapap => "rigid_proline_papap",
            Self::HydrophobicCollapseRisk => "hydrophobic_collapse_risk",
            Self::NaturalInterdomain => "natural_interdomain",
        }
    }
}

impl core::fmt::Display for LinkerClass {
    #[inline]
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl AsRef<str> for LinkerClass {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// Multi-domain fusion linker geometry, protease susceptibility, and 3D Euclidean strain audit (`RM-116`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct InterDomainLinkerAuditDto {
    pub span: ConstructSpan1,
    pub sequence: String,
    pub linker_class: LinkerClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protease_liability: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_to_end_distance_a: Option<f32>,
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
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
    base_class: LinkerClass,
    origin: LinkerOrigin,
}

/// Identifies 1D coiled-coil heptad repeat (`a-b-c-d-e-f-g`) core positions using the
/// Delorenzi & Speed (2002) `MARCOIL` 64-state windowless MRF-HMM (`CoCoNat`-trained `w_ad = 1.35`
/// emissions plus pairwise `d in {1, 3, 4}` heptad correlation factors) and unified posterior
/// `a`/`d` marginal classification (`post_a[t] + post_d[t] >= 0.50 * post_cc[t]` within validated
/// segments, `INV-CC-MARCOIL-PARITY-4`), marking `a` and `d` core positions in `mask` as `true` so
/// oligomerization interfaces are protected from `SAP-8Å` warnings and `PROSS`/`SERp` mutations
/// without false-masking globular amphipathic $\alpha$-helices (`RM-116`).
pub fn mark_coiled_coil_heptad_core_mask(residues: &[Residue], mask: &mut [bool]) {
    super::super::coiled_coil_hmm::mark_coiled_coil_heptad_core_mask_hmm(residues, mask);
}

/// Canonical engineered synthetic inter-domain linker sequence motifs paired with their
/// [`LinkerClass`] (`GGGGS`, `EAAAK`, `GSAGSA`, `PAPAP`, and Whitlow 18-aa `KESGSVSSEQLAQFRSLD`).
pub const CORE_SYNTHETIC_LINKER_MOTIFS: [(LinkerClass, &[Residue]); 5] = [
    (
        LinkerClass::FlexibleGs,
        &[Residue::G, Residue::G, Residue::G, Residue::G, Residue::S],
    ),
    (
        LinkerClass::RigidHelicalEaaak,
        &[Residue::E, Residue::A, Residue::A, Residue::A, Residue::K],
    ),
    (
        LinkerClass::FlexibleGs,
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
        LinkerClass::RigidProlinePapap,
        &[Residue::P, Residue::A, Residue::P, Residue::A, Residue::P],
    ),
    (
        LinkerClass::FlexibleGs,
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
fn classify_synthetic_linker_subsequence(slice: &[Residue]) -> Option<LinkerClass> {
    for (cls, motif) in CORE_SYNTHETIC_LINKER_MOTIFS {
        if slice.len() >= motif.len() && slice.windows(motif.len()).any(|w| w == motif) {
            return Some(cls);
        }
    }
    None
}

/// Returns `true` iff `slice` contains any canonical engineered synthetic linker motif from
/// [`CORE_SYNTHETIC_LINKER_MOTIFS`].
#[inline]
#[must_use]
pub fn contains_core_synthetic_linker_motif(slice: &[Residue]) -> bool {
    classify_synthetic_linker_subsequence(slice).is_some()
}

/// Canonical Duckert et al. (2004) secretory Furin/PCSK cleavage site detector (`R-x-[RK]-R-{P}`
/// with `P1' != Pro` evaluated in the full `residues` frame at `start_0 + i + 4`) strictly under
/// [`ConstructCompartmentIntent::Secreted`].
///
/// Scans `0..slice_len.saturating_sub(3)` and resolves `P1'` from `residues.get(start_0 + i + 4)`
/// so junction-terminal `R-x-[RK]-R` sites whose `P1'` is the first residue of the downstream
/// domain are detected while C-terminal truncation (`None`) and `P1' == Pro` remain excluded.
#[must_use]
pub fn detect_secreted_furin_liability(
    residues: &[Residue],
    start_0: usize,
    end_0_excl: usize,
    intent: ConstructCompartmentIntent,
) -> Option<String> {
    if intent != ConstructCompartmentIntent::Secreted {
        return None;
    }
    let slice = residues.get(start_0..end_0_excl)?;
    for i in 0..slice.len().saturating_sub(3) {
        if slice[i] == Residue::R
            && matches!(slice[i + 2], Residue::K | Residue::R)
            && slice[i + 3] == Residue::R
            && residues
                .get(start_0 + i + 4)
                .is_some_and(|&p1_prime| p1_prime != Residue::P)
        {
            return Some("Furin/PCSK endoprotease cleavage site (R-x-[RK]-R-{P})".to_owned());
        }
    }
    None
}

/// Physical trans-peptide virtual $C_\alpha\text{–}C_\alpha$ step length (`3.80 Å`, Engh & Huber
/// 1991; Zhou 2001). An $L$-residue linker spanning flanking domain anchors `start_0 - 1` and
/// `end_0_excl` crosses exactly `L + 1` peptide bonds (`L_c = 3.80 * (L + 1)`).
pub const TRANS_PEPTIDE_CA_STEP_A: f32 = 3.80;

/// Zhou (2001) Worm-Like Chain (WLC) fractional extension threshold (`d / L_c >= 0.75`) above
/// which an engineered flexible inter-domain linker enters the nonlinear entropic stretching
/// regime (Zhou, H.-X. 2001, *Biochemistry* 40(50):15069–15073).
pub const ZHOU_WLC_FRACTIONAL_EXTENSION_THRESHOLD: f32 = 0.75;

#[inline]
fn resolve_anchor_pair_distance_a(anchor_ca_pair: Option<([f32; 3], [f32; 3])>) -> Option<f32> {
    anchor_ca_pair.and_then(|(ca_a, ca_b)| {
        let dx = ca_b[0] - ca_a[0];
        let dy = ca_b[1] - ca_a[1];
        let dz = ca_b[2] - ca_a[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        dist.is_finite().then_some(dist)
    })
}

/// Builds an [`InterDomainLinkerAuditDto`] for an engineered synthetic inter-domain linker at
/// `span` within `residues`, computing 2dp-rounded anchor $C_\alpha\text{–}C_\alpha$ distance,
/// Zhou (2001) Worm-Like Chain fractional-extension strain (`dist / L_c >= 0.75`, where
/// `L_c = 3.80 * (L + 1)`), and secreted Furin liability (`R-x-[RK]-R-{P}`). Returns `None` if
/// `span` exceeds `residues.len()`.
#[must_use]
pub fn build_engineered_linker_audit_dto(
    residues: &[Residue],
    span: ConstructSpan1,
    linker_class: LinkerClass,
    intent: ConstructCompartmentIntent,
    anchor_ca_pair: Option<([f32; 3], [f32; 3])>,
) -> Option<InterDomainLinkerAuditDto> {
    let start_0 = usize::from(span.start_1based() - 1);
    let end_0_excl = usize::from(span.end_1based());
    let slice = residues.get(start_0..end_0_excl)?;
    let sequence: String = slice.iter().map(|r| r.to_char()).collect();
    let raw_dist_a = resolve_anchor_pair_distance_a(anchor_ca_pair);
    let contour_len_a = TRANS_PEPTIDE_CA_STEP_A * ((slice.len() + 1) as f32);
    let wlc_strain_threshold_a = ZHOU_WLC_FRACTIONAL_EXTENSION_THRESHOLD * contour_len_a;
    Some(InterDomainLinkerAuditDto {
        span,
        sequence,
        linker_class,
        protease_liability: detect_secreted_furin_liability(residues, start_0, end_0_excl, intent),
        end_to_end_distance_a: raw_dist_a.map(round_2dp),
        is_geometrically_strained: raw_dist_a.is_some_and(|dist| dist >= wlc_strain_threshold_a),
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Linker 1-based span coordinates fit in u16 (bounded by MAX_SEQ_LEN)"
)]
fn build_linker_audit_entry_resolved_anchors(
    residues: &[Residue],
    spec: LinkerSliceSpec,
    intent: ConstructCompartmentIntent,
    anchor_ca_pair: Option<([f32; 3], [f32; 3])>,
) -> Option<InterDomainLinkerAuditDto> {
    let slice = residues.get(spec.start_0..spec.end_0_excl)?;
    let comp = AaComposition::from_residues(slice);
    let linker_class = if spec.base_class != LinkerClass::NaturalInterdomain {
        spec.base_class
    } else if slice.len() >= 8 && comp.gravy() > 0.50 {
        LinkerClass::HydrophobicCollapseRisk
    } else {
        spec.base_class
    };
    let span = ConstructSpan1::from_raw_1based((spec.start_0 + 1) as u16, spec.end_0_excl as u16)?;
    match spec.origin {
        // Native folded 3D inter-domain linkers cannot physically exceed peptide contour length
        // and are exempt from engineered-linker geometric strain and protease liability warnings.
        LinkerOrigin::NaturalInterdomain => Some(InterDomainLinkerAuditDto {
            span,
            sequence: slice.iter().map(|r| r.to_char()).collect(),
            linker_class,
            protease_liability: None,
            end_to_end_distance_a: resolve_anchor_pair_distance_a(anchor_ca_pair).map(round_2dp),
            is_geometrically_strained: false,
        }),
        LinkerOrigin::EngineeredSynthetic => {
            build_engineered_linker_audit_dto(residues, span, linker_class, intent, anchor_ca_pair)
        }
    }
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

fn scan_annotated_domain_gap_linkers<F>(
    residues: &[Residue],
    n: usize,
    domain_spans: &[ConstructSpan1],
    intent: ConstructCompartmentIntent,
    lookup_anchors: &F,
    results: &mut Vec<InterDomainLinkerAuditDto>,
) where
    F: Fn(usize, usize) -> Option<([f32; 3], [f32; 3])>,
{
    if domain_spans.len() < 2 {
        return;
    }
    let mut sorted_spans = domain_spans.to_vec();
    sorted_spans.sort_unstable();
    for pair in sorted_spans.windows(2) {
        let prev_end_1 = usize::from(pair[0].end_1based());
        let next_start_1 = usize::from(pair[1].start_1based());
        if next_start_1 <= prev_end_1 + 1 {
            continue;
        }
        let gap_start_0 = prev_end_1.min(n);
        let gap_end_0 = next_start_1.saturating_sub(1).min(n);
        let gap_len = gap_end_0.saturating_sub(gap_start_0);
        if !(4..=60).contains(&gap_len) {
            continue;
        }
        let (base_class, origin) =
            classify_synthetic_linker_subsequence(&residues[gap_start_0..gap_end_0]).map_or(
                (
                    LinkerClass::NaturalInterdomain,
                    LinkerOrigin::NaturalInterdomain,
                ),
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

fn scan_synthetic_motif_linkers<F>(
    residues: &[Residue],
    n: usize,
    has_multi_domain: bool,
    intent: ConstructCompartmentIntent,
    lookup_anchors: &F,
    results: &mut Vec<InterDomainLinkerAuditDto>,
) where
    F: Fn(usize, usize) -> Option<([f32; 3], [f32; 3])>,
{
    let mut idx = 4usize;
    while idx + 5 <= n.saturating_sub(4) {
        let mut matched: Option<(LinkerClass, &[Residue], usize)> = None;
        for (cls, motif) in CORE_SYNTHETIC_LINKER_MOTIFS {
            if residues[idx..].starts_with(motif) {
                let mut end_idx = idx + motif.len();
                while end_idx + motif.len() <= n && residues[end_idx..].starts_with(motif) {
                    end_idx += motif.len();
                }
                matched = Some((cls, motif, end_idx));
                break;
            }
        }
        if let Some((cls, motif, mut end_idx)) = matched {
            while end_idx < n.saturating_sub(4)
                && matches!(
                    residues[end_idx],
                    Residue::R | Residue::K | Residue::G | Residue::S
                )
                && end_idx.saturating_sub(idx) < 35
            {
                end_idx += 1;
            }
            // INV-P2-6-LINKER-DOMAIN-GUARD: when no >= 2 domain architecture is annotated,
            // reject terminal-flush or pure synthetic repeat constructs (e.g., `M(GGGGS)x20`)
            // by requiring >= 4 non-repeat flanking residues on BOTH termini, linker length <= 60,
            // and < 70% total repeat coverage.
            let span_len = end_idx.saturating_sub(idx);
            let valid_unannotated_flanks = has_multi_domain
                || (end_idx <= n.saturating_sub(4)
                    && span_len <= 60
                    && span_len.saturating_mul(10) < n.saturating_mul(7)
                    && !residues[..idx].windows(motif.len()).any(|w| w == motif)
                    && !residues[end_idx..].windows(motif.len()).any(|w| w == motif));
            let start_1 = u16::try_from(idx + 1).unwrap_or(u16::MAX);
            let end_1 = u16::try_from(end_idx).unwrap_or(u16::MAX);
            if valid_unannotated_flanks
                && let Some(cand_span) = ConstructSpan1::from_raw_1based(start_1, end_1)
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
    scan_annotated_domain_gap_linkers(
        residues,
        n,
        domain_spans,
        intent,
        &lookup_anchors,
        &mut results,
    );
    scan_synthetic_motif_linkers(
        residues,
        n,
        domain_spans.len() >= 2,
        intent,
        &lookup_anchors,
        &mut results,
    );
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

    #[test]
    fn linker_class_serde_display_and_niche_parity() {
        let cases = [
            (LinkerClass::FlexibleGs, "flexible_gs"),
            (LinkerClass::RigidHelicalEaaak, "rigid_helical_eaaak"),
            (LinkerClass::RigidProlinePapap, "rigid_proline_papap"),
            (
                LinkerClass::HydrophobicCollapseRisk,
                "hydrophobic_collapse_risk",
            ),
            (LinkerClass::NaturalInterdomain, "natural_interdomain"),
        ];
        assert_eq!(core::mem::size_of::<LinkerClass>(), 1);
        assert_eq!(core::mem::size_of::<Option<LinkerClass>>(), 1);
        for (variant, expected_wire) in cases {
            assert_eq!(variant.as_str(), expected_wire);
            assert_eq!(variant.to_string(), expected_wire);
            assert_eq!(variant.as_ref(), expected_wire);
            let encoded = serde_json::to_string(&variant).expect("serialize LinkerClass");
            assert_eq!(encoded, format!("\"{expected_wire}\""));
            let decoded: LinkerClass =
                serde_json::from_str(&encoded).expect("deserialize LinkerClass");
            assert_eq!(decoded, variant);
        }
        assert!(
            serde_json::from_str::<LinkerClass>("\"unknown_class\"").is_err(),
            "closed LinkerClass enum must reject unknown wire tokens"
        );
    }

    #[test]
    fn rw17_papap_rigid_proline_takes_precedence_over_gravy_hydrophobic_collapse() {
        // OMPA_ECOLI natural Pro-Ala hinge `AAPVVAPAPAPAPEV` has GRAVY > 0.50 AND length >= 8,
        // yet carries the canonical `PAPAP` rigid proline motif (`INV-PR3-RW17-LINKER-PRECEDENCE-4`).
        let seq: Vec<Residue> = b"MKKTAAAPVVAPAPAPAPEVKGTQ"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("valid aa"))
            .collect();
        let audited =
            audit_inter_domain_linkers(&seq, &[], None, ConstructCompartmentIntent::Cytosolic);
        assert_eq!(audited.len(), 1);
        assert_eq!(audited[0].linker_class, LinkerClass::RigidProlinePapap);

        // Natural hydrophobic inter-domain linker lacking any synthetic/rigid motif still
        // classifies as HydrophobicCollapseRisk when len >= 8 and GRAVY > 0.50.
        let natural_hydro: Vec<Residue> = b"MKKTAAAAAAAAAILVAFILVAFKKTAAAAAAAAA"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("valid aa"))
            .collect();
        let d1 = ConstructSpan1::from_raw_1based(1, 12).expect("d1");
        let d2 = ConstructSpan1::from_raw_1based(25, 35).expect("d2");
        let audited_nat = audit_inter_domain_linkers(
            &natural_hydro,
            &[d1, d2],
            None,
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(audited_nat.len(), 1);
        assert_eq!(
            audited_nat[0].linker_class,
            LinkerClass::HydrophobicCollapseRisk
        );
    }
}
