//! Deterministic Terminal Affinity-Tag & Protease Cassette Scanner (`pvault_core::biophysics::cassette`).
//!
//! Separates the three distinct coordinate spans of an engineered recombinant construct:
//! 1. **Expressed Construct (`1..=expressed_len`)**: Full translated polypeptide.
//! 2. **Physical Mature Polypeptide (`mature_span`)**: Actual chain in
//!    solution after enzymatic cleavage (`protease_site.is_some()`), retaining uncleaved affinity
//!    tags (`mature == expressed` when `protease_site.is_none()`) and C-terminal protease `P6..P1`
//!    recognition scars (`-ENLYFQ`, `-LEVLFQ`, `-LVPR`, `-LPXT`).
//! 3. **Biological Target Core (`target_core_span`)**: Tag- and
//!    cassette-free target insert used for soluble-core cropping, boundary-cap checks, and
//!    target-domain chemical/linker/motif liability gating.

use super::developability::MIN_MATURE_CORE_LEN;
use crate::types::Residue;

/// Maximum terminal window (in residues from N- or C-terminus) inspected for tandem affinity/protease cassettes.
pub const TERMINAL_CASSETTE_SCAN_WINDOW: usize = 64;

/// Maximum leading post-cleavage residue window inspected for an immediately downstream canonical
/// protease cleavage site during iterative N-terminal cleavage peeling (`INV-W1A-ITERATIVE-N-PEEL-3`).
pub const MAX_N_CLEAVAGE_PEEL_WINDOW: usize = 24;

/// Maximum bounded peel iterations (`INV-W1A-ITERATIVE-N-PEEL-3`).
const MAX_N_CLEAVAGE_PEEL_ITERS: usize = 4;

/// Maximum vector polylinker length tolerated between adjacent recognized terminal cassette elements.
const MAX_INTRA_CASSETTE_POLYLINKER: usize = 12;

/// Maximum `{G, S}` flexible spacer length trimmed at the cassette-to-target-domain junction.
const MAX_JUNCTION_GS_LINKER: usize = 6;

const STREP_II_MOTIF: [Residue; 8] = [
    Residue::W,
    Residue::S,
    Residue::H,
    Residue::P,
    Residue::Q,
    Residue::F,
    Residue::E,
    Residue::K,
];
const THREE_X_FLAG_MOTIF: [Residue; 22] = [
    Residue::D,
    Residue::Y,
    Residue::K,
    Residue::D,
    Residue::H,
    Residue::D,
    Residue::G,
    Residue::D,
    Residue::Y,
    Residue::K,
    Residue::D,
    Residue::H,
    Residue::D,
    Residue::I,
    Residue::D,
    Residue::Y,
    Residue::K,
    Residue::D,
    Residue::D,
    Residue::D,
    Residue::D,
    Residue::K,
];
const FLAG_TAG_MOTIF: [Residue; 8] = [
    Residue::D,
    Residue::Y,
    Residue::K,
    Residue::D,
    Residue::D,
    Residue::D,
    Residue::D,
    Residue::K,
];
const MYC_TAG_MOTIF: [Residue; 10] = [
    Residue::E,
    Residue::Q,
    Residue::K,
    Residue::L,
    Residue::I,
    Residue::S,
    Residue::E,
    Residue::E,
    Residue::D,
    Residue::L,
];
const HA_TAG_MOTIF: [Residue; 9] = [
    Residue::Y,
    Residue::P,
    Residue::Y,
    Residue::D,
    Residue::V,
    Residue::P,
    Residue::D,
    Residue::Y,
    Residue::A,
];
const AVITAG_MOTIF: [Residue; 15] = [
    Residue::G,
    Residue::L,
    Residue::N,
    Residue::D,
    Residue::I,
    Residue::F,
    Residue::E,
    Residue::A,
    Residue::Q,
    Residue::K,
    Residue::I,
    Residue::E,
    Residue::W,
    Residue::H,
    Residue::E,
];
const SPYTAG003_MOTIF: [Residue; 16] = [
    Residue::R,
    Residue::G,
    Residue::V,
    Residue::P,
    Residue::H,
    Residue::I,
    Residue::V,
    Residue::M,
    Residue::V,
    Residue::D,
    Residue::A,
    Residue::Y,
    Residue::K,
    Residue::R,
    Residue::Y,
    Residue::K,
];
const SPYTAG002_MOTIF: [Residue; 14] = [
    Residue::V,
    Residue::P,
    Residue::T,
    Residue::I,
    Residue::V,
    Residue::M,
    Residue::V,
    Residue::D,
    Residue::A,
    Residue::Y,
    Residue::K,
    Residue::R,
    Residue::Y,
    Residue::K,
];
const SPYTAG001_MOTIF: [Residue; 13] = [
    Residue::A,
    Residue::H,
    Residue::I,
    Residue::V,
    Residue::M,
    Residue::V,
    Residue::D,
    Residue::A,
    Residue::Y,
    Residue::K,
    Residue::P,
    Residue::T,
    Residue::K,
];
const C_TAG_MOTIF: [Residue; 4] = [Residue::E, Residue::P, Residue::E, Residue::A];

const TEV_CORE: [Residue; 6] = [
    Residue::E,
    Residue::N,
    Residue::L,
    Residue::Y,
    Residue::F,
    Residue::Q,
];
const HRV3C_FULL: [Residue; 8] = [
    Residue::L,
    Residue::E,
    Residue::V,
    Residue::L,
    Residue::F,
    Residue::Q,
    Residue::G,
    Residue::P,
];
const THROMBIN_FULL: [Residue; 6] = [
    Residue::L,
    Residue::V,
    Residue::P,
    Residue::R,
    Residue::G,
    Residue::S,
];
const ENTEROKINASE_CORE: [Residue; 5] =
    [Residue::D, Residue::D, Residue::D, Residue::D, Residue::K];
const WELQUT_CORE: [Residue; 4] = [Residue::W, Residue::E, Residue::L, Residue::Q];

const LONG_UNAMBIGUOUS_TAG_MOTIFS: [(&str, &[Residue]); 8] = [
    ("3xFLAG", &THREE_X_FLAG_MOTIF),
    ("FLAG", &FLAG_TAG_MOTIF),
    ("Myc", &MYC_TAG_MOTIF),
    ("HA", &HA_TAG_MOTIF),
    ("AviTag", &AVITAG_MOTIF),
    ("SpyTag", &SPYTAG003_MOTIF),
    ("SpyTag", &SPYTAG002_MOTIF),
    ("SpyTag", &SPYTAG001_MOTIF),
];

/// Closed 2-variant policy controlling extreme C-terminal 4-aa `CaptureSelect` `C-tag` (`EPEA`)
/// detection (`INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExtremeCTagPolicy {
    /// Detect extreme C-terminal `EPEA` as `"C-term C-tag"` (default for engineered constructs).
    #[default]
    Detect = 1,
    /// Suppress extreme C-terminal `EPEA` on verbatim full-length wild-type vault proteins or
    /// homolog-conserved native C-termini (e.g., human $\alpha$-synuclein `P37840` WT and
    /// single-point mutants such as `A53T`, whose native C-terminus ends in `EPEA`,
    /// `INV-W1A-CONSERVED-CTAG-4`).
    SuppressExactWildType = 2,
}

const _: () = assert!(core::mem::size_of::<ExtremeCTagPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExtremeCTagPolicy>>() == 1);

/// Site-specific protease recognition and scissile cleavage descriptor (`0`-based slice offsets).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProteaseCutHit {
    /// Canonical display name (e.g. `"TEV (ENLYFQ↓X)"`, `"HRV-3C (LEVLFQ↓GP)"`).
    pub label: &'static str,
    /// `0`-based inclusive start index of the recognition motif in full `residues`.
    pub motif_start: usize,
    /// `0`-based scissile bond index (`residues[..scissile_cut]` precedes the cut; `residues[scissile_cut..]` follows it).
    pub scissile_cut: usize,
    /// `0`-based end index of the recognition motif including intrinsic `P1'`/`P2'` scar residues (`GP` for 3C, `GS` for Thrombin, `G`/`S` for TEV).
    pub motif_recognition_end: usize,
}

/// Deterministic N- and C-terminal engineering cassette scan result.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TerminalCassetteScan {
    /// Detected affinity/epitope tags in N-to-C order (`"N-term ..."`, `"C-term ..."`).
    pub detected_tags: Vec<String>,
    /// Innermost N-terminal site-specific protease cleavage hit, if any.
    pub n_protease: Option<ProteaseCutHit>,
    /// Innermost C-terminal site-specific protease cleavage hit, if any.
    pub c_protease: Option<ProteaseCutHit>,
    /// `0`-based start of the biological target core (`0` when no synthetic N-cassette is present).
    pub n_synthetic_end: usize,
    /// `0`-based exclusive end of the biological target core (`residues.len()` when no synthetic C-cassette is present).
    pub c_synthetic_start: usize,
}

#[derive(Copy, Clone)]
struct CandidateTagSpan {
    label: &'static str,
    start: usize,
    end: usize,
    is_poly_his: bool,
}

#[inline]
fn matches_prefix(slice: &[Residue], pattern: &[Residue]) -> bool {
    slice.len() >= pattern.len() && &slice[..pattern.len()] == pattern
}

#[inline]
fn overlaps_any(spans: &[CandidateTagSpan], start: usize, end: usize) -> bool {
    spans.iter().any(|s| start < s.end && end > s.start)
}

fn collect_strep_tag_candidates(
    win: &[Residue],
    win_start: usize,
    cands: &mut Vec<CandidateTagSpan>,
) {
    // 1. Twin-Strep: WSHPQFEK + 8..=16 {G,S,A} spacer + WSHPQFEK (with optional leading SA)
    let mut i = 0usize;
    while i + STREP_II_MOTIF.len() * 2 + 8 <= win.len() {
        if matches_prefix(&win[i..], &STREP_II_MOTIF) {
            let first_end = i + STREP_II_MOTIF.len();
            let mut matched_twin = None;
            let max_sp = 16.min(win.len().saturating_sub(first_end + STREP_II_MOTIF.len()));
            for sp_len in 8..=max_sp {
                let spacer = &win[first_end..(first_end + sp_len)];
                if spacer
                    .iter()
                    .all(|&r| matches!(r, Residue::G | Residue::S | Residue::A))
                    && matches_prefix(&win[(first_end + sp_len)..], &STREP_II_MOTIF)
                {
                    matched_twin = Some(first_end + sp_len + STREP_II_MOTIF.len());
                    break;
                }
            }
            if let Some(twin_end_rel) = matched_twin {
                let tag_start_rel =
                    if i >= 2 && win[i - 2] == Residue::S && win[i - 1] == Residue::A {
                        i - 2
                    } else {
                        i
                    };
                cands.push(CandidateTagSpan {
                    label: "Twin-Strep",
                    start: win_start + tag_start_rel,
                    end: win_start + twin_end_rel,
                    is_poly_his: false,
                });
                i = twin_end_rel;
                continue;
            }
        }
        i += 1;
    }

    // 2. Single Strep-tag II (skipping Twin-Strep spans)
    for pos in 0..win.len() {
        if matches_prefix(&win[pos..], &STREP_II_MOTIF) {
            let tag_start_rel =
                if pos >= 2 && win[pos - 2] == Residue::S && win[pos - 1] == Residue::A {
                    pos - 2
                } else {
                    pos
                };
            let abs_s = win_start + tag_start_rel;
            let abs_e = win_start + pos + STREP_II_MOTIF.len();
            if !overlaps_any(cands, abs_s, abs_e) {
                cands.push(CandidateTagSpan {
                    label: "Strep-tag II",
                    start: abs_s,
                    end: abs_e,
                    is_poly_his: false,
                });
            }
        }
    }
}

fn collect_window_tag_candidates(
    residues: &[Residue],
    win_start: usize,
    win_end: usize,
    allow_extreme_c_tag: bool,
) -> Vec<CandidateTagSpan> {
    let mut cands: Vec<CandidateTagSpan> = Vec::new();
    let win = &residues[win_start..win_end];
    collect_strep_tag_candidates(win, win_start, &mut cands);

    // 3. Long unambiguous tags (3xFLAG before FLAG, Myc, HA, AviTag, SpyTag003/002/001)
    for (label, pat) in LONG_UNAMBIGUOUS_TAG_MOTIFS {
        for pos in 0..win.len() {
            if matches_prefix(&win[pos..], pat) {
                let abs_s = win_start + pos;
                let abs_e = abs_s + pat.len();
                if !overlaps_any(&cands, abs_s, abs_e) {
                    cands.push(CandidateTagSpan {
                        label,
                        start: abs_s,
                        end: abs_e,
                        is_poly_his: false,
                    });
                }
            }
        }
    }

    // 4. Maximal poly-His runs (6..=10 consecutive H)
    let mut h_idx = 0usize;
    while h_idx < win.len() {
        if win[h_idx] == Residue::H {
            let run_start = h_idx;
            while h_idx < win.len() && win[h_idx] == Residue::H {
                h_idx += 1;
            }
            let run_len = h_idx - run_start;
            if (6..=10).contains(&run_len) {
                let abs_s = win_start + run_start;
                let abs_e = win_start + h_idx;
                if !overlaps_any(&cands, abs_s, abs_e) {
                    cands.push(CandidateTagSpan {
                        label: "His-tag",
                        start: abs_s,
                        end: abs_e,
                        is_poly_his: true,
                    });
                }
            }
        } else {
            h_idx += 1;
        }
    }

    // 5. CaptureSelect C-tag (EPEA) strictly at extreme C-terminus
    if allow_extreme_c_tag
        && win_end == residues.len()
        && residues.len() >= C_TAG_MOTIF.len()
        && residues[(residues.len() - C_TAG_MOTIF.len())..] == C_TAG_MOTIF
    {
        let abs_s = residues.len() - C_TAG_MOTIF.len();
        let abs_e = residues.len();
        if !overlaps_any(&cands, abs_s, abs_e) {
            cands.push(CandidateTagSpan {
                label: "C-tag",
                start: abs_s,
                end: abs_e,
                is_poly_his: false,
            });
        }
    }

    cands
}

fn filter_anchored_n_tags(
    mut cands: Vec<CandidateTagSpan>,
    anchor_base: usize,
) -> Vec<CandidateTagSpan> {
    cands.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| b.end.cmp(&a.end)));
    let mut accepted: Vec<CandidateTagSpan> = Vec::new();
    let mut frontier = 0usize;
    for cand in cands {
        if accepted.iter().any(|a| cand.start < a.end) {
            continue;
        }
        let max_lead = if cand.is_poly_his { 6 } else { 12 };
        let anchored_at_zero = cand.start <= max_lead;
        let anchored_after_sp =
            anchor_base > 0 && cand.start >= anchor_base && cand.start <= anchor_base + max_lead;
        let chained_after_prev =
            !accepted.is_empty() && cand.start <= frontier + MAX_INTRA_CASSETTE_POLYLINKER;
        if anchored_at_zero || anchored_after_sp || chained_after_prev {
            frontier = frontier.max(cand.end);
            accepted.push(cand);
        }
    }
    accepted
}

fn filter_anchored_c_tags(
    mut cands: Vec<CandidateTagSpan>,
    seq_len: usize,
) -> Vec<CandidateTagSpan> {
    cands.sort_by(|a, b| b.end.cmp(&a.end).then_with(|| a.start.cmp(&b.start)));
    let mut accepted_rev: Vec<CandidateTagSpan> = Vec::new();
    let mut frontier = seq_len;
    for cand in cands {
        if accepted_rev.iter().any(|a| cand.end > a.start) {
            continue;
        }
        let max_trail = if cand.is_poly_his { 4 } else { 6 };
        let anchored_at_cterm = seq_len.saturating_sub(cand.end) <= max_trail;
        let chained_before_next = !accepted_rev.is_empty()
            && cand.end <= frontier
            && (frontier - cand.end) <= MAX_INTRA_CASSETTE_POLYLINKER;
        if anchored_at_cterm || chained_before_next {
            frontier = frontier.min(cand.start);
            accepted_rev.push(cand);
        }
    }
    accepted_rev.reverse();
    accepted_rev
}

#[inline]
fn is_flag_embedded_enterokinase(residues: &[Residue], pos: usize) -> bool {
    pos >= 3 && residues[(pos - 3)..pos] == [Residue::D, Residue::Y, Residue::K]
}

/// Combines an outer and inner N-terminal protease cleavage label into a zero-allocation static
/// chain description when iterative N-terminal cleavage peeling advances past a double-cleavage
/// cassette such as `His6-SUMO-TEV-GFP` (`INV-W1A-ITERATIVE-N-PEEL-3`).
#[inline]
#[must_use]
pub fn chained_n_protease_label(outer: &'static str, inner: &'static str) -> &'static str {
    if outer == inner {
        return inner;
    }
    match (outer, inner) {
        ("Ulp1 (SUMO GG↓X)", "TEV (ENLYFQ↓X)") => "Ulp1 (SUMO GG↓X) -> TEV (ENLYFQ↓X)",
        ("Ulp1 (SUMO GG↓X)", "HRV-3C (LEVLFQ↓GP)") => "Ulp1 (SUMO GG↓X) -> HRV-3C (LEVLFQ↓GP)",
        ("Ulp1 (SUMO GG↓X)", "Thrombin (LVPR↓GS)") => "Ulp1 (SUMO GG↓X) -> Thrombin (LVPR↓GS)",
        ("Ulp1 (SUMO GG↓X)", "Factor Xa (IEGR↓X)") => "Ulp1 (SUMO GG↓X) -> Factor Xa (IEGR↓X)",
        ("Ulp1 (SUMO GG↓X)", "Enterokinase (DDDDK↓X)") => {
            "Ulp1 (SUMO GG↓X) -> Enterokinase (DDDDK↓X)"
        }
        ("Ulp1 (SUMO GG↓X)", "WELQut (WELQ↓X)") => "Ulp1 (SUMO GG↓X) -> WELQut (WELQ↓X)",
        ("Thrombin (LVPR↓GS)", "TEV (ENLYFQ↓X)") => "Thrombin (LVPR↓GS) -> TEV (ENLYFQ↓X)",
        ("Thrombin (LVPR↓GS)", "HRV-3C (LEVLFQ↓GP)") => {
            "Thrombin (LVPR↓GS) -> HRV-3C (LEVLFQ↓GP)"
        }
        ("TEV (ENLYFQ↓X)", "HRV-3C (LEVLFQ↓GP)") => "TEV (ENLYFQ↓X) -> HRV-3C (LEVLFQ↓GP)",
        ("HRV-3C (LEVLFQ↓GP)", "TEV (ENLYFQ↓X)") => "HRV-3C (LEVLFQ↓GP) -> TEV (ENLYFQ↓X)",
        ("Factor Xa (IEGR↓X)", "TEV (ENLYFQ↓X)") => "Factor Xa (IEGR↓X) -> TEV (ENLYFQ↓X)",
        ("Enterokinase (DDDDK↓X)", "TEV (ENLYFQ↓X)") => {
            "Enterokinase (DDDDK↓X) -> TEV (ENLYFQ↓X)"
        }
        _ => inner,
    }
}

/// Iteratively peels immediately downstream canonical site-specific N-terminal proteases
/// (`TEV`, `HRV-3C`, `Thrombin`, `Factor Xa`, `Enterokinase`, `WELQut`) within the leading
/// [`MAX_N_CLEAVAGE_PEEL_WINDOW`] (`24 aa`) post-cleavage remainder (`INV-W1A-ITERATIVE-N-PEEL-3`).
///
/// Advances strictly while at least [`MIN_MATURE_CORE_LEN`] (`30 aa`) of cargo remains before
/// `max_end0`, guarding short 4-aa motifs (`Factor Xa`, `WELQut`) to `<= 12 aa` `{G,S,A,T,P}`
/// linker spacers so native cargo N-termini never falsely peel.
#[must_use]
pub fn peel_chained_n_terminal_protease(
    residues: &[Residue],
    initial: ProteaseCutHit,
    max_end0: usize,
) -> ProteaseCutHit {
    let effective_max = max_end0.min(residues.len());
    let mut cur = initial;
    for _ in 0..MAX_N_CLEAVAGE_PEEL_ITERS {
        let win_start = cur.motif_recognition_end;
        if win_start >= effective_max {
            break;
        }
        let win_end = win_start
            .saturating_add(MAX_N_CLEAVAGE_PEEL_WINDOW)
            .min(effective_max);
        let mut next_hit: Option<ProteaseCutHit> = None;
        for pos in win_start..win_end {
            let Some(cand) = match_site_specific_protease_at(residues, pos) else {
                continue;
            };
            if cand.motif_recognition_end > effective_max
                || effective_max.saturating_sub(cand.motif_recognition_end) < MIN_MATURE_CORE_LEN
                || residues.len().saturating_sub(cand.scissile_cut) < MIN_MATURE_CORE_LEN
            {
                continue;
            }
            let motif_len = cand.motif_recognition_end.saturating_sub(cand.motif_start);
            if motif_len <= 4 {
                let spacer = &residues[win_start..pos];
                let spacer_is_linker = spacer.len() <= MAX_INTRA_CASSETTE_POLYLINKER
                    && spacer.iter().all(|&r| {
                        matches!(
                            r,
                            Residue::G | Residue::S | Residue::A | Residue::T | Residue::P
                        )
                    });
                if !spacer_is_linker {
                    continue;
                }
            }
            next_hit = Some(cand);
            break;
        }
        let Some(inner) = next_hit else {
            break;
        };
        cur = ProteaseCutHit {
            label: chained_n_protease_label(cur.label, inner.label),
            motif_start: inner.motif_start,
            scissile_cut: inner.scissile_cut,
            motif_recognition_end: inner.motif_recognition_end,
        };
    }
    cur
}

/// Matches canonical site-specific recombinant N-terminal cleavage proteases (`TEV`, `HRV-3C`,
/// `Thrombin`, `Factor Xa`, `Enterokinase`, `WELQut`) at `0`-based index `pos` in `residues`,
/// returning `Some(ProteaseCutHit)` when the recognition motif and `P1'` rule hold.
#[inline]
#[must_use]
pub fn match_site_specific_protease_at(residues: &[Residue], pos: usize) -> Option<ProteaseCutHit> {
    match_protease_at(residues, pos, false)
}

/// Matches all 7 non-Ulp1 canonical fusion-junction proteases (`TEV`, `HRV-3C`, `Thrombin`,
/// `Factor Xa`, `Enterokinase`, `WELQut`, and `Sortase A`) at `0`-based index `pos` in `residues`.
#[inline]
#[must_use]
pub(crate) fn match_fusion_protease_at(residues: &[Residue], pos: usize) -> Option<ProteaseCutHit> {
    match_protease_at(residues, pos, false).or_else(|| match_sortase_at(residues, pos))
}

#[inline]
fn match_sortase_at(residues: &[Residue], pos: usize) -> Option<ProteaseCutHit> {
    let rem = &residues[pos..];
    if rem.len() >= 5
        && rem[0] == Residue::L
        && rem[1] == Residue::P
        && rem[2] != Residue::P
        && rem[3] == Residue::T
        && rem[4] == Residue::G
    {
        Some(ProteaseCutHit {
            label: "Sortase A (LPXT↓G)",
            motif_start: pos,
            scissile_cut: pos + 4,
            motif_recognition_end: pos + 5,
        })
    } else {
        None
    }
}

fn match_protease_at(
    residues: &[Residue],
    pos: usize,
    allow_sortase: bool,
) -> Option<ProteaseCutHit> {
    let rem = &residues[pos..];
    if matches_prefix(rem, &TEV_CORE)
        && let Some(&p1_prime) = rem.get(6)
        && p1_prime != Residue::P
    {
        let scar_extra = usize::from(matches!(p1_prime, Residue::G | Residue::S));
        return Some(ProteaseCutHit {
            label: "TEV (ENLYFQ↓X)",
            motif_start: pos,
            scissile_cut: pos + 6,
            motif_recognition_end: pos + 6 + scar_extra,
        });
    }
    if matches_prefix(rem, &HRV3C_FULL) {
        return Some(ProteaseCutHit {
            label: "HRV-3C (LEVLFQ↓GP)",
            motif_start: pos,
            scissile_cut: pos + 6,
            motif_recognition_end: pos + 8,
        });
    }
    if matches_prefix(rem, &THROMBIN_FULL) {
        return Some(ProteaseCutHit {
            label: "Thrombin (LVPR↓GS)",
            motif_start: pos,
            scissile_cut: pos + 4,
            motif_recognition_end: pos + 6,
        });
    }
    if rem.len() >= 5
        && rem[0] == Residue::I
        && matches!(rem[1], Residue::E | Residue::D)
        && rem[2] == Residue::G
        && rem[3] == Residue::R
        && rem[4] != Residue::P
    {
        return Some(ProteaseCutHit {
            label: "Factor Xa (IEGR↓X)",
            motif_start: pos,
            scissile_cut: pos + 4,
            motif_recognition_end: pos + 4,
        });
    }
    if matches_prefix(rem, &ENTEROKINASE_CORE)
        && !is_flag_embedded_enterokinase(residues, pos)
        && rem.get(5).is_some_and(|&r| r != Residue::P)
    {
        return Some(ProteaseCutHit {
            label: "Enterokinase (DDDDK↓X)",
            motif_start: pos,
            scissile_cut: pos + 5,
            motif_recognition_end: pos + 5,
        });
    }
    if !allow_sortase
        && matches_prefix(rem, &WELQUT_CORE)
        && rem.get(4).is_some_and(|&r| r != Residue::P)
    {
        return Some(ProteaseCutHit {
            label: "WELQut (WELQ↓X)",
            motif_start: pos,
            scissile_cut: pos + 4,
            motif_recognition_end: pos + 4,
        });
    }
    if allow_sortase && let Some(hit) = match_sortase_at(residues, pos) {
        return Some(hit);
    }
    None
}

fn detect_innermost_n_protease(
    residues: &[Residue],
    scan_end: usize,
    anchor_base: usize,
    n_tags: &[CandidateTagSpan],
) -> Option<ProteaseCutHit> {
    let seq_len = residues.len();
    let mut best: Option<ProteaseCutHit> = None;
    for pos in 0..scan_end {
        let Some(hit) = match_protease_at(residues, pos, false) else {
            continue;
        };
        if hit.motif_recognition_end > scan_end
            || seq_len.saturating_sub(hit.scissile_cut) < MIN_MATURE_CORE_LEN
        {
            continue;
        }
        let preceded_by_tag = n_tags
            .iter()
            .any(|t| t.end <= pos && (pos - t.end) <= MAX_INTRA_CASSETTE_POLYLINKER);
        let motif_len = hit.motif_recognition_end - hit.motif_start;
        let is_short_4_or_5 = motif_len <= 5;
        let allowed = if is_short_4_or_5 {
            let max_lead = if hit.label.starts_with("WELQut") {
                4
            } else {
                6
            };
            let lead_clean = pos <= max_lead
                && residues[..pos]
                    .iter()
                    .all(|&r| matches!(r, Residue::M | Residue::G | Residue::S | Residue::A));
            let sp_anchored =
                anchor_base > 0 && pos >= anchor_base && pos <= anchor_base + max_lead;
            preceded_by_tag || lead_clean || sp_anchored
        } else {
            true
        };
        if allowed {
            best = Some(hit);
        }
    }
    best
}

fn detect_innermost_c_protease(
    residues: &[Residue],
    c_scan_start: usize,
    min_start: usize,
    c_tags: &[CandidateTagSpan],
) -> Option<ProteaseCutHit> {
    let seq_len = residues.len();
    for pos in c_scan_start.max(min_start)..seq_len {
        let Some(hit) = match_protease_at(residues, pos, true) else {
            continue;
        };
        if hit.motif_start < min_start {
            continue;
        }
        let followed_by_tag = c_tags.iter().any(|t| {
            t.start >= hit.scissile_cut
                && t.start <= hit.motif_recognition_end + MAX_INTRA_CASSETTE_POLYLINKER
        });
        let motif_len = hit.motif_recognition_end - hit.motif_start;
        let allowed = if hit.label.starts_with("Sortase") {
            let near_cterm = seq_len.saturating_sub(hit.motif_start) <= 12;
            let in_sortase_zone = seq_len.saturating_sub(hit.motif_start) <= 24;
            in_sortase_zone && (near_cterm || followed_by_tag)
        } else if motif_len <= 5 {
            followed_by_tag
        } else {
            seq_len.saturating_sub(hit.motif_recognition_end) <= 12 || followed_by_tag
        };
        if allowed {
            return Some(hit);
        }
    }
    None
}

struct NTerminalCassetteResolution {
    tags: Vec<CandidateTagSpan>,
    protease: Option<ProteaseCutHit>,
    synthetic_end: usize,
    /// Furthest N-terminal index claimed by detected N-terminal cassette elements even when
    /// `synthetic_end` is clamped to `0` on bare tag-only sequences (`INV-D1-CLI-CASSETTE-8`).
    claimed_end: usize,
}

fn resolve_n_terminal_cassette(
    residues: &[Residue],
    anchor_base: usize,
) -> NTerminalCassetteResolution {
    let seq_len = residues.len();
    let n_scan_end = seq_len.min(TERMINAL_CASSETTE_SCAN_WINDOW);
    let raw_n_cands = collect_window_tag_candidates(residues, 0, n_scan_end, false);
    let mut n_tags = filter_anchored_n_tags(raw_n_cands, anchor_base);
    let mut n_protease = detect_innermost_n_protease(residues, n_scan_end, anchor_base, &n_tags)
        .map(|np| peel_chained_n_terminal_protease(residues, np, seq_len));

    if let Some(np) = n_protease {
        n_tags.retain(|t| t.end <= np.motif_start || t.start >= np.motif_recognition_end);
    }

    let last_n_tag_end = n_tags.last().map_or(0, |t| t.end);
    let mut n_synthetic_end = match n_protease {
        Some(np) if np.motif_recognition_end >= last_n_tag_end => np.motif_recognition_end,
        _ if last_n_tag_end > 0 => {
            let mut cursor = last_n_tag_end;
            while cursor < last_n_tag_end + MAX_JUNCTION_GS_LINKER
                && cursor < seq_len
                && seq_len.saturating_sub(cursor + 1) >= MIN_MATURE_CORE_LEN
                && matches!(residues[cursor], Residue::G | Residue::S)
            {
                cursor += 1;
            }
            cursor
        }
        _ => 0,
    };
    let n_claimed_end = n_synthetic_end;
    if seq_len.saturating_sub(n_synthetic_end) < MIN_MATURE_CORE_LEN {
        n_synthetic_end = 0;
        n_protease = None;
    }
    NTerminalCassetteResolution {
        tags: n_tags,
        protease: n_protease,
        synthetic_end: n_synthetic_end,
        claimed_end: n_claimed_end,
    }
}

fn resolve_c_terminal_cassette(
    residues: &[Residue],
    n_synthetic_end: usize,
    n_claimed_end: usize,
    c_tag_policy: ExtremeCTagPolicy,
) -> (Vec<CandidateTagSpan>, Option<ProteaseCutHit>, usize) {
    let seq_len = residues.len();
    let c_scan_start = seq_len
        .saturating_sub(TERMINAL_CASSETTE_SCAN_WINDOW)
        .max(n_claimed_end);
    let allow_extreme_c_tag = c_tag_policy == ExtremeCTagPolicy::Detect;
    let raw_c_cands =
        collect_window_tag_candidates(residues, c_scan_start, seq_len, allow_extreme_c_tag);
    let mut c_tags = filter_anchored_c_tags(raw_c_cands, seq_len);
    let min_c_start = n_claimed_end.saturating_add(MIN_MATURE_CORE_LEN);
    c_tags.retain(|t| t.start >= min_c_start);
    let mut c_protease = detect_innermost_c_protease(residues, c_scan_start, min_c_start, &c_tags);
    if let Some(cp) = c_protease {
        c_tags.retain(|t| t.end <= cp.motif_start || t.start >= cp.scissile_cut);
    }

    let first_c_tag_start = c_tags.first().map_or(seq_len, |t| t.start);
    let raw_c_start = c_protease.map_or(first_c_tag_start, |cp| {
        cp.motif_start.min(first_c_tag_start)
    });
    let mut c_synthetic_start = if raw_c_start < seq_len {
        let mut cursor = raw_c_start;
        // Exact XhoI `LE` dinucleotide scar immediately before a C-terminal poly-His tag
        if c_tags
            .first()
            .is_some_and(|t| t.is_poly_his && t.start == cursor)
            && cursor >= 2
            && cursor.saturating_sub(2) >= min_c_start
            && residues[(cursor - 2)..cursor] == [Residue::L, Residue::E]
        {
            cursor -= 2;
        }
        let gs_floor = cursor.saturating_sub(MAX_JUNCTION_GS_LINKER);
        while cursor > gs_floor
            && cursor > min_c_start
            && matches!(residues[cursor - 1], Residue::G | Residue::S)
        {
            cursor -= 1;
        }
        cursor
    } else {
        seq_len
    };

    if c_synthetic_start.saturating_sub(n_synthetic_end) < MIN_MATURE_CORE_LEN {
        c_synthetic_start = seq_len;
        c_protease = None;
        c_tags.clear();
    }
    (c_tags, c_protease, c_synthetic_start)
}

/// Pure affinity/epitope tag-only boundaries (excluding unanchored proteases and without
/// `MIN_MATURE_CORE_LEN` zero-clamping), used by [`super::fusion_tags`] to separate genuine
/// biological cargo from opposite-terminus synthetic affinity cassettes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct TerminalTagOnlyBounds {
    pub n_tag_end: usize,
    pub c_tag_start: usize,
}

/// Scans terminal affinity/epitope tags (plus up to `MAX_JUNCTION_GS_LINKER` `{G,S}` spacers and
/// `XhoI` `LE` scars before C-terminal poly-His) without protease absorption or `MIN_MATURE_CORE_LEN`
/// zero-clamping.
#[must_use]
pub(crate) fn scan_terminal_tag_only_bounds(
    residues: &[Residue],
    outer_sp_end: Option<u16>,
) -> TerminalTagOnlyBounds {
    let seq_len = residues.len();
    let anchor_base = usize::from(outer_sp_end.unwrap_or(0));
    let n_scan_end = seq_len.min(TERMINAL_CASSETTE_SCAN_WINDOW);
    let raw_n = collect_window_tag_candidates(residues, 0, n_scan_end, false);
    let n_tags = filter_anchored_n_tags(raw_n, anchor_base);
    let n_tag_end = if let Some(last_end) = n_tags.last().map(|t| t.end) {
        let mut cursor = last_end;
        let max_cursor = (last_end + MAX_JUNCTION_GS_LINKER).min(seq_len);
        while cursor < max_cursor && matches!(residues[cursor], Residue::G | Residue::S) {
            cursor += 1;
        }
        cursor
    } else {
        0
    };

    let c_scan_start = seq_len
        .saturating_sub(TERMINAL_CASSETTE_SCAN_WINDOW)
        .max(n_tag_end);
    let raw_c = collect_window_tag_candidates(residues, c_scan_start, seq_len, true);
    let c_tags = filter_anchored_c_tags(raw_c, seq_len);
    let c_tag_start = if let Some(first_c) = c_tags.first() {
        let mut cursor = first_c.start;
        if first_c.is_poly_his
            && cursor >= 2
            && cursor - 2 >= n_tag_end
            && residues[(cursor - 2)..cursor] == [Residue::L, Residue::E]
        {
            cursor -= 2;
        }
        let gs_floor = cursor.saturating_sub(MAX_JUNCTION_GS_LINKER).max(n_tag_end);
        while cursor > gs_floor && matches!(residues[cursor - 1], Residue::G | Residue::S) {
            cursor -= 1;
        }
        cursor
    } else {
        seq_len
    };

    TerminalTagOnlyBounds {
        n_tag_end,
        c_tag_start,
    }
}

/// Scans up to `64 aa` at both termini of `residues` for affinity/epitope tags and site-specific
/// protease cleavage cassettes, supporting optional leading secretory signal-peptide anchoring (`outer_sp_end`).
#[inline]
#[must_use]
pub fn scan_terminal_engineering_cassettes(
    residues: &[Residue],
    outer_sp_end: Option<u16>,
) -> TerminalCassetteScan {
    scan_terminal_engineering_cassettes_with_policy(
        residues,
        outer_sp_end,
        ExtremeCTagPolicy::Detect,
    )
}

/// Scans terminal engineering cassettes while honoring an explicit [`ExtremeCTagPolicy`]
/// (`INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`).
#[must_use]
pub fn scan_terminal_engineering_cassettes_with_policy(
    residues: &[Residue],
    outer_sp_end: Option<u16>,
    c_tag_policy: ExtremeCTagPolicy,
) -> TerminalCassetteScan {
    let seq_len = residues.len();
    if seq_len < MIN_MATURE_CORE_LEN {
        return TerminalCassetteScan {
            c_synthetic_start: seq_len,
            ..TerminalCassetteScan::default()
        };
    }

    let anchor_base = usize::from(outer_sp_end.unwrap_or(0));
    let n_res = resolve_n_terminal_cassette(residues, anchor_base);
    let (c_tags, c_protease, c_synthetic_start) = resolve_c_terminal_cassette(
        residues,
        n_res.synthetic_end,
        n_res.claimed_end,
        c_tag_policy,
    );

    let mut detected_tags = Vec::with_capacity(n_res.tags.len() + c_tags.len());
    for t in &n_res.tags {
        detected_tags.push(format!("N-term {}", t.label));
    }
    for t in &c_tags {
        detected_tags.push(format!("C-term {}", t.label));
    }

    TerminalCassetteScan {
        detected_tags,
        n_protease: n_res.protease,
        c_protease,
        n_synthetic_end: n_res.synthetic_end,
        c_synthetic_start,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_his_tev_tag_retains_n_term_tag_without_misattributing_c_term_tev() {
        let bare: Vec<Residue> = b"MGSSHHHHHHSSGENLYFQG"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let scan = scan_terminal_engineering_cassettes(&bare, None);
        assert_eq!(scan.detected_tags, vec!["N-term His-tag"]);
        assert_eq!(scan.n_protease, None);
        assert_eq!(scan.c_protease, None);
        assert_eq!(scan.n_synthetic_end, 0);
        assert_eq!(scan.c_synthetic_start, bare.len());
    }

    #[test]
    fn dual_tagged_construct_preserves_both_n_and_c_cassettes() {
        let seq = concat!(
            "MGSSHHHHHHSSGENLYFQG",
            "DEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLK",
            "LEVLFQGPWSHPQFEK"
        );
        let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let scan = scan_terminal_engineering_cassettes(&residues, None);
        assert_eq!(
            scan.detected_tags,
            vec!["N-term His-tag", "C-term Strep-tag II"]
        );
        assert!(scan.n_protease.is_some());
        assert!(scan.c_protease.is_some());
        assert_eq!(scan.n_synthetic_end, 20);
        assert_eq!(scan.c_synthetic_start, 70);
    }

    #[test]
    fn iterative_n_terminal_protease_peel_advances_sumo_ulp1_to_tev_and_guards_short_motifs() {
        let cargo = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTL";
        let full_str = format!("MGSSHHHHHHSSGQIGGENLYFQG{cargo}");
        let residues: Vec<Residue> = full_str.bytes().filter_map(Residue::from_ascii).collect();
        let ulp1 = ProteaseCutHit {
            label: "Ulp1 (SUMO GG↓X)",
            motif_start: 13,
            scissile_cut: 17,
            motif_recognition_end: 17,
        };
        let peeled = peel_chained_n_terminal_protease(&residues, ulp1, residues.len());
        assert_eq!(peeled.label, "Ulp1 (SUMO GG↓X) -> TEV (ENLYFQ↓X)");
        assert_eq!(peeled.scissile_cut, 23);
        assert_eq!(peeled.motif_recognition_end, 24);
        assert_eq!(residues[peeled.scissile_cut], Residue::G);

        // Short 4-aa Factor Xa inside non-linker cargo sequence must NOT falsely peel
        let fx_cargo = format!("MGSSHHHHHHSSGQIGGMKLAIEGR{cargo}");
        let fx_res: Vec<Residue> = fx_cargo.bytes().filter_map(Residue::from_ascii).collect();
        let kept = peel_chained_n_terminal_protease(&fx_res, ulp1, fx_res.len());
        assert_eq!(kept, ulp1);

        // Short 4-aa Factor Xa after pure GS linker DOES peel
        let fx_linker = format!("MGSSHHHHHHSSGQIGGGGGGIEGR{cargo}");
        let fxl_res: Vec<Residue> = fx_linker.bytes().filter_map(Residue::from_ascii).collect();
        let peeled_fx = peel_chained_n_terminal_protease(&fxl_res, ulp1, fxl_res.len());
        assert_eq!(peeled_fx.label, "Ulp1 (SUMO GG↓X) -> Factor Xa (IEGR↓X)");
        assert_eq!(peeled_fx.scissile_cut, 25);

        // Tandem N-cassette crossing 64-aa scan boundary peels to innermost TEV
        let long_prefix = "MHHHHHHGGGGSDYKDDDDKGGGGSDYKDDDDKGGGGSDYKDDDDKGGGGSLVPRGSGGGGSENLYFQG";
        let tandem = format!("{long_prefix}{cargo}");
        let t_res: Vec<Residue> = tandem.bytes().filter_map(Residue::from_ascii).collect();
        let scan = scan_terminal_engineering_cassettes(&t_res, None);
        let np = scan.n_protease.expect("peeled TEV hit");
        assert_eq!(np.label, "Thrombin (LVPR↓GS) -> TEV (ENLYFQ↓X)");
        assert_eq!(np.scissile_cut, long_prefix.len() - 1);
        assert_eq!(scan.n_synthetic_end, long_prefix.len());
    }
}
