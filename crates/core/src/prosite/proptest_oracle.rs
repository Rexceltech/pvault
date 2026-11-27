//! Generative property-based oracle and soundness suite for `pvault_core::prosite` (`RM-122`).
//!
//! Verifies:
//! 1. Unpacked 1D & 3Di Shift-Or / `MultiBranchShiftOr` / `TeddyAnchorPair` parity vs. a naive
//!    memoized backtracking reference NFA oracle across `1..=8` alternation branches and all 4
//!    `SequenceTermini` states.
//! 2. 5-bit packed sub-window (`is_match_packed_subwindow_with_termini`, `is_match_packed_3di`)
//!    6-way SWAR/Teddy/multi-branch dispatch parity across all `start_0based % 8` bit alignments.
//! 3. `Prosite` vs. `ElmRegex` dialect equivalence.
//! 4. Universal zero-false-negative biophysical, electrostatic, fractional-GRAVY, directed-mass,
//!    spacer-bridged `hydro_19`, and non-Cartesian `TopologyComponentMask` zone-envelope soundness.
//! 5. Bit-identical catalog (`1,394` motifs) & curated liability reverse-scan equivalence vs.
//!    unindexed reference loops (including `len == 1` and mixed-anchor `[G>]` motifs).

use super::catalog::{
    scan_curated_construct_liability_motifs, scan_curated_liability_unindexed_oracle,
    scan_sequence_motifs, scan_sequence_motifs_unindexed_oracle,
};
use super::{
    BranchSyncmerPlan, MAX_DISJUNCTIVE_SYNCMER_PROBES, MAX_MOTIF_BRANCHES, MotifQuantifier,
    MotifSpan, ParsedMotifToken, PrositePattern, TerminalAnchorSpec,
};
use crate::biophysics::{
    AaComposition, TerminalMetricKind, TerminusKind, TopologyComponentMask,
    eval_terminal_biophysics_packed,
};
use crate::packed::{pack_3di_5bit, pack_residues_5bit};
use crate::search::syncmer::{
    SyncmerBucketId, extract_open_syncmers_3di, extract_open_syncmers_residues,
};
use crate::types::{
    ClusterBiophysZone, PolypeptideSlice, RawSeqBiophys, RawSeqEntry, Residue, SequenceTermini,
    State3Di, ZoneMatch, unpack_topology_tm,
};
use core::num::NonZeroU16;
use proptest::prelude::*;

fn proptest_cfg(default_cases: u32) -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(default_cases);
    ProptestConfig {
        cases,
        ..ProptestConfig::default()
    }
}

#[derive(Clone, Debug)]
enum GenClass1D {
    Literal(u8),
    Bracket(Vec<u8>),
    Negated(Vec<u8>),
    Wildcard,
}

impl GenClass1D {
    fn render_prosite(&self) -> String {
        match self {
            Self::Literal(b) => (*b as char).to_string(),
            Self::Bracket(bs) => {
                let s: String = bs.iter().map(|&b| b as char).collect();
                format!("[{s}]")
            }
            Self::Negated(bs) => {
                let s: String = bs.iter().map(|&b| b as char).collect();
                format!("{{{s}}}")
            }
            Self::Wildcard => "x".to_owned(),
        }
    }

    fn render_elm(&self) -> String {
        match self {
            Self::Literal(b) => (*b as char).to_string(),
            Self::Bracket(bs) => {
                let s: String = bs.iter().map(|&b| b as char).collect();
                format!("[{s}]")
            }
            Self::Negated(bs) => {
                let s: String = bs.iter().map(|&b| b as char).collect();
                format!("[^{s}]")
            }
            Self::Wildcard => ".".to_owned(),
        }
    }
}

#[derive(Clone, Debug)]
struct GenToken1D {
    class: GenClass1D,
    min_rep: u8,
    max_rep: u8,
}

impl GenToken1D {
    fn render_prosite(&self) -> String {
        let base = self.class.render_prosite();
        if self.min_rep == 1 && self.max_rep == 1 {
            base
        } else if self.min_rep == self.max_rep {
            format!("{base}({})", self.min_rep)
        } else {
            format!("{base}({},{})", self.min_rep, self.max_rep)
        }
    }

    fn render_elm(&self) -> String {
        let base = self.class.render_elm();
        if self.min_rep == 1 && self.max_rep == 1 {
            base
        } else if self.min_rep == 0 && self.max_rep == 1 {
            format!("{base}?")
        } else if self.min_rep == self.max_rep {
            format!("{base}{{{}}}", self.min_rep)
        } else {
            format!("{base}{{{},{}}}", self.min_rep, self.max_rep)
        }
    }
}

#[derive(Clone, Debug)]
struct GenBranch1D {
    tokens: Vec<GenToken1D>,
    anchors: TerminalAnchorSpec,
}

impl GenBranch1D {
    fn render_prosite(&self) -> String {
        let body = self
            .tokens
            .iter()
            .map(GenToken1D::render_prosite)
            .collect::<Vec<_>>()
            .join("-");
        match self.anchors {
            TerminalAnchorSpec::Unanchored => body,
            TerminalAnchorSpec::NTerminal => format!("<{body}"),
            TerminalAnchorSpec::CTerminal => format!("{body}>"),
            TerminalAnchorSpec::BothTermini => format!("<{body}>"),
        }
    }

    fn render_elm(&self) -> String {
        let body = self
            .tokens
            .iter()
            .map(GenToken1D::render_elm)
            .collect::<String>();
        match self.anchors {
            TerminalAnchorSpec::Unanchored => body,
            TerminalAnchorSpec::NTerminal => format!("^{body}"),
            TerminalAnchorSpec::CTerminal => format!("{body}$"),
            TerminalAnchorSpec::BothTermini => format!("^{body}$"),
        }
    }
}

/// Independent memoized recursive backtracking NFA matcher over parsed branch tokens.
/// Returns `true` iff `tokens` matches `seq[start..=end]` (exact full-slice match).
fn oracle_match_exact_slice<T: Copy>(
    tokens: &[ParsedMotifToken],
    seq: &[T],
    sym_idx: impl Fn(T) -> usize,
) -> bool {
    let m = seq.len();
    let mut reachable = vec![false; m + 1];
    reachable[0] = true;
    for tok in tokens {
        let mut next = vec![false; m + 1];
        let min_r = tok.quantifier.min_usize();
        let max_r = tok.quantifier.max_usize();
        for pos in 0..=m {
            if !reachable[pos] {
                continue;
            }
            for rep in 0..=max_r {
                if rep >= min_r {
                    next[pos + rep] = true;
                }
                if rep < max_r && pos + rep < m && tok.allowed[sym_idx(seq[pos + rep])] {
                    continue;
                }
                break;
            }
        }
        reachable = next;
    }
    reachable[m]
}

fn oracle_branch_end_and_spans(
    tokens: &[ParsedMotifToken],
    anchors: TerminalAnchorSpec,
    seq: &[Residue],
    termini: SequenceTermini,
) -> (Option<usize>, Vec<MotifSpan>) {
    if !anchors.is_satisfied_by(termini) || seq.is_empty() {
        return (None, Vec::new());
    }
    let min_len: usize = tokens.iter().map(|t| t.quantifier.min_usize()).sum();
    let max_len: usize = tokens.iter().map(|t| t.quantifier.max_usize()).sum();
    if seq.len() < min_len {
        return (None, Vec::new());
    }
    let mut first_end: Option<usize> = None;
    let mut spans = Vec::new();
    match anchors {
        TerminalAnchorSpec::BothTermini => {
            if seq.len() <= max_len && oracle_match_exact_slice(tokens, seq, Residue::as_usize) {
                first_end = Some(seq.len() - 1);
                if let (Some(s), Some(e)) = (
                    NonZeroU16::new(1),
                    u16::try_from(seq.len()).ok().and_then(NonZeroU16::new),
                ) {
                    spans.push(MotifSpan {
                        start_pos: s,
                        end_pos: e,
                    });
                }
            }
        }
        TerminalAnchorSpec::NTerminal => {
            let mut best_end = None;
            for end in (min_len - 1)..seq.len().min(max_len) {
                if oracle_match_exact_slice(tokens, &seq[..=end], Residue::as_usize) {
                    if first_end.is_none() {
                        first_end = Some(end);
                    }
                    best_end = Some(end);
                }
            }
            if let Some(end) = best_end
                && let (Some(s), Some(e)) = (
                    NonZeroU16::new(1),
                    u16::try_from(end + 1).ok().and_then(NonZeroU16::new),
                )
            {
                spans.push(MotifSpan {
                    start_pos: s,
                    end_pos: e,
                });
            }
        }
        TerminalAnchorSpec::CTerminal => {
            let last = seq.len() - 1;
            let mut best_start = None;
            let min_start = seq.len().saturating_sub(max_len);
            let max_start = seq.len() - min_len;
            for start in min_start..=max_start {
                if oracle_match_exact_slice(tokens, &seq[start..=last], Residue::as_usize) {
                    if first_end.is_none() {
                        first_end = Some(last);
                    }
                    best_start = Some(start);
                    break; // smallest start = longest C-terminal match
                }
            }
            if let Some(start) = best_start
                && let (Some(s), Some(e)) = (
                    u16::try_from(start + 1).ok().and_then(NonZeroU16::new),
                    u16::try_from(last + 1).ok().and_then(NonZeroU16::new),
                )
            {
                spans.push(MotifSpan {
                    start_pos: s,
                    end_pos: e,
                });
            }
        }
        TerminalAnchorSpec::Unanchored => {
            for end in (min_len - 1)..seq.len() {
                let min_start = (end + 1).saturating_sub(max_len);
                let max_start = (end + 1) - min_len;
                for start in min_start..=max_start {
                    if oracle_match_exact_slice(tokens, &seq[start..=end], Residue::as_usize) {
                        if first_end.is_none() {
                            first_end = Some(end);
                        }
                        if let (Some(s), Some(e)) = (
                            u16::try_from(start + 1).ok().and_then(NonZeroU16::new),
                            u16::try_from(end + 1).ok().and_then(NonZeroU16::new),
                        ) {
                            spans.push(MotifSpan {
                                start_pos: s,
                                end_pos: e,
                            });
                        }
                        break; // smallest start = longest start for this end_idx
                    }
                }
            }
        }
    }
    (first_end, spans)
}

fn oracle_pattern_eval(
    pat: &PrositePattern,
    slice: PolypeptideSlice<'_>,
) -> (Option<usize>, Vec<MotifSpan>) {
    let seq = slice.residues();
    let termini = slice.termini();
    let mut first_end: Option<usize> = None;
    let mut spans = Vec::new();
    for b in pat.branches() {
        let (b_end, b_spans) = oracle_branch_end_and_spans(&b.tokens, b.anchors, seq, termini);
        if let Some(e) = b_end {
            first_end = Some(first_end.map_or(e, |cur| cur.min(e)));
        }
        spans.extend(b_spans);
    }
    if spans.len() > 1 {
        spans.sort_unstable_by_key(|s| (s.start_pos, core::cmp::Reverse(s.end_pos)));
        spans.dedup_by_key(|s| s.start_pos);
        if pat.branches().len() > 1 && spans.len() > 1 {
            spans.sort_unstable_by_key(|s| (s.end_pos, s.start_pos));
            spans.dedup_by_key(|s| s.end_pos);
        }
        spans.sort_unstable_by_key(|s| (s.start_pos, s.end_pos));
    }
    (first_end, spans)
}

fn oracle_3di_eval(pat: &PrositePattern, states: &[State3Di]) -> (bool, Vec<MotifSpan>) {
    let Some(b) = pat.branches().first() else {
        return (false, Vec::new());
    };
    let min_len = b.fwd.min_len;
    let max_len = b.fwd.len;
    if states.len() < min_len {
        return (false, Vec::new());
    }
    let mut spans = Vec::new();
    for end in (min_len - 1)..states.len() {
        let min_start = (end + 1).saturating_sub(max_len);
        let max_start = (end + 1) - min_len;
        for start in min_start..=max_start {
            if oracle_match_exact_slice(&b.tokens, &states[start..=end], State3Di::as_usize) {
                if let (Some(s), Some(e)) = (
                    u16::try_from(start + 1).ok().and_then(NonZeroU16::new),
                    u16::try_from(end + 1).ok().and_then(NonZeroU16::new),
                ) {
                    spans.push(MotifSpan {
                        start_pos: s,
                        end_pos: e,
                    });
                }
                break;
            }
        }
    }
    (!spans.is_empty(), spans)
}

const AA_POOL_CANON: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
const AA_POOL_WITH_IUPAC: &[u8] = b"ACDEFGHIKLMNPQRSTVWYBZJUO";
const AA_POOL_NEGATE: &[u8] = b"ACDEFGHIKLMNPQRSTVWYBZJ";

fn arb_termini() -> impl Strategy<Value = SequenceTermini> {
    prop_oneof![
        Just(SequenceTermini::NONE),
        Just(SequenceTermini::from_flags(true, false)),
        Just(SequenceTermini::from_flags(false, true)),
        Just(SequenceTermini::BOTH_INTACT),
    ]
}

fn arb_anchor() -> impl Strategy<Value = TerminalAnchorSpec> {
    prop_oneof![
        5 => Just(TerminalAnchorSpec::Unanchored),
        1 => Just(TerminalAnchorSpec::NTerminal),
        1 => Just(TerminalAnchorSpec::CTerminal),
        1 => Just(TerminalAnchorSpec::BothTermini),
    ]
}

fn arb_class_1d() -> impl Strategy<Value = GenClass1D> {
    prop_oneof![
        4 => prop::sample::select(AA_POOL_CANON).prop_map(GenClass1D::Literal),
        1 => prop::sample::select(AA_POOL_WITH_IUPAC).prop_map(GenClass1D::Literal),
        3 => prop::collection::vec(prop::sample::select(AA_POOL_WITH_IUPAC), 1..=5)
            .prop_map(GenClass1D::Bracket),
        2 => prop::collection::vec(prop::sample::select(AA_POOL_NEGATE), 1..=4)
            .prop_map(GenClass1D::Negated),
        2 => Just(GenClass1D::Wildcard),
    ]
}

fn arb_token_1d(max_rep_cap: u8) -> impl Strategy<Value = GenToken1D> {
    let cap = max_rep_cap.max(1);
    (arb_class_1d(), 0u8..=cap, 1u8..=cap).prop_map(|(class, a, b)| {
        let min_rep = a.min(b);
        let max_rep = a.max(b).max(1);
        GenToken1D {
            class,
            min_rep,
            max_rep,
        }
    })
}

fn arb_branch_1d(max_tokens: usize, max_rep_cap: u8) -> impl Strategy<Value = GenBranch1D> {
    (
        prop::collection::vec(arb_token_1d(max_rep_cap), 1..=max_tokens),
        arb_anchor(),
    )
        .prop_map(|(mut tokens, anchors)| {
            // Ensure at least 1 mandatory position and sum(max_rep) <= 64
            let mut sum_max = 0usize;
            tokens.retain(|t| {
                let next = sum_max + usize::from(t.max_rep);
                if next <= 64 {
                    sum_max = next;
                    true
                } else {
                    false
                }
            });
            if tokens.is_empty() {
                tokens.push(GenToken1D {
                    class: GenClass1D::Literal(b'C'),
                    min_rep: 1,
                    max_rep: 1,
                });
            }
            if tokens.iter().all(|t| t.min_rep == 0) {
                tokens[0].min_rep = 1;
            }
            GenBranch1D { tokens, anchors }
        })
}

fn arb_seq_1d(max_len: usize) -> impl Strategy<Value = Vec<Residue>> {
    // Biased mix: 80% canonical A..=Y (with C,P,W,Y,R,D,K,I well-represented), 20% non-canonical B/Z/J/U/O/X
    let res_strat = prop_oneof![
        4 => (0usize..20).prop_map(|i| Residue::ALL[i]),
        1 => (20usize..Residue::COUNT).prop_map(|i| Residue::ALL[i]),
    ];
    prop::collection::vec(res_strat, 0..=max_len)
}

/// Synthesizes a guaranteed-matching sequence from a compiled branch's tokens + random flanks
/// so biophysical soundness properties spend 100% of cases testing actual matches!
fn synthesize_matching_seq(
    pat: &PrositePattern,
    branch_idx: usize,
    rep_choices: &[u8],
    res_choices: &[u8],
    prefix: &[Residue],
    suffix: &[Residue],
) -> Vec<Residue> {
    let b = &pat.branches()[branch_idx % pat.branches().len()];
    let mut seq = Vec::with_capacity(prefix.len() + b.fwd.len + suffix.len());
    if !b.anchors.is_n_anchored() {
        seq.extend_from_slice(prefix);
    }
    let mut choice_i = 0usize;
    for (ti, tok) in b.tokens.iter().enumerate() {
        let span = tok.quantifier.max_usize() - tok.quantifier.min_usize();
        let extra = if span == 0 {
            0
        } else {
            usize::from(rep_choices[ti % rep_choices.len()]) % (span + 1)
        };
        let reps = tok.quantifier.min_usize() + extra;
        let allowed_list: Vec<Residue> = (0..Residue::COUNT)
            .filter(|&i| tok.allowed[i])
            .map(|i| Residue::ALL[i])
            .collect();
        for _ in 0..reps {
            let pick = usize::from(res_choices[choice_i % res_choices.len()]) % allowed_list.len();
            choice_i += 1;
            seq.push(allowed_list[pick]);
        }
    }
    if !b.anchors.is_c_anchored() {
        seq.extend_from_slice(suffix);
    }
    seq
}

fn arb_3di_pattern_str() -> impl Strategy<Value = String> {
    let sym = prop_oneof![
        4 => (0usize..20).prop_map(|i| (State3Di::CANONICAL_ASCII[i] as char).to_string()),
        2 => prop::collection::vec(0usize..20, 1..=4).prop_map(|v| {
            let s: String = v.into_iter().map(|i| State3Di::CANONICAL_ASCII[i] as char).collect();
            format!("[{s}]")
        }),
        1 => prop::collection::vec(0usize..20, 1..=4).prop_map(|v| {
            let s: String = v.into_iter().map(|i| State3Di::CANONICAL_ASCII[i] as char).collect();
            format!("{{{s}}}")
        }),
        1 => Just("x".to_owned()),
    ];
    let tok = (sym, 1u8..=3, 1u8..=4).prop_map(|(base, a, b)| {
        let lo = a.min(b);
        let hi = a.max(b);
        if lo == 1 && hi == 1 {
            base
        } else if lo == hi {
            format!("{base}({lo})")
        } else {
            format!("{base}({lo},{hi})")
        }
    });
    prop::collection::vec(tok, 1..=6).prop_map(|v| v.join("-"))
}

proptest! {
    #![proptest_config(proptest_cfg(2_048))]

    #[test]
    fn proptest_1d_shift_or_multi_branch_and_packed_subwindow_parity(
        branches in prop::collection::vec(arb_branch_1d(5, 3), 1..=MAX_MOTIF_BRANCHES),
        seq in arb_seq_1d(72),
        sub_start_raw in 0usize..24,
        sub_len_raw in 0usize..64,
        termini in arb_termini(),
        use_elm in any::<bool>(),
    ) {
        let pat_str = if branches.len() == 1 {
            if use_elm { branches[0].render_elm() } else { branches[0].render_prosite() }
        } else {
            let parts: Vec<String> = branches.iter().map(|b| {
                if use_elm { b.render_elm() } else { b.render_prosite() }
            }).collect();
            parts.join("|")
        };
        let pat = PrositePattern::compile(&pat_str).expect("generated 1D motif must compile");

        let slice = PolypeptideSlice::with_termini(&seq, termini);
        let (oracle_first, oracle_spans) = oracle_pattern_eval(&pat, slice);
        prop_assert_eq!(pat.is_match(slice), oracle_first.is_some(), "is_match mismatch for {}", pat_str);
        prop_assert_eq!(pat.find_first(slice), oracle_first, "find_first mismatch for {}", pat_str);
        prop_assert_eq!(pat.find_all_spans(slice), oracle_spans, "find_all_spans mismatch for {}", pat_str);

        let packed = pack_residues_5bit(&seq);
        let full_len = u16::try_from(seq.len()).expect("len fits u16");
        prop_assert_eq!(
            pat.is_match_packed_with_termini(&packed, full_len, termini),
            oracle_first.is_some(),
            "packed full mismatch for {}",
            pat_str
        );

        let start = sub_start_raw.min(seq.len());
        let len = sub_len_raw.min(seq.len() - start);
        let sub_slice = PolypeptideSlice::with_termini(&seq[start..start + len], termini);
        let (sub_oracle_first, _) = oracle_pattern_eval(&pat, sub_slice);
        prop_assert_eq!(
            pat.is_match_packed_subwindow_with_termini(
                &packed,
                u16::try_from(start).expect("u16"),
                u16::try_from(len).expect("u16"),
                termini
            ),
            sub_oracle_first.is_some(),
            "packed subwindow mismatch for {} at [{}..{})",
            pat_str,
            start,
            start + len
        );
    }

    #[test]
    fn proptest_prosite_vs_elm_dialect_equivalence(
        branch in arb_branch_1d(6, 3),
        seq in arb_seq_1d(56),
        termini in arb_termini(),
    ) {
        let p_str = branch.render_prosite();
        let e_str = branch.render_elm();
        let p_pat = PrositePattern::compile(&p_str).expect("compile PROSITE");
        let e_pat = PrositePattern::compile(&e_str).expect("compile ELM");
        let slice = PolypeptideSlice::with_termini(&seq, termini);
        prop_assert_eq!(p_pat.is_match(slice), e_pat.is_match(slice), "PROSITE '{}' vs ELM '{}'", p_str, e_str);
        prop_assert_eq!(p_pat.find_first(slice), e_pat.find_first(slice));
        prop_assert_eq!(p_pat.find_all_spans(slice), e_pat.find_all_spans(slice));
        let packed = pack_residues_5bit(&seq);
        let len = u16::try_from(seq.len()).expect("u16");
        prop_assert_eq!(
            p_pat.is_match_packed_with_termini(&packed, len, termini),
            e_pat.is_match_packed_with_termini(&packed, len, termini)
        );
    }

    #[test]
    fn proptest_3di_motif_unpacked_and_packed_parity(
        pat_str in arb_3di_pattern_str(),
        raw_states in prop::collection::vec(0u8..21, 0..=64),
    ) {
        let pat = PrositePattern::compile_3di(&pat_str).expect("compile 3Di");
        let states: Vec<State3Di> = raw_states
            .into_iter()
            .map(|c| State3Di::from_u8(c).expect("valid 3Di"))
            .collect();
        let (oracle_match, oracle_spans) = oracle_3di_eval(&pat, &states);
        prop_assert_eq!(pat.is_match_3di(&states), oracle_match, "3Di is_match mismatch for {}", pat_str);
        prop_assert_eq!(pat.find_all_spans_3di(&states), oracle_spans, "3Di spans mismatch for {}", pat_str);
        let packed = pack_3di_5bit(&states);
        prop_assert_eq!(pat.is_match_packed_3di(&packed, states.len()), oracle_match, "3Di packed mismatch for {}", pat_str);
    }

    #[test]
    fn proptest_tier1a_murphy_and_3di_syncmer_anchor_soundness(
        toks_1d in prop::collection::vec(
            (
                prop_oneof![
                    Just("[LIVM]"),
                    Just("[AG]"),
                    Just("[ST]"),
                    Just("[FYW]"),
                    Just("[DENQ]"),
                    Just("[DE]"),
                    Just("[KRH]"),
                    Just("[KR]"),
                    Just("C"),
                    Just("P"),
                    Just("G"),
                    Just("K"),
                    Just("M"),
                    Just("[LIVMF]"),
                    Just("[LIVMG]"),
                    Just("[SA]"),
                    Just("x"),
                ],
                prop_oneof![
                    6 => Just((1u8, 1u8)),
                    2 => Just((2u8, 2u8)),
                    2 => Just((1u8, 3u8)),
                    1 => Just((2u8, 4u8)),
                    1 => Just((0u8, 2u8)),
                ],
            ),
            7..=14,
        ),
        toks_3di in prop::collection::vec(
            (
                prop_oneof![
                    Just("[ACD]"),
                    Just("[EF]"),
                    Just("[GH]"),
                    Just("[IKL]"),
                    Just("[MNP]"),
                    Just("[QR]"),
                    Just("[ST]"),
                    Just("[VWY]"),
                    Just("[DE]"),
                    Just("[FG]"),
                    Just("A"),
                    Just("K"),
                    Just("R"),
                    Just("x"),
                    Just("{EFGHIKLMNPQRSTVWY}"),
                ],
                prop_oneof![
                    6 => Just((1u8, 1u8)),
                    2 => Just((2u8, 2u8)),
                    2 => Just((1u8, 3u8)),
                    1 => Just((2u8, 4u8)),
                ],
            ),
            7..=12,
        ),
        rep_choices in prop::collection::vec(any::<u8>(), 1..=16),
        res_choices in prop::collection::vec(any::<u8>(), 1..=32),
        prefix_1d in arb_seq_1d(12),
        suffix_1d in arb_seq_1d(12),
        prefix_3di in prop::collection::vec(0u8..21, 0..=10),
        suffix_3di in prop::collection::vec(0u8..21, 0..=10),
    ) {
        // 1D MurphyGroup single-group collapse + tok_min edge salvaging soundness
        let pat_1d_str = toks_1d
            .iter()
            .map(|&(atom, (lo, hi))| {
                if lo == 1 && hi == 1 {
                    atom.to_owned()
                } else if lo == hi {
                    format!("{atom}({lo})")
                } else {
                    format!("{atom}({lo},{hi})")
                }
            })
            .collect::<Vec<_>>()
            .join("-");
        if let Ok(pat) = PrositePattern::compile(&pat_1d_str) {
            let seq = synthesize_matching_seq(&pat, 0, &rep_choices, &res_choices, &prefix_1d, &suffix_1d);
            let slice = PolypeptideSlice::full_length(&seq);
            if pat.is_match(slice) {
                let mut seq_syncmers: Vec<SyncmerBucketId> = Vec::new();
                extract_open_syncmers_residues(&seq, &mut seq_syncmers);
                match pat.branches()[0].syncmer_plan() {
                    BranchSyncmerPlan::None => {}
                    BranchSyncmerPlan::Conjunctive(anchors) => {
                        for &anchor in anchors {
                            prop_assert!(
                                seq_syncmers.binary_search(&anchor).is_ok(),
                                "1D conjunctive anchor {:?} missing for '{}' on len={}",
                                anchor,
                                pat_1d_str,
                                seq.len()
                            );
                        }
                    }
                    BranchSyncmerPlan::Disjunctive(anchors) => {
                        prop_assert!(!anchors.is_empty() && anchors.len() <= MAX_DISJUNCTIVE_SYNCMER_PROBES);
                        prop_assert!(
                            anchors.iter().any(|a| seq_syncmers.binary_search(a).is_ok()),
                            "1D disjunctive hitting set {:?} missed '{}' on len={}",
                            anchors,
                            pat_1d_str,
                            seq.len()
                        );
                    }
                }
            }
        }

        // 3Di Structural3DiGroup single-group collapse (excluding Unknown) + tok_min soundness
        let pat_3di_str = toks_3di
            .iter()
            .map(|&(atom, (lo, hi))| {
                if lo == 1 && hi == 1 {
                    atom.to_owned()
                } else if lo == hi {
                    format!("{atom}({lo})")
                } else {
                    format!("{atom}({lo},{hi})")
                }
            })
            .collect::<Vec<_>>()
            .join("-");
        let pat3 = PrositePattern::compile_3di(&pat_3di_str).expect("valid 3Di proptest pattern");
        {
            let b = &pat3.branches()[0];
            let mut states: Vec<State3Di> = prefix_3di
                .iter()
                .filter_map(|&c| State3Di::from_u8(c))
                .collect();
            let mut r_cursor = 0usize;
            for (t_idx, tok) in b.tokens.iter().enumerate() {
                let lo = tok.quantifier.min_usize();
                let hi = tok.quantifier.max_usize();
                let span = hi - lo + 1;
                let reps = lo + usize::from(rep_choices[t_idx % rep_choices.len()]) % span;
                let allowed_codes: Vec<u8> = tok
                    .allowed
                    .iter()
                    .enumerate()
                    .filter(|&(i, &ok)| ok && i < 21)
                    .map(|(i, _)| u8::try_from(i).expect("code < 21"))
                    .collect();
                if allowed_codes.is_empty() {
                    break;
                }
                for _ in 0..reps {
                    let pick = allowed_codes
                        [usize::from(res_choices[r_cursor % res_choices.len()]) % allowed_codes.len()];
                    r_cursor += 1;
                    if let Some(st) = State3Di::from_u8(pick) {
                        states.push(st);
                    }
                }
            }
            states.extend(suffix_3di.iter().filter_map(|&c| State3Di::from_u8(c)));
            if pat3.is_match_3di(&states) {
                let mut seq_3di_syncmers: Vec<SyncmerBucketId> = Vec::new();
                extract_open_syncmers_3di(&states, &mut seq_3di_syncmers);
                match pat3.branches()[0].syncmer_plan() {
                    BranchSyncmerPlan::None => {}
                    BranchSyncmerPlan::Conjunctive(anchors) => {
                        for &anchor in anchors {
                            prop_assert!(
                                seq_3di_syncmers.binary_search(&anchor).is_ok(),
                                "3Di conjunctive anchor {:?} missing for '{}' on len={}",
                                anchor,
                                pat_3di_str,
                                states.len()
                            );
                        }
                    }
                    BranchSyncmerPlan::Disjunctive(anchors) => {
                        prop_assert!(!anchors.is_empty() && anchors.len() <= MAX_DISJUNCTIVE_SYNCMER_PROBES);
                        prop_assert!(
                            anchors.iter().any(|a| seq_3di_syncmers.binary_search(a).is_ok()),
                            "3Di disjunctive hitting set {:?} missed '{}' on len={}",
                            anchors,
                            pat_3di_str,
                            states.len()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn proptest_biophysical_bounds_and_zone_envelope_soundness(
        branches in prop::collection::vec(arb_branch_1d(6, 5), 1..=4),
        branch_pick in 0usize..4,
        rep_choices in prop::collection::vec(any::<u8>(), 1..=8),
        res_choices in prop::collection::vec(any::<u8>(), 1..=32),
        prefix in arb_seq_1d(24),
        suffix in arb_seq_1d(24),
        sibling_seq in arb_seq_1d(32),
        termini in arb_termini(),
    ) {
        let pat_str = branches
            .iter()
            .map(GenBranch1D::render_prosite)
            .collect::<Vec<_>>()
            .join("|");
        let pat = PrositePattern::compile(&pat_str).expect("compile motif");
        let seq = synthesize_matching_seq(&pat, branch_pick, &rep_choices, &res_choices, &prefix, &suffix);
        let slice = PolypeptideSlice::with_termini(&seq, termini);
        if !pat.is_match(slice) {
            return Ok(());
        }

        let comp = AaComposition::from_residues(&seq);
        let (mass_floor, mass_ceil) = comp.residue_mass_tenths_bounds();
        let bounds = pat.composition_bounds();
        prop_assert!(bounds.is_satisfied_by(&comp), "composition_bounds rejected matching seq for {pat_str}");
        prop_assert!(
            bounds.is_satisfied_by_with_mass(&comp, mass_floor, mass_ceil),
            "directed residue-mass bounds rejected matching seq for {pat_str}"
        );

        let raw = RawSeqBiophys::from_polypeptide(slice);
        if let Some(req_h19) = bounds.required_min_hydro_19_q(raw.trp_tyr) {
            prop_assert!(
                raw.max_hydro_19_q >= req_h19,
                "hydro19 bound {req_h19} > actual {} for {pat_str}",
                raw.max_hydro_19_q
            );
        }
        if let Some(max_gravy_q) = bounds.both_termini_max_gravy_q {
            prop_assert!(
                raw.gravy_q <= max_gravy_q,
                "both_termini_max_gravy_q {max_gravy_q} < actual {} for {pat_str}",
                raw.gravy_q
            );
        }
        if let Some(max_ai_q) = bounds.max_aliphatic_index_q() {
            prop_assert!(
                raw.ai_q <= max_ai_q,
                "max_aliphatic_index_q {max_ai_q} < actual {} for {pat_str}",
                raw.ai_q
            );
        }
        if bounds.implies_sp_or_tm() {
            prop_assert!(
                (raw.topology_q & 0x8F) != 0,
                "implies_sp_or_tm failed: topology_q={} for {pat_str}",
                raw.topology_q
            );
            // Verify non-Cartesian TopologyComponentMask member & 2-member ClusterBiophysZone lockstep:
            let sib_raw = RawSeqBiophys::from_polypeptide(PolypeptideSlice::with_termini(&sibling_seq, termini));
            let entries = [
                RawSeqEntry {
                    local_delta_len: 0,
                    seq_len: u16::try_from(seq.len()).unwrap_or(u16::MAX),
                    pct_id_to_centroid: 100,
                    cov_to_centroid: 100,
                },
                RawSeqEntry {
                    local_delta_len: 0,
                    seq_len: u16::try_from(sibling_seq.len()).unwrap_or(u16::MAX),
                    pct_id_to_centroid: 100,
                    cov_to_centroid: 100,
                },
            ];
            let zone = ClusterBiophysZone::from_members(&seq, &[raw, sib_raw], &entries);
            let z_min = zone.min_cols[crate::types::BiophysicsColumnId::Topology.as_usize()];
            let z_max = zone.max_cols[crate::types::BiophysicsColumnId::Topology.as_usize()];
            prop_assert_ne!(
                TopologyComponentMask::REQUIRE_SP_OR_TM.evaluate_zone_bounds(z_min, z_max),
                ZoneMatch::NoneMatch,
                "TopologyComponentMask::REQUIRE_SP_OR_TM pruned cluster containing matching seq for {}",
                pat_str
            );
        }
        if bounds.implies_mature_tm() {
            prop_assert!(
                unpack_topology_tm(raw.topology_q) >= 1,
                "implies_mature_tm failed: tm={} for {}",
                unpack_topology_tm(raw.topology_q),
                pat_str
            );
        }

        let len_u16 = u16::try_from(seq.len()).expect("len fits u16");
        let elec = pat.electrostatic_bounds_for_max_len(Some(len_u16));
        if let Some(lo_c) = elec.min_charge_q {
            prop_assert!(raw.charge_q >= lo_c, "min_charge_q {} > actual {} for {}", lo_c, raw.charge_q, pat_str);
        }
        if let Some(hi_c) = elec.max_charge_q {
            prop_assert!(raw.charge_q <= hi_c, "max_charge_q {} < actual {} for {}", hi_c, raw.charge_q, pat_str);
        }
        if let Some(lo_p) = elec.min_pi_q {
            prop_assert!(raw.pi_q >= lo_p, "min_pi_q {} > actual {} for {}", lo_p, raw.pi_q, pat_str);
        }
        if let Some(hi_p) = elec.max_pi_q {
            prop_assert!(raw.pi_q <= hi_p, "max_pi_q {} < actual {} for {}", hi_p, raw.pi_q, pat_str);
        }

        let packed_seq = pack_residues_5bit(&seq);
        for (terminus, metric, w, min_val) in pat.synthesized_terminal_bounds() {
            let actual = eval_terminal_biophysics_packed(
                &packed_seq,
                seq.len(),
                terminus,
                w,
                crate::types::SequenceTermini::BOTH_INTACT,
            )
            .metric_value(metric);
            prop_assert!(
                actual + 1e-3 >= min_val,
                "terminal bound {:?} {:?} W={}: actual {} < {} for {}",
                terminus,
                metric,
                w,
                actual,
                min_val,
                pat_str
            );
        }
    }
}

proptest! {
    #![proptest_config(proptest_cfg(512))]

    #[test]
    fn proptest_catalog_and_liability_preindex_equivalence(
        seq in arb_seq_1d(64),
        termini in arb_termini(),
        include_frequent in any::<bool>(),
    ) {
        let slice = PolypeptideSlice::with_termini(&seq, termini);
        let fast_cat = scan_sequence_motifs(slice, None, include_frequent);
        let oracle_cat = scan_sequence_motifs_unindexed_oracle(slice, None, include_frequent);
        prop_assert_eq!(fast_cat, oracle_cat, "catalog pre-index diverged from unindexed oracle");

        let fast_liab = scan_curated_construct_liability_motifs(slice);
        let oracle_liab = scan_curated_liability_unindexed_oracle(slice);
        prop_assert_eq!(fast_liab, oracle_liab, "liability pre-index diverged from unindexed oracle");
    }
}

fn parse_aa(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("valid residue"))
        .collect()
}

#[test]
fn test_plan_review_adversarial_counterexamples_soundness() {
    // 1. Non-canonical bridging counterexample: `I(4)-X(11)-I(4)` and `I(4)-O(11)-I(4)` must NOT
    // falsely imply SP/TM (and `I(4)-U(11)-I(4)` stays conservative for legacy `.pvault` parity
    // while live `U` matches `C` in Hessa ΔG_app).
    let pat_x = PrositePattern::compile("I(4)-X(11)-I(4)").expect("compile");
    assert!(!pat_x.composition_bounds().implies_sp_or_tm());
    let seq_x = parse_aa("IIIIXXXXXXXXXXXIIIIRRRRRRRRRRRRRRRRRRR");
    let slice_x = PolypeptideSlice::with_termini(&seq_x, SequenceTermini::NONE);
    assert!(pat_x.is_match(slice_x));
    assert_eq!(RawSeqBiophys::from_polypeptide(slice_x).topology_q, 0);

    let pat_u = PrositePattern::compile("I(4)-U(11)-I(4)").expect("compile");
    assert!(!pat_u.composition_bounds().implies_sp_or_tm());
    let seq_u = parse_aa("IIIIUUUUUUUUUUUIIIIRRRRRRRRRRRRRRRRRRR");
    let seq_c = parse_aa("IIIICCCCCCCCCCCIIIIRRRRRRRRRRRRRRRRRRR");
    let slice_u = PolypeptideSlice::with_termini(&seq_u, SequenceTermini::NONE);
    let slice_c = PolypeptideSlice::with_termini(&seq_c, SequenceTermini::NONE);
    assert!(pat_u.is_match(slice_u));
    assert_eq!(
        RawSeqBiophys::from_polypeptide(slice_u).topology_q,
        RawSeqBiophys::from_polypeptide(slice_c).topology_q
    );

    // 2. Post-SP_SCAN_WINDOW (48) soundness: under SP_SCAN_WINDOW = 48, `M-K-A(32)-L(19)`
    // only skips 34 < 48 mandatory positions, so a predicted SP ending at pos 48 can overlap L(19).
    // Therefore it MUST imply `SignalPeptideOrTm` and MUST NOT imply `MatureTm`.
    let pat_sp_opt = PrositePattern::compile("M-K-A(32)-R(0,1)-L(18)").expect("compile");
    assert!(!pat_sp_opt.composition_bounds().implies_mature_tm());
    let pat_pre48 = PrositePattern::compile("M-K-A(32)-L(19)").expect("compile");
    assert!(!pat_pre48.composition_bounds().implies_mature_tm());
    assert!(pat_pre48.composition_bounds().implies_sp_or_tm());

    // 3. Spacer-bridged hydropathy: `[LIVMF](8)-x(1,2)-[LIVMF](8)` bridges across `x(1,2)` -> positive hydro_19!
    let pat_bridged = PrositePattern::compile("[LIVMF](8)-x(1,2)-[LIVMF](8)").expect("compile");
    assert!(pat_bridged.composition_bounds().min_max_hydro_19_tenths > 0);
    assert!(
        pat_bridged
            .composition_bounds()
            .required_min_hydro_19_q(0)
            .is_some()
    );

    // 4. BothTermini electrostatic polarity (`^[DE](10)$`, `^[WY](10)$`)
    let pat_de = PrositePattern::compile("^[DE]{10}$").expect("compile");
    let seq_e10 = parse_aa("EEEEEEEEEE");
    let raw_e10 = RawSeqBiophys::from_polypeptide(PolypeptideSlice::full_length(&seq_e10));
    let elec_de = pat_de.electrostatic_bounds_for_max_len(Some(10));
    assert!(raw_e10.pi_q <= elec_de.max_pi_q.expect("max_pi_q"));
    assert!(raw_e10.charge_q <= elec_de.max_charge_q.expect("max_charge_q"));

    let pat_wy = PrositePattern::compile("^[WY]{10}$").expect("compile");
    let seq_w10 = parse_aa("WWWWWWWWWW");
    let raw_w10 = RawSeqBiophys::from_polypeptide(PolypeptideSlice::full_length(&seq_w10));
    let elec_wy = pat_wy.electrostatic_bounds_for_max_len(Some(10));
    assert!(raw_w10.pi_q <= elec_wy.max_pi_q.expect("max_pi_q"));

    // 5. Fractional GRAVY (`^D(5)-G(0,5)$` on `DDDDDGGGGG`, GRAVY = -1.95 > -3.50)
    let pat_dg = PrositePattern::compile("^D{5}G{0,5}$").expect("compile");
    let seq_dg = parse_aa("DDDDDGGGGG");
    let raw_dg = RawSeqBiophys::from_polypeptide(PolypeptideSlice::full_length(&seq_dg));
    assert!(
        raw_dg.gravy_q
            <= pat_dg
                .composition_bounds()
                .both_termini_max_gravy_q
                .expect("max_gravy_q")
    );

    // 6. Non-canonical BothTermini `^I-X(9)$` must NOT claim `all_tokens_canonical_only` or false AI ceiling
    let pat_ix = PrositePattern::compile("^I-x(9)$").expect("compile");
    assert!(!pat_ix.composition_bounds().all_tokens_canonical_only);
    assert!(
        pat_ix
            .composition_bounds()
            .both_termini_max_gravy_q
            .is_none()
    );
    let seq_ix = parse_aa("IXXXXXXXXX");
    let raw_ix = RawSeqBiophys::from_polypeptide(PolypeptideSlice::full_length(&seq_ix));
    if let Some(max_ai) = pat_ix.composition_bounds().max_aliphatic_index_q() {
        assert!(raw_ix.ai_q <= max_ai);
    }

    // 7. Directed mass on 64-aa extremes `^G(64)$` and `^W(64)$`
    for (pat_s, seq_s) in [("<G(64)>", "G".repeat(64)), ("<W(64)>", "W".repeat(64))] {
        let p = PrositePattern::compile(pat_s).expect("compile");
        let seq = parse_aa(&seq_s);
        let comp = AaComposition::from_residues(&seq);
        let (fl, cl) = comp.residue_mass_tenths_bounds();
        assert!(
            p.composition_bounds()
                .is_satisfied_by_with_mass(&comp, fl, cl)
        );
    }

    // 8. Mixed-anchor catalog motifs (`PS00267` `F-[IVFY]-G-[LM]-M-[G>]` & pyrokinin) + len == 1
    for (seq_s, termini) in [
        ("AAAFFGLMGAAAA", SequenceTermini::NONE),
        ("AAAFFGLM", SequenceTermini::BOTH_INTACT),
        ("AAAFGPRLGAAAA", SequenceTermini::NONE),
        ("AAAFGPRL", SequenceTermini::from_flags(false, true)),
        ("C", SequenceTermini::BOTH_INTACT),
    ] {
        let seq = parse_aa(seq_s);
        let slice = PolypeptideSlice::with_termini(&seq, termini);
        assert_eq!(
            scan_sequence_motifs(slice, None, true),
            scan_sequence_motifs_unindexed_oracle(slice, None, true),
            "catalog pre-index mismatch on {seq_s} ({termini:?})"
        );
    }

    // 9. MAX_MOTIF_BRANCHES = 8 compiles and packs into MultiBranchShiftOr; 9 branches fail cleanly
    let pat8 = PrositePattern::compile("(AA|CC|DD|EE|FF|GG|HH|II)").expect("8 branches compile");
    assert_eq!(pat8.branches().len(), 8);
    assert!(pat8.has_multi_branch_packed_shift_or());
    assert!(PrositePattern::compile("(AA|CC|DD|EE|FF|GG|HH|II|KK)").is_err());

    // Sanity check unused import / helper coverage
    let _ = MotifQuantifier::EXACT_ONE;
    let _ = (TerminusKind::NTerm, TerminalMetricKind::Gravy);
}

#[test]
fn test_tier1a_murphy_and_3di_syncmer_collapse_determinism() {
    // Tier 1A: Single-MurphyGroup collapse, 3Di Structural3DiGroup collapse (excluding Unknown),
    // and `tok_min` edge salvaging on variable quantifiers (`INV-MOTIF-MURPHY-SYNCMER-COLLAPSE-6`).
    let p53 = PrositePattern::compile("M-C-N-S-S-C-[MV]-G-G-M-N-R-R").expect("compile PS00348 p53");
    assert!(
        !p53.strict_syncmer_anchors().is_empty(),
        "PS00348 p53 single-Murphy [MV] signature must yield strict syncmer anchors"
    );
    // Both 6-aa flanks are < 7 (0 anchors alone), while salvaging `tok_min = 1` from `[ST](1,3)`
    // onto both flanks creates 7-mers with `[LIVM]-[LIVM]` (`hash = 0`) at `t = 2`, yielding 2 anchors.
    let left_only = PrositePattern::compile("C-P-[LIVM]-[LIVM]-G-K").expect("compile left");
    let right_only = PrositePattern::compile("P-[LIVM]-[LIVM]-G-K-C").expect("compile right");
    assert!(left_only.strict_syncmer_anchors().is_empty());
    assert!(right_only.strict_syncmer_anchors().is_empty());
    let murphy_var =
        PrositePattern::compile("C-P-[LIVM]-[LIVM]-G-K-[ST](1,3)-P-[LIVM]-[LIVM]-G-K-C")
            .expect("compile variable");
    assert_eq!(
        murphy_var.strict_syncmer_anchors().len(),
        2,
        "tok_min edge salvaging on [ST](1,3) must salvage both left and right 7-mer open syncmers"
    );
    let murphy_mixed = PrositePattern::compile("[LIVMF]-G-K-S-T-C-P").expect("compile mixed");
    assert!(
        murphy_mixed.strict_syncmer_anchors().is_empty(),
        "multi-Murphy [LIVMF] must NOT falsely collapse into a single Murphy group"
    );
    // 3Di single-group classes (Foldseek `ACDEFGHIKLMNPQRSTVWY` -> S0..=S19):
    // `[ACD]`=ExtBackward(0), `[EF]`=ExtMidBack(1), `[GH]`=ExtMidFwd(2), `[IKL]`=ExtForward(3),
    // `[MNP]`=HelixBackward(4), `[QR]`=HelixMidBack(5), `[ST]`=HelixMidFwd(6), `[VWY]`=HelixForward(7).
    // Placing `[ACD]-[ACD]` (`hash = 0`) at `t = 2` guarantees an open syncmer; `x` (admits Unknown)
    // and `[DE]` (multi-group) must break runs.
    let three_di_ok =
        PrositePattern::compile_3di("[EF]-[GH]-[ACD]-[ACD]-[IKL]-[MNP]-[QR]").expect("3di ok");
    assert_eq!(
        three_di_ok.strict_syncmer_anchors().len(),
        1,
        "single-Structural3DiGroup 3Di classes must yield strict 3Di syncmer anchor"
    );
    let three_di_neg =
        PrositePattern::compile_3di("[EF]-[GH]-{EFGHIKLMNPQRSTVWY}-[ACD]-[IKL]-[MNP]-[QR]")
            .expect("3di negation");
    assert_eq!(
        three_di_neg.strict_syncmer_anchors(),
        three_di_ok.strict_syncmer_anchors(),
        "3Di negation leaving a single Structural3DiGroup must collapse identically"
    );
    let three_di_unk =
        PrositePattern::compile_3di("[EF]-[GH]-[ACD]-x-[IKL]-[MNP]-[QR]").expect("3di unk");
    assert!(
        three_di_unk.strict_syncmer_anchors().is_empty(),
        "3Di wildcard 'x' (admitting Unknown) must break strict syncmer run"
    );
    let three_di_multi =
        PrositePattern::compile_3di("[EF]-[GH]-[ACD]-[DE]-[IKL]-[MNP]-[QR]").expect("3di multi");
    assert!(
        three_di_multi.strict_syncmer_anchors().is_empty(),
        "3Di multi-group class [DE] must break strict syncmer run"
    );
}

#[test]
fn test_tier1b_disjunctive_and_tier2_packed_teddy_determinism() {
    // 1. Tier 1B disjunctive hitting-set (`INV-MOTIF-DISJUNCTIVE-SYNCMER-HITTING-SET-8`):
    //    `[FY]-E-[LIVM]-G-S-[LIVMG]-[SA]-K` has 2-group positions `[LIVMG]` and `[SA]`,
    //    no Tier 1A conjunctive anchors, and a sound Tier 1B disjunctive plan (`<= 16` probes).
    let disj = PrositePattern::compile("[FY]-E-[LIVM]-G-S-[LIVMG]-[SA]-K").expect("compile disj");
    assert!(disj.strict_syncmer_anchors().is_empty());
    let plan = disj.branches()[0].syncmer_plan();
    let probes = plan.disjunctive_anchors();
    assert!(
        !probes.is_empty() && probes.len() <= MAX_DISJUNCTIVE_SYNCMER_PROBES,
        "expected sound disjunctive hitting set <= 16 probes, got {plan:?}"
    );
    for seq_str in [
        "AAAAFELGSLSKAAAA",
        "AAAAYEMGSGAKAAAA",
        "AAAAFEIGSLAKAAAA",
        "AAAAYEVGSGSKAAAA",
    ] {
        let seq = parse_aa(seq_str);
        assert!(disj.is_match(PolypeptideSlice::full_length(&seq)));
        let mut syncs = Vec::new();
        extract_open_syncmers_residues(&seq, &mut syncs);
        assert!(
            probes.iter().any(|b| syncs.binary_search(b).is_ok()),
            "disjunctive hitting set missed matching sequence {seq_str}"
        );
    }

    // 2. Tier 2 SIMD 5-bit packed unpack + chunked Teddy (`INV-MOTIF-SIMD-PACKED-5BIT-TEDDY-9`):
    //    Verify general-class (`> 4` aa both sides) and small-class Teddy across > 600 aa
    //    straddling 256-residue chunk boundaries and nonzero subwindow offsets.
    let gen_pat = PrositePattern::compile("[FWYHC]-[FWYHC]-x(2)-[DENQK]").expect("compile gen");
    let small_pat = PrositePattern::compile("[FYW]-x(2)-[DENQ]-x(3)-[KRH]").expect("compile small");
    assert!(gen_pat.branches()[0].has_teddy_anchor());
    assert!(small_pat.branches()[0].has_teddy_anchor());

    for hit_pos in [0usize, 7, 250, 254, 255, 256, 257, 510, 580] {
        let mut seq = vec![Residue::A; 600];
        // Inject general-class match `F-Y-A-A-D` at `hit_pos`
        let motif = parse_aa("FYAAD");
        seq[hit_pos..hit_pos + motif.len()].copy_from_slice(&motif);
        let packed = pack_residues_5bit(&seq);
        assert!(
            gen_pat.is_match_packed(&packed, 600),
            "Tier 2 general-class packed Teddy missed hit at pos={hit_pos}"
        );
        // Subwindow starting right at `hit_pos` (arbitrary non-8-aligned start_off)
        assert!(
            gen_pat.is_match_packed_subwindow(
                &packed,
                u16::try_from(hit_pos).expect("u16"),
                u16::try_from(600 - hit_pos).expect("u16")
            ),
            "Tier 2 subwindow missed hit at start_off={hit_pos}"
        );
        // Subwindow starting strictly after `hit_pos` must NOT match
        if hit_pos + 1 < 600 {
            assert!(
                !gen_pat.is_match_packed_subwindow(
                    &packed,
                    u16::try_from(hit_pos + 1).expect("u16"),
                    u16::try_from(600 - (hit_pos + 1)).expect("u16")
                ),
                "Tier 2 subwindow false-positive after start_off={hit_pos}"
            );
        }

        // Inject small-class match `W-A-A-E-A-A-A-R` at `hit_pos`
        let mut seq2 = vec![Residue::G; 600];
        let m2 = parse_aa("WAAEAAAR");
        seq2[hit_pos..hit_pos + m2.len()].copy_from_slice(&m2);
        let packed2 = pack_residues_5bit(&seq2);
        assert!(
            small_pat.is_match_packed(&packed2, 600),
            "Tier 2 small-class packed Teddy missed hit at pos={hit_pos}"
        );
    }

    // All-Ala negative control across > 512 aa
    let neg_seq = vec![Residue::A; 600];
    let neg_packed = pack_residues_5bit(&neg_seq);
    assert!(!gen_pat.is_match_packed(&neg_packed, 600));
    assert!(!small_pat.is_match_packed(&neg_packed, 600));
}
