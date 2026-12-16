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

use super::composition::{
    SignalPeptideOverride, resolve_signal_peptide_residues, signal_peptide_cleavage_pos_raw,
};
use super::developability::{ExpressionHost, MIN_MATURE_CORE_LEN, PredictedSpClampPolicy};
use crate::types::{ConstructPos1, ConstructSpan1, PolypeptideSlice, Residue};
use serde::{Deserialize, Serialize};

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
const HRV3C_CORE: [Residue; 6] = [
    Residue::L,
    Residue::E,
    Residue::V,
    Residue::L,
    Residue::F,
    Residue::Q,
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

/// Canonical baculovirus *`AcMNPV`* `gp67` (`pAcGP67`) 38-aa secretion leader (cleaves after `SAFA`).
const GP67_LEADER: [Residue; 38] = [
    Residue::M,
    Residue::L,
    Residue::L,
    Residue::V,
    Residue::N,
    Residue::Q,
    Residue::S,
    Residue::H,
    Residue::Q,
    Residue::G,
    Residue::F,
    Residue::N,
    Residue::K,
    Residue::E,
    Residue::H,
    Residue::T,
    Residue::S,
    Residue::K,
    Residue::M,
    Residue::V,
    Residue::S,
    Residue::A,
    Residue::I,
    Residue::V,
    Residue::L,
    Residue::Y,
    Residue::V,
    Residue::L,
    Residue::L,
    Residue::A,
    Residue::A,
    Residue::A,
    Residue::A,
    Residue::H,
    Residue::S,
    Residue::A,
    Residue::F,
    Residue::A,
];
/// Canonical honeybee (*Apis mellifera*) melittin 21-aa secretion leader (cleaves after `SYIYA`).
const MELITTIN_LEADER: [Residue; 21] = [
    Residue::M,
    Residue::K,
    Residue::F,
    Residue::L,
    Residue::V,
    Residue::N,
    Residue::V,
    Residue::A,
    Residue::L,
    Residue::V,
    Residue::F,
    Residue::M,
    Residue::V,
    Residue::V,
    Residue::Y,
    Residue::I,
    Residue::S,
    Residue::Y,
    Residue::I,
    Residue::Y,
    Residue::A,
];
/// Canonical murine immunoglobulin $\kappa$-chain (`IgK`, `pSecTag2`) 20-aa secretion leader (cleaves after `PGSTG`).
const IGK_LEADER: [Residue; 20] = [
    Residue::M,
    Residue::E,
    Residue::T,
    Residue::D,
    Residue::T,
    Residue::L,
    Residue::L,
    Residue::L,
    Residue::W,
    Residue::V,
    Residue::L,
    Residue::L,
    Residue::L,
    Residue::W,
    Residue::V,
    Residue::P,
    Residue::G,
    Residue::S,
    Residue::T,
    Residue::G,
];
/// Canonical human `CD33` 16-aa mammalian secretion leader (`MPLLLLLPLLWAGALA`, cleaves after `WAGALA`).
const CD33_LEADER: [Residue; 16] = [
    Residue::M,
    Residue::P,
    Residue::L,
    Residue::L,
    Residue::L,
    Residue::L,
    Residue::L,
    Residue::P,
    Residue::L,
    Residue::L,
    Residue::W,
    Residue::A,
    Residue::G,
    Residue::A,
    Residue::L,
    Residue::A,
];
/// Canonical human `IL-2` 20-aa mammalian secretion leader (`MYRMQLLSCIALSLALVTNS`, cleaves after `LVTNS`).
const IL2_LEADER: [Residue; 20] = [
    Residue::M,
    Residue::Y,
    Residue::R,
    Residue::M,
    Residue::Q,
    Residue::L,
    Residue::L,
    Residue::S,
    Residue::C,
    Residue::I,
    Residue::A,
    Residue::L,
    Residue::S,
    Residue::L,
    Residue::A,
    Residue::L,
    Residue::V,
    Residue::T,
    Residue::N,
    Residue::S,
];
/// Canonical human serum albumin (`HSA`, `UniProt` `P02768`) 18-aa mammalian secretion leader
/// (`MKWVTFISLLFLFSSAYS`, cleaves after `SAYS`).
const HSA_LEADER: [Residue; 18] = [
    Residue::M,
    Residue::K,
    Residue::W,
    Residue::V,
    Residue::T,
    Residue::F,
    Residue::I,
    Residue::S,
    Residue::L,
    Residue::L,
    Residue::F,
    Residue::L,
    Residue::F,
    Residue::S,
    Residue::S,
    Residue::A,
    Residue::Y,
    Residue::S,
];
/// Canonical *Erwinia carotovora* `pelB` (`pET-22b`) 22-aa *E. coli* periplasmic leader (cleaves after `QPAMA`).
const PELB_LEADER: [Residue; 22] = [
    Residue::M,
    Residue::K,
    Residue::Y,
    Residue::L,
    Residue::L,
    Residue::P,
    Residue::T,
    Residue::A,
    Residue::A,
    Residue::A,
    Residue::G,
    Residue::L,
    Residue::L,
    Residue::L,
    Residue::L,
    Residue::A,
    Residue::A,
    Residue::Q,
    Residue::P,
    Residue::A,
    Residue::M,
    Residue::A,
];
/// Canonical *E. coli* `OmpA` 21-aa periplasmic leader (cleaves after `TVAQA`).
const OMPA_LEADER: [Residue; 21] = [
    Residue::M,
    Residue::K,
    Residue::K,
    Residue::T,
    Residue::A,
    Residue::I,
    Residue::A,
    Residue::I,
    Residue::A,
    Residue::V,
    Residue::A,
    Residue::L,
    Residue::A,
    Residue::G,
    Residue::F,
    Residue::A,
    Residue::T,
    Residue::V,
    Residue::A,
    Residue::Q,
    Residue::A,
];
/// Canonical *S. cerevisiae* `MFα1` 19-aa pre-signal (`MRFPSIFTAVLFAASSALA`).
const MF_ALPHA_PRE_SIGNAL: [Residue; 19] = [
    Residue::M,
    Residue::R,
    Residue::F,
    Residue::P,
    Residue::S,
    Residue::I,
    Residue::F,
    Residue::T,
    Residue::A,
    Residue::V,
    Residue::L,
    Residue::F,
    Residue::A,
    Residue::A,
    Residue::S,
    Residue::S,
    Residue::A,
    Residue::L,
    Residue::A,
];
/// Conserved 64-aa core of the *S. cerevisiae* `MFα1` pro-peptide immediately preceding Kex2 `KR`
/// (residues `20..=83`, spanning the three ER-chaperone N-glycosylation sites `[23, 57, 67]`).
const MF_ALPHA_PRO_CORE: [Residue; 64] = [
    Residue::A,
    Residue::P,
    Residue::V,
    Residue::N,
    Residue::T,
    Residue::T,
    Residue::T,
    Residue::E,
    Residue::D,
    Residue::E,
    Residue::T,
    Residue::A,
    Residue::Q,
    Residue::I,
    Residue::P,
    Residue::A,
    Residue::E,
    Residue::A,
    Residue::V,
    Residue::I,
    Residue::G,
    Residue::Y,
    Residue::S,
    Residue::D,
    Residue::L,
    Residue::E,
    Residue::G,
    Residue::D,
    Residue::F,
    Residue::D,
    Residue::V,
    Residue::A,
    Residue::V,
    Residue::L,
    Residue::P,
    Residue::F,
    Residue::S,
    Residue::N,
    Residue::S,
    Residue::T,
    Residue::N,
    Residue::N,
    Residue::G,
    Residue::L,
    Residue::L,
    Residue::F,
    Residue::I,
    Residue::N,
    Residue::T,
    Residue::T,
    Residue::I,
    Residue::A,
    Residue::S,
    Residue::I,
    Residue::A,
    Residue::A,
    Residue::K,
    Residue::E,
    Residue::E,
    Residue::G,
    Residue::V,
    Residue::S,
    Residue::L,
    Residue::E,
];
/// Native *S. cerevisiae* `MFα1` (`P01149`) mature pheromone repeat (`WHWLQLKPGQPMY`), used to
/// keep full-length native `MFα1` verbatim while stripping recombinant `MFα-Cargo` prepro leaders.
const NATIVE_MF_ALPHA_PHEROMONE_REPEAT: [Residue; 13] = [
    Residue::W,
    Residue::H,
    Residue::W,
    Residue::L,
    Residue::Q,
    Residue::L,
    Residue::K,
    Residue::P,
    Residue::G,
    Residue::Q,
    Residue::P,
    Residue::M,
    Residue::Y,
];

/// Closed 1-byte classification of canonical recombinant expression secretion leaders
/// (`size_of::<ExpressionLeaderKind>() == 1`, `size_of::<Option<ExpressionLeaderKind>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ExpressionLeaderKind {
    /// Baculovirus *`AcMNPV`* gp67/gp64 secretion leader (`38 aa`, cleaves after `SAFA`).
    Gp67 = 1,
    /// Honeybee (*Apis mellifera*) melittin secretion leader (`21 aa`, cleaves after `SYIYA`).
    HoneybeeMelittin = 2,
    /// Murine immunoglobulin $\kappa$-chain (`IgK`) mammalian secretion leader (`20 aa`, cleaves after `PGSTG`).
    IgK = 3,
    /// *Erwinia carotovora* `pelB` *E. coli* periplasmic leader (`22 aa`, cleaves after `QPAMA`).
    PelB = 4,
    /// *E. coli* `OmpA` periplasmic leader (`21 aa`, cleaves after `TVAQA`).
    OmpA = 5,
    /// Yeast *S. cerevisiae* `MFα1` prepro secretion leader (`85 aa` Kex2 `KR` or `89 aa` Kex2+Ste13 `KREAEA`).
    YeastMfAlphaPrepro = 6,
    /// Human `CD33` mammalian secretion leader (`16 aa`, `MPLLLLLPLLWAGALA`).
    Cd33 = 7,
    /// Human `IL-2` mammalian secretion leader (`20 aa`, `MYRMQLLSCIALSLALVTNS`).
    Il2 = 8,
    /// Human Serum Albumin (`HSA`) mammalian secretion leader (`18 aa`, `MKWVTFISLLFLFSSAYS`, cleaves after `SAYS`).
    HumanSerumAlbumin = 9,
}

const _: () = assert!(core::mem::size_of::<ExpressionLeaderKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExpressionLeaderKind>>() == 1);

impl ExpressionLeaderKind {
    /// Human-readable canonical display label for diagnostic prose and tests.
    #[inline]
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Gp67 => "baculovirus gp67",
            Self::HoneybeeMelittin => "honeybee melittin",
            Self::IgK => "mammalian IgK",
            Self::PelB => "E. coli pelB",
            Self::OmpA => "E. coli OmpA",
            Self::YeastMfAlphaPrepro => "yeast MFα prepro (Kex2/Ste13)",
            Self::Cd33 => "mammalian CD33",
            Self::Il2 => "mammalian IL-2",
            Self::HumanSerumAlbumin => "mammalian Human Serum Albumin (HSA)",
        }
    }

    /// Canonical target expression host for this recombinant secretion leader (`P1-1`).
    #[inline]
    #[must_use]
    pub const fn expected_host(self) -> ExpressionHost {
        match self {
            Self::PelB | Self::OmpA => ExpressionHost::EColi,
            Self::IgK | Self::Cd33 | Self::Il2 | Self::HumanSerumAlbumin => {
                ExpressionHost::Mammalian
            }
            Self::Gp67 | Self::HoneybeeMelittin => ExpressionHost::Insect,
            Self::YeastMfAlphaPrepro => ExpressionHost::Yeast,
        }
    }

    /// Single-authority host-incompatibility predicate shared across Stage-1 cleavage,
    /// pre-novelty core spans, and Stage-4 diagnostics (`INV-W14B-HOST-LEADER-NO-CLEAVE-4`).
    #[inline]
    #[must_use]
    pub const fn is_incompatible_with_host(self, host: Option<ExpressionHost>) -> bool {
        match host {
            Some(h) => (h as u8) != (self.expected_host() as u8),
            None => false,
        }
    }

    /// Endogenous host proteolytic processing mechanism label for mature cleavage reporting (`P1-1`).
    #[inline]
    #[must_use]
    pub const fn cleavage_mechanism_label(self) -> &'static str {
        match self {
            Self::YeastMfAlphaPrepro => "Kex2 / Ste13 (trans-Golgi)",
            Self::Gp67
            | Self::HoneybeeMelittin
            | Self::IgK
            | Self::Cd33
            | Self::Il2
            | Self::HumanSerumAlbumin
            | Self::PelB
            | Self::OmpA => "Signal peptidase I",
        }
    }

    /// Recommended canonical secretion leader examples for `host` in diagnostic remediations.
    #[inline]
    #[must_use]
    pub const fn recommended_leaders_for_host(host: ExpressionHost) -> &'static str {
        match host {
            ExpressionHost::EColi => "pelB or OmpA",
            ExpressionHost::Mammalian => "IgK, CD33, IL-2, or Human Serum Albumin SP",
            ExpressionHost::Insect => "baculovirus gp67 or honeybee melittin",
            ExpressionHost::Yeast => "yeast MFα prepro (Kex2/Ste13)",
        }
    }
}

/// Deterministic match descriptor for a canonical recombinant expression secretion leader.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalExpressionLeaderHit {
    pub kind: ExpressionLeaderKind,
    /// 1-based inclusive end of the full proteolytically processed leader (0-based mature cargo start).
    pub cleavage_end: u16,
    /// 1-based inclusive end of the ER/periplasmic pre-signal (`19` for `MFα1`; equals `cleavage_end` for single-step leaders).
    pub pre_signal_end: u16,
    /// `true` iff a Ste13 dipeptidyl aminopeptidase A `(EA){1..=3}` spacer immediately follows Kex2 `KR`.
    pub has_ste13_spacer: bool,
}

/// Matches the *S. cerevisiae* `MFα1` prepro secretion leader (19-aa pre-signal + 64-aa conserved
/// pro-peptide core + Kex2 `KR` within `0..=4` aa + optional Ste13 `(EA){1..=3}` repeats).
fn match_yeast_mf_alpha_prepro(residues: &[Residue]) -> Option<CanonicalExpressionLeaderHit> {
    const PRE_LEN: usize = MF_ALPHA_PRE_SIGNAL.len();
    const PRO_LEN: usize = MF_ALPHA_PRO_CORE.len();
    const MIN_LEN: usize = PRE_LEN + PRO_LEN + 2; // 85 aa (pre + pro + Kex2 KR)
    const MAX_PRE_MISMATCHES: usize = 2;
    const MIN_PRO_MATCHES: usize = 55; // >= 85.9% identity across 64-aa conserved pro core
    const MAX_KEX2_SPACER: usize = 4;
    const MAX_STE13_REPEATS: usize = 3;

    if residues.len() < MIN_LEN || residues[0] != Residue::M {
        return None;
    }
    let pre_mismatches = residues[..PRE_LEN]
        .iter()
        .zip(MF_ALPHA_PRE_SIGNAL.iter())
        .filter(|&(a, b)| a != b)
        .count();
    if pre_mismatches > MAX_PRE_MISMATCHES
        || !matches!(residues[PRE_LEN - 3], Residue::A | Residue::S)
        || residues[PRE_LEN - 2] != Residue::L
        || residues[PRE_LEN - 1] != Residue::A
    {
        return None;
    }
    let pro_matches = residues[PRE_LEN..(PRE_LEN + PRO_LEN)]
        .iter()
        .zip(MF_ALPHA_PRO_CORE.iter())
        .filter(|&(a, b)| a == b)
        .count();
    if pro_matches < MIN_PRO_MATCHES {
        return None;
    }
    let kex2_search_start = PRE_LEN + PRO_LEN;
    let kex2_search_end =
        (kex2_search_start + MAX_KEX2_SPACER).min(residues.len().saturating_sub(2));
    let mut kex2_end: Option<usize> = None;
    for pos in kex2_search_start..=kex2_search_end {
        if residues[pos] == Residue::K && residues[pos + 1] == Residue::R {
            kex2_end = Some(pos + 2);
            break;
        }
    }
    let mut end0 = kex2_end?;
    let mut ste13_repeats = 0usize;
    while ste13_repeats < MAX_STE13_REPEATS
        && end0 + 2 <= residues.len()
        && residues[end0] == Residue::E
        && residues[end0 + 1] == Residue::A
    {
        end0 += 2;
        ste13_repeats += 1;
    }
    let cleavage_end = u16::try_from(end0).ok()?;
    Some(CanonicalExpressionLeaderHit {
        kind: ExpressionLeaderKind::YeastMfAlphaPrepro,
        cleavage_end,
        pre_signal_end: 19,
        has_ste13_spacer: ste13_repeats > 0,
    })
}

/// Pure, zero-allocation $O(1)$-bounded (`<= 96 aa`) prefix recognizer for canonical recombinant
/// expression secretion leaders (`gp67`, honeybee melittin, `IgK`, `pelB`, `OmpA`, and yeast
/// `MFα1` prepro Kex2/Ste13) operating completely outside SignalP-HMM (`INV-1`, `INV-2`).
#[must_use]
pub fn detect_canonical_expression_leader(
    residues: &[Residue],
) -> Option<CanonicalExpressionLeaderHit> {
    if residues.len() >= GP67_LEADER.len()
        && residues[0] == Residue::M
        && residues[34..38] == GP67_LEADER[34..38]
        && residues[..34]
            .iter()
            .zip(GP67_LEADER[..34].iter())
            .filter(|&(a, b)| a != b)
            .count()
            <= 1
    {
        return Some(CanonicalExpressionLeaderHit {
            kind: ExpressionLeaderKind::Gp67,
            cleavage_end: 38,
            pre_signal_end: 38,
            has_ste13_spacer: false,
        });
    }
    if matches_prefix(residues, &MELITTIN_LEADER) {
        return Some(CanonicalExpressionLeaderHit {
            kind: ExpressionLeaderKind::HoneybeeMelittin,
            cleavage_end: 21,
            pre_signal_end: 21,
            has_ste13_spacer: false,
        });
    }
    if matches_prefix(residues, &IGK_LEADER) {
        return Some(CanonicalExpressionLeaderHit {
            kind: ExpressionLeaderKind::IgK,
            cleavage_end: 20,
            pre_signal_end: 20,
            has_ste13_spacer: false,
        });
    }
    if matches_prefix(residues, &CD33_LEADER) {
        return Some(CanonicalExpressionLeaderHit {
            kind: ExpressionLeaderKind::Cd33,
            cleavage_end: 16,
            pre_signal_end: 16,
            has_ste13_spacer: false,
        });
    }
    if matches_prefix(residues, &IL2_LEADER) {
        return Some(CanonicalExpressionLeaderHit {
            kind: ExpressionLeaderKind::Il2,
            cleavage_end: 20,
            pre_signal_end: 20,
            has_ste13_spacer: false,
        });
    }
    if matches_prefix(residues, &HSA_LEADER) {
        return Some(CanonicalExpressionLeaderHit {
            kind: ExpressionLeaderKind::HumanSerumAlbumin,
            cleavage_end: 18,
            pre_signal_end: 18,
            has_ste13_spacer: false,
        });
    }
    if matches_prefix(residues, &PELB_LEADER) {
        return Some(CanonicalExpressionLeaderHit {
            kind: ExpressionLeaderKind::PelB,
            cleavage_end: 22,
            pre_signal_end: 22,
            has_ste13_spacer: false,
        });
    }
    if matches_prefix(residues, &OMPA_LEADER) {
        return Some(CanonicalExpressionLeaderHit {
            kind: ExpressionLeaderKind::OmpA,
            cleavage_end: 21,
            pre_signal_end: 21,
            has_ste13_spacer: false,
        });
    }
    match_yeast_mf_alpha_prepro(residues)
}

/// Closed classification of a canonical recombinant expression leader prefix check against the
/// [`MIN_MATURE_CORE_LEN`] (`12 aa`) post-cleavage mature-cargo requirement (`INV-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CanonicalLeaderCoreMatch {
    /// Prefix does not match any canonical recombinant expression leader; fall through to SignalP-HMM.
    NotMatched,
    /// Prefix matches a canonical leader with `>= MIN_MATURE_CORE_LEN` downstream cargo residues.
    MatchedWithCore(CanonicalExpressionLeaderHit),
    /// Prefix is a bare or short-cargo (`< MIN_MATURE_CORE_LEN`) canonical leader; suppress SP
    /// cleavage without falling through to partial internal SignalP-HMM cuts.
    MatchedBareWithoutCore,
}

#[inline]
fn classify_canonical_expression_leader(residues: &[Residue]) -> CanonicalLeaderCoreMatch {
    match detect_canonical_expression_leader(residues) {
        None => CanonicalLeaderCoreMatch::NotMatched,
        Some(hit) => {
            if residues.len().saturating_sub(usize::from(hit.cleavage_end)) >= MIN_MATURE_CORE_LEN {
                CanonicalLeaderCoreMatch::MatchedWithCore(hit)
            } else {
                CanonicalLeaderCoreMatch::MatchedBareWithoutCore
            }
        }
    }
}

/// Detects a canonical recombinant expression leader (`gp67`, honeybee melittin, `IgK`, `pelB`,
/// `OmpA`, or yeast `MFα` prepro) strictly when at least [`MIN_MATURE_CORE_LEN`] (`12 aa`) of
/// downstream mature cargo remains after cleavage (`INV-2`).
#[must_use]
pub fn detect_canonical_expression_leader_with_core(
    residues: &[Residue],
) -> Option<CanonicalExpressionLeaderHit> {
    match classify_canonical_expression_leader(residues) {
        CanonicalLeaderCoreMatch::MatchedWithCore(hit) => Some(hit),
        CanonicalLeaderCoreMatch::NotMatched | CanonicalLeaderCoreMatch::MatchedBareWithoutCore => {
            None
        }
    }
}

/// Returns the 0-based mature cargo start offset (`85` or `89` aa) strictly when `residues`
/// carries a recombinant (non-native) *S. cerevisiae* `MFα` prepro leader (not followed by the
/// native `MFα1` pheromone repeat `WHWLQLKPGQPMY`) with `>= MIN_MATURE_CORE_LEN` (`12 aa`) of
/// downstream cargo.
#[must_use]
pub fn recombinant_mf_alpha_cargo_strip_offset(residues: &[Residue]) -> Option<usize> {
    let hit = detect_canonical_expression_leader_with_core(residues)?;
    if hit.kind != ExpressionLeaderKind::YeastMfAlphaPrepro {
        return None;
    }
    let off = usize::from(hit.cleavage_end);
    if matches_prefix(&residues[off..], &NATIVE_MF_ALPHA_PHEROMONE_REPEAT) {
        return None;
    }
    Some(off)
}

/// Single-source construct-level N-terminal signal-peptide cleavage end resolver combining
/// canonical recombinant expression leaders with `resolve_signal_peptide_residues`, honoring
/// intact-N-terminus gating and curated-negative overrides without mutating SignalP-HMM (`INV-2`).
#[must_use]
pub fn resolve_construct_sp_cleavage_end(
    slice: PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> Option<u16> {
    if !slice.termini().has_intact_n_term()
        || matches!(
            sp_override,
            SignalPeptideOverride::Curated {
                has_signal_peptide: false,
                ..
            }
        )
    {
        return None;
    }
    match classify_canonical_expression_leader(slice.residues()) {
        CanonicalLeaderCoreMatch::MatchedWithCore(leader) => return Some(leader.cleavage_end),
        CanonicalLeaderCoreMatch::MatchedBareWithoutCore => return None,
        CanonicalLeaderCoreMatch::NotMatched => {}
    }
    let resolved = resolve_signal_peptide_residues(slice, sp_override);
    (resolved.cleavage_end > 0).then_some(resolved.cleavage_end)
}

/// Single-source construct-level boolean secretory signal-peptide presence resolver preserving
/// `INV-CMM-3` for unlocalized curated SPs (`Curated { has_signal_peptide: true, cleavage_end: None }`)
/// alongside canonical recombinant expression leaders (`INV-2`).
#[must_use]
pub fn has_construct_signal_peptide(
    slice: PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> bool {
    if !slice.termini().has_intact_n_term()
        || matches!(
            sp_override,
            SignalPeptideOverride::Curated {
                has_signal_peptide: false,
                ..
            }
        )
    {
        return false;
    }
    match classify_canonical_expression_leader(slice.residues()) {
        CanonicalLeaderCoreMatch::MatchedWithCore(_) => true,
        CanonicalLeaderCoreMatch::MatchedBareWithoutCore => false,
        CanonicalLeaderCoreMatch::NotMatched => {
            resolve_signal_peptide_residues(slice, sp_override).has_signal_peptide
        }
    }
}

/// Closed 1-byte terminal placement tag for [`DetectedTerminalTagDto`] and [`BlockedProteaseSiteDto`]
/// (`size_of::<Option<TagTerminus>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TagTerminus {
    NTerm = 1,
    CTerm = 2,
}

const _: () = assert!(core::mem::size_of::<TagTerminus>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TagTerminus>>() == 1);

impl TagTerminus {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NTerm => "n_term",
            Self::CTerm => "c_term",
        }
    }

    #[inline]
    #[must_use]
    pub const fn display_prefix(self) -> &'static str {
        match self {
            Self::NTerm => "N-term",
            Self::CTerm => "C-term",
        }
    }
}

/// Closed 1-byte classification of terminal affinity/epitope tags, secretory signal peptides, and
/// large solubility/purification fusion partners (`size_of::<Option<TerminalTagKind>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TerminalTagKind {
    HisTag = 1,
    StrepTagIi = 2,
    TwinStrep = 3,
    Flag = 4,
    ThreeXFlag = 5,
    Myc = 6,
    Ha = 7,
    AviTag = 8,
    SpyTag = 9,
    CTag = 10,
    SignalPeptide = 11,
    Mbp = 12,
    Sumo = 13,
    Gst = 14,
    TrxA = 15,
    NusA = 16,
    Gb1 = 17,
    Zz = 18,
    DsbA = 19,
    DsbC = 20,
    HaloTag = 21,
    Snap = 22,
    SpyCatcher = 23,
}

const _: () = assert!(core::mem::size_of::<TerminalTagKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TerminalTagKind>>() == 1);

impl TerminalTagKind {
    /// Human-readable canonical display label for diagnostic prose and CLI summaries.
    #[inline]
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::HisTag => "His-tag",
            Self::StrepTagIi => "Strep-tag II",
            Self::TwinStrep => "Twin-Strep",
            Self::Flag => "FLAG",
            Self::ThreeXFlag => "3xFLAG",
            Self::Myc => "Myc",
            Self::Ha => "HA",
            Self::AviTag => "AviTag",
            Self::SpyTag => "SpyTag",
            Self::CTag => "C-tag",
            Self::SignalPeptide => "Signal peptide",
            Self::Mbp => "MBP",
            Self::Sumo => "SUMO",
            Self::Gst => "GST",
            Self::TrxA => "TrxA",
            Self::NusA => "NusA",
            Self::Gb1 => "GB1",
            Self::Zz => "ZZ",
            Self::DsbA => "DsbA",
            Self::DsbC => "DsbC",
            Self::HaloTag => "HaloTag",
            Self::Snap => "SNAP",
            Self::SpyCatcher => "SpyCatcher",
        }
    }

    /// Returns `true` iff this tag is a short synthetic affinity/epitope tag (excluding signal
    /// peptides and large solubility fusion partners).
    #[inline]
    #[must_use]
    pub const fn is_affinity_or_epitope_tag(self) -> bool {
        matches!(
            self,
            Self::HisTag
                | Self::StrepTagIi
                | Self::TwinStrep
                | Self::Flag
                | Self::ThreeXFlag
                | Self::Myc
                | Self::Ha
                | Self::AviTag
                | Self::SpyTag
                | Self::CTag
        )
    }

    /// Returns `true` iff this tag is a canonical solubility-enhancing fusion partner
    /// (`MBP`, `SUMO`, `GST`, `TrxA`, `NusA`, `GB1`, `ZZ`, `DsbA`, `DsbC`).
    #[inline]
    #[must_use]
    pub const fn is_solubility_enhancer(self) -> bool {
        matches!(
            self,
            Self::Mbp
                | Self::Sumo
                | Self::Gst
                | Self::TrxA
                | Self::NusA
                | Self::Gb1
                | Self::Zz
                | Self::DsbA
                | Self::DsbC
        )
    }
}

/// Structured terminal affinity/fusion/signal-peptide tag span in expressed-construct 1-based
/// coordinates (`INV-SEAM-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DetectedTerminalTagDto {
    pub kind: TerminalTagKind,
    pub terminus: TagTerminus,
    pub span: ConstructSpan1,
}

impl DetectedTerminalTagDto {
    /// Formats a human-readable display string (e.g., `"N-term His-tag"`, `"Signal peptide (1..18)"`).
    #[must_use]
    pub fn display_string(self) -> String {
        if self.kind == TerminalTagKind::SignalPeptide {
            format!(
                "Signal peptide ({}..{})",
                self.span.start_1based(),
                self.span.end_1based()
            )
        } else {
            format!(
                "{} {}",
                self.terminus.display_prefix(),
                self.kind.display_label()
            )
        }
    }
}

/// Structured sterically blocked site-specific protease motif (`P1' == Pro`, `INV-SEAM-4`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BlockedProteaseSiteDto {
    pub label: String,
    pub terminus: TagTerminus,
    pub motif_span: ConstructSpan1,
    pub p1_prime: Residue,
}

/// Closed 3-state site-specific protease scan status at one construct terminus (`INV-SEAM-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ProteaseSiteStatus {
    #[default]
    None,
    Cleavable(ProteaseCutHit),
    Blocked {
        label: &'static str,
        motif_span: ConstructSpan1,
        p1_prime: Residue,
    },
}

impl ProteaseSiteStatus {
    #[inline]
    #[must_use]
    pub const fn cleavable(self) -> Option<ProteaseCutHit> {
        match self {
            Self::Cleavable(hit) => Some(hit),
            Self::None | Self::Blocked { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn blocked(self) -> Option<(&'static str, ConstructSpan1, Residue)> {
        match self {
            Self::Blocked {
                label,
                motif_span,
                p1_prime,
            } => Some((label, motif_span, p1_prime)),
            Self::None | Self::Cleavable(_) => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_cleavable(self) -> bool {
        matches!(self, Self::Cleavable(_))
    }

    #[inline]
    #[must_use]
    pub const fn is_blocked(self) -> bool {
        matches!(self, Self::Blocked { .. })
    }
}

/// Single-source tag-aware N-terminal signal-peptide localization shared across `soluble_crop.rs`
/// and `developability/mod.rs` (`INV-SEAM-4`, guaranteeing `pvault-audit` and `workbench-wasm` parity).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LocalizedSignalPeptide {
    #[default]
    Absent,
    /// Native leading secretory signal peptide starting at residue 1 (`1..=sp_end`).
    NativeLeading { span: ConstructSpan1 },
    /// Secretory signal peptide displaced behind an N-terminal affinity tag cassette
    /// (`sp_span.start_1based() == tag_end.get() + 1 > 1`).
    MisorderedBehindTag {
        tag_end: ConstructPos1,
        sp_span: ConstructSpan1,
    },
}

impl LocalizedSignalPeptide {
    #[inline]
    #[must_use]
    pub const fn span(self) -> Option<ConstructSpan1> {
        match self {
            Self::Absent => None,
            Self::NativeLeading { span } | Self::MisorderedBehindTag { sp_span: span, .. } => {
                Some(span)
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn cleavage_end(self) -> Option<u16> {
        match self.span() {
            Some(span) => Some(span.end_1based()),
            None => None,
        }
    }
}

const LONG_UNAMBIGUOUS_TAG_MOTIFS: [(TerminalTagKind, &[Residue]); 8] = [
    (TerminalTagKind::ThreeXFlag, &THREE_X_FLAG_MOTIF),
    (TerminalTagKind::Flag, &FLAG_TAG_MOTIF),
    (TerminalTagKind::Myc, &MYC_TAG_MOTIF),
    (TerminalTagKind::Ha, &HA_TAG_MOTIF),
    (TerminalTagKind::AviTag, &AVITAG_MOTIF),
    (TerminalTagKind::SpyTag, &SPYTAG003_MOTIF),
    (TerminalTagKind::SpyTag, &SPYTAG002_MOTIF),
    (TerminalTagKind::SpyTag, &SPYTAG001_MOTIF),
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

/// Closed 1-byte classifier of a 1-aa N-terminal protease `P1'` scar immediately following a
/// stripped N-terminal engineering cassette (`INV-CORE-UNIFIED-PIPELINE-7`, `P0-1`).
///
/// Enables exact-member lookup, `SeqHash64` 3D template probing, and shallow-cluster stabilization
/// to probe `&residues[1..]` cleanly while keeping physical `mature_span` (and MW/pI/charge/N-degron)
/// anchored at the true post-cleavage residue.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NProteaseP1PrimeScar {
    /// No 1-aa N-terminal protease `P1'` scar remains at `residues[start]`.
    #[default]
    None = 1,
    /// Stripped blocked N-terminal protease motif whose blocking `P1' == Pro` residue sits at `residues[start]`.
    BlockedPro = 2,
    /// Stripped cleavable N-terminal protease motif whose non-consumed `P1'` residue (e.g. TEV `ENLYFQ↓R`)
    /// sits at `residues[start]` (`n_synthetic_end == scissile_cut == motif_recognition_end`).
    CleavableNonGs = 3,
}

const _: () = assert!(core::mem::size_of::<NProteaseP1PrimeScar>() == 1);
const _: () = assert!(core::mem::size_of::<Option<NProteaseP1PrimeScar>>() == 1);

impl NProteaseP1PrimeScar {
    /// Returns `true` iff a 1-aa `P1'` scar (blocked or cleavable non-`G/S`) sits at `start`.
    #[inline]
    #[must_use]
    pub const fn is_present(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Zero-based homology/3D search cargo slice bounds stripped of both cleavable and sterically
/// blocked (`P1' == Pro`) terminal affinity/protease cassettes (`P0-1`), leaving the expressed
/// construct's physical `mature_span` and `BLOCKED_PROTEASE_CLEAVAGE_SITE` untouched.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SearchCargoBounds {
    /// `0`-based inclusive start index of the search cargo inside full `residues`.
    pub start: usize,
    /// `0`-based exclusive end index of the search cargo inside full `residues`.
    pub end: usize,
    /// Classification of any 1-aa N-terminal protease `P1'` scar at `residues[start]`.
    pub n_p1_prime_scar: NProteaseP1PrimeScar,
}

/// Deterministic N- and C-terminal engineering cassette scan result.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TerminalCassetteScan {
    /// Detected affinity/epitope tags in N-to-C order with exact expressed-construct coordinates.
    pub detected_tags: Vec<DetectedTerminalTagDto>,
    /// Innermost N-terminal site-specific protease status (`None`, `Cleavable`, or `Blocked`).
    pub n_protease: ProteaseSiteStatus,
    /// Innermost C-terminal site-specific protease status (`None`, `Cleavable`, or `Blocked`).
    pub c_protease: ProteaseSiteStatus,
    /// `0`-based start of the biological target core (`0` when no synthetic N-cassette is present).
    pub n_synthetic_end: usize,
    /// `0`-based exclusive end of the biological target core (`residues.len()` when no synthetic C-cassette is present).
    pub c_synthetic_start: usize,
    /// Site-specific N-terminal protease detected on a bare tag-only expression cassette whose
    /// remaining downstream sequence is `< MIN_MATURE_CORE_LEN` (`12 aa`), preserved so diagnostics
    /// never contradict `@thrombin_site`/`@tev_site` by claiming "no enzymatic cleavage site".
    pub bare_cassette_protease_site: Option<&'static str>,
    /// Detected canonical recombinant expression secretion leader (`gp67`, melittin, `IgK`,
    /// `pelB`, `OmpA`, or yeast `MFα` prepro), if present (`None` for HMM-only or leaderless chains).
    pub canonical_leader: Option<ExpressionLeaderKind>,
}

impl TerminalCassetteScan {
    /// Returns homology/3D search cargo bounds (`start..end`) that strip through BOTH `Cleavable`
    /// and `Blocked` (`P1' == Pro`) N/C protease motifs plus adjacent affinity tags and `{G,S}`
    /// spacers (`P0-1`), while falling back to `0..residues.len()` if fewer than
    /// [`MIN_MATURE_CORE_LEN`] residues remain.
    #[must_use]
    pub fn search_cargo_bounds(&self, residues: &[Residue]) -> SearchCargoBounds {
        let seq_len = residues.len();
        let (n_start, n_p1_prime_scar) = if let Some((_, motif_span, _)) = self.n_protease.blocked()
        {
            let blk_end = usize::from(motif_span.end_1based()).min(seq_len);
            if blk_end > self.n_synthetic_end {
                (blk_end, NProteaseP1PrimeScar::BlockedPro)
            } else {
                (
                    self.n_synthetic_end.min(seq_len),
                    NProteaseP1PrimeScar::None,
                )
            }
        } else if let Some(cleavable) = self.n_protease.cleavable()
            && self.n_synthetic_end == cleavable.scissile_cut
            && cleavable.motif_recognition_end == cleavable.scissile_cut
            && self.n_synthetic_end < seq_len
        {
            (
                self.n_synthetic_end.min(seq_len),
                NProteaseP1PrimeScar::CleavableNonGs,
            )
        } else {
            (
                self.n_synthetic_end.min(seq_len),
                NProteaseP1PrimeScar::None,
            )
        };
        let c_end = if let Some((_, motif_span, _)) = self.c_protease.blocked() {
            let blk_start = usize::from(motif_span.start_1based())
                .saturating_sub(1)
                .min(seq_len);
            let min_c_start = n_start.saturating_add(MIN_MATURE_CORE_LEN);
            let trimmed = trim_c_junction_gs_spacer(residues, blk_start, min_c_start);
            self.c_synthetic_start.min(trimmed).min(seq_len)
        } else {
            self.c_synthetic_start.min(seq_len)
        };
        if c_end.saturating_sub(n_start) < MIN_MATURE_CORE_LEN {
            SearchCargoBounds {
                start: 0,
                end: seq_len,
                n_p1_prime_scar: NProteaseP1PrimeScar::None,
            }
        } else {
            SearchCargoBounds {
                start: n_start,
                end: c_end,
                n_p1_prime_scar,
            }
        }
    }
}

#[derive(Copy, Clone)]
struct CandidateTagSpan {
    kind: TerminalTagKind,
    start: usize,
    end: usize,
    is_poly_his: bool,
}

impl CandidateTagSpan {
    fn to_detected_dto(self, terminus: TagTerminus) -> Option<DetectedTerminalTagDto> {
        let s1 = u16::try_from(self.start.saturating_add(1)).ok()?;
        let e1 = u16::try_from(self.end).ok()?;
        let span = ConstructSpan1::from_raw_1based(s1, e1)?;
        Some(DetectedTerminalTagDto {
            kind: self.kind,
            terminus,
            span,
        })
    }
}

/// Uniform `>= 2`-residue `{G, S}` N-terminal junction spacer trimmer (`INV-SEAM-3`).
///
/// Advances past `2..=MAX_JUNCTION_GS_LINKER` consecutive `{G, S}` residues immediately after an
/// uncleaved N-terminal tag while preserving `>= min_remaining` downstream residues and NEVER
/// stripping an isolated single target-protein `G` or `S` (e.g., `MDYKDDDDK` + `SKGEELFT...`).
#[inline]
fn trim_n_junction_gs_spacer(residues: &[Residue], tag_end: usize, min_remaining: usize) -> usize {
    let seq_len = residues.len();
    let max_end = tag_end
        .saturating_add(MAX_JUNCTION_GS_LINKER)
        .min(seq_len.saturating_sub(min_remaining));
    let mut cursor = tag_end;
    while cursor < max_end && matches!(residues[cursor], Residue::G | Residue::S) {
        cursor += 1;
    }
    if cursor.saturating_sub(tag_end) >= 2 {
        cursor
    } else {
        tag_end
    }
}

/// Uniform C-terminal `{G, S}` junction spacer trimmer (`INV-SEAM-3`, `INV-W7-5`).
///
/// Trims `>= 3` consecutive `{G, S}` residues (e.g., `GGS`, `GGGS`, `GGGGS`, `GSGS`, `GSSG`) OR
/// a mixed 2-residue `{G, S}` spacer (`GS` / `SG`), while preserving native 2-residue C-terminal
/// homodipeptides such as Ubiquitin's native C-terminal `GG` (`...LRLRGG`).
#[inline]
fn trim_c_junction_gs_spacer(residues: &[Residue], tag_start: usize, min_floor: usize) -> usize {
    let gs_floor = tag_start
        .saturating_sub(MAX_JUNCTION_GS_LINKER)
        .max(min_floor);
    let mut cursor = tag_start;
    let mut has_g = false;
    let mut has_s = false;
    while cursor > gs_floor && matches!(residues[cursor - 1], Residue::G | Residue::S) {
        cursor -= 1;
        if residues[cursor] == Residue::G {
            has_g = true;
        } else {
            has_s = true;
        }
    }
    let run_len = tag_start.saturating_sub(cursor);
    if run_len >= 3 || (run_len == 2 && has_g && has_s) {
        cursor
    } else {
        tag_start
    }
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
                    kind: TerminalTagKind::TwinStrep,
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
                    kind: TerminalTagKind::StrepTagIi,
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
    for (kind, pat) in LONG_UNAMBIGUOUS_TAG_MOTIFS {
        for pos in 0..win.len() {
            if matches_prefix(&win[pos..], pat) {
                let abs_s = win_start + pos;
                let abs_e = abs_s + pat.len();
                if !overlaps_any(&cands, abs_s, abs_e) {
                    cands.push(CandidateTagSpan {
                        kind,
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
                        kind: TerminalTagKind::HisTag,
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
                kind: TerminalTagKind::CTag,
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
        let anchored_after_sp = anchor_base > 0
            && cand.start >= anchor_base
            && cand.start <= anchor_base + MAX_INTRA_CASSETTE_POLYLINKER;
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

/// Closed 1-byte classifier of all 8 catalogued site-specific proteases (`P1-2`,
/// `size_of::<ProteaseKind>() == 1`, `size_of::<Option<ProteaseKind>>() == 1`).
///
/// Single source of truth for canonical display labels and `P1'`/`P2'` blocking rules across
/// N-terminal cassettes, C-terminal cassettes, and large-fusion junctions.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProteaseKind {
    /// Tobacco Etch Virus protease (`ENLYFQ|X`, MEROPS `C04.004`; blocked by `P` at `P1'`).
    Tev = 1,
    /// Human Rhinovirus 3C / `PreScission` protease (`LEVLFQ|GP`, MEROPS `C03.011`; blocked by
    /// `P1' == P` or non-canonical `P1' != G` with `P2' == P`, Cordingley et al. 1990).
    Hrv3c = 2,
    /// Thrombin (`LVPR|GS`, MEROPS `S01.217`).
    Thrombin = 3,
    /// Factor Xa (`I[ED]GR|X`, MEROPS `S01.216`; blocked by `P` or `R` at `P1'`).
    FactorXa = 4,
    /// Enterokinase (`DDDDK|X`, MEROPS `S01.156`; blocked by `P` at `P1'`, excluded inside `FLAG`).
    Enterokinase = 5,
    /// Engineered `WELQut` protease (`WELQ|X`; blocked by `P` at `P1'`).
    Welqut = 6,
    /// Yeast SUMO protease Ulp1 / SENP1 (`...GG|X`, MEROPS `C48.001`; blocked by `P` at `P1'`).
    Ulp1Sumo = 7,
    /// *S. aureus* Sortase A transpeptidase (`LPxT|G`, MEROPS `C60.001`).
    SortaseA = 8,
}

const _: () = assert!(core::mem::size_of::<ProteaseKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ProteaseKind>>() == 1);

impl ProteaseKind {
    /// Complete ordered list of all 8 catalogued site-specific proteases.
    pub const ALL: [Self; 8] = [
        Self::Tev,
        Self::Hrv3c,
        Self::Thrombin,
        Self::FactorXa,
        Self::Enterokinase,
        Self::Welqut,
        Self::Ulp1Sumo,
        Self::SortaseA,
    ];

    /// Canonical wire/display label for this protease.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tev => "TEV (ENLYFQ↓X)",
            Self::Hrv3c => "HRV-3C (LEVLFQ↓GP)",
            Self::Thrombin => "Thrombin (LVPR↓GS)",
            Self::FactorXa => "Factor Xa (IEGR↓X)",
            Self::Enterokinase => "Enterokinase (DDDDK↓X)",
            Self::Welqut => "WELQut (WELQ↓X)",
            Self::Ulp1Sumo => "Ulp1 (SUMO GG↓X)",
            Self::SortaseA => "Sortase A (LPXT↓G)",
        }
    }

    /// Single-source-of-truth `P1'`/`P2'` steric/subsite blocking predicate (`P1-2`, MEROPS `S01.216`,
    /// Cordingley et al. 1990 *J. Biol. Chem.* 265:9062-9065).
    #[inline]
    #[must_use]
    pub const fn is_p1_prime_blocked(self, p1_prime: Residue, p2_prime: Option<Residue>) -> bool {
        match self {
            Self::Tev | Self::Enterokinase | Self::Welqut | Self::Ulp1Sumo => {
                matches!(p1_prime, Residue::P)
            }
            Self::FactorXa => matches!(p1_prime, Residue::P | Residue::R),
            Self::Hrv3c => {
                matches!(p1_prime, Residue::P)
                    || (!matches!(p1_prime, Residue::G) && matches!(p2_prime, Some(Residue::P)))
            }
            Self::Thrombin | Self::SortaseA => false,
        }
    }

    /// Resolves a single canonical protease label back to its [`ProteaseKind`] (`None` for
    /// chained or unrecognized labels).
    #[inline]
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "TEV (ENLYFQ↓X)" => Some(Self::Tev),
            "HRV-3C (LEVLFQ↓GP)" => Some(Self::Hrv3c),
            "Thrombin (LVPR↓GS)" => Some(Self::Thrombin),
            "Factor Xa (IEGR↓X)" => Some(Self::FactorXa),
            "Enterokinase (DDDDK↓X)" => Some(Self::Enterokinase),
            "WELQut (WELQ↓X)" => Some(Self::Welqut),
            "Ulp1 (SUMO GG↓X)" => Some(Self::Ulp1Sumo),
            "Sortase A (LPXT↓G)" => Some(Self::SortaseA),
            _ => None,
        }
    }
}

/// Closed 1-byte scan scope controlling terminal vs. fusion-junction protease eligibility
/// (replacing raw `allow_sortase`/`allow_welqut` booleans, `size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ProteaseScanScope {
    /// N-terminal cassette: TEV, HRV-3C, Thrombin, Factor Xa, Enterokinase, `WELQut` (no Sortase A).
    NTerminalCassette = 1,
    /// C-terminal cassette: TEV, HRV-3C, Thrombin, Factor Xa, Enterokinase, Sortase A (no `WELQut`).
    CTerminalCassette = 2,
    /// Large-fusion junction: all 7 non-Ulp1 proteases including both `WELQut` and Sortase A.
    FusionJunction = 3,
}

const _: () = assert!(core::mem::size_of::<ProteaseScanScope>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ProteaseScanScope>>() == 1);

impl ProteaseScanScope {
    #[inline]
    const fn allows_welqut(self) -> bool {
        matches!(self, Self::NTerminalCassette | Self::FusionJunction)
    }

    #[inline]
    const fn allows_sortase(self) -> bool {
        matches!(self, Self::CTerminalCassette | Self::FusionJunction)
    }
}

/// Closed typed classifier for a single or two-stage chained N-terminal site-specific protease
/// cleavage (`C2`, `INV-W1A-ITERATIVE-N-PEEL-3`), deriving canonical wire/display labels directly
/// with zero string parsing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProteaseChainKind {
    /// Single site-specific protease cleavage.
    Single(ProteaseKind),
    /// Two-stage chained N-terminal cleavage (e.g., `Ulp1 -> TEV` on `His6-SUMO-TEV-cargo`).
    Chained {
        outer: ProteaseKind,
        inner: ProteaseKind,
    },
}

const _: () = assert!(core::mem::size_of::<ProteaseChainKind>() <= 3);

impl ProteaseChainKind {
    /// Advances an outer cleavage kind by an immediately downstream `inner` protease cleavage.
    /// Produces `Chained { outer, inner }` iff `self` is `Single(outer)` and `(outer, inner)` is
    /// one of the 12 canonical double-cleavage pairs; otherwise collapses to `Single(inner)`.
    #[inline]
    #[must_use]
    pub const fn chain(self, inner: ProteaseKind) -> Self {
        match self {
            Self::Single(outer) if Self::canonical_chain_label(outer, inner).is_some() => {
                Self::Chained { outer, inner }
            }
            _ => Self::Single(inner),
        }
    }

    /// Returns the innermost (terminal-cargo-adjacent) [`ProteaseKind`].
    #[inline]
    #[must_use]
    pub const fn inner_kind(self) -> ProteaseKind {
        match self {
            Self::Single(kind) => kind,
            Self::Chained { inner, .. } => inner,
        }
    }

    /// Canonical static label for a 2-stage `(outer, inner)` N-terminal protease chain, if
    /// recognized in the 12 canonical double-cleavage pairs.
    #[inline]
    #[must_use]
    const fn canonical_chain_label(
        outer: ProteaseKind,
        inner: ProteaseKind,
    ) -> Option<&'static str> {
        match (outer, inner) {
            (ProteaseKind::Ulp1Sumo, ProteaseKind::Tev) => {
                Some("Ulp1 (SUMO GG↓X) -> TEV (ENLYFQ↓X)")
            }
            (ProteaseKind::Ulp1Sumo, ProteaseKind::Hrv3c) => {
                Some("Ulp1 (SUMO GG↓X) -> HRV-3C (LEVLFQ↓GP)")
            }
            (ProteaseKind::Ulp1Sumo, ProteaseKind::Thrombin) => {
                Some("Ulp1 (SUMO GG↓X) -> Thrombin (LVPR↓GS)")
            }
            (ProteaseKind::Ulp1Sumo, ProteaseKind::FactorXa) => {
                Some("Ulp1 (SUMO GG↓X) -> Factor Xa (IEGR↓X)")
            }
            (ProteaseKind::Ulp1Sumo, ProteaseKind::Enterokinase) => {
                Some("Ulp1 (SUMO GG↓X) -> Enterokinase (DDDDK↓X)")
            }
            (ProteaseKind::Ulp1Sumo, ProteaseKind::Welqut) => {
                Some("Ulp1 (SUMO GG↓X) -> WELQut (WELQ↓X)")
            }
            (ProteaseKind::Thrombin, ProteaseKind::Tev) => {
                Some("Thrombin (LVPR↓GS) -> TEV (ENLYFQ↓X)")
            }
            (ProteaseKind::Thrombin, ProteaseKind::Hrv3c) => {
                Some("Thrombin (LVPR↓GS) -> HRV-3C (LEVLFQ↓GP)")
            }
            (ProteaseKind::Tev, ProteaseKind::Hrv3c) => {
                Some("TEV (ENLYFQ↓X) -> HRV-3C (LEVLFQ↓GP)")
            }
            (ProteaseKind::Hrv3c, ProteaseKind::Tev) => {
                Some("HRV-3C (LEVLFQ↓GP) -> TEV (ENLYFQ↓X)")
            }
            (ProteaseKind::FactorXa, ProteaseKind::Tev) => {
                Some("Factor Xa (IEGR↓X) -> TEV (ENLYFQ↓X)")
            }
            (ProteaseKind::Enterokinase, ProteaseKind::Tev) => {
                Some("Enterokinase (DDDDK↓X) -> TEV (ENLYFQ↓X)")
            }
            _ => None,
        }
    }

    /// Canonical wire/display label derived directly with zero string parsing.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Single(kind) => kind.label(),
            Self::Chained { outer, inner } => match Self::canonical_chain_label(outer, inner) {
                Some(label) => label,
                None => inner.label(),
            },
        }
    }
}

/// Typed site-specific protease cleavage hit carrying [`ProteaseChainKind`] directly without
/// `&'static str` round-tripping (`C2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TypedProteaseCutHit {
    pub kind: ProteaseChainKind,
    pub motif_start: usize,
    pub scissile_cut: usize,
    pub motif_recognition_end: usize,
}

impl TypedProteaseCutHit {
    #[inline]
    #[must_use]
    pub const fn single(
        kind: ProteaseKind,
        motif_start: usize,
        scissile_cut: usize,
        motif_recognition_end: usize,
    ) -> Self {
        Self {
            kind: ProteaseChainKind::Single(kind),
            motif_start,
            scissile_cut,
            motif_recognition_end,
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        self.kind.label()
    }

    #[inline]
    #[must_use]
    pub const fn to_cut_hit(self) -> ProteaseCutHit {
        ProteaseCutHit {
            label: self.kind.label(),
            motif_start: self.motif_start,
            scissile_cut: self.scissile_cut,
            motif_recognition_end: self.motif_recognition_end,
        }
    }
}

/// Unified single-pass outcome of matching a site-specific protease at `0`-based index `pos`
/// (`P1-2`, retiring the duplicated `match_protease_at` + `match_blocked_protease_at` split).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProteaseMatch {
    Cleavable(TypedProteaseCutHit),
    Blocked(BlockedProteaseCandidate),
}

impl ProteaseMatch {
    #[inline]
    #[must_use]
    pub(crate) const fn cleavable_typed(self) -> Option<TypedProteaseCutHit> {
        match self {
            Self::Cleavable(hit) => Some(hit),
            Self::Blocked(_) => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn cleavable(self) -> Option<ProteaseCutHit> {
        match self {
            Self::Cleavable(hit) => Some(hit.to_cut_hit()),
            Self::Blocked(_) => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn blocked(self) -> Option<BlockedProteaseCandidate> {
        match self {
            Self::Blocked(blk) => Some(blk),
            Self::Cleavable(_) => None,
        }
    }
}

/// Combines an outer and inner N-terminal [`ProteaseKind`] into a zero-allocation static chain
/// description when iterative N-terminal cleavage peeling advances past a double-cleavage cassette
/// such as `His6-SUMO-TEV-GFP` (`INV-W1A-ITERATIVE-N-PEEL-3`, zero string parsing).
#[inline]
#[must_use]
pub const fn chained_n_protease_label(outer: ProteaseKind, inner: ProteaseKind) -> &'static str {
    ProteaseChainKind::Single(outer).chain(inner).label()
}

/// Finds the next downstream cleavable canonical site-specific N-terminal protease within
/// `[win_start, win_end)` guarding short 4-aa motifs to `{G,S,A,T,P}` polylinkers.
fn find_next_peelable_n_protease(
    residues: &[Residue],
    win_start: usize,
    effective_max: usize,
) -> Option<TypedProteaseCutHit> {
    if win_start >= effective_max {
        return None;
    }
    let win_end = win_start
        .saturating_add(MAX_N_CLEAVAGE_PEEL_WINDOW)
        .min(effective_max);
    for pos in win_start..win_end {
        let Some(cand) =
            match_protease_site_at(residues, pos, ProteaseScanScope::NTerminalCassette)
                .and_then(ProteaseMatch::cleavable_typed)
        else {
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
        return Some(cand);
    }
    None
}

/// Iteratively peels immediately downstream canonical site-specific N-terminal proteases
/// (`TEV`, `HRV-3C`, `Thrombin`, `Factor Xa`, `Enterokinase`, `WELQut`) using typed
/// [`ProteaseChainKind`] transitions with zero string parsing (`INV-W1A-ITERATIVE-N-PEEL-3`).
#[must_use]
pub fn peel_chained_n_terminal_protease_typed(
    residues: &[Residue],
    initial: TypedProteaseCutHit,
    max_end0: usize,
) -> TypedProteaseCutHit {
    let effective_max = max_end0.min(residues.len());
    let mut cur = initial;
    for _ in 0..MAX_N_CLEAVAGE_PEEL_ITERS {
        let Some(inner) =
            find_next_peelable_n_protease(residues, cur.motif_recognition_end, effective_max)
        else {
            break;
        };
        cur = TypedProteaseCutHit {
            kind: cur.kind.chain(inner.kind.inner_kind()),
            motif_start: inner.motif_start,
            scissile_cut: inner.scissile_cut,
            motif_recognition_end: inner.motif_recognition_end,
        };
    }
    cur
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
    if let Some(kind) = ProteaseKind::from_label(initial.label) {
        return peel_chained_n_terminal_protease_typed(
            residues,
            TypedProteaseCutHit::single(
                kind,
                initial.motif_start,
                initial.scissile_cut,
                initial.motif_recognition_end,
            ),
            max_end0,
        )
        .to_cut_hit();
    }
    let effective_max = max_end0.min(residues.len());
    let Some(first_inner) =
        find_next_peelable_n_protease(residues, initial.motif_recognition_end, effective_max)
    else {
        return initial;
    };
    let mut cur = first_inner;
    for _ in 1..MAX_N_CLEAVAGE_PEEL_ITERS {
        let Some(inner) =
            find_next_peelable_n_protease(residues, cur.motif_recognition_end, effective_max)
        else {
            break;
        };
        cur = TypedProteaseCutHit {
            kind: cur.kind.chain(inner.kind.inner_kind()),
            motif_start: inner.motif_start,
            scissile_cut: inner.scissile_cut,
            motif_recognition_end: inner.motif_recognition_end,
        };
    }
    cur.to_cut_hit()
}

/// Matches canonical site-specific recombinant N-terminal cleavage proteases (`TEV`, `HRV-3C`,
/// `Thrombin`, `Factor Xa`, `Enterokinase`, `WELQut`) at `0`-based index `pos` in `residues`,
/// returning `Some(ProteaseCutHit)` when the recognition motif and `P1'` rule hold.
#[inline]
#[must_use]
pub fn match_site_specific_protease_at(residues: &[Residue], pos: usize) -> Option<ProteaseCutHit> {
    match_protease_site_at(residues, pos, ProteaseScanScope::NTerminalCassette)
        .and_then(ProteaseMatch::cleavable)
}

/// Matches all 7 non-Ulp1 canonical fusion-junction proteases (`TEV`, `HRV-3C`, `Thrombin`,
/// `Factor Xa`, `Enterokinase`, `WELQut`, and `Sortase A`) at `0`-based index `pos` in `residues`.
#[inline]
#[must_use]
pub(crate) fn match_fusion_protease_at(residues: &[Residue], pos: usize) -> Option<ProteaseCutHit> {
    match_protease_site_at(residues, pos, ProteaseScanScope::FusionJunction)
        .and_then(ProteaseMatch::cleavable)
}

#[inline]
fn match_sortase_at(residues: &[Residue], pos: usize) -> Option<ProteaseMatch> {
    let rem = &residues[pos..];
    if rem.len() >= 5
        && rem[0] == Residue::L
        && rem[1] == Residue::P
        && rem[2] != Residue::P
        && rem[3] == Residue::T
        && rem[4] == Residue::G
    {
        Some(ProteaseMatch::Cleavable(TypedProteaseCutHit::single(
            ProteaseKind::SortaseA,
            pos,
            pos + 4,
            pos + 5,
        )))
    } else {
        None
    }
}

#[inline]
fn classify_p1_prime_protease(
    kind: ProteaseKind,
    pos: usize,
    core_len: usize,
    p1_prime: Residue,
    cleavable_scar_extra: usize,
) -> ProteaseMatch {
    if kind.is_p1_prime_blocked(p1_prime, None) {
        ProteaseMatch::Blocked(BlockedProteaseCandidate {
            kind,
            motif_start: pos,
            core_len,
            motif_end: pos + core_len + 1,
            p1_prime,
        })
    } else {
        ProteaseMatch::Cleavable(TypedProteaseCutHit::single(
            kind,
            pos,
            pos + core_len,
            pos + core_len + cleavable_scar_extra,
        ))
    }
}

#[inline]
fn match_hrv3c_site_at(rem: &[Residue], pos: usize) -> Option<ProteaseMatch> {
    if !matches_prefix(rem, &HRV3C_CORE) {
        return None;
    }
    let &p1_prime = rem.get(6)?;
    let p2_prime = rem.get(7).copied();
    if p1_prime == Residue::G && p2_prime == Some(Residue::P) {
        return Some(ProteaseMatch::Cleavable(TypedProteaseCutHit::single(
            ProteaseKind::Hrv3c,
            pos,
            pos + 6,
            pos + 8,
        )));
    }
    if ProteaseKind::Hrv3c.is_p1_prime_blocked(p1_prime, p2_prime) {
        let motif_end = if p1_prime == Residue::P {
            pos + 7
        } else {
            pos + 8
        };
        return Some(ProteaseMatch::Blocked(BlockedProteaseCandidate {
            kind: ProteaseKind::Hrv3c,
            motif_start: pos,
            core_len: 6,
            motif_end,
            p1_prime,
        }));
    }
    None
}

/// Single-source unified protease recognition and `P1'`/`P2'` blocking matcher at `0`-based index
/// `pos` (`P1-2`, `INV-SEAM-4`, `INV-HRV3C-NONCANONICAL-P1P2-BLOCK-5`, MEROPS `S01.216`).
pub(crate) fn match_protease_site_at(
    residues: &[Residue],
    pos: usize,
    scope: ProteaseScanScope,
) -> Option<ProteaseMatch> {
    let rem = &residues[pos..];
    if matches_prefix(rem, &TEV_CORE)
        && let Some(&p1_prime) = rem.get(6)
    {
        let scar_extra = usize::from(matches!(p1_prime, Residue::G | Residue::S));
        return Some(classify_p1_prime_protease(
            ProteaseKind::Tev,
            pos,
            6,
            p1_prime,
            scar_extra,
        ));
    }
    if let Some(hrv_match) = match_hrv3c_site_at(rem, pos) {
        return Some(hrv_match);
    }
    if matches_prefix(rem, &THROMBIN_FULL) {
        return Some(ProteaseMatch::Cleavable(TypedProteaseCutHit::single(
            ProteaseKind::Thrombin,
            pos,
            pos + 4,
            pos + 6,
        )));
    }
    if rem.len() >= 5
        && rem[0] == Residue::I
        && matches!(rem[1], Residue::E | Residue::D)
        && rem[2] == Residue::G
        && rem[3] == Residue::R
    {
        return Some(classify_p1_prime_protease(
            ProteaseKind::FactorXa,
            pos,
            4,
            rem[4],
            0,
        ));
    }
    if matches_prefix(rem, &ENTEROKINASE_CORE)
        && !is_flag_embedded_enterokinase(residues, pos)
        && let Some(&p1_prime) = rem.get(5)
    {
        return Some(classify_p1_prime_protease(
            ProteaseKind::Enterokinase,
            pos,
            5,
            p1_prime,
            0,
        ));
    }
    if scope.allows_welqut()
        && matches_prefix(rem, &WELQUT_CORE)
        && let Some(&p1_prime) = rem.get(4)
    {
        return Some(classify_p1_prime_protease(
            ProteaseKind::Welqut,
            pos,
            4,
            p1_prime,
            0,
        ));
    }
    if scope.allows_sortase() {
        return match_sortase_at(residues, pos);
    }
    None
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlockedProteaseCandidate {
    pub(crate) kind: ProteaseKind,
    pub(crate) motif_start: usize,
    pub(crate) core_len: usize,
    pub(crate) motif_end: usize,
    pub(crate) p1_prime: Residue,
}

impl BlockedProteaseCandidate {
    #[inline]
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        self.kind.label()
    }

    pub(crate) fn motif_span(self) -> Option<ConstructSpan1> {
        let s1 = u16::try_from(self.motif_start.saturating_add(1)).ok()?;
        let e1 = u16::try_from(self.motif_start.saturating_add(self.core_len)).ok()?;
        ConstructSpan1::from_raw_1based(s1, e1)
    }

    fn to_status(self) -> Option<ProteaseSiteStatus> {
        let motif_span = self.motif_span()?;
        Some(ProteaseSiteStatus::Blocked {
            label: self.label(),
            motif_span,
            p1_prime: self.p1_prime,
        })
    }
}

fn is_n_short_protease_anchored(
    residues: &[Residue],
    pos: usize,
    kind: ProteaseKind,
    anchor_base: usize,
    n_tags: &[CandidateTagSpan],
) -> bool {
    let preceded_by_tag = n_tags.iter().any(|t| {
        // INV-W8-6: native zymogens (e.g., bovine trypsinogen P00760 `SP-VPL-DDDDK-...`) carry a
        // natural activation peptide ending in `DDDDK` directly downstream of a bare Sec/SPI
        // signal peptide; require an actual engineered affinity/fusion tag (not bare
        // `SignalPeptide`) to anchor `Enterokinase`.
        let tag_allowed =
            kind != ProteaseKind::Enterokinase || t.kind != TerminalTagKind::SignalPeptide;
        tag_allowed && t.end <= pos && (pos - t.end) <= MAX_INTRA_CASSETTE_POLYLINKER
    });
    let max_lead = if kind == ProteaseKind::Welqut { 4 } else { 6 };
    let lead_clean = pos <= max_lead
        && residues[..pos]
            .iter()
            .all(|&r| matches!(r, Residue::M | Residue::G | Residue::S | Residue::A));
    let sp_anchored = kind != ProteaseKind::Enterokinase
        && anchor_base > 0
        && pos >= anchor_base
        && pos <= anchor_base + max_lead;
    preceded_by_tag || lead_clean || sp_anchored
}

enum DetectedNProtease {
    Cleavable(TypedProteaseCutHit),
    Status(ProteaseSiteStatus),
}

fn detect_innermost_n_protease(
    residues: &[Residue],
    scan_end: usize,
    anchor_base: usize,
    n_tags: &[CandidateTagSpan],
) -> (DetectedNProtease, Option<&'static str>) {
    let seq_len = residues.len();
    let mut best_cleavable: Option<TypedProteaseCutHit> = None;
    let mut best_blocked: Option<BlockedProteaseCandidate> = None;
    let mut best_bare_cassette: Option<&'static str> = None;
    for pos in 0..scan_end {
        match match_protease_site_at(residues, pos, ProteaseScanScope::NTerminalCassette) {
            Some(ProteaseMatch::Cleavable(hit)) => {
                if hit.motif_recognition_end > scan_end {
                    continue;
                }
                let motif_len = hit.motif_recognition_end - hit.motif_start;
                let allowed = if motif_len <= 5 {
                    is_n_short_protease_anchored(
                        residues,
                        pos,
                        hit.kind.inner_kind(),
                        anchor_base,
                        n_tags,
                    )
                } else {
                    true
                };
                if !allowed {
                    continue;
                }
                if seq_len.saturating_sub(hit.scissile_cut) < MIN_MATURE_CORE_LEN {
                    best_bare_cassette = Some(hit.label());
                } else {
                    best_cleavable = Some(hit);
                }
            }
            Some(ProteaseMatch::Blocked(blk)) => {
                if blk.motif_end > scan_end
                    || seq_len.saturating_sub(blk.motif_start + blk.core_len) < MIN_MATURE_CORE_LEN
                    || overlaps_any(n_tags, blk.motif_start, blk.motif_end)
                {
                    continue;
                }
                let allowed = if blk.core_len <= 5 {
                    is_n_short_protease_anchored(residues, pos, blk.kind, anchor_base, n_tags)
                } else {
                    true
                };
                if allowed {
                    best_blocked = Some(blk);
                }
            }
            None => {}
        }
    }
    if let Some(hit) = best_cleavable {
        (DetectedNProtease::Cleavable(hit), None)
    } else if let Some(blk) = best_blocked {
        (
            DetectedNProtease::Status(blk.to_status().unwrap_or(ProteaseSiteStatus::None)),
            None,
        )
    } else {
        (
            DetectedNProtease::Status(ProteaseSiteStatus::None),
            best_bare_cassette,
        )
    }
}

fn detect_innermost_c_protease(
    residues: &[Residue],
    c_scan_start: usize,
    min_start: usize,
    c_tags: &[CandidateTagSpan],
) -> ProteaseSiteStatus {
    let seq_len = residues.len();
    let mut first_blocked: Option<BlockedProteaseCandidate> = None;
    for pos in c_scan_start.max(min_start)..seq_len {
        match match_protease_site_at(residues, pos, ProteaseScanScope::CTerminalCassette) {
            Some(ProteaseMatch::Cleavable(hit)) => {
                if hit.motif_start < min_start {
                    continue;
                }
                let followed_by_tag = c_tags.iter().any(|t| {
                    t.start >= hit.scissile_cut
                        && t.start <= hit.motif_recognition_end + MAX_INTRA_CASSETTE_POLYLINKER
                });
                let allowed = if hit.kind.inner_kind() == ProteaseKind::SortaseA {
                    let near_cterm = seq_len.saturating_sub(hit.motif_start) <= 12;
                    let in_sortase_zone = seq_len.saturating_sub(hit.motif_start) <= 24;
                    in_sortase_zone && (near_cterm || followed_by_tag)
                } else {
                    followed_by_tag
                };
                if allowed {
                    return ProteaseSiteStatus::Cleavable(hit.to_cut_hit());
                }
            }
            Some(ProteaseMatch::Blocked(blk))
                if first_blocked.is_none()
                    && blk.motif_start >= min_start
                    && !overlaps_any(c_tags, blk.motif_start, blk.motif_end) =>
            {
                let scissile_cut = blk.motif_start + blk.core_len;
                let followed_by_tag = c_tags.iter().any(|t| {
                    t.start >= scissile_cut
                        && t.start <= blk.motif_end + MAX_INTRA_CASSETTE_POLYLINKER
                });
                if followed_by_tag {
                    first_blocked = Some(blk);
                }
            }
            Some(ProteaseMatch::Blocked(_)) | None => {}
        }
    }
    first_blocked
        .and_then(BlockedProteaseCandidate::to_status)
        .unwrap_or(ProteaseSiteStatus::None)
}

struct NTerminalCassetteResolution {
    tags: Vec<CandidateTagSpan>,
    protease: ProteaseSiteStatus,
    bare_cassette_protease_site: Option<&'static str>,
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
    let n_scan_end = seq_len.min(anchor_base.saturating_add(TERMINAL_CASSETTE_SCAN_WINDOW));
    let raw_n_cands = collect_window_tag_candidates(residues, 0, n_scan_end, false);
    let mut n_tags = filter_anchored_n_tags(raw_n_cands, anchor_base);
    let (detected_protease, mut bare_cassette_protease_site) =
        detect_innermost_n_protease(residues, n_scan_end, anchor_base, &n_tags);
    let mut n_protease = match detected_protease {
        DetectedNProtease::Cleavable(np) => ProteaseSiteStatus::Cleavable(
            peel_chained_n_terminal_protease_typed(residues, np, seq_len).to_cut_hit(),
        ),
        DetectedNProtease::Status(other) => other,
    };

    if let Some(np) = n_protease.cleavable() {
        n_tags.retain(|t| t.end <= np.motif_start || t.start >= np.motif_recognition_end);
    }

    let last_n_tag_end = n_tags.last().map_or(0, |t| t.end);
    let mut n_synthetic_end = match n_protease.cleavable() {
        Some(np) if np.motif_recognition_end >= last_n_tag_end => np.motif_recognition_end,
        _ if last_n_tag_end > 0 => {
            trim_n_junction_gs_spacer(residues, last_n_tag_end, MIN_MATURE_CORE_LEN)
        }
        _ => 0,
    };
    let n_claimed_end = n_synthetic_end;
    if seq_len.saturating_sub(n_synthetic_end) < MIN_MATURE_CORE_LEN {
        if let Some(np) = n_protease.cleavable() {
            bare_cassette_protease_site = Some(np.label);
        }
        n_synthetic_end = 0;
        n_protease = ProteaseSiteStatus::None;
    }
    NTerminalCassetteResolution {
        tags: n_tags,
        protease: n_protease,
        bare_cassette_protease_site,
        synthetic_end: n_synthetic_end,
        claimed_end: n_claimed_end,
    }
}

fn resolve_c_terminal_cassette(
    residues: &[Residue],
    n_synthetic_end: usize,
    n_claimed_end: usize,
    c_tag_policy: ExtremeCTagPolicy,
) -> (Vec<CandidateTagSpan>, ProteaseSiteStatus, usize) {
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
    if let Some(cp) = c_protease.cleavable() {
        c_tags.retain(|t| t.end <= cp.motif_start || t.start >= cp.scissile_cut);
    }

    let first_c_tag_start = c_tags.first().map_or(seq_len, |t| t.start);
    let raw_c_start = c_protease.cleavable().map_or(first_c_tag_start, |cp| {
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
        trim_c_junction_gs_spacer(residues, cursor, min_c_start)
    } else {
        seq_len
    };

    if c_synthetic_start.saturating_sub(n_synthetic_end) < MIN_MATURE_CORE_LEN {
        c_synthetic_start = seq_len;
        c_protease = ProteaseSiteStatus::None;
        c_tags.clear();
    }
    (c_tags, c_protease, c_synthetic_start)
}

/// Pure affinity/epitope tag-only boundaries (excluding unanchored proteases and without
/// `MIN_MATURE_CORE_LEN` zero-clamping), used by [`super::fusion_tags`] to separate genuine
/// biological cargo from opposite-terminus synthetic affinity cassettes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct TerminalTagOnlyBounds {
    pub n_tag_end: usize,
    pub c_tag_start: usize,
}

/// Scans terminal affinity/epitope tags (plus `2..=MAX_JUNCTION_GS_LINKER` `{G,S}` spacers and
/// `XhoI` `LE` scars before C-terminal poly-His) without protease absorption or `MIN_MATURE_CORE_LEN`
/// zero-clamping (`INV-SEAM-3`).
#[must_use]
pub(super) fn scan_terminal_tag_only_bounds(
    residues: &[Residue],
    outer_sp_end: Option<u16>,
) -> TerminalTagOnlyBounds {
    let seq_len = residues.len();
    let anchor_base = usize::from(outer_sp_end.unwrap_or(0));
    let n_scan_end = seq_len.min(anchor_base.saturating_add(TERMINAL_CASSETTE_SCAN_WINDOW));
    let raw_n = collect_window_tag_candidates(residues, 0, n_scan_end, false);
    let n_tags = filter_anchored_n_tags(raw_n, anchor_base);
    let n_tag_end = n_tags
        .last()
        .map_or(0, |t| trim_n_junction_gs_spacer(residues, t.end, 0));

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
        trim_c_junction_gs_spacer(residues, cursor, n_tag_end)
    } else {
        seq_len
    };

    TerminalTagOnlyBounds {
        n_tag_end,
        c_tag_start,
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct PostTagSpResolution {
    cleavage_end: Option<u16>,
    canonical_leader: Option<ExpressionLeaderKind>,
}

fn resolve_post_tag_sp_cleavage_end(
    clamped_slice: &[Residue],
    n_tag_core_s0: usize,
    sp_override: SignalPeptideOverride,
    sp_clamp: PredictedSpClampPolicy,
) -> PostTagSpResolution {
    if let SignalPeptideOverride::Curated {
        has_signal_peptide: true,
        cleavage_end: Some(ce),
    } = sp_override
        && usize::from(ce.get()) > n_tag_core_s0
    {
        return PostTagSpResolution {
            cleavage_end: Some(ce.get()),
            canonical_leader: None,
        };
    }
    let suffix = &clamped_slice[n_tag_core_s0..];
    match classify_canonical_expression_leader(suffix) {
        CanonicalLeaderCoreMatch::MatchedWithCore(leader) => {
            let cleavage_end = (sp_clamp != PredictedSpClampPolicy::Retracted)
                .then(|| {
                    u16::try_from(n_tag_core_s0.saturating_add(usize::from(leader.cleavage_end)))
                        .ok()
                })
                .flatten();
            PostTagSpResolution {
                cleavage_end,
                canonical_leader: cleavage_end.map(|_| leader.kind),
            }
        }
        CanonicalLeaderCoreMatch::MatchedBareWithoutCore => PostTagSpResolution::default(),
        CanonicalLeaderCoreMatch::NotMatched => {
            let cleavage_end = match sp_override {
                SignalPeptideOverride::NeuralPredicted { cleavage_end } => cleavage_end
                    .map(core::num::NonZeroU16::get)
                    .filter(|&ce| usize::from(ce) > n_tag_core_s0)
                    .and_then(|ce| {
                        sp_clamp
                            .apply_to_cleavage_end(sp_override, ce)
                            .filter(|&clamped| usize::from(clamped) > n_tag_core_s0)
                    }),
                SignalPeptideOverride::Predicted | SignalPeptideOverride::Curated { .. } => {
                    signal_peptide_cleavage_pos_raw(suffix).and_then(|rel| {
                        let full_end =
                            u16::try_from(n_tag_core_s0.saturating_add(usize::from(rel))).ok()?;
                        sp_clamp
                            .apply_to_cleavage_end(sp_override, full_end)
                            .filter(|&clamped| usize::from(clamped) > n_tag_core_s0)
                    })
                }
            };
            PostTagSpResolution {
                cleavage_end,
                canonical_leader: None,
            }
        }
    }
}

/// Single-source tag-aware N-terminal signal-peptide localization + terminal engineering cassette
/// scan shared across [`super::composition::compute_soluble_core_crop_with_request`] and
/// [`super::developability::evaluate_cleavage_and_mature_profile_with_options`] (`INV-SEAM-4`).
#[must_use]
pub fn localize_tag_aware_signal_peptide(
    slice: PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
    sp_clamp: PredictedSpClampPolicy,
    c_tag_policy: ExtremeCTagPolicy,
) -> (LocalizedSignalPeptide, TerminalCassetteScan) {
    let residues = slice.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len == 0 {
        return (
            LocalizedSignalPeptide::Absent,
            TerminalCassetteScan::default(),
        );
    }
    let clamped_slice = &residues[..seq_len];
    let allow_leader = slice.termini().has_intact_n_term()
        && !matches!(
            sp_override,
            SignalPeptideOverride::Curated {
                has_signal_peptide: false,
                ..
            }
        );
    let resolve_hmm_outer_sp = || {
        slice.subslice(0..seq_len).and_then(|sub| {
            let resolved = resolve_signal_peptide_residues(sub, sp_override);
            sp_clamp.apply_to_cleavage_end(sp_override, resolved.cleavage_end)
        })
    };
    let (outer_sp, outer_canonical_leader) = if allow_leader {
        match classify_canonical_expression_leader(clamped_slice) {
            CanonicalLeaderCoreMatch::MatchedWithCore(leader) => {
                if sp_clamp == PredictedSpClampPolicy::Retracted {
                    (None, None)
                } else {
                    (Some(leader.cleavage_end), Some(leader.kind))
                }
            }
            CanonicalLeaderCoreMatch::MatchedBareWithoutCore => (None, None),
            CanonicalLeaderCoreMatch::NotMatched => (resolve_hmm_outer_sp(), None),
        }
    } else {
        (resolve_hmm_outer_sp(), None)
    };

    let mut tag_first =
        scan_terminal_engineering_cassettes_with_policy(clamped_slice, None, c_tag_policy);
    let n_tag_core_s0 = tag_first.n_synthetic_end.min(seq_len);
    let has_leading_n_tag = n_tag_core_s0 > 0
        && tag_first
            .detected_tags
            .iter()
            .any(|t| t.terminus == TagTerminus::NTerm && t.kind.is_affinity_or_epitope_tag());

    if has_leading_n_tag && allow_leader {
        let post_tag =
            resolve_post_tag_sp_cleavage_end(clamped_slice, n_tag_core_s0, sp_override, sp_clamp);
        if let Some(sp_end) = post_tag.cleavage_end
            && let Some(tag_end) = ConstructPos1::try_from_usize(n_tag_core_s0)
            && let Some(sp_span) =
                ConstructSpan1::from_raw_1based(tag_end.get().saturating_add(1), sp_end)
        {
            tag_first.canonical_leader = post_tag.canonical_leader;
            return (
                LocalizedSignalPeptide::MisorderedBehindTag { tag_end, sp_span },
                tag_first,
            );
        }
        // An N-terminal affinity tag (e.g., `MHHHHHH`) preceding a cytosolic protein without a
        // post-tag SP must not fabricate a `NativeLeading` SP unless explicitly curated positive.
        if !matches!(
            sp_override,
            SignalPeptideOverride::Curated {
                has_signal_peptide: true,
                ..
            }
        ) {
            return (LocalizedSignalPeptide::Absent, tag_first);
        }
    }

    if let Some(sp_end) = outer_sp
        && let Some(sp_span) = ConstructSpan1::from_raw_1based(1, sp_end)
    {
        let mut cassette = scan_terminal_engineering_cassettes_with_policy(
            clamped_slice,
            Some(sp_end),
            c_tag_policy,
        );
        cassette.canonical_leader = outer_canonical_leader;
        return (
            LocalizedSignalPeptide::NativeLeading { span: sp_span },
            cassette,
        );
    }

    (LocalizedSignalPeptide::Absent, tag_first)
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
        if let Some(dto) = t.to_detected_dto(TagTerminus::NTerm) {
            detected_tags.push(dto);
        }
    }
    for t in &c_tags {
        if let Some(dto) = t.to_detected_dto(TagTerminus::CTerm) {
            detected_tags.push(dto);
        }
    }

    TerminalCassetteScan {
        detected_tags,
        n_protease: n_res.protease,
        c_protease,
        n_synthetic_end: n_res.synthetic_end,
        c_synthetic_start,
        bare_cassette_protease_site: n_res.bare_cassette_protease_site,
        canonical_leader: None,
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
        assert_eq!(scan.detected_tags.len(), 1);
        assert_eq!(scan.detected_tags[0].kind, TerminalTagKind::HisTag);
        assert_eq!(scan.detected_tags[0].terminus, TagTerminus::NTerm);
        assert_eq!(scan.n_protease, ProteaseSiteStatus::None);
        assert_eq!(scan.c_protease, ProteaseSiteStatus::None);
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
            scan.detected_tags
                .iter()
                .map(|t| (t.terminus, t.kind))
                .collect::<Vec<_>>(),
            vec![
                (TagTerminus::NTerm, TerminalTagKind::HisTag),
                (TagTerminus::CTerm, TerminalTagKind::StrepTagIi),
            ]
        );
        assert!(scan.n_protease.is_cleavable());
        assert!(scan.c_protease.is_cleavable());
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
        let np = scan.n_protease.cleavable().expect("peeled TEV hit");
        assert_eq!(np.label, "Thrombin (LVPR↓GS) -> TEV (ENLYFQ↓X)");
        assert_eq!(np.scissile_cut, long_prefix.len() - 1);
        assert_eq!(scan.n_synthetic_end, long_prefix.len());
    }

    #[test]
    fn blocked_hrv3c_levlfq_pro_is_detected_at_both_termini_and_stripped_from_search_cargo() {
        let cargo = "DEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLK";
        // N-terminal blocked HRV-3C (LEVLFQ|P missing Gly before Pro, Cordingley et al. 1990)
        let n_blk_str = format!("MGSSHHHHHHSSGLEVLFQP{cargo}");
        let n_blk: Vec<Residue> = n_blk_str.bytes().filter_map(Residue::from_ascii).collect();
        let n_scan = scan_terminal_engineering_cassettes(&n_blk, None);
        assert!(n_scan.n_protease.is_blocked());
        let (lbl, span, p1p) = n_scan.n_protease.blocked().expect("blocked N HRV-3C");
        assert_eq!(lbl, "HRV-3C (LEVLFQ↓GP)");
        assert_eq!(span, ConstructSpan1::from_raw_1based(14, 19).unwrap());
        assert_eq!(p1p, Residue::P);
        let bounds = n_scan.search_cargo_bounds(&n_blk);
        assert_eq!(bounds.start, 19);
        assert_eq!(bounds.n_p1_prime_scar, NProteaseP1PrimeScar::BlockedPro);

        // Cleavable non-G/S TEV P1' scar (ENLYFQ|R) sets CleavableNonGs while TEV ENLYFQ|G sets None.
        let n_tev_r_str = format!("MGSSHHHHHHSSGENLYFQR{cargo}");
        let n_tev_r: Vec<Residue> = n_tev_r_str
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let tev_r_bounds =
            scan_terminal_engineering_cassettes(&n_tev_r, None).search_cargo_bounds(&n_tev_r);
        assert_eq!(tev_r_bounds.start, 19);
        assert_eq!(
            tev_r_bounds.n_p1_prime_scar,
            NProteaseP1PrimeScar::CleavableNonGs
        );
        let n_tev_g_str = format!("MGSSHHHHHHSSGENLYFQG{cargo}");
        let n_tev_g: Vec<Residue> = n_tev_g_str
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let tev_g_bounds =
            scan_terminal_engineering_cassettes(&n_tev_g, None).search_cargo_bounds(&n_tev_g);
        assert_eq!(tev_g_bounds.start, 20);
        assert_eq!(tev_g_bounds.n_p1_prime_scar, NProteaseP1PrimeScar::None);

        // C-terminal blocked HRV-3C (LEVLFQ|P followed by His6)
        let c_blk_str = format!("{cargo}GGSLEVLFQPHHHHHH");
        let c_blk: Vec<Residue> = c_blk_str.bytes().filter_map(Residue::from_ascii).collect();
        let c_scan = scan_terminal_engineering_cassettes(&c_blk, None);
        assert!(c_scan.c_protease.is_blocked());
        let (c_lbl, _, c_p1p) = c_scan.c_protease.blocked().expect("blocked C HRV-3C");
        assert_eq!(c_lbl, "HRV-3C (LEVLFQ↓GP)");
        assert_eq!(c_p1p, Residue::P);

        // Non-canonical HRV-3C LEVLFQ|AP (P1'=Ala before P2'=Pro, Cordingley et al. 1990) is Blocked
        // at both termini while canonical LEVLFQ|GP stays Cleavable and LEVLFQ|AD... stays None.
        let n_ap_str = format!("MGSSHHHHHHSSGLEVLFQAP{cargo}");
        let n_ap: Vec<Residue> = n_ap_str.bytes().filter_map(Residue::from_ascii).collect();
        let n_ap_scan = scan_terminal_engineering_cassettes(&n_ap, None);
        assert!(n_ap_scan.n_protease.is_blocked());
        let (ap_lbl, ap_span, ap_p1p) = n_ap_scan.n_protease.blocked().expect("blocked LEVLFQ|AP");
        assert_eq!(ap_lbl, "HRV-3C (LEVLFQ↓GP)");
        assert_eq!(ap_span, ConstructSpan1::from_raw_1based(14, 19).unwrap());
        assert_eq!(ap_p1p, Residue::A);

        let c_ap_str = format!("{cargo}GGSLEVLFQAPHHHHHH");
        let c_ap: Vec<Residue> = c_ap_str.bytes().filter_map(Residue::from_ascii).collect();
        let c_ap_scan = scan_terminal_engineering_cassettes(&c_ap, None);
        assert!(c_ap_scan.c_protease.is_blocked());
        let (cap_lbl, _, cap_p1p) = c_ap_scan.c_protease.blocked().expect("blocked C LEVLFQ|AP");
        assert_eq!(cap_lbl, "HRV-3C (LEVLFQ↓GP)");
        assert_eq!(cap_p1p, Residue::A);

        // Canonical HRV-3C (LEVLFQ|GP) remains Cleavable; non-canonical LEVLFQ|AD... remains None
        let ok_str = format!("MGSSHHHHHHSSGLEVLFQGP{cargo}");
        let ok_res: Vec<Residue> = ok_str.bytes().filter_map(Residue::from_ascii).collect();
        let ok_scan = scan_terminal_engineering_cassettes(&ok_res, None);
        assert!(ok_scan.n_protease.is_cleavable());

        let non_str = format!("MGSSHHHHHHSSGLEVLFQA{cargo}");
        let non_res: Vec<Residue> = non_str.bytes().filter_map(Residue::from_ascii).collect();
        let non_scan = scan_terminal_engineering_cassettes(&non_res, None);
        assert_eq!(non_scan.n_protease, ProteaseSiteStatus::None);
    }

    #[test]
    fn long_sp_post_sp_tag_crossing_residue_64_stays_synced_across_cassette_and_tag_only_bounds() {
        // 48-aa SP + 12-aa linker + His6 (residues 61..=66, crossing 64) + GGS + TEV + cargo
        let sp48 = "MAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        assert_eq!(sp48.len(), 48);
        let cargo = "DEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLK";
        let full = format!("{sp48}GSGSGSGSGSGSHHHHHHGGSENLYFQG{cargo}");
        let res: Vec<Residue> = full.bytes().filter_map(Residue::from_ascii).collect();

        let sp_end = Some(48u16);
        let cassette = scan_terminal_engineering_cassettes(&res, sp_end);
        let tag_only = scan_terminal_tag_only_bounds(&res, sp_end);

        assert_eq!(cassette.detected_tags.len(), 1);
        assert_eq!(
            cassette.detected_tags[0].span,
            ConstructSpan1::from_raw_1based(61, 66).unwrap()
        );
        assert!(
            tag_only.n_tag_end >= 66,
            "tag_only.n_tag_end ({}) must include His6 crossing residue 64",
            tag_only.n_tag_end
        );
        let np = cassette
            .n_protease
            .cleavable()
            .expect("post-SP TEV after His6 past residue 64");
        assert!(
            np.motif_start <= tag_only.n_tag_end.saturating_add(12),
            "n_protease motif_start ({}) must stay anchored to tag_only.n_tag_end ({})",
            np.motif_start,
            tag_only.n_tag_end
        );
    }

    const CANONICAL_LEADER_TEST_CASES: &[(&str, &str, ExpressionLeaderKind, u16, u16, bool)] = &[
        (
            "gp67",
            "MLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFA",
            ExpressionLeaderKind::Gp67,
            38,
            38,
            false,
        ),
        (
            "melittin",
            "MKFLVNVALVFMVVYISYIYA",
            ExpressionLeaderKind::HoneybeeMelittin,
            21,
            21,
            false,
        ),
        (
            "IgK",
            "METDTLLLWVLLLWVPGSTG",
            ExpressionLeaderKind::IgK,
            20,
            20,
            false,
        ),
        (
            "CD33",
            "MPLLLLLPLLWAGALA",
            ExpressionLeaderKind::Cd33,
            16,
            16,
            false,
        ),
        (
            "IL-2",
            "MYRMQLLSCIALSLALVTNS",
            ExpressionLeaderKind::Il2,
            20,
            20,
            false,
        ),
        (
            "pelB",
            "MKYLLPTAAAGLLLLAAQPAMA",
            ExpressionLeaderKind::PelB,
            22,
            22,
            false,
        ),
        (
            "OmpA",
            "MKKTAIAIAVALAGFATVAQA",
            ExpressionLeaderKind::OmpA,
            21,
            21,
            false,
        ),
        (
            "MFa_Kex2",
            "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKR",
            ExpressionLeaderKind::YeastMfAlphaPrepro,
            85,
            19,
            false,
        ),
        (
            "MFa_Kex2_Ste13",
            "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEA",
            ExpressionLeaderKind::YeastMfAlphaPrepro,
            89,
            19,
            true,
        ),
        (
            "MFa_SLDKR_variant",
            "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLDKREAEA",
            ExpressionLeaderKind::YeastMfAlphaPrepro,
            89,
            19,
            true,
        ),
    ];

    #[test]
    fn canonical_recombinant_expression_leaders_detect_and_cleave_all_six_classes() {
        let cargo =
            "SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK";
        for &(label, leader, expected_kind, expected_end, expected_pre, expected_ste13) in
            CANONICAL_LEADER_TEST_CASES
        {
            let full = format!("{leader}{cargo}");
            let res: Vec<Residue> = full.bytes().filter_map(Residue::from_ascii).collect();
            let hit = detect_canonical_expression_leader(&res)
                .unwrap_or_else(|| panic!("{label} must match canonical leader"));
            assert_eq!(hit.kind, expected_kind, "{label} kind");
            assert_eq!(hit.cleavage_end, expected_end, "{label} cleavage_end");
            assert_eq!(hit.pre_signal_end, expected_pre, "{label} pre_signal_end");
            assert_eq!(hit.has_ste13_spacer, expected_ste13, "{label} ste13");

            let poly = PolypeptideSlice::full_length(&res);
            assert_eq!(
                resolve_construct_sp_cleavage_end(poly, SignalPeptideOverride::Predicted),
                Some(expected_end)
            );
            assert!(has_construct_signal_peptide(
                poly,
                SignalPeptideOverride::Predicted
            ));
            assert_eq!(
                resolve_construct_sp_cleavage_end(
                    PolypeptideSlice::cropped(&res),
                    SignalPeptideOverride::Predicted
                ),
                None
            );
            assert_eq!(
                resolve_construct_sp_cleavage_end(poly, SignalPeptideOverride::curated_flag(false)),
                None
            );
            let (loc, _) = localize_tag_aware_signal_peptide(
                poly,
                SignalPeptideOverride::Predicted,
                PredictedSpClampPolicy::Unclamped,
                ExtremeCTagPolicy::Detect,
            );
            assert_eq!(
                loc,
                LocalizedSignalPeptide::NativeLeading {
                    span: ConstructSpan1::from_raw_1based(1, expected_end).unwrap()
                }
            );
        }
    }

    #[test]
    fn canonical_leaders_handle_native_mfa_misordered_tags_and_post_leader_cassettes() {
        let cargo =
            "SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK";
        let cargo_res: Vec<Residue> = cargo.bytes().filter_map(Residue::from_ascii).collect();
        let cargo_poly = PolypeptideSlice::full_length(&cargo_res);
        assert!(has_construct_signal_peptide(
            cargo_poly,
            SignalPeptideOverride::curated_flag(true)
        ));

        let native_mfa_direct = "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEAWHWLQLKPGQPMYKREAEADAEAWHWLQLKPGQPMY";
        let native_res: Vec<Residue> = native_mfa_direct
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        assert!(
            recombinant_mf_alpha_cargo_strip_offset(&native_res).is_none(),
            "native MFα1 precursor must not strip cargo"
        );

        let recomb_mfa = format!(
            "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEA{cargo}"
        );
        let recomb_res: Vec<Residue> = recomb_mfa.bytes().filter_map(Residue::from_ascii).collect();
        assert_eq!(
            recombinant_mf_alpha_cargo_strip_offset(&recomb_res),
            Some(89)
        );

        let misordered = format!("MGSSHHHHHHSSGMLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFA{cargo}");
        let mis_res: Vec<Residue> = misordered.bytes().filter_map(Residue::from_ascii).collect();
        let (mis_loc, _) = localize_tag_aware_signal_peptide(
            PolypeptideSlice::full_length(&mis_res),
            SignalPeptideOverride::Predicted,
            PredictedSpClampPolicy::Unclamped,
            ExtremeCTagPolicy::Detect,
        );
        assert!(
            matches!(
                mis_loc,
                LocalizedSignalPeptide::MisorderedBehindTag { sp_span, .. }
                    if sp_span.start_1based() == 14 && sp_span.end_1based() == 13 + 38
            ),
            "His6-gp67-Cargo must trigger MisorderedBehindTag(14..=51), got {mis_loc:?}"
        );

        let gp67_tagged = format!("MLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFAHHHHHHGGSENLYFQG{cargo}");
        let gp67_tag_res: Vec<Residue> = gp67_tagged
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let gp67_scan = scan_terminal_engineering_cassettes(&gp67_tag_res, Some(38));
        assert!(gp67_scan.n_protease.is_cleavable());
        assert_eq!(gp67_scan.n_synthetic_end, 38 + 16);

        let mfa_tagged = format!(
            "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEAHHHHHHGGSENLYFQG{cargo}"
        );
        let mfa_tag_res: Vec<Residue> =
            mfa_tagged.bytes().filter_map(Residue::from_ascii).collect();
        let mfa_scan = scan_terminal_engineering_cassettes(&mfa_tag_res, Some(89));
        assert!(mfa_scan.n_protease.is_cleavable());
        assert_eq!(mfa_scan.n_synthetic_end, 89 + 16);
    }

    #[test]
    fn bare_and_short_cargo_canonical_leaders_respect_min_mature_core_len() {
        let cases = [
            ("bare_gp67_38aa", "MLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFA"),
            (
                "gp67_plus_5aa_43aa",
                "MLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFAGGSGG",
            ),
            (
                "bare_mfa_89aa",
                "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEA",
            ),
            (
                "bare_his6_gp67_51aa",
                "MGSSHHHHHHSSGMLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFA",
            ),
        ];
        for (label, seq) in cases {
            let res: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
            let poly = PolypeptideSlice::full_length(&res);
            assert!(
                detect_canonical_expression_leader_with_core(&res).is_none(),
                "[{label}] must not pass MIN_MATURE_CORE_LEN guard"
            );
            // All four bare/short-cargo canonical leaders must emit None/false/Absent uniformly
            // across SP consumers without falling through to partial internal SignalP-HMM cuts.
            assert_eq!(
                resolve_construct_sp_cleavage_end(poly, SignalPeptideOverride::Predicted),
                None,
                "[{label}] expected None SP cleavage end"
            );
            assert!(
                !has_construct_signal_peptide(poly, SignalPeptideOverride::Predicted),
                "[{label}] expected has_construct_signal_peptide == false"
            );
            let (loc, _) = localize_tag_aware_signal_peptide(
                poly,
                SignalPeptideOverride::Predicted,
                PredictedSpClampPolicy::Unclamped,
                ExtremeCTagPolicy::Detect,
            );
            assert_eq!(
                loc,
                LocalizedSignalPeptide::Absent,
                "[{label}] expected LocalizedSignalPeptide::Absent"
            );
        }
    }

    const CANONICAL_20_RESIDUES: [Residue; 20] = [
        Residue::A,
        Residue::C,
        Residue::D,
        Residue::E,
        Residue::F,
        Residue::G,
        Residue::H,
        Residue::I,
        Residue::K,
        Residue::L,
        Residue::M,
        Residue::N,
        Residue::P,
        Residue::Q,
        Residue::R,
        Residue::S,
        Residue::T,
        Residue::V,
        Residue::W,
        Residue::Y,
    ];

    #[test]
    fn exhaustive_single_p1_prime_proteases_20_aa_matrix() {
        for kind in ProteaseKind::ALL {
            assert_eq!(ProteaseKind::from_label(kind.label()), Some(kind));
        }

        for p1 in CANONICAL_20_RESIDUES {
            // TEV: blocked strictly on P1' == P
            let tev = [
                Residue::E,
                Residue::N,
                Residue::L,
                Residue::Y,
                Residue::F,
                Residue::Q,
                p1,
            ];
            let tev_m = match_protease_site_at(&tev, 0, ProteaseScanScope::FusionJunction)
                .expect("TEV must match Cleavable or Blocked");
            assert_eq!(
                tev_m.blocked().is_some(),
                ProteaseKind::Tev.is_p1_prime_blocked(p1, None),
                "TEV P1'={p1:?}"
            );
            assert_eq!(tev_m.blocked().is_some(), p1 == Residue::P);

            // Factor Xa (both IEGR and IDGR): blocked strictly on P1' in {P, R}
            for p3 in [Residue::E, Residue::D] {
                let fxa = [Residue::I, p3, Residue::G, Residue::R, p1];
                let fxa_m = match_protease_site_at(&fxa, 0, ProteaseScanScope::FusionJunction)
                    .expect("Factor Xa must match Cleavable or Blocked");
                let expected_blk = matches!(p1, Residue::P | Residue::R);
                assert_eq!(
                    fxa_m.blocked().is_some(),
                    expected_blk,
                    "Factor Xa I{p3:?}GR|{p1:?}"
                );
                assert_eq!(
                    ProteaseKind::FactorXa.is_p1_prime_blocked(p1, None),
                    expected_blk
                );
                if let Some(blk) = fxa_m.blocked() {
                    assert_eq!(blk.kind, ProteaseKind::FactorXa);
                    assert_eq!(blk.p1_prime, p1);
                    assert_eq!(blk.core_len, 4);
                }
            }

            // Enterokinase (outside FLAG): blocked strictly on P1' == P
            let ek = [
                Residue::D,
                Residue::D,
                Residue::D,
                Residue::D,
                Residue::K,
                p1,
            ];
            let ek_m = match_protease_site_at(&ek, 0, ProteaseScanScope::FusionJunction)
                .expect("Enterokinase must match");
            assert_eq!(ek_m.blocked().is_some(), p1 == Residue::P, "EK P1'={p1:?}");

            // WELQut: blocked strictly on P1' == P in N-term/Fusion scopes, absent in C-term scope
            let welq = [Residue::W, Residue::E, Residue::L, Residue::Q, p1];
            let welq_m = match_protease_site_at(&welq, 0, ProteaseScanScope::NTerminalCassette)
                .expect("WELQut must match in N-term scope");
            assert_eq!(
                welq_m.blocked().is_some(),
                p1 == Residue::P,
                "WELQut P1'={p1:?}"
            );
            assert!(
                match_protease_site_at(&welq, 0, ProteaseScanScope::CTerminalCassette).is_none()
            );

            // Ulp1/SUMO SSOT predicate: blocked strictly on P1' == P
            assert_eq!(
                ProteaseKind::Ulp1Sumo.is_p1_prime_blocked(p1, None),
                p1 == Residue::P,
                "Ulp1 P1'={p1:?}"
            );
        }
    }

    #[test]
    fn exhaustive_hrv3c_thrombin_sortase_and_truncated_protease_matrix() {
        for p1 in CANONICAL_20_RESIDUES {
            // Thrombin (LVPR|GS): cleaves strictly on P1'=G with P2'=S; never emits Blocked
            let thr = [
                Residue::L,
                Residue::V,
                Residue::P,
                Residue::R,
                p1,
                Residue::S,
            ];
            let thr_m = match_protease_site_at(&thr, 0, ProteaseScanScope::FusionJunction);
            assert_eq!(
                thr_m.and_then(ProteaseMatch::cleavable).is_some(),
                p1 == Residue::G,
                "Thrombin LVPR|{p1:?}S"
            );
            assert!(!ProteaseKind::Thrombin.is_p1_prime_blocked(p1, Some(Residue::S)));

            // Sortase A (LPXT|G): cleaves strictly on P1'=G in C-term/Fusion scopes; never Blocked
            let srt = [Residue::L, Residue::P, Residue::E, Residue::T, p1];
            let srt_m = match_protease_site_at(&srt, 0, ProteaseScanScope::CTerminalCassette);
            assert_eq!(
                srt_m.and_then(ProteaseMatch::cleavable).is_some(),
                p1 == Residue::G,
                "Sortase LPET|{p1:?}"
            );
            assert!(
                match_protease_site_at(&srt, 0, ProteaseScanScope::NTerminalCassette).is_none()
            );
            assert!(!ProteaseKind::SortaseA.is_p1_prime_blocked(p1, None));

            // HRV-3C with non-P P2' (LEVLFQ|<p1>A): blocked iff p1 == P; else None
            let hrv_non_p2 = [
                Residue::L,
                Residue::E,
                Residue::V,
                Residue::L,
                Residue::F,
                Residue::Q,
                p1,
                Residue::A,
            ];
            let hrv_m1 = match_protease_site_at(&hrv_non_p2, 0, ProteaseScanScope::FusionJunction);
            assert_eq!(
                hrv_m1.and_then(ProteaseMatch::blocked).is_some(),
                p1 == Residue::P,
                "HRV-3C LEVLFQ|{p1:?}A"
            );

            // HRV-3C with P2' == P (LEVLFQ|<p1>P): G cleaves; all 19 non-G block (P at P1' or XP)
            let hrv_p2p = [
                Residue::L,
                Residue::E,
                Residue::V,
                Residue::L,
                Residue::F,
                Residue::Q,
                p1,
                Residue::P,
            ];
            let hrv_m2 = match_protease_site_at(&hrv_p2p, 0, ProteaseScanScope::FusionJunction)
                .expect("HRV-3C LEVLFQ|<X>P must match Cleavable or Blocked");
            if p1 == Residue::G {
                assert!(hrv_m2.cleavable().is_some(), "LEVLFQ|GP must cleave");
                assert!(!ProteaseKind::Hrv3c.is_p1_prime_blocked(p1, Some(Residue::P)));
            } else {
                let blk = hrv_m2
                    .blocked()
                    .unwrap_or_else(|| panic!("LEVLFQ|{p1:?}P must block"));
                assert_eq!(blk.kind, ProteaseKind::Hrv3c);
                assert_eq!(blk.p1_prime, p1);
                assert!(ProteaseKind::Hrv3c.is_p1_prime_blocked(p1, Some(Residue::P)));
            }
        }

        // Truncated motifs lacking P1' return None (zero out-of-bounds panic)
        for truncated in [
            &[Residue::I, Residue::E, Residue::G, Residue::R][..],
            &[Residue::I, Residue::D, Residue::G, Residue::R][..],
            &[
                Residue::E,
                Residue::N,
                Residue::L,
                Residue::Y,
                Residue::F,
                Residue::Q,
            ][..],
            &[
                Residue::L,
                Residue::E,
                Residue::V,
                Residue::L,
                Residue::F,
                Residue::Q,
            ][..],
        ] {
            assert!(
                match_protease_site_at(truncated, 0, ProteaseScanScope::FusionJunction).is_none()
            );
        }
    }

    #[test]
    fn protease_chain_kind_derives_all_canonical_labels_without_string_parsing() {
        let canonical_pairs = [
            (
                ProteaseKind::Ulp1Sumo,
                ProteaseKind::Tev,
                "Ulp1 (SUMO GG↓X) -> TEV (ENLYFQ↓X)",
            ),
            (
                ProteaseKind::Ulp1Sumo,
                ProteaseKind::Hrv3c,
                "Ulp1 (SUMO GG↓X) -> HRV-3C (LEVLFQ↓GP)",
            ),
            (
                ProteaseKind::Ulp1Sumo,
                ProteaseKind::Thrombin,
                "Ulp1 (SUMO GG↓X) -> Thrombin (LVPR↓GS)",
            ),
            (
                ProteaseKind::Ulp1Sumo,
                ProteaseKind::FactorXa,
                "Ulp1 (SUMO GG↓X) -> Factor Xa (IEGR↓X)",
            ),
            (
                ProteaseKind::Ulp1Sumo,
                ProteaseKind::Enterokinase,
                "Ulp1 (SUMO GG↓X) -> Enterokinase (DDDDK↓X)",
            ),
            (
                ProteaseKind::Ulp1Sumo,
                ProteaseKind::Welqut,
                "Ulp1 (SUMO GG↓X) -> WELQut (WELQ↓X)",
            ),
            (
                ProteaseKind::Thrombin,
                ProteaseKind::Tev,
                "Thrombin (LVPR↓GS) -> TEV (ENLYFQ↓X)",
            ),
            (
                ProteaseKind::Thrombin,
                ProteaseKind::Hrv3c,
                "Thrombin (LVPR↓GS) -> HRV-3C (LEVLFQ↓GP)",
            ),
            (
                ProteaseKind::Tev,
                ProteaseKind::Hrv3c,
                "TEV (ENLYFQ↓X) -> HRV-3C (LEVLFQ↓GP)",
            ),
            (
                ProteaseKind::Hrv3c,
                ProteaseKind::Tev,
                "HRV-3C (LEVLFQ↓GP) -> TEV (ENLYFQ↓X)",
            ),
            (
                ProteaseKind::FactorXa,
                ProteaseKind::Tev,
                "Factor Xa (IEGR↓X) -> TEV (ENLYFQ↓X)",
            ),
            (
                ProteaseKind::Enterokinase,
                ProteaseKind::Tev,
                "Enterokinase (DDDDK↓X) -> TEV (ENLYFQ↓X)",
            ),
        ];
        for (outer, inner, expected) in canonical_pairs {
            let chained = ProteaseChainKind::Single(outer).chain(inner);
            assert_eq!(chained, ProteaseChainKind::Chained { outer, inner });
            assert_eq!(chained.label(), expected);
            assert_eq!(chained_n_protease_label(outer, inner), expected);
            assert_eq!(chained.inner_kind(), inner);
            // A 3rd peel collapses back to Single(third), matching legacy chained label behavior.
            let third = chained.chain(ProteaseKind::Welqut);
            assert_eq!(third, ProteaseChainKind::Single(ProteaseKind::Welqut));
            assert_eq!(third.label(), ProteaseKind::Welqut.label());
        }
        // Self-chaining collapses to Single(kind).
        for kind in ProteaseKind::ALL {
            let self_chained = ProteaseChainKind::Single(kind).chain(kind);
            assert_eq!(self_chained, ProteaseChainKind::Single(kind));
            assert_eq!(self_chained.label(), kind.label());
        }
    }

    #[test]
    fn wave8_b7_hsa_leader_b6_natural_zymogen_ddddk_and_b2_transl_table() {
        use crate::biophysics::{
            ConstructCompartmentIntent, ExpressionHost, evaluate_cleavage_and_mature_profile,
        };
        use crate::dna::DnaTranslTable;

        // B7: Canonical Human Serum Albumin 18-aa leader (`MKWVTFISLLFLFSSAYS`).
        let hsa_seq = crate::test_helpers::parse_seq(&format!(
            "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVK{}",
            "A".repeat(40)
        ));
        let hit = detect_canonical_expression_leader(&hsa_seq).expect("HSA canonical leader");
        assert_eq!(hit.kind, ExpressionLeaderKind::HumanSerumAlbumin);
        assert_eq!(hit.cleavage_end, 18);
        assert_eq!(hit.kind.expected_host(), ExpressionHost::Mammalian);
        assert_eq!(core::mem::size_of::<ExpressionLeaderKind>(), 1);
        assert_eq!(core::mem::size_of::<Option<ExpressionLeaderKind>>(), 1);

        // B6: Native Trypsinogen (`SP + VPL + DDDDK + IVGG...`) must cleave ONLY at SP (1..15),
        // NOT at the native zymogen activation peptide `DDDDK`.
        let trypsinogen = crate::test_helpers::parse_seq(
            "MKTFIFLALLGAAVAFPVDDDDKIVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVHPSYNSNTLNNDIMLIKLKSAASLNSRVASISLPTSCASAGTQCLISGWGNTKSSGTSYPDVLKCLKAPILSDSSCKSAYPGQITSNMFCAGYLEGGKDSCQGDSGGPVVCSGKLQGIVSWGSGCAQKNKPGVYTKVCNYVSWIKQTIASN",
        );
        let cp_zym = evaluate_cleavage_and_mature_profile(
            PolypeptideSlice::full_length(&trypsinogen),
            ConstructCompartmentIntent::Secreted,
        );
        assert_eq!(
            cp_zym.cleavage_pos.map(crate::types::ConstructPos1::get),
            Some(15),
            "Native Trypsinogen must cleave strictly at Sec/SPI (1..15), not at zymogen DDDDK: {cp_zym:?}"
        );
        assert_eq!(
            cp_zym.n_protease_site.as_deref(),
            Some("Signal peptidase I"),
            "Native Trypsinogen zymogen DDDDK must cleave strictly at Signal peptidase I, not Enterokinase: {:?}",
            cp_zym.n_protease_site
        );

        // Engineered `His6-DDDDK-Cargo`, `SP-His6-DDDDK-Cargo`, and `MDDDDK-Cargo` MUST still cleave!
        let cargo = "IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVH";
        for (label, seq_str, intent) in [
            (
                "His6-DDDDK",
                format!("MHHHHHHGSGSDDDDK{cargo}"),
                ConstructCompartmentIntent::Cytosolic,
            ),
            (
                "SP-His6-DDDDK",
                format!("MKWVTFISLLFLFSSAYSHHHHHHGSGSDDDDK{cargo}"),
                ConstructCompartmentIntent::Secreted,
            ),
            (
                "MDDDDK",
                format!("MDDDDK{cargo}"),
                ConstructCompartmentIntent::Cytosolic,
            ),
        ] {
            let res = crate::test_helpers::parse_seq(&seq_str);
            let cp =
                evaluate_cleavage_and_mature_profile(PolypeptideSlice::full_length(&res), intent);
            assert!(
                cp.n_protease_site
                    .as_deref()
                    .is_some_and(|s| s.contains("Enterokinase")),
                "{label} must preserve engineered Enterokinase cleavage: {cp:?}"
            );
        }

        // B2: `DnaTranslTable::from_requested_host`: `Bacterial11` iff explicit `Some(EColi)`.
        assert_eq!(
            DnaTranslTable::from_requested_host(None),
            DnaTranslTable::Standard1
        );
        assert_eq!(
            DnaTranslTable::from_requested_host(Some(ExpressionHost::EColi)),
            DnaTranslTable::Bacterial11
        );
        assert_eq!(
            DnaTranslTable::from_requested_host(Some(ExpressionHost::Mammalian)),
            DnaTranslTable::Standard1
        );
        assert_eq!(
            DnaTranslTable::from_requested_host(Some(ExpressionHost::Insect)),
            DnaTranslTable::Standard1
        );
        assert_eq!(
            DnaTranslTable::from_requested_host(Some(ExpressionHost::Yeast)),
            DnaTranslTable::Standard1
        );
    }
}
