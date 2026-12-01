//! Vault-Independent Built-In Solubility & Purification Fusion-Tag Detector
//! (`pvault_core::biophysics::fusion_tags`).
//!
//! Detects the 12 canonical recombinant solubility and purification fusion partners (`MBP`,
//! `SUMO`, `GST`, `TrxA`, `NusA`, `GB1`, `ZZ`, `DsbA`, `DsbC`, `HaloTag`, `SNAP`, `SpyCatcher`)
//! without any disk, vault, or `.pdom` I/O (`wasm32`-compatible, `< 50 µs` typical latency).
//!
//! Strictly excludes fluorescent reporters (`eGFP`, `mCherry`, etc.) and enforces all three gates
//! (`INV-W1A-BUILTIN-FUSION-3GATE-4`):
//! 1. N-terminal or C-terminal placement (tolerating signal peptides and short affinity tags).
//! 2. Canonical site-specific protease cleavage site (`TEV`, `HRV-3C`, `Ulp1/SUMO`, `Enterokinase`,
//!    `Factor Xa`, `Thrombin`, `WELQut`, `Sortase A`) in a bounded inter-domain junction between
//!    tag and cargo.
//! 3. `>= 30 aa` of cassette-free non-tag biological cargo remaining after cleavage.

use super::cassette::{
    BlockedProteaseCandidate, ProteaseCutHit, ProteaseMatch, ProteaseScanScope, TagTerminus,
    TerminalTagKind, match_fusion_protease_at, match_protease_site_at,
    resolve_construct_sp_cleavage_end, scan_terminal_engineering_cassettes,
    scan_terminal_tag_only_bounds,
};
use super::composition::SignalPeptideOverride;
use super::developability::{LargeFusionCleavageStatus, LargeFusionTagHit};
use crate::blosum::BLOSUM62_SCORES;
use crate::types::{ConstructSpan1, PolypeptideSlice, Residue};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

/// Closed 12-variant ADT of canonical recombinant solubility and purification fusion partners
/// (`size_of::<Option<BuiltInFusionTagKind>>() == 1`). Fluorescent reporters are strictly excluded.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltInFusionTagKind {
    /// *E. coli* maltose-binding protein (`MalE` mature, `UniProt` `P0AEX9` aa 27..396).
    Mbp = 1,
    /// Small ubiquitin-like modifier (`S. cerevisiae` Smt3 `Q12306`, human SUMO1 `P63165`, SUMO2 `P61956`).
    Sumo = 2,
    /// *Schistosoma japonicum* glutathione S-transferase (`P08515`, pGEX standard).
    Gst = 3,
    /// *E. coli* thioredoxin 1 (`TrxA`, `P0AA25`, pET-32 standard).
    TrxA = 4,
    /// *E. coli* transcription termination/antitermination factor (`NusA`, `P0AFF6`, pET-43/44).
    NusA = 5,
    /// *Streptococcus* Protein G B1 immunoglobulin-binding solubility domain (`GB1`, 56 aa).
    Gb1 = 6,
    /// Synthetic *Staphylococcus aureus* Protein A tandem `ZZ` (116 aa) or single `Z` (58 aa) domain.
    Zz = 7,
    /// *E. coli* thiol:disulfide interchange protein `DsbA` mature (`P0AEG4` aa 20..208, pET-39b).
    DsbA = 8,
    /// *E. coli* thiol:disulfide interchange protein `DsbC` mature (`P0AEG6` aa 21..236, pET-40b).
    DsbC = 9,
    /// Engineered *Rhodococcus rhodochrous* haloalkane dehalogenase (`HaloTag7`, 297 aa).
    HaloTag = 10,
    /// Engineered human O6-alkylguanine-DNA alkyltransferase (`SNAP-tag`, 182 aa).
    Snap = 11,
    /// Engineered *Streptococcus pyogenes* `CnaB2` split-adhesin (`SpyCatcher001/002/003`).
    SpyCatcher = 12,
}

const _: () = assert!(core::mem::size_of::<BuiltInFusionTagKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BuiltInFusionTagKind>>() == 1);

impl BuiltInFusionTagKind {
    /// Returns the canonical display label matching [`LargeFusionTagHit::tag_label`].
    #[inline]
    #[must_use]
    pub const fn tag_label(self, terminus: FusionTagTerminus) -> &'static str {
        match (terminus, self) {
            (FusionTagTerminus::NTerm, Self::Mbp) => "N-term MBP",
            (FusionTagTerminus::NTerm, Self::Sumo) => "N-term SUMO",
            (FusionTagTerminus::NTerm, Self::Gst) => "N-term GST",
            (FusionTagTerminus::NTerm, Self::TrxA) => "N-term TrxA",
            (FusionTagTerminus::NTerm, Self::NusA) => "N-term NusA",
            (FusionTagTerminus::NTerm, Self::Gb1) => "N-term GB1",
            (FusionTagTerminus::NTerm, Self::Zz) => "N-term ZZ",
            (FusionTagTerminus::NTerm, Self::DsbA) => "N-term DsbA",
            (FusionTagTerminus::NTerm, Self::DsbC) => "N-term DsbC",
            (FusionTagTerminus::NTerm, Self::HaloTag) => "N-term HaloTag",
            (FusionTagTerminus::NTerm, Self::Snap) => "N-term SNAP",
            (FusionTagTerminus::NTerm, Self::SpyCatcher) => "N-term SpyCatcher",
            (FusionTagTerminus::CTerm, Self::Mbp) => "C-term MBP",
            (FusionTagTerminus::CTerm, Self::Sumo) => "C-term SUMO",
            (FusionTagTerminus::CTerm, Self::Gst) => "C-term GST",
            (FusionTagTerminus::CTerm, Self::TrxA) => "C-term TrxA",
            (FusionTagTerminus::CTerm, Self::NusA) => "C-term NusA",
            (FusionTagTerminus::CTerm, Self::Gb1) => "C-term GB1",
            (FusionTagTerminus::CTerm, Self::Zz) => "C-term ZZ",
            (FusionTagTerminus::CTerm, Self::DsbA) => "C-term DsbA",
            (FusionTagTerminus::CTerm, Self::DsbC) => "C-term DsbC",
            (FusionTagTerminus::CTerm, Self::HaloTag) => "C-term HaloTag",
            (FusionTagTerminus::CTerm, Self::Snap) => "C-term SNAP",
            (FusionTagTerminus::CTerm, Self::SpyCatcher) => "C-term SpyCatcher",
        }
    }
    /// Converts this fusion partner into its closed [`TerminalTagKind`].
    #[inline]
    #[must_use]
    pub const fn to_terminal_tag_kind(self) -> TerminalTagKind {
        match self {
            Self::Mbp => TerminalTagKind::Mbp,
            Self::Sumo => TerminalTagKind::Sumo,
            Self::Gst => TerminalTagKind::Gst,
            Self::TrxA => TerminalTagKind::TrxA,
            Self::NusA => TerminalTagKind::NusA,
            Self::Gb1 => TerminalTagKind::Gb1,
            Self::Zz => TerminalTagKind::Zz,
            Self::DsbA => TerminalTagKind::DsbA,
            Self::DsbC => TerminalTagKind::DsbC,
            Self::HaloTag => TerminalTagKind::HaloTag,
            Self::Snap => TerminalTagKind::Snap,
            Self::SpyCatcher => TerminalTagKind::SpyCatcher,
        }
    }
}

impl From<BuiltInFusionTagKind> for TerminalTagKind {
    #[inline]
    fn from(kind: BuiltInFusionTagKind) -> Self {
        kind.to_terminal_tag_kind()
    }
}

impl From<FusionTagTerminus> for TagTerminus {
    #[inline]
    fn from(terminus: FusionTagTerminus) -> Self {
        match terminus {
            FusionTagTerminus::NTerm => Self::NTerm,
            FusionTagTerminus::CTerm => Self::CTerm,
        }
    }
}

/// Terminal placement of a detected built-in solubility/purification fusion partner.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionTagTerminus {
    NTerm = 1,
    CTerm = 2,
}

const _: () = assert!(core::mem::size_of::<FusionTagTerminus>() == 1);
const _: () = assert!(core::mem::size_of::<Option<FusionTagTerminus>>() == 1);

/// Verified vault-independent solubility/purification fusion-tag detection result.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BuiltInFusionTagHit {
    pub kind: BuiltInFusionTagKind,
    pub tag_label: &'static str,
    pub protease_label: &'static str,
    pub terminus: FusionTagTerminus,
    pub tag_span_1based: ConstructSpan1,
    pub scissile_cut_0based: usize,
    pub motif_recognition_end_0based: usize,
    pub cargo_span_1based: ConstructSpan1,
    pub identity_pct: u8,
}

impl BuiltInFusionTagHit {
    /// Converts an N-terminal built-in fusion hit into a [`LargeFusionTagHit`] for cleavage
    /// evaluation (`None` for C-terminal hits).
    #[inline]
    #[must_use]
    pub const fn to_large_fusion_tag_hit(self) -> Option<LargeFusionTagHit> {
        match self.terminus {
            FusionTagTerminus::NTerm => Some(LargeFusionTagHit {
                kind: self.kind.to_terminal_tag_kind(),
                tag_span: self.tag_span_1based,
                protease_label: self.protease_label,
                scissile_cut: self.scissile_cut_0based,
                motif_recognition_end: self.motif_recognition_end_0based,
                cleavage_status: LargeFusionCleavageStatus::Cleavable,
            }),
            FusionTagTerminus::CTerm => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Built-In 12-Partner Canonical Reference Panel (15 Reference Sequences)
// ---------------------------------------------------------------------------

const NUM_REFS: usize = 15;
const MAX_REF_LEN: usize = 495;
const MAX_TERMINAL_OFFSET: usize = 45;
const MAX_FUSION_LINKER_GAP: usize = 64;
const MIN_CARGO_AA: usize = 30;
const MIN_IDENTITY_PCT: usize = 75;
const MIN_COVERAGE_PCT: usize = 70;
const MIN_DETECTABLE_SEQ_LEN: usize = 70;

const BAND_W: usize = 32;
const BAND_WIDTH: usize = 2 * BAND_W + 1;
const DIAG_BIN_SHIFT: usize = 3;
const MAX_DIAG_BINS: usize = 64;
const KMER3_SPACE: usize = 8000;

const GAP_OPEN_EXT: i32 = 11;
const GAP_EXT: i32 = 1;
const NEG_INF: i32 = -1_000_000;

const TRACE_STOP: u8 = 0;
const TRACE_DIAG: u8 = 1;
const TRACE_LEFT_E: u8 = 2;
const TRACE_UP_F: u8 = 3;
const TRACE_DIR_MASK: u8 = 0b0011;
const TRACE_EXT_E: u8 = 0b0100;
const TRACE_EXT_F: u8 = 0b1000;

struct RawTagRef {
    kind: BuiltInFusionTagKind,
    seq: &'static str,
}

const RAW_TAG_REFS: [RawTagRef; NUM_REFS] = [
    // 1. MBP (E. coli MalE mature, P0AEX9 aa 27..396, 370 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::Mbp,
        seq: concat!(
            "KIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEIT",
            "PDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPL",
            "IAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKV",
            "NYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAAT",
            "MENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQTRITK"
        ),
    },
    // 2a. SUMO: yeast Smt3 mature (Q12306 aa 1..98, 98 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::Sumo,
        seq: "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG",
    },
    // 2b. SUMO: human SUMO1 mature (P63165 aa 1..97, 97 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::Sumo,
        seq: "MSDQEAKPSTEDLGDKKEGEYIKLKVIGQDSSEIHFKVKMTTHLKKLKESYCQRQGVPMNSLRFLFEGQRIADNHTPKELGMEEEDVIEVYQEQTGG",
    },
    // 2c. SUMO: human SUMO2 mature (P61956 aa 1..93, 93 aa; covers SUMO3 at ~97% id)
    RawTagRef {
        kind: BuiltInFusionTagKind::Sumo,
        seq: "MADEKPKEGVKTENNDHINLKVAGQDGSVVQFKIKRHTPLSKLMKAYCERQGLSMRQIRFRFDGQPINETDTPAQLEMEDEDTIDVFQQQTGG",
    },
    // 3. GST (Schistosoma japonicum, P08515, 218 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::Gst,
        seq: concat!(
            "MSPILGYWKIKGLVQPTRLLLEYLEEKYEEHLYERDEGDKWRNKKFELGLEFPNLPYYIDGDVKLTQSMAIIRYIADKHN",
            "MLGGCPKERAEISMLEGAVLDIRYGVSRIAYSKDFETLKVDFLSKLPEMLKMFEDRLCHKTYLNGDHVTHPDFMLYDALD",
            "VVLYMDPMCLDAFPKLVCFKKRIEAIPQIDKYLKSSKYIAWPLQGWQATFGGGDHPPK"
        ),
    },
    // 4. TrxA (E. coli Thioredoxin 1, P0AA25, 109 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::TrxA,
        seq: "MSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA",
    },
    // 5. NusA (E. coli, P0AFF6, 495 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::NusA,
        seq: concat!(
            "MNKEILAVVEAVSNEKALPREKIFEALESALATATKKKYEQEIDVRVQIDRKSGDFDTFRRWLVVDEVTQPTKEITLEAA",
            "RYEDESLNLGDYVEDQIESVTFDRITTQTAKQVIVQKVREAERAMVVDQFREHEGEIITGVVKKVNRDNISLDLGNNAEA",
            "VILREDMLPRENFRPGDRVRGVLYSVRPEARGAQLFVTRSKPEMLIELFRIEVPEIGEEVIEIKAAARDPGSRAKIAVKT",
            "NDKRIDPVGACVGMRGARVQAVSTELGGERIDIVLWDDNPAQFVINAMAPADVASIVVDEDKHTMDIAVEAGNLAQAIGR",
            "NGQNVRLASQLSGWELNVMTVDDLQAKHQAEAHAAIDTFTKYLDIDEDFATVLVEEGFSTLEELAYVPMKELLEIEGLDE",
            "PTVEALRERAKNALATIAQAQEESLGDNKPADDLLNLEGVDRDLAFKLAARGVCTLEDLAEQGIDDLADIEGLTDEKAGA",
            "LIMAARNICWFGDEA"
        ),
    },
    // 6. GB1 (Streptococcus Protein G B1 domain, 56 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::Gb1,
        seq: "MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE",
    },
    // 7a. ZZ tandem (S. aureus Protein A synthetic Z-domain dimer, 116 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::Zz,
        seq: concat!(
            "VDNKFNKEQQNAFYEILHLPNLNEEQRNAFIQSLKDDPSQSANLLAEAKKLNDAQAPK",
            "VDNKFNKEQQNAFYEILHLPNLNEEQRNAFIQSLKDDPSQSANLLAEAKKLNDAQAPK"
        ),
    },
    // 7b. Single Z-domain (S. aureus Protein A synthetic Z-domain monomer, 58 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::Zz,
        seq: "VDNKFNKEQQNAFYEILHLPNLNEEQRNAFIQSLKDDPSQSANLLAEAKKLNDAQAPK",
    },
    // 8. DsbA (E. coli mature, P0AEG4 aa 20..208, 189 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::DsbA,
        seq: concat!(
            "AQYEDGKQYTTLEKPVAGAPQVLEFFSFFCPHCYQFEEVLHISDNVKKKLPEGVKMTKYHVNFMGGDLGKDLTQAWAVAM",
            "ALGVEDKVTVPLFEGVQKTQTIRSASDIRDVFINAGIKGEEYDAAWNSFVVKSLVAQQEKAAADVQLRGVPAMFVNGKYQ",
            "LNPQGMDTSNMDVFVQQYADTVKYLSEKK"
        ),
    },
    // 9. DsbC (E. coli mature, P0AEG6 aa 21..236, 216 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::DsbC,
        seq: concat!(
            "DDAAIQQTLAKMGIKSSDIQPAPVAGMKTVLTNSGVLYITDDGKHIIQGPMYDVSGTAPVNVTNKMLLKQLNALEKEMIV",
            "YKAPQEKHVITVFTDITCGYCHKLHEQMADYNALGITVRYLAFPRQGLDSDAEKEMKAIWCAKDKNKAFDDVMAGKSVAP",
            "ASCDVDIADHYALGVQLGVSGTPAVVLSNGTLVPGYQPPKEMKEFLDEHQKMTSGK"
        ),
    },
    // 10. HaloTag (HaloTag7 engineered DhaA, 297 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::HaloTag,
        seq: concat!(
            "MAEIGTGFPFDPHYVEVLGERMHYVDVGPRDGTPVLFLHGNPTSSYVWRNIIPHVAPTHRCIAPDLIGMGKSDKPDLGYF",
            "FDDHVRFMDAFIEALGLEEVVLVIHDWGSALGFHWAKRNPERVKGIAFMEFIRPIPTWDEWPEFARETFQAFRTTDVGRK",
            "LIIDQNVFIEGTLPMGVVRPLTEVEMDHYREPFLNPVDREPLWRFPNELPIAGEPANIVALVEEYMDWLHQSPVPKLLFW",
            "GTPGVLIPPAEAARLAKSLPNCKAVDIGPGLNLLQEDNPDLIGSEIARWLSTLEISG"
        ),
    },
    // 11. SNAP (SNAP-tag engineered hAGT, 182 aa)
    RawTagRef {
        kind: BuiltInFusionTagKind::Snap,
        seq: concat!(
            "MDKDCEMKRTTLDSPLGKLELSGCEQGLHRIIFLGKGTSAADAVEVPAPAAVLGGPEPLMQATAWLNAYFHQPEAIEEFP",
            "VPALHHPVFQQESFTRQVLWKLLKVVKFGEVISYSHLAALAGNPAATAAVKTALSGNPVPILIPCHRVVQGDLDVGGYEG",
            "GLAVKEWLLAHEGHRLGKPGLG"
        ),
    },
    // 12. SpyCatcher (SpyCatcher003, 113 aa; matches SpyCatcher001/002 at ~88% id)
    RawTagRef {
        kind: BuiltInFusionTagKind::SpyCatcher,
        seq: "VTTLSGLSGEQGPSGDMTTEEDSATHIKFSKRDEDGRELAGATMELRDSSGKTISTWISDGHVKDFYLYPGKYTFVETAAPDGYEVATPIEFTVNEDGQVTVDGEATEGDAHT",
    },
];

#[derive(Copy, Clone)]
struct TagKmerPosting {
    ref_idx: u8,
    ref_pos: u16,
}

struct BuiltInFusionTagIndex {
    ref_kinds: [BuiltInFusionTagKind; NUM_REFS],
    ref_spans: [(u16, u16); NUM_REFS],
    ref_residues: Vec<Residue>,
    kmer3_offsets: Box<[u16; KMER3_SPACE + 1]>,
    kmer3_postings: Vec<TagKmerPosting>,
}

impl BuiltInFusionTagIndex {
    #[inline]
    fn ref_slice(&self, ref_idx: usize) -> &[Residue] {
        let (s, e) = self.ref_spans[ref_idx];
        &self.ref_residues[usize::from(s)..usize::from(e)]
    }
}

#[inline]
fn encode_kmer3(a: Residue, b: Residue, c: Residue) -> Option<usize> {
    let ia = a.as_usize();
    let ib = b.as_usize();
    let ic = c.as_usize();
    if ia < 20 && ib < 20 && ic < 20 {
        Some(ia * 400 + ib * 20 + ic)
    } else {
        None
    }
}

static BUILTIN_FUSION_INDEX: LazyLock<BuiltInFusionTagIndex> = LazyLock::new(|| {
    let mut ref_kinds = [BuiltInFusionTagKind::Mbp; NUM_REFS];
    let mut ref_spans = [(0u16, 0u16); NUM_REFS];
    let mut ref_residues = Vec::with_capacity(2800);
    let mut counts = vec![0u16; KMER3_SPACE];

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Total reference sequence corpus is ~2,765 aa << u16::MAX"
    )]
    for (idx, raw) in RAW_TAG_REFS.iter().enumerate() {
        ref_kinds[idx] = raw.kind;
        let start = ref_residues.len() as u16;
        for b in raw.seq.bytes() {
            if let Some(r) = Residue::from_ascii(b) {
                ref_residues.push(r);
            }
        }
        let end = ref_residues.len() as u16;
        ref_spans[idx] = (start, end);
        let slice = &ref_residues[usize::from(start)..usize::from(end)];
        for w in slice.windows(3) {
            if let Some(code) = encode_kmer3(w[0], w[1], w[2]) {
                counts[code] = counts[code].saturating_add(1);
            }
        }
    }

    let mut offsets_vec = vec![0u16; KMER3_SPACE + 1];
    let mut running = 0u16;
    for k in 0..KMER3_SPACE {
        offsets_vec[k] = running;
        running = running.saturating_add(counts[k]);
    }
    offsets_vec[KMER3_SPACE] = running;

    let mut kmer3_postings = vec![
        TagKmerPosting {
            ref_idx: 0,
            ref_pos: 0,
        };
        usize::from(running)
    ];
    let mut write_cursor = offsets_vec[..KMER3_SPACE].to_vec();

    #[expect(
        clippy::cast_possible_truncation,
        reason = "NUM_REFS == 15 fits in u8 and ref_pos < MAX_REF_LEN == 495 fits in u16"
    )]
    for (idx, &(start, end)) in ref_spans.iter().enumerate() {
        let slice = &ref_residues[usize::from(start)..usize::from(end)];
        for (pos, w) in slice.windows(3).enumerate() {
            if let Some(code) = encode_kmer3(w[0], w[1], w[2]) {
                let dst = usize::from(write_cursor[code]);
                kmer3_postings[dst] = TagKmerPosting {
                    ref_idx: idx as u8,
                    ref_pos: pos as u16,
                };
                write_cursor[code] = write_cursor[code].saturating_add(1);
            }
        }
    }

    let mut kmer3_offsets = Box::new([0u16; KMER3_SPACE + 1]);
    kmer3_offsets.copy_from_slice(&offsets_vec);

    BuiltInFusionTagIndex {
        ref_kinds,
        ref_spans,
        ref_residues,
        kmer3_offsets,
        kmer3_postings,
    }
});

// ---------------------------------------------------------------------------
// Cassette-Decoupled Anchor & Opposite-Cassette Boundaries
// ---------------------------------------------------------------------------

#[derive(Copy, Clone)]
struct FusionAnchors {
    outer_sp: usize,
    n_tag_only_end: usize,
    c_tag_only_start: usize,
    n_anchor_end: usize,
    c_anchor_start: usize,
}

fn compute_fusion_anchors(
    construct_slice: PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> FusionAnchors {
    let residues = construct_slice.residues();
    let seq_len = residues.len();
    let outer_sp_opt = resolve_construct_sp_cleavage_end(construct_slice, sp_override);
    let outer_sp = usize::from(outer_sp_opt.unwrap_or(0)).min(seq_len);

    let cassette = scan_terminal_engineering_cassettes(residues, outer_sp_opt);
    let tag_only = scan_terminal_tag_only_bounds(residues, outer_sp_opt);

    let has_n_tag = cassette
        .detected_tags
        .iter()
        .any(|t| t.terminus == TagTerminus::NTerm);
    let n_protease_anchored = cassette.n_protease.cleavable().is_some_and(|np| {
        if has_n_tag {
            np.motif_start <= tag_only.n_tag_end.saturating_add(12)
        } else {
            np.motif_start <= outer_sp.saturating_add(12)
        }
    });
    let n_base = outer_sp.max(tag_only.n_tag_end);
    let n_anchor_end = if n_protease_anchored {
        n_base.max(cassette.n_synthetic_end)
    } else {
        n_base
    };

    let has_c_tag = cassette
        .detected_tags
        .iter()
        .any(|t| t.terminus == TagTerminus::CTerm);
    let c_protease_anchored = cassette.c_protease.cleavable().is_some_and(|cp| {
        if has_c_tag {
            cp.motif_recognition_end.saturating_add(12) >= tag_only.c_tag_start
        } else {
            seq_len.saturating_sub(cp.motif_recognition_end) <= 12
        }
    });
    let c_anchor_start = if c_protease_anchored {
        tag_only.c_tag_start.min(cassette.c_synthetic_start)
    } else {
        tag_only.c_tag_start
    };

    FusionAnchors {
        outer_sp,
        n_tag_only_end: tag_only.n_tag_end,
        c_tag_only_start: tag_only.c_tag_start,
        n_anchor_end,
        c_anchor_start,
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Per-Reference Gate-1-Legal 3-Mer Diagonal Prefilter (Zero Heap)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone)]
struct RefTermGeometry {
    subwin_start: usize,
    subwin_end: usize,
    diag_lo: isize,
    diag_hi: isize,
}

#[expect(
    clippy::cast_possible_wrap,
    reason = "seq_len <= u16::MAX and ref_len <= MAX_REF_LEN == 495 fit comfortably in isize"
)]
fn ref_term_geometry(
    ref_len: usize,
    seq_len: usize,
    anchors: FusionAnchors,
    terminus: FusionTagTerminus,
) -> RefTermGeometry {
    match terminus {
        FusionTagTerminus::NTerm => {
            let subwin_start = 0;
            let subwin_end =
                (anchors.n_anchor_end + MAX_TERMINAL_OFFSET + ref_len + BAND_W).min(seq_len);
            let diag_lo = -((ref_len * 30 / 100) as isize) - (BAND_W as isize);
            let diag_hi = (anchors.n_anchor_end + MAX_TERMINAL_OFFSET + BAND_W) as isize;
            RefTermGeometry {
                subwin_start,
                subwin_end,
                diag_lo,
                diag_hi,
            }
        }
        FusionTagTerminus::CTerm => {
            let subwin_start = anchors
                .c_anchor_start
                .saturating_sub(MAX_TERMINAL_OFFSET + ref_len + BAND_W);
            let subwin_end = seq_len;
            let diag_lo = (anchors.c_anchor_start as isize)
                - (MAX_TERMINAL_OFFSET as isize)
                - (ref_len as isize)
                - (BAND_W as isize);
            let diag_hi = (seq_len as isize) - ((ref_len * 70 / 100) as isize) + (BAND_W as isize);
            RefTermGeometry {
                subwin_start,
                subwin_end,
                diag_lo,
                diag_hi,
            }
        }
    }
}

#[derive(Copy, Clone)]
struct Stage1Candidate {
    ref_idx: usize,
    subwin_start: usize,
    subwin_end: usize,
    d_sub: isize,
}

#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "q_pos and ref_pos <= u16::MAX fit in isize; diag >= geom.diag_lo guarantees non-negative offset"
)]
fn collect_stage1_candidates(
    index: &BuiltInFusionTagIndex,
    residues: &[Residue],
    anchors: FusionAnchors,
    terminus: FusionTagTerminus,
) -> Vec<Stage1Candidate> {
    let seq_len = residues.len();
    let mut geoms = [RefTermGeometry {
        subwin_start: 0,
        subwin_end: 0,
        diag_lo: 0,
        diag_hi: 0,
    }; NUM_REFS];
    for (idx, slot) in geoms.iter_mut().enumerate() {
        let ref_len = index.ref_slice(idx).len();
        *slot = ref_term_geometry(ref_len, seq_len, anchors, terminus);
    }

    let (scan_start, scan_end) = match terminus {
        FusionTagTerminus::NTerm => (
            0usize,
            (anchors.n_anchor_end + MAX_TERMINAL_OFFSET + MAX_REF_LEN + BAND_W).min(seq_len),
        ),
        FusionTagTerminus::CTerm => (
            anchors
                .c_anchor_start
                .saturating_sub(MAX_TERMINAL_OFFSET + MAX_REF_LEN + BAND_W),
            seq_len,
        ),
    };
    if scan_end.saturating_sub(scan_start) < 3 {
        return Vec::new();
    }

    let mut bins = [[0u16; MAX_DIAG_BINS]; NUM_REFS];
    let offsets = &index.kmer3_offsets;
    let postings = &index.kmer3_postings;

    for q_pos in scan_start..=(scan_end - 3) {
        let Some(code) = encode_kmer3(residues[q_pos], residues[q_pos + 1], residues[q_pos + 2])
        else {
            continue;
        };
        let p_s = usize::from(offsets[code]);
        let p_e = usize::from(offsets[code + 1]);
        for post in &postings[p_s..p_e] {
            let r_idx = usize::from(post.ref_idx);
            let geom = geoms[r_idx];
            if q_pos < geom.subwin_start || q_pos >= geom.subwin_end {
                continue;
            }
            let diag = (q_pos as isize) - (usize::from(post.ref_pos) as isize);
            if diag < geom.diag_lo || diag > geom.diag_hi {
                continue;
            }
            let bin = (((diag - geom.diag_lo) as usize) >> DIAG_BIN_SHIFT).min(MAX_DIAG_BINS - 1);
            bins[r_idx][bin] = bins[r_idx][bin].saturating_add(1);
        }
    }

    let mut out = Vec::new();
    for (r_idx, ref_bins) in bins.iter().enumerate() {
        let ref_len = index.ref_slice(r_idx).len();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ref_len <= MAX_REF_LEN == 495 so (ref_len / 25).max(3) <= 19 fits in u16"
        )]
        let min_hits = ((ref_len / 25).max(3)) as u16;
        let mut best_pair = 0u16;
        let mut best_b = 0usize;
        for b in 0..(MAX_DIAG_BINS - 1) {
            let pair = ref_bins[b].saturating_add(ref_bins[b + 1]);
            if pair > best_pair {
                best_pair = pair;
                best_b = b;
            }
        }
        if best_pair >= min_hits {
            let geom = geoms[r_idx];
            let d_center_full = geom.diag_lo + ((best_b << DIAG_BIN_SHIFT) as isize) + 8;
            let d_sub = d_center_full - (geom.subwin_start as isize);
            out.push(Stage1Candidate {
                ref_idx: r_idx,
                subwin_start: geom.subwin_start,
                subwin_end: geom.subwin_end,
                d_sub,
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Stage 2: Banded Local Smith-Waterman Gotoh DP (Stack Rows + Flat 1D Trace)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone)]
struct LocalTagAlignment {
    q_start_0based: usize,
    q_end_0based: usize,
    ref_start_0based: usize,
    ref_end_0based: usize,
    identity_pct: u8,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum TraceState {
    Match,
    GapInRef,
    GapInQuery,
}

#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "ref_seq.len() <= 495 and query_sub.len() <= u16::MAX fit in isize; j_signed >= 1 guarantees positive usize"
)]
fn align_banded_local_sw(
    ref_seq: &[Residue],
    query_sub: &[Residue],
    d_sub: isize,
) -> Option<LocalTagAlignment> {
    let m = ref_seq.len();
    let n = query_sub.len();
    if m == 0 || n == 0 {
        return None;
    }

    let mut prev_h = [0i32; BAND_WIDTH];
    let mut prev_f = [NEG_INF; BAND_WIDTH];
    let mut curr_h = [0i32; BAND_WIDTH];
    let mut curr_f = [NEG_INF; BAND_WIDTH];
    let mut trace = vec![0u8; m * BAND_WIDTH];

    let mut best_h = 0i32;
    let mut best_i = 0usize;
    let mut best_k = 0usize;

    for i in 1..=m {
        let r_row = &BLOSUM62_SCORES[ref_seq[i - 1].as_usize()];
        let row_base = (i - 1) * BAND_WIDTH;
        let mut e_val = NEG_INF;

        for k in 0..BAND_WIDTH {
            let j_signed = (i as isize) + d_sub - (BAND_W as isize) + (k as isize);
            if j_signed < 1 || j_signed > (n as isize) {
                curr_h[k] = 0;
                curr_f[k] = NEG_INF;
                e_val = NEG_INF;
                continue;
            }
            let j = j_signed as usize;
            let q_aa = query_sub[j - 1];
            let diag = prev_h[k] + i32::from(r_row[q_aa.as_usize()]);

            let e_ext_bit = if k > 0 && j > 1 {
                let open_e = curr_h[k - 1] - GAP_OPEN_EXT;
                let ext_e = e_val - GAP_EXT;
                if ext_e >= open_e {
                    e_val = ext_e;
                    TRACE_EXT_E
                } else {
                    e_val = open_e;
                    0
                }
            } else {
                e_val = NEG_INF;
                0
            };

            let f_ext_bit = if k + 1 < BAND_WIDTH && i > 1 {
                let open_f = prev_h[k + 1] - GAP_OPEN_EXT;
                let ext_f = prev_f[k + 1] - GAP_EXT;
                if ext_f >= open_f {
                    curr_f[k] = ext_f;
                    TRACE_EXT_F
                } else {
                    curr_f[k] = open_f;
                    0
                }
            } else {
                curr_f[k] = NEG_INF;
                0
            };

            let mut h = 0i32;
            let mut dir = TRACE_STOP;
            if diag > h {
                h = diag;
                dir = TRACE_DIAG;
            }
            if e_val > h {
                h = e_val;
                dir = TRACE_LEFT_E;
            }
            if curr_f[k] > h {
                h = curr_f[k];
                dir = TRACE_UP_F;
            }
            curr_h[k] = h;
            trace[row_base + k] = dir | e_ext_bit | f_ext_bit;
            if h > best_h {
                best_h = h;
                best_i = i;
                best_k = k;
            }
        }
        prev_h = curr_h;
        prev_f = curr_f;
    }

    if best_h <= 0 || best_i == 0 {
        return None;
    }
    traceback_banded_local_sw(ref_seq, query_sub, &trace, d_sub, best_i, best_k)
}

#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "Alignment indices are bounded by m <= 495 and n <= u16::MAX; identity percentage is clamped to 0..=100"
)]
fn traceback_banded_local_sw(
    ref_seq: &[Residue],
    query_sub: &[Residue],
    trace: &[u8],
    d_sub: isize,
    best_i: usize,
    best_k: usize,
) -> Option<LocalTagAlignment> {
    let m = ref_seq.len();
    let best_j_signed = (best_i as isize) + d_sub - (BAND_W as isize) + (best_k as isize);
    if best_j_signed < 1 {
        return None;
    }
    let ref_end = best_i;
    let q_end = best_j_signed as usize;

    let mut i = best_i;
    let mut k = best_k;
    let mut j = q_end;
    let mut state = TraceState::Match;
    let mut matches = 0usize;
    let mut aln_len = 0usize;
    let mut ref_start = ref_end;
    let mut q_start = q_end;

    while i > 0 && j > 0 {
        let cell = trace[(i - 1) * BAND_WIDTH + k];
        match state {
            TraceState::Match => match cell & TRACE_DIR_MASK {
                TRACE_DIAG => {
                    if ref_seq[i - 1] == query_sub[j - 1] {
                        matches += 1;
                    }
                    aln_len += 1;
                    i -= 1;
                    j -= 1;
                    ref_start = i;
                    q_start = j;
                }
                TRACE_LEFT_E => {
                    state = TraceState::GapInRef;
                }
                TRACE_UP_F => {
                    state = TraceState::GapInQuery;
                }
                _ => break,
            },
            TraceState::GapInRef => {
                if k == 0 {
                    break;
                }
                aln_len += 1;
                j -= 1;
                k -= 1;
                q_start = j;
                if (cell & TRACE_EXT_E) == 0 {
                    state = TraceState::Match;
                }
            }
            TraceState::GapInQuery => {
                if k + 1 >= BAND_WIDTH {
                    break;
                }
                aln_len += 1;
                i -= 1;
                k += 1;
                ref_start = i;
                if (cell & TRACE_EXT_F) == 0 {
                    state = TraceState::Match;
                }
            }
        }
    }

    let ref_cov_len = ref_end.saturating_sub(ref_start);
    if aln_len == 0
        || matches * 100 < aln_len * MIN_IDENTITY_PCT
        || ref_cov_len * 100 < m * MIN_COVERAGE_PCT
    {
        return None;
    }
    let identity_pct = ((matches * 100) / aln_len).min(100) as u8;
    Some(LocalTagAlignment {
        q_start_0based: q_start,
        q_end_0based: q_end,
        ref_start_0based: ref_start,
        ref_end_0based: ref_end,
        identity_pct,
    })
}

// ---------------------------------------------------------------------------
// Gate 2 & Gate 3: Bounded Tag-Proximal Protease & Cassette-Free Cargo Check
// ---------------------------------------------------------------------------

fn find_ulp1_sumo_cut(
    residues: &[Residue],
    tag_end_0based: usize,
    ref_len: usize,
    ref_end_0based: usize,
) -> Option<ProteaseCutHit> {
    let seq_len = residues.len();
    let expected_gg_end = tag_end_0based.saturating_add(ref_len.saturating_sub(ref_end_0based));
    // Abort Ulp1 if native SUMO C-terminal GG at expected_gg_end is sterically blocked by P1' == Pro.
    if expected_gg_end >= 2
        && expected_gg_end < seq_len
        && residues[expected_gg_end - 2] == Residue::G
        && residues[expected_gg_end - 1] == Residue::G
        && residues[expected_gg_end] == Residue::P
    {
        return None;
    }

    let lo = expected_gg_end.saturating_sub(4).max(4);
    let hi = expected_gg_end
        .saturating_add(4)
        .min(seq_len.saturating_sub(1));
    for gg_end in lo..=hi {
        if residues[gg_end - 2] == Residue::G
            && residues[gg_end - 1] == Residue::G
            && residues[gg_end] != Residue::P
            && matches!(residues[gg_end - 4], Residue::Q | Residue::E | Residue::T)
            && matches!(
                residues[gg_end - 3],
                Residue::I | Residue::T | Residue::V | Residue::A
            )
        {
            return Some(ProteaseCutHit {
                label: "Ulp1 (SUMO GG↓X)",
                motif_start: gg_end - 4,
                scissile_cut: gg_end,
                motif_recognition_end: gg_end,
            });
        }
    }
    None
}

fn find_n_junction_protease(
    residues: &[Residue],
    kind: BuiltInFusionTagKind,
    tag_end_0based: usize,
    ref_len: usize,
    ref_end_0based: usize,
) -> Option<ProteaseCutHit> {
    if kind == BuiltInFusionTagKind::Sumo
        && let Some(ulp1) = find_ulp1_sumo_cut(residues, tag_end_0based, ref_len, ref_end_0based)
    {
        return Some(ulp1);
    }
    let scan_end = tag_end_0based
        .saturating_add(MAX_FUSION_LINKER_GAP)
        .min(residues.len());
    for pos in tag_end_0based..scan_end {
        if let Some(hit) = match_fusion_protease_at(residues, pos) {
            return Some(hit);
        }
    }
    None
}

fn find_c_junction_protease(
    residues: &[Residue],
    tag_start_0based: usize,
) -> Option<ProteaseCutHit> {
    let scan_start = tag_start_0based.saturating_sub(MAX_FUSION_LINKER_GAP);
    let mut best: Option<ProteaseCutHit> = None;
    for pos in scan_start..tag_start_0based {
        let Some(hit) = match_fusion_protease_at(residues, pos) else {
            continue;
        };
        if hit.scissile_cut > tag_start_0based {
            continue;
        }
        let better = best.is_none_or(|prev| {
            (hit.scissile_cut, hit.motif_start) > (prev.scissile_cut, prev.motif_start)
        });
        if better {
            best = Some(hit);
        }
    }
    best
}

struct RankedHit {
    hit: BuiltInFusionTagHit,
    ref_aligned_len: usize,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "All construct coordinates are clamped to <= u16::MAX before ConstructSpan1 construction"
)]
fn evaluate_terminus_candidates(
    index: &BuiltInFusionTagIndex,
    residues: &[Residue],
    anchors: FusionAnchors,
    terminus: FusionTagTerminus,
) -> Option<BuiltInFusionTagHit> {
    let candidates = collect_stage1_candidates(index, residues, anchors, terminus);
    let mut best: Option<RankedHit> = None;

    for cand in candidates {
        let ref_seq = index.ref_slice(cand.ref_idx);
        let query_sub = &residues[cand.subwin_start..cand.subwin_end];
        let Some(aln) = align_banded_local_sw(ref_seq, query_sub, cand.d_sub) else {
            continue;
        };
        let tag_start_0 = cand.subwin_start + aln.q_start_0based;
        let tag_end_0 = cand.subwin_start + aln.q_end_0based;
        let kind = index.ref_kinds[cand.ref_idx];

        // Gate 1: Terminal placement
        let placement_ok = match terminus {
            FusionTagTerminus::NTerm => tag_start_0 <= anchors.n_anchor_end + MAX_TERMINAL_OFFSET,
            FusionTagTerminus::CTerm => {
                anchors.c_anchor_start.saturating_sub(tag_end_0) <= MAX_TERMINAL_OFFSET
            }
        };
        if !placement_ok {
            continue;
        }

        // Gate 2: Bounded tag-proximal canonical protease between tag and cargo
        let Some(prot) = (match terminus {
            FusionTagTerminus::NTerm => find_n_junction_protease(
                residues,
                kind,
                tag_end_0,
                ref_seq.len(),
                aln.ref_end_0based,
            ),
            FusionTagTerminus::CTerm => find_c_junction_protease(residues, tag_start_0),
        }) else {
            continue;
        };

        // Gate 3: >= 30 aa cassette-free biological cargo remaining after cleavage
        let (cargo_s0, cargo_e0) = match terminus {
            FusionTagTerminus::NTerm => {
                let c_excl = if anchors.c_anchor_start >= prot.motif_recognition_end {
                    anchors.c_anchor_start
                } else {
                    anchors.c_tag_only_start
                };
                (prot.motif_recognition_end, c_excl)
            }
            FusionTagTerminus::CTerm => {
                let n_excl = if anchors.n_anchor_end <= prot.motif_start {
                    anchors.n_anchor_end
                } else {
                    anchors.outer_sp.max(anchors.n_tag_only_end)
                };
                (n_excl, prot.motif_start)
            }
        };
        if cargo_e0.saturating_sub(cargo_s0) < MIN_CARGO_AA {
            continue;
        }

        let Some(tag_span_1based) =
            ConstructSpan1::from_raw_1based((tag_start_0 + 1) as u16, tag_end_0 as u16)
        else {
            continue;
        };
        let Some(cargo_span_1based) =
            ConstructSpan1::from_raw_1based((cargo_s0 + 1) as u16, cargo_e0 as u16)
        else {
            continue;
        };

        let ref_aligned_len = aln.ref_end_0based.saturating_sub(aln.ref_start_0based);
        let hit = BuiltInFusionTagHit {
            kind,
            tag_label: kind.tag_label(terminus),
            protease_label: prot.label,
            terminus,
            tag_span_1based,
            scissile_cut_0based: prot.scissile_cut,
            motif_recognition_end_0based: prot.motif_recognition_end,
            cargo_span_1based,
            identity_pct: aln.identity_pct,
        };

        let is_better = best.as_ref().is_none_or(|prev| {
            (
                ref_aligned_len,
                hit.identity_pct,
                core::cmp::Reverse(hit.kind),
            ) > (
                prev.ref_aligned_len,
                prev.hit.identity_pct,
                core::cmp::Reverse(prev.hit.kind),
            )
        });
        if is_better {
            best = Some(RankedHit {
                hit,
                ref_aligned_len,
            });
        }
    }

    best.map(|r| r.hit)
}

/// Detects a canonical solubility or purification fusion tag (`MBP`, `SUMO`, `GST`, `TrxA`,
/// `NusA`, `GB1`, `ZZ`, `DsbA`, `DsbC`, `HaloTag`, `SNAP`, `SpyCatcher`) at either terminus of
/// `construct_slice` without any vault or disk I/O (`INV-W1A-BUILTIN-FUSION-3GATE-4`).
#[must_use]
pub fn detect_builtin_fusion_tag(
    construct_slice: PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> Option<BuiltInFusionTagHit> {
    let raw_len = construct_slice.len().min(usize::from(u16::MAX));
    if raw_len < MIN_DETECTABLE_SEQ_LEN {
        return None;
    }
    let slice = construct_slice.subslice(0..raw_len)?;
    let residues = slice.residues();
    let anchors = compute_fusion_anchors(slice, sp_override);
    let index = &*BUILTIN_FUSION_INDEX;

    evaluate_terminus_candidates(index, residues, anchors, FusionTagTerminus::NTerm).or_else(|| {
        evaluate_terminus_candidates(index, residues, anchors, FusionTagTerminus::CTerm)
    })
}

/// Scans `expected_gg_end ± 4` for a sterically blocked SUMO/Ulp1 `[QET][ITVA]GG|P` site,
/// matching [`find_ulp1_sumo_cut`]'s alignment-offset tolerance window (`RW-1`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "residues.len() is clamped to <= u16::MAX so 1-based motif coordinates fit u16"
)]
fn find_blocked_ulp1_sumo_site(
    residues: &[Residue],
    tag_end_0based: usize,
    ref_len: usize,
    ref_end_0based: usize,
) -> Option<(usize, ConstructSpan1)> {
    let seq_len = residues.len();
    let expected_gg_end = tag_end_0based.saturating_add(ref_len.saturating_sub(ref_end_0based));
    let lo = expected_gg_end.saturating_sub(4).max(4);
    let hi = expected_gg_end
        .saturating_add(4)
        .min(seq_len.saturating_sub(1));
    for gg_end in lo..=hi {
        if residues[gg_end - 2] == Residue::G
            && residues[gg_end - 1] == Residue::G
            && residues[gg_end] == Residue::P
            && matches!(residues[gg_end - 4], Residue::Q | Residue::E | Residue::T)
            && matches!(
                residues[gg_end - 3],
                Residue::I | Residue::T | Residue::V | Residue::A
            )
            && let Some(motif_span) =
                ConstructSpan1::from_raw_1based((gg_end - 3) as u16, gg_end as u16)
        {
            return Some((gg_end, motif_span));
        }
    }
    None
}

fn find_blocked_n_junction_protease(
    residues: &[Residue],
    tag_end_0based: usize,
) -> Option<BlockedProteaseCandidate> {
    let scan_end = tag_end_0based
        .saturating_add(MAX_FUSION_LINKER_GAP)
        .min(residues.len());
    for pos in tag_end_0based..scan_end {
        if let Some(blk) = match_protease_site_at(residues, pos, ProteaseScanScope::FusionJunction)
            .and_then(ProteaseMatch::blocked)
            && blk.motif_end <= residues.len()
        {
            return Some(blk);
        }
    }
    None
}

struct BlockedJunctionMatch {
    protease_label: &'static str,
    scissile_cut: usize,
    motif_recognition_end: usize,
    motif_span: ConstructSpan1,
    p1_prime: Residue,
    is_ulp1_sumo: bool,
}

fn find_blocked_n_junction_match(
    residues: &[Residue],
    kind: BuiltInFusionTagKind,
    tag_end_0based: usize,
    ref_len: usize,
    ref_end_0based: usize,
) -> Option<BlockedJunctionMatch> {
    if kind == BuiltInFusionTagKind::Sumo
        && let Some((gg_end, motif_span)) =
            find_blocked_ulp1_sumo_site(residues, tag_end_0based, ref_len, ref_end_0based)
    {
        return Some(BlockedJunctionMatch {
            protease_label: "Ulp1 (SUMO GG↓X)",
            scissile_cut: gg_end,
            motif_recognition_end: gg_end.saturating_add(1).min(residues.len()),
            motif_span,
            p1_prime: Residue::P,
            is_ulp1_sumo: true,
        });
    }
    let blk = find_blocked_n_junction_protease(residues, tag_end_0based)?;
    let motif_span = blk.motif_span()?;
    Some(BlockedJunctionMatch {
        protease_label: blk.label(),
        scissile_cut: blk.motif_start + blk.core_len,
        motif_recognition_end: blk.motif_end,
        motif_span,
        p1_prime: blk.p1_prime,
        is_ulp1_sumo: false,
    })
}

/// Vault-independent built-in detector for an N-terminal large solubility/purification fusion
/// tag whose junction protease cleavage site is sterically blocked (`Ulp1 GG|P`, `TEV ENLYFQ|P`,
/// `HRV-3C LEVLFQ|P`, or non-canonical `HRV-3C LEVLFQ|XP` with `X != G` and `P2' == P` such as
/// `LEVLFQ|AP`; `RW-1`, `INV-HRV3C-NONCANONICAL-P1P2-BLOCK-5`), with no superseding downstream
/// cleavable site-specific protease and `>= 30 aa` downstream cargo.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Construct coordinates are clamped to <= u16::MAX before ConstructSpan1 construction"
)]
pub fn detect_blocked_builtin_fusion_site(
    construct_slice: PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> Option<LargeFusionTagHit> {
    let raw_len = construct_slice.len().min(usize::from(u16::MAX));
    if raw_len < MIN_DETECTABLE_SEQ_LEN {
        return None;
    }
    let slice = construct_slice.subslice(0..raw_len)?;
    let residues = slice.residues();
    let anchors = compute_fusion_anchors(slice, sp_override);
    let index = &*BUILTIN_FUSION_INDEX;
    let candidates = collect_stage1_candidates(index, residues, anchors, FusionTagTerminus::NTerm);

    let mut best: Option<(usize, u8, LargeFusionTagHit)> = None;
    for cand in candidates {
        let kind = index.ref_kinds[cand.ref_idx];
        let ref_seq = index.ref_slice(cand.ref_idx);
        let query_sub = &residues[cand.subwin_start..cand.subwin_end];
        let Some(aln) = align_banded_local_sw(ref_seq, query_sub, cand.d_sub) else {
            continue;
        };
        let tag_start_0 = cand.subwin_start + aln.q_start_0based;
        let tag_end_0 = cand.subwin_start + aln.q_end_0based;
        if tag_start_0 > anchors.n_anchor_end + MAX_TERMINAL_OFFSET {
            continue;
        }
        // Symmetry with `.pdom` path: if any cleavable Ulp1 or downstream protease supersedes
        // the junction within `MAX_FUSION_LINKER_GAP`, do not report a blocked fusion site.
        if find_n_junction_protease(residues, kind, tag_end_0, ref_seq.len(), aln.ref_end_0based)
            .is_some()
        {
            continue;
        }
        let Some(m) = find_blocked_n_junction_match(
            residues,
            kind,
            tag_end_0,
            ref_seq.len(),
            aln.ref_end_0based,
        ) else {
            continue;
        };
        let c_excl = if anchors.c_anchor_start >= m.motif_recognition_end {
            anchors.c_anchor_start
        } else {
            anchors.c_tag_only_start
        };
        if c_excl.saturating_sub(m.scissile_cut) < MIN_CARGO_AA {
            continue;
        }
        let tag_span_end = if m.is_ulp1_sumo {
            m.scissile_cut
        } else {
            tag_end_0
        };
        let Some(tag_span) =
            ConstructSpan1::from_raw_1based((tag_start_0 + 1) as u16, tag_span_end as u16)
        else {
            continue;
        };
        let ref_aligned_len = aln.ref_end_0based.saturating_sub(aln.ref_start_0based);
        let hit = LargeFusionTagHit {
            kind: kind.to_terminal_tag_kind(),
            tag_span,
            protease_label: m.protease_label,
            scissile_cut: m.scissile_cut,
            motif_recognition_end: m.motif_recognition_end,
            cleavage_status: LargeFusionCleavageStatus::BlockedProtease {
                motif_span: m.motif_span,
                p1_prime: m.p1_prime,
            },
        };
        if best.as_ref().is_none_or(|(prev_len, prev_id, _)| {
            (ref_aligned_len, aln.identity_pct) > (*prev_len, *prev_id)
        }) {
            best = Some((ref_aligned_len, aln.identity_pct, hit));
        }
    }
    best.map(|(_, _, hit)| hit)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EGFP_SEQ: &str = concat!(
        "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
        "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
        "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
    );

    const MCHERRY_SEQ: &str = concat!(
        "MVSKGEEDNMAIIKEFMRFKVHMEGSVNGHEFEIEGEGEGRPYEGTQTAKLKVTKGGPLPFAWDILSPQFMYGSKAYVKH",
        "PADIPDYLKLSFPEGFKWERVMNFEDGGVVTVTQDSSLQDGEFIYKVKLRGTNFPSDGPVMQKKTMGWEASSERMYPEDG",
        "ALKGEIKQRLKLKDGGHYDAEVKTTYKAKKPVQLPGAYNVNIKLDITSHNEDYTIVEQYERAEGRHSTGGMDELYK"
    );

    const T4L_TARGET: &str = concat!(
        "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILR",
        "NAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDA",
        "YKNL"
    );

    fn parse_seq(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    fn detect(seq_str: &str) -> Option<BuiltInFusionTagHit> {
        let res = parse_seq(seq_str);
        detect_builtin_fusion_tag(
            PolypeptideSlice::full_length(&res),
            SignalPeptideOverride::Predicted,
        )
    }

    fn ref_str(kind: BuiltInFusionTagKind) -> &'static str {
        RAW_TAG_REFS
            .iter()
            .find(|r| r.kind == kind)
            .expect("ref exists")
            .seq
    }

    #[test]
    fn positive_his6_mbp_tev_gfp_and_to_large_fusion_tag_hit() {
        let mbp = ref_str(BuiltInFusionTagKind::Mbp);
        let prefix = format!("MHHHHHHSSG{mbp}GGGGSENLYFQG");
        let full = format!("{prefix}{EGFP_SEQ}");
        let hit = detect(&full).expect("His6-MBP-TEV-GFP must be detected");
        assert_eq!(hit.kind, BuiltInFusionTagKind::Mbp);
        assert_eq!(hit.tag_label, "N-term MBP");
        assert_eq!(hit.protease_label, "TEV (ENLYFQ↓X)");
        assert_eq!(hit.terminus, FusionTagTerminus::NTerm);
        assert_eq!(hit.identity_pct, 100);
        assert_eq!(
            hit.cargo_span_1based.start_1based(),
            u16::try_from(prefix.len() + 1).unwrap()
        );
        assert_eq!(
            hit.cargo_span_1based.end_1based(),
            u16::try_from(full.len()).unwrap()
        );
        let large = hit
            .to_large_fusion_tag_hit()
            .expect("NTerm hit must convert to LargeFusionTagHit");
        assert_eq!(large.kind, crate::biophysics::TerminalTagKind::Mbp);
        assert_eq!(large.tag_span, hit.tag_span_1based);
        assert_eq!(large.scissile_cut, hit.scissile_cut_0based);
        assert_eq!(
            large.motif_recognition_end,
            hit.motif_recognition_end_0based
        );
    }

    #[test]
    fn positive_sumo_isoforms_ulp1_and_gst_hrv3c() {
        // Yeast Smt3 with pET28 His6-Thrombin leader + flush Ulp1 cut
        let smt3 = RAW_TAG_REFS[1].seq;
        let pet_sumo = format!("MGSSHHHHHHSSGLVPRGSH{smt3}{T4L_TARGET}");
        let h_smt3 = detect(&pet_sumo).expect("His6-Smt3-Ulp1-target must detect");
        assert_eq!(h_smt3.kind, BuiltInFusionTagKind::Sumo);
        assert_eq!(h_smt3.protease_label, "Ulp1 (SUMO GG↓X)");
        assert_eq!(h_smt3.scissile_cut_0based, 20 + smt3.len());
        assert_eq!(
            h_smt3.cargo_span_1based.start_1based(),
            u16::try_from(20 + smt3.len() + 1).unwrap()
        );

        // Human SUMO1 + SUMO2
        for (idx, name) in [(2usize, "SUMO1"), (3usize, "SUMO2")] {
            let s = RAW_TAG_REFS[idx].seq;
            let h = detect(&format!("MHHHHHH{s}{T4L_TARGET}"))
                .unwrap_or_else(|| panic!("{name} must detect"));
            assert_eq!(h.kind, BuiltInFusionTagKind::Sumo);
            assert_eq!(h.protease_label, "Ulp1 (SUMO GG↓X)");
        }

        // GST-HRV3C-target
        let gst = ref_str(BuiltInFusionTagKind::Gst);
        let h_gst =
            detect(&format!("{gst}LEVLFQGP{T4L_TARGET}")).expect("GST-HRV3C-target must detect");
        assert_eq!(h_gst.kind, BuiltInFusionTagKind::Gst);
        assert_eq!(h_gst.protease_label, "HRV-3C (LEVLFQ↓GP)");
        assert_eq!(
            h_gst.cargo_span_1based.start_1based(),
            u16::try_from(gst.len() + 8 + 1).unwrap()
        );
    }

    #[test]
    fn positive_cterm_fusions_and_short_cargo_nc_symmetry() {
        let mbp = ref_str(BuiltInFusionTagKind::Mbp);
        // Full target-TEV-MBP
        let cterm_full = format!("{EGFP_SEQ}ENLYFQG{mbp}");
        let hit = detect(&cterm_full).expect("Target-TEV-MBP must detect");
        assert_eq!(hit.kind, BuiltInFusionTagKind::Mbp);
        assert_eq!(hit.terminus, FusionTagTerminus::CTerm);
        assert_eq!(hit.tag_label, "C-term MBP");
        assert_eq!(hit.protease_label, "TEV (ENLYFQ↓X)");
        assert_eq!(hit.cargo_span_1based.start_1based(), 1);
        assert_eq!(
            hit.cargo_span_1based.end_1based(),
            u16::try_from(EGFP_SEQ.len()).unwrap()
        );
        assert!(hit.to_large_fusion_tag_hit().is_none());

        // Short 40-aa cargo: Target(40 aa)-TEV-MBP must NOT be swallowed by cassette.n_protease
        let short40 = &T4L_TARGET[..40];
        let hit40 =
            detect(&format!("{short40}ENLYFQG{mbp}")).expect("Target(40 aa)-TEV-MBP must detect");
        assert_eq!(hit40.terminus, FusionTagTerminus::CTerm);
        assert_eq!(
            hit40.cargo_span_1based,
            ConstructSpan1::from_raw_1based(1, 40).unwrap()
        );

        // His6(10 aa) + Target(35 aa) + TEV + MBP -> cargo_span == 11..=45
        let short35 = &T4L_TARGET[..35];
        let hit_his35 = detect(&format!("MHHHHHHSSG{short35}ENLYFQG{mbp}"))
            .expect("His6(10)-Target(35 aa)-TEV-MBP must detect");
        assert_eq!(hit_his35.terminus, FusionTagTerminus::CTerm);
        assert_eq!(
            hit_his35.cargo_span_1based,
            ConstructSpan1::from_raw_1based(11, 45).unwrap()
        );
    }

    #[test]
    fn positive_remaining_eight_canonical_partners_and_variant_tolerance() {
        // TrxA + Enterokinase
        let h_trx = detect(&format!(
            "MHHHHHH{}DDDDK{T4L_TARGET}",
            ref_str(BuiltInFusionTagKind::TrxA)
        ))
        .expect("TrxA-Enterokinase");
        assert_eq!(h_trx.kind, BuiltInFusionTagKind::TrxA);
        assert_eq!(h_trx.protease_label, "Enterokinase (DDDDK↓X)");

        // NusA + Factor Xa behind a 64-aa N-leader (zero truncation on NusA!)
        let leader64 = "MHHHHHHSSSAWSHPQFEKGGGSGGGSGGSAWSHPQFEKGGGGSDYKDDDDKGGGGSGGGGSGG";
        assert_eq!(leader64.len(), 64);
        let h_nusa = detect(&format!(
            "{leader64}{}IEGR{T4L_TARGET}",
            ref_str(BuiltInFusionTagKind::NusA)
        ))
        .expect("64aa-leader + NusA + FactorXa must not truncate");
        assert_eq!(h_nusa.kind, BuiltInFusionTagKind::NusA);
        assert_eq!(h_nusa.protease_label, "Factor Xa (IEGR↓X)");

        // GB1 + Thrombin behind SP(26) + 15-aa spacer (zero truncation on short tag!)
        let sp26 = "MKIKTGARILALSALTTMMFSASALA";
        let spacer15 = "GGGGSGGGGSGGGGS";
        let h_gb1 = detect(&format!(
            "{sp26}{spacer15}{}LVPRGS{T4L_TARGET}",
            ref_str(BuiltInFusionTagKind::Gb1)
        ))
        .expect("SP(26)-Spacer(15)-GB1-Thrombin must detect");
        assert_eq!(h_gb1.kind, BuiltInFusionTagKind::Gb1);
        assert_eq!(h_gb1.protease_label, "Thrombin (LVPR↓GS)");

        // Tandem ZZ + TEV claims full 116-aa dimer
        let zz = RAW_TAG_REFS[8].seq;
        let h_zz = detect(&format!("M{zz}ENLYFQG{T4L_TARGET}")).expect("ZZ-TEV");
        assert_eq!(h_zz.kind, BuiltInFusionTagKind::Zz);
        assert!(h_zz.tag_span_1based.len() >= 110);

        // DsbA + WELQut
        let h_dsba = detect(&format!(
            "{}WELQ{T4L_TARGET}",
            ref_str(BuiltInFusionTagKind::DsbA)
        ))
        .expect("DsbA-WELQut");
        assert_eq!(h_dsba.kind, BuiltInFusionTagKind::DsbA);
        assert_eq!(h_dsba.protease_label, "WELQut (WELQ↓X)");

        // DsbC + HRV-3C
        let h_dsbc = detect(&format!(
            "{}LEVLFQGP{T4L_TARGET}",
            ref_str(BuiltInFusionTagKind::DsbC)
        ))
        .expect("DsbC-HRV3C");
        assert_eq!(h_dsbc.kind, BuiltInFusionTagKind::DsbC);

        // HaloTag + TEV
        let h_halo = detect(&format!(
            "{}ENLYFQG{T4L_TARGET}",
            ref_str(BuiltInFusionTagKind::HaloTag)
        ))
        .expect("HaloTag-TEV");
        assert_eq!(h_halo.kind, BuiltInFusionTagKind::HaloTag);

        // SNAP + HRV-3C
        let h_snap = detect(&format!(
            "{}LEVLFQGP{T4L_TARGET}",
            ref_str(BuiltInFusionTagKind::Snap)
        ))
        .expect("SNAP-HRV3C");
        assert_eq!(h_snap.kind, BuiltInFusionTagKind::Snap);

        // SpyCatcher001 (variant ~88% id) + TEV and SpyCatcher003 + Sortase A
        let sc001 = "GAMVDTLSGLSSEQGQSGDMTIEEDSATHIKFSKRDEDGKELAGATMELRDSSGKTISTWISDGQVKDFYLYPGKYTFVETAAPDGYEVATAITFTVNEQGQVTVNGKATKGDAHI";
        let h_sc1 = detect(&format!("{sc001}ENLYFQG{T4L_TARGET}")).expect("SpyCatcher001-TEV");
        assert_eq!(h_sc1.kind, BuiltInFusionTagKind::SpyCatcher);
        assert!(h_sc1.identity_pct >= 75);

        let h_sc3 = detect(&format!(
            "{}LPETG{T4L_TARGET}",
            ref_str(BuiltInFusionTagKind::SpyCatcher)
        ))
        .expect("SpyCatcher003-SortaseA");
        assert_eq!(h_sc3.kind, BuiltInFusionTagKind::SpyCatcher);
        assert_eq!(h_sc3.protease_label, "Sortase A (LPXT↓G)");

        // ~77%-identity indel-bearing GB1 variant verifies Stage-1 pigeonhole sensitivity
        let mut gb1_var: Vec<u8> = ref_str(BuiltInFusionTagKind::Gb1).bytes().collect();
        for pos in [4usize, 10, 16, 22, 28, 34, 40, 46, 51] {
            gb1_var[pos] = if gb1_var[pos] == b'A' { b'S' } else { b'A' };
        }
        gb1_var.insert(25, b'G');
        let gb1_var_str = String::from_utf8(gb1_var).unwrap();
        let h_gb1_var = detect(&format!("{gb1_var_str}ENLYFQG{T4L_TARGET}"))
            .expect("~77% identity indel-bearing GB1 variant must detect");
        assert_eq!(h_gb1_var.kind, BuiltInFusionTagKind::Gb1);
        assert!(h_gb1_var.identity_pct >= 75);

        // ~82%-identity MBP variant with point substitutions + 2-aa insertion
        let mut mbp_var: Vec<u8> = ref_str(BuiltInFusionTagKind::Mbp).bytes().collect();
        for pos in (5..mbp_var.len()).step_by(6) {
            mbp_var[pos] = if mbp_var[pos] == b'A' { b'S' } else { b'A' };
        }
        mbp_var.splice(150..150, *b"GS");
        let mbp_var_str = String::from_utf8(mbp_var).unwrap();
        let h_mbp_var = detect(&format!("MHHHHHH{mbp_var_str}ENLYFQG{EGFP_SEQ}"))
            .expect("~82% identity MBP variant with 2-aa indel must detect");
        assert_eq!(h_mbp_var.kind, BuiltInFusionTagKind::Mbp);
        assert!(h_mbp_var.identity_pct >= 75);
    }

    #[test]
    fn tag_proximal_tie_breaking_and_internal_homolog_anti_hijack() {
        let mbp = ref_str(BuiltInFusionTagKind::Mbp);
        // Tag-proximal tie-breaking: TEV closer to MBP wins over cargo IEGR
        let n_tie = format!("{mbp}ENLYFQG{T4L_TARGET}IEGR{T4L_TARGET}");
        let h_n = detect(&n_tie).expect("MBP-TEV-CargoWithIEGR");
        assert_eq!(h_n.protease_label, "TEV (ENLYFQ↓X)");

        let c_tie = format!(
            "{}IEGR{}ENLYFQG{mbp}",
            &T4L_TARGET[..40],
            &T4L_TARGET[40..55]
        );
        let h_c = detect(&c_tie).expect("TargetWithLateIEGR-TEV-MBP");
        assert_eq!(h_c.terminus, FusionTagTerminus::CTerm);
        assert_eq!(h_c.protease_label, "TEV (ENLYFQ↓X)");
        assert_eq!(h_c.cargo_span_1based.end_1based(), 59);

        // Internal 100%-identical TrxA inside cargo must NOT hijack ~82%-identical terminal TrxA
        let trxa = ref_str(BuiltInFusionTagKind::TrxA);
        let mut trxa_82: Vec<u8> = trxa.bytes().collect();
        for pos in (3..trxa_82.len()).step_by(6) {
            trxa_82[pos] = if trxa_82[pos] == b'A' { b'S' } else { b'A' };
        }
        let trxa_82_str = String::from_utf8(trxa_82).unwrap();

        let n_hijack = format!("MHHHHHH{trxa_82_str}ENLYFQG{trxa}{T4L_TARGET}");
        let h_nh =
            detect(&n_hijack).expect("NTerm ~82% TrxA must not be hijacked by internal TrxA");
        assert_eq!(h_nh.kind, BuiltInFusionTagKind::TrxA);
        assert_eq!(h_nh.terminus, FusionTagTerminus::NTerm);
        assert!(h_nh.tag_span_1based.start_1based() <= 20);

        let c_hijack = format!("{T4L_TARGET}{trxa}ENLYFQG{trxa_82_str}");
        let h_ch =
            detect(&c_hijack).expect("CTerm ~82% TrxA must not be hijacked by internal TrxA");
        assert_eq!(h_ch.kind, BuiltInFusionTagKind::TrxA);
        assert_eq!(h_ch.terminus, FusionTagTerminus::CTerm);
        assert!(usize::from(h_ch.tag_span_1based.end_1based()) + 10 >= c_hijack.len());
    }

    #[test]
    fn negative_guards_no_cargo_no_protease_reporters_internal_tag_chimeras_and_sumo_blocks() {
        let mbp = ref_str(BuiltInFusionTagKind::Mbp);
        let smt3 = RAW_TAG_REFS[1].seq;

        // 1. MBP alone without cargo -> None
        assert!(detect(mbp).is_none());
        // 2. MBP + TEV + only 20 aa cargo (< 30 aa floor) -> None
        assert!(detect(&format!("{mbp}ENLYFQG{}", &T4L_TARGET[..20])).is_none());
        // 3. MBP-linker-GFP without protease site -> None
        assert!(detect(&format!("{mbp}GGGGSGGGGS{EGFP_SEQ}")).is_none());
        // 4. Non-cleavable MBP + internal cargo IEGR > 64 aa away -> None (both NTerm and CTerm)
        assert!(
            detect(&format!(
                "{mbp}GGGGS{}IEGR{}",
                &T4L_TARGET[..75],
                &T4L_TARGET[75..]
            ))
            .is_none()
        );
        assert!(
            detect(&format!(
                "{}IEGR{}GGGGS{mbp}",
                &T4L_TARGET[..40],
                &T4L_TARGET[40..120]
            ))
            .is_none()
        );
        // 5. Internal MBP behind 50-aa untagged domain + TEV -> None
        assert!(
            detect(&format!(
                "{}ENLYFQG{mbp}LEVLFQGP{T4L_TARGET}",
                &T4L_TARGET[..50]
            ))
            .is_none()
        );
        // 6. Zero-cargo opposite-cassette tag chimeras -> None
        let twin_strep = "WSHPQFEKGGGSGGGSGGSAWSHPQFEK";
        assert!(detect(&format!("{twin_strep}GGGGSENLYFQG{mbp}")).is_none());
        assert!(detect(&format!("{mbp}ENLYFQGGGGGS{twin_strep}")).is_none());
        // 7. Fluorescent reporters explicitly excluded -> None
        assert!(detect(&format!("{EGFP_SEQ}ENLYFQG{T4L_TARGET}")).is_none());
        assert!(detect(&format!("{MCHERRY_SEQ}LEVLFQGP{T4L_TARGET}")).is_none());
        // 8. SUMO P1' == Pro block (even with downstream linker EAGGGGS) & DeltaGG + downstream ETGG -> None
        assert!(detect(&format!("MHHHHHH{smt3}P{T4L_TARGET}")).is_none());
        assert!(detect(&format!("MHHHHHH{smt3}PEAGGGGS{T4L_TARGET}")).is_none());
        let smt3_no_gg = &smt3[..(smt3.len() - 2)];
        assert!(detect(&format!("MHHHHHH{smt3_no_gg}GSGSGSGSGSETGG{T4L_TARGET}")).is_none());
        // 9. FLAG-embedded DDDDK excluded from Enterokinase -> None
        assert!(detect(&format!("{mbp}DYKDDDDK{T4L_TARGET}")).is_none());
    }

    #[test]
    fn latency_budget_1000aa_construct_and_non_fusion_fast_exit() {
        let mbp = ref_str(BuiltInFusionTagKind::Mbp);
        // 1,000-aa fusion construct: His6 + MBP(370) + TEV(7) + repeated cargo
        let mut fusion_str = format!("MHHHHHHSSG{mbp}ENLYFQG");
        while fusion_str.len() < 1000 {
            fusion_str.push_str(T4L_TARGET);
        }
        fusion_str.truncate(1000);
        let fusion_res = parse_seq(&fusion_str);
        assert_eq!(fusion_res.len(), 1000);

        // 1,000-aa non-fusion construct (eGFP + T4L repeats)
        let mut non_fusion_str = String::from(EGFP_SEQ);
        while non_fusion_str.len() < 1000 {
            non_fusion_str.push_str(T4L_TARGET);
        }
        non_fusion_str.truncate(1000);
        let non_fusion_res = parse_seq(&non_fusion_str);
        assert_eq!(non_fusion_res.len(), 1000);

        // Warm up LazyLock index
        assert!(
            detect_builtin_fusion_tag(
                PolypeptideSlice::full_length(&fusion_res),
                SignalPeptideOverride::Predicted,
            )
            .is_some()
        );
        assert!(
            detect_builtin_fusion_tag(
                PolypeptideSlice::full_length(&non_fusion_res),
                SignalPeptideOverride::Predicted,
            )
            .is_none()
        );

        #[cfg(not(debug_assertions))]
        {
            let iters = 200u32;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let hit = detect_builtin_fusion_tag(
                    PolypeptideSlice::full_length(&fusion_res),
                    SignalPeptideOverride::Predicted,
                );
                assert!(hit.is_some());
            }
            let avg_fusion_us = t0.elapsed().as_micros() / u128::from(iters);
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let hit = detect_builtin_fusion_tag(
                    PolypeptideSlice::full_length(&non_fusion_res),
                    SignalPeptideOverride::Predicted,
                );
                assert!(hit.is_none());
            }
            let avg_non_fusion_us = t1.elapsed().as_micros() / u128::from(iters);
            eprintln!(
                "detect_builtin_fusion_tag(1000aa): fusion={avg_fusion_us} us, non_fusion={avg_non_fusion_us} us"
            );
            assert!(
                avg_fusion_us < 500,
                "1000-aa fusion scan averaged {avg_fusion_us} us (budget < 500 us)"
            );
            assert!(
                avg_non_fusion_us < 100,
                "1000-aa non-fusion scan averaged {avg_non_fusion_us} us (budget < 100 us)"
            );
        }
    }
}
