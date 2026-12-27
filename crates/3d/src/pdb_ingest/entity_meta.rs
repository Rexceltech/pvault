//! SIFTS, `DBREF`, `AlphaFold` Fragment, and Multi-Entity `mmCIF` Metadata Matching
//! (`pvault_3d::pdb_ingest::entity_meta`).

use super::accumulator::SeqIdOrigin;
use super::assembly::{
    ParsedAssemblyGenRule, ParsedAssemblyOper, PendingKvAssemblyGen, PendingKvOperList,
};
use core::num::NonZeroU16;
use pvault_core::types::{
    ExperimentalResolution, RawRefSeqSegment, Residue, StructureReleaseDate, StructureSource, TaxId,
};
use std::fmt::Write as _;

/// Niche-optimized 1-based `AlphaFold` fragment identifier (`AF-<ACC>-F<N>-model_v4`).
/// `Option<AlphaFoldFragmentId>` occupies 2 bytes (`0` niche).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AlphaFoldFragmentId(pub NonZeroU16);

impl AlphaFoldFragmentId {
    /// Primary N-terminal fragment (`F1`), which claims the bare canonical `UniProt` accession and `db_code`.
    pub const CANONICAL_F1: Self = match NonZeroU16::new(1) {
        Some(nz) => Self(nz),
        None => unreachable!(),
    };

    #[inline]
    #[must_use]
    pub const fn new(fragment_num: u16) -> Option<Self> {
        match NonZeroU16::new(fragment_num) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }

    #[inline]
    #[must_use]
    pub const fn is_canonical_f1(self) -> bool {
        self.0.get() == 1
    }
}

/// Parses an `AlphaFold` entry or filename stem (e.g. `"AF-P0A6F5-F1-model_v6.cif.gz"`,
/// `"AF-P08644-2-F1-model_v6.cif.gz"`, or `"AF-P08644-2-F2"`) into
/// `(uniprot_accession_with_optional_isoform, AlphaFoldFragmentId)`.
///
/// Supports reviewed AFDB v6 isoforms `<BASE_ACC>-<ISOFORM_POS_INT>` where `<ISOFORM_POS_INT>`
/// is `1..=4` ASCII digits with no leading zero (`1..=9999`) and total accession length `<= 24`.
#[must_use]
pub fn parse_alphafold_identifier(raw_stem_or_entry: &str) -> Option<(&str, AlphaFoldFragmentId)> {
    let base = raw_stem_or_entry
        .rsplit('/')
        .next()
        .unwrap_or(raw_stem_or_entry);
    let rest = base
        .strip_prefix("AF-")
        .or_else(|| base.strip_prefix("af-"))?;
    let mut split_iter = rest.split('-');
    let first = split_iter.next()?;
    if first.is_empty() || !first.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let second = split_iter.next()?;
    let (acc, frag_part) = if let Some(frag_digits) = second
        .strip_prefix('F')
        .or_else(|| second.strip_prefix('f'))
    {
        (first, frag_digits)
    } else {
        // Optional reviewed isoform suffix: 1..=4 ASCII digits, no leading zero
        if !(1..=4).contains(&second.len())
            || second.starts_with('0')
            || !second.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let third = split_iter.next()?;
        let frag_digits = third
            .strip_prefix('F')
            .or_else(|| third.strip_prefix('f'))?;
        let acc_len = first.len() + 1 + second.len();
        (&rest[..acc_len], frag_digits)
    };
    if acc.is_empty() || acc.len() > 24 {
        return None;
    }
    if frag_part.is_empty()
        || frag_part.starts_with('0')
        || !frag_part.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let frag_num: u16 = frag_part.parse().ok()?;
    let frag_id = AlphaFoldFragmentId::new(frag_num)?;
    Some((acc, frag_id))
}

/// Counts canonical polymer residues in an `mmCIF` `_entity_poly.pdbx_seq_one_letter_code[_can]` value,
/// ignoring whitespace and treating each parenthesized non-standard monomer `(MSE)` as 1 residue.
#[must_use]
pub(super) fn count_mmcif_entity_poly_residues(seq_str: &str) -> u32 {
    let trimmed = seq_str.trim();
    if trimmed.is_empty() || trimmed == "?" || trimmed == "." {
        return 0;
    }
    let mut count = 0u32;
    let mut in_paren = false;
    for b in trimmed.bytes() {
        if in_paren {
            if b == b')' {
                in_paren = false;
            }
        } else if b == b'(' {
            in_paren = true;
            count = count.saturating_add(1);
        } else if b.is_ascii_alphabetic() {
            count = count.saturating_add(1);
        }
    }
    count
}

#[derive(Clone, Debug, Default)]
pub(super) struct PerEntityExtractedMeta {
    pub(super) entity_id: String,
    pub(super) description: String,
    pub(super) strand_ids: Vec<String>,
    pub(super) tax_id: Option<TaxId>,
    pub(super) organism_scientific: String,
    pub(super) gene_name: String,
    pub(super) full_chain_len: u32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct StructRefExtractedMeta {
    pub(super) ref_id: String,
    pub(super) entity_id: String,
    pub(super) is_uniprot: bool,
    pub(super) db_accession: String,
    pub(super) db_code: String,
}

/// Reference database sequence alignment anchor for a polymer chain (`INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ChainRefAlignment {
    /// 1-based `_struct_ref_seq.seq_align_beg` (`LabelPolySeq` origin).
    pub(super) label_poly_pos: Option<i32>,
    /// Author `DBREF` `seqBegin` / `_struct_ref_seq.pdbx_auth_seq_align_beg` (`AuthorResSeq` origin).
    pub(super) auth_res_seq: Option<i32>,
    /// 1-based target database alignment start (`dbseqBegin` / `seq_db_align_begin`).
    pub(super) uniprot_db_start: Option<u16>,
}

impl ChainRefAlignment {
    #[inline]
    pub(super) fn merge_earliest(&mut self, candidate: Self) {
        let Some(cand_db) = candidate.uniprot_db_start else {
            return;
        };
        if self.uniprot_db_start.is_none_or(|prev| cand_db < prev) {
            *self = candidate;
        } else if self.uniprot_db_start == Some(cand_db) {
            self.label_poly_pos = self.label_poly_pos.or(candidate.label_poly_pos);
            self.auth_res_seq = self.auth_res_seq.or(candidate.auth_res_seq);
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn resolve_span_start_1based(
        self,
        first_modeled_seq: i32,
        seq_origin: SeqIdOrigin,
    ) -> (u16, bool) {
        let Some(db_beg) = self.uniprot_db_start else {
            let fallback = u16::try_from(first_modeled_seq.max(1)).unwrap_or(1);
            return (fallback, false);
        };
        let ref_seq_beg = match seq_origin {
            SeqIdOrigin::LabelPolySeq => self.label_poly_pos.unwrap_or(1),
            SeqIdOrigin::AuthorResSeq => self
                .auth_res_seq
                .or(self.label_poly_pos)
                .unwrap_or(first_modeled_seq),
        };
        let delta_lead = i64::from(first_modeled_seq) - i64::from(ref_seq_beg);
        let mapped = (i64::from(db_beg) + delta_lead).clamp(1, i64::from(u16::MAX));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "mapped is clamped to [1, u16::MAX] before u16 cast"
        )]
        (mapped as u16, true)
    }
}

/// Raw single `_struct_ref_seq` / `DBREF` / `DBREF1+2` alignment segment captured per chain prior
/// to canonical sorting and chimeric classification (`INV-S1B-7`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RawStructRefSeqSegment {
    pub(super) ref_id: String,
    pub(super) db_accession: String,
    pub(super) seq_align_beg: Option<i32>,
    pub(super) seq_align_end: Option<i32>,
    pub(super) auth_seq_align_beg: Option<i32>,
    pub(super) auth_seq_align_end: Option<i32>,
    pub(super) db_align_beg: Option<u16>,
    pub(super) db_align_end: Option<u16>,
}

/// Validated forward `UniProt` `_struct_ref_seq` / `DBREF` segment retained for chimeric
/// multi-segment projection onto modeled atoms (`PV3DREF1`, `INV-PV3DREF1-BIJECTION-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ParsedUniprotRefSegment {
    pub(super) ref_accession: [u8; 16],
    pub(super) seq_align_beg: Option<i32>,
    pub(super) seq_align_end: Option<i32>,
    pub(super) auth_seq_align_beg: Option<i32>,
    pub(super) auth_seq_align_end: Option<i32>,
    pub(super) db_align_beg: u16,
    pub(super) db_align_end: u16,
}

/// Closed 3-variant ADT modeling a polymer chain's wwPDB `_struct_ref_seq` / `DBREF` reference
/// mapping (`INV-S1B-7`, `INV-PV3DREF1-BIJECTION-2`), strictly separating unmapped chains,
/// monotonic single-UniProt spans, and chimeric/non-monotonic multi-segment constructs
/// (e.g., GPCR-T4L fusion `2RH1_A`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum ChainRefSequenceMapping {
    /// No `UniProt` `_struct_ref_seq` / `DBREF` alignment segment recorded for this chain.
    #[default]
    Unmapped,
    /// Single `UniProt` accession with strictly monotonic, non-overlapping, affine-consistent
    /// alignment segment(s) (`db_beg - poly_beg` invariant across all segments).
    SingleMonotonicRef {
        accession: String,
        align: ChainRefAlignment,
    },
    /// Multi-accession fusion chimera, reversed segment, overlapping/non-monotonic segments, or
    /// offset-shifted multi-segment alignment: explicitly unanchored (`span_start_1based = 0`,
    /// `has_explicit_db_align = true`) while retaining valid forward 1:1 `UniProt` segments for
    /// `PV3DREF1` projection.
    ChimericMultiRef {
        segments: Vec<ParsedUniprotRefSegment>,
    },
}

impl ChainRefSequenceMapping {
    #[inline]
    #[must_use]
    pub(super) fn resolve_span_start_1based(
        &self,
        first_modeled_seq: i32,
        seq_origin: SeqIdOrigin,
    ) -> (u16, bool) {
        match self {
            Self::Unmapped => {
                let fallback = u16::try_from(first_modeled_seq.max(1)).unwrap_or(1);
                (fallback, false)
            }
            Self::SingleMonotonicRef { align, .. } => {
                align.resolve_span_start_1based(first_modeled_seq, seq_origin)
            }
            Self::ChimericMultiRef { .. } => (0, true),
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn chimeric_segments(&self) -> &[ParsedUniprotRefSegment] {
        match self {
            Self::ChimericMultiRef { segments } => segments.as_slice(),
            Self::Unmapped | Self::SingleMonotonicRef { .. } => &[],
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct MaQaMetricDef {
    pub(super) id: String,
    pub(super) is_plddt: bool,
}

#[derive(Clone, Debug, Default)]
pub(super) struct PendingScalarMaQaMetric {
    pub(super) id: String,
    pub(super) name: String,
    pub(super) metric_type: String,
}

#[derive(Clone, Debug)]
pub(super) struct MaQaMetricGlobalRow {
    pub(super) metric_id: String,
    pub(super) model_id: String,
    pub(super) value: f32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct PendingScalarMaQaMetricGlobal {
    pub(super) metric_id: String,
    pub(super) model_id: String,
    pub(super) value: Option<f32>,
}

#[inline]
#[must_use]
pub(super) fn is_plddt_metric_label(label: &str) -> bool {
    label.to_ascii_lowercase().contains("plddt")
}

#[derive(Clone, Debug, Default)]
pub(super) struct PerChainExtractedMeta {
    pub(super) chain_label: String,
    pub(super) entity_id: String,
    pub(super) ref_id: String,
    pub(super) db_accession: String,
    pub(super) db_code: String,
    pub(super) raw_ref_segments: Vec<RawStructRefSeqSegment>,
    pub(super) ref_mapping: ChainRefSequenceMapping,
    pub(super) full_chain_len: u32,
    pub(super) seqres_residues: Vec<Residue>,
}

#[derive(Default)]
pub(super) struct PendingScalarEntitySrc {
    pub(super) entity_id: String,
    pub(super) tax_id: Option<TaxId>,
    pub(super) organism_scientific: String,
    pub(super) gene_name: String,
}

#[derive(Default)]
pub(super) struct PendingScalarStructRef {
    pub(super) ref_id: String,
    pub(super) entity_id: String,
    pub(super) db_name: String,
    pub(super) db_accession: String,
    pub(super) db_code: String,
}

#[derive(Default)]
pub(super) struct PendingScalarStructRefSeq {
    pub(super) strand_id: String,
    pub(super) seg: RawStructRefSeqSegment,
}

#[derive(Default)]
pub(super) struct PendingScalarChemComp {
    pub(super) id: String,
    pub(super) comp_type: String,
}

/// One partner endpoint of a parsed mmCIF `_struct_conn` (`conn_type_id == "disulf"`) or legacy
/// PDB `SSBOND` record (`INV-P3D-MMCIF-SSBOND-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RawDisulfidePartnerRef {
    pub(super) label_asym_id: String,
    pub(super) auth_asym_id: String,
    pub(super) label_seq_id: Option<i32>,
    pub(super) auth_seq_id: Option<i32>,
    pub(super) ins_code: u8,
    pub(super) symmetry: String,
}

impl Default for RawDisulfidePartnerRef {
    fn default() -> Self {
        Self {
            label_asym_id: String::new(),
            auth_asym_id: String::new(),
            label_seq_id: None,
            auth_seq_id: None,
            ins_code: b' ',
            symmetry: String::new(),
        }
    }
}

/// Raw entry-level authoritative disulfide bond parsed from mmCIF `_struct_conn` or PDB `SSBOND`
/// prior to `MODEL 1` residue resolution (`INV-P3D-MMCIF-SSBOND-1`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RawDisulfideBondRecord {
    pub(super) ptnr1: RawDisulfidePartnerRef,
    pub(super) ptnr2: RawDisulfidePartnerRef,
}

#[derive(Default)]
pub(super) struct PendingScalarStructConn {
    pub(super) conn_type_id: String,
    pub(super) bond: RawDisulfideBondRecord,
}

#[inline]
fn contains_ascii_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack
            .windows(needle.len())
            .any(|w| w.eq_ignore_ascii_case(needle))
}

/// Returns `true` iff a wwPDB `_chem_comp.type` value designates a polymer-linking monomer
/// (`PEPTIDE LINKING`, `DNA LINKING`, or `RNA LINKING`, ASCII case-insensitive).
#[inline]
#[must_use]
pub(super) fn is_polymer_linking_chem_comp_type(comp_type: &str) -> bool {
    let bytes = comp_type.as_bytes();
    contains_ascii_ignore_case(bytes, b"PEPTIDE LINKING")
        || contains_ascii_ignore_case(bytes, b"DNA LINKING")
        || contains_ascii_ignore_case(bytes, b"RNA LINKING")
}

#[derive(Default)]
pub(super) struct ExtractedStructureMeta {
    pub(super) entry_id: String,
    pub(super) db_name: String,
    pub(super) db_accession: String,
    pub(super) db_code: String,
    pub(super) gene_name: String,
    pub(super) scalar_gene_from_ma: bool,
    pub(super) organism_scientific: String,
    pub(super) title: String,
    pub(super) tax_id: Option<TaxId>,
    pub(super) source: Option<StructureSource>,
    pub(super) is_alphafold_db: bool,
    pub(super) resolution: Option<ExperimentalResolution>,
    /// Tier 1 primary public release date (`_pdbx_audit_revision_history.revision_date` / PDB `REVDAT 1`).
    pub(super) primary_revision_date: Option<StructureReleaseDate>,
    /// Tier 2 legacy mmCIF initial public release date (`_database_PDB_rev.date`).
    pub(super) legacy_pdb_rev_date: Option<StructureReleaseDate>,
    /// Tier 3 deposition-date fallback (`_database_PDB_rev.date_original`, `_pdbx_database_status.recvd_initial_deposition_date`, PDB `HEADER`).
    pub(super) fallback_deposition_date: Option<StructureReleaseDate>,
    pub(super) global_plddt: Option<f32>,
    pub(super) ref_align: ChainRefAlignment,
    pub(super) full_chain_len: u32,
    pub(super) entities: Vec<PerEntityExtractedMeta>,
    pub(super) polymer_entity_ids: Vec<String>,
    pub(super) polymer_linking_ccd_codes: Vec<String>,
    pub(super) struct_refs: Vec<StructRefExtractedMeta>,
    pub(super) chains: Vec<PerChainExtractedMeta>,
    pub(super) ma_qa_metrics: Vec<MaQaMetricDef>,
    pub(super) ma_qa_global_rows: Vec<MaQaMetricGlobalRow>,
    pub(super) assembly_opers: Vec<ParsedAssemblyOper>,
    pub(super) assembly1_gen_rules: Vec<ParsedAssemblyGenRule>,
    pub(super) pending_kv_oper: PendingKvOperList,
    pub(super) pending_kv_assembly_gen: PendingKvAssemblyGen,
    pub(super) pending_scalar_src_nat: PendingScalarEntitySrc,
    pub(super) pending_scalar_src_gen: PendingScalarEntitySrc,
    pub(super) pending_scalar_struct_ref: PendingScalarStructRef,
    pub(super) pending_scalar_struct_ref_seq: PendingScalarStructRefSeq,
    pub(super) pending_scalar_ma_qa_metric: PendingScalarMaQaMetric,
    pub(super) pending_scalar_ma_qa_global: PendingScalarMaQaMetricGlobal,
    pub(super) pending_scalar_chem_comp: PendingScalarChemComp,
    pub(super) raw_disulfides: Vec<RawDisulfideBondRecord>,
    pub(super) pending_scalar_struct_conn: PendingScalarStructConn,
}

#[inline]
#[must_use]
pub(super) fn is_uniprot_db_name(db_name: &str) -> bool {
    let trimmed = db_name.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("UNP")
        || trimmed.eq_ignore_ascii_case("UNIPROT")
        || trimmed.eq_ignore_ascii_case("SWS")
}

#[inline]
#[must_use]
fn is_canonical_pdb_4char_stem(s: &str) -> bool {
    let trimmed = s.trim();
    trimmed.len() == 4
        && trimmed.bytes().next().is_some_and(|b| b.is_ascii_digit())
        && trimmed.bytes().all(|b| b.is_ascii_alphanumeric())
}

#[inline]
#[must_use]
fn strip_structure_extensions(file_name: &str) -> &str {
    let file_base = file_name.rsplit('/').next().unwrap_or(file_name);
    let no_gz = file_base
        .strip_suffix(".gz")
        .or_else(|| file_base.strip_suffix(".zst"))
        .unwrap_or(file_base);
    no_gz
        .strip_suffix(".cif")
        .or_else(|| no_gz.strip_suffix(".mmcif"))
        .or_else(|| no_gz.strip_suffix(".pdb"))
        .or_else(|| no_gz.strip_suffix(".ent"))
        .unwrap_or(no_gz)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct NormalizedUniprotRefSeg {
    ref_id: String,
    accession: String,
    acc_upper: String,
    poly_beg: Option<i32>,
    poly_end: Option<i32>,
    seq_align_beg: Option<i32>,
    seq_align_end: Option<i32>,
    auth_seq_align_beg: Option<i32>,
    auth_seq_align_end: Option<i32>,
    db_align_beg: Option<u16>,
    db_align_end: Option<u16>,
}

struct ClassifiedChainRef {
    mapping: ChainRefSequenceMapping,
    canonical_unp_ref_id: Option<String>,
    canonical_unp_accession: Option<String>,
}

fn normalize_uniprot_ref_segments(
    segments: &[RawStructRefSeqSegment],
    struct_refs: &[StructRefExtractedMeta],
    scalar_db_name: &str,
) -> Vec<NormalizedUniprotRefSeg> {
    let mut out = Vec::with_capacity(segments.len());
    for seg in segments {
        let sref = (!seg.ref_id.is_empty())
            .then(|| struct_refs.iter().find(|r| r.ref_id == seg.ref_id))
            .flatten();
        let ref_is_unp = if let Some(sr) = sref {
            sr.is_uniprot
        } else if seg.ref_id.is_empty() {
            is_uniprot_db_name(scalar_db_name)
        } else {
            true
        };
        if !ref_is_unp {
            continue;
        }
        let acc = if !seg.db_accession.is_empty() {
            seg.db_accession.as_str()
        } else if let Some(sr) = sref {
            sr.db_accession.as_str()
        } else {
            ""
        };
        out.push(NormalizedUniprotRefSeg {
            ref_id: seg.ref_id.clone(),
            accession: acc.to_owned(),
            acc_upper: acc.to_ascii_uppercase(),
            poly_beg: seg.seq_align_beg.or(seg.auth_seq_align_beg),
            poly_end: seg.seq_align_end.or(seg.auth_seq_align_end),
            seq_align_beg: seg.seq_align_beg,
            seq_align_end: seg.seq_align_end,
            auth_seq_align_beg: seg.auth_seq_align_beg,
            auth_seq_align_end: seg.auth_seq_align_end,
            db_align_beg: seg.db_align_beg,
            db_align_end: seg.db_align_end,
        });
    }
    out
}

fn collect_chimeric_ref_segments(
    unp_segs: &[NormalizedUniprotRefSeg],
) -> Vec<ParsedUniprotRefSegment> {
    let mut out = Vec::with_capacity(unp_segs.len());
    for s in unp_segs {
        let (Some(db_beg), Some(db_end)) = (s.db_align_beg, s.db_align_end) else {
            continue;
        };
        if db_beg == 0 || db_end < db_beg {
            continue;
        }
        let Some(ref_accession) = RawRefSeqSegment::encode_ref_accession(&s.accession) else {
            continue;
        };
        let has_valid_seq =
            matches!((s.seq_align_beg, s.seq_align_end), (Some(b), Some(e)) if e >= b);
        let has_valid_auth =
            matches!((s.auth_seq_align_beg, s.auth_seq_align_end), (Some(b), Some(e)) if e >= b);
        if !has_valid_seq && !has_valid_auth {
            continue;
        }
        out.push(ParsedUniprotRefSegment {
            ref_accession,
            seq_align_beg: s.seq_align_beg,
            seq_align_end: s.seq_align_end,
            auth_seq_align_beg: s.auth_seq_align_beg,
            auth_seq_align_end: s.auth_seq_align_end,
            db_align_beg: db_beg,
            db_align_end: db_end,
        });
    }
    out
}

#[derive(Copy, Clone)]
struct PrevSegmentBounds {
    poly_beg: i32,
    poly_end: Option<i32>,
    db_beg: u16,
    db_end: Option<u16>,
    shift: i64,
}

fn classify_sorted_uniprot_segments(
    unp_segs: &[NormalizedUniprotRefSeg],
) -> ChainRefSequenceMapping {
    let make_chimeric = || ChainRefSequenceMapping::ChimericMultiRef {
        segments: collect_chimeric_ref_segments(unp_segs),
    };
    for s in unp_segs {
        if let (Some(pb), Some(pe)) = (s.poly_beg, s.poly_end)
            && pe < pb
        {
            return make_chimeric();
        }
        if let (Some(db), Some(de)) = (s.db_align_beg, s.db_align_end)
            && de < db
        {
            return make_chimeric();
        }
    }

    // Reject chains mapping to >= 2 distinct non-empty UniProt accessions (e.g. 2RH1_A ADRB2-T4L)
    let mut primary_acc: Option<&str> = None;
    for s in unp_segs {
        if s.acc_upper.is_empty() {
            continue;
        }
        match primary_acc {
            None => primary_acc = Some(s.accession.as_str()),
            Some(prev) if !prev.eq_ignore_ascii_case(&s.accession) => {
                return make_chimeric();
            }
            Some(_) => {}
        }
    }

    if unp_segs.len() == 1 {
        let s = &unp_segs[0];
        return if s.db_align_beg.is_some() {
            ChainRefSequenceMapping::SingleMonotonicRef {
                accession: primary_acc.unwrap_or("").to_owned(),
                align: ChainRefAlignment {
                    label_poly_pos: s.seq_align_beg,
                    auth_res_seq: s.auth_seq_align_beg,
                    uniprot_db_start: s.db_align_beg,
                },
            }
        } else {
            ChainRefSequenceMapping::Unmapped
        };
    }

    // Multiple distinct UniProt segments on the same chain: require complete bounds,
    // strict non-overlapping monotonicity, and invariant affine shift (`db_beg - poly_beg`).
    let mut merged = ChainRefAlignment::default();
    let mut prev_opt: Option<PrevSegmentBounds> = None;
    for s in unp_segs {
        let (Some(pb), Some(db)) = (s.poly_beg, s.db_align_beg) else {
            return make_chimeric();
        };
        let shift = i64::from(db) - i64::from(pb);
        if let Some(prev) = prev_opt
            && (pb <= prev.poly_beg
                || db <= prev.db_beg
                || shift != prev.shift
                || prev.poly_end.is_some_and(|pe| pb <= pe)
                || prev.db_end.is_some_and(|de| db <= de))
        {
            return make_chimeric();
        }
        merged.merge_earliest(ChainRefAlignment {
            label_poly_pos: s.seq_align_beg,
            auth_res_seq: s.auth_seq_align_beg,
            uniprot_db_start: s.db_align_beg,
        });
        prev_opt = Some(PrevSegmentBounds {
            poly_beg: pb,
            poly_end: s.poly_end,
            db_beg: db,
            db_end: s.db_align_end,
            shift,
        });
    }
    ChainRefSequenceMapping::SingleMonotonicRef {
        accession: primary_acc.unwrap_or("").to_owned(),
        align: merged,
    }
}

fn classify_chain_ref_segments(
    segments: &[RawStructRefSeqSegment],
    struct_refs: &[StructRefExtractedMeta],
    scalar_db_name: &str,
) -> ClassifiedChainRef {
    let mut unp_segs = normalize_uniprot_ref_segments(segments, struct_refs, scalar_db_name);
    if unp_segs.is_empty() {
        return ClassifiedChainRef {
            mapping: ChainRefSequenceMapping::Unmapped,
            canonical_unp_ref_id: None,
            canonical_unp_accession: None,
        };
    }
    unp_segs.sort_by(|a, b| {
        a.poly_beg
            .cmp(&b.poly_beg)
            .then_with(|| a.db_align_beg.cmp(&b.db_align_beg))
            .then_with(|| a.poly_end.cmp(&b.poly_end))
            .then_with(|| a.db_align_end.cmp(&b.db_align_end))
            .then_with(|| a.acc_upper.cmp(&b.acc_upper))
            .then_with(|| a.ref_id.cmp(&b.ref_id))
    });
    let canonical_unp_ref_id = unp_segs
        .iter()
        .find(|s| !s.ref_id.is_empty())
        .map(|s| s.ref_id.clone());
    let canonical_unp_accession = unp_segs
        .iter()
        .find(|s| !s.accession.is_empty())
        .map(|s| s.accession.clone());
    unp_segs.dedup_by(|a, b| {
        a.acc_upper == b.acc_upper
            && a.poly_beg == b.poly_beg
            && a.poly_end == b.poly_end
            && a.db_align_beg == b.db_align_beg
            && a.db_align_end == b.db_align_end
    });
    let mapping = classify_sorted_uniprot_segments(&unp_segs);
    ClassifiedChainRef {
        mapping,
        canonical_unp_ref_id,
        canonical_unp_accession,
    }
}

impl ExtractedStructureMeta {
    #[inline]
    fn record_earliest_date(
        slot: &mut Option<StructureReleaseDate>,
        cand: Option<StructureReleaseDate>,
    ) {
        if let Some(d) = cand
            && slot.is_none_or(|prev| d < prev)
        {
            *slot = Some(d);
        }
    }

    #[inline]
    pub(super) fn record_primary_revision_date(&mut self, cand: Option<StructureReleaseDate>) {
        Self::record_earliest_date(&mut self.primary_revision_date, cand);
    }

    #[inline]
    pub(super) fn record_legacy_pdb_rev_date(&mut self, cand: Option<StructureReleaseDate>) {
        Self::record_earliest_date(&mut self.legacy_pdb_rev_date, cand);
    }

    #[inline]
    pub(super) fn record_fallback_deposition_date(&mut self, cand: Option<StructureReleaseDate>) {
        Self::record_earliest_date(&mut self.fallback_deposition_date, cand);
    }

    /// Resolves the entry-level release date strictly preserving `release_date > deposition_date`
    /// precedence (`INV-P3D-RELEASE-DATE-PRECEDENCE-3`):
    /// `primary_revision_date > legacy_pdb_rev_date > fallback_deposition_date`.
    #[inline]
    #[must_use]
    pub(super) const fn effective_release_date(&self) -> Option<StructureReleaseDate> {
        if self.primary_revision_date.is_some() {
            self.primary_revision_date
        } else if self.legacy_pdb_rev_date.is_some() {
            self.legacy_pdb_rev_date
        } else {
            self.fallback_deposition_date
        }
    }

    /// Counts distinct polymer entities (`!strand_ids.is_empty() || full_chain_len > 0`),
    /// falling back to `entities.len()` only when no `_entity_poly` rows were present
    /// (`INV-PDB-ENTITY-GENE-ISOLATION-10`).
    #[must_use]
    pub(super) fn polymer_entity_count(&self) -> usize {
        let poly_cnt = self
            .entities
            .iter()
            .filter(|e| !e.strand_ids.is_empty() || e.full_chain_len > 0)
            .count();
        if poly_cnt > 0 {
            poly_cnt
        } else {
            self.entities.len()
        }
    }

    /// Commits pending scalar blocks, resolves `ModelCIF` `_ma_qa_metric_global` pLDDT once, and
    /// classifies every chain's `_struct_ref_seq` / `DBREF` segments into [`ChainRefSequenceMapping`]
    /// (`INV-PDB-ENTITY-GENE-ISOLATION-10`, `INV-S1B-7`).
    pub(super) fn finalize_extracted_metadata(&mut self) {
        let nat = core::mem::take(&mut self.pending_scalar_src_nat);
        let gen_src = core::mem::take(&mut self.pending_scalar_src_gen);
        let allow_entry_gene_fallback = self.polymer_entity_count() <= 1;
        for src in [nat, gen_src] {
            if !src.entity_id.is_empty() {
                let ent = self.upsert_entity_mut(&src.entity_id);
                if ent.tax_id.is_none() {
                    ent.tax_id = src.tax_id;
                }
                if ent.organism_scientific.is_empty() && !src.organism_scientific.is_empty() {
                    ent.organism_scientific = src.organism_scientific;
                }
                if ent.gene_name.is_empty() && !src.gene_name.is_empty() {
                    ent.gene_name = src.gene_name;
                }
            } else if allow_entry_gene_fallback
                && self.gene_name.is_empty()
                && !src.gene_name.is_empty()
            {
                self.gene_name = src.gene_name;
            }
        }
        self.flush_pending_scalar_chem_comp();
        self.flush_pending_scalar_struct_conn();
        self.finalize_scalar_struct_refs();
        self.finalize_ma_qa_global_plddt();
        self.finalize_chain_ref_mappings();
    }

    pub(super) fn flush_pending_scalar_struct_conn(&mut self) {
        let pending = core::mem::take(&mut self.pending_scalar_struct_conn);
        if pending.conn_type_id.eq_ignore_ascii_case("disulf") {
            self.raw_disulfides.push(pending.bond);
        }
    }

    fn finalize_ma_qa_global_plddt(&mut self) {
        let pending_def = core::mem::take(&mut self.pending_scalar_ma_qa_metric);
        if !pending_def.id.is_empty()
            || !pending_def.name.is_empty()
            || !pending_def.metric_type.is_empty()
        {
            let id = if pending_def.id.is_empty() {
                "1".to_owned()
            } else {
                pending_def.id
            };
            let is_plddt = is_plddt_metric_label(&pending_def.name)
                || is_plddt_metric_label(&pending_def.metric_type);
            if !self.ma_qa_metrics.iter().any(|m| m.id == id) {
                self.ma_qa_metrics.push(MaQaMetricDef { id, is_plddt });
            }
        }
        let pending_glob = core::mem::take(&mut self.pending_scalar_ma_qa_global);
        if let Some(val) = pending_glob.value {
            self.ma_qa_global_rows.push(MaQaMetricGlobalRow {
                metric_id: pending_glob.metric_id,
                model_id: pending_glob.model_id,
                value: val,
            });
        }
        if self.global_plddt.is_some() || self.ma_qa_global_rows.is_empty() {
            return;
        }
        let selected = if self.ma_qa_metrics.is_empty() {
            self.ma_qa_global_rows
                .iter()
                .find(|r| {
                    (r.model_id.is_empty() || r.model_id == "1")
                        && r.value.is_finite()
                        && r.value >= 0.0
                })
                .map(|r| r.value)
        } else {
            self.ma_qa_global_rows
                .iter()
                .find(|r| {
                    (r.model_id.is_empty() || r.model_id == "1")
                        && r.value.is_finite()
                        && r.value >= 0.0
                        && if r.metric_id.is_empty() && self.ma_qa_metrics.len() == 1 {
                            self.ma_qa_metrics[0].is_plddt
                        } else {
                            self.ma_qa_metrics
                                .iter()
                                .any(|m| m.id == r.metric_id && m.is_plddt)
                        }
                })
                .map(|r| r.value)
        };
        if let Some(raw_v) = selected {
            // Single-source canonical [0.0, 100.0] scaling for `_ma_qa_metric_global` (`INV-S1B-7`).
            let scaled = if raw_v > 0.0 && raw_v <= 1.0 {
                raw_v * 100.0
            } else {
                raw_v
            };
            self.global_plddt = Some(scaled.clamp(0.0, 100.0));
        }
    }

    fn finalize_chain_ref_mappings(&mut self) {
        let struct_refs = &self.struct_refs;
        let scalar_db_name = self.db_name.as_str();
        let mut single_unp_align_candidate = ChainRefAlignment::default();
        for ce in &mut self.chains {
            let classified =
                classify_chain_ref_segments(&ce.raw_ref_segments, struct_refs, scalar_db_name);
            ce.ref_mapping = classified.mapping;
            if let Some(unp_ref_id) = classified.canonical_unp_ref_id {
                ce.ref_id = unp_ref_id;
            } else if !ce.raw_ref_segments.is_empty() && ce.ref_id.is_empty() {
                // Chain only has non-UniProt `_struct_ref_seq` rows (e.g., PDB-only synthetic
                // chain): attach its canonically earliest non-empty `ref_id` so
                // `chain_ref_is_unp == false` blocks entry-level UniProt fallback, while keeping
                // `ce.db_accession` empty.
                if let Some(non_unp_ref_id) = ce
                    .raw_ref_segments
                    .iter()
                    .map(|s| s.ref_id.as_str())
                    .filter(|id| !id.is_empty())
                    .min()
                {
                    non_unp_ref_id.clone_into(&mut ce.ref_id);
                }
            }
            if let Some(unp_acc) = classified.canonical_unp_accession {
                ce.db_accession = unp_acc;
            }
            if let ChainRefSequenceMapping::SingleMonotonicRef { align, .. } = ce.ref_mapping {
                single_unp_align_candidate.merge_earliest(align);
            }
        }
        if self.ref_align.uniprot_db_start.is_none() {
            self.ref_align.merge_earliest(single_unp_align_candidate);
        }
    }

    pub(super) fn upsert_entity_mut(&mut self, entity_id: &str) -> &mut PerEntityExtractedMeta {
        if let Some(pos) = self.entities.iter().position(|e| e.entity_id == entity_id) {
            return &mut self.entities[pos];
        }
        self.entities.push(PerEntityExtractedMeta {
            entity_id: entity_id.to_owned(),
            ..PerEntityExtractedMeta::default()
        });
        let last = self.entities.len() - 1;
        &mut self.entities[last]
    }

    pub(super) fn record_polymer_entity_id(&mut self, entity_id: &str) {
        if !entity_id.is_empty() && !self.polymer_entity_ids.iter().any(|e| e == entity_id) {
            self.polymer_entity_ids.push(entity_id.to_owned());
        }
    }

    pub(super) fn record_chem_comp(&mut self, comp_id: &str, comp_type: &str) {
        if !comp_id.is_empty()
            && is_polymer_linking_chem_comp_type(comp_type)
            && !self
                .polymer_linking_ccd_codes
                .iter()
                .any(|c| c.eq_ignore_ascii_case(comp_id))
        {
            self.polymer_linking_ccd_codes
                .push(comp_id.to_ascii_uppercase());
        }
    }

    pub(super) fn flush_pending_scalar_chem_comp(&mut self) {
        if !self.pending_scalar_chem_comp.id.is_empty()
            && !self.pending_scalar_chem_comp.comp_type.is_empty()
        {
            let pending = core::mem::take(&mut self.pending_scalar_chem_comp);
            self.record_chem_comp(&pending.id, &pending.comp_type);
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn is_polymer_entity_id(&self, entity_id: &[u8]) -> bool {
        !entity_id.is_empty()
            && self
                .polymer_entity_ids
                .iter()
                .any(|e| e.as_bytes() == entity_id)
    }

    #[inline]
    #[must_use]
    pub(super) fn is_polymer_linking_ccd_code(&self, comp_id: &[u8]) -> bool {
        !comp_id.is_empty()
            && self
                .polymer_linking_ccd_codes
                .iter()
                .any(|c| c.as_bytes().eq_ignore_ascii_case(comp_id))
    }

    pub(super) fn upsert_struct_ref_mut(&mut self, ref_id: &str) -> &mut StructRefExtractedMeta {
        if let Some(pos) = self.struct_refs.iter().position(|r| r.ref_id == ref_id) {
            return &mut self.struct_refs[pos];
        }
        self.struct_refs.push(StructRefExtractedMeta {
            ref_id: ref_id.to_owned(),
            is_uniprot: true,
            ..StructRefExtractedMeta::default()
        });
        let last = self.struct_refs.len() - 1;
        &mut self.struct_refs[last]
    }

    pub(super) fn upsert_chain_mut(&mut self, chain_label: &str) -> &mut PerChainExtractedMeta {
        if let Some(pos) = self
            .chains
            .iter()
            .position(|c| c.chain_label.eq_ignore_ascii_case(chain_label))
        {
            return &mut self.chains[pos];
        }
        self.chains.push(PerChainExtractedMeta {
            chain_label: chain_label.to_owned(),
            ..PerChainExtractedMeta::default()
        });
        let last = self.chains.len() - 1;
        &mut self.chains[last]
    }

    /// Commits any pending scalar `_struct_ref.*` and `_struct_ref_seq.*` key-value blocks
    /// into `self.struct_refs` and `self.chains` prior to chain resolution
    /// (`INV-D3-PER-ENTITY-DBREF-ISOLATION-3`).
    pub(super) fn finalize_scalar_struct_refs(&mut self) {
        let sref = core::mem::take(&mut self.pending_scalar_struct_ref);
        let has_sref = !sref.ref_id.is_empty()
            || !sref.entity_id.is_empty()
            || !sref.db_name.is_empty()
            || !sref.db_accession.is_empty()
            || !sref.db_code.is_empty();
        if has_sref {
            let ref_id = if sref.ref_id.is_empty() {
                "1"
            } else {
                sref.ref_id.as_str()
            };
            let is_unp = is_uniprot_db_name(&sref.db_name);
            let sr = self.upsert_struct_ref_mut(ref_id);
            sr.is_uniprot = is_unp;
            if !sref.entity_id.is_empty() && sr.entity_id.is_empty() {
                sr.entity_id = sref.entity_id;
            }
            if is_unp {
                if !sref.db_accession.is_empty() && sr.db_accession.is_empty() {
                    sr.db_accession = sref.db_accession;
                }
                if !sref.db_code.is_empty() && sr.db_code.is_empty() {
                    sr.db_code = sref.db_code;
                }
            }
        }

        let sseq = core::mem::take(&mut self.pending_scalar_struct_ref_seq);
        if !sseq.strand_id.is_empty() {
            let ce = self.upsert_chain_mut(&sseq.strand_id);
            ce.raw_ref_segments.push(sseq.seg);
        }
    }

    #[inline]
    fn has_explicit_per_chain_dbref(&self) -> bool {
        self.chains.iter().any(|c| {
            !c.db_accession.is_empty()
                || !c.ref_id.is_empty()
                || !matches!(c.ref_mapping, ChainRefSequenceMapping::Unmapped)
        })
    }

    #[inline]
    fn allow_entry_dbref_fallback(&self) -> bool {
        self.polymer_entity_count() <= 1
            && !self.has_explicit_per_chain_dbref()
            && self.struct_refs.iter().all(|r| r.is_uniprot)
    }

    #[must_use]
    pub(super) fn resolve_chain_ref_mapping(&self, chain_label: &str) -> ChainRefSequenceMapping {
        let chain_entry = self
            .chains
            .iter()
            .find(|c| c.chain_label.eq_ignore_ascii_case(chain_label));
        if let Some(ce) = chain_entry
            && matches!(
                ce.ref_mapping,
                ChainRefSequenceMapping::ChimericMultiRef { .. }
                    | ChainRefSequenceMapping::SingleMonotonicRef { .. }
            )
        {
            return ce.ref_mapping.clone();
        }
        if self.allow_entry_dbref_fallback() && self.ref_align.uniprot_db_start.is_some() {
            ChainRefSequenceMapping::SingleMonotonicRef {
                accession: self.db_accession.clone(),
                align: self.ref_align,
            }
        } else {
            ChainRefSequenceMapping::Unmapped
        }
    }

    fn resolve_entity_and_struct_ref<'a>(
        &'a self,
        chain_label: &str,
        chain_entry: Option<&'a PerChainExtractedMeta>,
    ) -> (
        bool,
        Option<&'a PerEntityExtractedMeta>,
        Option<&'a StructRefExtractedMeta>,
    ) {
        let struct_ref_by_ref_id = chain_entry.and_then(|ce| {
            (!ce.ref_id.is_empty())
                .then(|| self.struct_refs.iter().find(|r| r.ref_id == ce.ref_id))
                .flatten()
        });
        let chain_ref_is_unp = struct_ref_by_ref_id.is_none_or(|r| r.is_uniprot);

        let entity_id = chain_entry
            .map(|c| c.entity_id.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                struct_ref_by_ref_id
                    .map(|r| r.entity_id.as_str())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                self.entities
                    .iter()
                    .find(|e| {
                        e.strand_ids
                            .iter()
                            .any(|s| s.eq_ignore_ascii_case(chain_label))
                    })
                    .map(|e| e.entity_id.as_str())
            })
            .unwrap_or("");

        let entity_entry = if !entity_id.is_empty() {
            self.entities.iter().find(|e| e.entity_id == entity_id)
        } else if self.entities.len() == 1 {
            self.entities.first()
        } else {
            None
        };

        let struct_ref_by_entity = (!entity_id.is_empty())
            .then(|| {
                self.struct_refs
                    .iter()
                    .find(|r| r.is_uniprot && r.entity_id == entity_id)
            })
            .flatten()
            .or_else(|| {
                (self.struct_refs.len() == 1 && self.polymer_entity_count() <= 1)
                    .then(|| {
                        self.struct_refs.first().filter(|r| {
                            r.is_uniprot && (r.entity_id.is_empty() || r.entity_id == entity_id)
                        })
                    })
                    .flatten()
            });

        let valid_unp_struct_ref = if chain_ref_is_unp {
            struct_ref_by_ref_id
                .filter(|r| r.is_uniprot)
                .or(struct_ref_by_entity)
        } else {
            None
        };
        (chain_ref_is_unp, entity_entry, valid_unp_struct_ref)
    }

    fn resolve_chain_db_accession_and_code(
        &self,
        chain_entry: Option<&PerChainExtractedMeta>,
        valid_unp_struct_ref: Option<&StructRefExtractedMeta>,
        chain_ref_is_unp: bool,
        allow_entry_dbref: bool,
        builder_sifts_acc: &str,
    ) -> (String, String) {
        let db_accession = if !builder_sifts_acc.is_empty() {
            builder_sifts_acc.to_owned()
        } else if let Some(ce) = chain_entry
            && chain_ref_is_unp
            && !ce.db_accession.is_empty()
        {
            ce.db_accession.clone()
        } else if let Some(sr) = valid_unp_struct_ref
            && !sr.db_accession.is_empty()
        {
            sr.db_accession.clone()
        } else if allow_entry_dbref {
            self.db_accession.clone()
        } else {
            String::new()
        };

        let db_code = if let Some(ce) = chain_entry
            && chain_ref_is_unp
            && !ce.db_code.is_empty()
        {
            ce.db_code.clone()
        } else if let Some(sr) = valid_unp_struct_ref
            && !sr.db_code.is_empty()
        {
            sr.db_code.clone()
        } else if allow_entry_dbref {
            self.db_code.clone()
        } else {
            String::new()
        };

        (db_accession, db_code)
    }

    #[must_use]
    pub(super) fn resolve_for_chain(
        &self,
        chain_label: &str,
        builder_sifts_acc: &str,
    ) -> Option<Self> {
        let scalar_is_unp = is_uniprot_db_name(&self.db_name);
        if self.entities.is_empty()
            && self.struct_refs.is_empty()
            && self.chains.is_empty()
            && builder_sifts_acc.is_empty()
            && scalar_is_unp
        {
            return None;
        }
        let chain_entry = self
            .chains
            .iter()
            .find(|c| c.chain_label.eq_ignore_ascii_case(chain_label));
        let (chain_ref_is_unp, entity_entry, valid_unp_struct_ref) =
            self.resolve_entity_and_struct_ref(chain_label, chain_entry);
        let allow_entry_dbref =
            chain_ref_is_unp && scalar_is_unp && self.allow_entry_dbref_fallback();
        let (db_accession, db_code) = self.resolve_chain_db_accession_and_code(
            chain_entry,
            valid_unp_struct_ref,
            chain_ref_is_unp,
            allow_entry_dbref,
            builder_sifts_acc,
        );

        let allow_entry_gene_fallback =
            self.scalar_gene_from_ma || self.polymer_entity_count() <= 1;
        let gene_name = entity_entry
            .map(|e| e.gene_name.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| allow_entry_gene_fallback.then_some(self.gene_name.as_str()))
            .unwrap_or("")
            .to_owned();
        let organism_scientific = entity_entry
            .map(|e| e.organism_scientific.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.organism_scientific)
            .to_owned();
        let title = entity_entry
            .map(|e| e.description.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.title)
            .to_owned();
        let tax_id = entity_entry.and_then(|e| e.tax_id).or(self.tax_id);
        let ref_align = match self.resolve_chain_ref_mapping(chain_label) {
            ChainRefSequenceMapping::SingleMonotonicRef { align, .. } => align,
            ChainRefSequenceMapping::Unmapped
            | ChainRefSequenceMapping::ChimericMultiRef { .. } => ChainRefAlignment::default(),
        };
        let full_chain_len = chain_entry
            .map(|c| c.full_chain_len)
            .filter(|&n| n > 0)
            .or_else(|| entity_entry.map(|e| e.full_chain_len).filter(|&n| n > 0))
            .unwrap_or(if self.polymer_entity_count() <= 1 {
                self.full_chain_len
            } else {
                0
            });

        Some(Self {
            entry_id: self.entry_id.clone(),
            db_name: self.db_name.clone(),
            db_accession,
            db_code,
            gene_name,
            scalar_gene_from_ma: self.scalar_gene_from_ma,
            organism_scientific,
            title,
            tax_id,
            source: self.source,
            resolution: self.resolution,
            global_plddt: self.global_plddt,
            ref_align,
            full_chain_len,
            ..Self::default()
        })
    }

    #[must_use]
    pub(super) fn seqres_residues_for_chain(&self, chain_label: &str) -> &[Residue] {
        self.chains
            .iter()
            .find(|c| c.chain_label.eq_ignore_ascii_case(chain_label))
            .map_or(&[], |c| c.seqres_residues.as_slice())
    }

    pub(super) fn entity_id_for_strand(&self, chain_label: &str) -> Option<String> {
        self.entities
            .iter()
            .find(|e| {
                !e.entity_id.is_empty()
                    && e.strand_ids
                        .iter()
                        .any(|s| s.eq_ignore_ascii_case(chain_label))
            })
            .map(|e| e.entity_id.clone())
    }

    pub(super) fn finalize_assembly_tables(
        &self,
    ) -> (Vec<ParsedAssemblyOper>, Vec<ParsedAssemblyGenRule>) {
        let mut opers = self.assembly_opers.clone();
        if let Some(kv_op) = self.pending_kv_oper.clone().into_oper()
            && !opers.iter().any(|o| o.id == kv_op.id)
        {
            opers.push(kv_op);
        }
        let mut rules = self.assembly1_gen_rules.clone();
        if let Some(kv_rule) = self.pending_kv_assembly_gen.clone().into_assembly1_rule() {
            rules.push(kv_rule);
        }
        (opers, rules)
    }

    fn resolve_structure_source(
        &self,
        af_from_entry: Option<(&str, AlphaFoldFragmentId)>,
        effective_db_acc: &str,
    ) -> StructureSource {
        let af_acc_candidate = af_from_entry
            .map(|(af_acc, _)| {
                if af_acc.contains('-') || effective_db_acc.is_empty() {
                    af_acc
                } else {
                    effective_db_acc
                }
            })
            .or_else(|| (!effective_db_acc.is_empty()).then_some(effective_db_acc));
        self.source
            .unwrap_or(if self.is_alphafold_db || af_from_entry.is_some() {
                classify_afdb_structure_source(
                    af_acc_candidate,
                    (!self.db_code.is_empty()).then_some(self.db_code.as_str()),
                )
            } else {
                StructureSource::WwPdb
            })
    }

    pub(super) fn resolve_identifiers(
        &self,
        file_name_hint: Option<&str>,
        chain_label: &str,
        num_chains: usize,
        chain_db_accession: Option<&str>,
    ) -> (
        String,
        Option<String>,
        Option<AlphaFoldFragmentId>,
        StructureSource,
    ) {
        let af_from_entry = (!self.entry_id.is_empty())
            .then(|| parse_alphafold_identifier(&self.entry_id))
            .flatten()
            .or_else(|| file_name_hint.and_then(parse_alphafold_identifier));

        let effective_db_acc = chain_db_accession.unwrap_or(self.db_accession.as_str());
        let source = self.resolve_structure_source(af_from_entry, effective_db_acc);

        if let Some((af_acc, frag_id)) = af_from_entry {
            let is_explicit_isoform = af_acc.contains('-');
            let base_acc = if is_explicit_isoform || effective_db_acc.is_empty() {
                af_acc
            } else {
                effective_db_acc
            };
            let primary_accession = if frag_id.is_canonical_f1() {
                base_acc.to_owned()
            } else {
                format!("{base_acc}-F{}", frag_id.get())
            };
            let secondary = if !is_explicit_isoform
                && frag_id.is_canonical_f1()
                && !self.db_code.is_empty()
                && !self.db_code.eq_ignore_ascii_case(&primary_accession)
            {
                Some(self.db_code.clone())
            } else {
                None
            };
            return (primary_accession, secondary, Some(frag_id), source);
        }

        let hint_stem = file_name_hint.map(strip_structure_extensions);
        let canonical_pdb_id = if is_canonical_pdb_4char_stem(&self.entry_id) {
            Some(self.entry_id.as_str())
        } else {
            hint_stem.filter(|s| is_canonical_pdb_4char_stem(s))
        };

        // Option 2C (`INV-P3D-WWPDB-CANONICAL-ID-2`): Any canonical 4-character wwPDB entry
        // always uses `<ENTRY_ID>_<CHAIN>` as `primary_accession` (regardless of `num_chains`),
        // and stores the bare SIFTS/DBREF UniProt accession in `secondary_accession`.
        if let Some(pdb_id) = canonical_pdb_id {
            let chain_suffix = if chain_label.is_empty() {
                "A"
            } else {
                chain_label
            };
            let primary = format!("{}_{chain_suffix}", pdb_id.to_ascii_uppercase());
            let secondary = if !effective_db_acc.is_empty()
                && !effective_db_acc.eq_ignore_ascii_case(&primary)
            {
                Some(effective_db_acc.to_owned())
            } else if !self.db_code.is_empty() && !self.db_code.eq_ignore_ascii_case(&primary) {
                Some(self.db_code.clone())
            } else {
                None
            };
            return (primary, secondary, None, source);
        }

        let base_stem = if !effective_db_acc.is_empty() && num_chains == 1 {
            effective_db_acc.to_owned()
        } else if !self.entry_id.is_empty() {
            if num_chains > 1 && !chain_label.is_empty() {
                format!("{}_{chain_label}", self.entry_id)
            } else {
                self.entry_id.clone()
            }
        } else if let Some(stem) = hint_stem {
            if num_chains > 1 && !chain_label.is_empty() {
                format!("{stem}_{chain_label}")
            } else {
                stem.to_owned()
            }
        } else if !chain_label.is_empty() {
            format!("CHAIN_{chain_label}")
        } else {
            "STRUCTURE_1".to_owned()
        };

        let secondary =
            if !effective_db_acc.is_empty() && !effective_db_acc.eq_ignore_ascii_case(&base_stem) {
                Some(effective_db_acc.to_owned())
            } else if !self.db_code.is_empty() && !self.db_code.eq_ignore_ascii_case(&base_stem) {
                Some(
                    if num_chains > 1 && !chain_label.is_empty() && !self.db_code.contains('.') {
                        format!("{}_{chain_label}", self.db_code)
                    } else {
                        self.db_code.clone()
                    },
                )
            } else {
                None
            };

        (base_stem, secondary, None, source)
    }

    pub(super) fn format_description(&self) -> String {
        let mut desc = if !self.title.is_empty() {
            self.title.clone()
        } else if !self.db_code.is_empty() {
            self.db_code.clone()
        } else {
            "3D Structure".to_owned()
        };
        if !self.gene_name.is_empty() && !desc.contains("GN=") {
            let _ = write!(desc, " GN={}", self.gene_name);
        }
        if !self.organism_scientific.is_empty() && !desc.contains("OS=") {
            let _ = write!(desc, " [OS={}]", self.organism_scientific);
        }
        desc
    }
}

/// Classifies an `AlphaFold` Database (`AlphaFoldDB` / `AF-<acc>-F*`) structure strictly into
/// [`StructureSource::AfdbSwissProt`] vs [`StructureSource::AfdbProteome`] using canonical
/// `UniProt` accession and entry-name (`db_code`) provenance (`INV-F5-AFDB-PROVENANCE-PURE-1`).
///
/// - `TrEMBL` entries whose `db_code` has the `<accession>_<species>` form (e.g. `A0A1H8T0G2_9GAMM`
///   or `Q12345_9CAUD`) or whose accession classifies as `ReferenceAccessionTier::TrEmbl` /
///   `UniParcUpi` resolve to [`StructureSource::AfdbProteome`].
/// - Reviewed Swiss-Prot accessions (`ReferenceAccessionTier::ReviewedSwissProt`, e.g. `P0A6F5`
///   with mnemonic `CH60_ECOLI`) resolve to [`StructureSource::AfdbSwissProt`].
#[must_use]
pub(super) fn classify_afdb_structure_source(
    accession: Option<&str>,
    db_code: Option<&str>,
) -> StructureSource {
    let Some(raw_acc) = accession.map(str::trim).filter(|s| !s.is_empty()) else {
        return StructureSource::AfdbProteome;
    };
    let base_acc = raw_acc.split('-').next().unwrap_or(raw_acc);
    if let Some(code) = db_code.map(str::trim).filter(|s| !s.is_empty())
        && let Some((prefix, _species)) = code.split_once('_')
        && prefix.eq_ignore_ascii_case(base_acc)
    {
        return StructureSource::AfdbProteome;
    }
    match pvault_core::types::ReferenceAccessionTier::classify(Some(base_acc)) {
        pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt => {
            StructureSource::AfdbSwissProt
        }
        pvault_core::types::ReferenceAccessionTier::TrEmbl
        | pvault_core::types::ReferenceAccessionTier::UniParcUpi => StructureSource::AfdbProteome,
    }
}
