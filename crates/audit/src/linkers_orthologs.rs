//! Vault Header Annotation, `.pdom` Inter-Domain Linker, Clade $N_{\text{eff}}$, & Soluble Backup Ortholog Resolution
//! (`pvault_query::service::audit::linkers_orthologs`).

use super::chain_eval::PrecomputedChainSpine;
use super::domak_3d::segment_construct_domains_domak_3d;
use super::dto::{
    ConstructDomainSource, ConstructDomainSpanDto, ConstructTemplateMutationDto, OrthologBackupDto,
};
use super::projection::AtomConstructProjection;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::nerf::dist_sq;
use pvault_core::biophysics::{
    AaComposition, BiophysicsSummaryDto, ConstructCompartmentIntent, InterDomainLinkerAuditDto,
    audit_inter_domain_linkers_with_optional_ca,
};
use pvault_core::blosum::BLOSUM62_SCORES;
use pvault_core::search::align_dp::{AlignerScratch, align_pct_id_pass1};
use pvault_core::types::{
    Canonical, CanonicalPos1, ClusterId, Construct, ConstructSpan1, EcNumber, FamilyId,
    FrameProjection, Member, MemberPos0, PolymerGapRun, Residue, SecondaryStructure, SeqId,
    SequenceTermini, SubcellularLocation, TaxId, canonicalize_polymer_gap_runs, polymer_sep_slice,
};
use pvault_query::colabfold::{
    MAX_COLABFOLD_MSA_ROWS, ParsedFastaChain, SynthesizedMsaBundle,
    extract_canonical_query_accession, lookup_header_accession_seq_id,
};
use pvault_query::prosite::MatchedCatalogMotifDto;
use pvault_query::reader::VaultConservationExt;
use pvault_query::reader::VaultReader;
use pvault_query::reader::lookup::resolve_unmasked_protein_seed_seq_id_fast;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::colabfold::extract_bracket_tag;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::global_uniprot_reference;
use pvault_storage::p3d::{AccessionDomainQuery, AfdbModelSelector, CrossTableJoinKey};
use pvault_storage::pdom::{extract_uniprot_protein_stem, is_canonical_uniprot_accession};
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

pub(super) struct ChainVaultAnnotations {
    pub(super) matched_accession: Option<String>,
    pub(super) matched_seq_id: Option<u32>,
    pub(super) cluster_id: Option<u32>,
    pub(super) family_name: Option<String>,
    pub(super) compartment_hints: Vec<String>,
}

pub(super) fn extract_chain_header_annotations(
    chain: &ParsedFastaChain,
    compartment_hints: &mut Vec<String>,
    cofactor_hints: &mut Vec<String>,
) -> Option<u8> {
    let header_for_tags = if chain.raw_header.is_empty() {
        chain.header.as_str()
    } else {
        chain.raw_header.as_str()
    };
    if let Some(sub) = extract_bracket_tag(header_for_tags, "SUBCELL=") {
        compartment_hints.push(sub);
    }
    let ec = EcNumber::extract_from_description(header_for_tags);
    if let Some(ec_num) = ec {
        let ec_tag = format!("EC {}", ec_num.as_str());
        if !cofactor_hints.contains(&ec_tag) {
            cofactor_hints.push(ec_tag);
        }
    }
    if let Some(cf) = extract_bracket_tag(header_for_tags, "COFACTOR=")
        && !cofactor_hints.contains(&cf)
    {
        cofactor_hints.push(cf);
    }
    ec.map(|e| e.top_level_class())
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum DomainRecordSource {
    PrimaryVault,
    DomainVault(usize),
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ResolvedDomainRecord {
    canon_span_1based: [u16; 2],
    source: DomainRecordSource,
    seq_id: Option<SeqId>,
    family_name: Option<String>,
}

#[derive(Clone)]
pub(super) struct LabeledDomainSpan {
    pub(super) span: [u16; 2],
    pub(super) family_name: Option<String>,
}

fn resolve_family_name_in_reader<S: VaultStorage>(
    reader: &VaultReader<S>,
    family_id: u32,
    seq_id: SeqId,
) -> Option<String> {
    if let Some(fid) = FamilyId::new(family_id)
        && let Some(name) = reader.metadata().family_name(fid)
        && !name.is_empty()
    {
        return Some(name.to_owned());
    }
    reader
        .index_view()
        .cluster_id_for_seq(seq_id)
        .and_then(|cid| reader.family_for_cluster(cid))
        .map(|(_, name)| name.into_owned())
        .filter(|n| !n.is_empty())
}

fn push_unique_stem(out: &mut Vec<String>, cand: &str) {
    let trimmed = cand.trim();
    if trimmed.is_empty() || trimmed.len() > 96 {
        return;
    }
    if !out.iter().any(|s| s.eq_ignore_ascii_case(trimmed)) {
        out.push(trimmed.to_owned());
    }
}

fn strip_afdb_tile_suffix(s: &str) -> Option<&str> {
    let (prefix, frag) = s.rsplit_once("-F")?;
    if frag.is_empty() || !frag.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    is_canonical_uniprot_accession(prefix).then_some(prefix)
}

#[inline]
fn strip_uniref30_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed.strip_prefix("UniRef30_").unwrap_or(trimmed)
}

/// Extracts a canonical 6- or 10-character `UniProtKB` accession stem from `raw`, returning `None`
/// for `UniParc` (`UPI...`) or non-`UniProtKB` accessions (`INV-1B-1`).
#[inline]
pub(crate) fn extract_canonical_uniprot_stem(raw: &str) -> Option<&str> {
    let cleaned = strip_uniref30_prefix(raw);
    if let Some(af) = AfdbModelSelector::parse(cleaned)
        && is_canonical_uniprot_accession(af.ac)
    {
        return Some(af.ac);
    }
    let stem = extract_uniprot_protein_stem(cleaned);
    if is_canonical_uniprot_accession(stem) {
        return Some(stem);
    }
    if let Some(base_ac) = strip_afdb_tile_suffix(stem) {
        return Some(base_ac);
    }
    let pa = AccessionDomainQuery::parse(cleaned);
    if is_canonical_uniprot_accession(pa.bare_accession) {
        return Some(pa.bare_accession);
    }
    strip_afdb_tile_suffix(pa.stem_without_range)
}

/// Returns `true` iff `raw` denotes a `UniParc` (`UPI...`) accession (`INV-1B-1`).
#[inline]
pub(crate) fn is_uniparc_accession(raw: &str) -> bool {
    let cleaned = strip_uniref30_prefix(raw);
    let stem = extract_uniprot_protein_stem(cleaned);
    stem.len() >= 10
        && stem
            .get(..3)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("UPI"))
}

fn push_expanded_query_stems(out: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(af) = AfdbModelSelector::parse(trimmed) {
        push_unique_stem(out, af.ac);
    }
    let pa = AccessionDomainQuery::parse(trimmed);
    if is_canonical_uniprot_accession(pa.bare_accession) {
        push_unique_stem(out, pa.bare_accession);
    }
    if let Some(base_ac) = strip_afdb_tile_suffix(pa.stem_without_range) {
        push_unique_stem(out, base_ac);
    }
    push_unique_stem(out, pa.stem_without_range);
    let stem = extract_uniprot_protein_stem(trimmed);
    if let Some(base_ac) = strip_afdb_tile_suffix(stem) {
        push_unique_stem(out, base_ac);
    }
    push_unique_stem(out, stem);
    let before_slash = trimmed.split('/').next().unwrap_or(trimmed);
    if let Some((prefix, rest)) = before_slash.split_once('|')
        && (prefix.eq_ignore_ascii_case("sp") || prefix.eq_ignore_ascii_case("tr"))
        && let Some((_ac, entry_tok)) = rest.split_once('|')
        && !entry_tok.is_empty()
        && !entry_tok.contains('|')
    {
        push_unique_stem(out, entry_tok);
    }
    push_unique_stem(out, before_slash);
}

fn matches_protein_stem_entry(acc: &str, stem: &str) -> bool {
    let acc_pa = AccessionDomainQuery::parse(acc);
    let acc_stem = extract_uniprot_protein_stem(acc);
    acc_stem.eq_ignore_ascii_case(stem)
        || acc_pa.stem_without_range.eq_ignore_ascii_case(stem)
        || (is_canonical_uniprot_accession(stem)
            && acc_pa.bare_accession.eq_ignore_ascii_case(stem))
}

fn map_pdom_loci_to_domain_records<S: VaultStorage>(
    reader: &VaultReader<S>,
    source: DomainRecordSource,
    loci: Vec<pvault_query::reader::lookup::PdomResolvedLocus>,
) -> Vec<ResolvedDomainRecord> {
    loci.into_iter()
        .filter_map(|locus| {
            let cspan = locus.canon_span_1based?;
            Some(ResolvedDomainRecord {
                canon_span_1based: [cspan.start_1based(), cspan.end_1based()],
                source,
                seq_id: Some(locus.seq_id),
                family_name: resolve_family_name_in_reader(reader, locus.family_id, locus.seq_id),
            })
        })
        .collect()
}

fn resolve_domain_records_for_seq_id_in_reader<S: VaultStorage>(
    reader: &VaultReader<S>,
    source: DomainRecordSource,
    umask: Option<&RoaringBitmap>,
    seq_id: SeqId,
) -> Vec<ResolvedDomainRecord> {
    let Some(loci) =
        pvault_query::reader::lookup::collect_pdom_csr_loci_for_seq_id(reader, seq_id, umask)
    else {
        return Vec::new();
    };
    map_pdom_loci_to_domain_records(reader, source, loci)
}

fn resolve_domain_records_in_reader<S: VaultStorage>(
    reader: &VaultReader<S>,
    source: DomainRecordSource,
    umask: Option<&RoaringBitmap>,
    stem: &str,
) -> Vec<ResolvedDomainRecord> {
    if stem.is_empty() {
        return Vec::new();
    }
    let dom = reader.domain_sidecar();
    let mut single_csr: Option<Vec<ResolvedDomainRecord>> = None;
    if let Some(loci) = pvault_query::reader::lookup::collect_pdom_csr_loci_for_stem(
        reader,
        stem,
        &[],
        umask,
        pvault_query::reader::lookup::PdomSeedLookupMode::FastPrefixOnly,
    ) {
        let seeded = map_pdom_loci_to_domain_records(reader, source, loci);
        if seeded.len() >= 2 {
            return seeded;
        }
        if seeded.len() == 1 {
            single_csr = Some(seeded);
        }
    }
    let limit = NonZeroU32::new(256).unwrap_or(NonZeroU32::MIN);
    let hits = reader.metadata().scan_accession_prefix(stem, limit);
    if hits.is_empty() {
        return single_csr.unwrap_or_default();
    }
    if dom.is_some_and(|d| d.has_protein_csr()) {
        for (seq_id, acc) in &hits {
            if matches_protein_stem_entry(acc, stem) {
                let csr_spans =
                    resolve_domain_records_for_seq_id_in_reader(reader, source, umask, *seq_id);
                if csr_spans.len() >= 2 {
                    return csr_spans;
                }
                if csr_spans.len() == 1 && single_csr.is_none() {
                    single_csr = Some(csr_spans);
                }
            }
        }
    }
    if let Some(single) = single_csr {
        return single;
    }
    let mut spans = Vec::with_capacity(hits.len());
    for (seq_id, acc) in hits {
        if umask.is_some_and(|m| !m.contains(seq_id.get()))
            || !matches_protein_stem_entry(&acc, stem)
        {
            continue;
        }
        if let Some((s, e)) = dom.and_then(|d| d.domain_bounds_for_seq(seq_id)) {
            spans.push(ResolvedDomainRecord {
                canon_span_1based: [s.get(), e.get()],
                source,
                seq_id: Some(seq_id),
                family_name: resolve_family_name_in_reader(reader, 0, seq_id),
            });
        } else if let Some(sp) = pvault_storage::metadata::index::parse_accession_residue_span(&acc)
        {
            spans.push(ResolvedDomainRecord {
                canon_span_1based: [sp.start_1based(), sp.end_1based()],
                source,
                seq_id: Some(seq_id),
                family_name: resolve_family_name_in_reader(reader, 0, seq_id),
            });
        }
    }
    spans.sort_unstable_by_key(|r| r.canon_span_1based);
    spans.dedup_by_key(|r| r.canon_span_1based);
    spans
}

fn populate_member_vault_annotations(
    meta: &pvault_storage::metadata::MetadataIndex,
    sid: SeqId,
    matched_accession: &mut Option<String>,
    compartment_hints: &mut Vec<String>,
    cofactor_hints: &mut Vec<String>,
) {
    let Ok((acc, desc)) = meta.get_header(sid) else {
        return;
    };
    *matched_accession = Some(acc);
    if compartment_hints.is_empty() {
        for loc in SubcellularLocation::ALL {
            if meta.bitmap_for_location(loc).contains(sid.get()) {
                compartment_hints.push(loc.as_str().to_owned());
            }
        }
        if compartment_hints.is_empty()
            && let Some(sub) = extract_bracket_tag(&desc, "SUBCELL=")
        {
            compartment_hints.push(sub);
        }
    }
    // INV-D2-OUTER-MEMBRANE-BETA-BARREL-10: preserve explicit `outer_membrane` provenance both
    // from `[SUBCELL=...]` tags (synthetic/custom headers) and from production Swiss-Prot
    // descriptions (`"outer membrane"` / `"porin"`) paired with `CellMembrane`, since `pvault-ingest`
    // maps `cell_outer_membrane` into `SubcellularLocation::CellMembrane` without writing `[SUBCELL=]`.
    let has_outer_hint = compartment_hints.iter().any(|h| {
        h.eq_ignore_ascii_case("outer_membrane") || h.eq_ignore_ascii_case("cell_outer_membrane")
    });
    if !has_outer_hint {
        let subcell_mentions_outer = extract_bracket_tag(&desc, "SUBCELL=").is_some_and(|s| {
            s.to_ascii_lowercase().contains("outer membrane")
                || s.to_ascii_lowercase().contains("outer_membrane")
        });
        let desc_lower = desc.to_ascii_lowercase();
        let desc_mentions_outer_barrel = (meta
            .bitmap_for_location(SubcellularLocation::CellMembrane)
            .contains(sid.get())
            || desc_lower.contains("outer membrane"))
            && (desc_lower.contains("outer membrane") || desc_lower.contains("porin"));
        if subcell_mentions_outer || desc_mentions_outer_barrel {
            compartment_hints.push("outer_membrane".to_owned());
        }
    }
    if let Some(ec) = EcNumber::extract_from_description(&desc)
        .map(|e| e.as_str().to_owned())
        .or_else(|| extract_bracket_tag(&desc, "EC="))
    {
        let ec_tag = format!("EC {ec}");
        if !cofactor_hints.contains(&ec_tag) {
            cofactor_hints.push(ec_tag);
        }
    }
    if let Some(cf) = extract_bracket_tag(&desc, "COFACTOR=")
        && !cofactor_hints.contains(&cf)
    {
        cofactor_hints.push(cf);
    }
}

fn project_member_domain_onto_construct_tail(
    member_seq: &[Residue],
    rem_construct: &[Residue],
    offset_0based: usize,
) -> Option<[u16; 2]> {
    if member_seq.is_empty() || rem_construct.is_empty() {
        return None;
    }
    let proj = FrameProjection::<Member, Construct>::build(member_seq, rem_construct);
    let mut mapped_count = 0usize;
    let mut conserved_count = 0usize;
    let mut first_rel: Option<usize> = None;
    let mut last_rel: Option<usize> = None;
    for (m_idx, &m_res) in member_seq.iter().enumerate() {
        if let Some(m0) = MemberPos0::try_from_usize(m_idx)
            && let Some(c0) = proj.project_0based(m0)
        {
            let c_rel = c0.as_usize();
            let Some(&c_res) = rem_construct.get(c_rel) else {
                continue;
            };
            mapped_count += 1;
            if m_res == c_res || BLOSUM62_SCORES[m_res.as_usize()][c_res.as_usize()] > 0 {
                conserved_count += 1;
            }
            first_rel = Some(first_rel.map_or(c_rel, |prev| prev.min(c_rel)));
            last_rel = Some(last_rel.map_or(c_rel, |prev| prev.max(c_rel)));
        }
    }
    if mapped_count * 10 < member_seq.len() * 7 || conserved_count * 2 < mapped_count {
        return None;
    }
    let (s_rel, e_rel) = (first_rel?, last_rel?);
    if e_rel < s_rel {
        return None;
    }
    let s1 = u16::try_from(offset_0based.checked_add(s_rel)?.checked_add(1)?).ok()?;
    let e1 = u16::try_from(offset_0based.checked_add(e_rel)?.checked_add(1)?).ok()?;
    (s1 <= e1).then_some([s1, e1])
}

fn project_canonical_domains_with_parent(
    parent_seq: &[Residue],
    construct_residues: &[Residue],
    records: &[ResolvedDomainRecord],
) -> Vec<LabeledDomainSpan> {
    let proj = FrameProjection::<Canonical, Construct>::build(parent_seq, construct_residues);
    let mut out: Vec<LabeledDomainSpan> = Vec::with_capacity(records.len());
    let mut prev_end_1b = 0u16;
    for rec in records {
        let [cs, ce] = rec.canon_span_1based;
        if cs == 0 || ce < cs || usize::from(ce) > parent_seq.len() {
            continue;
        }
        let canon_len = usize::from(ce - cs) + 1;
        let mut mapped = 0usize;
        let mut conserved = 0usize;
        let mut first_q: Option<u16> = None;
        let mut last_q: Option<u16> = None;
        for c_pos in cs..=ce {
            if let Some(cp1) = CanonicalPos1::new(c_pos)
                && let Some(qp1) = proj.project_1based(cp1)
            {
                let q = qp1.get();
                let Some(&p_res) = parent_seq.get(usize::from(c_pos - 1)) else {
                    continue;
                };
                let Some(&c_res) = construct_residues.get(usize::from(q - 1)) else {
                    continue;
                };
                mapped += 1;
                if p_res == c_res || BLOSUM62_SCORES[p_res.as_usize()][c_res.as_usize()] > 0 {
                    conserved += 1;
                }
                first_q = Some(first_q.map_or(q, |prev| prev.min(q)));
                last_q = Some(last_q.map_or(q, |prev| prev.max(q)));
            }
        }
        if mapped * 10 < canon_len * 7 || conserved * 2 < mapped {
            continue;
        }
        if let (Some(qs), Some(qe)) = (first_q, last_q)
            && qs <= qe
            && qs > prev_end_1b
        {
            out.push(LabeledDomainSpan {
                span: [qs, qe],
                family_name: rec.family_name.clone(),
            });
            prev_end_1b = qe;
        }
    }
    out
}

fn brick_slice_is_conserved(parent_slice: &[Residue], brick_seq: &[Residue]) -> bool {
    if parent_slice.is_empty() || brick_seq.is_empty() {
        return false;
    }
    if parent_slice.len() == brick_seq.len() {
        let conserved = parent_slice
            .iter()
            .zip(brick_seq)
            .filter(|&(&a, &b)| a == b || BLOSUM62_SCORES[a.as_usize()][b.as_usize()] > 0)
            .count();
        return conserved * 2 >= brick_seq.len();
    }
    let proj = FrameProjection::<Member, Construct>::build(brick_seq, parent_slice);
    let mut mapped = 0usize;
    let mut conserved = 0usize;
    for (m_idx, &m_res) in brick_seq.iter().enumerate() {
        if let Some(m0) = MemberPos0::try_from_usize(m_idx)
            && let Some(c0) = proj.project_0based(m0)
            && let Some(&p_res) = parent_slice.get(c0.as_usize())
        {
            mapped += 1;
            if m_res == p_res || BLOSUM62_SCORES[m_res.as_usize()][p_res.as_usize()] > 0 {
                conserved += 1;
            }
        }
    }
    let min_len = parent_slice.len().min(brick_seq.len());
    mapped * 5 >= min_len * 3 && conserved * 2 >= mapped
}

pub(super) struct PreDomakPdomResult {
    pub(super) spans: Vec<LabeledDomainSpan>,
    pub(super) sea_spans: Vec<pvault_core::types::ConstructSpan1>,
    pub(super) cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor>,
    pub(super) has_outer_membrane_beta_barrel: bool,
    pub(super) has_ig_domain: bool,
    pub(super) has_cytochrome_c_domain: bool,
}

pub(super) struct ChainDomainsAndLinkers {
    pub(super) domains: Vec<ConstructDomainSpanDto>,
    pub(super) pdom_sea_spans: Vec<pvault_core::types::ConstructSpan1>,
    pub(super) pdom_cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor>,
    pub(super) pdom_has_outer_membrane_beta_barrel: bool,
    pub(super) pdom_has_ig_domain: bool,
    pub(super) pdom_has_cytochrome_c_domain: bool,
    pub(super) template_mutations: Vec<ConstructTemplateMutationDto>,
    pub(super) inter_domain_linkers: Vec<InterDomainLinkerAuditDto>,
}

#[inline]
fn pfam_base_token(name: &str) -> &str {
    let trimmed = name.trim();
    trimmed.split(['.', ' ']).next().unwrap_or(trimmed)
}

#[inline]
fn is_sumo_rad60_pfam(name: &str) -> bool {
    let base = pfam_base_token(name);
    base.eq_ignore_ascii_case("PF11976") || name.trim().eq_ignore_ascii_case("Rad60-SLD")
}

#[inline]
fn is_ubiquitin_fold_pfam(name: &str) -> bool {
    let base = pfam_base_token(name);
    base.eq_ignore_ascii_case("PF00240") || name.trim().eq_ignore_ascii_case("ubiquitin")
}

#[inline]
fn is_mbp_pfam(name: &str) -> bool {
    let base = pfam_base_token(name);
    base.eq_ignore_ascii_case("PF01547") || name.trim().eq_ignore_ascii_case("SBP_bac_1")
}

#[inline]
fn is_gst_n_pfam(name: &str) -> bool {
    let base = pfam_base_token(name);
    base.eq_ignore_ascii_case("PF02798") || name.trim().eq_ignore_ascii_case("GST_N")
}

#[inline]
fn is_gst_c_pfam(name: &str) -> bool {
    let base = pfam_base_token(name);
    let trimmed = name.trim();
    base.eq_ignore_ascii_case("PF00043")
        || base.eq_ignore_ascii_case("PF14497")
        || trimmed.eq_ignore_ascii_case("GST_C")
        || trimmed.eq_ignore_ascii_case("GST_C_3")
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum LargeFusionTagKind {
    SumoRad60,
    SumoUbiquitinFold,
    Mbp,
    Gst,
}

impl LargeFusionTagKind {
    const fn label(self) -> &'static str {
        match self {
            Self::SumoRad60 | Self::SumoUbiquitinFold => "N-term SUMO",
            Self::Mbp => "N-term MBP",
            Self::Gst => "N-term GST",
        }
    }
}

fn find_ulp1_sumo_cut(
    residues: &[Residue],
    dom_end_1b: usize,
    require_sumo_tail: bool,
) -> Option<(usize, usize)> {
    let scan_start = dom_end_1b.saturating_sub(2);
    let scan_end = dom_end_1b.saturating_add(20).min(residues.len());
    for pos in scan_start..scan_end {
        if pos + 2 >= residues.len() {
            break;
        }
        if residues[pos] != Residue::G
            || residues[pos + 1] != Residue::G
            || residues[pos + 2] == Residue::P
        {
            continue;
        }
        if require_sumo_tail {
            // Canonical SUMO C-terminal tail `[QET][ITVA]GG↓[^P]` (e.g., SMT3 `EQIGG`,
            // SUMO1 `EQTGG`, SUMO2/3 `QQVGG`) strictly excluding native polyubiquitin `LRLRGG`.
            if pos < 2
                || !matches!(residues[pos - 2], Residue::Q | Residue::E | Residue::T)
                || !matches!(
                    residues[pos - 1],
                    Residue::I | Residue::T | Residue::V | Residue::A
                )
            {
                continue;
            }
        }
        return Some((pos + 2, pos + 2));
    }
    None
}

fn find_downstream_protease_cut(
    residues: &[Residue],
    scan_start: usize,
    scan_end: usize,
    min_scissile_cut: usize,
) -> Option<pvault_core::biophysics::ProteaseCutHit> {
    let limit = scan_end.min(residues.len());
    for pos in scan_start..limit {
        if let Some(hit) = pvault_core::biophysics::match_site_specific_protease_at(residues, pos)
            && hit.scissile_cut > min_scissile_cut
            && hit.motif_recognition_end <= limit
        {
            return Some(hit);
        }
    }
    None
}

fn has_non_tag_downstream_cargo(
    seq_len: usize,
    scissile_cut: usize,
    tag_dom_end: usize,
    tag_cover_end: Option<usize>,
    pdom_spans: &[LabeledDomainSpan],
    domain_cover: &[&TransitiveClusterHit],
) -> bool {
    const MIN_CARGO_AA: usize = 30;
    if seq_len.saturating_sub(scissile_cut) < MIN_CARGO_AA {
        return false;
    }
    let cover_has_downstream_domain = domain_cover.len() >= 2
        && domain_cover
            .iter()
            .any(|h| usize::from(h.query_span.end_1based()) >= scissile_cut + MIN_CARGO_AA);
    let pdom_has_downstream_domain = pdom_spans.iter().any(|d| {
        usize::from(d.span[0]) > tag_dom_end
            && usize::from(d.span[1]) >= scissile_cut + 25
            && !d.family_name.as_deref().is_some_and(is_gst_c_pfam)
    });
    let extends_past_tag_cluster =
        tag_cover_end.is_some_and(|ce| seq_len.saturating_sub(ce) >= MIN_CARGO_AA);
    cover_has_downstream_domain || pdom_has_downstream_domain || extends_past_tag_cluster
}

/// Deterministic `.pdom`-backed N-terminal large solubility fusion tag detector (`SUMO`, `MBP`,
/// compound `GST_N`+`GST_C`) gated strictly on N-terminal placement + canonical downstream
/// protease cleavage + `>= 30 aa` non-tag downstream cargo (`INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`).
pub(super) fn detect_deterministic_large_n_fusion_tag(
    construct_slice: pvault_core::types::PolypeptideSlice<'_>,
    sp_override: pvault_core::biophysics::SignalPeptideOverride,
    pdom_spans: &[LabeledDomainSpan],
    domain_cover: &[&TransitiveClusterHit],
) -> Option<pvault_core::biophysics::LargeFusionTagHit> {
    let residues = construct_slice.residues();
    if residues.len() < 80 || pdom_spans.is_empty() {
        return None;
    }
    let resolved_sp =
        pvault_core::biophysics::resolve_signal_peptide_residues(construct_slice, sp_override);
    let outer_sp = (resolved_sp.cleavage_end > 0).then_some(resolved_sp.cleavage_end);
    let cassette = pvault_core::biophysics::scan_terminal_engineering_cassettes(residues, outer_sp);
    let n_cassette_end = cassette
        .n_synthetic_end
        .max(usize::from(outer_sp.unwrap_or(0)));

    let mut ordered: Vec<&LabeledDomainSpan> = pdom_spans.iter().collect();
    ordered.sort_unstable_by_key(|d| d.span);

    for dom in &ordered {
        let Some(fname) = dom.family_name.as_deref() else {
            continue;
        };
        let dom_start = usize::from(dom.span[0]);
        let mut tag_dom_end = usize::from(dom.span[1]);
        let kind = if is_sumo_rad60_pfam(fname) && dom_start <= n_cassette_end + 30 {
            LargeFusionTagKind::SumoRad60
        } else if is_ubiquitin_fold_pfam(fname) && dom_start <= n_cassette_end + 30 {
            LargeFusionTagKind::SumoUbiquitinFold
        } else if is_mbp_pfam(fname) && dom_start <= n_cassette_end + 45 {
            LargeFusionTagKind::Mbp
        } else if is_gst_n_pfam(fname) && dom_start <= n_cassette_end + 25 {
            if let Some(gst_c) = ordered.iter().find(|other| {
                other.family_name.as_deref().is_some_and(is_gst_c_pfam)
                    && usize::from(other.span[0]) >= tag_dom_end
                    && usize::from(other.span[0]) <= tag_dom_end + 60
            }) {
                tag_dom_end = usize::from(gst_c.span[1]);
            }
            LargeFusionTagKind::Gst
        } else {
            continue;
        };

        let tag_cover_end = domain_cover
            .iter()
            .find(|h| {
                usize::from(h.query_span.start_1based()) <= tag_dom_end
                    && usize::from(h.query_span.end_1based()) >= dom_start
            })
            .map(|h| usize::from(h.query_span.end_1based()));

        let cut_opt: Option<(&'static str, usize, usize)> = match kind {
            LargeFusionTagKind::SumoRad60 | LargeFusionTagKind::SumoUbiquitinFold => {
                let require_tail = kind == LargeFusionTagKind::SumoUbiquitinFold;
                find_ulp1_sumo_cut(residues, tag_dom_end, require_tail)
                    .map(|(cut, rec_end)| ("Ulp1 (SUMO GG↓X)", cut, rec_end))
                    .or_else(|| {
                        let scan_end = tag_dom_end
                            .saturating_add(32)
                            .max(tag_cover_end.unwrap_or(0).saturating_add(32));
                        find_downstream_protease_cut(residues, tag_dom_end, scan_end, tag_dom_end)
                            .map(|h| (h.label, h.scissile_cut, h.motif_recognition_end))
                    })
            }
            LargeFusionTagKind::Mbp | LargeFusionTagKind::Gst => {
                let max_after_dom = if kind == LargeFusionTagKind::Mbp {
                    115
                } else {
                    85
                };
                let scan_end = tag_dom_end
                    .saturating_add(max_after_dom)
                    .max(tag_cover_end.unwrap_or(0).saturating_add(32));
                find_downstream_protease_cut(residues, tag_dom_end, scan_end, tag_dom_end)
                    .map(|h| (h.label, h.scissile_cut, h.motif_recognition_end))
            }
        };

        if let Some((protease_label, scissile_cut, motif_recognition_end)) = cut_opt
            && has_non_tag_downstream_cargo(
                residues.len(),
                scissile_cut,
                tag_dom_end,
                tag_cover_end,
                pdom_spans,
                domain_cover,
            )
        {
            return Some(pvault_core::biophysics::LargeFusionTagHit {
                tag_label: kind.label(),
                protease_label,
                scissile_cut,
                motif_recognition_end,
            });
        }
    }
    None
}

/// Resolves an N-terminal large solubility/purification fusion tag, preferring Wave 1A's
/// vault-independent [`pvault_core::biophysics::BuiltInFusionTagHit`] and falling back to
/// `.pdom`-backed [`detect_deterministic_large_n_fusion_tag`] **strictly** when
/// `builtin_fusion.is_none()` (`INV-W2A-PRESEARCH-FUSION-1`).
pub(super) fn resolve_large_n_fusion_tag(
    builtin_fusion: Option<pvault_core::biophysics::BuiltInFusionTagHit>,
    construct_slice: pvault_core::types::PolypeptideSlice<'_>,
    sp_override: pvault_core::biophysics::SignalPeptideOverride,
    pdom_spans: &[LabeledDomainSpan],
    domain_cover: &[&TransitiveClusterHit],
) -> Option<pvault_core::biophysics::LargeFusionTagHit> {
    if let Some(hit) = builtin_fusion {
        return hit.to_large_fusion_tag_hit();
    }
    detect_deterministic_large_n_fusion_tag(construct_slice, sp_override, pdom_spans, domain_cover)
}

#[inline]
fn is_pdom_sea_family_name(name: &str) -> bool {
    let trimmed = name.trim();
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    base.eq_ignore_ascii_case("PF01390") || trimmed.eq_ignore_ascii_case("SEA")
}

#[inline]
fn matches_ig_pfam_token(tok: &str) -> bool {
    let trimmed = tok.trim();
    let base = pfam_base_token(trimmed);
    base.eq_ignore_ascii_case("PF07686")
        || base.eq_ignore_ascii_case("PF07654")
        || base.eq_ignore_ascii_case("PF00047")
        || trimmed.eq_ignore_ascii_case("V-set")
        || trimmed.eq_ignore_ascii_case("C1-set")
        || trimmed.eq_ignore_ascii_case("ig")
}

/// Returns `true` iff `name` matches an authoritative Pfam immunoglobulin family accession
/// (`PF07686` V-set, `PF07654` C1-set, `PF00047` ig) or canonical Pfam short ID (`INV-1B-2`).
#[inline]
pub(crate) fn is_ig_pfam_family_name(name: &str) -> bool {
    let trimmed = name.trim();
    if matches_ig_pfam_token(trimmed) {
        return true;
    }
    if let Some((_, inner)) = trimmed.split_once('(')
        && let Some(tok) = inner.strip_suffix(')')
    {
        return matches_ig_pfam_token(tok);
    }
    false
}

/// Lefranc et al. (2003, *Dev. Comp. Immunol.* 27:55-77) IMGT V-domain invariant framework triad:
/// `1st-CYS` (`Cys23`) in FR1, `10..=17` intervening CDR1-IMGT residues (`w - c1 in 11..=18`,
/// covering full 5-12 aa CDR1-IMGT including human `IGKV4-1`), `CONSERVED-TRP` (`Trp41`) in FR2
/// (`W[YF]Q` light-chain or `W[VFILMY][RKQL]Q` heavy-chain/VHH/`IGKV2`), and `2nd-CYS` (`Cys104`)
/// `45..=70` residues downstream (`y - w in 45..=70`) in FR3 (`Y[YF]C`) (`INV-1B-2`).
#[must_use]
pub(crate) fn has_imgt_v_domain_framework_triad(residues: &[Residue]) -> bool {
    const IMGT_CDR1_MIN_SEP: usize = 11;
    const IMGT_CDR1_MAX_SEP: usize = 18;
    const IMGT_FR2_TO_FR3_MIN_SEP: usize = 45;
    const IMGT_FR2_TO_FR3_MAX_SEP: usize = 70;

    let n = residues.len();
    if n < IMGT_CDR1_MIN_SEP + IMGT_FR2_TO_FR3_MIN_SEP + 3 {
        return false;
    }
    for (c1, &res) in residues.iter().enumerate() {
        if res != Residue::C {
            continue;
        }
        let w_lo = c1.saturating_add(IMGT_CDR1_MIN_SEP);
        let w_hi = c1
            .saturating_add(IMGT_CDR1_MAX_SEP)
            .min(n.saturating_sub(3));
        if w_lo > w_hi {
            break;
        }
        for w in w_lo..=w_hi {
            if !matches_imgt_fr2_trp41(residues, w) {
                continue;
            }
            let y_lo = w.saturating_add(IMGT_FR2_TO_FR3_MIN_SEP);
            let y_hi = w
                .saturating_add(IMGT_FR2_TO_FR3_MAX_SEP)
                .min(n.saturating_sub(3));
            if y_lo > y_hi {
                continue;
            }
            for y in y_lo..=y_hi {
                if residues[y] == Residue::Y
                    && matches!(residues[y + 1], Residue::Y | Residue::F)
                    && residues[y + 2] == Residue::C
                {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn matches_imgt_fr2_trp41(residues: &[Residue], w: usize) -> bool {
    if residues[w] != Residue::W {
        return false;
    }
    let light_fr2 = w + 2 < residues.len()
        && matches!(residues[w + 1], Residue::Y | Residue::F)
        && residues[w + 2] == Residue::Q;
    let heavy_or_igkv2_fr2 = w + 3 < residues.len()
        && matches!(
            residues[w + 1],
            Residue::V | Residue::F | Residue::I | Residue::L | Residue::M | Residue::Y
        )
        && matches!(
            residues[w + 2],
            Residue::R | Residue::K | Residue::Q | Residue::L
        )
        && residues[w + 3] == Residue::Q;
    light_fr2 || heavy_or_igkv2_fr2
}

#[inline]
fn contains_ascii_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    if nlen == 0 || nlen > bytes.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let end = pos + nlen;
        let prev_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let next_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if prev_ok && next_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Returns `true` iff `text` (chain header, family name, or matched annotation) carries an
/// unambiguous engineered-antibody or immunoglobulin variable-domain cue while explicitly
/// rejecting bare `"fab"`, bare `"immunoglobulin"`, bare `"antibody"`, `"binding protein"` /
/// `"receptor"` descriptions, and embedded base-36 accession substrings like `Q9VHH3`
/// (preserving `FabI`, Protein A/G, Fc receptors, and *Drosophila* `Q9VHH*` under `INV-1B-2`,
/// `INV-W1B-IGV-PROSS-5`).
#[must_use]
pub(crate) fn has_unambiguous_ig_v_annotation_cue(text: &str) -> bool {
    const TOKEN_CUES: [&str; 2] = ["scfv", "vhh"];
    const PHRASE_CUES: [&str; 11] = [
        "single-chain fv",
        "nanobody",
        "heavy chain variable",
        "light chain variable",
        "immunoglobulin heavy",
        "immunoglobulin light",
        "immunoglobulin kappa",
        "immunoglobulin lambda",
        "ig heavy chain v",
        "ig kappa chain v",
        "ig lambda chain v",
    ];
    let lower = text.to_ascii_lowercase();
    if lower.contains("binding protein") || lower.contains("receptor") {
        return false;
    }
    TOKEN_CUES
        .iter()
        .any(|cue| contains_ascii_token(&lower, cue))
        || PHRASE_CUES.iter().any(|cue| lower.contains(cue))
}

/// Authoritative external-evidence Ig-V / Ig-C1 detector (`INV-1B-2`, `INV-W1B-IGV-PROSS-5`,
/// `INV-SCI-EXTERNAL-ORACLE-1`): returns `true` on `.pdom` (`PF07686`/`PF07654`/`PF00047`
/// preserved pre-DOMAK), PROSITE `PS00290` (`IG_MHC`), or Lefranc (2003) IMGT V-domain triad.
#[must_use]
pub(crate) fn is_authoritative_ig_domain_chain(
    pdom_has_ig_domain: bool,
    domains: &[ConstructDomainSpanDto],
    matched_motifs: &[MatchedCatalogMotifDto],
    residues: &[Residue],
) -> bool {
    pdom_has_ig_domain
        || domains.iter().any(|d| is_ig_pfam_family_name(&d.label))
        || matched_motifs.iter().any(|m| {
            m.id.eq_ignore_ascii_case("PS00290")
                || m.secondary_id
                    .as_deref()
                    .is_some_and(|s| s.eq_ignore_ascii_case("PS00290"))
        })
        || has_imgt_v_domain_framework_triad(residues)
}

/// Multi-signal Ig-V / scFv / VHH detector combining [`is_authoritative_ig_domain_chain`] with
/// unambiguous variable-domain/engineered-antibody metadata cues (`INV-W1B-IGV-PROSS-5`).
#[must_use]
pub(crate) fn is_authoritative_ig_domain_chain_with_cues(
    pdom_has_ig_domain: bool,
    domains: &[ConstructDomainSpanDto],
    matched_motifs: &[MatchedCatalogMotifDto],
    residues: &[Residue],
    annotation_cues: &[Option<&str>],
) -> bool {
    is_authoritative_ig_domain_chain(pdom_has_ig_domain, domains, matched_motifs, residues)
        || annotation_cues
            .iter()
            .flatten()
            .any(|cue| has_unambiguous_ig_v_annotation_cue(cue))
}

/// Returns `true` iff `hints` confirms a cytosolic/cytoplasmic compartment with zero secretory,
/// extracellular, membrane, or secretory-organelle-lumen hints (`INV-1B-5`).
#[must_use]
pub(crate) fn is_pure_cytoplasm_compartment_hint(hints: &[String]) -> bool {
    let mut has_cytoplasm = false;
    for hint in hints {
        let lower = hint.to_ascii_lowercase();
        if lower.contains("secreted")
            || lower.contains("extracellular")
            || lower.contains("membrane")
            || lower.contains("periplasm")
            || lower.contains("endoplasmic")
            || lower.contains("golgi")
            || lower.contains("lysosome")
            || lower.contains("vacuole")
            || lower.contains("endosome")
            || lower.contains("exosome")
        {
            return false;
        }
        if lower.contains("cytoplasm") || lower.contains("cytosol") {
            has_cytoplasm = true;
        }
    }
    has_cytoplasm
}

/// Verifies that query residues `1..=30` align natively (without an exogenous N-terminal leader
/// shift) to the matched cytoplasmic homolog's N-terminus (`INV-1B-5`).
#[must_use]
pub(crate) fn is_native_cytoplasmic_nterm_aligned(
    query_residues: &[Residue],
    ref_residues: &[Residue],
) -> bool {
    const NTERM_CHECK_WINDOW: usize = 30;
    const NTERM_MIN_CHECK_LEN: usize = 15;

    let check_len = NTERM_CHECK_WINDOW
        .min(query_residues.len())
        .min(ref_residues.len());
    if check_len < NTERM_MIN_CHECK_LEN {
        return false;
    }
    let proj = FrameProjection::<Member, Construct>::build(ref_residues, query_residues);
    let Some((first_q, first_r)) = (0..query_residues.len()).find_map(|q| {
        proj.project_back_raw_0based(q)
            .map(|r| (q, usize::from(r.get())))
    }) else {
        return false;
    };
    if first_q > 3 || first_r > 3 {
        return false;
    }
    let mut mapped = 0usize;
    let mut conserved = 0usize;
    for (q_idx, &q_res) in query_residues.iter().take(check_len).enumerate() {
        let Some(r0) = proj.project_back_raw_0based(q_idx) else {
            continue;
        };
        let r_idx = usize::from(r0.get());
        if r_idx >= check_len + 3 || q_idx.abs_diff(r_idx) > 5 {
            continue;
        }
        let Some(&r_res) = ref_residues.get(r_idx) else {
            continue;
        };
        mapped += 1;
        let is_sec_equiv = matches!(q_res, Residue::U | Residue::X)
            && matches!(r_res, Residue::C | Residue::U | Residue::X);
        if q_res == r_res || is_sec_equiv || BLOSUM62_SCORES[r_res.as_usize()][q_res.as_usize()] > 0
        {
            conserved += 1;
        }
    }
    mapped * 10 >= check_len * 7 && conserved * 2 >= mapped
}

struct PreDomakPdomAnnotations {
    sea_spans: Vec<pvault_core::types::ConstructSpan1>,
    cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor>,
    has_outer_membrane_beta_barrel: bool,
    has_ig_domain: bool,
    has_cytochrome_c_domain: bool,
}

/// Preserves pre-DOMAK `.pdom` Pfam annotations (`PF01390` SEA spans, obligate prosthetic
/// cofactor families, outer-membrane β-barrel families, Ig-V/C1 families, and c-type cytochrome
/// families) before DOMAK 3D segmentation (`INV-D1-COFACTOR-SEA-5`, `INV-D2-PFAM-PDOM-COFACTOR-2`,
/// `INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`, `INV-1B-2`, `INV-W1B-COFACTOR-MOTIF-7`).
fn extract_pre_domak_pdom_annotations(pdom_spans: &[LabeledDomainSpan]) -> PreDomakPdomAnnotations {
    let mut sea_spans = Vec::new();
    let mut cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor> = Vec::new();
    let mut has_outer_membrane_beta_barrel = false;
    let mut has_ig_domain = false;
    let mut has_cytochrome_c_domain = false;
    for item in pdom_spans {
        let Some(fname) = item.family_name.as_deref() else {
            continue;
        };
        if is_pdom_sea_family_name(fname)
            && let Some(sp) =
                pvault_core::types::ConstructSpan1::from_raw_1based(item.span[0], item.span[1])
        {
            sea_spans.push(sp);
        }
        if let Some(cf) = pvault_core::types::lookup_pfam_obligate_cofactor(fname)
            && !cofactors.iter().any(|ex| ex.accession == cf.accession)
        {
            cofactors.push(cf);
        }
        if pvault_core::types::is_pfam_outer_membrane_beta_barrel(fname) {
            has_outer_membrane_beta_barrel = true;
        }
        if is_ig_pfam_family_name(fname) {
            has_ig_domain = true;
        }
        if pvault_core::types::is_pfam_cytochrome_c_family(fname) {
            has_cytochrome_c_domain = true;
        }
    }
    PreDomakPdomAnnotations {
        sea_spans,
        cofactors,
        has_outer_membrane_beta_barrel,
        has_ig_domain,
        has_cytochrome_c_domain,
    }
}

pub(super) fn normalize_non_overlapping_labeled_domains(
    raw_spans: Vec<LabeledDomainSpan>,
    seq_len: usize,
) -> Vec<LabeledDomainSpan> {
    let max_pos = u16::try_from(seq_len).unwrap_or(u16::MAX);
    if max_pos == 0 {
        return Vec::new();
    }
    let mut clamped: Vec<LabeledDomainSpan> = raw_spans
        .into_iter()
        .filter_map(|item| {
            let cs = item.span[0].max(1).min(max_pos);
            let ce = item.span[1].min(max_pos);
            (cs <= ce).then_some(LabeledDomainSpan {
                span: [cs, ce],
                family_name: item.family_name,
            })
        })
        .collect();
    clamped.sort_unstable_by_key(|d| d.span);
    let mut out: Vec<LabeledDomainSpan> = Vec::with_capacity(clamped.len());
    for item in clamped {
        if let Some(prev) = out.last()
            && item.span[0] <= prev.span[1]
        {
            continue;
        }
        out.push(item);
    }
    out
}

fn build_domain_span_dtos(
    spans: &[LabeledDomainSpan],
    source: Option<ConstructDomainSource>,
) -> Vec<ConstructDomainSpanDto> {
    let Some(src) = source else {
        return Vec::new();
    };
    spans
        .iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            let span =
                pvault_core::types::ConstructSpan1::from_raw_1based(item.span[0], item.span[1])?;
            let label = match src {
                ConstructDomainSource::PfamPdom => item
                    .family_name
                    .as_deref()
                    .filter(|n| !n.is_empty())
                    .map_or_else(|| format!("Domain {}", idx + 1), str::to_owned),
                ConstructDomainSource::Domak3d => format!("Domain {}", idx + 1),
            };
            Some(ConstructDomainSpanDto {
                span,
                source: src,
                label,
            })
        })
        .collect()
}

const MIN_TEMPLATE_IDENTITY_PCT: usize = 90;
const MAX_TEMPLATE_SUBSTITUTIONS: usize = 8;

#[derive(Copy, Clone)]
pub(super) struct DomainEvalChainContext<'a> {
    pub(super) matched_seq_id: Option<u32>,
    pub(super) matched_accession: Option<&'a str>,
    pub(super) seeded_unique_member_sid: Option<SeqId>,
    pub(super) exact_member_sid: Option<SeqId>,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) cluster_hits: &'a [TransitiveClusterHit],
}

impl<'a> DomainEvalChainContext<'a> {
    pub(super) fn from_audit(
        input: &super::chain_eval::SingleChainAuditInput<'a>,
        annotations: &'a ChainVaultAnnotations,
    ) -> Self {
        Self {
            matched_seq_id: annotations.matched_seq_id,
            matched_accession: annotations.matched_accession.as_deref(),
            seeded_unique_member_sid: (input.idx == 0)
                .then_some(input.seeded_unique_member_sid)
                .flatten(),
            exact_member_sid: input.exact_member_anchor.map(|a| a.seq_id),
            intent: input.query.intent,
            cluster_hits: input.cluster_hits,
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum GapRunDomainOwner {
    Unassigned = 0,
    DomainA = 1,
    DomainB = 2,
}

const _: () = assert!(core::mem::size_of::<Option<GapRunDomainOwner>>() == 1);

const MAX_3D_GAP_TIGHTEN_AA: usize = 120;
const TERTIARY_CONTACT_CUTOFF_SQ_A2: f32 = 64.0;
/// Non-local tertiary sequence-separation floor (`|i - j| >= 8` in both construct and polymer
/// coordinates) excluding intra-helix/curved-helix local neighbors (`i +- 1..7`) so un-packed
/// helical rods and solvent-exposed `(EAAAK)_n` linkers register zero tertiary contacts.
const TERTIARY_MIN_SEQ_SEP: usize = 8;
const MAX_EXTENDED_CONTOUR_A_PER_AA: f32 = 3.50;

const CORE_SYNTHETIC_LINKER_MOTIFS: [&[Residue]; 5] = [
    &[Residue::G, Residue::G, Residue::G, Residue::G, Residue::S],
    &[Residue::E, Residue::A, Residue::A, Residue::A, Residue::K],
    &[
        Residue::G,
        Residue::S,
        Residue::A,
        Residue::G,
        Residue::S,
        Residue::A,
    ],
    &[Residue::P, Residue::A, Residue::P, Residue::A, Residue::P],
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
];

#[inline]
fn contains_core_synthetic_linker_motif(slice: &[Residue]) -> bool {
    CORE_SYNTHETIC_LINKER_MOTIFS
        .iter()
        .any(|motif| slice.len() >= motif.len() && slice.windows(motif.len()).any(|w| w == *motif))
}

#[inline]
fn is_short_synthetic_gs_linker(slice: &[Residue]) -> bool {
    (2..=12).contains(&slice.len())
        && slice.iter().all(|&r| matches!(r, Residue::G | Residue::S))
        && slice.contains(&Residue::G)
        && (slice.contains(&Residue::S) || slice.len() >= 3)
}

#[inline]
fn contains_gs_digram(slice: &[Residue]) -> bool {
    slice.windows(2).any(|w| {
        matches!(
            (w[0], w[1]),
            (Residue::G, Residue::S | Residue::G) | (Residue::S, Residue::G)
        )
    })
}

fn detect_secreted_furin_liability(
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

#[inline]
const fn is_dssp_structured(ss: SecondaryStructure) -> bool {
    matches!(ss, SecondaryStructure::Helix | SecondaryStructure::Sheet)
}

struct ProjectedDsspBackbone<'a> {
    residues: &'a [Residue],
    canon_gaps: Vec<PolymerGapRun>,
    ss: Vec<SecondaryStructure>,
    ca: Vec<Option<[f32; 3]>>,
    atom_idx: Vec<Option<usize>>,
}

impl<'a> ProjectedDsspBackbone<'a> {
    fn build(
        p3d: &PrecomputedCluster3d,
        proj: &AtomConstructProjection,
        residues: &'a [Residue],
    ) -> Self {
        let n_atoms = p3d.atoms0.len();
        let active_res = p3d.active_3d_residues();
        let res_opt = (active_res.len() == n_atoms).then_some(active_res);
        let canon_gaps =
            canonicalize_polymer_gap_runs(&p3d.resolved_3d.ensemble.state0.gap_runs, n_atoms)
                .into_owned();
        let dssp = compute_dssp_secondary_structure_with_gaps(&p3d.atoms0, res_opt, &canon_gaps);

        let n = residues.len();
        let mut ss = vec![SecondaryStructure::Loop; n];
        let mut ca = vec![None; n];
        let mut atom_idx = vec![None; n];
        for q0 in 0..n {
            if let Some(a_idx) = proj.construct_to_atom.get(q0).copied().flatten()
                && let Some(atom) = p3d.atoms0.get(a_idx)
                && atom.ca.iter().all(|v| v.is_finite())
            {
                ca[q0] = Some(atom.ca);
                atom_idx[q0] = Some(a_idx);
                ss[q0] = dssp
                    .states
                    .get(a_idx)
                    .copied()
                    .unwrap_or(SecondaryStructure::Loop);
            }
        }
        Self {
            residues,
            canon_gaps,
            ss,
            ca,
            atom_idx,
        }
    }

    fn count_non_local_tertiary_contacts(
        &self,
        run_range_0b: std::ops::RangeInclusive<usize>,
        dom_range_0b: std::ops::RangeInclusive<usize>,
    ) -> usize {
        let mut contacts = 0usize;
        for q_run in run_range_0b {
            let (Some(ca_run), Some(a_run)) = (self.ca[q_run], self.atom_idx[q_run]) else {
                continue;
            };
            for q_dom in dom_range_0b.clone() {
                if q_run.abs_diff(q_dom) < TERTIARY_MIN_SEQ_SEP {
                    continue;
                }
                let (Some(ca_dom), Some(a_dom)) = (self.ca[q_dom], self.atom_idx[q_dom]) else {
                    continue;
                };
                if polymer_sep_slice(&self.canon_gaps, a_run, a_dom) < TERTIARY_MIN_SEQ_SEP {
                    continue;
                }
                if dist_sq(ca_run, ca_dom) <= TERTIARY_CONTACT_CUTOFF_SQ_A2 {
                    contacts += 1;
                }
            }
        }
        contacts
    }

    fn classify_gap_run(
        &self,
        run_0b: (usize, usize),
        dom_a_0b: (usize, usize),
        dom_b_0b: (usize, usize),
    ) -> GapRunDomainOwner {
        let (r_s, r_e) = run_0b;
        let (a_s, a_e) = dom_a_0b;
        let (b_s, b_e) = dom_b_0b;
        // INV-1B-3: explicit full-gap bridging exclusion preserves N<->C symmetry.
        if r_s == a_e + 1 && r_e + 1 == b_s {
            return GapRunDomainOwner::Unassigned;
        }
        // Strictly require non-local tertiary 3D packing (`|i - j| >= 8`, `d <= 8.0 Å`) against
        // Domain A vs. Domain B so un-packed synthetic rods and solvent-exposed rigid helical
        // linkers (`EAAAK`) remain `Unassigned` with exact N<->C symmetry.
        let contacts_a = self.count_non_local_tertiary_contacts(r_s..=r_e, a_s..=a_e);
        let contacts_b = self.count_non_local_tertiary_contacts(r_s..=r_e, b_s..=b_e);
        if contacts_a >= 2 && contacts_a > contacts_b {
            GapRunDomainOwner::DomainA
        } else if contacts_b >= 2 && contacts_b > contacts_a {
            GapRunDomainOwner::DomainB
        } else {
            GapRunDomainOwner::Unassigned
        }
    }

    fn tighten_domain_pair_bounds(
        &self,
        dom_a: ConstructSpan1,
        dom_b: ConstructSpan1,
    ) -> (u16, u16) {
        let a_s1 = dom_a.start_1based();
        let a_e1 = dom_a.end_1based();
        let b_s1 = dom_b.start_1based();
        let b_e1 = dom_b.end_1based();
        let n = self.residues.len();
        if a_e1 >= b_s1 || usize::from(b_e1) > n {
            return (a_e1, b_s1);
        }
        let raw_gap = usize::from(b_s1 - a_e1).saturating_sub(1);
        if raw_gap == 0 || raw_gap > MAX_3D_GAP_TIGHTEN_AA {
            return (a_e1, b_s1);
        }

        let dom_a_0b = (usize::from(a_s1 - 1), usize::from(a_e1 - 1));
        let dom_b_0b = (usize::from(b_s1 - 1), usize::from(b_e1 - 1));
        let gap_s0 = usize::from(a_e1);
        let gap_e0_excl = usize::from(b_s1 - 1);

        let mut runs: Vec<(usize, usize, GapRunDomainOwner)> = Vec::new();
        let mut cursor = gap_s0;
        while cursor < gap_e0_excl {
            if !is_dssp_structured(self.ss[cursor]) {
                cursor += 1;
                continue;
            }
            let r_s = cursor;
            while cursor < gap_e0_excl && is_dssp_structured(self.ss[cursor]) {
                cursor += 1;
            }
            let r_e = cursor - 1;
            let owner = self.classify_gap_run((r_s, r_e), dom_a_0b, dom_b_0b);
            runs.push((r_s, r_e, owner));
        }

        // N<->C-symmetric non-crossing sweeps (`INV-1B-3`).
        let first_b_idx = runs
            .iter()
            .position(|&(_, _, o)| o == GapRunDomainOwner::DomainB)
            .unwrap_or(runs.len());
        let last_a_idx = runs
            .iter()
            .rposition(|&(_, _, o)| o == GapRunDomainOwner::DomainA);

        let tight_a_end = runs[..first_b_idx]
            .iter()
            .filter(|&&(_, _, o)| o == GapRunDomainOwner::DomainA)
            .map(|&(_, r_e, _)| u16::try_from(r_e + 1).unwrap_or(a_e1))
            .max()
            .unwrap_or(a_e1);

        let suffix_start = last_a_idx.map_or(0, |idx| idx + 1);
        let tight_b_start = runs[suffix_start..]
            .iter()
            .filter(|&&(_, _, o)| o == GapRunDomainOwner::DomainB)
            .map(|&(r_s, _, _)| u16::try_from(r_s + 1).unwrap_or(b_s1))
            .min()
            .unwrap_or(b_s1);

        if tight_a_end < tight_b_start {
            (tight_a_end, tight_b_start)
        } else {
            (a_e1, b_s1)
        }
    }

    fn tighten_domain_spans(&self, spans: &[ConstructSpan1]) -> Vec<ConstructSpan1> {
        if spans.len() < 2 {
            return spans.to_vec();
        }
        let mut raw: Vec<[u16; 2]> = spans
            .iter()
            .map(|s| [s.start_1based(), s.end_1based()])
            .collect();
        for idx in 0..(spans.len() - 1) {
            let (tight_a_end, tight_b_start) =
                self.tighten_domain_pair_bounds(spans[idx], spans[idx + 1]);
            raw[idx][1] = tight_a_end;
            raw[idx + 1][0] = tight_b_start;
        }
        raw.into_iter()
            .filter_map(|[s, e]| ConstructSpan1::from_raw_1based(s, e))
            .collect()
    }

    fn has_3d_delta_loop_deletion(
        &self,
        anchor_a0: usize,
        anchor_b0: usize,
        gap_len: usize,
    ) -> bool {
        let (Some(atom_a), Some(atom_b)) = (
            self.atom_idx.get(anchor_a0).copied().flatten(),
            self.atom_idx.get(anchor_b0).copied().flatten(),
        ) else {
            return false;
        };
        if atom_b <= atom_a {
            return false;
        }
        let template_polymer_gap =
            polymer_sep_slice(&self.canon_gaps, atom_a, atom_b).saturating_sub(1);
        template_polymer_gap >= gap_len.saturating_add(3)
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Tightened synthetic linker length is bounded by 15 aa, exact in f32 mantissa"
)]
fn build_tightened_synthetic_linker_entry(
    backbone: &ProjectedDsspBackbone<'_>,
    gap_span: ConstructSpan1,
    anchor_a0: usize,
    anchor_b0: usize,
    intent: ConstructCompartmentIntent,
) -> InterDomainLinkerAuditDto {
    let gap_s0 = usize::from(gap_span.start_1based() - 1);
    let gap_e0 = usize::from(gap_span.end_1based());
    let slice = &backbone.residues[gap_s0..gap_e0];
    let sequence: String = slice.iter().map(|r| r.to_char()).collect();
    let comp = AaComposition::from_residues(slice);
    let linker_class = if slice.len() >= 8 && comp.gravy() > 0.50 {
        "hydrophobic_collapse_risk".to_owned()
    } else {
        "flexible_gs".to_owned()
    };
    let raw_dist_a = backbone
        .ca
        .get(anchor_a0)
        .copied()
        .flatten()
        .zip(backbone.ca.get(anchor_b0).copied().flatten())
        .and_then(|(ca_a, ca_b)| {
            let d = dist_sq(ca_a, ca_b).sqrt();
            d.is_finite().then_some(d)
        });
    let max_extended_contour = MAX_EXTENDED_CONTOUR_A_PER_AA * (slice.len() as f32);
    let is_geometrically_strained = raw_dist_a.is_some_and(|d| d >= max_extended_contour);
    let end_to_end_distance_a = raw_dist_a.map(|d| (d * 100.0).round() / 100.0);
    let protease_liability = detect_secreted_furin_liability(slice, intent);
    InterDomainLinkerAuditDto {
        span: gap_span,
        sequence,
        linker_class,
        protease_liability,
        end_to_end_distance_a,
        is_geometrically_strained,
    }
}

/// Evaluates inter-domain linkers with optional 3D-DSSP domain boundary tightening, short
/// synthetic GS (`2..=12 aa`) classification, and `PolymerGapRun`-aware 3D `Δloop` (`2..=15 aa`)
/// tautness auditing while reconciling cleanly with `pvault-core` (`INV-1B-3`,
/// `INV-AUDIT-COMMERCIAL-SUITE`).
pub(crate) fn evaluate_3d_anchored_inter_domain_linkers(
    residues: &[Residue],
    projected_spans: &[ConstructSpan1],
    p3d_and_proj: Option<(&PrecomputedCluster3d, &AtomConstructProjection)>,
    intent: ConstructCompartmentIntent,
) -> Vec<InterDomainLinkerAuditDto> {
    let backbone = p3d_and_proj
        .filter(|_| projected_spans.len() >= 2)
        .map(|(p3d, proj)| ProjectedDsspBackbone::build(p3d, proj, residues));
    let tightened_spans = backbone.as_ref().map_or_else(
        || projected_spans.to_vec(),
        |b| b.tighten_domain_spans(projected_spans),
    );
    let fallback_ca: Option<Vec<Option<[f32; 3]>>> = if backbone.is_none() {
        p3d_and_proj.map(|(p3d, proj)| {
            (0..residues.len())
                .map(|q_idx| {
                    proj.construct_to_atom
                        .get(q_idx)
                        .copied()
                        .flatten()
                        .and_then(|a_idx| p3d.atoms0.get(a_idx))
                        .map(|a| a.ca)
                })
                .collect()
        })
    } else {
        None
    };
    let ca_slice = backbone
        .as_ref()
        .map(|b| b.ca.as_slice())
        .or(fallback_ca.as_deref());
    let domain_slice: &[ConstructSpan1] = if tightened_spans.len() >= 2 {
        &tightened_spans
    } else {
        &[]
    };
    let mut linkers =
        audit_inter_domain_linkers_with_optional_ca(residues, domain_slice, ca_slice, intent);

    let Some(ref b) = backbone else {
        return linkers;
    };
    let mut inserted = false;
    for pair in tightened_spans.windows(2) {
        let a_end_1 = pair[0].end_1based();
        let b_start_1 = pair[1].start_1based();
        if b_start_1 <= a_end_1.saturating_add(1) {
            continue;
        }
        let gap_start_1 = a_end_1.saturating_add(1);
        let gap_end_1 = b_start_1.saturating_sub(1);
        let Some(gap_span) = ConstructSpan1::from_raw_1based(gap_start_1, gap_end_1) else {
            continue;
        };
        let gap_s0 = usize::from(gap_start_1 - 1);
        let gap_e0 = usize::from(gap_end_1);
        if gap_e0 > residues.len() {
            continue;
        }
        let gap_slice = &residues[gap_s0..gap_e0];
        let anchor_a0 = usize::from(a_end_1 - 1);
        let anchor_b0 = usize::from(b_start_1 - 1);
        let qualifies = is_short_synthetic_gs_linker(gap_slice)
            || ((2..=15).contains(&gap_slice.len())
                && contains_gs_digram(gap_slice)
                && b.has_3d_delta_loop_deletion(anchor_a0, anchor_b0, gap_slice.len()));
        if !qualifies {
            continue;
        }
        let upgraded =
            build_tightened_synthetic_linker_entry(b, gap_span, anchor_a0, anchor_b0, intent);
        if let Some(existing) = linkers.iter_mut().find(|l| l.span == gap_span) {
            let is_upgradeable_natural = existing.linker_class == "natural_interdomain"
                || (existing.linker_class == "hydrophobic_collapse_risk"
                    && !contains_core_synthetic_linker_motif(gap_slice));
            if is_upgradeable_natural {
                *existing = upgraded;
            }
        } else if !linkers.iter().any(|l| l.span.overlaps(gap_span)) {
            linkers.push(upgraded);
            inserted = true;
        }
    }
    if inserted {
        linkers.sort_unstable_by_key(|l| l.span);
    }
    linkers
}

#[derive(Copy, Clone)]
struct DomainProjectionSpec<'a> {
    construct_residues: &'a [Residue],
    primary_sids: (Option<SeqId>, Option<SeqId>),
    active_stem: Option<&'a str>,
    candidate_stems: &'a [String],
    spine: &'a PrecomputedChainSpine,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(super) fn is_header_sid_homologous_to_construct(
        self,
        sid: SeqId,
        construct_residues: &[Residue],
        matched_sid: Option<SeqId>,
    ) -> bool {
        if Some(sid) == matched_sid {
            return true;
        }
        if construct_residues.is_empty() {
            return false;
        }
        let Ok(cand_seq) = self.reader().decode_sequence(sid) else {
            return false;
        };
        if cand_seq.is_empty() {
            return false;
        }
        let proj = FrameProjection::<Member, Construct>::build(&cand_seq, construct_residues);
        let mut mapped = 0usize;
        let mut conserved = 0usize;
        for (m_idx, &m_res) in cand_seq.iter().enumerate() {
            if let Some(m0) = MemberPos0::try_from_usize(m_idx)
                && let Some(c0) = proj.project_0based(m0)
                && let Some(&c_res) = construct_residues.get(c0.as_usize())
            {
                mapped += 1;
                if m_res == c_res || BLOSUM62_SCORES[m_res.as_usize()][c_res.as_usize()] > 0 {
                    conserved += 1;
                }
            }
        }
        let min_len = cand_seq.len().min(construct_residues.len());
        mapped >= 20.min(min_len)
            && mapped * 5 >= min_len * 2
            && conserved * 2 >= mapped
            && conserved * 3 >= min_len
    }

    fn resolve_preferred_exact_chain_sid(
        self,
        chain: &ParsedFastaChain,
        seeded_unique_member_sid: Option<SeqId>,
        exact_member_sid: Option<SeqId>,
        matched_sid: Option<SeqId>,
    ) -> Option<SeqId> {
        let umask = self.universe_mask();
        let in_mask = |sid: SeqId| umask.is_none_or(|u| u.contains(sid.get()));
        if let Some(sid) = seeded_unique_member_sid.filter(|&sid| in_mask(sid)) {
            return Some(sid);
        }
        if let Some(sid) = exact_member_sid.filter(|&sid| in_mask(sid)) {
            return Some(sid);
        }
        let verify = |sid: SeqId| {
            in_mask(sid)
                && self.is_header_sid_homologous_to_construct(sid, &chain.residues, matched_sid)
        };
        lookup_header_accession_seq_id(self.reader().metadata(), &chain.header)
            .filter(|&sid| verify(sid))
            .or_else(|| {
                extract_canonical_query_accession(&chain.header)
                    .and_then(|ac| {
                        resolve_unmasked_protein_seed_seq_id_fast(self.reader().as_ref(), ac)
                    })
                    .filter(|&sid| verify(sid))
            })
    }

    fn collect_high_id_cluster_sibling_stems(
        self,
        cluster_id: ClusterId,
        exclude_sid: Option<SeqId>,
    ) -> Vec<String> {
        const SIBLING_SCAN_CAP: usize = 256;
        const MAX_SIBLING_UNIPROT_STEMS: usize = 8;
        const TIER1_MIN_BEFORE_BACKFILL: usize = 4;

        let view = self.reader().index_view();
        let meta = self.reader().metadata();
        let range = view.cluster_seq_id_range(cluster_id);
        let first_raw_sid = range.start;
        let mut tier1: Vec<(String, String)> = Vec::with_capacity(MAX_SIBLING_UNIPROT_STEMS);
        let mut tier2: Vec<(String, String)> = Vec::with_capacity(MAX_SIBLING_UNIPROT_STEMS);
        for raw_sid in range.take(SIBLING_SCAN_CAP) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if Some(sid) == exclude_sid {
                continue;
            }
            let Some(entry) = view.seq_entry(sid) else {
                continue;
            };
            let (pct_id, cov) = if raw_sid == first_raw_sid {
                (100u8, 100u8)
            } else {
                (entry.pct_id_to_centroid, entry.cov_to_centroid)
            };
            if cov < 80 || pct_id < 50 {
                continue;
            }
            let is_tier1 = pct_id >= 80;
            if !is_tier1 && tier2.len() >= MAX_SIBLING_UNIPROT_STEMS {
                continue;
            }
            let Ok(acc) = meta.get_accession(sid) else {
                continue;
            };
            let Some(canon_stem) = extract_canonical_uniprot_stem(&acc) else {
                continue;
            };
            let seen = tier1
                .iter()
                .any(|(s, _)| s.eq_ignore_ascii_case(canon_stem))
                || tier2
                    .iter()
                    .any(|(s, _)| s.eq_ignore_ascii_case(canon_stem));
            if seen {
                continue;
            }
            if is_tier1 {
                tier1.push((canon_stem.to_owned(), acc));
                if tier1.len() >= MAX_SIBLING_UNIPROT_STEMS {
                    break;
                }
            } else {
                tier2.push((canon_stem.to_owned(), acc));
            }
        }
        let mut stems = Vec::with_capacity(MAX_SIBLING_UNIPROT_STEMS * 2);
        let mut selected = 0usize;
        for (canon, acc) in tier1 {
            push_unique_stem(&mut stems, &canon);
            push_expanded_query_stems(&mut stems, &acc);
            selected += 1;
        }
        if selected < TIER1_MIN_BEFORE_BACKFILL {
            for (canon, acc) in tier2 {
                if selected >= MAX_SIBLING_UNIPROT_STEMS {
                    break;
                }
                push_unique_stem(&mut stems, &canon);
                push_expanded_query_stems(&mut stems, &acc);
                selected += 1;
            }
        }
        stems
    }

    fn is_primary_centroid_uniparc(
        self,
        ctx: DomainEvalChainContext<'_>,
        matched_sid: Option<SeqId>,
    ) -> bool {
        if ctx.matched_accession.is_some_and(is_uniparc_accession) {
            return true;
        }
        let meta = self.reader().metadata();
        if matched_sid
            .and_then(|sid| meta.get_accession(sid).ok())
            .is_some_and(|acc| is_uniparc_accession(&acc))
        {
            return true;
        }
        ctx.cluster_hits
            .first()
            .and_then(|h| meta.get_accession(h.centroid_seq_id).ok())
            .is_some_and(|acc| is_uniparc_accession(&acc))
    }

    fn try_secondary_uniprot_centroids_pdom(
        self,
        residues: &[Residue],
        cluster_hits: &[TransitiveClusterHit],
        spine: &PrecomputedChainSpine,
    ) -> Vec<LabeledDomainSpan> {
        let meta = self.reader().metadata();
        for hit in cluster_hits.iter().skip(1).take(3) {
            if hit.cov_query < 80 {
                continue;
            }
            let Ok(acc) = meta.get_accession(hit.centroid_seq_id) else {
                continue;
            };
            let Some(canon) = extract_canonical_uniprot_stem(&acc) else {
                continue;
            };
            let mut hit_stems = Vec::with_capacity(4);
            push_unique_stem(&mut hit_stems, canon);
            push_expanded_query_stems(&mut hit_stems, &acc);
            self.expand_stem_bridges_into(&mut hit_stems, 0);
            let spans = self.resolve_and_project_pdom_domains(
                residues,
                (None, Some(hit.centroid_seq_id)),
                &hit_stems,
                spine,
            );
            if !spans.is_empty() {
                return spans;
            }
        }
        Vec::new()
    }

    fn resolve_pdom_with_sibling_fallback(
        self,
        residues: &[Residue],
        primary_sids: (Option<SeqId>, Option<SeqId>),
        candidate_stems: &[String],
        cluster_id: Option<ClusterId>,
        spine: &PrecomputedChainSpine,
    ) -> Vec<LabeledDomainSpan> {
        let found =
            self.resolve_and_project_pdom_domains(residues, primary_sids, candidate_stems, spine);
        if !found.is_empty() {
            return found;
        }
        let Some(cid) = cluster_id.or_else(|| {
            primary_sids
                .1
                .and_then(|sid| self.reader().index_view().cluster_id_for_seq(sid))
        }) else {
            return Vec::new();
        };
        let sib_stems = self.collect_high_id_cluster_sibling_stems(cid, primary_sids.1);
        if sib_stems.is_empty() {
            return Vec::new();
        }
        self.resolve_and_project_pdom_domains(residues, primary_sids, &sib_stems, spine)
    }

    /// Stage 1 (pre-crop / pre-cleavage): resolves pre-DOMAK `.pdom` Pfam domains across the
    /// primary match and (on multi-domain chimeras) across all `domain_cover` windows, rebasing
    /// window-local spans by `+ win_s0` (`INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`).
    pub(super) fn resolve_pre_domak_pdom_domains(
        self,
        chain: &ParsedFastaChain,
        ctx: DomainEvalChainContext<'_>,
        spine: &PrecomputedChainSpine,
        domain_cover: &[&TransitiveClusterHit],
    ) -> PreDomakPdomResult {
        let matched_sid = ctx.matched_seq_id.and_then(SeqId::new);
        let preferred_exact_sid = self.resolve_preferred_exact_chain_sid(
            chain,
            ctx.seeded_unique_member_sid,
            ctx.exact_member_sid,
            matched_sid,
        );
        let candidate_stems =
            self.collect_domain_lookup_stems(chain, ctx, preferred_exact_sid, spine);
        let primary_cid = ctx.cluster_hits.first().map(|h| h.cluster_id);
        let mut pdom_spans = self.resolve_pdom_with_sibling_fallback(
            &chain.residues,
            (preferred_exact_sid, matched_sid),
            &candidate_stems,
            primary_cid,
            spine,
        );
        if pdom_spans.is_empty() && self.is_primary_centroid_uniparc(ctx, matched_sid) {
            pdom_spans =
                self.try_secondary_uniprot_centroids_pdom(&chain.residues, ctx.cluster_hits, spine);
        }

        if domain_cover.len() > 1 {
            let windows =
                super::chain_eval::compute_domain_cover_windows(domain_cover, chain.residues.len());
            for (&hit, &(win_s0, win_e0)) in domain_cover.iter().zip(&windows) {
                if win_e0 <= win_s0 {
                    continue;
                }
                let win_s1 = u16::try_from(win_s0.saturating_add(1)).unwrap_or(u16::MAX);
                let win_e1 = u16::try_from(win_e0).unwrap_or(u16::MAX);
                if pdom_spans
                    .iter()
                    .any(|d| d.span[0] <= win_e1 && d.span[1] >= win_s1)
                {
                    continue;
                }
                let mut win_stems = Vec::new();
                if let Ok(acc) = self.reader().metadata().get_accession(hit.centroid_seq_id) {
                    push_expanded_query_stems(&mut win_stems, &acc);
                }
                self.expand_stem_bridges_into(&mut win_stems, 0);
                let win_spans = self.resolve_pdom_with_sibling_fallback(
                    &chain.residues[win_s0..win_e0],
                    (None, Some(hit.centroid_seq_id)),
                    &win_stems,
                    Some(hit.cluster_id),
                    spine,
                );
                let off_u16 = u16::try_from(win_s0).unwrap_or(u16::MAX);
                for mut sp in win_spans {
                    sp.span[0] = sp.span[0].saturating_add(off_u16);
                    sp.span[1] = sp.span[1].saturating_add(off_u16);
                    pdom_spans.push(sp);
                }
            }
            pdom_spans =
                normalize_non_overlapping_labeled_domains(pdom_spans, chain.residues.len());
        }

        let ann = extract_pre_domak_pdom_annotations(&pdom_spans);
        PreDomakPdomResult {
            spans: pdom_spans,
            sea_spans: ann.sea_spans,
            cofactors: ann.cofactors,
            has_outer_membrane_beta_barrel: ann.has_outer_membrane_beta_barrel,
            has_ig_domain: ann.has_ig_domain,
            has_cytochrome_c_domain: ann.has_cytochrome_c_domain,
        }
    }

    /// Stage 2 (post-cleavage): runs DOMAK 3D segmentation when `.pdom` has `< 2` domains,
    /// normalizes domain DTOs, evaluates inter-domain linkers bounded by `target_core_bounds`,
    /// and computes template point mutations.
    pub(super) fn finalize_chain_domains_and_linkers(
        self,
        chain: &ParsedFastaChain,
        ctx: DomainEvalChainContext<'_>,
        spine: &PrecomputedChainSpine,
        pre_domak: PreDomakPdomResult,
        target_core_bounds: Option<pvault_core::types::ConstructSpan1>,
    ) -> ChainDomainsAndLinkers {
        let PreDomakPdomResult {
            spans: pdom_spans,
            sea_spans: pdom_sea_spans,
            cofactors: pdom_cofactors,
            has_outer_membrane_beta_barrel: pdom_has_outer_membrane_beta_barrel,
            has_ig_domain: pdom_has_ig_domain,
            has_cytochrome_c_domain: pdom_has_cytochrome_c_domain,
        } = pre_domak;
        let mut domain_source = (!pdom_spans.is_empty()).then_some(ConstructDomainSource::PfamPdom);
        let mut raw_labeled = pdom_spans;

        if raw_labeled.len() < 2
            && let (Some(p3d), Some(proj)) = (
                spine.pre_resolved_3d.as_deref(),
                spine.core.projection.as_ref(),
            )
        {
            let domak_spans = segment_construct_domains_domak_3d(p3d, proj, chain.residues.len());
            if domak_spans.len() >= 2 {
                domain_source = Some(ConstructDomainSource::Domak3d);
                raw_labeled = domak_spans
                    .into_iter()
                    .map(|span| LabeledDomainSpan {
                        span,
                        family_name: None,
                    })
                    .collect();
            }
        }

        let normalized =
            normalize_non_overlapping_labeled_domains(raw_labeled, chain.residues.len());
        let domains = build_domain_span_dtos(&normalized, domain_source);
        let projected_spans: Vec<pvault_core::types::ConstructSpan1> = normalized
            .iter()
            .filter_map(|d| {
                pvault_core::types::ConstructSpan1::from_raw_1based(d.span[0], d.span[1])
            })
            .collect();

        let p3d_and_proj = spine
            .pre_resolved_3d
            .as_deref()
            .zip(spine.core.projection.as_ref());
        let mut linkers = evaluate_3d_anchored_inter_domain_linkers(
            &chain.residues,
            &projected_spans,
            p3d_and_proj,
            ctx.intent,
        );
        if let Some(core) = target_core_bounds {
            linkers.retain(|lnk| {
                lnk.span.start_1based() >= core.start_1based()
                    && lnk.span.end_1based() <= core.end_1based()
            });
        }
        let template_mutations =
            self.evaluate_chain_template_mutations(&chain.residues, ctx.matched_seq_id);
        ChainDomainsAndLinkers {
            domains,
            pdom_sea_spans,
            pdom_cofactors,
            pdom_has_outer_membrane_beta_barrel,
            pdom_has_ig_domain,
            pdom_has_cytochrome_c_domain,
            template_mutations,
            inter_domain_linkers: linkers,
        }
    }

    /// Computes exact point substitutions relative to `matched_seq_id` under `INV-SCHEMATIC-3`:
    /// identity >= 90%, <= 8 substitutions, and zero internal indels in the aligned core.
    pub(super) fn evaluate_chain_template_mutations(
        self,
        construct_residues: &[Residue],
        matched_seq_id: Option<u32>,
    ) -> Vec<ConstructTemplateMutationDto> {
        let Some(sid) = matched_seq_id.and_then(SeqId::new) else {
            return Vec::new();
        };
        if construct_residues.is_empty() || construct_residues.len() > usize::from(u16::MAX) {
            return Vec::new();
        }
        let mut cluster_cache = None;
        let mut ref_seq = Vec::new();
        if self
            .reader()
            .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut ref_seq)
            .is_err()
            || ref_seq.is_empty()
        {
            return Vec::new();
        }
        let proj = FrameProjection::<Member, Construct>::build(&ref_seq, construct_residues);
        let Some((first_q, first_r)) = (0..construct_residues.len()).find_map(|q| {
            proj.project_back_raw_0based(q)
                .map(|r| (q, usize::from(r.get())))
        }) else {
            return Vec::new();
        };
        let Some((last_q, last_r)) = (0..construct_residues.len()).rev().find_map(|q| {
            proj.project_back_raw_0based(q)
                .map(|r| (q, usize::from(r.get())))
        }) else {
            return Vec::new();
        };
        let aligned_len = last_q.saturating_sub(first_q).saturating_add(1);
        if aligned_len == 0 || last_r.saturating_sub(first_r).saturating_add(1) != aligned_len {
            return Vec::new();
        }

        let mut matches = 0usize;
        let mut mutations = Vec::new();
        for (offset, q_idx) in (first_q..=last_q).enumerate() {
            let expected_r = first_r + offset;
            let Some(mapped_r) = proj.project_back_raw_0based(q_idx) else {
                return Vec::new();
            };
            if usize::from(mapped_r.get()) != expected_r {
                return Vec::new();
            }
            let r_res = ref_seq[expected_r];
            let q_res = construct_residues[q_idx];
            if r_res == q_res {
                matches += 1;
            } else {
                let ref_ch = char::from(r_res.to_ascii_upper());
                let alt_ch = char::from(q_res.to_ascii_upper());
                let Some(pos_1based) = pvault_core::types::ConstructPos1::try_from_usize(q_idx + 1)
                else {
                    return Vec::new();
                };
                mutations.push(ConstructTemplateMutationDto {
                    pos_1based,
                    ref_residue: ref_ch,
                    alt_residue: alt_ch,
                    hgvs_short: format!("{ref_ch}{pos_1based}{alt_ch}"),
                });
                if mutations.len() > MAX_TEMPLATE_SUBSTITUTIONS {
                    return Vec::new();
                }
            }
        }
        if matches.saturating_mul(100) < aligned_len.saturating_mul(MIN_TEMPLATE_IDENTITY_PCT) {
            return Vec::new();
        }
        mutations
    }

    fn collect_domain_lookup_stems(
        self,
        chain: &ParsedFastaChain,
        ctx: DomainEvalChainContext<'_>,
        preferred_exact_sid: Option<SeqId>,
        spine: &PrecomputedChainSpine,
    ) -> Vec<String> {
        let mut stems = Vec::with_capacity(8);
        let preferred_hdr_acc =
            preferred_exact_sid.and_then(|sid| self.reader().metadata().get_accession(sid).ok());
        let matched_hdr_acc = ctx
            .matched_seq_id
            .and_then(SeqId::new)
            .and_then(|sid| self.reader().metadata().get_accession(sid).ok());
        let non_exp_3d = spine.pre_resolved_3d.as_ref().filter(|p| {
            !p.resolved_3d
                .structure_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental)
        });
        let p3d_prim_acc = non_exp_3d.and_then(|p| p.resolved_3d.primary_accession.as_deref());
        let p3d_sec_acc = non_exp_3d.and_then(|p| p.resolved_3d.secondary_accession.as_deref());
        let raw_hdr_ac = extract_canonical_query_accession(&chain.header);
        let raw_hdr_tok = chain.header.split_whitespace().next();

        for raw in [
            preferred_hdr_acc.as_deref(),
            preferred_exact_sid.and(raw_hdr_ac),
            preferred_exact_sid.and(raw_hdr_tok),
            ctx.matched_accession,
            matched_hdr_acc.as_deref(),
            p3d_prim_acc,
            p3d_sec_acc,
        ]
        .into_iter()
        .flatten()
        {
            push_expanded_query_stems(&mut stems, raw);
        }
        self.expand_stem_bridges_into(&mut stems, 0);

        if preferred_exact_sid.is_none() {
            let tail_start = stems.len();
            for raw in [raw_hdr_ac, raw_hdr_tok].into_iter().flatten() {
                push_expanded_query_stems(&mut stems, raw);
            }
            if stems.len() > tail_start {
                self.expand_stem_bridges_into(&mut stems, tail_start);
            }
        }
        stems
    }

    fn expand_stem_bridges_into(self, stems: &mut Vec<String>, start_idx: usize) {
        let seed_snapshot: Vec<String> = stems[start_idx..].to_vec();
        let ref_table = global_uniprot_reference();
        for seed in &seed_snapshot {
            if let Some(ref rt) = ref_table
                && let Some(rec) = rt.lookup_member(seed, "")
            {
                push_expanded_query_stems(stems, rec.primary_acc.as_str());
                push_expanded_query_stems(stems, rec.entry_name.as_str());
            }
            if let Some(p3d) = self.structure_vault() {
                let p3d_view = p3d.index_view();
                let soa = p3d_view.soa_3d();
                for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(seed)) {
                    if soa
                        .source(cid.get() as usize)
                        .is_some_and(pvault_core::types::StructureSource::is_experimental)
                    {
                        continue;
                    }
                    if let Some(sec) = p3d.secondary_accession(cid) {
                        push_expanded_query_stems(stems, sec);
                    }
                    if let Some(sid) = SeqId::new(cid.get())
                        && let Ok(prim) = p3d.metadata().get_accession(sid)
                    {
                        push_expanded_query_stems(stems, &prim);
                    }
                }
            }
        }
        let bridged_snapshot: Vec<String> = stems[start_idx..].to_vec();
        for seed in &bridged_snapshot {
            for (_, full_acc) in self
                .reader()
                .metadata()
                .lookup_accession_stem_fast(seed, NonZeroU32::MIN)
            {
                push_expanded_query_stems(stems, &full_acc);
            }
        }
    }

    fn resolve_and_project_pdom_domains(
        self,
        construct_residues: &[Residue],
        primary_sids: (Option<SeqId>, Option<SeqId>),
        candidate_stems: &[String],
        spine: &PrecomputedChainSpine,
    ) -> Vec<LabeledDomainSpan> {
        let (preferred_exact_sid, matched_sid) = primary_sids;
        let primary_mask = self.universe_mask();
        let mut single_fallback: Option<Vec<LabeledDomainSpan>> = None;
        let mut seen_sets: Vec<(DomainRecordSource, Option<SeqId>, usize)> = Vec::new();
        let mut eval_records = |records: Vec<ResolvedDomainRecord>,
                                active_stem: Option<&str>|
         -> Option<Vec<LabeledDomainSpan>> {
            if records.is_empty() {
                return None;
            }
            let key = (records[0].source, records[0].seq_id, records.len());
            if seen_sets.contains(&key) {
                return None;
            }
            seen_sets.push(key);
            let projected = self.project_domain_records_onto_construct(
                &records,
                DomainProjectionSpec {
                    construct_residues,
                    primary_sids,
                    active_stem,
                    candidate_stems,
                    spine,
                },
            );
            if projected.len() >= 2 {
                return Some(projected);
            }
            if !projected.is_empty() && single_fallback.is_none() {
                single_fallback = Some(projected);
            }
            None
        };

        for sid in [
            preferred_exact_sid,
            matched_sid.filter(|&s| Some(s) != preferred_exact_sid),
        ]
        .into_iter()
        .flatten()
        {
            let found = resolve_domain_records_for_seq_id_in_reader(
                self.reader().as_ref(),
                DomainRecordSource::PrimaryVault,
                primary_mask,
                sid,
            );
            if let Some(done) = eval_records(found, None) {
                return done;
            }
        }
        for stem in candidate_stems {
            let found = resolve_domain_records_in_reader(
                self.reader().as_ref(),
                DomainRecordSource::PrimaryVault,
                primary_mask,
                stem,
            );
            if let Some(done) = eval_records(found, Some(stem)) {
                return done;
            }
        }
        for (idx, dv) in self.domain_vaults().iter().enumerate() {
            for stem in candidate_stems {
                let found = resolve_domain_records_in_reader(
                    dv.as_ref(),
                    DomainRecordSource::DomainVault(idx),
                    None,
                    stem,
                );
                if let Some(done) = eval_records(found, Some(stem)) {
                    return done;
                }
            }
        }
        single_fallback.unwrap_or_default()
    }

    fn parent_matches_domain_records(
        self,
        parent_seq: &[Residue],
        ordered: &[ResolvedDomainRecord],
    ) -> bool {
        let mut checked = 0usize;
        let mut matched = 0usize;
        for rec in ordered {
            let [cs, ce] = rec.canon_span_1based;
            let Some(sid) = rec.seq_id else {
                continue;
            };
            if cs == 0 || ce < cs || usize::from(ce) > parent_seq.len() {
                continue;
            }
            let target_reader: &VaultReader<S> = match rec.source {
                DomainRecordSource::PrimaryVault => self.reader().as_ref(),
                DomainRecordSource::DomainVault(idx) => {
                    let Some(dv) = self.domain_vaults().get(idx) else {
                        continue;
                    };
                    dv.as_ref()
                }
            };
            let Ok(brick_seq) = target_reader.decode_sequence(sid) else {
                continue;
            };
            checked += 1;
            let parent_slice = &parent_seq[usize::from(cs - 1)..usize::from(ce)];
            if brick_slice_is_conserved(parent_slice, &brick_seq) {
                matched += 1;
            }
        }
        checked == 0 || matched > 0
    }

    fn decode_full_length_parent_in_primary_vault(
        self,
        sid: SeqId,
        max_canon_end: usize,
    ) -> Option<Vec<Residue>> {
        if self
            .reader()
            .domain_sidecar()
            .and_then(|d| d.domain_bounds_for_seq(sid))
            .is_some()
        {
            return None;
        }
        if let Ok(acc) = self.reader().metadata().get_accession(sid)
            && pvault_storage::metadata::index::parse_accession_residue_span(&acc).is_some()
        {
            return None;
        }
        self.reader()
            .decode_sequence(sid)
            .ok()
            .filter(|seq| seq.len() >= max_canon_end)
    }

    fn resolve_canonical_parent_in_primary_vault(
        self,
        active_stem: Option<&str>,
        candidate_stems: &[String],
        max_canon_end: usize,
        ordered: &[ResolvedDomainRecord],
        skip_sids: (Option<SeqId>, Option<SeqId>),
    ) -> Option<Vec<Residue>> {
        for stem in active_stem
            .into_iter()
            .chain(candidate_stems.iter().map(String::as_str))
        {
            let Some(sid) = resolve_unmasked_protein_seed_seq_id_fast(self.reader().as_ref(), stem)
            else {
                continue;
            };
            if Some(sid) == skip_sids.0 || Some(sid) == skip_sids.1 {
                continue;
            }
            if let Some(seq) = self.decode_full_length_parent_in_primary_vault(sid, max_canon_end)
                && self.parent_matches_domain_records(&seq, ordered)
            {
                return Some(seq);
            }
        }
        None
    }

    fn project_domain_records_onto_construct(
        self,
        records: &[ResolvedDomainRecord],
        spec: DomainProjectionSpec<'_>,
    ) -> Vec<LabeledDomainSpan> {
        let mut ordered = records.to_vec();
        ordered.sort_unstable_by_key(|r| r.canon_span_1based);
        ordered.dedup_by_key(|r| r.canon_span_1based);

        let max_canon_end = ordered
            .iter()
            .map(|r| usize::from(r.canon_span_1based[1]))
            .max()
            .unwrap_or(0);
        let parent_spans = if max_canon_end > 0 {
            self.try_project_parent_domain_tiers(&ordered, spec, max_canon_end)
        } else {
            Vec::new()
        };
        if parent_spans.len() >= 2 {
            return parent_spans;
        }

        // Fallback Tier 5: reader-scoped per-brick decoding onto construct tail
        let member_spans =
            self.project_member_bricks_onto_construct(&ordered, spec.construct_residues);
        if member_spans.len() >= 2 || parent_spans.is_empty() {
            member_spans
        } else {
            parent_spans
        }
    }

    fn try_project_parent_domain_tiers(
        self,
        ordered: &[ResolvedDomainRecord],
        spec: DomainProjectionSpec<'_>,
        max_canon_end: usize,
    ) -> Vec<LabeledDomainSpan> {
        let (preferred_exact_sid, matched_sid) = spec.primary_sids;
        let mut single_best: Option<Vec<LabeledDomainSpan>> = None;
        let mut record_or_done = |spans: Vec<LabeledDomainSpan>| -> Option<Vec<LabeledDomainSpan>> {
            if spans.len() >= 2 {
                return Some(spans);
            }
            if !spans.is_empty() && single_best.is_none() {
                single_best = Some(spans);
            }
            None
        };

        // Tier 1: exact chain header / seeded unique member ahead of cluster centroid matched_seq_id
        for cand_sid in [
            preferred_exact_sid,
            matched_sid.filter(|&sid| Some(sid) != preferred_exact_sid),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(parent_seq) =
                self.decode_full_length_parent_in_primary_vault(cand_sid, max_canon_end)
                && self.parent_matches_domain_records(&parent_seq, ordered)
                && let Some(done) = record_or_done(project_canonical_domains_with_parent(
                    &parent_seq,
                    spec.construct_residues,
                    ordered,
                ))
            {
                return done;
            }
        }
        // Tier 2: exact canonical-accession lookup in primary vault (active_stem first)
        if let Some(parent_seq) = self.resolve_canonical_parent_in_primary_vault(
            spec.active_stem,
            spec.candidate_stems,
            max_canon_end,
            ordered,
            spec.primary_sids,
        ) && let Some(done) = record_or_done(project_canonical_domains_with_parent(
            &parent_seq,
            spec.construct_residues,
            ordered,
        )) {
            return done;
        }
        // Tier 3: pre-resolved 3D template with canonical origin == 0
        if let Some(p3d) = spec.spine.pre_resolved_3d.as_ref()
            && p3d.resolved_3d.span.is_none_or(|s| s.start().get() == 0)
            && p3d.active_3d_residues().len() >= max_canon_end
            && self.parent_matches_domain_records(p3d.active_3d_residues(), ordered)
            && let Some(done) = record_or_done(project_canonical_domains_with_parent(
                p3d.active_3d_residues(),
                spec.construct_residues,
                ordered,
            ))
        {
            return done;
        }
        // Tier 4: multi-tile <AC> + <AC>-F2..FN stitched reference from P3dPackedResidueTable
        if let Some(p3d) = self.structure_vault() {
            for stem in spec
                .active_stem
                .into_iter()
                .chain(spec.candidate_stems.iter().map(String::as_str))
            {
                if let Some(stitched) = p3d.stitch_canonical_reference_residues(stem)
                    && stitched.len() >= max_canon_end
                    && self.parent_matches_domain_records(&stitched, ordered)
                    && let Some(done) = record_or_done(project_canonical_domains_with_parent(
                        &stitched,
                        spec.construct_residues,
                        ordered,
                    ))
                {
                    return done;
                }
            }
        }
        single_best.unwrap_or_default()
    }

    fn project_member_bricks_onto_construct(
        self,
        ordered: &[ResolvedDomainRecord],
        construct_residues: &[Residue],
    ) -> Vec<LabeledDomainSpan> {
        let mut member_spans: Vec<LabeledDomainSpan> = Vec::with_capacity(ordered.len());
        let mut search_offset = 0usize;
        for rec in ordered {
            if search_offset >= construct_residues.len() {
                break;
            }
            let Some(sid) = rec.seq_id else {
                continue;
            };
            let target_reader: &VaultReader<S> = match rec.source {
                DomainRecordSource::PrimaryVault => self.reader().as_ref(),
                DomainRecordSource::DomainVault(idx) => {
                    let Some(dv) = self.domain_vaults().get(idx) else {
                        continue;
                    };
                    dv.as_ref()
                }
            };
            let Ok(member_seq) = target_reader.decode_sequence(sid) else {
                continue;
            };
            if let Some([s1, e1]) = project_member_domain_onto_construct_tail(
                &member_seq,
                &construct_residues[search_offset..],
                search_offset,
            ) {
                member_spans.push(LabeledDomainSpan {
                    span: [s1, e1],
                    family_name: rec.family_name.clone(),
                });
                search_offset = usize::from(e1);
            }
        }
        member_spans
    }

    pub(super) fn resolve_chain_vault_annotations(
        self,
        chain: &ParsedFastaChain,
        top_hit: Option<&TransitiveClusterHit>,
        forced_cid: Option<ClusterId>,
        seeded_unique_member_sid: Option<SeqId>,
        exact_member_sid: Option<SeqId>,
        cofactor_hints: &mut Vec<String>,
    ) -> ChainVaultAnnotations {
        let meta = self.reader().metadata();
        let mut matched_accession = None;
        let mut matched_seq_id = None;
        let mut cluster_id = None;
        let mut family_name = None;
        let mut compartment_hints = Vec::new();
        extract_chain_header_annotations(chain, &mut compartment_hints, cofactor_hints);

        if let Some(hit) = top_hit {
            let index_view = self.reader().index_view();
            let member_sid = seeded_unique_member_sid
                .filter(|&sid| index_view.cluster_id_for_seq(sid) == Some(hit.cluster_id))
                .or_else(|| {
                    exact_member_sid
                        .filter(|&sid| index_view.cluster_id_for_seq(sid) == Some(hit.cluster_id))
                })
                .or_else(|| {
                    lookup_header_accession_seq_id(meta, &chain.header)
                        .filter(|&sid| index_view.cluster_id_for_seq(sid) == Some(hit.cluster_id))
                })
                .unwrap_or(hit.centroid_seq_id);
            matched_seq_id = Some(member_sid.get());
            cluster_id = Some(hit.cluster_id.get());
            family_name = self
                .reader()
                .family_for_cluster(hit.cluster_id)
                .map(|(_, name)| name.into_owned());
            populate_member_vault_annotations(
                meta,
                member_sid,
                &mut matched_accession,
                &mut compartment_hints,
                cofactor_hints,
            );
            if compartment_hints.is_empty()
                && hit.pct_id_to_query >= 40
                && let Some((consensus, _agreement_pct, _annotated_count)) =
                    self.cluster_compartment_consensus(hit.cluster_id)
            {
                compartment_hints.push(consensus.as_hint_str().to_owned());
            }
        } else {
            if let Some(cid) = forced_cid {
                cluster_id = Some(cid.get());
                family_name = self
                    .reader()
                    .family_for_cluster(cid)
                    .map(|(_, name)| name.into_owned());
            }
            if let Some(sid) = seeded_unique_member_sid {
                matched_seq_id = Some(sid.get());
                populate_member_vault_annotations(
                    meta,
                    sid,
                    &mut matched_accession,
                    &mut compartment_hints,
                    cofactor_hints,
                );
            }
        }
        ChainVaultAnnotations {
            matched_accession,
            matched_seq_id,
            cluster_id,
            family_name,
            compartment_hints,
        }
    }

    fn prescan_cluster_backup_orthologs(
        self,
        cluster_id: ClusterId,
        q_mature_len: u32,
        paired_tax_ids: &[TaxId],
    ) -> Vec<BackupOrthologPrescanEntry> {
        const MAX_SIGNAL_PEPTIDE_HEADROOM_AA: u64 = 48;
        let view = self.reader().index_view();
        let meta = self.reader().metadata();
        let range = view.cluster_seq_id_range(cluster_id);
        if range.is_empty() || q_mature_len == 0 {
            return Vec::new();
        }
        let q_mat_u64 = u64::from(q_mature_len);
        let min_raw_x100 = q_mat_u64 * 85;
        let max_raw_x100 = q_mat_u64 * 115 + MAX_SIGNAL_PEPTIDE_HEADROOM_AA * 100;
        let first_raw_sid = range.start;
        let mut prescan = Vec::with_capacity(96);
        for raw_sid in range.take(96) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if is_excluded_ortholog_taxonomy(meta, sid) {
                continue;
            }
            let termini = self.reader().seq_termini_at(sid);
            if !termini.is_both_intact() {
                continue;
            }
            let Some(entry) = view.seq_entry(sid) else {
                continue;
            };
            let cand_len_x100 = u64::from(entry.seq_len) * 100;
            if cand_len_x100 < min_raw_x100 || cand_len_x100 > max_raw_x100 {
                continue;
            }
            let (pct_id_to_centroid, cov_to_centroid) = if raw_sid == first_raw_sid {
                (100u8, 100u8)
            } else {
                (entry.pct_id_to_centroid, entry.cov_to_centroid)
            };
            if cov_to_centroid < 80 {
                continue;
            }
            let in_paired_species = !paired_tax_ids.is_empty()
                && meta
                    .species_tax_id_for_seq(sid)
                    .is_some_and(|tid| paired_tax_ids.binary_search(&tid).is_ok());
            prescan.push(BackupOrthologPrescanEntry {
                sid,
                termini,
                pct_id_to_centroid,
                in_paired_species,
            });
        }
        if !paired_tax_ids.is_empty() {
            prescan.sort_by_key(|c| !c.in_paired_species);
        }
        prescan
    }

    pub(super) fn collect_cluster_backup_orthologs(
        self,
        top_hit: &TransitiveClusterHit,
        query_slice: pvault_core::types::PolypeptideSlice<'_>,
        ctx: BackupOrthologQueryCtx<'_>,
    ) -> BackupOrthologCollection {
        let query_residues = query_slice.residues();
        if top_hit.cov_query < 80
            || query_residues.is_empty()
            || self.reader().entity_kind() != pvault_core::types::VaultEntityKind::FullLengthProtein
        {
            return BackupOrthologCollection::default();
        }
        let q_mature_len = ctx.q_mature_len;
        if q_mature_len == 0 {
            return BackupOrthologCollection::default();
        }
        let prescan = self.prescan_cluster_backup_orthologs(
            top_hit.cluster_id,
            q_mature_len,
            ctx.paired_tax_ids,
        );
        if prescan.is_empty() {
            return BackupOrthologCollection::default();
        }
        let meta = self.reader().metadata();
        let mut cluster_cache = None;
        let mut seq_scratch = Vec::new();
        let mut align_scratch = AlignerScratch::new();
        let mut raw_candidates = Vec::new();
        let mut decoded_count = 0usize;
        for cand in prescan {
            if decoded_count >= 24 {
                break;
            }
            if self
                .reader()
                .decode_sequence_with_cluster_cache(cand.sid, &mut cluster_cache, &mut seq_scratch)
                .is_err()
            {
                continue;
            }
            decoded_count += 1;
            if seq_scratch == query_residues {
                continue;
            }
            let cand_poly =
                pvault_core::types::PolypeptideSlice::with_termini(&seq_scratch, cand.termini);
            let cand_sp_len = pvault_core::biophysics::resolve_signal_peptide_residues(
                cand_poly,
                pvault_core::biophysics::SignalPeptideOverride::Predicted,
            )
            .cleavage_end;
            let cand_mature_len = u32::try_from(seq_scratch.len())
                .unwrap_or(u32::MAX)
                .saturating_sub(u32::from(cand_sp_len));
            if !is_within_ortholog_mature_length_window(cand_mature_len, q_mature_len) {
                continue;
            }
            let bio = BiophysicsSummaryDto::from_polypeptide(cand_poly);
            if is_non_improving_backup_ortholog(ctx.q_bio, &bio) {
                continue;
            }
            let pct_id_to_query =
                align_pct_id_pass1(query_residues, &seq_scratch, &mut align_scratch);
            let sequence: String = seq_scratch
                .iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect();
            raw_candidates.push(BackupOrthologCandidate {
                sid: cand.sid,
                pct_id_to_centroid: cand.pct_id_to_centroid,
                pct_id_to_query,
                in_paired_species: cand.in_paired_species,
                len_diff: cand_mature_len.abs_diff(q_mature_len),
                bio,
                sequence,
            });
        }
        let q_gravy = ctx.q_bio.gravy;
        raw_candidates.sort_by(|a, b| compare_backup_ortholog_candidates(q_gravy, a, b));
        let top_in_paired_species = raw_candidates.first().is_some_and(|c| c.in_paired_species);
        BackupOrthologCollection {
            orthologs: format_top_backup_orthologs(meta, raw_candidates),
            top_in_paired_species,
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "MSA cluster and row counts are bounded by 16_384, well within f32 exact mantissa"
    )]
    pub(super) fn compute_chain_homolog_count_and_neff(
        self,
        cluster_hits: &[TransitiveClusterHit],
        bundle_opt: Option<&SynthesizedMsaBundle>,
        primary_cid: Option<ClusterId>,
        primary_clade_neff: Option<f32>,
        primary_clade_total_seqs: Option<usize>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (usize, f32) {
        if let Some(b) = bundle_opt {
            let count = b.member_slab.len();
            if b.matched_clusters.is_empty() {
                return (count, 1.0);
            }
            let mut unique_clusters = RoaringBitmap::new();
            let mut sum_neff = 0.0f32;
            for hit in b.matched_clusters.iter().take(32) {
                if !unique_clusters.insert(hit.cluster_id.get()) {
                    continue;
                }
                let cid_neff = if Some(hit.cluster_id) == primary_cid
                    && let Some(n) = primary_clade_neff
                {
                    n
                } else {
                    self.reader()
                        .compute_filtered_column_profile(hit.cluster_id, candidate_seqs)
                        .map_or(1.0, |c| c.neff)
                };
                sum_neff += cid_neff;
            }
            let raw = sum_neff.max(1.0);
            return (count, (raw * 10.0).round() / 10.0);
        }
        if cluster_hits.is_empty() {
            if let Some(cid) = primary_cid {
                let count = self
                    .reader()
                    .cluster_meta(cid)
                    .map_or(1, |m| m.member_count as usize)
                    .max(primary_clade_total_seqs.unwrap_or(0))
                    .min(MAX_COLABFOLD_MSA_ROWS as usize);
                let neff = primary_clade_neff
                    .or_else(|| {
                        self.reader()
                            .compute_filtered_column_profile(cid, candidate_seqs)
                            .ok()
                            .map(|c| c.neff)
                    })
                    .unwrap_or(1.0)
                    .max(1.0);
                return (count, (neff * 10.0).round() / 10.0);
            }
            return (0, 1.0);
        }
        let mut unique_member_clusters = RoaringBitmap::new();
        let total_members = cluster_hits
            .iter()
            .filter(|h| unique_member_clusters.insert(h.cluster_id.get()))
            .map(|h| h.member_count as usize)
            .sum::<usize>()
            .max(primary_clade_total_seqs.unwrap_or(0))
            .min(MAX_COLABFOLD_MSA_ROWS as usize);
        let mut unique_neff_clusters = RoaringBitmap::new();
        let mut sum_neff = 0.0f32;
        for hit in cluster_hits.iter().take(32) {
            if !unique_neff_clusters.insert(hit.cluster_id.get()) {
                continue;
            }
            let cid_neff = if Some(hit.cluster_id) == primary_cid
                && let Some(n) = primary_clade_neff
            {
                n
            } else {
                self.reader()
                    .compute_filtered_column_profile(hit.cluster_id, candidate_seqs)
                    .map_or(1.0, |c| c.neff)
            };
            sum_neff += cid_neff;
        }
        let raw = sum_neff.clamp(1.0, (total_members as f32).max(1.0));
        (total_members, (raw * 10.0).round() / 10.0)
    }
}

/// NCBI `TaxID` for `"synthetic construct"` excluded from backup ortholog recommendations
/// (`INV-W1B-BUFFER-ORTHOLOG-8`).
pub(crate) const TAX_ID_SYNTHETIC_CONSTRUCT: u32 = 32630;
/// NCBI `TaxID` for `"unidentified"` excluded from backup ortholog recommendations
/// (`INV-W1B-BUFFER-ORTHOLOG-8`).
pub(crate) const TAX_ID_UNIDENTIFIED: u32 = 32644;

#[inline]
#[must_use]
pub(crate) const fn is_excluded_ortholog_tax_id(tax_id: u32) -> bool {
    matches!(tax_id, TAX_ID_SYNTHETIC_CONSTRUCT | TAX_ID_UNIDENTIFIED)
}

#[inline]
#[must_use]
pub(crate) const fn is_within_ortholog_mature_length_window(
    cand_mature_len: u32,
    query_mature_len: u32,
) -> bool {
    if query_mature_len == 0 {
        return false;
    }
    let c100 = (cand_mature_len as u64) * 100;
    let q = query_mature_len as u64;
    c100 >= q * 85 && c100 <= q * 115
}

fn is_excluded_ortholog_taxonomy(
    meta: &pvault_storage::metadata::MetadataIndex,
    sid: SeqId,
) -> bool {
    if let Some(tid) = meta.seq_tax_id(sid)
        && is_excluded_ortholog_tax_id(tid.get())
    {
        return true;
    }
    if let Some(stid) = meta.species_tax_id_for_seq(sid)
        && is_excluded_ortholog_tax_id(stid.get())
    {
        return true;
    }
    if meta.seq_tax_id(sid).is_none()
        && let Ok((_, desc)) = meta.get_header(sid)
        && let Some(os) = extract_bracket_tag(&desc, "OS=")
    {
        let lower = os.to_ascii_lowercase();
        if lower.contains("synthetic construct") || lower == "unidentified" {
            return true;
        }
    }
    false
}

#[derive(Copy, Clone)]
pub(super) struct BackupOrthologQueryCtx<'a> {
    pub(super) q_bio: &'a BiophysicsSummaryDto,
    pub(super) q_mature_len: u32,
    pub(super) paired_tax_ids: &'a [TaxId],
}

#[derive(Default)]
pub(super) struct BackupOrthologCollection {
    pub(super) orthologs: Vec<OrthologBackupDto>,
    pub(super) top_in_paired_species: bool,
}

#[derive(Copy, Clone)]
struct BackupOrthologPrescanEntry {
    sid: SeqId,
    termini: SequenceTermini,
    pct_id_to_centroid: u8,
    in_paired_species: bool,
}

pub(crate) struct BackupOrthologCandidate {
    pub(crate) sid: SeqId,
    pub(crate) pct_id_to_centroid: u8,
    pub(crate) pct_id_to_query: Option<u8>,
    pub(crate) in_paired_species: bool,
    pub(crate) len_diff: u32,
    pub(crate) bio: BiophysicsSummaryDto,
    pub(crate) sequence: String,
}

const CONSERVED_ORTHOLOG_MIN_PCT_ID: u8 = 50;

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Kyte-Doolittle GRAVY lies in [-4.5, +4.5], so (q_gravy - cand_gravy + 1e-5).clamp(0.0, 9.0) * 10.0 lies in [0.0, 90.0] <= u8::MAX"
)]
fn gravy_improvement_step_0p10(q_gravy: f32, cand_gravy: f32) -> u8 {
    ((q_gravy - cand_gravy + 1e-5).clamp(0.0, 9.0) * 10.0).floor() as u8
}

pub(crate) fn compare_backup_ortholog_candidates(
    q_gravy: f32,
    a: &BackupOrthologCandidate,
    b: &BackupOrthologCandidate,
) -> core::cmp::Ordering {
    let a_id = a.pct_id_to_query.unwrap_or(0);
    let b_id = b.pct_id_to_query.unwrap_or(0);
    let a_conserved = a_id >= CONSERVED_ORTHOLOG_MIN_PCT_ID;
    let b_conserved = b_id >= CONSERVED_ORTHOLOG_MIN_PCT_ID;
    let a_gravy_step = gravy_improvement_step_0p10(q_gravy, a.bio.gravy);
    let b_gravy_step = gravy_improvement_step_0p10(q_gravy, b.bio.gravy);

    a.bio
        .tm_helices
        .cmp(&b.bio.tm_helices)
        .then_with(|| b.in_paired_species.cmp(&a.in_paired_species))
        .then_with(|| b_conserved.cmp(&a_conserved))
        .then_with(|| a.bio.cys_count.cmp(&b.bio.cys_count))
        .then_with(|| b_gravy_step.cmp(&a_gravy_step))
        .then_with(|| b_id.cmp(&a_id))
        .then_with(|| a.bio.gravy.total_cmp(&b.bio.gravy))
        .then_with(|| a.len_diff.cmp(&b.len_diff))
        .then_with(|| b.pct_id_to_centroid.cmp(&a.pct_id_to_centroid))
        .then_with(|| a.sid.cmp(&b.sid))
}

const GRAVY_EPS: f32 = 1e-5;

#[inline]
pub(crate) fn is_non_improving_backup_ortholog(
    q_bio: &BiophysicsSummaryDto,
    cand_bio: &BiophysicsSummaryDto,
) -> bool {
    if !q_bio.gravy.is_finite() || !cand_bio.gravy.is_finite() {
        return true;
    }
    if cand_bio.tm_helices > 0 || cand_bio.gravy > 0.15 + GRAVY_EPS {
        return true;
    }
    if cand_bio.cys_count > q_bio.cys_count || cand_bio.gravy > q_bio.gravy + 0.05 + GRAVY_EPS {
        return true;
    }
    let strictly_improves = q_bio.tm_helices > 0
        || cand_bio.cys_count < q_bio.cys_count
        || cand_bio.gravy <= q_bio.gravy - 0.05 + GRAVY_EPS;
    !strictly_improves
}

fn format_top_backup_orthologs(
    meta: &pvault_storage::metadata::MetadataIndex,
    raw_candidates: Vec<BackupOrthologCandidate>,
) -> Vec<OrthologBackupDto> {
    raw_candidates
        .into_iter()
        .take(3)
        .map(|cand| {
            let raw_sid = cand.sid.get();
            let (accession, desc) = meta
                .get_header(cand.sid)
                .unwrap_or_else(|_| (format!("seq_{raw_sid}"), String::new()));
            let taxon_label = meta
                .seq_tax_id(cand.sid)
                .map(|tid| meta.taxon_display_label(tid))
                .or_else(|| extract_bracket_tag(&desc, "OS="))
                .unwrap_or_else(|| "Homolog".to_owned());
            OrthologBackupDto {
                seq_id: raw_sid,
                accession,
                taxon_label,
                seq_len: cand.sequence.len(),
                pct_id_to_centroid: cand.pct_id_to_centroid,
                pct_id_to_query: cand.pct_id_to_query,
                tm_helices: cand.bio.tm_helices,
                gravy: cand.bio.gravy,
                cys_count: cand.bio.cys_count,
                aliphatic_index: cand.bio.aliphatic_index,
                sequence: cand.sequence,
            }
        })
        .collect()
}
