//! Vault Header Annotation, `.pdom` Inter-Domain Linker, Clade $N_{\text{eff}}$, & Soluble Backup Ortholog Resolution
//! (`pvault_query::service::audit::linkers_orthologs`).

use super::chain_eval::PrecomputedChainSpine;
use super::domak_3d::segment_construct_domains_domak_3d;
use super::dto::{
    ConstructDomainSource, ConstructDomainSpanDto, ConstructTemplateMutationDto, OrthologBackupDto,
};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, InterDomainLinkerAuditDto,
    audit_inter_domain_linkers_with_optional_ca,
};
use pvault_core::blosum::BLOSUM62_SCORES;
use pvault_core::search::align_dp::{AlignerScratch, align_pct_id_pass1};
use pvault_core::types::{
    Canonical, CanonicalPos1, ClusterId, Construct, EcNumber, FamilyId, FrameProjection, Member,
    MemberPos0, Residue, SeqId, SequenceTermini, SubcellularLocation, TaxId,
};
use pvault_query::colabfold::{
    MAX_COLABFOLD_MSA_ROWS, ParsedFastaChain, SynthesizedMsaBundle,
    extract_canonical_query_accession, lookup_header_accession_seq_id,
};
use pvault_query::reader::VaultConservationExt;
use pvault_query::reader::VaultReader;
use pvault_query::reader::lookup::resolve_unmasked_protein_seed_seq_id_fast;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::colabfold::extract_bracket_tag;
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
}

pub(super) struct ChainDomainsAndLinkers {
    pub(super) domains: Vec<ConstructDomainSpanDto>,
    pub(super) pdom_sea_spans: Vec<pvault_core::types::ConstructSpan1>,
    pub(super) pdom_cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor>,
    pub(super) pdom_has_outer_membrane_beta_barrel: bool,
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

#[inline]
fn is_pdom_sea_family_name(name: &str) -> bool {
    let trimmed = name.trim();
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    base.eq_ignore_ascii_case("PF01390") || trimmed.eq_ignore_ascii_case("SEA")
}

/// Preserves pre-DOMAK `.pdom` Pfam annotations (`PF01390` SEA spans, obligate prosthetic
/// cofactor families, and outer-membrane β-barrel families) before DOMAK 3D segmentation
/// (`INV-D1-COFACTOR-SEA-5`, `INV-D2-PFAM-PDOM-COFACTOR-2`, `INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`).
fn extract_pre_domak_pdom_annotations(
    pdom_spans: &[LabeledDomainSpan],
) -> (
    Vec<pvault_core::types::ConstructSpan1>,
    Vec<&'static pvault_core::types::PfamObligateCofactor>,
    bool,
) {
    let mut pdom_sea_spans = Vec::new();
    let mut pdom_cofactors: Vec<&'static pvault_core::types::PfamObligateCofactor> = Vec::new();
    let mut has_outer_barrel = false;
    for item in pdom_spans {
        let Some(fname) = item.family_name.as_deref() else {
            continue;
        };
        if is_pdom_sea_family_name(fname)
            && let Some(sp) =
                pvault_core::types::ConstructSpan1::from_raw_1based(item.span[0], item.span[1])
        {
            pdom_sea_spans.push(sp);
        }
        if let Some(cf) = pvault_core::types::lookup_pfam_obligate_cofactor(fname)
            && !pdom_cofactors.iter().any(|ex| ex.accession == cf.accession)
        {
            pdom_cofactors.push(cf);
        }
        if pvault_core::types::is_pfam_outer_membrane_beta_barrel(fname) {
            has_outer_barrel = true;
        }
    }
    (pdom_sea_spans, pdom_cofactors, has_outer_barrel)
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
}

impl<'a> DomainEvalChainContext<'a> {
    pub(super) fn from_audit(
        input: &super::chain_eval::SingleChainAuditInput<'_>,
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
        }
    }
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
        let view = self.reader().index_view();
        let meta = self.reader().metadata();
        let range = view.cluster_seq_id_range(cluster_id);
        let mut stems = Vec::new();
        let mut added_members = 0usize;
        for raw_sid in range.take(32) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if Some(sid) == exclude_sid {
                continue;
            }
            let Some(entry) = view.seq_entry(sid) else {
                continue;
            };
            if entry.pct_id_to_centroid < 90 || entry.cov_to_centroid < 85 {
                continue;
            }
            if let Ok(acc) = meta.get_accession(sid) {
                push_expanded_query_stems(&mut stems, &acc);
                added_members += 1;
                if added_members >= 8 {
                    break;
                }
            }
        }
        stems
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
        let mut pdom_spans = self.resolve_pdom_with_sibling_fallback(
            &chain.residues,
            (preferred_exact_sid, matched_sid),
            &candidate_stems,
            None,
            spine,
        );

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

        let (sea_spans, cofactors, has_outer_membrane_beta_barrel) =
            extract_pre_domak_pdom_annotations(&pdom_spans);
        PreDomakPdomResult {
            spans: pdom_spans,
            sea_spans,
            cofactors,
            has_outer_membrane_beta_barrel,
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

        let ca_coords: Option<Vec<Option<[f32; 3]>>> = spine
            .pre_resolved_3d
            .as_ref()
            .zip(spine.core.projection.as_ref())
            .map(|(p3d, proj)| {
                (0..chain.residues.len())
                    .map(|q_idx| {
                        proj.construct_to_atom
                            .get(q_idx)
                            .copied()
                            .flatten()
                            .and_then(|a_idx| p3d.atoms0.get(a_idx))
                            .map(|a| a.ca)
                    })
                    .collect()
            });
        let domain_slice: &[pvault_core::types::ConstructSpan1] = if projected_spans.len() >= 2 {
            &projected_spans
        } else {
            &[]
        };
        let mut linkers = audit_inter_domain_linkers_with_optional_ca(
            &chain.residues,
            domain_slice,
            ca_coords.as_deref(),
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
        q_len: u32,
        paired_tax_ids: &[TaxId],
    ) -> Vec<BackupOrthologPrescanEntry> {
        let view = self.reader().index_view();
        let meta = self.reader().metadata();
        let range = view.cluster_seq_id_range(cluster_id);
        if range.is_empty() {
            return Vec::new();
        }
        let first_raw_sid = range.start;
        let mut prescan = Vec::with_capacity(96);
        for raw_sid in range.take(96) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            let termini = self.reader().seq_termini_at(sid);
            if !termini.is_both_intact() {
                continue;
            }
            let Some(entry) = view.seq_entry(sid) else {
                continue;
            };
            let cand_len = u32::from(entry.seq_len);
            if cand_len * 100 < q_len * 85 || cand_len * 100 > q_len * 115 {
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
        let q_len = u32::try_from(query_residues.len()).unwrap_or(u32::MAX);
        let prescan =
            self.prescan_cluster_backup_orthologs(top_hit.cluster_id, q_len, ctx.paired_tax_ids);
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
            let actual_len = u32::try_from(seq_scratch.len()).unwrap_or(u32::MAX);
            if actual_len * 100 < q_len * 85 || actual_len * 100 > q_len * 115 {
                continue;
            }
            let bio = BiophysicsSummaryDto::from_polypeptide(
                pvault_core::types::PolypeptideSlice::with_termini(&seq_scratch, cand.termini),
            );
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
                len_diff: actual_len.abs_diff(q_len),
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

#[derive(Copy, Clone)]
pub(super) struct BackupOrthologQueryCtx<'a> {
    pub(super) q_bio: &'a BiophysicsSummaryDto,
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
