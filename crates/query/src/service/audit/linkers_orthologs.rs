//! Vault Header Annotation, `.pdom` Inter-Domain Linker, Clade $N_{\text{eff}}$, & Soluble Backup Ortholog Resolution
//! (`pvault_query::service::audit::linkers_orthologs`).

use super::super::VaultService;
use super::super::colabfold::extract_bracket_tag;
use super::chain_eval::PrecomputedChainSpine;
use super::domak_3d::segment_construct_domains_domak_3d;
use super::dto::{
    ConstructDomainSource, ConstructDomainSpanDto, ConstructTemplateMutationDto, OrthologBackupDto,
};
use crate::colabfold::{
    MAX_COLABFOLD_MSA_ROWS, ParsedFastaChain, SynthesizedMsaBundle,
    extract_canonical_query_accession,
};
use crate::reader::VaultConservationExt;
use crate::reader::search::TransitiveClusterHit;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, InterDomainLinkerAuditDto, audit_inter_domain_linkers_with_optional_ca,
};
use pvault_core::blosum::BLOSUM62_SCORES;
use pvault_core::types::{
    Canonical, CanonicalPos1, ClusterId, Construct, EcNumber, FamilyId, FrameProjection, Member,
    MemberPos0, Residue, SeqId, SubcellularLocation,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;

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

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ResolvedDomainRecord {
    canon_span_1based: [u16; 2],
    seq_id: Option<SeqId>,
    family_name: Option<String>,
}

pub(super) struct LabeledDomainSpan {
    pub(super) span: [u16; 2],
    pub(super) family_name: Option<String>,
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
        let mut first_q: Option<u16> = None;
        let mut last_q: Option<u16> = None;
        for c_pos in cs..=ce {
            if let Some(cp1) = CanonicalPos1::new(c_pos)
                && let Some(qp1) = proj.project_1based(cp1)
            {
                let q = qp1.get();
                mapped += 1;
                first_q = Some(first_q.map_or(q, |prev| prev.min(q)));
                last_q = Some(last_q.map_or(q, |prev| prev.max(q)));
            }
        }
        if mapped * 10 < canon_len * 7 {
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

pub(super) struct ChainDomainsAndLinkers {
    pub(super) domains: Vec<ConstructDomainSpanDto>,
    pub(super) template_mutations: Vec<ConstructTemplateMutationDto>,
    pub(super) inter_domain_linkers: Vec<InterDomainLinkerAuditDto>,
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
        .map(|(idx, item)| {
            let label = match src {
                ConstructDomainSource::PfamPdom => item
                    .family_name
                    .as_deref()
                    .filter(|n| !n.is_empty())
                    .map_or_else(|| format!("Domain {}", idx + 1), str::to_owned),
                ConstructDomainSource::Domak3d => format!("Domain {}", idx + 1),
            };
            ConstructDomainSpanDto {
                start_1based: item.span[0],
                end_1based: item.span[1],
                source: src,
                label,
            }
        })
        .collect()
}

const MIN_TEMPLATE_IDENTITY_PCT: usize = 90;
const MAX_TEMPLATE_SUBSTITUTIONS: usize = 8;

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn evaluate_chain_domains_and_linkers(
        &self,
        chain: &ParsedFastaChain,
        matched_seq_id: Option<u32>,
        matched_accession: Option<&str>,
        spine: &PrecomputedChainSpine,
        target_core_bounds: [u16; 2],
    ) -> ChainDomainsAndLinkers {
        let mut records = matched_seq_id
            .and_then(SeqId::new)
            .map(|sid| self.resolve_domain_records_for_seq_id(sid))
            .unwrap_or_default();
        if records.len() < 2 {
            let header_stem = extract_canonical_query_accession(&chain.header);
            for cand in [
                matched_accession,
                header_stem,
                chain.header.split_whitespace().next(),
            ]
            .into_iter()
            .flatten()
            {
                if !cand.is_empty() {
                    let found = self.resolve_domain_records_by_stem_fast(cand);
                    if found.len() >= 2 || (records.is_empty() && !found.is_empty()) {
                        records = found;
                        if records.len() >= 2 {
                            break;
                        }
                    }
                }
            }
        }

        let pdom_spans = if records.is_empty() {
            Vec::new()
        } else {
            self.project_domain_records_onto_construct(
                &records,
                &chain.residues,
                matched_seq_id,
                spine,
            )
        };
        let mut domain_source = (!pdom_spans.is_empty()).then_some(ConstructDomainSource::PfamPdom);
        let mut raw_labeled = pdom_spans;

        if raw_labeled.len() < 2
            && let (Some(p3d), Some(proj)) = (
                spine.pre_resolved_3d.as_ref(),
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
        let projected_spans: Vec<[u16; 2]> = normalized.iter().map(|d| d.span).collect();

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
        let domain_slice: &[[u16; 2]] = if projected_spans.len() >= 2 {
            &projected_spans
        } else {
            &[]
        };
        let mut linkers = audit_inter_domain_linkers_with_optional_ca(
            &chain.residues,
            domain_slice,
            ca_coords.as_deref(),
        );
        let [core_s, core_e] = target_core_bounds;
        if core_e > 0 && core_s <= core_e {
            linkers.retain(|lnk| lnk.start_1based >= core_s && lnk.end_1based <= core_e);
        }
        let template_mutations =
            self.evaluate_chain_template_mutations(&chain.residues, matched_seq_id);
        ChainDomainsAndLinkers {
            domains,
            template_mutations,
            inter_domain_linkers: linkers,
        }
    }

    /// Computes exact point substitutions relative to `matched_seq_id` under `INV-SCHEMATIC-3`:
    /// identity >= 90%, <= 8 substitutions, and zero internal indels in the aligned core.
    pub(super) fn evaluate_chain_template_mutations(
        &self,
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
            .reader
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
                let Some(pos_1based) = u16::try_from(q_idx + 1).ok() else {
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

    fn project_domain_records_onto_construct(
        &self,
        records: &[ResolvedDomainRecord],
        construct_residues: &[Residue],
        matched_seq_id: Option<u32>,
        spine: &PrecomputedChainSpine,
    ) -> Vec<LabeledDomainSpan> {
        let mut ordered = records.to_vec();
        ordered.sort_unstable_by_key(|r| r.canon_span_1based);
        ordered.dedup_by_key(|r| r.canon_span_1based);

        let mut member_spans: Vec<LabeledDomainSpan> = Vec::with_capacity(ordered.len());
        let mut search_offset = 0usize;
        for rec in &ordered {
            if search_offset >= construct_residues.len() {
                break;
            }
            let Some(sid) = rec.seq_id else {
                continue;
            };
            let Ok(member_seq) = self.reader.decode_sequence(sid) else {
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
        if member_spans.len() >= 2 || (ordered.len() == 1 && !member_spans.is_empty()) {
            return member_spans;
        }

        let max_canon_end = ordered
            .iter()
            .map(|r| usize::from(r.canon_span_1based[1]))
            .max()
            .unwrap_or(0);
        if max_canon_end == 0 {
            return member_spans;
        }
        if let Some(sid) = matched_seq_id.and_then(SeqId::new)
            && let Ok(parent_seq) = self.reader.decode_sequence(sid)
            && parent_seq.len() >= max_canon_end
        {
            let spans =
                project_canonical_domains_with_parent(&parent_seq, construct_residues, &ordered);
            if spans.len() >= 2 || (member_spans.is_empty() && !spans.is_empty()) {
                return spans;
            }
        }
        if let Some(p3d) = spine.pre_resolved_3d.as_ref()
            && p3d.resolved_3d.span.is_none_or(|s| s.start().get() == 0)
            && p3d.active_3d_residues().len() >= max_canon_end
        {
            let spans = project_canonical_domains_with_parent(
                p3d.active_3d_residues(),
                construct_residues,
                &ordered,
            );
            if spans.len() >= 2 || (member_spans.is_empty() && !spans.is_empty()) {
                return spans;
            }
        }
        member_spans
    }

    fn resolve_family_name_for_domain(&self, family_id: u32, seq_id: SeqId) -> Option<String> {
        if let Some(fid) = FamilyId::new(family_id)
            && let Some(name) = self.reader.metadata().family_name(fid)
            && !name.is_empty()
        {
            return Some(name.to_owned());
        }
        self.reader
            .index_view()
            .cluster_id_for_seq(seq_id)
            .and_then(|cid| self.reader.family_for_cluster(cid))
            .map(|(_, name)| name.into_owned())
            .filter(|n| !n.is_empty())
    }

    fn resolve_domain_records_for_seq_id(&self, seq_id: SeqId) -> Vec<ResolvedDomainRecord> {
        let Some(dom) = self.reader.domain_sidecar() else {
            return Vec::new();
        };
        if !dom.has_protein_csr() {
            return Vec::new();
        }
        let Some(pid) = dom.protein_id_for_seq(seq_id) else {
            return Vec::new();
        };
        let locus_range = dom.protein_locus_range(pid);
        if locus_range.is_empty() {
            return Vec::new();
        }
        let all_loci = dom.loci();
        let umask = self.universe_mask();
        locus_range
            .filter_map(|locus_idx| {
                let locus = all_loci.get(locus_idx)?;
                let (sid, Some(cspan)) =
                    dom.resolve_active_locus_for_mask(locus_idx, locus, umask)?
                else {
                    return None;
                };
                Some(ResolvedDomainRecord {
                    canon_span_1based: [cspan.start_1based(), cspan.end_1based()],
                    seq_id: Some(sid),
                    family_name: self.resolve_family_name_for_domain(locus.family_id, sid),
                })
            })
            .collect()
    }

    fn resolve_domain_records_by_stem_fast(&self, uniprot_stem: &str) -> Vec<ResolvedDomainRecord> {
        let stem = pvault_storage::pdom::extract_uniprot_protein_stem(uniprot_stem);
        if stem.is_empty() {
            return Vec::new();
        }
        let spans = self.scan_domain_records_by_exact_stem_prefix(stem);
        if spans.len() >= 2 {
            return spans;
        }
        if let Some(ref p3d) = self.structure_vault {
            for cid in p3d.resolve_join(pvault_storage::p3d::CrossTableJoinKey::ByAccession(stem)) {
                if let Some(sec) = p3d.secondary_accession(cid) {
                    let bridged = self.scan_domain_records_by_exact_stem_prefix(
                        pvault_storage::pdom::extract_uniprot_protein_stem(sec),
                    );
                    if bridged.len() >= 2 || (spans.is_empty() && !bridged.is_empty()) {
                        return bridged;
                    }
                }
            }
        }
        spans
    }

    fn scan_domain_records_by_exact_stem_prefix(&self, stem: &str) -> Vec<ResolvedDomainRecord> {
        if stem.is_empty() {
            return Vec::new();
        }
        let limit = std::num::NonZeroU32::new(16).unwrap_or(std::num::NonZeroU32::MIN);
        let hits = self.reader.metadata().scan_accession_prefix(stem, limit);
        if hits.is_empty() {
            return Vec::new();
        }
        let dom = self.reader.domain_sidecar();
        let mut single_csr: Option<Vec<ResolvedDomainRecord>> = None;
        if dom.is_some_and(|d| d.has_protein_csr()) {
            for (seq_id, acc) in &hits {
                if pvault_storage::pdom::extract_uniprot_protein_stem(acc)
                    .eq_ignore_ascii_case(stem)
                {
                    let csr_spans = self.resolve_domain_records_for_seq_id(*seq_id);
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
            if !pvault_storage::pdom::extract_uniprot_protein_stem(&acc).eq_ignore_ascii_case(stem)
            {
                continue;
            }
            if let Some((s, e)) = dom.and_then(|d| d.domain_bounds_for_seq(seq_id)) {
                spans.push(ResolvedDomainRecord {
                    canon_span_1based: [s.get(), e.get()],
                    seq_id: Some(seq_id),
                    family_name: self.resolve_family_name_for_domain(0, seq_id),
                });
            } else if let Some(sp) =
                pvault_storage::metadata::index::parse_accession_residue_span(&acc)
            {
                spans.push(ResolvedDomainRecord {
                    canon_span_1based: [sp.start_1based(), sp.end_1based()],
                    seq_id: Some(seq_id),
                    family_name: self.resolve_family_name_for_domain(0, seq_id),
                });
            }
        }
        spans.sort_unstable_by_key(|r| r.canon_span_1based);
        spans.dedup_by_key(|r| r.canon_span_1based);
        spans
    }

    pub(super) fn resolve_chain_vault_annotations(
        &self,
        chain: &ParsedFastaChain,
        top_hit: Option<&TransitiveClusterHit>,
        forced_cid: Option<ClusterId>,
        cofactor_hints: &mut Vec<String>,
    ) -> ChainVaultAnnotations {
        let meta = self.reader.metadata();
        let mut matched_accession = None;
        let mut matched_seq_id = None;
        let mut cluster_id = None;
        let mut family_name = None;
        let mut compartment_hints = Vec::new();
        extract_chain_header_annotations(chain, &mut compartment_hints, cofactor_hints);

        if let Some(hit) = top_hit {
            let sid = hit.centroid_seq_id;
            matched_seq_id = Some(sid.get());
            cluster_id = Some(hit.cluster_id.get());
            family_name = self
                .reader
                .family_for_cluster(hit.cluster_id)
                .map(|(_, name)| name.into_owned());
            if let Ok((acc, desc)) = meta.get_header(sid) {
                matched_accession = Some(acc);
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
        } else if let Some(cid) = forced_cid {
            cluster_id = Some(cid.get());
            family_name = self
                .reader
                .family_for_cluster(cid)
                .map(|(_, name)| name.into_owned());
        }
        ChainVaultAnnotations {
            matched_accession,
            matched_seq_id,
            cluster_id,
            family_name,
            compartment_hints,
        }
    }

    pub(super) fn collect_cluster_backup_orthologs(
        &self,
        top_hit: &TransitiveClusterHit,
        query_slice: pvault_core::types::PolypeptideSlice<'_>,
    ) -> Vec<OrthologBackupDto> {
        let query_residues = query_slice.residues();
        if top_hit.cov_query < 80
            || query_residues.is_empty()
            || self.reader.entity_kind() != pvault_core::types::VaultEntityKind::FullLengthProtein
        {
            return Vec::new();
        }
        let view = self.reader.index_view();
        let meta = self.reader.metadata();
        let range = view.cluster_seq_id_range(top_hit.cluster_id);
        if range.is_empty() {
            return Vec::new();
        }
        let q_bio = BiophysicsSummaryDto::from_polypeptide(query_slice);
        let q_len = u32::try_from(query_residues.len()).unwrap_or(u32::MAX);
        let first_raw_sid = range.start;
        let mut cluster_cache = None;
        let mut seq_scratch = Vec::new();
        let mut raw_candidates = Vec::new();
        let mut decoded_count = 0usize;
        for raw_sid in range.take(96) {
            if decoded_count >= 24 {
                break;
            }
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            let member_termini = self.reader.seq_termini_at(sid);
            if !member_termini.is_both_intact() {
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
            if self
                .reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut seq_scratch)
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
                pvault_core::types::PolypeptideSlice::with_termini(&seq_scratch, member_termini),
            );
            if is_non_improving_backup_ortholog(&q_bio, &bio) {
                continue;
            }
            let sequence: String = seq_scratch
                .iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect();
            raw_candidates.push((sid, pct_id_to_centroid, bio, sequence));
        }
        raw_candidates.sort_by(|a, b| {
            a.2.tm_helices
                .cmp(&b.2.tm_helices)
                .then_with(|| (b.1 / 10).cmp(&(a.1 / 10)))
                .then_with(|| a.2.gravy.total_cmp(&b.2.gravy))
                .then_with(|| a.2.cys_count.cmp(&b.2.cys_count))
                .then_with(|| b.1.cmp(&a.1))
        });
        format_top_backup_orthologs(meta, raw_candidates)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "MSA cluster and row counts are bounded by 16_384, well within f32 exact mantissa"
    )]
    pub(super) fn compute_chain_homolog_count_and_neff(
        &self,
        cluster_hits: &[TransitiveClusterHit],
        bundle_opt: Option<&SynthesizedMsaBundle>,
        primary_cid: Option<ClusterId>,
        primary_clade_neff: Option<f32>,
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
                    self.reader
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
                    .reader
                    .cluster_meta(cid)
                    .map_or(1, |m| m.member_count as usize);
                let neff = primary_clade_neff
                    .or_else(|| {
                        self.reader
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
                self.reader
                    .compute_filtered_column_profile(hit.cluster_id, candidate_seqs)
                    .map_or(1.0, |c| c.neff)
            };
            sum_neff += cid_neff;
        }
        let raw = sum_neff.clamp(1.0, (total_members as f32).max(1.0));
        (total_members, (raw * 10.0).round() / 10.0)
    }
}

#[inline]
fn is_non_improving_backup_ortholog(
    q_bio: &BiophysicsSummaryDto,
    cand_bio: &BiophysicsSummaryDto,
) -> bool {
    if cand_bio.tm_helices > 0 || cand_bio.gravy > 0.15 {
        return true;
    }
    if (q_bio.cys_count >= 4 && cand_bio.cys_count > q_bio.cys_count)
        || cand_bio.cys_count > q_bio.cys_count.saturating_add(4)
    {
        return true;
    }
    q_bio.gravy >= 0.10 && cand_bio.gravy >= q_bio.gravy
}

fn format_top_backup_orthologs(
    meta: &pvault_storage::metadata::MetadataIndex,
    raw_candidates: Vec<(SeqId, u8, BiophysicsSummaryDto, String)>,
) -> Vec<OrthologBackupDto> {
    raw_candidates
        .into_iter()
        .take(3)
        .map(|(sid, pct_id_to_centroid, bio, sequence)| {
            let raw_sid = sid.get();
            let (accession, desc) = meta
                .get_header(sid)
                .unwrap_or_else(|_| (format!("seq_{raw_sid}"), String::new()));
            let taxon_label = meta
                .seq_tax_id(sid)
                .map(|tid| meta.taxon_display_label(tid))
                .or_else(|| extract_bracket_tag(&desc, "OS="))
                .unwrap_or_else(|| "Homolog".to_owned());
            OrthologBackupDto {
                seq_id: raw_sid,
                accession,
                taxon_label,
                seq_len: sequence.len(),
                pct_id_to_centroid,
                tm_helices: bio.tm_helices,
                gravy: bio.gravy,
                cys_count: bio.cys_count,
                aliphatic_index: bio.aliphatic_index,
                sequence,
            }
        })
        .collect()
}
