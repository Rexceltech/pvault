//! Soluble Backup Ortholog Collection, Taxonomy/Length Filtering & Ranking
//! (`pvault_audit::linkers_orthologs::orthologs`).

use crate::dto::OrthologBackupDto;
use pvault_core::biophysics::BiophysicsSummaryDto;
use pvault_core::search::align_dp::{AlignerScratch, align_pct_id_pass1};
use pvault_core::types::{ClusterId, SeqId, SequenceTermini, TaxId};
use pvault_query::colabfold::{ChainTaxonCladeProfile, CladeProjectionCache};
#[cfg(test)]
pub(crate) use pvault_query::colabfold::{
    TAX_ID_SYNTHETIC_CONSTRUCT, TAX_ID_UNIDENTIFIED, is_scalar_synthetic_or_unidentified_tax_id,
};
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::colabfold::extract_bracket_tag;
use pvault_storage::backend::VaultStorage;

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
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
        let pvtax = meta.taxonomy().map(std::sync::Arc::as_ref);
        let mut clade_cache = CladeProjectionCache::new(pvtax);
        let clade_profile = build_cluster_clade_profile(meta, range.clone(), &mut clade_cache);
        let q_mat_u64 = u64::from(q_mature_len);
        let min_raw_x100 = q_mat_u64 * 85;
        let max_raw_x100 = q_mat_u64 * 115 + MAX_SIGNAL_PEPTIDE_HEADROOM_AA * 100;
        let first_raw_sid = range.start;
        let mut prescan = Vec::with_capacity(96);
        for raw_sid in range.take(96) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if is_excluded_ortholog_taxonomy(meta, sid, &clade_profile, &mut clade_cache) {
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

    pub(crate) fn collect_cluster_backup_orthologs(
        self,
        top_hit: &TransitiveClusterHit,
        query_slice: pvault_core::types::PolypeptideSlice<'_>,
        ctx: BackupOrthologQueryCtx<'_>,
    ) -> BackupOrthologCollection {
        let query_residues = query_slice.residues();
        if ctx.query_is_omp_beta_barrel
            || top_hit.cov_query < 80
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
            if is_same_species_truncated_candidate(
                meta,
                cand.sid,
                ctx.query_tax_id,
                cand_mature_len,
                q_mature_len,
            ) {
                continue;
            }
            if let Ok((_, desc)) = meta.get_header(cand.sid)
                && (header_indicates_fragment(&desc) || header_indicates_omp_beta_barrel(&desc))
            {
                continue;
            }
            if candidate_has_omp_beta_barrel_pdom(self.reader(), cand.sid) {
                continue;
            }
            let bio = BiophysicsSummaryDto::from_polypeptide(cand_poly);
            if is_pure_idp_candidate(&bio, cand_mature_len, seq_scratch.len())
                || is_non_improving_backup_ortholog(ctx.q_bio, &bio)
            {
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
}

#[cfg(test)]
#[inline]
#[must_use]
pub(crate) const fn is_excluded_ortholog_tax_id(tax_id: u32) -> bool {
    is_scalar_synthetic_or_unidentified_tax_id(tax_id)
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

fn build_cluster_clade_profile(
    meta: &pvault_storage::metadata::MetadataIndex,
    range: core::ops::Range<u32>,
    cache: &mut CladeProjectionCache,
) -> ChainTaxonCladeProfile {
    let Some(pvtax) = meta.taxonomy().map(std::sync::Arc::as_ref) else {
        return ChainTaxonCladeProfile::unavailable();
    };
    if range.len() < pvault_query::colabfold::MIN_CLADE_PROFILE_SPECIES as usize {
        return ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(pvtax), &[], cache);
    }
    let mut admitted = Vec::with_capacity(range.len().min(512));
    let mut last_raw_tid: Option<TaxId> = None;
    for raw_sid in range {
        let Some(sid) = SeqId::new(raw_sid) else {
            continue;
        };
        let Some(raw_tid) = meta
            .species_tax_id_for_seq(sid)
            .or_else(|| meta.seq_tax_id(sid))
        else {
            continue;
        };
        if last_raw_tid == Some(raw_tid) {
            continue;
        }
        last_raw_tid = Some(raw_tid);
        if let Some(admitted_tid) = cache.admit_sub_order_profile_taxon(pvtax, raw_tid) {
            admitted.push(admitted_tid);
        }
    }
    admitted.sort_unstable();
    admitted.dedup();
    ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(pvtax), &admitted, cache)
}

fn is_excluded_ortholog_taxonomy(
    meta: &pvault_storage::metadata::MetadataIndex,
    sid: SeqId,
    clade_profile: &ChainTaxonCladeProfile,
    clade_cache: &mut CladeProjectionCache,
) -> bool {
    let pvtax = meta.taxonomy().map(std::sync::Arc::as_ref);
    let raw_tid = meta.seq_tax_id(sid);
    if let Some(tid) = raw_tid
        && !clade_profile
            .classify_with_cache(pvtax, clade_cache, tid)
            .is_permitted()
    {
        return true;
    }
    if let Some(stid) = meta.species_tax_id_for_seq(sid)
        && Some(stid) != raw_tid
        && !clade_profile
            .classify_with_cache(pvtax, clade_cache, stid)
            .is_permitted()
    {
        return true;
    }
    if raw_tid.is_none()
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
pub(crate) struct BackupOrthologQueryCtx<'a> {
    pub(crate) q_bio: &'a BiophysicsSummaryDto,
    pub(crate) q_mature_len: u32,
    pub(crate) paired_tax_ids: &'a [TaxId],
    /// Verified same-protein species `TaxId` of the query (`Some` only on exact/near-exact anchors
    /// `>= 98%` ID / `>= 90%` coverage; `None` on blind or remote queries so cross-species
    /// centroids never falsely exclude valid orthologs).
    pub(crate) query_tax_id: Option<TaxId>,
    /// `true` iff the query chain itself is classified as an outer-membrane β-barrel (`OmpF`/`OmpA`),
    /// suppressing soluble 0-TM backup ortholog recommendations uniformly.
    pub(crate) query_is_omp_beta_barrel: bool,
}

/// Returns `true` iff `haystack` contains ASCII lowercase `word_lower` delimited by non-ASCII-alphanumeric
/// boundaries (preventing substring collisions such as `"porin"` inside `"cyclosporin"` / `"nucleoporin"`).
fn contains_ascii_word_ci(haystack: &str, word_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = word_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    for i in 0..=(h.len() - n.len()) {
        let matches = h[i..i + n.len()]
            .iter()
            .zip(n.iter())
            .all(|(&hb, &nb)| hb.to_ascii_lowercase() == nb);
        if !matches {
            continue;
        }
        let left_ok = i == 0 || !h[i - 1].is_ascii_alphanumeric();
        let right_idx = i + n.len();
        let right_ok = right_idx == h.len() || !h[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

/// Returns `true` iff `desc` annotates a truncated fragment entry (e.g., `UniProt` `"(Fragment)"`).
#[inline]
#[must_use]
pub(crate) fn header_indicates_fragment(desc: &str) -> bool {
    contains_ascii_word_ci(desc, "fragment")
}

/// Returns `true` iff `desc` identifies an outer-membrane β-barrel / porin protein while avoiding
/// false substring exclusions on soluble proteins (`"cyclosporin"`, `"nucleoporin"`).
#[must_use]
pub(crate) fn header_indicates_omp_beta_barrel(desc: &str) -> bool {
    let lower = desc.to_ascii_lowercase();
    if lower.contains("outer membrane")
        || lower.contains("outer-membrane")
        || lower.contains("beta-barrel")
        || lower.contains("β-barrel")
        || contains_ascii_word_ci(desc, "porin")
    {
        return true;
    }
    desc.split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | '[' | ']' | ',' | ';'))
        .any(|tok| {
            let trimmed = tok.trim();
            !trimmed.is_empty() && pvault_core::types::is_pfam_outer_membrane_beta_barrel(trimmed)
        })
}

/// Returns `true` iff candidate `sid` shares `query_tax_id` (verified same species) AND has a
/// shorter mature length than `q_mature_len` (same-species truncated fragment / shorter isoform).
fn is_same_species_truncated_candidate(
    meta: &pvault_storage::metadata::MetadataIndex,
    sid: SeqId,
    query_tax_id: Option<TaxId>,
    cand_mature_len: u32,
    q_mature_len: u32,
) -> bool {
    let Some(q_tid) = query_tax_id else {
        return false;
    };
    if cand_mature_len >= q_mature_len {
        return false;
    }
    meta.species_tax_id_for_seq(sid)
        .or_else(|| meta.seq_tax_id(sid))
        == Some(q_tid)
}

/// Returns `true` iff candidate `bio` is a pure intrinsically disordered protein (`>= 70%`
/// dimensionally homogeneous mature-to-mature SEG20 disorder fraction).
#[inline]
#[must_use]
pub(crate) fn is_pure_idp_candidate(
    bio: &BiophysicsSummaryDto,
    cand_mature_len: u32,
    raw_seq_len: usize,
) -> bool {
    let denom_len = if cand_mature_len > 0 {
        u64::from(cand_mature_len)
    } else {
        u64::try_from(raw_seq_len).unwrap_or(u64::MAX)
    };
    denom_len > 0 && u64::from(bio.longest_idr).saturating_mul(10) >= denom_len.saturating_mul(7)
}

/// Checks optional `.pdom` CSR domain annotations for `sid` (failing open cleanly when no `.pdom`
/// sidecar is attached) and returns `true` iff any family matches an outer-membrane β-barrel.
fn candidate_has_omp_beta_barrel_pdom<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    sid: SeqId,
) -> bool {
    if reader.domain_sidecar().is_none() {
        return false;
    }
    let Some(loci) =
        pvault_query::reader::lookup::collect_pdom_csr_loci_for_seq_id(reader, sid, None)
    else {
        return false;
    };
    let meta = reader.metadata();
    loci.into_iter().any(|locus| {
        pvault_core::types::FamilyId::new(locus.family_id)
            .and_then(|fid| meta.family_name(fid))
            .is_some_and(pvault_core::types::is_pfam_outer_membrane_beta_barrel)
    })
}

#[derive(Default)]
pub(crate) struct BackupOrthologCollection {
    pub(crate) orthologs: Vec<OrthologBackupDto>,
    pub(crate) top_in_paired_species: bool,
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
                sequence: Some(cand.sequence),
            }
        })
        .collect()
}
