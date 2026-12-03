//! Vault Header/Member Annotations, Compartment Hints, Ig Biology Classification, & Clade $N_{\text{eff}}$
//! (`pvault_audit::linkers_orthologs::orthologs`).

use super::pdom_projection::{
    PdomFamilySummary, is_ig_c1_set_pfam_family_name, is_ig_pfam_family_name,
    is_ig_v_set_pfam_family_name,
};
use crate::dto::ConstructDomainSpanDto;
use pvault_core::biophysics::immunoglobulin::{
    has_igg_core_hinge_motif, scan_imgt_v_domain_triads,
};
use pvault_core::types::{ClusterId, EcNumber, Residue, SeqId, SubcellularLocation};
use pvault_query::colabfold::{
    ParsedFastaChain, SynthesizedMsaBundle, lookup_header_accession_seq_id,
};
use pvault_query::prosite::MatchedCatalogMotifDto;
use pvault_query::reader::VaultConservationExt;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::colabfold::extract_bracket_tag;
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;

#[derive(Default)]
pub(crate) struct ChainVaultAnnotations {
    pub(crate) matched_accession: Option<String>,
    pub(crate) matched_seq_id: Option<u32>,
    pub(crate) cluster_id: Option<u32>,
    pub(crate) family_name: Option<String>,
    pub(crate) compartment_hints: Vec<String>,
}

fn push_unique_cofactor_hint(cofactor_hints: &mut Vec<String>, tag: String) {
    if !cofactor_hints.contains(&tag) {
        cofactor_hints.push(tag);
    }
}

pub(crate) fn extract_chain_header_annotations(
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
        push_unique_cofactor_hint(cofactor_hints, format!("EC {}", ec_num.as_str()));
    }
    if let Some(cf) = extract_bracket_tag(header_for_tags, "COFACTOR=") {
        push_unique_cofactor_hint(cofactor_hints, cf);
    }
    ec.map(|e| e.top_level_class())
}

/// Populates reviewed subcellular compartment hints for `sid` from `MetadataIndex` location
/// bitmaps, `[SUBCELL=...]` header tags, and `INV-D2-OUTER-MEMBRANE-BETA-BARREL-10` outer-membrane
/// description heuristics. Shared between `linkers_orthologs::orthologs` and `chain_eval::frames`.
pub(crate) fn populate_reviewed_compartment_hints(
    meta: &pvault_storage::metadata::MetadataIndex,
    sid: SeqId,
    desc: &str,
    compartment_hints: &mut Vec<String>,
) {
    if compartment_hints.is_empty() {
        for loc in SubcellularLocation::ALL {
            if meta.bitmap_for_location(loc).contains(sid.get()) {
                compartment_hints.push(loc.as_str().to_owned());
            }
        }
        if compartment_hints.is_empty()
            && let Some(sub) = extract_bracket_tag(desc, "SUBCELL=")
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
        let subcell_mentions_outer = extract_bracket_tag(desc, "SUBCELL=").is_some_and(|s| {
            let low = s.to_ascii_lowercase();
            low.contains("outer membrane") || low.contains("outer_membrane")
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
    populate_reviewed_compartment_hints(meta, sid, &desc, compartment_hints);
    if let Some(ec) = EcNumber::extract_from_description(&desc)
        .map(|e| e.as_str().to_owned())
        .or_else(|| extract_bracket_tag(&desc, "EC="))
    {
        push_unique_cofactor_hint(cofactor_hints, format!("EC {ec}"));
    }
    if let Some(cf) = extract_bracket_tag(&desc, "COFACTOR=") {
        push_unique_cofactor_hint(cofactor_hints, cf);
    }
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

/// Compact bitmask of unambiguous immunoglobulin metadata cues (`INV-1B-2`, `RW-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct IgAnnotationCueFlags(u8);

impl IgAnnotationCueFlags {
    const ANY_IG_V: u8 = 1 << 0;
    const VHH: u8 = 1 << 1;
    const SCFV: u8 = 1 << 2;
    const HEAVY: u8 = 1 << 3;
    const LIGHT: u8 = 1 << 4;

    fn from_cues(annotation_cues: &[Option<&str>]) -> Self {
        let mut flags = 0u8;
        for cue in annotation_cues.iter().flatten() {
            let lower = cue.to_ascii_lowercase();
            if lower.contains("binding protein") || lower.contains("receptor") {
                continue;
            }
            if contains_ascii_token(&lower, "vhh") || lower.contains("nanobody") {
                flags |= Self::ANY_IG_V | Self::VHH;
            }
            if contains_ascii_token(&lower, "scfv") || lower.contains("single-chain fv") {
                flags |= Self::ANY_IG_V | Self::SCFV;
            }
            if lower.contains("heavy chain variable")
                || lower.contains("immunoglobulin heavy")
                || lower.contains("ig heavy chain v")
            {
                flags |= Self::ANY_IG_V | Self::HEAVY;
            }
            if lower.contains("light chain variable")
                || lower.contains("immunoglobulin light")
                || lower.contains("immunoglobulin kappa")
                || lower.contains("immunoglobulin lambda")
                || lower.contains("ig kappa chain v")
                || lower.contains("ig lambda chain v")
            {
                flags |= Self::ANY_IG_V | Self::LIGHT;
            }
        }
        Self(flags)
    }

    #[inline]
    const fn has_any_ig_v(self) -> bool {
        (self.0 & Self::ANY_IG_V) != 0
    }

    #[inline]
    const fn has_vhh(self) -> bool {
        (self.0 & Self::VHH) != 0
    }

    #[inline]
    const fn has_scfv(self) -> bool {
        (self.0 & Self::SCFV) != 0
    }

    #[inline]
    const fn has_heavy(self) -> bool {
        (self.0 & Self::HEAVY) != 0
    }

    #[inline]
    const fn has_light(self) -> bool {
        (self.0 & Self::LIGHT) != 0
    }
}

/// Cohesive input context for single-authority [`classify_ig_biology_class`] (`INV-1B-2`, `RW-3`).
pub(crate) struct IgClassifyInput<'a> {
    pub(crate) pdom_summary: PdomFamilySummary,
    pub(crate) domains: &'a [ConstructDomainSpanDto],
    pub(crate) matched_motifs: &'a [MatchedCatalogMotifDto],
    pub(crate) residues: &'a [Residue],
    pub(crate) annotation_cues: &'a [Option<&'a str>],
}

/// Single-authority closed immunoglobulin biology classifier (`INV-1B-2`, `INV-W1B-IGV-PROSS-5`,
/// `RW-3`) shared across Stage 3 (`ChainEvoCrop3dContext`) and Stage 4 (`ChainBiologyClass`).
///
/// Evaluated strictly in total precedence order:
/// `None` -> `FullIgHeavy` -> `ScFv` -> `Vhh` -> `FabLight` -> `FabHeavy` -> `OtherIgDomain`.
#[must_use]
pub(crate) fn classify_ig_biology_class(
    inp: &IgClassifyInput<'_>,
) -> crate::chain_eval::IgBiologyClass {
    use crate::chain_eval::IgBiologyClass;

    let n = inp.residues.len();
    if n < 70 {
        return IgBiologyClass::None;
    }

    let mut dom_has_ig = false;
    let mut dom_v_set = 0u8;
    let mut dom_c1_set = 0u8;
    for d in inp.domains {
        if is_ig_pfam_family_name(&d.label) {
            dom_has_ig = true;
            if is_ig_v_set_pfam_family_name(&d.label) {
                dom_v_set = dom_v_set.saturating_add(1);
            } else if is_ig_c1_set_pfam_family_name(&d.label) {
                dom_c1_set = dom_c1_set.saturating_add(1);
            }
        }
    }
    let has_ps00290 = inp.matched_motifs.iter().any(|m| {
        m.id.eq_ignore_ascii_case("PS00290")
            || m.secondary_id
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("PS00290"))
    });
    let triads = scan_imgt_v_domain_triads(inp.residues);
    let cues = IgAnnotationCueFlags::from_cues(inp.annotation_cues);
    let has_authoritative_ig = inp.pdom_summary.has_ig_domain()
        || dom_has_ig
        || has_ps00290
        || triads.count() > 0
        || cues.has_any_ig_v();
    if !has_authoritative_ig {
        return IgBiologyClass::None;
    }

    let v_set_count = inp.pdom_summary.v_set_count().max(dom_v_set);
    let c1_set_count = inp.pdom_summary.c1_set_count().max(dom_c1_set);

    // 1. FullIgHeavy: strictly requires `len >= 380` and C1-set or heavy-chain antibody authority.
    let is_full_ig_heavy = n >= 380
        && (c1_set_count >= 2
            || (triads.has_heavy_fr2()
                && (c1_set_count >= 1
                    || cues.has_heavy()
                    || has_igg_core_hinge_motif(inp.residues)))
            || (n >= 400 && cues.has_heavy()));
    if is_full_ig_heavy {
        return IgBiologyClass::FullIgHeavy;
    }

    // 2. ScFv: `<= 360 aa`, zero C1-set, scFv cue or >= 2 non-VHH V-set/triad domains
    //    (guards `.pdom`-annotated tandem VHHs with `v_set_count >= 2` -> `OtherIgDomain`).
    if n <= 360
        && c1_set_count == 0
        && (cues.has_scfv()
            || (!triads.all_triads_are_vhh()
                && !cues.has_vhh()
                && (v_set_count >= 2 || triads.count() >= 2)))
    {
        return IgBiologyClass::ScFv;
    }

    // 3. Vhh: `<= 180 aa`, zero C1-set, VHH/nanobody cue or single V-triad with VHH FR2 hallmark.
    if n <= 180
        && c1_set_count == 0
        && (cues.has_vhh() || (triads.count() == 1 && triads.has_vhh_fr2_hallmark()))
    {
        return IgBiologyClass::Vhh;
    }

    // 4 & 5. FabLight / FabHeavy: strictly single-V, non-camelid-VHH subunits (`<= 1` C1-set).
    let single_non_vhh_v = triads.count() <= 1
        && v_set_count <= 1
        && c1_set_count <= 1
        && !triads.has_vhh_fr2_hallmark()
        && !cues.has_vhh();
    if single_non_vhh_v
        && (180..=285).contains(&n)
        && (cues.has_light()
            || (triads.count() == 1 && triads.has_light_fr2() && !cues.has_heavy()))
    {
        return IgBiologyClass::FabLight;
    }
    if single_non_vhh_v
        && (180..=300).contains(&n)
        && (cues.has_heavy()
            || (triads.count() == 1 && triads.has_heavy_fr2() && !cues.has_light()))
    {
        return IgBiologyClass::FabHeavy;
    }

    // 6. OtherIgDomain: tandem VHH, VHH-enzyme chimeras, standalone VH/VL, Fc-only, RTKs, Ig-CAMs.
    IgBiologyClass::OtherIgDomain
}

/// Authoritative external-evidence Ig-V / Ig-C1 detector (`INV-1B-2`, `INV-W1B-IGV-PROSS-5`,
/// `INV-SCI-EXTERNAL-ORACLE-1`): returns `true` on `.pdom` (`PF07686`/`PF07654`/`PF00047`
/// preserved pre-DOMAK), PROSITE `PS00290` (`IG_MHC`), or Lefranc (2003) IMGT V-domain triad.
/// Closed 1-byte compartment-hint classification shared by cytosolic SP gating (`INV-1B-5`,
/// `INV-S3B-COMPARTMENT-TOPOLOGY-3`) and multimer compartment-conflict detection
/// (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CompartmentHintClass {
    Empty = 1,
    PureCytoplasmic = 2,
    PureIntracellularOrganelle = 3,
    PureExtracellular = 4,
    MembraneOrSecretoryOrganelle = 5,
    MixedOrUnknown = 6,
}

const _: () = assert!(core::mem::size_of::<CompartmentHintClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CompartmentHintClass>>() == 1);

impl CompartmentHintClass {
    /// Classifies pre-parsed [`crate::chain_eval::biology::CompartmentHintFlags`] in $O(1)$
    /// bitwise operations with exact precedence:
    /// 1. `Empty` if `!flags.is_non_empty()`
    /// 2. `MembraneOrSecretoryOrganelle` if only membrane/ER/Golgi/lysosome/vacuole/endosome/exosome hints exist
    /// 3. `PureExtracellular` if only secreted/extracellular/periplasm hints exist
    /// 4. `PureCytoplasmic` if cytoplasmic/cytosolic/intracellular hints exist with zero extracellular/membrane/secretory-organelle hints (preserving nucleocytoplasmic `["Cytoplasm", "Nucleus"]` and `["intracellular"]`)
    /// 5. `PureIntracellularOrganelle` if only nucleus/mitochondrion/chloroplast/peroxisome hints exist
    /// 6. `MixedOrUnknown` otherwise.
    #[inline]
    #[must_use]
    pub(crate) const fn from_flags(
        flags: crate::chain_eval::biology::CompartmentHintFlags,
    ) -> Self {
        use crate::chain_eval::biology::CompartmentHintFlags as F;
        if !flags.is_non_empty() {
            return Self::Empty;
        }
        let has_extra = flags.contains(F::SECRETED | F::PERIPLASM);
        let has_mem = flags.contains(
            F::PLASMA_MEMBRANE
                | F::OTHER_MEMBRANE
                | F::OUTER_MEMBRANE
                | F::ER_GOLGI
                | F::LYSOSOME
                | F::SECRETORY_VESICLE_LUMEN,
        );
        let has_cyto = flags.contains(F::CYTOPLASM | F::INTRACELLULAR_EXPLICIT);
        let has_organelle =
            flags.contains(F::NUCLEUS | F::MITOCHONDRIA | F::CHLOROPLAST | F::PEROXISOME);
        if has_mem && !has_extra && !has_cyto && !has_organelle {
            Self::MembraneOrSecretoryOrganelle
        } else if has_extra && !has_mem && !has_cyto && !has_organelle {
            Self::PureExtracellular
        } else if has_cyto && !has_extra && !has_mem {
            Self::PureCytoplasmic
        } else if has_organelle && !has_extra && !has_mem {
            Self::PureIntracellularOrganelle
        } else {
            Self::MixedOrUnknown
        }
    }

    /// Classifies `hints` deterministically by delegating through [`CompartmentHintFlags`].
    #[must_use]
    pub(crate) fn classify(hints: &[String]) -> Self {
        Self::from_flags(crate::chain_eval::biology::CompartmentHintFlags::from_hint_strings(hints))
    }
}

/// Returns `true` iff `hints` confirms a cytosolic/cytoplasmic/intracellular compartment with zero
/// secretory, extracellular, membrane, or secretory-organelle-lumen hints (`INV-1B-5`,
/// `INV-S3B-COMPARTMENT-TOPOLOGY-3`).
#[inline]
#[must_use]
pub(crate) fn is_pure_cytoplasm_compartment_hint(hints: &[String]) -> bool {
    CompartmentHintClass::classify(hints) == CompartmentHintClass::PureCytoplasmic
}

#[derive(Copy, Clone)]
pub(crate) struct VaultAnnotationLookupSpec<'a> {
    pub(crate) chain: &'a ParsedFastaChain,
    pub(crate) top_hit: Option<&'a TransitiveClusterHit>,
    pub(crate) cluster_pin: crate::ClusterPin,
    pub(crate) seeded_unique_member_sid: Option<SeqId>,
    pub(crate) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(crate) filtered_seqs: Option<&'a roaring::RoaringBitmap>,
    pub(crate) header_agnostic: bool,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_annotation_member_sid(
        self,
        spec: &VaultAnnotationLookupSpec<'_>,
        hit: &TransitiveClusterHit,
    ) -> Option<SeqId> {
        let index_view = self.reader().index_view();
        let meta = self.reader().metadata();
        let sid_allowed = |sid: SeqId| spec.filtered_seqs.is_none_or(|bm| bm.contains(sid.get()));
        spec.seeded_unique_member_sid
            .filter(|&sid| {
                sid_allowed(sid) && index_view.cluster_id_for_seq(sid) == Some(hit.cluster_id)
            })
            .or_else(|| {
                spec.exact_member_anchor.and_then(|anchor| {
                    let in_cluster =
                        index_view.cluster_id_for_seq(anchor.seq_id) == Some(hit.cluster_id);
                    let guarded_wt = anchor.scope
                        == crate::ExactAnchorClusterScope::CrossClusterFragmentGuarded
                        && !spec.cluster_pin.is_user_explicit();
                    (sid_allowed(anchor.seq_id) && (in_cluster || guarded_wt))
                        .then_some(anchor.seq_id)
                })
            })
            .or_else(|| {
                (!spec.header_agnostic)
                    .then(|| lookup_header_accession_seq_id(meta, &spec.chain.header))
                    .flatten()
                    .filter(|&sid| {
                        sid_allowed(sid)
                            && index_view.cluster_id_for_seq(sid) == Some(hit.cluster_id)
                    })
            })
            .or_else(|| sid_allowed(hit.centroid_seq_id).then_some(hit.centroid_seq_id))
            .or_else(|| {
                let bm = spec.filtered_seqs?;
                let meta = index_view.cluster_meta(hit.cluster_id)?;
                bm.range(meta.seq_id_range()).next().and_then(SeqId::new)
            })
    }

    pub(crate) fn resolve_chain_vault_annotations(
        self,
        spec: &VaultAnnotationLookupSpec<'_>,
        cofactor_hints: &mut Vec<String>,
    ) -> ChainVaultAnnotations {
        let chain = spec.chain;
        let top_hit = spec.top_hit;
        let forced_cid = spec.cluster_pin.cluster_id();
        let seeded_unique_member_sid = spec.seeded_unique_member_sid;
        let exact_member_anchor = spec.exact_member_anchor;
        let header_agnostic = spec.header_agnostic;
        let meta = self.reader().metadata();
        let mut matched_accession = None;
        let mut matched_seq_id = None;
        let mut cluster_id = None;
        let mut family_name = None;
        let mut compartment_hints = Vec::new();
        if !header_agnostic {
            extract_chain_header_annotations(chain, &mut compartment_hints, cofactor_hints);
        }

        // P1-6: Minimum alignment acceptance gate before committing unanchored vault cluster/family
        // annotations, preventing 3-col 10%-id bogus matches (e.g., `ACDEFGHIKLMNPQRSTVWY * 2`)
        // from stamping a `cluster_id` / `matched_accession`.
        let top_hit_accepted = top_hit.filter(|hit| {
            let is_anchored = forced_cid.is_some()
                || exact_member_anchor.is_some()
                || seeded_unique_member_sid.is_some();
            if is_anchored {
                return true;
            }
            let aligned_cols = usize::from(hit.query_span.len_u16());
            let q_len = chain.residues.len().max(1);
            let cov_pct = aligned_cols.saturating_mul(100) / q_len;
            aligned_cols >= 15 && hit.pct_id_to_query >= 20 && cov_pct >= 20
        });

        if let Some(hit) = top_hit_accepted {
            cluster_id = Some(hit.cluster_id.get());
            family_name = self
                .reader()
                .family_for_cluster(hit.cluster_id)
                .map(|(_, name)| name.into_owned());
            if let Some(member_sid) = self.resolve_annotation_member_sid(spec, hit) {
                matched_seq_id = Some(member_sid.get());
                populate_member_vault_annotations(
                    meta,
                    member_sid,
                    &mut matched_accession,
                    &mut compartment_hints,
                    cofactor_hints,
                );
            }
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

    /// Computes `(homolog_count, neff)` strictly over the single evaluated clade or synthesized
    /// MSA sequence set that produced `neff` (`INV-W3C-HOMOLOG-NEFF-PARITY-1`), never summing
    /// unrelated supplemental `cluster_hits` into `homolog_count`.
    pub(crate) fn compute_chain_homolog_count_and_neff(
        self,
        bundle_opt: Option<&SynthesizedMsaBundle>,
        primary_cid: Option<ClusterId>,
        primary_clade_neff: Option<f32>,
        primary_clade_total_seqs: Option<usize>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (usize, f32) {
        if let Some(b) = bundle_opt {
            let count = b.member_slab.len();
            if let Some(n) = primary_clade_neff.filter(|v| v.is_finite()) {
                let raw = n.max(1.0);
                return (count, (raw * 10.0).round() / 10.0);
            }
            if b.matched_clusters.is_empty() {
                return (count, 1.0);
            }
            let best_neff = b
                .matched_clusters
                .first()
                .and_then(|hit| {
                    self.reader()
                        .compute_filtered_column_profile(hit.cluster_id, candidate_seqs)
                        .ok()
                        .map(|c| c.neff)
                })
                .unwrap_or(1.0)
                .max(1.0);
            return (count, (best_neff * 10.0).round() / 10.0);
        }
        let count = if let Some(total) = primary_clade_total_seqs {
            total
        } else if let Some(cid) = primary_cid {
            self.reader()
                .cluster_meta(cid)
                .map_or(1, |m| m.member_count as usize)
        } else {
            return (0, 1.0);
        };
        let raw_neff = primary_clade_neff
            .filter(|v| v.is_finite())
            .or_else(|| {
                primary_cid.and_then(|cid| {
                    self.reader()
                        .compute_filtered_column_profile(cid, candidate_seqs)
                        .ok()
                        .map(|c| c.neff)
                })
            })
            .unwrap_or(1.0);
        let upper = (count.min(1 << 24) as f32).max(1.0);
        let clamped = raw_neff.clamp(1.0, upper);
        (count, (clamped * 10.0).round() / 10.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::biophysics::immunoglobulin::scan_imgt_v_domain_triad_coords;

    #[test]
    fn imgt_v_domain_triad_coords_match_span_and_summary() {
        let vh = crate::tests::fixtures::parse_res(concat!(
            "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
            "LQMNSLRAEDTAVYYCSRWGGDGFYANDTWGQGTLVTVSS"
        ));
        let coords = scan_imgt_v_domain_triad_coords(&vh);
        assert_eq!(coords.len(), 1);
        let span = coords[0].construct_span().expect("valid span");
        assert_eq!(vh[coords[0].c1], Residue::C);
        assert_eq!(vh[coords[0].w], Residue::W);
        assert_eq!(vh[coords[0].y + 2], Residue::C);
        assert_eq!(usize::from(span.start_1based()), coords[0].c1 + 1);
        assert_eq!(usize::from(span.end_1based()), coords[0].y + 3);
        let summary = scan_imgt_v_domain_triads(&vh);
        assert_eq!(summary.count(), 1);
        assert!(summary.has_heavy_fr2());
        assert!(scan_imgt_v_domain_triad_coords(&[Residue::A; 120]).is_empty());
    }
}
