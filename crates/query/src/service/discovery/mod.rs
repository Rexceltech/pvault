//! Discovery, Motif Scanning, Homology Search, Epistasis & Ancestral Reconstruction Service Methods
//! (`pvault_query::service::discovery`).

mod federated;
pub(crate) mod federated_filter;

pub use federated::{
    CrossVaultDedupSet, federated_exact_fallback_domain_omission, federated_lookup,
    federated_resolve_domain_architecture, federated_search_3di_outcome_with_options,
    federated_search_3di_with_options, federated_search_3di_with_resolution_siblings,
    federated_search_homologs, federated_search_prosite, is_domain_architecture_vault,
};
pub use federated_filter::{
    EvaluatedFederatedVaults, FederatedClusterFilterPageRequest, encode_cluster_centroid_fasta,
    federated_evaluate_vault_bitmaps_with_summary, federated_explain_filter_metadata_with_mode,
    federated_export_filtered_fasta, federated_filter_clusters_with_summary,
    federated_filter_metadata_with_summary, federated_materialize_cluster_page_from_bitmaps,
    federated_materialize_filtered_cluster_page, federated_materialize_filtered_seq_page,
    federated_materialize_seq_page_from_bitmaps, validate_cluster_sort_window,
};
#[cfg(test)]
pub(crate) use federated_filter::{
    federated_explain_filter_metadata, federated_export_filtered_cluster_fasta,
};

use crate::dsl::FilterPageRequest;
use crate::prosite::PrositePattern;
use crate::reader::{
    AncestralNodeReconstruction, AsrSubstitutionModel, CentroidProfile, ClusterSelector,
    ColumnConstraint, ColumnEpistasisReport, DEFAULT_EPISTASIS_CONTACT_CUTOFF_A,
    EpistasisGatingMode, EpistasisPoolPass2Policy, GemmeBuildPolicy, HoistedColumn3dContacts,
    HoistedTableBuildPolicies, HomologSearchParams, LookupQuery,
    POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD, PooledEpistasisParams, PrecomputedPrimarySearchHits,
    PrositeScanMode, ProteinDomainArchitecture, Query3dEvidenceSource, StructuralMsaAugConfig,
    StructuralMsaAugInput, TreeAlgorithm, TreeBuildQuery, TreeLeafLimit, TreeNodeId,
    VaultConservationExt, VaultEpistasisExt, VaultLookupExt, VaultSearchExt, VaultTreeExt,
    stage_pooled_sequence_msa_with_env_vaults,
};
use crate::service::{
    AncestralNodeRequest, HomologClusterHitDto, HomologSearchDto, LookupEnrichment,
    MetadataFilterSpec, PrositeSampleHitDto, PrositeSearchDto, SearchResultWithBitmap,
    SequenceLookupRecordDto, VaultService,
};
use bytes::Bytes;
use pvault_core::prosite::{MotifTaxonScope, filter_lookup_motifs_for_taxon};
use pvault_core::types::{
    CentroidCol1, CentroidColSpan1, ClusterId, ClusterMemberRole, ConstructPos1, ConstructSpan1,
    FamilyId, Member, MemberSpan1, Percentage, Residue, SeqHash64, SeqId, TaxId,
    extract_canonical_uniprot_base_ac_norm,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{AccessionDomainQuery, CrossTableJoinKey};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

const NCBI_SUPERKINGDOM_BACTERIA: u32 = 2;
const NCBI_SUPERKINGDOM_ARCHAEA: u32 = 2_157;
const NCBI_SUPERKINGDOM_EUKARYOTA: u32 = 2_759;
const NCBI_SUPERKINGDOM_VIRUSES: u32 = 10_239;

const DISCOVERY_STAGE1C_MAX_UNIQUE_SIDS: usize = 64;
const DISCOVERY_STAGE2_CLUSTER_WINDOW: usize = 32;
const BEST_MEMBER_MAX_HITS: usize = 32;
const BEST_MEMBER_EXACT_SOA_SCAN_CAP: usize = 4_096;
const BEST_MEMBER_META_PREFILTER_CAP: usize = 4_096;
const BEST_MEMBER_DECODE_SCAN_CAP: usize = 32;
const BEST_MEMBER_RAYON_MIN_HITS: usize = 4;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ExactDiscoveryMemberMatch {
    cluster_id: ClusterId,
    seq_id: SeqId,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct BestClusterMember {
    seq_id: SeqId,
    pct_id: Percentage,
}

struct BestMemberProbeContext<'a> {
    query_residues: &'a [Residue],
    exact_sig: Option<crate::reader::lookup::ExactBiophysSignature>,
    p3d_exact_sids: Vec<SeqId>,
    active_mask: Option<&'a RoaringBitmap>,
    universe_mask: Option<&'a RoaringBitmap>,
}

impl BestMemberProbeContext<'_> {
    #[inline]
    fn is_eligible(&self, raw_sid: u32) -> bool {
        self.universe_mask.is_none_or(|u| u.contains(raw_sid))
            && self.active_mask.is_none_or(|bm| bm.contains(raw_sid))
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct BestMemberCandidateRank {
    is_exact: bool,
    exact_canonical_matches: u16,
    pct_id: u8,
    len_diff: u16,
    seq_id: SeqId,
}

impl BestMemberCandidateRank {
    #[inline]
    fn beats(self, other: Self) -> bool {
        (
            self.is_exact,
            self.exact_canonical_matches,
            self.pct_id,
            core::cmp::Reverse(self.len_diff),
            core::cmp::Reverse(self.seq_id),
        ) > (
            other.is_exact,
            other.exact_canonical_matches,
            other.pct_id,
            core::cmp::Reverse(other.len_diff),
            core::cmp::Reverse(other.seq_id),
        )
    }
}

#[inline]
fn resolve_motif_taxon_scope(
    tax_id: Option<TaxId>,
    pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> MotifTaxonScope {
    let Some(tid) = tax_id else {
        return MotifTaxonScope::Unknown;
    };
    let sk = pvtax
        .and_then(|t| t.superkingdom_tax_id(tid))
        .map_or_else(|| tid.get(), TaxId::get);
    match sk {
        NCBI_SUPERKINGDOM_EUKARYOTA => MotifTaxonScope::Eukaryota,
        NCBI_SUPERKINGDOM_BACTERIA | NCBI_SUPERKINGDOM_ARCHAEA | NCBI_SUPERKINGDOM_VIRUSES => {
            MotifTaxonScope::NonEukaryota
        }
        _ => MotifTaxonScope::Unknown,
    }
}

fn scan_lookup_motifs_for_taxon(
    poly: pvault_core::types::PolypeptideSlice<'_>,
    states_3di: Option<&[pvault_core::types::State3Di]>,
    tax_id: Option<TaxId>,
    pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
) -> Vec<crate::prosite::MatchedCatalogMotifDto<Member>> {
    let mut matched = crate::prosite::scan_sequence_motifs_in::<Member>(poly, states_3di, true);
    let scope = resolve_motif_taxon_scope(tax_id, pvtax);
    filter_lookup_motifs_for_taxon(&mut matched, scope);
    matched
}

/// Projects reconstructed backbone $C_\alpha$ coordinates (`atoms0`, aligned 1:1 with
/// `chain_residues`) onto `anchor_residues` via certified [`pvault_core::types::FrameProjection`].
#[must_use]
pub fn project_chain_ca_coords_onto_anchor(
    chain_residues: &[Residue],
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    anchor_residues: &[Residue],
) -> Option<Vec<Option<[f32; 3]>>> {
    if atoms0.len() != chain_residues.len() || anchor_residues.is_empty() {
        return None;
    }
    let proj = pvault_core::types::FrameProjection::<
        pvault_core::types::ModelAtom,
        pvault_core::types::CentroidCol,
    >::build(chain_residues, anchor_residues);
    if proj.aligned_pair_count() < 12.min(anchor_residues.len()) {
        return None;
    }
    let col_ca = (0..anchor_residues.len())
        .map(|c| {
            pvault_core::types::CentroidCol0::try_from_usize(c)
                .and_then(|col0| proj.project_back_0based(col0))
                .and_then(|atom0| atoms0.get(atom0.as_usize()))
                .map(|a| a.ca)
        })
        .collect();
    Some(col_ca)
}

/// Cohesive options bundle for [`VaultService::build_hoisted_epistasis_table_with_options`]
/// (`INV-PLMDCA-LAZY-GATE-1`, `INV-POOL-PASS2-POLICY-1`, `INV-LANE7-STAGE1-REUSE-1`).
#[derive(Copy, Clone)]
pub struct HoistedEpistasisBuildOptions<'a> {
    pub filtered_seqs: Option<&'a RoaringBitmap>,
    pub pinned_seq_id: Option<SeqId>,
    pub max_active_cols: usize,
    pub top_k: usize,
    pub precomputed_3d: Option<&'a PrecomputedCluster3d>,
    pub potts_policy: pvault_core::epistasis::PottsSolvePolicy,
    pub gemme_policy: GemmeBuildPolicy,
    pub pass2_policy: EpistasisPoolPass2Policy,
    /// Optional request-scoped Stage-1 primary-vault Pass-1 hits verified before pooling reuse
    /// (`INV-LANE7-STAGE1-REUSE-1`). Defaults to `None` (fresh search).
    pub precomputed_primary_hits: Option<PrecomputedPrimarySearchHits<'a>>,
}

impl Default for HoistedEpistasisBuildOptions<'_> {
    #[inline]
    fn default() -> Self {
        Self {
            filtered_seqs: None,
            pinned_seq_id: None,
            max_active_cols: 32,
            top_k: 16,
            precomputed_3d: None,
            potts_policy: pvault_core::epistasis::PottsSolvePolicy::ContactMfDcaOnly,
            gemme_policy: GemmeBuildPolicy::FromFlatMsaAlignedDomain,
            pass2_policy: EpistasisPoolPass2Policy::FullAdaptive,
            precomputed_primary_hits: None,
        }
    }
}

/// Resolves the highest-priority `.p3d` structure matching `anchor_residues` — first by exact
/// `SeqHash64`, then by Syncmer + Smith-Waterman homolog alignment against `.p3d`'s companion
/// `.p1d` index (`>= 40%` identity, `>= 40%` query coverage or `>= 30` aligned columns) — and
/// projects its $C_\alpha$ coordinates onto `anchor_residues` via `FrameProjection`.
#[must_use]
pub fn resolve_aligned_ca_coords_from_p3d(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    anchor_residues: &[Residue],
) -> Option<Vec<Option<[f32; 3]>>> {
    if anchor_residues.is_empty() {
        return None;
    }
    let target_len = u16::try_from(anchor_residues.len()).ok();
    let mut hash_cids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
        anchor_residues,
    )));
    if !hash_cids.is_empty() {
        hash_cids.sort_by_key(|&cid| p3d.chain_priority_key(cid, target_len));
        for cid in hash_cids.into_iter().take(4) {
            if let Ok(chain) = p3d.load_chain(cid)
                && let Ok(atoms0) = chain.ensemble.state0.reconstruct_full(&chain.residues)
                && let Some(coords) =
                    project_chain_ca_coords_onto_anchor(&chain.residues, &atoms0, anchor_residues)
            {
                return Some(coords);
            }
        }
    }

    let mut hits = p3d
        .companion_p1d()
        .search_homologous_clusters(anchor_residues, 40, None);
    hits.retain(|h| h.cov_query >= 40 || h.aln_len >= 30);
    if hits.is_empty()
        && let Some(host_bounds) = crate::reader::excised_domain_host_bounds(anchor_residues.len())
    {
        let params = HomologSearchParams {
            min_pct_id: 40,
            centroid_len_policy: crate::reader::CentroidLengthPolicy::ExplicitBounds {
                min_len: host_bounds.min_len,
                max_len: host_bounds.max_len,
            },
            ..HomologSearchParams::default()
        };
        hits = p3d
            .companion_p1d()
            .search_homologous_clusters_with_params(anchor_residues, &params);
        hits.retain(|h| h.cov_query >= crate::reader::POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT);
    }
    hits.sort_by(|a, b| {
        b.pct_id_to_query
            .cmp(&a.pct_id_to_query)
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| b.alignment_score.cmp(&a.alignment_score))
    });
    for hit in hits.into_iter().take(4) {
        if let Some(cid) = pvault_core::types::P3dChainId::new(hit.cluster_id.get())
            && let Ok(chain) = p3d.load_chain(cid)
            && let Ok(atoms0) = chain.ensemble.state0.reconstruct_full(&chain.residues)
            && let Some(coords) =
                project_chain_ca_coords_onto_anchor(&chain.residues, &atoms0, anchor_residues)
        {
            return Some(coords);
        }
    }
    None
}

/// Cached per-template 3D disorder, tertiary-contact, and globular fold authority metrics lazily
/// computed once per [`PrecomputedCluster3d`] instance (`INV-LANE2-1`).
pub struct Precomputed3dDisorderContacts {
    pub exp_z: Option<Vec<f32>>,
    pub lr_atom_mask: Vec<bool>,
    pub fold_authority: pvault_3d::GlobularFoldAuthority,
}

/// In-memory coordinate-frame provenance of a [`PrecomputedCluster3d`] relative to its backing raw
/// `.p3d` chain (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`, `P0-3a`).
///
/// Guarantees that every `PV3DCOF2` SOA consumer rebases raw chain-level ligand contact positions
/// into sliced `atoms0` space and prevents sub-range chimeric slices from aliasing unsliced full
/// chains in bare-`P3dChainId` caches.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum P3dChainSliceFrame {
    /// Unsliced full `.p3d` chain starting at raw atom index `0`.
    #[default]
    FullChain,
    /// Proper sub-range slice starting at `start_0based` inside the raw `.p3d` chain of length
    /// `unsliced_span_len`.
    Subrange {
        start_0based: u16,
        unsliced_span_len: u16,
    },
    /// Fail-closed sub-range slice whose exact start offset could not be uniquely resolved or
    /// exceeded `u16::MAX`.
    SubrangeUnresolvedOffset,
}

impl P3dChainSliceFrame {
    /// Returns `true` iff this `PrecomputedCluster3d` is a proper sub-range slice of its raw `.p3d`
    /// chain (`Subrange` or `SubrangeUnresolvedOffset`).
    #[inline]
    #[must_use]
    pub const fn is_subrange_sliced(self) -> bool {
        !matches!(self, Self::FullChain)
    }

    /// Returns the known 0-based start offset inside the raw `.p3d` chain, or `None` when the
    /// sub-range offset could not be resolved (`SubrangeUnresolvedOffset`).
    #[inline]
    #[must_use]
    pub const fn start_0based(self) -> Option<u16> {
        match self {
            Self::FullChain => Some(0),
            Self::Subrange { start_0based, .. } => Some(start_0based),
            Self::SubrangeUnresolvedOffset => None,
        }
    }
}

/// Content-addressed 128-bit identifier for a multi-chain same-frame inline/staged 3D structure
/// bundle (`INV-INLINE-SAMEFRAME-PAIRING-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SameFrameBundleId {
    lo: u64,
    hi: u64,
}

impl SameFrameBundleId {
    #[inline]
    const fn mix(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    #[inline]
    fn canonical_f32_bits(v: f32) -> u32 {
        if v == 0.0 {
            0
        } else if v.is_nan() {
            f32::NAN.to_bits()
        } else {
            v.to_bits()
        }
    }

    /// Deterministically hashes a multi-chain [`pvault_3d::pdb_ingest::ParsedInlineStructure`]
    /// into a content-addressed 128-bit bundle identity.
    #[must_use]
    pub fn from_parsed_inline_structure(
        parsed: &pvault_3d::pdb_ingest::ParsedInlineStructure,
    ) -> Self {
        let mut lo = Self::mix(0x5346_4244_4c49_0001);
        let mut hi = Self::mix(0x5346_4244_4c49_0001 ^ 0xa5a5_5a5a_f0f0_0f0f);
        let mut feed = |v: u64| {
            lo = Self::mix(lo ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15));
            hi = Self::mix(hi.rotate_left(17) ^ v.wrapping_mul(0xd6e8_feb8_6659_fd93));
        };
        let fmt_tag: u64 = match parsed.format {
            pvault_3d::pdb_ingest::StructureInputFormat::LegacyPdb => 1,
            pvault_3d::pdb_ingest::StructureInputFormat::Mmcif => 2,
        };
        feed(fmt_tag);
        feed(parsed.chains.len() as u64);
        for chain in &parsed.chains {
            feed(chain.chain_label.len() as u64);
            for &b in chain.chain_label.as_bytes() {
                feed(u64::from(b));
            }
            feed(chain.accession.len() as u64);
            for &b in chain.accession.as_bytes() {
                feed(u64::from(b));
            }
            feed(chain.residues.len() as u64);
            for &r in &chain.residues {
                feed(u64::from(r.as_u8()));
            }
            feed(chain.atoms.len() as u64);
            for atom in &chain.atoms {
                let x = u64::from(Self::canonical_f32_bits(atom.ca[0]));
                let y = u64::from(Self::canonical_f32_bits(atom.ca[1]));
                let z = u64::from(Self::canonical_f32_bits(atom.ca[2]));
                feed(x | (y << 32));
                feed(z);
            }
        }
        Self { lo, hi }
    }
}

/// Same-frame multi-chain bundle identity linking sibling chains parsed from one uploaded or
/// staged `.pdb`/`.cif` complex regardless of whether accessions follow the 4-character PDB ID
/// naming convention (`INV-INLINE-SAMEFRAME-PAIRING-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SameFrameBundleIdentity {
    pub bundle_id: SameFrameBundleId,
    pub chain_label: String,
}

struct InlineOligomerAttachment {
    context: std::sync::Arc<crate::service::structure3d::Pv3dAsm2OligomerContext>,
    content_hash: (u64, u64),
}

pub struct PrecomputedCluster3d {
    pub rep_residues: Vec<Residue>,
    pub resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D,
    pub atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    slice_frame: P3dChainSliceFrame,
    inline_oligomer: Option<InlineOligomerAttachment>,
    same_frame_bundle: Option<SameFrameBundleIdentity>,
    dssp_cache: std::sync::OnceLock<pvault_3d::dssp::DsspAssignment>,
    disorder_contacts_cache: std::sync::OnceLock<Precomputed3dDisorderContacts>,
}

impl PrecomputedCluster3d {
    #[inline]
    #[must_use]
    pub const fn new(
        rep_residues: Vec<Residue>,
        resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D,
        atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    ) -> Self {
        Self {
            rep_residues,
            resolved_3d,
            atoms0,
            slice_frame: P3dChainSliceFrame::FullChain,
            inline_oligomer: None,
            same_frame_bundle: None,
            dssp_cache: std::sync::OnceLock::new(),
            disorder_contacts_cache: std::sync::OnceLock::new(),
        }
    }

    /// Constructs an in-memory [`PrecomputedCluster3d`] from a parsed inline `.pdb`/`.cif` chain
    /// (`EnsembleResolutionSource::InlineStructure`, `p3d_chain_id() == None`, zero `.p3d` aliasing;
    /// `INV-INLINE-3D-NO-P3D-ALIAS-2`).
    #[must_use]
    pub fn from_inline_chain(chain: &pvault_3d::pdb_ingest::ParsedInlineChain) -> Self {
        let len_u16 = u16::try_from(chain.residues.len()).unwrap_or(u16::MAX);
        let full_chain_len = u16::try_from(chain.full_chain_len)
            .ok()
            .filter(|&v| v > 0)
            .or_else(|| (len_u16 > 0).then_some(len_u16));
        let span = pvault_core::types::CanonicalSpan0::from_raw(0, len_u16);
        let resolved_3d = pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::InlineStructure,
            structure_source: Some(chain.source),
            license: None,
            chain_residues: chain.residues.clone(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: chain.frame.clone(),
                variant_deltas: Vec::new(),
            },
            states_3di: Some(chain.states_3di.clone()),
            span,
            full_chain_len,
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            ref_segments: chain.ref_segments.clone(),
            seqres_n_lead: chain.seqres_n_lead,
            seqres_c_tail: chain.seqres_c_tail,
            mean_plddt: chain.mean_plddt,
            mean_b_factor: chain.mean_b_factor,
            resolution_angstroms: chain.resolution_angstroms,
            primary_accession: Some(chain.accession.clone()),
            secondary_accession: None,
            bound_cofactors: chain.bound_cofactors.clone(),
            cofactor_contact_positions: chain.cofactor_contact_positions.clone(),
            ligand_contacts: chain.ligand_contacts.clone(),
            disulfide_pairs: chain.disulfide_pairs.clone(),
            interchain_disulfide_positions: chain.interchain_disulfide_positions.clone(),
        };
        Self::new(chain.residues.clone(), resolved_3d, chain.atoms.clone())
    }

    /// Constructs an in-memory [`PrecomputedCluster3d`] for chain `self_idx` of a multi-chain
    /// parsed inline/staged structure, attaching both its [`SameFrameBundleIdentity`] and its
    /// same-frame [`crate::service::structure3d::Pv3dAsm2OligomerContext`] built from all sibling
    /// chains `j != self_idx` (`INV-INLINE-MULTICHAIN-PARTNER-SSOT-1`,
    /// `INV-PREDICTED-PARTNER-PLDDT-GUARD-2`, `INV-INLINE-SAMEFRAME-PAIRING-3`).
    ///
    /// For single-chain bundles (`all_chains.len() <= 1`), delegates cleanly to
    /// [`Self::from_inline_chain`] with zero oligomer/bundle overhead (`INV-MONOMER-ZERO-OVERHEAD-4`).
    #[must_use]
    pub fn from_inline_chain_in_bundle(
        all_chains: &[pvault_3d::pdb_ingest::ParsedInlineChain],
        self_idx: usize,
        bundle_id: SameFrameBundleId,
    ) -> Option<Self> {
        let chain = all_chains.get(self_idx)?;
        let mut pre = Self::from_inline_chain(chain);
        if all_chains.len() <= 1 {
            return Some(pre);
        }
        let self_quality = pvault_3d::PerResidue3dQuality::from_quality_q(
            chain.source.is_experimental(),
            &chain.frame.quality_q,
        );
        let self_desc = crate::service::structure3d::SameFrameSelfChain {
            atoms: &chain.atoms,
            quality: self_quality,
        };
        let partners: Vec<crate::service::structure3d::SameFramePartnerChain<'_>> = all_chains
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != self_idx)
            .map(
                |(_, sibling)| crate::service::structure3d::SameFramePartnerChain {
                    atoms: &sibling.atoms,
                    residues: &sibling.residues,
                    gap_runs: &sibling.frame.gap_runs,
                    quality: pvault_3d::PerResidue3dQuality::from_quality_q(
                        sibling.source.is_experimental(),
                        &sibling.frame.quality_q,
                    ),
                    chain_label: sibling.chain_label.as_str(),
                },
            )
            .collect();
        let max_total_residues = chain
            .atoms
            .len()
            .saturating_add(pvault_core::biophysics::pvvep::PVVEP07_MAX_PARTNER_RESIDUES);
        if let Some(ctx) = crate::service::structure3d::build_same_frame_oligomer_context(
            &self_desc,
            &partners,
            max_total_residues,
        ) {
            let content_hash = crate::service::structure3d::hash_oligomer_context_128(&ctx);
            pre.inline_oligomer = Some(InlineOligomerAttachment {
                context: std::sync::Arc::new(ctx),
                content_hash,
            });
        }
        pre.same_frame_bundle = Some(SameFrameBundleIdentity {
            bundle_id,
            chain_label: chain.chain_label.clone(),
        });
        Some(pre)
    }

    /// Returns the attached same-frame oligomer context for multi-chain inline/staged structures,
    /// or `None` for `.p3d` vault chains and single-chain uploads.
    #[inline]
    #[must_use]
    pub fn inline_oligomer_context(
        &self,
    ) -> Option<&std::sync::Arc<crate::service::structure3d::Pv3dAsm2OligomerContext>> {
        self.inline_oligomer.as_ref().map(|a| &a.context)
    }

    /// Returns the precomputed deterministic 128-bit content hash of `inline_oligomer_context()`,
    /// or `(0, 0)` when absent ($O(1)$ constant read for `ChainVepCache`, `INV-MONOMER-ZERO-OVERHEAD-4`).
    #[inline]
    #[must_use]
    pub const fn inline_oligomer_hash(&self) -> (u64, u64) {
        match self.inline_oligomer.as_ref() {
            Some(a) => a.content_hash,
            None => (0, 0),
        }
    }

    /// Returns the same-frame bundle identity for chains parsed from a multi-chain inline/staged
    /// complex, or `None` for `.p3d` vault chains and single-chain structures.
    #[inline]
    #[must_use]
    pub const fn same_frame_bundle(&self) -> Option<&SameFrameBundleIdentity> {
        self.same_frame_bundle.as_ref()
    }

    #[inline]
    #[must_use]
    pub const fn with_slice_frame(mut self, slice_frame: P3dChainSliceFrame) -> Self {
        self.slice_frame = slice_frame;
        self
    }

    #[inline]
    #[must_use]
    pub const fn slice_frame(&self) -> P3dChainSliceFrame {
        self.slice_frame
    }

    #[inline]
    #[must_use]
    pub const fn is_subrange_sliced(&self) -> bool {
        self.slice_frame.is_subrange_sliced()
    }

    /// Returns the original unsliced raw `.p3d` chain length (`unsliced_span_len` for proper
    /// sub-range slices, else `self.atoms0.len()`), preserving `TargetCompletenessTier`
    /// fusion-host awareness (`P0-3a`) across Phase A and Phase C template ranking.
    #[inline]
    #[must_use]
    pub fn unsliced_atom_len(&self) -> usize {
        match self.slice_frame {
            P3dChainSliceFrame::Subrange {
                unsliced_span_len, ..
            } => usize::from(unsliced_span_len).max(self.atoms0.len()),
            P3dChainSliceFrame::FullChain | P3dChainSliceFrame::SubrangeUnresolvedOffset => {
                self.atoms0.len()
            }
        }
    }

    /// Returns the lazily computed, thread-safe Kabsch–Sander (1983) DSSP assignment for this
    /// template (`atoms0`, gap-aware, Proline amide-H aware when `active_3d_residues.len() == atoms0.len()`).
    #[must_use]
    pub fn dssp(&self) -> &pvault_3d::dssp::DsspAssignment {
        self.dssp_cache.get_or_init(|| {
            let active_res = self.active_3d_residues();
            let res_opt = (active_res.len() == self.atoms0.len()).then_some(active_res);
            pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps(
                &self.atoms0,
                res_opt,
                &self.resolved_3d.ensemble.state0.gap_runs,
            )
        })
    }

    /// Returns the lazily computed experimental B-factor Z-scores and long-range $C_\alpha$
    /// contact mask ($|i - j| \ge 12$, $d_{C_\alpha} < 8.0\text{ \AA}$) for this template.
    #[must_use]
    pub fn disorder_contacts(&self) -> &Precomputed3dDisorderContacts {
        self.disorder_contacts_cache.get_or_init(|| {
            let quality = self.quality_track();
            let exp_z = quality.exp_bfactor_z_scores(self.atoms0.len());
            let lr_atom_mask = pvault_3d::compute_long_range_ca_contact_mask(
                &self.atoms0,
                &self.resolved_3d.ensemble.state0.gap_runs,
                quality,
                12,
                8.0,
            );
            let fold_authority = pvault_3d::classify_3d_globular_fold_authority(
                &self.atoms0,
                quality,
                exp_z.as_deref(),
                &lr_atom_mask,
            );
            Precomputed3dDisorderContacts {
                exp_z,
                lr_atom_mask,
                fold_authority,
            }
        })
    }

    #[inline]
    #[must_use]
    pub fn active_3d_residues(&self) -> &[Residue] {
        if self.resolved_3d.chain_residues.len() == self.resolved_3d.ensemble.state0.len() {
            &self.resolved_3d.chain_residues
        } else {
            &self.rep_residues
        }
    }

    /// Returns the backing `.p3d` archive `P3dChainId` when this template originated from a `.p3d`
    /// vault (`LinkedStructureVault`), or `None` for in-memory inline/staged `.pdb`/`.cif` backbones
    /// (`InlineStructure`, `INV-INLINE-3D-NO-P3D-ALIAS-2`).
    #[inline]
    #[must_use]
    pub const fn p3d_chain_id(&self) -> Option<pvault_core::types::P3dChainId> {
        match self.resolved_3d.source {
            pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault { chain_id } => {
                Some(chain_id)
            }
            pvault_storage::p3d::EnsembleResolutionSource::InlineStructure => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn quality_track(&self) -> pvault_3d::PerResidue3dQuality<'_> {
        let is_exp = self
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental);
        pvault_3d::PerResidue3dQuality::from_quality_q(
            is_exp,
            &self.resolved_3d.ensemble.state0.quality_q,
        )
    }

    #[must_use]
    pub fn pdb_entry_and_chain_id(&self) -> Option<(String, String)> {
        self.resolved_3d
            .primary_accession
            .as_deref()
            .and_then(extract_pdb_entry_and_chain_id)
            .or_else(|| {
                self.resolved_3d
                    .secondary_accession
                    .as_deref()
                    .and_then(extract_pdb_entry_and_chain_id)
            })
    }
}

fn extract_pdb_entry_and_chain_id(raw: &str) -> Option<(String, String)> {
    let trimmed = raw
        .trim()
        .strip_prefix("pdb|")
        .or_else(|| raw.trim().strip_prefix("PDB|"))
        .unwrap_or_else(|| raw.trim());
    let mut parts = trimmed.split(['_', ':', '|', '-']);
    let stem = parts.next()?.trim();
    let chain = parts.next()?.trim();
    let bytes = stem.as_bytes();
    if bytes.len() == 4
        && bytes[0].is_ascii_digit()
        && bytes[0] != b'0'
        && bytes.iter().all(u8::is_ascii_alphanumeric)
        && !chain.is_empty()
        && chain.len() <= 4
        && chain.as_bytes().iter().all(u8::is_ascii_alphanumeric)
    {
        Some((stem.to_ascii_lowercase(), chain.to_ascii_uppercase()))
    } else {
        None
    }
}

struct LookupBiophysHydrationCtx<'a> {
    soa_opt: Option<pvault_core::biophysics::SoaBiophysView<'a>>,
    cluster_seq_offsets: &'a [u32],
    curated_sp: bool,
    sp_prov: pvault_core::biophysics::SignalPeptideProvenance,
    enrichment: LookupEnrichment,
}

impl LookupBiophysHydrationCtx<'_> {
    #[inline]
    fn hydrate_for_seq(
        &self,
        poly: pvault_core::types::PolypeptideSlice<'_>,
        seq_idx: usize,
        seq_len: u16,
    ) -> pvault_core::biophysics::BiophysicsSummaryDto {
        let prefer_soa = matches!(self.enrichment, LookupEnrichment::FastSoa)
            || (poly.residues().is_empty() && seq_len > 0);
        if prefer_soa
            && let Some(ref soa) = self.soa_opt
            && let Some(dto) =
                pvault_core::biophysics::BiophysicsSummaryDto::from_soa_quantized_with_clusters(
                    soa,
                    seq_idx,
                    seq_len,
                    self.cluster_seq_offsets,
                )
        {
            return dto.with_sp_provenance(self.sp_prov);
        }
        let mut dto = crate::dsl::eval::hydrate_biophysics_for_vault_seq(
            poly,
            self.soa_opt.as_ref(),
            seq_idx,
            self.curated_sp,
        );
        // INV-W9-EXACT-VAULT-PARITY-9: Under `ExactBiophysics | WithMotifs` (never `FastSoa`,
        // zero cardinality cutoff), reconcile `Predicted`-provenance `has_signal_peptide` against
        // live terminus-aware `pvtopo01` v2 SP HMM (`<= 70 aa` N-terminal prefix, O(1)) and
        // recompute the full SP-coupled topology tuple whenever the SP verdict flips.
        if !self.curated_sp && !poly.residues().is_empty() {
            let live_sp = pvault_core::biophysics::resolve_signal_peptide_residues(
                poly,
                pvault_core::biophysics::SignalPeptideOverride::Predicted,
            )
            .has_signal_peptide;
            if live_sp != dto.has_signal_peptide {
                let live_topo = pvault_core::biophysics::eval_construct_topology_residues_with_sp(
                    poly,
                    pvault_core::biophysics::SignalPeptideOverride::Predicted,
                );
                dto.has_signal_peptide = live_topo.has_signal_peptide;
                dto.tm_helices = live_topo.tm_helices;
                dto.coiled_coils = live_topo.coiled_coils;
                dto.longest_idr = live_topo.longest_idr;
            }
        }
        dto
    }
}

impl<S: VaultStorage> VaultService<S> {
    fn collect_p3d_accession_lookup_candidates(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        raw_query: &str,
        out: &mut Vec<pvault_core::types::P3dChainId>,
    ) {
        let pa = AccessionDomainQuery::parse(raw_query);
        for probe in [pa.raw_query, pa.stem_without_range, pa.bare_accession] {
            if !probe.is_empty() {
                for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if !out.contains(&cid) {
                        out.push(cid);
                    }
                }
            }
        }
        if out.is_empty()
            && pa
                .stem_without_range
                .bytes()
                .any(|b| b.is_ascii_lowercase())
        {
            let upper = pa.stem_without_range.to_ascii_uppercase();
            for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(&upper)) {
                if !out.contains(&cid) {
                    out.push(cid);
                }
            }
        }
        if out.is_empty()
            && let Some(base_ac) =
                pvault_core::types::extract_canonical_uniprot_base_ac_norm(pa.bare_accession)
                    .or_else(|| {
                        pvault_core::types::extract_canonical_uniprot_base_ac_norm(
                            pa.stem_without_range,
                        )
                    })
        {
            for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(base_ac.as_str())) {
                if !out.contains(&cid) {
                    out.push(cid);
                }
            }
        }
        // INV-W1-NO-CHIMERA-ALIAS-2: never leak multi-entity chimeric chains or cross-entity
        // fusion partners on canonical accession / mnemonic lookups across single-vault, alias,
        // or federated `.p3d` fallbacks.
        out.retain(|&cid| p3d.chain_matches_single_entity_query(cid, &pa));
    }

    pub(super) fn resolve_p3d_lookup_candidates(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        query: LookupQuery<'_>,
    ) -> (Vec<pvault_core::types::P3dChainId>, NonZeroU32) {
        let mut candidate_chain_ids = Vec::new();
        let limit = match query {
            LookupQuery::BySequenceHash { residues, limit } => {
                candidate_chain_ids =
                    p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(residues)));
                limit
            }
            LookupQuery::ExactAccession(acc) => {
                Self::collect_p3d_accession_lookup_candidates(p3d, acc, &mut candidate_chain_ids);
                NonZeroU32::new(16).unwrap_or(NonZeroU32::MIN)
            }
            LookupQuery::AccessionStem { stem, limit }
            | LookupQuery::AccessionPrefix {
                prefix: stem,
                limit,
            } => {
                Self::collect_p3d_accession_lookup_candidates(p3d, stem, &mut candidate_chain_ids);
                limit
            }
            LookupQuery::BySeqId(_) => NonZeroU32::MIN,
        };
        (candidate_chain_ids, limit)
    }

    fn collect_same_entity_p3d_alias_stems(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        query_stem: Option<&str>,
        candidate_chain_ids: &[pvault_core::types::P3dChainId],
    ) -> Vec<String> {
        let query_base = query_stem.and_then(|q| {
            let pa = AccessionDomainQuery::parse(q);
            pvault_core::types::extract_canonical_uniprot_base_ac_norm(pa.bare_accession).or_else(
                || {
                    pvault_core::types::extract_canonical_uniprot_base_ac_norm(
                        pa.stem_without_range,
                    )
                },
            )
        });
        let query_pa = query_stem.map(AccessionDomainQuery::parse);
        let allows_alias = |candidate: &str| {
            if let Some(q_ac) = query_base
                && let Some(cand_ac) =
                    pvault_core::types::extract_canonical_uniprot_base_ac_norm(candidate)
                && cand_ac != q_ac
            {
                return false;
            }
            true
        };
        let mut alias_stems = Vec::new();
        for &cid in candidate_chain_ids {
            if let Some(ref pa) = query_pa
                && !p3d.chain_matches_single_entity_query(cid, pa)
            {
                continue;
            }
            if query_pa.is_none() && p3d.is_multi_entity_chimeric_chain(cid) {
                continue;
            }
            if let Some(sec) = p3d.secondary_accession(cid)
                && allows_alias(sec)
                && !alias_stems.iter().any(|s: &String| s == sec)
            {
                alias_stems.push(sec.to_owned());
            }
            if let Some(sid) = SeqId::new(cid.get())
                && let Ok(prim) = p3d.metadata().get_accession(sid)
                && !prim.is_empty()
                && allows_alias(&prim)
                && !alias_stems.iter().any(|s: &String| s == &prim)
            {
                alias_stems.push(prim);
            }
        }
        alias_stems
    }

    pub(super) fn load_p3d_chain_lookup_dto(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        cid: pvault_core::types::P3dChainId,
        enrichment: LookupEnrichment,
        fallback_pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
    ) -> Option<SequenceLookupRecordDto> {
        let resolved = p3d.load_chain(cid).ok()?;
        let termini = resolved.termini;
        let poly = pvault_core::types::PolypeptideSlice::with_termini(&resolved.residues, termini);
        let seq_len = resolved.span.len_u16();
        let p1d_reader = p3d.companion_p1d();
        let p1d_view = p1d_reader.index_view();
        let p1d_matches_full_chain = SeqId::new(cid.get())
            .and_then(|sid| p1d_view.seq_entry(sid))
            .is_some_and(|e| usize::from(e.seq_len) == resolved.residues.len());
        let biophysics = if p1d_matches_full_chain {
            let curated_sp = p1d_reader.has_curated_signal_peptide();
            let sp_prov = if curated_sp {
                pvault_core::biophysics::SignalPeptideProvenance::Curated
            } else {
                pvault_core::biophysics::SignalPeptideProvenance::Predicted
            };
            let ctx = LookupBiophysHydrationCtx {
                soa_opt: p1d_view.soa_biophys(),
                cluster_seq_offsets: p1d_view.clusters().seq_offsets(),
                curated_sp,
                sp_prov,
                enrichment,
            };
            ctx.hydrate_for_seq(poly, cid.get() as usize, seq_len)
        } else {
            pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(poly)
        };
        let sequence: String = resolved
            .residues
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect();
        let tax_id = resolved.tax_id.map(TaxId::get);
        let taxon_label = resolved
            .tax_id
            .map(|tid| p3d.metadata().taxon_display_label(tid));
        let matched_motifs = if enrichment.includes_motifs() {
            let pvtax = p3d
                .metadata()
                .taxonomy()
                .map(std::sync::Arc::as_ref)
                .or(fallback_pvtax);
            scan_lookup_motifs_for_taxon(poly, Some(&resolved.states_3di), resolved.tax_id, pvtax)
        } else {
            Vec::new()
        };
        let aligned_span = MemberSpan1::from_raw_1based(1, seq_len);
        let canonical_span =
            (seq_len > 0).then(|| pvault_core::types::CanonicalSpan1::from(resolved.span));
        let exact_mass =
            pvault_core::biophysics::ElementalFormula::from_residues(&resolved.residues)
                .map(pvault_core::biophysics::ElementalFormula::to_summary_dto);
        Some(SequenceLookupRecordDto {
            vault: None,
            seq_id: cid.get(),
            cluster_id: 0,
            is_centroid: true,
            accession: resolved.accession,
            description: resolved.description,
            tax_id,
            taxon_label,
            family_id: None,
            family_name: resolved.secondary_accession,
            pct_id_to_centroid: 100,
            cov_to_centroid: 100,
            seq_len,
            termini: crate::dsl::TerminiFlagsDto::from(termini),
            aligned_span,
            canonical_span,
            conf_count: u16::try_from(resolved.state_roles.len()).unwrap_or(1),
            has_3d: true,
            sequence,
            biophysics,
            exact_mass,
            matched_motifs,
        })
    }

    fn build_p3d_chain_lookup_dtos(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        candidate_chain_ids: Vec<pvault_core::types::P3dChainId>,
        limit: usize,
        enrichment: LookupEnrichment,
        fallback_pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
    ) -> Vec<SequenceLookupRecordDto> {
        candidate_chain_ids
            .into_iter()
            .take(limit)
            .filter_map(|cid| Self::load_p3d_chain_lookup_dto(p3d, cid, enrichment, fallback_pvtax))
            .collect()
    }

    /// Executes a sub-millisecond [`LookupQuery`] with explicit [`LookupEnrichment`] and maps the
    /// records to serializable [`SequenceLookupRecordDto`]s, bridging full-length precursor sequence
    /// hashes and primary/secondary `UniProt` accession aliases across the companion `.p3d` vault
    /// when `.pvault` stores domain slices (`INV-LOOKUP-FASTPATH-1`).
    pub fn lookup(
        &self,
        query: LookupQuery<'_>,
        enrichment: LookupEnrichment,
    ) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
        self.lookup_with_vault_tag(query, None, enrichment)
    }

    /// Returns `true` iff `query` is an `ExactAccession` carrying an explicit `UniProtKB` isoform
    /// suffix (`<AC>-<digits>`) so all lower-layer stem/CSR/`.p3d` fallbacks must fail closed.
    #[inline]
    pub(super) fn is_strict_isoform_exact_query(query: LookupQuery<'_>) -> bool {
        matches!(
            query,
            LookupQuery::ExactAccession(acc)
                if pvault_core::types::accession::extract_explicit_uniprot_isoform_base(acc)
                    .is_some()
        )
    }

    /// Returns `true` iff `acc` matches an exact metadata accession inside this service's active
    /// `universe_mask` (without stem, `.pdom` CSR, or `.p3d` alias fallback).
    #[must_use]
    pub fn has_exact_accession_hit(&self, acc: &str) -> bool {
        self.reader
            .metadata()
            .lookup_accession(acc)
            .is_some_and(|sid| {
                self.universe_mask
                    .as_ref()
                    .is_none_or(|m| m.contains(sid.get()))
            })
    }

    pub(super) fn lookup_with_vault_tag(
        &self,
        query: LookupQuery<'_>,
        vault_name: Option<&str>,
        enrichment: LookupEnrichment,
    ) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
        let records = self.lookup_pvault_only(query, vault_name, enrichment)?;
        if !records.is_empty() || Self::is_strict_isoform_exact_query(query) {
            return Ok(records);
        }
        if let Some(ref p3d) = self.structure_vault {
            let (candidate_chain_ids, limit) = Self::resolve_p3d_lookup_candidates(p3d, query);
            if !candidate_chain_ids.is_empty() {
                let fallback_pvtax = self
                    .reader
                    .metadata()
                    .taxonomy()
                    .map(std::sync::Arc::as_ref);
                return Ok(Self::build_p3d_chain_lookup_dtos(
                    p3d,
                    candidate_chain_ids,
                    limit.get() as usize,
                    enrichment,
                    fallback_pvtax,
                ));
            }
        }
        Ok(records)
    }

    /// Computes per-`DomainSlice`-vault omission metadata when `LookupQuery::ExactAccession(acc)`
    /// misses exact accession match and falls back to stem / `.pdom` CSR lookup (`INV-LANE-A-4`).
    ///
    /// Returns `None` on non-`DomainSlice` vaults, exact accession hits, explicit `/start-end`
    /// range queries, or when every active domain brick in this vault is already present in
    /// `records`. Counts strictly `.pvault` rows belonging to this vault (excluding `.p3d`-only
    /// synthetic fallback records) and respects `universe_mask`.
    #[must_use]
    pub fn exact_fallback_domain_omission(
        &self,
        acc: &str,
        vault_name: &str,
        match_vault_tag: bool,
        records: &[SequenceLookupRecordDto],
    ) -> Option<crate::service::ExactFallbackDomainOmission> {
        const STEM_COUNT_CAP: NonZeroU32 = match NonZeroU32::new(64) {
            Some(v) => v,
            None => unreachable!(),
        };
        if self.reader.entity_kind() != pvault_core::types::VaultEntityKind::DomainSlice {
            return None;
        }
        let trimmed = acc.trim();
        if trimmed.is_empty()
            || AccessionDomainQuery::parse(trimmed)
                .domain_range_1based
                .is_some()
            || self.reader.metadata().lookup_accession(trimmed).is_some()
        {
            return None;
        }

        let meta = self.reader.metadata();
        let mut active_sids: Vec<SeqId> = meta
            .lookup_accession_stem(trimmed, STEM_COUNT_CAP)
            .into_iter()
            .map(|(sid, _)| sid)
            .filter(|sid| self.universe_mask().is_none_or(|m| m.contains(sid.get())))
            .collect();
        if active_sids.is_empty()
            && let Some(loci) = crate::reader::lookup::collect_pdom_csr_loci_for_stem(
                self.reader.as_ref(),
                trimmed,
                &[],
                self.universe_mask(),
                crate::reader::lookup::PdomSeedLookupMode::AllowPipeScan,
            )
        {
            active_sids.extend(loci.into_iter().map(|l| l.seq_id));
        }
        active_sids.sort_unstable();
        active_sids.dedup();
        let total_domains = active_sids.len();
        if total_domains <= 1 {
            return None;
        }

        let returned_domains = records
            .iter()
            .filter(|rec| {
                if match_vault_tag
                    && !rec
                        .vault
                        .as_deref()
                        .is_some_and(|v| v.eq_ignore_ascii_case(vault_name))
                {
                    return false;
                }
                SeqId::new(rec.seq_id).is_some_and(|sid| {
                    active_sids.binary_search(&sid).is_ok()
                        && meta
                            .get_accession(sid)
                            .is_ok_and(|stored| stored == rec.accession)
                })
            })
            .count();
        if returned_domains == 0 || returned_domains >= total_domains {
            return None;
        }
        Some(crate::service::ExactFallbackDomainOmission {
            additional_domains_omitted: total_domains - returned_domains,
            total_domains,
            returned_domains,
            affected_vaults: vec![vault_name.to_owned()],
        })
    }

    /// Executes a bit-parallel PROSITE motif scan and returns both the serializable [`PrositeSearchDto`]
    /// and the matched `RoaringBitmap`.
    pub fn search_prosite_with_bitmap(
        &self,
        pattern: &str,
        filter: &MetadataFilterSpec,
        sample_limit: NonZeroU32,
    ) -> anyhow::Result<SearchResultWithBitmap<PrositeSearchDto>> {
        self.search_prosite_with_mode(pattern, filter, sample_limit, PrositeScanMode::default())
    }

    /// Executes a bit-parallel PROSITE motif scan with explicit [`PrositeScanMode`] (`CentroidFast` or `DeepClusterMembers`).
    pub fn search_prosite_with_mode(
        &self,
        pattern: &str,
        filter: &MetadataFilterSpec,
        sample_limit: NonZeroU32,
        mode: PrositeScanMode,
    ) -> anyhow::Result<SearchResultWithBitmap<PrositeSearchDto>> {
        let _budget_scope = pvault_storage::config::QueryBudgetScope::enter();
        let compiled = PrositePattern::compile(pattern)?;
        let candidate_bm = self.resolve_candidate_bitmap(filter)?;
        let hits_bm = match mode {
            PrositeScanMode::CentroidFast => self
                .reader
                .scan_centroid_seq_ids_prosite(&compiled, candidate_bm.as_ref()),
            PrositeScanMode::DeepClusterMembers => {
                let motif_preds = [(&compiled, crate::dsl::PredicatePolarity::Positive)];
                let compiled_biophys =
                    crate::dsl::eval::fused::plan::compile_biophys_and_motif_bounds_with_len(
                        &[],
                        &motif_preds,
                        &[],
                        None,
                        crate::dsl::eval::fused::plan::TopologyBoundContext {
                            curated_signal_peptide: self.reader.has_curated_signal_peptide(),
                            ..crate::dsl::eval::fused::plan::TopologyBoundContext::default()
                        },
                        Some(self.reader.column_stats()),
                    );
                let mut precomputed_cluster_count = None;
                self.eval_exact_member_biophysics_and_motifs(
                    candidate_bm.as_ref(),
                    crate::dsl::eval::fused::motif_eval::ExactMemberPass3ASpec {
                        compiled_biophys: &compiled_biophys,
                        termini_filter: crate::reader::TerminiScanFilter::FULL,
                        motif_preds: &motif_preds,
                        terminal_preds: &[],
                        tm_helices_preds: &[],
                        coiled_coils_preds: &[],
                        longest_idr_preds: &[],
                        scope: crate::dsl::eval::fused::motif_eval::ExactMotifScanScope::default(),
                    },
                    &mut precomputed_cluster_count,
                )?
            }
        };

        let sample_hits =
            self.materialize_prosite_sample_hits(&compiled, &hits_bm, filter, sample_limit, mode)?;
        let dto = PrositeSearchDto {
            pattern: pattern.to_owned(),
            matched_seq_count: hits_bm.len(),
            sample_hits,
        };
        Ok(SearchResultWithBitmap {
            dto,
            matched_bitmap: hits_bm,
        })
    }

    fn materialize_prosite_sample_hits(
        &self,
        compiled: &PrositePattern,
        hits_bm: &RoaringBitmap,
        filter: &MetadataFilterSpec,
        sample_limit: NonZeroU32,
        mode: PrositeScanMode,
    ) -> anyhow::Result<Vec<PrositeSampleHitDto>> {
        let view = self.reader.index_view();
        let soa_opt = view.soa_biophys();
        let meta_index = self.reader.metadata();
        let cap = (sample_limit.get() as usize).min(256);
        let hits_len_usize = usize::try_from(hits_bm.len()).unwrap_or(usize::MAX);
        let mut sample_hits = Vec::with_capacity(cap.min(hits_len_usize));
        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::new();
        let scan_window_limit = u16::try_from(cap).unwrap_or(256);
        let ordered_raw_ids = self.select_sorted_page_raw_ids(
            hits_bm,
            FilterPageRequest::new(0, scan_window_limit, filter.page.sort()),
        )?;
        let selected_sids: Vec<SeqId> = ordered_raw_ids
            .iter()
            .take(cap)
            .filter_map(|&raw_id| SeqId::new(raw_id))
            .collect();
        self.reader.prefetch_member_deltas(&selected_sids);
        let batch_headers = meta_index.get_headers_batch(&selected_sids);

        for (hit_idx, seq_id) in selected_sids.into_iter().enumerate() {
            let raw_id = seq_id.get();
            let termini = soa_opt
                .as_ref()
                .map_or(pvault_core::types::SequenceTermini::NONE, |soa| {
                    soa.seq_termini(raw_id as usize)
                });
            let mut motif_spans = Vec::new();
            let mut verified_member_hit = mode == PrositeScanMode::DeepClusterMembers;
            if self
                .reader
                .decode_sequence_with_cluster_cache(seq_id, &mut cluster_cache, &mut seq_scratch)
                .is_ok()
            {
                let spans = compiled.find_all_spans(
                    pvault_core::types::PolypeptideSlice::with_termini(&seq_scratch, termini),
                );
                verified_member_hit = !spans.is_empty();
                motif_spans = spans
                    .into_iter()
                    .filter_map(|s| {
                        MemberSpan1::from_raw_1based(s.start_pos.get(), s.end_pos.get())
                    })
                    .collect();
            }
            let cluster_id = view
                .cluster_id_for_seq(seq_id)
                .map(pvault_core::types::ClusterId::get);
            let (accession, description) = match batch_headers.get(hit_idx) {
                Some(Ok((acc, desc))) => (acc.clone(), desc.clone()),
                _ => (format!("seq_{raw_id}"), String::new()),
            };
            let tid_opt = meta_index.seq_tax_id(seq_id);
            let tax_id = tid_opt.map(TaxId::get);
            let taxon_label = tid_opt.map(|tid| meta_index.taxon_display_label(tid));
            let seq_len = view.seq_entry(seq_id).map_or(0, |e| e.seq_len);
            sample_hits.push(PrositeSampleHitDto {
                vault: None,
                seq_id: raw_id,
                cluster_id,
                accession,
                description,
                tax_id,
                taxon_label,
                seq_len,
                motif_spans,
                verified_member_hit,
            });
        }
        Ok(sample_hits)
    }

    /// Executes a bit-parallel PROSITE motif scan across all (or metadata-filtered) cluster centroids.
    pub fn search_prosite(
        &self,
        pattern: &str,
        filter: &MetadataFilterSpec,
        sample_limit: NonZeroU32,
    ) -> anyhow::Result<PrositeSearchDto> {
        Ok(self
            .search_prosite_with_bitmap(pattern, filter, sample_limit)?
            .dto)
    }

    /// Executes the two-stage `QueryKmerScorer` + 64-bit SWAR affine-gap DP homolog search using
    /// the canonical [`HomologSearchParams::msa_parity_default`] preset (`INV-E59-SEARCH-SSOT-1`)
    /// and returns both the [`HomologSearchDto`] and the matched member `RoaringBitmap`.
    pub fn search_homologs_with_bitmap(
        &self,
        query_seq: &str,
        min_pct_id: Percentage,
        filter: &MetadataFilterSpec,
        cluster_limit: NonZeroU32,
    ) -> anyhow::Result<SearchResultWithBitmap<HomologSearchDto>> {
        let params = HomologSearchParams::msa_parity_default().with_min_pct_id(min_pct_id.get());
        self.search_homologs_with_params(query_seq, &params, filter, cluster_limit)
    }

    /// Executes the two-stage homolog search with full [`HomologSearchParams`] (`min_cov`, `max_e_value`,
    /// `comp_bias`, `scoring_mode`).
    pub fn search_homologs_with_params(
        &self,
        query_seq: &str,
        params: &HomologSearchParams<'_>,
        filter: &MetadataFilterSpec,
        cluster_limit: NonZeroU32,
    ) -> anyhow::Result<SearchResultWithBitmap<HomologSearchDto>> {
        self.search_homologs_with_optional_seeds(query_seq, params, filter, cluster_limit, 0)
            .map(|(res, _)| res)
    }

    /// Executes homolog search and additionally returns up to `max_provenance_clusters`
    /// column-balanced [`crate::reader::TransitiveClusterHit`] alignments (with `query_to_centroid`
    /// deltas) for bounded cross-cluster handle provenance (`INV-E59-HANDLE-PROVENANCE-3`).
    pub fn search_homologs_with_provenance(
        &self,
        query_seq: &str,
        params: &HomologSearchParams<'_>,
        filter: &MetadataFilterSpec,
        cluster_limit: NonZeroU32,
        max_provenance_clusters: usize,
    ) -> anyhow::Result<(
        SearchResultWithBitmap<HomologSearchDto>,
        Vec<crate::reader::TransitiveClusterHit>,
    )> {
        self.search_homologs_core(
            query_seq,
            params,
            filter,
            cluster_limit,
            0,
            max_provenance_clusters,
        )
        .map(|(res, _, prov_hits)| (res, prov_hits))
    }

    pub(super) fn search_homologs_with_optional_seeds(
        &self,
        query_seq: &str,
        params: &HomologSearchParams<'_>,
        filter: &MetadataFilterSpec,
        cluster_limit: NonZeroU32,
        max_seeds: usize,
    ) -> anyhow::Result<(
        SearchResultWithBitmap<HomologSearchDto>,
        Vec<crate::reader::SeedCentroidEntry>,
    )> {
        self.search_homologs_core(query_seq, params, filter, cluster_limit, max_seeds, 0)
            .map(|(res, seeds, _)| (res, seeds))
    }

    fn build_matched_homolog_bitmap(
        &self,
        hits: &[crate::reader::TransitiveClusterHit],
        active_mask: Option<&roaring::RoaringBitmap>,
    ) -> (roaring::RoaringBitmap, u64) {
        let view = self.reader.index_view();
        let mut unique_clusters = roaring::RoaringBitmap::new();
        let mut total_homolog_seqs: u64 = 0;
        let mut ranges: Vec<core::ops::Range<u32>> = Vec::with_capacity(hits.len());
        for hit in hits {
            if unique_clusters.insert(hit.cluster_id.get()) {
                total_homolog_seqs = total_homolog_seqs.saturating_add(u64::from(hit.member_count));
                let r = view.cluster_seq_id_range(hit.cluster_id);
                if !r.is_empty() {
                    ranges.push(r);
                }
            }
        }
        ranges.sort_unstable_by_key(|r| r.start);

        let mut run_bm = pvault_storage::MonotonicRunBitmap::new();
        for r in ranges {
            run_bm.push_monotonic_range(r);
        }
        let mut matched_bitmap = run_bm.into_bitmap();
        if let Some(mask) = active_mask {
            matched_bitmap &= mask;
        }
        (matched_bitmap, total_homolog_seqs)
    }

    fn search_homologs_core(
        &self,
        query_seq: &str,
        params: &HomologSearchParams<'_>,
        filter: &MetadataFilterSpec,
        cluster_limit: NonZeroU32,
        max_seeds: usize,
        max_provenance_clusters: usize,
    ) -> anyhow::Result<(
        SearchResultWithBitmap<HomologSearchDto>,
        Vec<crate::reader::SeedCentroidEntry>,
        Vec<crate::reader::TransitiveClusterHit>,
    )> {
        let residues: Vec<Residue> = query_seq
            .bytes()
            .filter(|b| !b.is_ascii_whitespace() && *b != b'-')
            .map(|b| {
                Residue::from_ascii(b)
                    .ok_or_else(|| anyhow::anyhow!("Invalid amino acid character '{}'", b as char))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        if residues.is_empty() {
            anyhow::bail!("Query sequence cannot be empty");
        }

        let mut candidate_bm = self.resolve_candidate_bitmap(filter)?;
        if let (Some(bm), Some(param_cands)) = (&mut candidate_bm, params.candidate_seqs) {
            *bm &= param_cands;
        }
        let active_mask = candidate_bm.as_ref().or(params.candidate_seqs);
        let merged_params = HomologSearchParams {
            min_pct_id: params.min_pct_id,
            min_cov: params.min_cov,
            max_e_value: params.max_e_value,
            comp_bias: params.comp_bias,
            scoring_mode: params.scoring_mode,
            pass_mode: params.pass_mode,
            candidate_seqs: active_mask,
            external_seed_centroids: params.external_seed_centroids,
            centroid_len_policy: params.centroid_len_policy,
        };
        let mut hits = self
            .reader
            .search_homologous_clusters_with_params(&residues, &merged_params);
        let exact_match = self.probe_exact_member_for_discovery(&residues, &hits, active_mask);
        if let Some(exact) = exact_match {
            self.anchor_exact_member_hit(&mut hits, exact, &residues, &merged_params);
        }
        let seeds = if max_seeds > 0 {
            self.reader
                .extract_seed_centroids(&residues, &hits, max_seeds)
        } else {
            Vec::new()
        };

        let (matched_bitmap, total_homolog_seqs) =
            self.build_matched_homolog_bitmap(&hits, active_mask);

        let matched_cluster_count = hits.len();
        let cap = (cluster_limit.get() as usize).min(usize::from(crate::dsl::MAX_EXPORT_ROWS));
        let locked_exact = usize::from(
            exact_match
                .is_some_and(|em| hits.first().is_some_and(|h| h.cluster_id == em.cluster_id)),
        );

        let provenance_hits = if max_provenance_clusters > 0 {
            let mut prov = hits.clone();
            crate::reader::search::select_column_balanced_by_span(
                residues.len(),
                &mut prov,
                max_provenance_clusters,
                locked_exact,
                |h| (h.query_span, h.member_count),
            );
            prov
        } else {
            Vec::new()
        };

        crate::reader::search::select_column_balanced_by_span(
            residues.len(),
            &mut hits,
            cap,
            locked_exact,
            |h| (h.query_span, h.member_count),
        );

        let best_members =
            self.resolve_best_members_for_top_hits(&hits, &residues, exact_match, active_mask);

        let centroid_sids: Vec<SeqId> = hits.iter().map(|h| h.centroid_seq_id).collect();
        let centroid_headers = self.reader.metadata().get_headers_batch(&centroid_sids);
        let clusters: Vec<HomologClusterHitDto> = hits
            .into_iter()
            .zip(best_members)
            .zip(centroid_headers)
            .map(|((h, best_member), header_res)| {
                let exact_sid =
                    exact_match.and_then(|em| (em.cluster_id == h.cluster_id).then_some(em.seq_id));
                let centroid_header = header_res.unwrap_or_else(|_| {
                    (format!("seq_{}", h.centroid_seq_id.get()), String::new())
                });
                self.map_homolog_cluster_hit(h, exact_sid, best_member, centroid_header)
            })
            .collect();

        let dto = HomologSearchDto {
            query_len: residues.len(),
            min_pct_id: params.min_pct_id,
            matched_cluster_count,
            total_homolog_seqs,
            clusters,
        };

        Ok((
            SearchResultWithBitmap {
                dto,
                matched_bitmap,
            },
            seeds,
            provenance_hits,
        ))
    }

    /// 4-stage zero-copy exact-member cluster anchor lookup (`INV-G1-ZERO-COPY-EXACT-ANCHOR`):
    /// Stage 1a (`CentroidArena`), Stage 1b (bounded compact-vault zone scan), Stage 1c
    /// (`.p3d` `BySeqHash` + `.p3djoin` reverse bridge with mandatory byte-exact verification),
    /// and Stage 2 (`find_exact_member_in_clusters` over the top 32 candidate clusters).
    fn probe_exact_member_for_discovery(
        &self,
        residues: &[Residue],
        hits: &[crate::reader::TransitiveClusterHit],
        active_mask: Option<&RoaringBitmap>,
    ) -> Option<ExactDiscoveryMemberMatch> {
        if residues.is_empty() {
            return None;
        }
        if let Some((cluster_id, seq_id)) = self
            .reader
            .find_exact_centroid_seq_id(residues, active_mask)
        {
            return Some(ExactDiscoveryMemberMatch { cluster_id, seq_id });
        }
        if let Some((cluster_id, seq_id)) = self
            .reader
            .find_exact_member_in_compact_vault(residues, active_mask)
        {
            return Some(ExactDiscoveryMemberMatch { cluster_id, seq_id });
        }
        if let Some(m) = self.probe_exact_member_stage1c_p3d_bridge(residues, active_mask) {
            return Some(m);
        }
        if hits.is_empty() {
            return None;
        }
        let cand_cids: Vec<ClusterId> = hits
            .iter()
            .take(DISCOVERY_STAGE2_CLUSTER_WINDOW)
            .map(|h| h.cluster_id)
            .collect();
        self.reader
            .find_exact_member_in_clusters(&cand_cids, residues, active_mask)
            .map(|(cluster_id, seq_id)| ExactDiscoveryMemberMatch { cluster_id, seq_id })
    }

    fn probe_exact_member_stage1c_p3d_bridge(
        &self,
        residues: &[Residue],
        active_mask: Option<&RoaringBitmap>,
    ) -> Option<ExactDiscoveryMemberMatch> {
        let (Some(p3d), Some(join_idx)) = (self.structure_vault(), self.p3d_join_bitmaps()) else {
            return None;
        };
        let view = self.reader.index_view();
        let meta = self.reader.metadata();
        let universe = self.universe_mask();
        let seq_hash = SeqHash64::compute(residues);
        let mut cands: Vec<(bool, SeqId, ClusterId)> =
            Vec::with_capacity(DISCOVERY_STAGE1C_MAX_UNIQUE_SIDS);

        for p3d_cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash)) {
            let Some(sid) = join_idx.chain_to_seq_id.seq_id_for_chain(p3d_cid) else {
                continue;
            };
            let raw_sid = sid.get();
            if universe.is_some_and(|u| !u.contains(raw_sid))
                || active_mask.is_some_and(|bm| !bm.contains(raw_sid))
            {
                continue;
            }
            let Some(entry) = view.seq_entry(sid) else {
                continue;
            };
            if usize::from(entry.seq_len) != residues.len()
                || cands.iter().any(|&(_, prev, _)| prev == sid)
            {
                continue;
            }
            let Some(cid) = view.cluster_id_for_seq(sid) else {
                continue;
            };
            let is_non_uniprot = meta
                .get_accession(sid)
                .ok()
                .and_then(|acc| extract_canonical_uniprot_base_ac_norm(&acc))
                .is_none();
            cands.push((is_non_uniprot, sid, cid));
            if cands.len() >= DISCOVERY_STAGE1C_MAX_UNIQUE_SIDS {
                break;
            }
        }
        if cands.is_empty() {
            return None;
        }
        cands.sort_unstable();
        let mut scratch: Vec<Residue> = Vec::with_capacity(residues.len());
        let mut cluster_cache = None;
        for &(_, sid, cid) in &cands {
            if self
                .reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                .is_ok()
                && scratch.as_slice() == residues
            {
                return Some(ExactDiscoveryMemberMatch {
                    cluster_id: cid,
                    seq_id: sid,
                });
            }
        }
        None
    }

    fn anchor_exact_member_hit(
        &self,
        hits: &mut Vec<crate::reader::TransitiveClusterHit>,
        exact: ExactDiscoveryMemberMatch,
        residues: &[Residue],
        params: &HomologSearchParams<'_>,
    ) {
        if let Some(pos) = hits.iter().position(|h| h.cluster_id == exact.cluster_id) {
            if pos > 0 {
                let anchored = hits.remove(pos);
                hits.insert(0, anchored);
            }
            return;
        }
        if let Some(synth) = self.synthesize_exact_anchor_cluster_hit(exact, residues, params) {
            hits.insert(0, synth);
        }
    }

    fn synthesize_exact_anchor_cluster_hit(
        &self,
        exact: ExactDiscoveryMemberMatch,
        residues: &[Residue],
        params: &HomologSearchParams<'_>,
    ) -> Option<crate::reader::TransitiveClusterHit> {
        let view = self.reader.index_view();
        let meta = view.cluster_meta(exact.cluster_id)?;
        let centroid_seq_id = SeqId::new(meta.first_seq_id)?;
        let centroid_res = self.reader.decode_sequence(centroid_seq_id).ok()?;
        let centroid_len = meta.centroid_len;
        let q_len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX);
        let search_space = view.centroid_search_space().clamped_for_ka();

        let aln_opt = pvault_core::search::with_tls_aligner_scratch(|scratch| {
            scratch.target_aa.clear();
            scratch.target_aa.extend_from_slice(&centroid_res);
            pvault_core::search::align_query_local_sw_scratch_target(
                residues,
                pvault_core::search::SeqLocalCentroidSpec {
                    opts: pvault_core::search::SeqAlignmentOptions {
                        min_score: 0,
                        min_pct_id: 0,
                        comp_bias: params.comp_bias,
                        scoring_mode: params.scoring_mode,
                        centroid_entropy_bins: None,
                        precomputed_comp_bias: None,
                    },
                    target_comp_bias: pvault_core::search::TargetCompBiasMode::Disabled,
                    pass1_profile: None,
                },
                scratch,
            )
        });

        if let Some(aln) = aln_opt
            && let Some(lca) = aln.alignment
        {
            let ka = pvault_core::search::compute_karlin_altschul_stats_with_num_seqs(
                aln.score,
                q_len_u16,
                centroid_len,
                search_space.total_residues,
                search_space.num_clusters,
            );
            return Some(crate::reader::TransitiveClusterHit {
                cluster_id: exact.cluster_id,
                centroid_seq_id,
                alignment_score: aln.score,
                bit_score: ka.bit_score,
                e_value: ka.e_value,
                pct_id_to_query: 100,
                pct_id_aligned: aln.pct_id_aligned,
                core_pct_id: aln.core_pct_id,
                cov_query: 100,
                cov_target: aln.cov_target,
                query_span: lca.query_span,
                centroid_span: lca.target_span,
                centroid_len,
                aln_len: lca.aln_len.get(),
                matches_1d: lca.matches_1d,
                mismatches_1d: lca.mismatches_1d,
                gap_opens: lca.gap_opens,
                cigar: lca.cigar,
                member_count: meta.member_count,
                query_to_centroid: aln.query_to_centroid,
            });
        }

        Self::synthesize_exact_anchor_fallback_hit(
            exact,
            centroid_seq_id,
            &meta,
            residues,
            search_space,
        )
    }

    fn synthesize_exact_anchor_fallback_hit(
        exact: ExactDiscoveryMemberMatch,
        centroid_seq_id: SeqId,
        meta: &pvault_core::types::RawClusterMeta,
        residues: &[Residue],
        search_space: pvault_storage::format::CentroidSearchSpace,
    ) -> Option<crate::reader::TransitiveClusterHit> {
        let q_len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX);
        let centroid_len = meta.centroid_len;
        let is_centroid = exact.seq_id == centroid_seq_id;
        if is_centroid {
            let self_score: i32 = residues
                .iter()
                .map(|&r| {
                    let idx = usize::from(r.as_u8());
                    i32::from(pvault_core::blosum::BLOSUM62_SCORES[idx][idx])
                })
                .sum::<i32>()
                .max(0);
            let ka = pvault_core::search::compute_karlin_altschul_stats_with_num_seqs(
                self_score,
                q_len_u16,
                centroid_len.max(1),
                search_space.total_residues,
                search_space.num_clusters,
            );
            let q_end = ConstructPos1::new(q_len_u16.max(1))?;
            let c_end = CentroidCol1::new(centroid_len.max(1))?;
            return Some(crate::reader::TransitiveClusterHit {
                cluster_id: exact.cluster_id,
                centroid_seq_id,
                alignment_score: self_score,
                bit_score: ka.bit_score,
                e_value: ka.e_value,
                pct_id_to_query: 100,
                pct_id_aligned: 100,
                core_pct_id: 100,
                cov_query: 100,
                cov_target: 100,
                query_span: ConstructSpan1::try_new(ConstructPos1::ONE, q_end)?,
                centroid_span: CentroidColSpan1::try_new(CentroidCol1::ONE, c_end)?,
                centroid_len,
                aln_len: u32::from(q_len_u16),
                matches_1d: q_len_u16,
                mismatches_1d: 0,
                gap_opens: 0,
                cigar: format!("{q_len_u16}M"),
                member_count: meta.member_count,
                query_to_centroid: pvault_core::types::SequenceDelta {
                    start_pos: 0,
                    ops: Vec::new(),
                },
            });
        }

        // Non-centroid exact member whose centroid produced zero positive local SW alignment:
        // emit honest zero-alignment centroid statistics (never fabricate self-BLOSUM scores or
        // contradictory CIGAR strings); the hit still ranks #1 and bypasses `max_e_value` via
        // `exact_member_match == true`.
        let ka_zero = pvault_core::search::compute_karlin_altschul_stats_with_num_seqs(
            0,
            q_len_u16,
            centroid_len.max(1),
            search_space.total_residues,
            search_space.num_clusters,
        );
        Some(crate::reader::TransitiveClusterHit {
            cluster_id: exact.cluster_id,
            centroid_seq_id,
            alignment_score: 0,
            bit_score: ka_zero.bit_score,
            e_value: ka_zero.e_value,
            pct_id_to_query: 100,
            pct_id_aligned: 0,
            core_pct_id: 0,
            cov_query: 100,
            cov_target: 0,
            query_span: ConstructSpan1::try_new(ConstructPos1::ONE, ConstructPos1::ONE)?,
            centroid_span: CentroidColSpan1::try_new(CentroidCol1::ONE, CentroidCol1::ONE)?,
            centroid_len,
            aln_len: 0,
            matches_1d: 0,
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: String::new(),
            member_count: meta.member_count,
            query_to_centroid: pvault_core::types::SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
        })
    }

    fn build_best_member_probe_context<'a>(
        &'a self,
        residues: &'a [Residue],
        active_mask: Option<&'a RoaringBitmap>,
    ) -> BestMemberProbeContext<'a> {
        let universe_mask = self.universe_mask();
        let target_len = u16::try_from(residues.len()).ok();
        let exact_sig = target_len
            .filter(|&l| l > 0)
            .map(|l| crate::reader::lookup::ExactBiophysSignature::from_residues(residues, l));
        let mut p3d_exact_sids = Vec::new();
        if let (Some(tlen), Some(p3d), Some(join_idx)) =
            (target_len, self.structure_vault(), self.p3d_join_bitmaps())
            && tlen > 0
        {
            let view = self.reader.index_view();
            let seq_hash = SeqHash64::compute(residues);
            for p3d_cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash)) {
                let Some(sid) = join_idx.chain_to_seq_id.seq_id_for_chain(p3d_cid) else {
                    continue;
                };
                let raw_sid = sid.get();
                if universe_mask.is_some_and(|u| !u.contains(raw_sid))
                    || active_mask.is_some_and(|bm| !bm.contains(raw_sid))
                {
                    continue;
                }
                if view.seq_entry(sid).is_some_and(|e| e.seq_len == tlen)
                    && !p3d_exact_sids.contains(&sid)
                {
                    p3d_exact_sids.push(sid);
                    if p3d_exact_sids.len() >= DISCOVERY_STAGE1C_MAX_UNIQUE_SIDS {
                        break;
                    }
                }
            }
            p3d_exact_sids.sort_unstable();
        }
        BestMemberProbeContext {
            query_residues: residues,
            exact_sig,
            p3d_exact_sids,
            active_mask,
            universe_mask,
        }
    }

    fn resolve_best_members_for_top_hits(
        &self,
        hits: &[crate::reader::TransitiveClusterHit],
        residues: &[Residue],
        exact_match: Option<ExactDiscoveryMemberMatch>,
        active_mask: Option<&RoaringBitmap>,
    ) -> Vec<Option<BestClusterMember>> {
        if hits.is_empty() || residues.is_empty() {
            return vec![None; hits.len()];
        }
        let probe_len = hits.len().min(BEST_MEMBER_MAX_HITS);
        let ctx = self.build_best_member_probe_context(residues, active_mask);
        let mut out: Vec<Option<BestClusterMember>> = if probe_len >= BEST_MEMBER_RAYON_MIN_HITS {
            hits[..probe_len]
                .par_iter()
                .map(|h| {
                    let exact_sid = exact_match
                        .and_then(|em| (em.cluster_id == h.cluster_id).then_some(em.seq_id));
                    self.resolve_best_member_for_hit(h, exact_sid, &ctx)
                })
                .collect()
        } else {
            hits[..probe_len]
                .iter()
                .map(|h| {
                    let exact_sid = exact_match
                        .and_then(|em| (em.cluster_id == h.cluster_id).then_some(em.seq_id));
                    self.resolve_best_member_for_hit(h, exact_sid, &ctx)
                })
                .collect()
        };
        out.resize(hits.len(), None);
        out
    }

    fn probe_exact_non_centroid_in_cluster(
        &self,
        h: &crate::reader::TransitiveClusterHit,
        meta: &pvault_core::types::RawClusterMeta,
        ctx: &BestMemberProbeContext<'_>,
    ) -> Option<SeqId> {
        let seq_range = meta.seq_id_range();
        let start_id = meta.first_seq_id.saturating_add(1);
        if start_id >= seq_range.end {
            return None;
        }
        // Stage 1b: O(log K) .p3d BySeqHash + .p3djoin candidate check with mandatory byte verification.
        if !ctx.p3d_exact_sids.is_empty() {
            let pos = ctx
                .p3d_exact_sids
                .partition_point(|sid| sid.get() < start_id);
            for &sid in &ctx.p3d_exact_sids[pos..] {
                if sid.get() >= seq_range.end {
                    break;
                }
                if self.reader.decode_sequence(sid).ok().as_deref() == Some(ctx.query_residues) {
                    return Some(sid);
                }
            }
        }
        // Stage 1c: O(1) ClusterBiophysZone gate + bounded SoA biophysics exact scan.
        let sig = ctx.exact_sig?;
        let view = self.reader.index_view();
        let soa = view.soa_biophys()?;
        let curated_sp = self.reader.has_curated_signal_peptide();
        let termini_zone = soa.cluster_termini_zone(h.cluster_id.get() as usize);
        if let Some(zone) = view.cluster_biophys_zone(h.cluster_id)
            && !sig.zone_contains(&zone, termini_zone, curated_sp)
        {
            return None;
        }
        let mut scanned = 0usize;
        for raw_id in start_id..seq_range.end {
            if !ctx.is_eligible(raw_id) {
                continue;
            }
            scanned += 1;
            if scanned > BEST_MEMBER_EXACT_SOA_SCAN_CAP {
                break;
            }
            if !sig.matches_soa_member(&soa, raw_id as usize, curated_sp) {
                continue;
            }
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            if view
                .seq_entry_in_cluster(h.cluster_id, meta.first_seq_id, sid)
                .is_some_and(|e| e.seq_len == sig.target_len)
                && self.reader.decode_sequence(sid).ok().as_deref() == Some(ctx.query_residues)
            {
                return Some(sid);
            }
        }
        None
    }

    fn collect_best_member_stage2_candidates(
        &self,
        h: &crate::reader::TransitiveClusterHit,
        meta: &pvault_core::types::RawClusterMeta,
        ctx: &BestMemberProbeContext<'_>,
        centroid_eligible: bool,
        centroid_matches: usize,
    ) -> Vec<(usize, u8, u32, u16)> {
        let view = self.reader.index_view();
        let q_len = ctx.query_residues.len();
        let start_id = meta.first_seq_id.saturating_add(1);
        let end_id = meta.seq_id_range().end;
        let mut cands: Vec<(usize, u8, u32, u16)> = Vec::new();
        let mut inspected = 0usize;

        for raw_id in start_id..end_id {
            if !ctx.is_eligible(raw_id) {
                continue;
            }
            inspected += 1;
            if inspected > BEST_MEMBER_META_PREFILTER_CAP {
                break;
            }
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(entry) = view.seq_entry_in_cluster(h.cluster_id, meta.first_seq_id, sid)
            else {
                continue;
            };
            if centroid_eligible {
                if usize::from(entry.seq_len) <= centroid_matches {
                    continue;
                }
                if entry.pct_id_to_centroid == 100
                    && entry.cov_to_centroid == 100
                    && entry.seq_len == h.centroid_len
                {
                    continue;
                }
            }
            let len_delta_pct = usize::from(entry.seq_len)
                .abs_diff(q_len)
                .saturating_mul(100)
                / q_len.max(1);
            let id_delta = entry.pct_id_to_centroid.abs_diff(h.pct_id_to_query);
            cands.push((len_delta_pct, id_delta, raw_id, entry.seq_len));
        }
        if cands.len() > BEST_MEMBER_DECODE_SCAN_CAP {
            cands.select_nth_unstable(BEST_MEMBER_DECODE_SCAN_CAP);
            cands.truncate(BEST_MEMBER_DECODE_SCAN_CAP);
        }
        cands.sort_unstable();
        cands
    }

    fn resolve_best_member_for_hit(
        &self,
        h: &crate::reader::TransitiveClusterHit,
        exact_sid: Option<SeqId>,
        ctx: &BestMemberProbeContext<'_>,
    ) -> Option<BestClusterMember> {
        // Stage 1a: unconditional short-circuit for already-verified exact discovery matches
        // (including synthesized exact-anchor hits whose `h.pct_id_to_query` was set to 100).
        if let Some(sid) = exact_sid {
            return (sid != h.centroid_seq_id).then_some(BestClusterMember {
                seq_id: sid,
                pct_id: Percentage::FULL,
            });
        }
        let view = self.reader.index_view();
        let meta = view.cluster_meta(h.cluster_id)?;
        if meta.member_count <= 1 || ctx.query_residues.is_empty() {
            return None;
        }
        let centroid_eligible = ctx.is_eligible(h.centroid_seq_id.get());
        if centroid_eligible && h.pct_id_to_query >= 100 && h.cov_query >= 100 {
            return None;
        }
        if let Some(sid) = self.probe_exact_non_centroid_in_cluster(h, &meta, ctx) {
            return Some(BestClusterMember {
                seq_id: sid,
                pct_id: Percentage::FULL,
            });
        }
        if centroid_eligible && h.pct_id_to_query >= 100 {
            return None;
        }
        self.scan_stage2_best_member(h, &meta, ctx, centroid_eligible)
    }

    fn scan_stage2_best_member(
        &self,
        h: &crate::reader::TransitiveClusterHit,
        meta: &pvault_core::types::RawClusterMeta,
        ctx: &BestMemberProbeContext<'_>,
        centroid_eligible: bool,
    ) -> Option<BestClusterMember> {
        let q_len = ctx.query_residues.len();
        let centroid_matches = usize::from(h.matches_1d);
        let cands = self.collect_best_member_stage2_candidates(
            h,
            meta,
            ctx,
            centroid_eligible,
            centroid_matches,
        );
        if cands.is_empty() {
            return None;
        }

        let extent = meta.delta_extent()?;
        let profile = self.reader.unpack_centroid_profile(h.cluster_id).ok()?;
        let block_bytes = self.reader.storage().fetch_extent(extent).ok()?;
        let tctx = crate::reader::TransitiveQueryContext {
            cluster_id: h.cluster_id,
            meta,
            profile: &profile,
            query: ctx.query_residues,
            q_to_c: &h.query_to_centroid,
            block_bytes: &block_bytes,
        };

        let hit_is_query_len_scaled = h.pct_id_to_query < h.pct_id_aligned
            || q_len > usize::from(h.centroid_len).saturating_mul(2);
        let centroid_comparable_pct_id = if hit_is_query_len_scaled {
            u8::try_from((centroid_matches.saturating_mul(100) / q_len).min(100))
                .unwrap_or(100)
                .max(h.pct_id_to_query)
        } else {
            h.pct_id_to_query
        };
        let q_len_u16 = u16::try_from(q_len).unwrap_or(u16::MAX);
        let mut a3m_buf = Vec::with_capacity(q_len.saturating_add(64));
        let mut best: Option<BestMemberCandidateRank> = None;

        for (_, _, raw_id, seq_len) in cands {
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            a3m_buf.clear();
            if self
                .reader
                .project_member_to_query_a3m_into(&tctx, sid, None, &mut a3m_buf)
                .is_err()
            {
                continue;
            }
            let metrics = pvault_core::search::compute_projected_a3m_metrics(
                ctx.query_residues,
                &a3m_buf,
                None,
            );
            let matches_usize = usize::from(metrics.exact_canonical_matches);
            let is_exact = matches_usize == q_len
                && usize::from(seq_len) == q_len
                && !a3m_buf.iter().any(u8::is_ascii_lowercase);
            let member_pct_id = if is_exact {
                100
            } else if hit_is_query_len_scaled || q_len > usize::from(seq_len).saturating_mul(2) {
                u8::try_from((matches_usize.saturating_mul(100) / q_len).min(100)).unwrap_or(100)
            } else {
                metrics.qid
            };
            let qualifies = if centroid_eligible {
                matches_usize > centroid_matches && member_pct_id > centroid_comparable_pct_id
            } else {
                metrics.exact_canonical_matches > 0
            };
            if !qualifies {
                continue;
            }
            let cand_rank = BestMemberCandidateRank {
                is_exact,
                exact_canonical_matches: metrics.exact_canonical_matches,
                pct_id: member_pct_id,
                len_diff: seq_len.abs_diff(q_len_u16),
                seq_id: sid,
            };
            if best.is_none_or(|prev| cand_rank.beats(prev)) {
                best = Some(cand_rank);
                if is_exact {
                    break;
                }
            }
        }

        best.map(|b| BestClusterMember {
            seq_id: b.seq_id,
            pct_id: Percentage::clamped(b.pct_id),
        })
    }

    fn map_homolog_cluster_hit(
        &self,
        h: crate::reader::TransitiveClusterHit,
        exact_member_sid: Option<SeqId>,
        best_member: Option<BestClusterMember>,
        (centroid_accession, centroid_description): (String, String),
    ) -> HomologClusterHitDto {
        let meta_index = self.reader.metadata();
        let family_name = self
            .reader
            .explicit_family_for_cluster(h.cluster_id)
            .map(|(_, name)| name.into_owned());
        let tid_opt = meta_index.seq_tax_id(h.centroid_seq_id);
        let centroid_tax_id = tid_opt.map(TaxId::get);
        let centroid_taxon_label = tid_opt.map(|tid| meta_index.taxon_display_label(tid));
        let has_3d = self.cluster_has_3d(h.cluster_id);
        let (
            exact_member_match,
            exact_member_seq_id,
            exact_member_accession,
            pct_id_to_query,
            cov_query,
        ) = if let Some(sid) = exact_member_sid {
            let acc = if sid == h.centroid_seq_id {
                centroid_accession.clone()
            } else {
                meta_index
                    .get_accession(sid)
                    .unwrap_or_else(|_| format!("seq_{}", sid.get()))
            };
            (true, Some(sid.get()), Some(acc), 100, 100)
        } else {
            (false, None, None, h.pct_id_to_query, h.cov_query)
        };
        let (best_member_seq_id, best_member_accession, best_member_pct_id) =
            if let Some(bm) = best_member {
                let acc = if exact_member_sid == Some(bm.seq_id) {
                    exact_member_accession
                        .clone()
                        .unwrap_or_else(|| format!("seq_{}", bm.seq_id.get()))
                } else {
                    meta_index
                        .get_accession(bm.seq_id)
                        .unwrap_or_else(|_| format!("seq_{}", bm.seq_id.get()))
                };
                (Some(bm.seq_id.get()), Some(acc), Some(bm.pct_id.get()))
            } else {
                (None, None, None)
            };
        HomologClusterHitDto {
            vault: None,
            cluster_id: h.cluster_id.get(),
            family_name,
            centroid_seq_id: h.centroid_seq_id.get(),
            centroid_accession,
            centroid_description,
            centroid_tax_id,
            centroid_taxon_label,
            alignment_score: h.alignment_score,
            bit_score: h.bit_score,
            e_value: h.e_value,
            pct_id_to_query,
            pct_id_aligned: h.pct_id_aligned,
            core_pct_id: h.core_pct_id,
            cov_query,
            cov_target: h.cov_target,
            query_span: h.query_span,
            centroid_span: h.centroid_span,
            centroid_len: h.centroid_len,
            aln_len: h.aln_len,
            matches_1d: h.matches_1d,
            mismatches_1d: h.mismatches_1d,
            gap_opens: h.gap_opens,
            cigar: h.cigar,
            member_count: h.member_count,
            has_3d,
            exact_member_match,
            exact_member_seq_id,
            exact_member_accession,
            best_member_seq_id,
            best_member_accession,
            best_member_pct_id,
        }
    }

    /// Executes the two-stage `QueryKmerScorer` + 64-bit SWAR affine-gap DP homolog search.
    pub fn search_homologs(
        &self,
        query_seq: &str,
        min_pct_id: Percentage,
        filter: &MetadataFilterSpec,
        cluster_limit: NonZeroU32,
    ) -> anyhow::Result<HomologSearchDto> {
        Ok(self
            .search_homologs_with_bitmap(query_seq, min_pct_id, filter, cluster_limit)?
            .dto)
    }

    /// Computes 1D co-evolutionary epistasis (`MI` & APC-corrected `MI_APC`) across the top active
    /// columns of `selector`, annotating 3D $C_\alpha - C_\alpha$ distances when available.
    pub fn compute_column_epistasis(
        &self,
        selector: ClusterSelector<'_>,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
    ) -> anyhow::Result<ColumnEpistasisReport> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        let mut report = self.reader.compute_column_epistasis(
            cluster_id,
            filtered_seqs,
            max_active_cols,
            top_k,
        )?;
        if let Ok(profile) = self.reader.unpack_centroid_profile(cluster_id)
            && let Some(ca_coords) =
                self.extract_cluster_centroid_ca_coords(cluster_id, &profile.residues)
        {
            Self::annotate_coupling_3d_distances(&mut report, &ca_coords);
        }
        Ok(report)
    }

    /// Builds a cache-resident [`crate::reader::HoistedClusterEpistasisTable`] alongside its
    /// [`crate::reader::CladeConservationProfile`] in a single pass (`RM-43` / `INV-EPISTASIS-1024-CONTACT-APC-1`).
    pub fn build_hoisted_epistasis_table_with_clade(
        &self,
        selector: ClusterSelector<'_>,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
    ) -> anyhow::Result<(
        crate::reader::CladeConservationProfile,
        crate::reader::HoistedClusterEpistasisTable,
    )> {
        self.build_hoisted_epistasis_table_with_clade_and_policy(
            selector,
            filtered_seqs,
            max_active_cols,
            top_k,
            pvault_core::epistasis::PottsSolvePolicy::ContactMfDcaOnly,
        )
    }

    /// Builds a cache-resident [`crate::reader::HoistedClusterEpistasisTable`] alongside its
    /// [`crate::reader::CladeConservationProfile`] with an explicit [`pvault_core::epistasis::PottsSolvePolicy`],
    /// preserving cluster-linked `.p3d` template resolution (`INV-PLMDCA-LAZY-GATE-1`).
    pub fn build_hoisted_epistasis_table_with_clade_and_policy(
        &self,
        selector: ClusterSelector<'_>,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
        potts_policy: pvault_core::epistasis::PottsSolvePolicy,
    ) -> anyhow::Result<(
        crate::reader::CladeConservationProfile,
        crate::reader::HoistedClusterEpistasisTable,
    )> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        let precomputed_3d = self.resolve_precomputed_cluster_3d(cluster_id);
        self.build_hoisted_epistasis_table_with_options(
            cluster_id,
            HoistedEpistasisBuildOptions {
                filtered_seqs,
                max_active_cols,
                top_k,
                precomputed_3d: precomputed_3d.as_ref(),
                potts_policy,
                ..HoistedEpistasisBuildOptions::default()
            },
        )
    }

    pub fn build_hoisted_epistasis_table_with_clade_and_given_3d(
        &self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
        precomputed_3d: Option<&PrecomputedCluster3d>,
    ) -> anyhow::Result<(
        crate::reader::CladeConservationProfile,
        crate::reader::HoistedClusterEpistasisTable,
    )> {
        self.build_hoisted_epistasis_table_with_options(
            cluster_id,
            HoistedEpistasisBuildOptions {
                filtered_seqs,
                max_active_cols,
                top_k,
                precomputed_3d,
                ..HoistedEpistasisBuildOptions::default()
            },
        )
    }

    fn query_3d_source_from_precomputed(
        precomputed_3d: Option<&PrecomputedCluster3d>,
    ) -> Query3dEvidenceSource<'_> {
        match precomputed_3d {
            Some(pre) => {
                Query3dEvidenceSource::Precomputed(crate::reader::Query3dStructureEvidence {
                    residues: std::borrow::Cow::Borrowed(pre.active_3d_residues()),
                    atoms0: std::borrow::Cow::Borrowed(&pre.atoms0),
                    gap_runs: std::borrow::Cow::Borrowed(&pre.resolved_3d.ensemble.state0.gap_runs),
                    quality_q: std::borrow::Cow::Borrowed(
                        &pre.resolved_3d.ensemble.state0.quality_q,
                    ),
                    is_experimental: pre
                        .resolved_3d
                        .structure_source
                        .is_some_and(pvault_core::types::StructureSource::is_experimental),
                    precomputed_3di: pre
                        .resolved_3d
                        .states_3di
                        .as_deref()
                        .map(std::borrow::Cow::Borrowed),
                })
            }
            None => Query3dEvidenceSource::LazyResolveFromP3d,
        }
    }

    /// Builds a clade profile and hoisted epistasis table with cohesive
    /// [`HoistedEpistasisBuildOptions`] (`INV-PLMDCA-LAZY-GATE-1`, `INV-POOL-PASS2-POLICY-1`).
    pub fn build_hoisted_epistasis_table_with_options(
        &self,
        cluster_id: ClusterId,
        options: HoistedEpistasisBuildOptions<'_>,
    ) -> anyhow::Result<(
        crate::reader::CladeConservationProfile,
        crate::reader::HoistedClusterEpistasisTable,
    )> {
        let mut clade = self
            .reader
            .compute_filtered_column_profile(cluster_id, options.filtered_seqs)?;
        let candidate_top_k = if options.precomputed_3d.is_some() || self.structure_vault.is_some()
        {
            options.top_k.saturating_mul(8).max(64)
        } else {
            options.top_k
        };

        // Shallow-cluster gate (`INV-PERF-APC-1`): attempt pooling BEFORE building the primary
        // hoisted table so shallow clusters (`neff < 100.0`) do not build & discard a primary table.
        let mut hoisted_opt: Option<crate::reader::HoistedClusterEpistasisTable> = None;
        let mut pooled_3d_ca: Option<Vec<Option<[f32; 3]>>> = None;
        if clade.neff < POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD {
            let scoped_filter: Option<RoaringBitmap> =
                match (options.filtered_seqs, self.universe_mask()) {
                    (Some(f), Some(u)) => Some(f & u),
                    (Some(f), None) => Some(f.clone()),
                    (None, Some(u)) => Some(u.clone()),
                    (None, None) => None,
                };
            let pool_params = PooledEpistasisParams {
                primary_cluster_id: Some(cluster_id),
                filtered_seqs: scoped_filter.as_ref(),
                pinned_seq_id: options.pinned_seq_id,
                max_active_cols: options.max_active_cols,
                top_k: candidate_top_k,
                apc_init: pvault_core::epistasis::ApcMiInitMode::DeferUntilGatingResolved,
                potts_policy: options.potts_policy,
                gemme_policy: options.gemme_policy,
                pass2_policy: options.pass2_policy,
                precomputed_primary_hits: options.precomputed_primary_hits,
                ..PooledEpistasisParams::default()
            };
            let env_refs: Vec<&crate::reader::VaultReader<S>> =
                self.env_vaults.iter().map(std::sync::Arc::as_ref).collect();
            if let Some(staged) = stage_pooled_sequence_msa_with_env_vaults(
                &self.reader,
                &env_refs,
                &clade.centroid_residues,
                &pool_params,
            ) {
                // Match `INV-POOL-PASS2-POLICY-1` (`FullAdaptive` or escalated `AdaptiveShallow*`):
                // fast `Pass1Only` and Pass-1-satisfied `AdaptiveShallow*` skip multi-stage 3Di
                // retrieval (`0.00 ms` overhead), while `FullAdaptive` and shallow-escalated
                // pools run conditional `RM-161` strictly when `seq_neff < 30`.
                let struct_aug = staged
                    .allows_3di_augmentation()
                    .then_some(self.structure_vault.as_deref())
                    .flatten()
                    .map(|p3d| StructuralMsaAugInput {
                        p3d,
                        query_3d: Self::query_3d_source_from_precomputed(options.precomputed_3d),
                        config: StructuralMsaAugConfig::default(),
                    });
                if let Some(pooled) =
                    staged.finalize_if_improves_over(clade.neff, struct_aug.as_ref())
                {
                    clade = pooled.clade_profile;
                    hoisted_opt = Some(pooled.hoisted);
                    pooled_3d_ca = pooled.resolved_3d_ca_coords;
                }
            }
        }
        let mut hoisted = match hoisted_opt {
            Some(h) => h,
            None => self.reader.build_hoisted_epistasis_table_with_policies(
                crate::reader::HoistedTableBuildSpec {
                    cluster_id,
                    clade_profile: &clade,
                    filtered_seqs: options.filtered_seqs,
                    pinned_seq_id: options.pinned_seq_id,
                    epistasis_report: None,
                    max_active_cols: options.max_active_cols,
                    top_k: candidate_top_k,
                    apc_init: pvault_core::epistasis::ApcMiInitMode::DeferUntilGatingResolved,
                },
                HoistedTableBuildPolicies {
                    potts_scope: pvault_core::epistasis::PottsColumnScope::FullOccupancyFiltered,
                    potts_policy: options.potts_policy,
                    gemme_policy: options.gemme_policy,
                },
            )?,
        };

        self.finalize_hoisted_3d_gating_and_apc(
            &mut hoisted,
            options.top_k,
            options.precomputed_3d,
            pooled_3d_ca,
        );
        Ok((clade, hoisted))
    }

    fn finalize_hoisted_3d_gating_and_apc(
        &self,
        hoisted: &mut crate::reader::HoistedClusterEpistasisTable,
        top_k: usize,
        precomputed_3d: Option<&PrecomputedCluster3d>,
        pooled_3d_ca: Option<Vec<Option<[f32; 3]>>>,
    ) {
        let ca_coords = precomputed_3d
            .and_then(|p3d_ctx| {
                Self::extract_centroid_ca_coords_from_3d(p3d_ctx, &hoisted.centroid_residues)
            })
            .or(pooled_3d_ca)
            .or_else(|| {
                self.structure_vault.as_deref().and_then(|p3d| {
                    resolve_aligned_ca_coords_from_p3d(p3d, &hoisted.centroid_residues)
                })
            });
        if let Some(ca_coords) = ca_coords {
            Self::annotate_coupling_3d_distances(&mut hoisted.epistasis_report, &ca_coords);
            Self::apply_3d_contact_gating_or_fallback(hoisted, &ca_coords);
        }
        hoisted.ensure_apc_background_computed();
        hoisted.epistasis_report.top_couplings.truncate(top_k);
    }

    pub fn apply_3d_contact_gating_or_fallback(
        hoisted: &mut crate::reader::HoistedClusterEpistasisTable,
        ca_coords: &[Option<[f32; 3]>],
    ) {
        let contacts =
            HoistedColumn3dContacts::from_ca_coords(ca_coords, DEFAULT_EPISTASIS_CONTACT_CUTOFF_A);
        if contacts.neighbors.is_empty() {
            return;
        }
        let frame = hoisted.epistasis_report.coordinate_frame;
        let gated_couplings: Vec<_> = hoisted
            .epistasis_report
            .top_couplings
            .iter()
            .filter(|c| {
                c.col_i
                    .as_centroid_col0(frame)
                    .zip(c.col_j.as_centroid_col0(frame))
                    .is_some_and(|(ci, cj)| contacts.are_contacting(ci.as_usize(), cj.as_usize()))
            })
            .copied()
            .collect();
        if hoisted.epistasis_report.top_couplings.is_empty() || !gated_couplings.is_empty() {
            hoisted.epistasis_report.top_couplings = gated_couplings;
            hoisted.gating_mode = EpistasisGatingMode::Contact3dGated;
            hoisted.contacts_3d = Some(contacts);
            hoisted.clear_apc_background();
        }
    }

    fn loaded_chain_into_precomputed(
        chain: pvault_storage::p3d::ResolvedP3dChain,
    ) -> Option<PrecomputedCluster3d> {
        let atoms0 = chain
            .ensemble
            .state0
            .reconstruct_full(&chain.residues)
            .ok()?;
        let (bound_cofactors, cofactor_contact_positions) =
            crate::service::structure3d::filter_biological_cofactors(
                chain.bound_cofactors,
                chain.cofactor_contact_positions,
            );
        let resolved_3d = pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: chain.chain_id,
            },
            structure_source: Some(chain.source),
            license: Some(chain.license),
            chain_residues: chain.residues.clone(),
            ensemble: chain.ensemble,
            states_3di: Some(chain.states_3di),
            span: Some(chain.span),
            full_chain_len: Some(chain.full_chain_len),
            termini: chain.termini,
            ref_segments: chain.ref_segments,
            seqres_n_lead: chain.seqres_n_lead,
            seqres_c_tail: chain.seqres_c_tail,
            mean_plddt: chain.mean_plddt,
            mean_b_factor: chain.mean_b_factor,
            resolution_angstroms: chain
                .resolution
                .map(pvault_core::types::ExperimentalResolution::angstroms),
            primary_accession: Some(chain.accession),
            secondary_accession: chain.secondary_accession,
            bound_cofactors,
            cofactor_contact_positions,
            ligand_contacts: chain.ligand_contacts,
            disulfide_pairs: chain.disulfide_pairs,
            interchain_disulfide_positions: chain.interchain_disulfide_positions,
        };
        Some(PrecomputedCluster3d::new(
            chain.residues,
            resolved_3d,
            atoms0,
        ))
    }

    /// Resolves the authoritative [`P3dChainSliceFrame`] for a loaded `PrecomputedCluster3d` against
    /// `p3d` in $O(1)$ on unsliced chains (`atoms_len == raw_span_len`) and via exact residue-window
    /// matching on sub-range slices, failing closed to [`P3dChainSliceFrame::SubrangeUnresolvedOffset`]
    /// if the sub-range origin cannot be uniquely determined (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
    #[must_use]
    pub(crate) fn infer_slice_frame_for_loaded(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        resolved_3d: &pvault_storage::p3d::ResolvedSequenceEnsemble3D,
        active_residues: &[Residue],
        atoms_len: usize,
    ) -> P3dChainSliceFrame {
        let pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault { chain_id } =
            resolved_3d.source
        else {
            return P3dChainSliceFrame::FullChain;
        };
        let Some(raw_entry) = p3d.index_view().chains().get(chain_id.get() as usize) else {
            return P3dChainSliceFrame::SubrangeUnresolvedOffset;
        };
        let raw_span_len = usize::from(raw_entry.span_len);
        if atoms_len == raw_span_len {
            return P3dChainSliceFrame::FullChain;
        }
        if atoms_len == 0 || atoms_len > raw_span_len || active_residues.len() < atoms_len {
            return P3dChainSliceFrame::SubrangeUnresolvedOffset;
        }
        let Ok(full_res) = p3d.unpack_chain_residues(chain_id) else {
            return P3dChainSliceFrame::SubrangeUnresolvedOffset;
        };
        if full_res.len() < atoms_len {
            return P3dChainSliceFrame::SubrangeUnresolvedOffset;
        }
        let needle = &active_residues[..atoms_len];
        let expected_delta = resolved_3d.span.map_or(0usize, |sp| {
            usize::from(sp.start().get().saturating_sub(raw_entry.span_start))
        });
        let raw_flat = &resolved_3d.cofactor_contact_positions;
        let mut best: Option<(bool, usize, usize)> = None;
        let mut match_count = 0usize;
        for start in 0..=full_res.len() - atoms_len {
            if &full_res[start..start + atoms_len] != needle {
                continue;
            }
            match_count += 1;
            let exact_contacts = !raw_flat.is_empty()
                && p3d.chain_ligand_entries_iter(chain_id).any(|e| {
                    e.contact_positions.iter().any(|&pos| {
                        let p = usize::from(pos);
                        p >= start
                            && p < start + atoms_len
                            && u16::try_from(p - start)
                                .is_ok_and(|shifted| raw_flat.binary_search(&shifted).is_ok())
                    })
                });
            let delta_err = start.abs_diff(expected_delta);
            let rank = (!exact_contacts, delta_err, start);
            if best.is_none_or(|b| rank < b) {
                best = Some(rank);
            }
        }
        let Some((not_exact_contacts, _, start)) = best else {
            return P3dChainSliceFrame::SubrangeUnresolvedOffset;
        };
        // If multiple identical sequence windows exist and neither cofactor contacts nor span delta
        // uniquely disambiguates them, fail closed.
        if match_count > 1 && not_exact_contacts && start.abs_diff(expected_delta) > 0 {
            return P3dChainSliceFrame::SubrangeUnresolvedOffset;
        }
        u16::try_from(start).map_or(
            P3dChainSliceFrame::SubrangeUnresolvedOffset,
            |start_0based| P3dChainSliceFrame::Subrange {
                start_0based,
                unsliced_span_len: raw_entry.span_len,
            },
        )
    }

    #[must_use]
    pub fn load_p3d_chain_as_precomputed(
        &self,
        p3d_cid: pvault_core::types::P3dChainId,
    ) -> Option<PrecomputedCluster3d> {
        let p3d = self.structure_vault.as_ref()?;
        let chain = p3d.load_chain(p3d_cid).ok()?;
        Self::loaded_chain_into_precomputed(chain)
    }

    /// Loads a `.p3d` chain and slices it to `[start_0based..start_0based + atom_len)` via
    /// `ResolvedP3dChain::slice_to_range`, attaching the authoritative [`P3dChainSliceFrame`]
    /// (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`, `P0-3a`).
    #[must_use]
    pub fn load_p3d_chain_sliced_as_precomputed(
        &self,
        p3d_cid: pvault_core::types::P3dChainId,
        start_0based: u16,
        atom_len: u16,
    ) -> Option<PrecomputedCluster3d> {
        let p3d = self.structure_vault.as_ref()?;
        let mut chain = p3d.load_chain(p3d_cid).ok()?;
        let full_len = chain.span.len();
        let s0 = usize::from(start_0based);
        let e0 = s0.checked_add(usize::from(atom_len))?;
        if atom_len == 0 || e0 > full_len {
            return None;
        }
        let frame = if (s0..e0) == (0..full_len) {
            P3dChainSliceFrame::FullChain
        } else {
            let unsliced_span_len = u16::try_from(full_len).unwrap_or(u16::MAX);
            if !chain.slice_to_range(s0..e0) {
                return None;
            }
            P3dChainSliceFrame::Subrange {
                start_0based,
                unsliced_span_len,
            }
        };
        Self::loaded_chain_into_precomputed(chain).map(|p| p.with_slice_frame(frame))
    }

    fn resolve_precomputed_seq_3d(&self, sid: SeqId) -> Option<PrecomputedCluster3d> {
        let rep_residues = self.reader.decode_sequence(sid).ok()?;
        let resolved_3d = self.resolve_sequence_ensemble_3d(sid, &rep_residues).ok()?;
        let active_seq: &[Residue] =
            if resolved_3d.chain_residues.len() == resolved_3d.ensemble.state0.len() {
                &resolved_3d.chain_residues
            } else {
                &rep_residues
            };
        let atoms0 = resolved_3d
            .ensemble
            .state0
            .reconstruct_full(active_seq)
            .ok()?;
        let slice_frame = self
            .structure_vault
            .as_ref()
            .map_or(P3dChainSliceFrame::FullChain, |p3d| {
                Self::infer_slice_frame_for_loaded(p3d, &resolved_3d, active_seq, atoms0.len())
            });
        Some(
            PrecomputedCluster3d::new(rep_residues, resolved_3d, atoms0)
                .with_slice_frame(slice_frame),
        )
    }

    /// Verifies that a header-resolved or Stage-5 `.p3d` template shares genuine sequence homology
    /// with `construct_residues` (`>= 50%` construct coverage and `>= 40%` aligned identity,
    /// `INV-AUDIT-HEADER-3D-HOMOLOGY-1`).
    #[must_use]
    pub fn precomputed_3d_matches_construct_homology(
        loaded: &PrecomputedCluster3d,
        construct_residues: &[Residue],
    ) -> bool {
        if construct_residues.is_empty() || loaded.atoms0.is_empty() {
            return false;
        }
        let active_full = loaded.active_3d_residues();
        let active_seq = &active_full[..loaded.atoms0.len().min(active_full.len())];
        if active_seq.is_empty() {
            return false;
        }
        let proj = pvault_core::types::FrameProjection::<
            pvault_core::types::ModelAtom,
            pvault_core::types::Construct,
        >::build(active_seq, construct_residues);
        let aligned_pairs = proj.aligned_pair_count();
        if aligned_pairs == 0 || aligned_pairs.saturating_mul(2) < construct_residues.len() {
            return false;
        }
        let mut exact_matches = 0usize;
        for (a_idx, &a_res) in active_seq.iter().enumerate() {
            if let Some(a0) = pvault_core::types::ModelAtomIdx0::try_from_usize(a_idx)
                && let Some(q0) = proj.project_0based(a0)
                && construct_residues.get(q0.as_usize()).copied() == Some(a_res)
            {
                exact_matches += 1;
            }
        }
        exact_matches.saturating_mul(5) >= aligned_pairs.saturating_mul(2)
    }

    #[must_use]
    pub fn resolve_chain_precomputed_3d(
        &self,
        header: &str,
        residues: &[Residue],
        target_cid: Option<ClusterId>,
    ) -> Option<PrecomputedCluster3d> {
        if let Some(ref p3d) = self.structure_vault {
            let mut hash_cids =
                p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(residues)));
            if !hash_cids.is_empty() {
                let target_len = u16::try_from(residues.len()).ok();
                hash_cids.sort_by_key(|&cid| p3d.chain_priority_key(cid, target_len));
                if let Some(loaded) = self.load_p3d_chain_as_precomputed(hash_cids[0]) {
                    return Some(loaded);
                }
            }
            if let Some(tok) = header.split_whitespace().next()
                && matches!(
                    pvault_storage::p3d::P3dChainSelector::parse(tok),
                    Some(pvault_storage::p3d::P3dChainSelector::ByAccession(_))
                )
            {
                if pvault_storage::p3d::AfdbModelSelector::parse(tok).is_none()
                    && let Some(sid) = self.lookup_first_masked_pvault_seq(tok, false)
                    && let Some(loaded) = self.resolve_precomputed_seq_3d(sid)
                    && Self::precomputed_3d_matches_construct_homology(&loaded, residues)
                {
                    return Some(loaded);
                }
                if let Ok(chain) = self.resolve_and_load_p3d_chain_canonical(tok, false)
                    && let Some(loaded) = Self::loaded_chain_into_precomputed(chain)
                    && Self::precomputed_3d_matches_construct_homology(&loaded, residues)
                {
                    return Some(loaded);
                }
            }
        }
        target_cid.and_then(|cid| self.resolve_precomputed_cluster_3d(cid))
    }

    #[must_use]
    pub fn resolve_precomputed_cluster_3d(
        &self,
        cluster_id: ClusterId,
    ) -> Option<PrecomputedCluster3d> {
        let sid = self.first_3d_seq_in_cluster(cluster_id)?;
        self.resolve_precomputed_seq_3d(sid)
    }

    fn extract_cluster_centroid_ca_coords(
        &self,
        cluster_id: ClusterId,
        centroid_residues: &[Residue],
    ) -> Option<Vec<Option<[f32; 3]>>> {
        let p3d_ctx = self.resolve_precomputed_cluster_3d(cluster_id)?;
        Self::extract_centroid_ca_coords_from_3d(&p3d_ctx, centroid_residues)
    }

    fn extract_centroid_ca_coords_from_3d(
        p3d_ctx: &PrecomputedCluster3d,
        centroid_residues: &[Residue],
    ) -> Option<Vec<Option<[f32; 3]>>> {
        let residues = p3d_ctx.active_3d_residues();
        project_chain_ca_coords_onto_anchor(residues, &p3d_ctx.atoms0, centroid_residues)
    }

    fn annotate_coupling_3d_distances(
        report: &mut ColumnEpistasisReport,
        ca_coords: &[Option<[f32; 3]>],
    ) {
        let frame = report.coordinate_frame;
        for c in &mut report.top_couplings {
            let Some((ci0, cj0)) = c
                .col_i
                .as_centroid_col0(frame)
                .zip(c.col_j.as_centroid_col0(frame))
            else {
                continue;
            };
            let ci = ci0.as_usize();
            let cj = cj0.as_usize();
            if let (Some(Some(ai)), Some(Some(aj))) = (ca_coords.get(ci), ca_coords.get(cj)) {
                let dx = ai[0] - aj[0];
                let dy = ai[1] - aj[1];
                let dz = ai[2] - aj[2];
                let dist = dx.mul_add(dx, dy.mul_add(dy, dz * dz)).sqrt();
                c.distance_angstroms = Some((dist * 100.0).round() / 100.0);
            }
        }
    }

    /// Builds a cache-resident [`crate::reader::HoistedClusterEpistasisTable`] for `selector`
    /// in a single pass over up to `1,024` sampled rows (`RM-43`).
    pub fn build_hoisted_epistasis_table(
        &self,
        selector: ClusterSelector<'_>,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
    ) -> anyhow::Result<crate::reader::HoistedClusterEpistasisTable> {
        let (_, hoisted) = self.build_hoisted_epistasis_table_with_clade(
            selector,
            filtered_seqs,
            max_active_cols,
            top_k,
        )?;
        Ok(hoisted)
    }

    /// Builds a cache-resident [`crate::reader::HoistedClusterEpistasisTable`] for `selector`
    /// with an explicit [`pvault_core::epistasis::PottsSolvePolicy`] (`INV-PLMDCA-LAZY-GATE-1`).
    pub fn build_hoisted_epistasis_table_with_policy(
        &self,
        selector: ClusterSelector<'_>,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
        potts_policy: pvault_core::epistasis::PottsSolvePolicy,
    ) -> anyhow::Result<crate::reader::HoistedClusterEpistasisTable> {
        let (_, hoisted) = self.build_hoisted_epistasis_table_with_clade_and_policy(
            selector,
            filtered_seqs,
            max_active_cols,
            top_k,
            potts_policy,
        )?;
        Ok(hoisted)
    }

    /// Reconstructs the ancestral sequence at `node_id` (defaulting to the root node when `None`)
    /// for `selector`'s phylogenetic tree using default [`EvolutionaryDistanceMetric::KimuraProtein`].
    pub fn reconstruct_ancestral_node(
        &self,
        selector: ClusterSelector<'_>,
        filtered_seqs: Option<&RoaringBitmap>,
        node_id: Option<TreeNodeId>,
        algorithm: TreeAlgorithm,
        max_leaves: TreeLeafLimit,
        model: AsrSubstitutionModel,
    ) -> anyhow::Result<AncestralNodeReconstruction> {
        self.reconstruct_ancestral_node_with_spec(&AncestralNodeRequest {
            selector,
            filtered_seqs,
            node_id,
            algorithm,
            metric: crate::reader::EvolutionaryDistanceMetric::default(),
            max_leaves,
            model,
            outgroup: None,
        })
    }

    /// Reconstructs the ancestral sequence at `req.node_id` with full [`AncestralNodeRequest`]
    /// configuration including [`crate::reader::EvolutionaryDistanceMetric`] and optional `outgroup`.
    pub fn reconstruct_ancestral_node_with_spec(
        &self,
        req: &AncestralNodeRequest<'_>,
    ) -> anyhow::Result<AncestralNodeReconstruction> {
        let cluster_id = self.reader.resolve_cluster(req.selector)?;
        let mut q = TreeBuildQuery::new(cluster_id);
        q.filtered_seqs = req.filtered_seqs;
        q.algorithm = req.algorithm;
        q.metric = req.metric;
        q.max_leaves = req.max_leaves;
        q.outgroup = req.outgroup;
        let tree = self.reader.compute_cluster_phylogeny(&q)?;
        let target = req.node_id.or(tree.root).unwrap_or(TreeNodeId::ROOT_ZERO);
        tree.reconstruct_ancestral_node(target, req.model)
    }

    /// Resolves N-to-C 1D multi-domain architecture for a `UniProt` stem or accession,
    /// bridging primary accession $\leftrightarrow$ secondary mnemonic aliases across `.pdom` CSR and companion `.p3d`.
    pub fn resolve_domain_architecture(
        &self,
        uniprot_stem: &str,
    ) -> anyhow::Result<ProteinDomainArchitecture> {
        let umask = self.universe_mask();
        let arch = self
            .reader
            .resolve_domain_architecture_masked(uniprot_stem, umask)?;
        if !arch.bricks.is_empty() {
            return Ok(arch);
        }
        if let Some(ref p3d) = self.structure_vault {
            let mut cands = Vec::new();
            Self::collect_p3d_accession_lookup_candidates(p3d, uniprot_stem, &mut cands);
            let aliases =
                Self::collect_same_entity_p3d_alias_stems(p3d, Some(uniprot_stem), &cands);
            for alias in aliases {
                let bridged = self
                    .reader
                    .resolve_domain_architecture_masked(&alias, umask)?;
                if !bridged.bricks.is_empty() {
                    return Ok(bridged);
                }
            }
        }
        Ok(arch)
    }

    /// Filters a cluster's active members by multi-column `ColumnConstraint` SDP rules.
    pub fn filter_cluster_by_column_constraints(
        &self,
        selector: ClusterSelector<'_>,
        base_seqs: Option<&RoaringBitmap>,
        constraints: &[ColumnConstraint],
    ) -> anyhow::Result<RoaringBitmap> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        let owned_bm;
        let candidates = if let Some(bm) = base_seqs {
            bm
        } else {
            let meta = self
                .reader
                .cluster_meta(cluster_id)
                .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
            let range = meta.seq_id_range();
            let mut bm = RoaringBitmap::new();
            pvault_storage::metadata::insert_range_non_run(&mut bm, range.start, range.end);
            owned_bm = bm;
            &owned_bm
        };
        self.reader
            .filter_cluster_by_column_constraints(cluster_id, candidates, constraints)
    }

    fn lookup_pvault_records_via_p3d_aliases(
        &self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        query: LookupQuery<'_>,
        records: &mut Vec<crate::reader::SequenceLookupRecord>,
    ) {
        let (candidate_chain_ids, limit) = Self::resolve_p3d_lookup_candidates(p3d, query);
        let query_stem = match query {
            LookupQuery::ExactAccession(acc) => Some(acc),
            LookupQuery::AccessionStem { stem, .. }
            | LookupQuery::AccessionPrefix { prefix: stem, .. } => Some(stem),
            LookupQuery::BySeqId(_) | LookupQuery::BySequenceHash { .. } => None,
        };
        let alias_stems =
            Self::collect_same_entity_p3d_alias_stems(p3d, query_stem, &candidate_chain_ids);

        for stem in &alias_stems {
            if let Ok(found) = self
                .reader
                .lookup_sequences(LookupQuery::AccessionStem { stem, limit })
            {
                for rec in found {
                    if self
                        .universe_mask
                        .as_ref()
                        .is_some_and(|m| !m.contains(rec.seq_id.get()))
                    {
                        continue;
                    }
                    if !records.iter().any(|r| r.seq_id == rec.seq_id) {
                        records.push(rec);
                    }
                }
            }
            if records.len() >= limit.get() as usize {
                records.truncate(limit.get() as usize);
                break;
            }
        }
    }

    pub(super) fn lookup_pvault_records_via_pdom_csr(
        &self,
        query: LookupQuery<'_>,
        records: &mut Vec<crate::reader::SequenceLookupRecord>,
    ) {
        let (raw_probe, limit) = match query {
            LookupQuery::ExactAccession(acc) => (acc, NonZeroU32::MIN),
            LookupQuery::AccessionPrefix { prefix, limit } => (prefix, limit),
            LookupQuery::AccessionStem { stem, limit } => (stem, limit),
            LookupQuery::BySeqId(_) | LookupQuery::BySequenceHash { .. } => return,
        };
        // `AllowPipeScan` enforces `COMPACT_PIPE_ENTRY_SCAN_MAX_BUCKETS` (`<= 8,192` buckets),
        // keeping large `.pdom` vaults (`pfam_a`) strictly $O(\log B)$ (`INV-ACC-STEM-O-LOG-B-1`).
        let Some(loci) = crate::reader::lookup::collect_pdom_csr_loci_for_stem(
            self.reader.as_ref(),
            raw_probe,
            &[],
            self.universe_mask(),
            crate::reader::lookup::PdomSeedLookupMode::AllowPipeScan,
        ) else {
            return;
        };
        let requested_span = AccessionDomainQuery::parse(raw_probe)
            .domain_range_1based
            .and_then(|(s, e)| {
                pvault_core::types::CanonicalSpan1::from_raw_1based(s.get(), e.get())
            });
        for locus in loci {
            let sid = locus.seq_id;
            let locus_span = locus.canon_span_1based;
            if let Some(req_sp) = requested_span
                && locus_span.is_none_or(|ls| {
                    let s = ls.start_1based().max(req_sp.start_1based());
                    let e = ls.end_1based().min(req_sp.end_1based());
                    if e < s {
                        return true;
                    }
                    let ov = u32::from(e - s) + 1;
                    let min_len = u32::from(ls.len_u16().min(req_sp.len_u16()));
                    ov * 2 < min_len
                })
            {
                continue;
            }
            if let Ok(found) = self.reader.lookup_sequences(LookupQuery::BySeqId(sid)) {
                for rec in found {
                    if !records.iter().any(|r| r.seq_id == rec.seq_id) {
                        records.push(rec);
                    }
                }
            }
            if records.len() >= limit.get() as usize {
                records.truncate(limit.get() as usize);
                break;
            }
        }
    }

    pub(super) fn lookup_pvault_only(
        &self,
        query: LookupQuery<'_>,
        vault_name: Option<&str>,
        enrichment: LookupEnrichment,
    ) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
        let mut records = self.reader.lookup_sequences(query)?;
        if let Some(ref mask) = self.universe_mask {
            records.retain(|r| mask.contains(r.seq_id.get()));
        }
        let strict_isoform_exact = Self::is_strict_isoform_exact_query(query);
        if records.is_empty() && !strict_isoform_exact {
            self.lookup_pvault_records_via_pdom_csr(query, &mut records);
        }
        if records.is_empty()
            && !strict_isoform_exact
            && let Some(ref p3d) = self.structure_vault
        {
            self.lookup_pvault_records_via_p3d_aliases(p3d, query, &mut records);
        }
        if records.is_empty() {
            return Ok(Vec::new());
        }

        let view = self.reader.index_view();
        let curated_sp = self.reader.has_curated_signal_peptide();
        let sp_prov = if curated_sp {
            pvault_core::biophysics::SignalPeptideProvenance::Curated
        } else {
            pvault_core::biophysics::SignalPeptideProvenance::Predicted
        };
        let bio_ctx = LookupBiophysHydrationCtx {
            soa_opt: view.soa_biophys(),
            cluster_seq_offsets: view.clusters().seq_offsets(),
            curated_sp,
            sp_prov,
            enrichment,
        };
        let meta_index = self.reader.metadata();
        let owned_vault = vault_name.map(str::to_owned);
        Ok(records
            .into_iter()
            .map(|r| {
                let seq_idx = r.seq_id.get() as usize;
                let termini = bio_ctx
                    .soa_opt
                    .as_ref()
                    .map_or(pvault_core::types::SequenceTermini::NONE, |soa| {
                        soa.seq_termini(seq_idx)
                    });
                let poly = pvault_core::types::PolypeptideSlice::with_termini(&r.residues, termini);
                let biophysics = bio_ctx.hydrate_for_seq(poly, seq_idx, r.seq_len);
                let sequence = r.residues_ascii();
                let matched_motifs = if enrichment.includes_motifs() {
                    scan_lookup_motifs_for_taxon(
                        poly,
                        None,
                        r.tax_id,
                        meta_index.taxonomy().map(std::sync::Arc::as_ref),
                    )
                } else {
                    Vec::new()
                };
                let taxon_label = r.tax_id.map(|tid| meta_index.taxon_display_label(tid));
                let has_3d = self.has_3d_for_seq(r.seq_id);
                let exact_mass =
                    pvault_core::biophysics::ElementalFormula::from_residues(&r.residues)
                        .map(pvault_core::biophysics::ElementalFormula::to_summary_dto);
                SequenceLookupRecordDto {
                    vault: owned_vault.clone(),
                    seq_id: r.seq_id.get(),
                    cluster_id: r.cluster_id.get(),
                    is_centroid: matches!(r.member_role, ClusterMemberRole::Centroid),
                    accession: r.accession,
                    description: r.description,
                    tax_id: r.tax_id.map(TaxId::get),
                    taxon_label,
                    family_id: r.family_id.map(FamilyId::get),
                    family_name: r.family_name,
                    pct_id_to_centroid: r.pct_id_to_centroid.get(),
                    cov_to_centroid: r.cov_to_centroid.get(),
                    seq_len: r.seq_len,
                    termini: crate::dsl::TerminiFlagsDto::from(termini),
                    aligned_span: r
                        .aligned_span
                        .and_then(pvault_core::types::AlignedCoreSpan::as_member_span1),
                    canonical_span: r.canonical_span,
                    conf_count: u16::from(has_3d),
                    has_3d,
                    sequence,
                    biophysics,
                    exact_mass,
                    matched_motifs,
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod rm161_service_tests {
    use super::*;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence_with_gaps;
    use pvault_core::epistasis::PottsSolvePolicy;
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::f32::consts::PI;
    use std::io::Cursor;
    use std::sync::Arc;

    #[test]
    fn test_rm161_vault_service_adopts_single_cluster_structural_augmentation() -> anyhow::Result<()>
    {
        let query_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
        let remote1_str = "LRSVYVTNKKDITFLKTHYTRKMDDRIGMIDIQTPVLTRIGNGTRENMTQ";
        let remote2_str = "IRTLWLAQRRDVTYVRANWSKPLEEKVGVVDLQSPLMTRVSEGSQEQLTA";
        let to_res =
            |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
        let anchor = to_res(query_str);
        let remote1 = to_res(remote1_str);
        let remote2 = to_res(remote2_str);

        // Single-cluster shallow `.pvault` (`Neff == 1.0`).
        let dir = tempfile::tempdir()?;
        let vpath = dir.path().join("single_shallow.pvault");
        let sto =
            format!("# STOCKHOLM 1.0\n#=GF ID FAM0\n#=GF AC PF00001\nQ0/1-50 {query_str}\n//\n");
        let mut vw = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
        vw.finish(&vpath)?;
        let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath)?)?);

        // Synthetic `.p3d` containing anchor + 2 distinct remote fold-pure structural homologs.
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); anchor.len()];
        let atoms = synthesize_ideal_backbone(&anchor, &angles);
        let states_3di = extract_3di_sequence_with_gaps(&atoms, &[]);
        let p3d_path = dir.path().join("rm161_service.p3d");
        let mut pw = StructureVaultWriter::new();
        for (acc, seq) in [("Q0", &anchor), ("REM1", &remote1), ("REM2", &remote2)] {
            let frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None)?;
            pw.add_chain(P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: None,
                description: format!("service test {acc}"),
                tax_id: TaxId::new(9606),
                residues: seq.clone(),
                span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len())?)
                    .ok_or_else(|| anyhow::anyhow!("invalid span"))?,
                resolution: None,
                source: StructureSource::WwPdb,
                col0_quality_q: 95,
                col1_worst_quality_q: 95,
                states_3di: states_3di.clone(),
                state0_frame: frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })?;
        }
        pw.finish(&p3d_path)?;
        let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
            &p3d_path,
        )?)?);

        let svc = VaultService::new(reader).with_structure_vault(p3d);
        let cid = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid 0"))?;
        let (clade, table) = svc.build_hoisted_epistasis_table_with_options(
            cid,
            HoistedEpistasisBuildOptions {
                potts_policy: PottsSolvePolicy::Skip,
                ..HoistedEpistasisBuildOptions::default()
            },
        )?;
        assert!(
            clade.neff > 1.35 && table.effective_neff > 1.35,
            "VaultService must adopt single-cluster RM-161 structural augmentation (got clade={}, table={})",
            clade.neff,
            table.effective_neff
        );
        assert!(
            table.contacts_3d.is_some(),
            "VaultService must attach reused 3D contacts from resolved_3d_ca_coords"
        );
        Ok(())
    }

    #[test]
    fn lane_g_exact_member_cluster_anchoring_and_where_mask_isolation() -> anyhow::Result<()> {
        use std::io::Cursor;

        // Query matches MEM_EXACT (member of Cluster 1) 100%, while Cluster 1's centroid is only
        // ~40% identical and Cluster 0's centroid is ~75% identical so centroid alignment ranks Cluster 0 #1!
        let query_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let cent_high = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQWWWWWWWWWWWWWWW"; // ~75% ID
        let cent_div = "MKTAYIAKQRQISFVKSHFSRQLEWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW"; // ~40% ID
        let a3m_high = format!("#HighFam\n>CENT_HIGH\n{cent_high}\n");
        let a3m_div =
            format!("#DivFam\n>CENT_DIV\n{cent_div}\n>UniRef100_A0A1H8SZG4\n{query_str}\n");
        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("exact_anchor.pvault");
        let mut writer =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::parse_a3m_stream(Cursor::new(a3m_high.as_bytes()), "HighFam", |c| {
            writer.add_cluster(c)
        })?;
        pvault_ingest::parse_a3m_stream(Cursor::new(a3m_div.as_bytes()), "DivFam", |c| {
            writer.add_cluster(c)
        })?;
        writer.finish(&vp)?;
        let reader = Arc::new(pvault_storage::reader::VaultReader::open(
            LocalMmapStorage::open(&vp)?,
        )?);
        let svc = VaultService::new(reader);

        // 1. Even with cluster_limit=1, exact-member DivFam cluster MUST be boosted ahead of HighFam
        //    with 100% ID & exact-member metadata.
        let mut dto = svc.search_homologs(
            query_str,
            Percentage::new(20).expect("20%"),
            &MetadataFilterSpec::default(),
            NonZeroU32::new(1).expect("nz"),
        )?;
        assert_eq!(dto.clusters.len(), 1);
        crate::service::HomologSortOrder::ScoreDesc.sort_clusters(&mut dto.clusters);
        let top = &dto.clusters[0];
        assert_eq!(
            top.centroid_accession, "CENT_DIV",
            "Exact-member cluster (CENT_DIV) must be boosted to #1 ahead of CENT_HIGH"
        );
        assert!(top.exact_member_match);
        assert_eq!(
            top.exact_member_accession.as_deref(),
            Some("UniRef100_A0A1H8SZG4")
        );
        assert_eq!(top.pct_id_to_query, 100);
        assert_eq!(top.cov_query, 100);

        // 2. WHERE filter excluding UniRef100_A0A1H8SZG4 must prevent anchoring it (mask isolation)
        //    and let the higher-identity CENT_HIGH centroid rank #1.
        let masked_filter =
            MetadataFilterSpec::parse_where(Some("accession != 'UniRef100_A0A1H8SZG4'"))?;
        let masked_dto = svc.search_homologs(
            query_str,
            Percentage::new(20).expect("20%"),
            &masked_filter,
            NonZeroU32::new(5).expect("nz"),
        )?;
        assert!(
            masked_dto.clusters.iter().all(|c| !c.exact_member_match),
            "Masked exact member must never leak through exact-member anchoring"
        );
        assert_eq!(
            masked_dto.clusters[0].centroid_accession, "CENT_HIGH",
            "Without exact-member anchor, higher-identity CENT_HIGH must rank #1"
        );
        Ok(())
    }

    fn build_lane_g_slim_gate_fixture()
    -> anyhow::Result<(tempfile::TempDir, VaultService<LocalMmapStorage>)> {
        use std::io::Cursor;

        let dir = tempfile::tempdir()?;
        let nodes = "\
1\t|\t1\t|\tno rank\t|\n\
2\t|\t1\t|\tsuperkingdom\t|\n\
511145\t|\t2\t|\tspecies\t|\n\
2157\t|\t1\t|\tsuperkingdom\t|\n\
10239\t|\t1\t|\tsuperkingdom\t|\n\
10665\t|\t10239\t|\tspecies\t|\n\
2759\t|\t1\t|\tsuperkingdom\t|\n\
9606\t|\t2759\t|\tspecies\t|\n";
        let names = "\
2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
511145\t|\tEscherichia coli K-12\t|\t\t|\tscientific name\t|\n\
2157\t|\tArchaea\t|\t\t|\tscientific name\t|\n\
10239\t|\tViruses\t|\t\t|\tscientific name\t|\n\
10665\t|\tEscherichia virus T4\t|\t\t|\tscientific name\t|\n\
2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n";
        let taxdump_dir = dir.path().join("taxdump");
        std::fs::create_dir_all(&taxdump_dir)?;
        std::fs::write(taxdump_dir.join("nodes.dmp"), nodes)?;
        std::fs::write(taxdump_dir.join("names.dmp"), names)?;
        let pvtax_path = dir.path().join("tax.pvtax");
        let tax_src = pvault_storage::taxonomy::TaxonomyInputSource::detect(&taxdump_dir)?;
        pvault_storage::taxonomy::TaxPvtaxBuilder::build_to_file(&tax_src, &pvtax_path, "2026_01")?;
        let pvtax = Arc::new(pvault_storage::taxonomy::TaxPvtaxView::open(
            &pvtax_path,
            pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
        )?);

        // Sequence matching high-specificity eukaryotic motifs (@myristoylation_n_gly, @kdel) AND
        // lookup-suppressed degenerate/IDR motifs (@nls_monopartite, @nes_crm1, @tyr_sorting_yxxphi,
        // @retinoblastoma_lxcxe, @his_metal_hx3h, @serine_hydrolase_gxsxg).
        let slim_seq = "MGAAASKKKRAAAGVSGGAHAAAHLVMLVMLVMLAAAAYAALALFCAEAAAKDEL";
        let a3m = format!(
            "#SlimFam\n>BACT_1 OX=511145\n{slim_seq}\n>ARCH_1 OX=2157\n{slim_seq}\n>VIR_1 OX=10665\n{slim_seq}\n>EUK_1 OX=9606\n{slim_seq}\n>UNK_1\n{slim_seq}\n"
        );
        let vp = dir.path().join("slim_gate.pvault");
        let mut writer =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::parse_a3m_stream(Cursor::new(a3m.as_bytes()), "SlimFam", |c| {
            writer.add_cluster(c)
        })?;
        writer.finish(&vp)?;
        let reader = Arc::new(
            pvault_storage::reader::VaultReader::open(LocalMmapStorage::open(&vp)?)?
                .with_taxonomy(Arc::clone(&pvtax)),
        );

        // Also build a .p3d fallback vault WITHOUT its own pvtax attached, carrying bacterial (511145) & eukaryotic (9606) PDB chains!
        let p3d_path = dir.path().join("slim_p3d.p3d");
        let res: Vec<Residue> = slim_seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let torsions = vec![(-1.0, -0.8, core::f32::consts::PI); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &torsions);
        let frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
        let states_3di = extract_3di_sequence_with_gaps(&atoms, &[]);
        let mut pw = StructureVaultWriter::new();
        let res_len_u16 = u16::try_from(res.len()).expect("len");
        for (acc, tid) in [("1BAC_A", 511_145_u32), ("1EUK_A", 9_606_u32)] {
            pw.add_chain(P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: None,
                description: format!("chain {acc}"),
                tax_id: TaxId::new(tid),
                residues: res.clone(),
                span: CanonicalSpan0::from_raw(0, res_len_u16).expect("span"),
                resolution: None,
                source: StructureSource::AfdbSwissProt,
                col0_quality_q: 95,
                col1_worst_quality_q: 95,
                states_3di: states_3di.clone(),
                state0_frame: frame.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })?;
        }
        pw.finish(&p3d_path)?;
        let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
            &p3d_path,
        )?)?);
        Ok((dir, VaultService::new(reader).with_structure_vault(p3d)))
    }

    #[test]
    fn lane_g_lookup_slim_taxon_gate_pvault_and_p3d_fallback() -> anyhow::Result<()> {
        let (_dir, svc) = build_lane_g_slim_gate_fixture()?;

        // 1. .pvault non-Eukaryota (Bacteria/Archaea/Viruses) suppress eukaryotic trafficking motifs AND degenerate/IDR motifs.
        for acc in ["BACT_1", "ARCH_1", "VIR_1"] {
            let recs = svc.lookup(
                LookupQuery::ExactAccession(acc),
                LookupEnrichment::WithMotifs,
            )?;
            assert_eq!(recs.len(), 1);
            for blocked in [
                "myristoylation_n_gly",
                "kdel",
                "nes_crm1",
                "tyr_sorting_yxxphi",
                "retinoblastoma_lxcxe",
                "nls_monopartite",
                "his_metal_hx3h",
                "serine_hydrolase_gxsxg",
            ] {
                assert!(
                    !recs[0].matched_motifs.iter().any(|m| m.id == blocked),
                    "{acc} lookup must suppress '{blocked}'"
                );
            }
        }

        // 2. .pvault Eukaryota and Unknown retain high-specificity eukaryotic trafficking motifs while suppressing degenerate/IDR motifs.
        for acc in ["EUK_1", "UNK_1"] {
            let recs = svc.lookup(
                LookupQuery::ExactAccession(acc),
                LookupEnrichment::WithMotifs,
            )?;
            assert_eq!(recs.len(), 1);
            for retained in ["kdel", "myristoylation_n_gly"] {
                assert!(
                    recs[0].matched_motifs.iter().any(|m| m.id == retained),
                    "{acc} lookup must retain '{retained}'"
                );
            }
            for deg in pvault_core::prosite::LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS {
                assert!(
                    !recs[0].matched_motifs.iter().any(|m| m.id == *deg),
                    "{acc} lookup must suppress degenerate/IDR motif '{deg}'"
                );
            }
        }

        // 3. .p3d fallback lookup propagates fallback_pvtax from parent VaultService:
        //    bacterial 1BAC_A suppresses eukaryotic motifs while eukaryotic 1EUK_A retains them.
        let p3d_bact = svc.lookup(
            LookupQuery::ExactAccession("1BAC_A"),
            LookupEnrichment::WithMotifs,
        )?;
        assert_eq!(p3d_bact.len(), 1);
        for retained in ["kdel", "myristoylation_n_gly"] {
            assert!(
                !p3d_bact[0].matched_motifs.iter().any(|m| m.id == retained),
                ".p3d bacterial fallback 1BAC_A must suppress '{retained}' via fallback_pvtax"
            );
        }
        let p3d_euk = svc.lookup(
            LookupQuery::ExactAccession("1EUK_A"),
            LookupEnrichment::WithMotifs,
        )?;
        assert_eq!(p3d_euk.len(), 1);
        for retained in ["kdel", "myristoylation_n_gly"] {
            assert!(
                p3d_euk[0].matched_motifs.iter().any(|m| m.id == retained),
                ".p3d eukaryotic fallback 1EUK_A must retain '{retained}'"
            );
        }

        // 4. Explicit WHERE DSL queries on @serine_hydrolase_gxsxg, @his_metal_hx3h, and @nes_crm1 remain 100% functional!
        for dsl in [
            "motif = '@serine_hydrolase_gxsxg'",
            "motif = '@his_metal_hx3h'",
            "motif = '@nes_crm1'",
        ] {
            let bm = svc.filter_metadata(&MetadataFilterSpec::parse_where(Some(dsl))?)?;
            assert_eq!(
                bm.len(),
                5,
                "Explicit DSL '{dsl}' must still match all 5 records"
            );
        }
        Ok(())
    }

    fn build_unmapped_p3d_chain_for_frame_test(
        dir: &std::path::Path,
        seq_str: &str,
    ) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        let res: Vec<Residue> = seq_str
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let atoms = synthesize_ideal_backbone(&res, &[(-1.0, -0.8, core::f32::consts::PI); 38]);
        let frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
        let states_3di = extract_3di_sequence_with_gaps(&atoms, &[]);
        let p3d_path = dir.join("custom_unmapped.p3d");
        let mut pw = StructureVaultWriter::new();
        pw.add_chain(P3dChainInput {
            accession: "9DEN_A".to_owned(),
            secondary_accession: None,
            description: "unmapped synthetic construct".to_owned(),
            tax_id: None,
            residues: res,
            span: CanonicalSpan0::from_raw(13, 38).expect("span"),
            resolution: None,
            source: StructureSource::WwPdb,
            col0_quality_q: 95,
            col1_worst_quality_q: 95,
            states_3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        pw.finish(&p3d_path)?;
        Ok(Arc::new(StructureVaultReader::open(
            LocalP3dMmapStorage::open(&p3d_path)?,
        )?))
    }

    #[test]
    fn lane_g_measure_3d_geometry_coordinate_frame_custom_vs_uniprot_vault() -> anyhow::Result<()> {
        use std::io::Cursor;

        let dir = tempfile::tempdir()?;
        let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILS";
        let p3d = build_unmapped_p3d_chain_for_frame_test(dir.path(), seq_str)?;

        // 1. Non-coindexed Custom vault with non-UniProt accession linked by seq-hash to unmapped WwPdb chain
        //    MUST report Chain1Based (even though origin_0based == 13 > 0!).
        let vp_custom = dir.path().join("custom.pvault");
        let mut w_custom =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::parse_a3m_stream(
            Cursor::new(format!("#CustomFam\n>DENOVO_DESIGN_01\n{seq_str}\n").as_bytes()),
            "CustomFam",
            |c| w_custom.add_cluster(c),
        )?;
        w_custom.finish(&vp_custom)?;
        let svc_custom = VaultService::new(Arc::new(pvault_storage::reader::VaultReader::open(
            LocalMmapStorage::open(&vp_custom)?,
        )?))
        .with_structure_vault(Arc::clone(&p3d));
        let rep_custom = svc_custom.measure_3d_geometry(&crate::service::Geometry3dQuery::new(
            SeqId::new(0).expect("sid"),
            vec![crate::service::ResidueContactQuery::from_1based(14, 15).expect("pair")],
        ))?;
        assert_eq!(
            rep_custom.coordinate_frame,
            crate::service::GeometryCoordinateFrame::Chain1Based,
            "Custom non-UniProt vault linked to unmapped WwPdb chain must stay chain_1based"
        );
        assert_eq!(rep_custom.pair_distances[0].r1_aa, 'F');
        assert_eq!(rep_custom.pair_distances[0].r2_aa, 'V');

        // Direct unmapped WwPdb chain lookup via VaultService (rebased against custom 38aa sequence)
        // AND raw StructureVaultReader (un-rebased origin_0based = 13 > 0) MUST BOTH report Chain1Based.
        let rep_p3d_direct = svc_custom.measure_3d_by_accession(
            "9DEN_A",
            vec![crate::service::ResidueContactQuery::from_1based(14, 15).expect("pair")],
        )?;
        assert_eq!(
            rep_p3d_direct.coordinate_frame,
            crate::service::GeometryCoordinateFrame::Chain1Based,
            "Direct unmapped WwPdb chain via custom vault must report chain_1based"
        );
        assert_eq!(rep_p3d_direct.pair_distances[0].r1_aa, 'F');
        assert_eq!(rep_p3d_direct.pair_distances[0].r2_aa, 'V');

        let rep_p3d_raw = p3d.measure_chain_geometry_by_selector(
            pvault_storage::p3d::P3dChainSelector::ByAccession("9DEN_A"),
            &[crate::service::ResidueContactQuery::from_1based(14, 15).expect("pair")],
        )?;
        assert_eq!(
            rep_p3d_raw.coordinate_frame,
            crate::service::GeometryCoordinateFrame::Chain1Based,
            "Unmapped WwPdb chain with origin_0based > 0 must report chain_1based"
        );
        assert_eq!(rep_p3d_raw.pair_distances[0].r1_aa, 'M');
        assert_eq!(rep_p3d_raw.pair_distances[0].r2_aa, 'K');

        // 2. Canonical UniProt accession vault (`P0A7D4`) reports CanonicalUniprot.
        let vp_up = dir.path().join("uniprot.pvault");
        let mut w_up =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::parse_a3m_stream(
            Cursor::new(format!("#UpFam\n>sp|P0A7D4|PURA_ECOLI\n{seq_str}\n").as_bytes()),
            "UpFam",
            |c| w_up.add_cluster(c),
        )?;
        w_up.finish(&vp_up)?;
        let svc_up = VaultService::new(Arc::new(pvault_storage::reader::VaultReader::open(
            LocalMmapStorage::open(&vp_up)?,
        )?))
        .with_structure_vault(p3d);
        let rep_up = svc_up.measure_3d_geometry(&crate::service::Geometry3dQuery::new(
            SeqId::new(0).expect("sid"),
            vec![crate::service::ResidueContactQuery::from_1based(14, 15).expect("pair")],
        ))?;
        assert_eq!(
            rep_up.coordinate_frame,
            crate::service::GeometryCoordinateFrame::CanonicalUniprot
        );
        Ok(())
    }

    #[test]
    fn lane_g_exact_member_fallback_non_centroid_unaligned_has_honest_zero_stats()
    -> anyhow::Result<()> {
        use std::io::Cursor;

        // All-X centroid of different length (20 aa) yields zero local SW alignment against
        // a 38-aa query that matches non-centroid member EXACT_MEM 100% identically.
        let cent_x = "XXXXXXXXXXXXXXXXXXXX";
        let query_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILS";
        let a3m_mem = "MKTAYIAKQRQISFVKSHFSrqleerlglievqapils";
        let a3m = format!("#UnalignedCentFam\n>CENT_X\n{cent_x}\n>EXACT_MEM\n{a3m_mem}\n");
        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("unaligned_cent.pvault");
        let mut writer =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::parse_a3m_stream(Cursor::new(a3m.as_bytes()), "UnalignedCentFam", |c| {
            writer.add_cluster(c)
        })?;
        writer.finish(&vp)?;
        let reader = Arc::new(pvault_storage::reader::VaultReader::open(
            LocalMmapStorage::open(&vp)?,
        )?);
        let svc = VaultService::new(reader);
        let dto = svc.search_homologs(
            query_str,
            Percentage::new(20).expect("20%"),
            &MetadataFilterSpec::default(),
            NonZeroU32::new(5).expect("nz"),
        )?;
        assert_eq!(dto.clusters.len(), 1);
        let top = &dto.clusters[0];
        assert!(top.exact_member_match);
        assert_eq!(top.exact_member_accession.as_deref(), Some("EXACT_MEM"));
        assert_eq!(top.pct_id_to_query, 100);
        assert_eq!(top.cov_query, 100);
        assert_eq!(top.alignment_score, 0);
        assert_eq!(top.pct_id_aligned, 0);
        assert_eq!(top.core_pct_id, 0);
        assert_eq!(top.cov_target, 0);
        assert_eq!(top.aln_len, 0);
        assert_eq!(top.matches_1d, 0);
        assert!(top.cigar.is_empty());
        assert_eq!(top.best_member_accession.as_deref(), Some("EXACT_MEM"));
        assert_eq!(top.best_member_pct_id, Some(100));
        assert_eq!(top.best_member_seq_id, top.exact_member_seq_id);
        Ok(())
    }

    fn build_best_member_test_vault(
        query_str: &str,
        cent_other: &str,
    ) -> anyhow::Result<(tempfile::TempDir, VaultService<LocalMmapStorage>)> {
        use std::io::Cursor;

        let q_bytes = query_str.as_bytes();
        let mut cent_70_bytes = q_bytes.to_vec();
        for pos in (3..57).step_by(3) {
            cent_70_bytes[pos] = if cent_70_bytes[pos] == b'W' {
                b'C'
            } else {
                b'W'
            };
        }
        let cent_70 = String::from_utf8(cent_70_bytes).expect("ascii");
        let mut near_95_bytes = q_bytes.to_vec();
        for pos in [15usize, 30, 45] {
            near_95_bytes[pos] = if near_95_bytes[pos] == b'A' {
                b'G'
            } else {
                b'A'
            };
        }
        let near_95 = String::from_utf8(near_95_bytes).expect("ascii");
        let frag_30 = format!("{}{}", &query_str[..30], "-".repeat(30));
        let trunc_42 = format!("{}{}", &query_str[..42], "-".repeat(18));
        let a3m_c0 = format!(
            "#RasFam\n>SLIME_CENT\n{cent_70}\n>EXACT_KRAS\n{query_str}\n>NEAR_ORTHO\n{near_95}\n>SHORT_FRAG\n{frag_30}\n>TRUNC_42\n{trunc_42}\n"
        );
        let a3m_c1 = format!("#ExactCentFam\n>EXACT_CENT\n{cent_other}\n");

        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("best_member.pvault");
        let mut writer =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::parse_a3m_stream(Cursor::new(a3m_c0.as_bytes()), "RasFam", |c| {
            writer.add_cluster(c)
        })?;
        pvault_ingest::parse_a3m_stream(Cursor::new(a3m_c1.as_bytes()), "ExactCentFam", |c| {
            writer.add_cluster(c)
        })?;
        writer.finish(&vp)?;
        let reader = Arc::new(pvault_storage::reader::VaultReader::open(
            LocalMmapStorage::open(&vp)?,
        )?);
        Ok((dir, VaultService::new(reader)))
    }

    #[test]
    fn test_best_member_surfaces_exact_and_near_exact_while_preserving_rank_and_masks()
    -> anyhow::Result<()> {
        let query_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let cent_other = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let (_dir, svc) = build_best_member_test_vault(query_str, cent_other)?;
        let p20 = Percentage::new(20).expect("20%");
        let lim10 = NonZeroU32::new(10).expect("nz");

        let exact_res =
            svc.search_homologs_with_bitmap(query_str, p20, &MetadataFilterSpec::default(), lim10)?;
        assert_eq!(exact_res.dto.clusters[0].centroid_accession, "SLIME_CENT");
        assert_eq!(
            exact_res.dto.clusters[0].best_member_accession.as_deref(),
            Some("EXACT_KRAS")
        );
        assert_eq!(exact_res.dto.clusters[0].best_member_pct_id, Some(100));
        assert!(exact_res.dto.clusters[0].best_member_seq_id.is_some());
        assert_eq!(exact_res.matched_bitmap.len(), 5);

        let no_exact = MetadataFilterSpec::parse_where(Some("accession != 'EXACT_KRAS'"))?;
        let near_res = svc.search_homologs_with_bitmap(query_str, p20, &no_exact, lim10)?;
        assert_eq!(
            near_res.dto.clusters[0].best_member_accession.as_deref(),
            Some("NEAR_ORTHO")
        );
        assert_eq!(near_res.dto.clusters[0].best_member_pct_id, Some(95));
        assert_eq!(near_res.matched_bitmap.len(), 4);

        let only_frags = MetadataFilterSpec::parse_where(Some(
            "accession != 'EXACT_KRAS' AND accession != 'NEAR_ORTHO'",
        ))?;
        let frag_res = svc.search_homologs_with_bitmap(query_str, p20, &only_frags, lim10)?;
        assert_eq!(frag_res.dto.clusters[0].best_member_accession, None);
        assert_eq!(frag_res.dto.clusters[0].best_member_pct_id, None);

        let masked_cent = MetadataFilterSpec::parse_where(Some("accession = 'TRUNC_42'"))?;
        let masked_cent_res =
            svc.search_homologs_with_bitmap(query_str, p20, &masked_cent, lim10)?;
        assert_eq!(
            masked_cent_res.dto.clusters[0]
                .best_member_accession
                .as_deref(),
            Some("TRUNC_42")
        );

        let cent_best = svc.search_homologs_with_bitmap(
            cent_other,
            p20,
            &MetadataFilterSpec::default(),
            lim10,
        )?;
        assert_eq!(cent_best.dto.clusters[0].centroid_accession, "EXACT_CENT");
        assert_eq!(cent_best.dto.clusters[0].best_member_accession, None);
        assert_eq!(cent_best.dto.clusters[0].best_member_pct_id, None);
        Ok(())
    }

    #[test]
    fn test_best_member_multi_domain_double_floor_boundary_does_not_falsely_displace_centroid()
    -> anyhow::Result<()> {
        use std::io::Cursor;

        // Reference-vector regression for Axis 4:
        // q_len = 300, centroid_len = 100 matching 99/100 residues of query[0..100] (double-floor
        // pct_id_to_query = floor(99 * 33 / 100) = 32), while non-centroid member has the EXACT
        // same 99 matches plus a 10-aa C-terminal unaligned tail (seq_len = 110). Single-floor
        // centroid_comparable_pct_id = max(floor(99 * 100 / 300), 32) = 33 AND strict
        // exact_canonical_matches > centroid_matches must omit best_member_*.
        let mut query_bytes = Vec::with_capacity(300);
        let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
        let mut state = 0x1234_5678u32;
        for _ in 0..300usize {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            query_bytes.push(alphabet[((state >> 16) as usize) % 20]);
        }
        let query_str = String::from_utf8(query_bytes.clone()).expect("ascii");
        let mut cent_100 = query_bytes[..100].to_vec();
        cent_100[50] = if cent_100[50] == b'A' { b'W' } else { b'A' }; // 99/100 matches
        let cent_str = String::from_utf8(cent_100.clone()).expect("ascii");
        let mem_with_tail = format!("{cent_str}pppppppppp"); // identical 99 matches + 10-aa insert tail
        let a3m = format!("#DomFam\n>DOM_CENT\n{cent_str}\n>DOM_TAIL\n{mem_with_tail}\n");

        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("multidom_boundary.pvault");
        let mut writer =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::parse_a3m_stream(Cursor::new(a3m.as_bytes()), "DomFam", |c| {
            writer.add_cluster(c)
        })?;
        writer.finish(&vp)?;
        let reader = Arc::new(pvault_storage::reader::VaultReader::open(
            LocalMmapStorage::open(&vp)?,
        )?);
        let svc = VaultService::new(reader);

        let dto = svc.search_homologs(
            &query_str,
            Percentage::new(20).expect("20%"),
            &MetadataFilterSpec::default(),
            NonZeroU32::new(5).expect("nz"),
        )?;
        assert_eq!(dto.clusters.len(), 1);
        assert_eq!(dto.clusters[0].centroid_accession, "DOM_CENT");
        assert_eq!(
            dto.clusters[0].best_member_accession, None,
            "identical-match member with unaligned tail must not displace centroid via double-floor asymmetry"
        );
        Ok(())
    }
}
