//! Vault Overview, Cluster Conservation Inspection, & `.p3d` Presence Lookups
//! (`pvault_query::service::overview`).

use super::{
    ClusterInspectionDto, ConservedColumnDto, ConstructRescueReportDto, P3dJoinIndex,
    P3dJoinParentStamp, ResidueEvolutionaryPrior, SMALL_P3D_VAULT_CHAIN_CAP, TaxonCountDto,
    VaultOverviewDto, VaultSectionDto, VaultService, evaluate_n_degron_audit,
    p3djoin_companion_path, try_load_p3djoin_sidecar, try_save_p3djoin_sidecar,
};
use crate::reader::{
    CladeConservationProfile, ClusterSelector, HoistedClusterEpistasisTable, VaultConservationExt,
};
use pvault_core::types::{ClusterId, Residue, SectionKind, SeqHash64, SeqId, TaxId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::CrossTableJoinKey;
use roaring::RoaringBitmap;
use std::collections::HashMap;

impl<S: VaultStorage> VaultService<S> {
    /// Returns `true` when the attached `.p3d` structure sidecar is co-indexed (`1:1 SeqId == P3dChainId`)
    /// with this service's primary `VaultReader` (`INV-P3-UNIFIED-PK`).
    #[inline]
    #[must_use]
    pub fn is_coindexed_p3d(&self) -> bool {
        let Some(ref p3d) = self.structure_vault else {
            return false;
        };
        let p1d_hdr = self.reader.index_view().header();
        let p3d_sidecar = p3d.index_view().sidecar_header();
        p3d_sidecar.parent_dataset_uuid == p1d_hdr.dataset_uuid
            && p3d_sidecar.parent_p1d_crc32c == p1d_hdr.descriptor(SectionKind::Header).crc32c
            && u64::from(p3d_sidecar.expected_num_seqs) == p1d_hdr.num_seqs
    }

    #[inline]
    pub(crate) fn warm_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        self.p3d_join_cache.get()
    }

    #[inline]
    pub(crate) fn p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        if let Some(idx) = self.p3d_join_cache.get() {
            return Some(idx);
        }
        self.init_p3d_join_bitmaps_slow()
    }

    #[cold]
    fn init_p3d_join_bitmaps_slow(&self) -> Option<&P3dJoinIndex> {
        if self.is_coindexed_p3d() {
            return None;
        }
        let p3d = self.structure_vault.as_ref()?;
        Some(self.p3d_join_cache.get_or_init(|| {
            let chains = p3d.index_view().chains();
            let mut chain_lengths = RoaringBitmap::new();
            if chains.len() <= SMALL_P3D_VAULT_CHAIN_CAP {
                chain_lengths.extend(chains.iter().map(|c| u32::from(c.span_len)));
            }

            let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
            let sidecar_path = self
                .reader
                .storage()
                .local_index_path()
                .map(p3djoin_companion_path);
            if let Some(ref sp) = sidecar_path
                && let Some(cached) = try_load_p3djoin_sidecar(sp, &stamp, &chain_lengths)
            {
                return cached;
            }

            let built = self.build_p3d_join_index(p3d, chain_lengths);
            if let Some(ref sp) = sidecar_path {
                try_save_p3djoin_sidecar(sp, &stamp, &built);
            }
            built
        }))
    }

    /// Returns `join_idx.acc_matches` restricted to `self.universe_mask` (if any), caching the
    /// intersected bitmap in `self.p3d_universe_acc_cache` so repeated cross-vault `.p3d` queries
    /// on virtual tier vaults (`pfam_a_seed`, `pfam_a_rp15`, `pfam_a_rp35`) avoid re-intersecting
    /// the full-vault `acc_matches` on every query.
    #[inline]
    pub(crate) fn p3d_acc_matches_for_universe<'a>(
        &'a self,
        join_idx: &'a P3dJoinIndex,
    ) -> &'a RoaringBitmap {
        let Some(ref umask) = self.universe_mask else {
            return &join_idx.acc_matches;
        };
        self.p3d_universe_acc_cache
            .get_or_init(|| umask.as_ref() & &join_idx.acc_matches)
    }

    /// Pre-warms the [`P3dJoinIndex`] cache for this service if a `.p3d` structure vault is attached.
    pub fn prewarm_p3d_join_index(&self) {
        if !self.is_coindexed_p3d()
            && let Some(join_idx) = self.p3d_join_bitmaps()
        {
            let _ = self.p3d_acc_matches_for_universe(join_idx);
        }
    }

    /// Fast boolean check testing whether `seq_id` has a `.p3d`-linked 3D conformation.
    /// Uses `O(1)` identity check when co-indexed (`SeqId == P3dChainId`), `O(1)` bitmap lookup when
    /// `p3d_join_cache` is already initialized, or `O(log N)` binary search otherwise.
    #[must_use]
    pub fn has_3d_for_seq(&self, seq_id: SeqId) -> bool {
        let Some(entry) = self.reader.seq_entry(seq_id) else {
            return false;
        };
        let Some(ref p3d) = self.structure_vault else {
            return false;
        };
        if self.is_coindexed_p3d() {
            return u64::from(seq_id.get()) < p3d.index_view().header().num_chains;
        }
        if let Some(join_idx) = self.p3d_join_cache.get()
            && join_idx.acc_matches.contains(seq_id.get())
        {
            return true;
        }
        if let Ok(acc) = self.reader.metadata().get_accession(seq_id)
            && !p3d
                .resolve_matching_chain_ids_for_accession(&acc, entry.seq_len)
                .is_empty()
        {
            return true;
        }
        if p3d.index_view().chains().len() <= 256
            && let Ok(residues) = self.reader.decode_sequence(seq_id)
            && p3d.contains_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(&residues)))
        {
            return true;
        }
        false
    }

    /// Returns the first `SeqId` inside `cluster_id` (preferring the centroid `first_seq_id`) that has
    /// a linked `.p3d` 3D conformation.
    #[must_use]
    pub fn first_3d_seq_in_cluster(&self, cluster_id: ClusterId) -> Option<SeqId> {
        let meta = self.reader.cluster_meta(cluster_id)?;
        if let Some(join_idx) = self.p3d_join_cache.get() {
            if !join_idx.clusters_with_3d.contains(cluster_id.get())
                && self
                    .structure_vault
                    .as_ref()
                    .is_some_and(|p3d| p3d.index_view().chains().len() > SMALL_P3D_VAULT_CHAIN_CAP)
            {
                return None;
            }
            let centroid_sid = SeqId::new(meta.first_seq_id)?;
            if join_idx.acc_matches.contains(centroid_sid.get()) {
                return Some(centroid_sid);
            }
            let range = meta.seq_id_range();
            if join_idx.acc_matches.range_cardinality(range.clone()) > 0 {
                for raw_id in range {
                    if join_idx.acc_matches.contains(raw_id)
                        && let Some(sid) = SeqId::new(raw_id)
                    {
                        return Some(sid);
                    }
                }
            }
            if self
                .structure_vault
                .as_ref()
                .is_some_and(|p3d| p3d.index_view().chains().len() > SMALL_P3D_VAULT_CHAIN_CAP)
            {
                return None;
            }
        }
        let centroid_sid = SeqId::new(meta.first_seq_id)?;
        if self.has_3d_for_seq(centroid_sid) {
            return Some(centroid_sid);
        }
        for raw_id in meta.seq_id_range().skip(1).take(32) {
            if let Some(sid) = SeqId::new(raw_id)
                && self.has_3d_for_seq(sid)
            {
                return Some(sid);
            }
        }
        None
    }

    /// Fast boolean check testing whether `cluster_id` contains $\ge 1$ member with a linked 3D conformation.
    #[inline]
    #[must_use]
    pub fn cluster_has_3d(&self, cluster_id: ClusterId) -> bool {
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let in_any_tier = join_idx.clusters_with_3d.contains(cluster_id.get());
            if self.universe_mask.is_none() {
                return in_any_tier;
            }
            if !in_any_tier && join_idx.chain_lengths.is_empty() {
                return false;
            }
        }
        self.first_3d_seq_in_cluster(cluster_id).is_some()
    }

    /// Computes a vault-wide layout and compression summary in $O(1)$.
    #[must_use]
    pub fn vault_overview(&self) -> VaultOverviewDto {
        let view = self.reader.index_view();
        let header = view.header();
        let total_residues = header.total_residues;
        let mut total_bytes = 0u64;
        let mut sections = Vec::with_capacity(SectionKind::ALL.len());

        for kind in SectionKind::ALL {
            let desc = header.descriptor(kind);
            total_bytes = total_bytes.max(desc.offset.saturating_add(desc.byte_len));
            let megabytes =
                (((desc.byte_len as f64) / (1024.0 * 1024.0)) * 10_000.0).round() / 10_000.0;
            let bits_per_residue = if total_residues > 0 {
                ((((desc.byte_len as f64) * 8.0) / (total_residues as f64)) * 10_000.0).round()
                    / 10_000.0
            } else {
                0.0
            };
            sections.push(VaultSectionDto {
                index: kind.as_usize(),
                name: kind.name().to_owned(),
                offset: desc.offset,
                byte_len: desc.byte_len,
                crc32c: desc.crc32c,
                megabytes,
                bits_per_residue,
            });
        }

        let overall_bpr = if total_residues > 0 {
            ((((total_bytes as f64) * 8.0) / (total_residues as f64)) * 10_000.0).round() / 10_000.0
        } else {
            0.0
        };

        let total_conformations = self
            .structure_vault
            .as_ref()
            .map_or(0, |p3d| p3d.index_view().header().num_conformations);
        let provenance = self.provenance();
        let structure_provenance = self.structure_vault.as_ref().map(|p3d| p3d.provenance());
        let companion_taxonomy_provenance = self
            .reader
            .metadata()
            .taxonomy()
            .and_then(|pvtax| pvtax.provenance().ok().flatten());
        let structure_sources = self
            .structure_vault
            .as_ref()
            .map_or_else(Vec::new, |p3d| p3d.source_breakdown().to_vec());

        VaultOverviewDto {
            topology_mode: header.topology_mode,
            flags: header.flags,
            total_clusters: header.num_clusters,
            total_sequences: header.num_seqs,
            total_conformations,
            total_residues,
            total_bytes,
            bits_per_residue: overall_bpr,
            sections,
            provenance,
            structure_provenance,
            companion_taxonomy_provenance,
            structure_sources,
            column_distributions: self.reader.column_stats().to_distribution_summaries(),
        }
    }

    /// Inspects a single cluster using $O(1)$ per-`DeltaOp::Match` difference-array column profiles,
    /// completely eliminating full `.a3m` string allocation.
    pub fn inspect_cluster(
        &self,
        selector: ClusterSelector<'_>,
        top_k_cols: usize,
    ) -> anyhow::Result<ClusterInspectionDto> {
        self.inspect_cluster_filtered(selector, top_k_cols, None)
    }

    /// Inspects a single cluster (optionally scoped to `candidate_seqs` via a `WHERE` filter or subclade handle)
    /// using $O(1)$ per-`DeltaOp::Match` difference-array column profiles.
    pub fn inspect_cluster_filtered(
        &self,
        selector: ClusterSelector<'_>,
        top_k_cols: usize,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ClusterInspectionDto> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        let meta = self
            .reader
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} not found", cluster_id.get()))?;

        let profile = self
            .reader
            .compute_filtered_column_profile(cluster_id, candidate_seqs)?;

        let consensus_preview: String = profile
            .columns
            .iter()
            .take(64)
            .map(|c| char::from(c.dominant_residue.to_ascii_upper()))
            .collect();

        let col_dtos = Self::build_most_conserved_columns(&profile, top_k_cols);
        let taxon_summary = self.collect_cluster_taxon_summary(meta.seq_id_range(), candidate_seqs);
        let meta_index = self.reader.metadata();

        let (family_id, family_name) = match self.reader.family_for_cluster(cluster_id) {
            Some((fid, fname)) => (Some(fid.get()), Some(fname.into_owned())),
            None => (None, None),
        };
        let centroid_seq_id = meta.first_seq_id;
        let (centroid_accession, centroid_description) = SeqId::new(centroid_seq_id)
            .and_then(|sid| meta_index.get_header(sid).ok())
            .unwrap_or_else(|| (format!("seq_{centroid_seq_id}"), String::new()));

        let (spatial_conservation, bound_cofactors, cofactor_contact_positions) =
            self.compute_cluster_spatial_and_cofactors(cluster_id, &profile);

        Ok(ClusterInspectionDto {
            cluster_id: cluster_id.get(),
            family_id,
            family_name,
            centroid_seq_id,
            centroid_accession,
            centroid_description,
            member_count: taxon_summary.evaluated_member_count,
            centroid_len: meta.centroid_len,
            mean_pct_id: taxon_summary.mean_pct_id,
            distinct_tax_count: taxon_summary.distinct_tax_count,
            neff: profile.neff,
            neff_per_sqrt_len: profile.neff_per_sqrt_len,
            foldability_tier: profile.foldability_tier.as_str().to_owned(),
            most_conserved_columns: col_dtos,
            top_tax_ids: taxon_summary.top_tax_ids,
            consensus_preview,
            spatial_conservation,
            bound_cofactors,
            cofactor_contact_positions,
        })
    }

    fn build_most_conserved_columns(
        profile: &CladeConservationProfile,
        top_k_cols: usize,
    ) -> Vec<ConservedColumnDto> {
        let denom = profile.matched_seq_count.max(1) as f32;
        let mut col_dtos: Vec<ConservedColumnDto> = profile
            .columns
            .iter()
            .map(|c| {
                let col_idx = c.col_idx.0 as usize;
                let non_gap: u32 = c.top_residues.iter().map(|r| r.count).sum();
                let conservation = if non_gap > 0 {
                    (c.top_residues[0].count as f32) / denom
                } else {
                    0.0
                };
                ConservedColumnDto {
                    col: col_idx,
                    col_1based: c.col_idx.0.saturating_add(1),
                    dominant_residue: char::from(c.dominant_residue.to_ascii_upper()).to_string(),
                    conservation: (conservation * 1000.0).round() / 1000.0,
                    occupancy: (c.occupancy * 1000.0).round() / 1000.0,
                    shannon_entropy_bits: (c.shannon_entropy_bits * 1000.0).round() / 1000.0,
                }
            })
            .collect();

        col_dtos.sort_by(|a, b| {
            b.conservation
                .total_cmp(&a.conservation)
                .then_with(|| b.occupancy.total_cmp(&a.occupancy))
                .then_with(|| a.shannon_entropy_bits.total_cmp(&b.shannon_entropy_bits))
                .then_with(|| a.col.cmp(&b.col))
        });
        col_dtos.truncate(top_k_cols.clamp(1, 64));
        col_dtos
    }

    fn collect_cluster_taxon_summary(
        &self,
        seq_range: core::ops::Range<u32>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> ClusterTaxonSummary {
        let mut tax_counts: HashMap<TaxId, u64> = HashMap::new();
        let mut sum_pct_id = 0u64;
        let mut evaluated_members = 0u32;
        let meta_index = self.reader.metadata();
        for s_raw in seq_range {
            if candidate_seqs.is_some_and(|bm| !bm.contains(s_raw)) {
                continue;
            }
            if let Some(seq_id) = SeqId::new(s_raw) {
                evaluated_members = evaluated_members.saturating_add(1);
                if let Some(entry) = self.reader.seq_entry(seq_id) {
                    sum_pct_id += u64::from(entry.pct_id_to_centroid);
                }
                if let Some(tax_id) = meta_index.seq_tax_id(seq_id) {
                    *tax_counts.entry(tax_id).or_insert(0) += 1;
                }
            }
        }
        let distinct_tax_count = tax_counts.len();
        let mut top_tax_ids: Vec<TaxonCountDto> = tax_counts
            .into_iter()
            .map(|(t, count)| TaxonCountDto {
                tax_id: t.get(),
                taxon_label: String::new(),
                count,
            })
            .collect();
        top_tax_ids.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.tax_id.cmp(&b.tax_id)));
        top_tax_ids.truncate(10);
        for entry in &mut top_tax_ids {
            if let Some(tid) = TaxId::new(entry.tax_id) {
                entry.taxon_label = meta_index.taxon_display_label(tid);
            }
        }
        let mean_pct_id = if evaluated_members > 0 {
            sum_pct_id / u64::from(evaluated_members)
        } else {
            100
        };
        ClusterTaxonSummary {
            evaluated_member_count: evaluated_members,
            mean_pct_id,
            distinct_tax_count,
            top_tax_ids,
        }
    }

    fn compute_cluster_spatial_and_cofactors(
        &self,
        cluster_id: ClusterId,
        profile: &CladeConservationProfile,
    ) -> (
        Option<pvault_3d::SpatialConservationSummaryDto>,
        Vec<String>,
        Vec<u16>,
    ) {
        let Some(sid) = self.first_3d_seq_in_cluster(cluster_id) else {
            return (None, Vec::new(), Vec::new());
        };
        let Ok(residues) = self.reader.decode_sequence(sid) else {
            return (None, Vec::new(), Vec::new());
        };
        let Ok(resolved_3d) = self.resolve_sequence_ensemble_3d(sid, &residues) else {
            return (None, Vec::new(), Vec::new());
        };
        let summary = resolved_3d
            .ensemble
            .state0
            .reconstruct_full(&residues)
            .ok()
            .map(|atoms0| {
                let col_entropies: Vec<f32> = profile
                    .columns
                    .iter()
                    .map(|c| c.shannon_entropy_bits)
                    .collect();
                let (_, s) = pvault_3d::compute_spatial_conservation_hse_and_sap(
                    &atoms0,
                    Some(&residues),
                    Some(&col_entropies),
                );
                s
            });
        (
            summary,
            resolved_3d
                .bound_cofactors
                .iter()
                .map(|c| c.as_str().to_owned())
                .collect(),
            resolved_3d.cofactor_contact_positions,
        )
    }

    /// Evaluates the unified wet-lab construct rescue & expression advisor report (`E16` PROSS/SolubleMPNN
    /// surface solubilization, `E18` `SERp` crystallization patch advisor, and `E19` multi-branch
    /// N-Degron & `MAP` half-life audit).
    ///
    /// - `E19` (`n_degron_audit`) is evaluated unconditionally in $O(1)$ on `construct_residues`.
    /// - `E16` (`pross_rescue_mutations`) and `E18` (`serp_patches`) require both a linked `.p3d`
    ///   3D conformation and a valid MSA alignment to `hoisted.centroid_residues`; if no `.p3d`
    ///   structure is attached or resolved for `cluster_id`, `pross_rescue_mutations` and `serp_patches`
    ///   are empty and `rescue_note` explains why.
    #[must_use]
    pub fn evaluate_construct_rescue_report(
        &self,
        cluster_id: ClusterId,
        construct_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        max_mutations: usize,
        max_patches: usize,
    ) -> ConstructRescueReportDto {
        let p3d_ctx = self.resolve_precomputed_cluster_3d(cluster_id);
        Self::evaluate_construct_rescue_report_with_3d(
            construct_residues,
            clade_profile,
            hoisted,
            &RescueEval3dContext {
                precomputed_3d: p3d_ctx.as_ref(),
                cached_active_hse: None,
                quaternary_interface_mask: None,
            },
            (max_mutations, max_patches),
        )
    }

    pub(crate) fn evaluate_construct_rescue_report_with_3d(
        construct_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        ctx_3d: &RescueEval3dContext<'_>,
        caps: (usize, usize),
    ) -> ConstructRescueReportDto {
        let (max_mutations, max_patches) = caps;
        let n_degron_audit = evaluate_n_degron_audit(construct_residues);
        let Some(p3d_ctx) = ctx_3d.precomputed_3d else {
            return ConstructRescueReportDto {
                n_degron_audit,
                pross_rescue_mutations: Vec::new(),
                serp_patches: Vec::new(),
                rescue_note: Some(
                    "No linked .p3d 3D structure for cluster; 3D PROSS/SERp rescue omitted."
                        .to_owned(),
                ),
            };
        };
        let active_3d_residues = p3d_ctx.active_3d_residues();
        let atoms0 = &p3d_ctx.atoms0;
        let owned_hse;
        let hse_sap_slice: &[pvault_3d::ResidueSpatialHotspot] =
            if let Some(cached) = ctx_3d.cached_active_hse {
                cached
            } else {
                let (v, _) = pvault_3d::compute_spatial_conservation_hse_sap_with_input(
                    &pvault_3d::HseSapInput {
                        atoms: atoms0,
                        residues: Some(active_3d_residues),
                        col_entropies: None,
                        plddt_per_residue: None,
                        quaternary_interface_mask: ctx_3d.quaternary_interface_mask,
                    },
                );
                owned_hse = v;
                &owned_hse
            };
        let priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
            active_3d_residues: &active_3d_residues[..atoms0.len().min(active_3d_residues.len())],
            construct_residues,
            clade_profile,
            hoisted,
            resolved_3d: &p3d_ctx.resolved_3d,
            quaternary_interface_mask: ctx_3d.quaternary_interface_mask,
        });

        let mut pross_rescue_mutations =
            pvault_3d::propose_pross_surface_rescue(hse_sap_slice, &priors);
        pross_rescue_mutations.truncate(max_mutations);
        let mut serp_patches =
            pvault_3d::detect_serp_crystallization_patches(atoms0, hse_sap_slice, &priors);
        serp_patches.truncate(max_patches);

        ConstructRescueReportDto {
            n_degron_audit,
            pross_rescue_mutations,
            serp_patches,
            rescue_note: None,
        }
    }
}

pub(crate) struct RescueEval3dContext<'a> {
    pub(crate) precomputed_3d: Option<&'a super::discovery::PrecomputedCluster3d>,
    pub(crate) cached_active_hse: Option<&'a [pvault_3d::ResidueSpatialHotspot]>,
    pub(crate) quaternary_interface_mask: Option<&'a [bool]>,
}

pub(crate) struct AtomEvolutionaryPriorInput<'a> {
    pub(crate) active_3d_residues: &'a [Residue],
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) clade_profile: &'a CladeConservationProfile,
    pub(crate) hoisted: &'a HoistedClusterEpistasisTable,
    pub(crate) resolved_3d: &'a pvault_storage::p3d::ResolvedSequenceEnsemble3D,
    pub(crate) quaternary_interface_mask: Option<&'a [bool]>,
}

/// Empirical `State3Di-v2` 20-state surface amino-acid preference distribution (`[state_3di][aa_idx]`,
/// percentages summing to 100%, `400 B` in `.rodata`) used as a Dirichlet prior ($\alpha = 10 / (\text{Neff} + 10)$)
/// when MSA depth is shallow ($\text{Neff} < 20$) or for *de novo* (`Neff = 1`) proteins (`RM-116`).
pub const STATE3DI_SURFACE_AA_PRIOR_PCT: [[u8; 20]; 20] = [
    // A,  C,  D,  E,  F,  G,  H,  I,  K,  L,  M,  N,  P,  Q,  R,  S,  T,  V,  W,  Y
    [
        11, 1, 8, 12, 2, 4, 2, 3, 11, 6, 2, 5, 2, 7, 8, 6, 5, 3, 1, 1,
    ], // 0: alpha-helix exposed
    [
        10, 1, 7, 11, 2, 5, 2, 4, 10, 7, 2, 5, 3, 6, 8, 6, 5, 4, 1, 1,
    ], // 1: alpha-helix amphipathic
    [9, 1, 9, 10, 2, 7, 3, 3, 9, 5, 1, 7, 5, 6, 7, 8, 5, 2, 0, 1], // 2: helix N-cap
    [8, 1, 8, 9, 2, 11, 3, 3, 9, 5, 1, 7, 4, 6, 7, 8, 5, 2, 0, 1], // 3: helix C-cap
    [6, 1, 7, 8, 3, 6, 2, 5, 8, 6, 1, 6, 4, 5, 7, 8, 9, 5, 1, 2],  // 4: beta-strand edge
    [7, 1, 6, 8, 3, 5, 2, 6, 8, 7, 1, 5, 3, 5, 7, 8, 9, 6, 1, 2],  // 5: beta-sheet surface
    [6, 1, 10, 9, 2, 12, 3, 2, 9, 4, 1, 8, 7, 5, 6, 8, 5, 1, 0, 1], // 6: beta-hairpin turn
    [7, 1, 9, 9, 2, 10, 3, 2, 8, 4, 1, 7, 8, 5, 6, 9, 6, 2, 0, 1], // 7: tight loop / coil
    [8, 1, 8, 10, 2, 8, 2, 3, 9, 5, 1, 6, 6, 6, 7, 8, 6, 3, 0, 1], // 8: polar loop
    [9, 1, 7, 11, 2, 5, 2, 4, 10, 6, 2, 5, 3, 6, 8, 7, 5, 5, 1, 1], // 9: bent helix
    [8, 1, 8, 9, 2, 7, 3, 4, 9, 5, 1, 6, 5, 6, 7, 8, 6, 3, 1, 1],  // 10: 3_10 helix
    [7, 1, 8, 8, 3, 6, 2, 5, 8, 6, 1, 6, 4, 5, 7, 8, 8, 5, 1, 1],  // 11: extended bridge
    [8, 1, 9, 10, 2, 9, 2, 3, 9, 4, 1, 7, 6, 6, 7, 8, 5, 2, 0, 1], // 12: solvent turn
    [9, 1, 8, 11, 2, 6, 2, 3, 10, 5, 2, 6, 4, 6, 8, 7, 5, 3, 1, 1], // 13: exposed kink
    [7, 1, 7, 9, 3, 6, 2, 5, 8, 6, 1, 5, 4, 5, 7, 8, 8, 5, 1, 2],  // 14: beta-bulge
    [8, 1, 8, 9, 2, 8, 3, 3, 9, 5, 1, 6, 5, 6, 7, 8, 6, 3, 1, 1],  // 15: coil-to-strand
    [8, 1, 8, 10, 2, 7, 2, 3, 9, 5, 1, 6, 5, 6, 7, 8, 6, 4, 1, 1], // 16: strand-to-helix
    [9, 1, 8, 10, 2, 6, 2, 4, 9, 6, 1, 6, 4, 6, 8, 7, 5, 4, 1, 1], // 17: surface arch
    [7, 1, 9, 9, 2, 9, 3, 3, 9, 4, 1, 7, 6, 6, 7, 8, 6, 2, 0, 1],  // 18: exposed loop
    [8, 1, 8, 10, 2, 7, 2, 3, 9, 5, 1, 6, 5, 6, 7, 8, 6, 4, 1, 1], // 19: generic surface
];

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Frequencies are clamped to [0.0, 100.0] before rounding to u8"
)]
fn blend_column_aa_priors(
    col_stat: &crate::reader::ColumnConservationStats,
    wt_residue: Residue,
    s3di_idx: Option<usize>,
    use_3di_blend: bool,
    alpha: f32,
    epistasis_row: &[f32; 20],
) -> ([f32; 20], [u8; 20]) {
    let mut aa_log2_odds = col_stat.dms_delta_e;
    let mut aa_freq_pct = [0u8; 20];
    let wt_idx = wt_residue.as_usize().min(19);
    let wt_prob_blended = if let Some(s_idx) = s3di_idx
        && use_3di_blend
    {
        let prior_wt = f32::from(STATE3DI_SURFACE_AA_PRIOR_PCT[s_idx][wt_idx]) * 0.01;
        ((1.0 - alpha) * col_stat.aa_frequencies[wt_idx] + alpha * prior_wt).max(0.01)
    } else {
        col_stat.aa_frequencies[wt_idx].max(0.01)
    };

    for (aa_idx, (&prob, pct_slot)) in col_stat
        .aa_frequencies
        .iter()
        .zip(aa_freq_pct.iter_mut())
        .enumerate()
    {
        let blended_prob = if let Some(s_idx) = s3di_idx
            && use_3di_blend
        {
            let prior_p = f32::from(STATE3DI_SURFACE_AA_PRIOR_PCT[s_idx][aa_idx]) * 0.01;
            (1.0 - alpha) * prob + alpha * prior_p
        } else {
            prob
        };
        *pct_slot = (blended_prob * 100.0).round().clamp(0.0, 100.0) as u8;
        if use_3di_blend {
            aa_log2_odds[aa_idx] = (blended_prob.max(0.005) / wt_prob_blended).log2();
        }
        if aa_log2_odds[aa_idx] >= 0.0 && *pct_slot >= 5 && epistasis_row[aa_idx] < -0.25 {
            aa_log2_odds[aa_idx] = -1.0;
        }
    }
    (aa_log2_odds, aa_freq_pct)
}

pub(crate) fn build_atom_evolutionary_priors_with_input(
    input: &AtomEvolutionaryPriorInput<'_>,
) -> Vec<ResidueEvolutionaryPrior> {
    let active_3d_residues = input.active_3d_residues;
    let construct_residues = input.construct_residues;
    let clade_profile = input.clade_profile;
    let hoisted = input.hoisted;
    let resolved_3d = input.resolved_3d;
    let num_atoms = active_3d_residues.len();
    let col_map = map_construct_to_centroid_columns(construct_residues, &hoisted.centroid_residues);
    let col_epistasis = hoisted.evaluate_all_column_epistasis_for_construct(construct_residues);
    let c_len = clade_profile.columns.len();
    let span_start_0based = if num_atoms < c_len {
        resolved_3d.span.map_or(0, |s| usize::from(s.start.0))
    } else {
        0
    };
    let states_3di_slice = resolved_3d.states_3di.as_deref();

    let mut priors: Vec<ResidueEvolutionaryPrior> = Vec::with_capacity(num_atoms);
    for (atom_idx, &wt_3d_res) in active_3d_residues.iter().enumerate() {
        let c_col = span_start_0based.saturating_add(atom_idx);
        let prior = if c_col < c_len
            && let Some(q_idx) = has_clean_5col_window(&col_map, c_col)
            && let Some(&wt_residue) = construct_residues.get(q_idx)
            && wt_residue == wt_3d_res
            && let Ok(construct_pos_1based) = u16::try_from(q_idx + 1)
        {
            let col_stat = &clade_profile.columns[c_col];
            let in_cofactor = resolved_3d
                .cofactor_contact_positions
                .binary_search(&u16::try_from(atom_idx).unwrap_or(u16::MAX))
                .is_ok();
            let in_interface = input
                .quaternary_interface_mask
                .and_then(|m| m.get(q_idx).copied())
                .unwrap_or(false);
            let is_protected_site = col_stat.is_ultraconserved() || in_cofactor || in_interface;
            let s3di_idx = states_3di_slice
                .and_then(|s| s.get(atom_idx))
                .map(|st| usize::from(st.as_u8()).min(19));
            let eff_depth = if col_stat.non_gap_count == 0 {
                0.0
            } else {
                (clade_profile.neff * col_stat.occupancy).max(1.0)
            };
            let use_3di_blend = eff_depth < 20.0 && s3di_idx.is_some();
            let alpha = 10.0 / (eff_depth + 10.0);
            let epistasis_row = col_epistasis.get(c_col).copied().unwrap_or([0.0; 20]);
            let (aa_log2_odds, aa_freq_pct) = blend_column_aa_priors(
                col_stat,
                wt_residue,
                s3di_idx,
                use_3di_blend,
                alpha,
                &epistasis_row,
            );

            ResidueEvolutionaryPrior {
                construct_pos_1based,
                wt_residue,
                aa_log2_odds,
                aa_freq_pct,
                shannon_entropy_bits: if col_stat.non_gap_count <= 1 && use_3di_blend {
                    2.10
                } else {
                    col_stat.shannon_entropy_bits
                },
                occupancy: if col_stat.non_gap_count == 0 && use_3di_blend {
                    1.0
                } else {
                    col_stat.occupancy
                },
                is_protected_site,
                has_msa_coverage: col_stat.non_gap_count > 1 || use_3di_blend,
            }
        } else {
            ResidueEvolutionaryPrior::default()
        };
        priors.push(prior);
    }
    priors
}

fn map_construct_to_centroid_columns(
    construct_residues: &[Residue],
    centroid_residues: &[Residue],
) -> Vec<Option<usize>> {
    let c_len = centroid_residues.len();
    if c_len == 0 || construct_residues.is_empty() {
        return vec![None; c_len];
    }
    if construct_residues == centroid_residues {
        return (0..c_len).map(Some).collect();
    }
    let aln = pvault_core::search::align_query_to_centroid(construct_residues, centroid_residues);
    let mut col_map = vec![None; c_len];
    let mut q_pos = usize::from(aln.query_to_centroid.start_pos.0).min(construct_residues.len());
    let mut c_pos = 0usize;
    for op in &aln.query_to_centroid.ops {
        match op {
            pvault_core::types::DeltaOp::Match { len } => {
                for _ in 0..usize::from(len.get()) {
                    if c_pos < c_len && q_pos < construct_residues.len() {
                        col_map[c_pos] = Some(q_pos);
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            pvault_core::types::DeltaOp::Substitute { ranks } => {
                for _ in 0..ranks.len() {
                    if c_pos < c_len && q_pos < construct_residues.len() {
                        col_map[c_pos] = Some(q_pos);
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            pvault_core::types::DeltaOp::Insert { residues } => {
                c_pos += residues.len();
            }
            pvault_core::types::DeltaOp::Delete { len } => {
                q_pos += usize::from(len.get());
            }
        }
    }
    col_map
}

fn has_clean_5col_window(col_map: &[Option<usize>], c_col: usize) -> Option<usize> {
    let c_len = col_map.len();
    if c_col >= c_len {
        return None;
    }
    let q_center = col_map[c_col]?;
    let lo = c_col.saturating_sub(2);
    let hi = (c_col + 2).min(c_len - 1);
    for slot in &col_map[lo..=hi] {
        if slot.is_none() {
            return None;
        }
    }
    let q_lo = col_map[lo]?;
    let q_hi = col_map[hi]?;
    if q_hi.checked_sub(q_lo) == Some(hi - lo) {
        Some(q_center)
    } else {
        None
    }
}

struct ClusterTaxonSummary {
    evaluated_member_count: u32,
    mean_pct_id: u64,
    distinct_tax_count: usize,
    top_tax_ids: Vec<TaxonCountDto>,
}
