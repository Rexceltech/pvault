//! Vault Overview, Cluster Conservation Inspection, & `.p3d` Presence Lookups
//! (`pvault_query::service::overview`).

use super::{
    ClusterInspectionDto, ConservedColumnDto, P3D_JOIN_VERSION, P3dJoinIndex, P3dJoinLoadPolicy,
    P3dJoinParentStamp, P3dJoinSidecarRefreshStats, SMALL_P3D_VAULT_CHAIN_CAP, TaxonCountDto,
    VaultOverviewDto, VaultSectionDto, VaultService, p3djoin_companion_path, save_p3djoin_sidecar,
    try_load_p3djoin_sidecar, try_save_p3djoin_sidecar,
};
use crate::reader::{
    CladeConservationProfile, ClusterSelector, VaultConservationExt,
    project_model_atom_contacts_to_centroid_cols,
};
use pvault_core::types::{
    CentroidCol, CentroidCol0, ClusterId, FrameProjection, ModelAtom, ModelAtomIdx0,
    ProvenancePreset, SectionKind, SeqHash64, SeqId, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::CrossTableJoinKey;
use roaring::RoaringBitmap;
use std::collections::HashMap;

impl<S: VaultStorage> VaultService<S> {
    /// Returns the optional universe restriction bitmap (`with_pfam_tier`) applied to this service.
    #[inline]
    #[must_use]
    pub fn universe_mask(&self) -> Option<&RoaringBitmap> {
        self.universe_mask.as_deref()
    }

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

    /// Returns `true` when this service has an attached non-coindexed `.p3d` structure vault and is not
    /// an auxiliary metagenomic `ColabFoldEnvDb` vault (`INV-P3DJOIN-SERVER-FAILFAST-3`).
    #[inline]
    #[must_use]
    pub fn requires_p3d_join_sidecar(&self) -> bool {
        self.structure_vault.is_some()
            && !self.is_coindexed_p3d()
            && self.reader.provenance().preset != ProvenancePreset::ColabFoldEnvDb
    }

    #[inline]
    pub(crate) fn warm_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        self.p3d_join_cache.get()
    }

    /// Resolves a prebuilt `<vault>.p3djoin` sidecar in $O(1)$ `mmap` time without ever running
    /// a full-vault `build_p3d_join_index` scan or writing to disk (`INV-EXPLAIN-ZERO-SCAN`).
    #[inline]
    pub(crate) fn prebuilt_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        if let Some(idx) = self.p3d_join_cache.get() {
            return Some(idx);
        }
        if !self.requires_p3d_join_sidecar() {
            return None;
        }
        let p3d = self.structure_vault.as_ref()?;
        let chain_lengths = Self::small_p3d_chain_lengths(p3d);
        let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
        let sidecar_path = self
            .reader
            .storage()
            .local_index_path()
            .map(p3djoin_companion_path)?;
        let cached = try_load_p3djoin_sidecar(&sidecar_path, &stamp, &chain_lengths)?;
        let _ = self.p3d_join_cache.set(cached);
        self.p3d_join_cache.get()
    }

    /// Computes the exact universe-scoped 3D sequence match count in zero heap allocations
    /// (`<= 976` already-resident Roaring containers), guaranteeing identical `acc_len` across
    /// `EXPLAIN` and execution even when `p3d_universe_acc_cache` is cold after `with_pfam_tier`
    /// (`INV-EXPLAIN-SINGLE-SOURCE`).
    #[inline]
    #[must_use]
    pub(crate) fn p3d_universe_acc_count(&self, join_idx: &P3dJoinIndex) -> u64 {
        *self.p3d_universe_acc_count_cache.get_or_init(|| {
            let Some(ref umask) = self.universe_mask else {
                return join_idx.acc_matches.len();
            };
            if let Some(cached) = self.p3d_universe_acc_cache.get() {
                return cached.len();
            }
            umask.intersection_len(&join_idx.acc_matches)
        })
    }

    #[inline]
    pub(crate) fn p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        if let Some(idx) = self.p3d_join_cache.get() {
            return Some(idx);
        }
        self.init_p3d_join_bitmaps_slow()
    }

    fn small_p3d_chain_lengths(
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    ) -> RoaringBitmap {
        let chains = p3d.index_view().chains();
        let mut chain_lengths = RoaringBitmap::new();
        if chains.len() <= SMALL_P3D_VAULT_CHAIN_CAP {
            chain_lengths.extend(chains.iter().map(|c| u32::from(c.span_len)));
        }
        chain_lengths
    }

    #[cold]
    fn init_p3d_join_bitmaps_slow(&self) -> Option<&P3dJoinIndex> {
        if !self.requires_p3d_join_sidecar() {
            return None;
        }
        let p3d = self.structure_vault.as_ref()?;
        if self.p3d_join_policy == P3dJoinLoadPolicy::PrebuiltSidecarOnly {
            let chain_lengths = Self::small_p3d_chain_lengths(p3d);
            let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
            let sidecar_path = self
                .reader
                .storage()
                .local_index_path()
                .map(p3djoin_companion_path)?;
            let cached = try_load_p3djoin_sidecar(&sidecar_path, &stamp, &chain_lengths)?;
            let _ = self.p3d_join_cache.set(cached);
            return self.p3d_join_cache.get();
        }
        Some(self.p3d_join_cache.get_or_init(|| {
            let chain_lengths = Self::small_p3d_chain_lengths(p3d);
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

    /// Synchronously validates and `mmap`-loads a prebuilt `<vault>.p3djoin` (`P3D_JOIN_VERSION == 7`)
    /// sidecar without ever rebuilding at runtime (`INV-P3DJOIN-SERVER-FAILFAST-3`).
    /// No-op (`Ok(())`) when `!self.requires_p3d_join_sidecar()`.
    pub fn load_prebuilt_p3d_join_sidecar(&self) -> anyhow::Result<()> {
        if !self.requires_p3d_join_sidecar() {
            return Ok(());
        }
        if let Some(join_idx) = self.p3d_join_cache.get() {
            let _ = self.p3d_acc_matches_for_universe(join_idx);
            return Ok(());
        }
        let Some(ref p3d) = self.structure_vault else {
            return Ok(());
        };
        let vault_path = self.reader.storage().local_index_path().ok_or_else(|| {
            anyhow::anyhow!("Prebuilt .p3djoin sidecar requires a local .pvault file path")
        })?;
        let sidecar_path = p3djoin_companion_path(vault_path);
        let p3d_hint = p3d
            .companion_p1d()
            .storage()
            .local_index_path()
            .map_or_else(
                || "<structures.p3d>".to_owned(),
                |p| p.with_extension("").display().to_string(),
            );
        let chain_lengths = Self::small_p3d_chain_lengths(p3d);
        let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
        let Some(cached) = try_load_p3djoin_sidecar(&sidecar_path, &stamp, &chain_lengths) else {
            let reason = if sidecar_path.exists() {
                format!(
                    "stale, corrupt, or schema/parent-stamp mismatched (expected P3D_JOIN_VERSION={P3D_JOIN_VERSION})"
                )
            } else {
                "missing".to_owned()
            };
            anyhow::bail!(
                "Companion .p3djoin sidecar '{}' for vault '{}' is {reason}. Regenerate offline via: pvault merge-3d --output {p3d_hint} --refresh-p3djoin --vault {}",
                sidecar_path.display(),
                vault_path.display(),
                vault_path.display()
            );
        };
        let _ = self.p3d_join_cache.set(cached);
        if let Some(join_idx) = self.p3d_join_cache.get() {
            let _ = self.p3d_acc_matches_for_universe(join_idx);
        }
        Ok(())
    }

    /// Offline helper that builds a fresh `P3dJoinIndex` (`P3D_JOIN_VERSION == 7`), writes `<vault>.p3djoin`
    /// atomically via `.tmp.<pid>.<nonce>` + `rename`, verifies `mmap` reload, and returns telemetry stats.
    /// Returns `Ok(None)` when `!self.requires_p3d_join_sidecar()` (`ColabFoldEnvDb` or co-indexed `.p3d.p1d`).
    pub fn rebuild_and_save_p3d_join_sidecar(
        &self,
    ) -> anyhow::Result<Option<P3dJoinSidecarRefreshStats>> {
        if !self.requires_p3d_join_sidecar() {
            return Ok(None);
        }
        let Some(ref p3d) = self.structure_vault else {
            return Ok(None);
        };
        let vault_path = self.reader.storage().local_index_path().ok_or_else(|| {
            anyhow::anyhow!("Cannot write .p3djoin sidecar without a local .pvault path")
        })?;
        let sidecar_path = p3djoin_companion_path(vault_path);
        let chain_lengths = Self::small_p3d_chain_lengths(p3d);
        let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
        let built = self.build_p3d_join_index(p3d, chain_lengths.clone());
        let bytes_written = save_p3djoin_sidecar(&sidecar_path, &stamp, &built)?;
        let loaded =
            try_load_p3djoin_sidecar(&sidecar_path, &stamp, &chain_lengths).ok_or_else(|| {
                anyhow::anyhow!(
                    "Newly written .p3djoin sidecar '{}' failed immediate validation",
                    sidecar_path.display()
                )
            })?;
        let stats = P3dJoinSidecarRefreshStats {
            sidecar_path: sidecar_path.display().to_string(),
            pvault_num_seqs: stamp.pvault_num_seqs,
            p3d_num_chains: stamp.p3d_num_chains,
            entries_count: loaded.seq_to_chain.len() as u64,
            matched_seqs: loaded.acc_matches.len(),
            clusters_with_3d: loaded.clusters_with_3d.len(),
            bytes_written,
        };
        let _ = self.p3d_join_cache.set(loaded);
        if let Some(join_idx) = self.p3d_join_cache.get() {
            let _ = self.p3d_acc_matches_for_universe(join_idx);
        }
        Ok(Some(stats))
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
            entity_kind: view.entity_kind(),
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
        let (intact_n_term_count, intact_c_term_count) = match candidate_seqs {
            None => self.reader.count_intact_termini_in_cluster(cluster_id),
            Some(bm) => {
                let mut n_cnt = 0u32;
                let mut c_cnt = 0u32;
                for raw_sid in bm.range(meta.seq_id_range()) {
                    if let Some(sid) = SeqId::new(raw_sid) {
                        let t = self.reader.seq_termini_at(sid);
                        n_cnt += u32::from(t.has_intact_n_term());
                        c_cnt += u32::from(t.has_intact_c_term());
                    }
                }
                (n_cnt, c_cnt)
            }
        };

        Ok(ClusterInspectionDto {
            cluster_id: cluster_id.get(),
            entity_kind: self.reader.entity_kind(),
            family_id,
            family_name,
            centroid_seq_id,
            centroid_accession,
            centroid_description,
            member_count: taxon_summary.evaluated_member_count,
            intact_n_term_count,
            intact_c_term_count,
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
                let col_idx = c.col_idx.as_usize();
                let non_gap: u32 = c.top_residues.iter().map(|r| r.count).sum();
                let conservation = if non_gap > 0 {
                    (c.top_residues[0].count as f32) / denom
                } else {
                    0.0
                };
                ConservedColumnDto {
                    col: col_idx,
                    col_1based: c.col_idx.to_1based().get(),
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
        let active_residues: &[pvault_core::types::Residue] =
            if resolved_3d.chain_residues.len() == resolved_3d.ensemble.state0.len() {
                &resolved_3d.chain_residues
            } else {
                &residues
            };
        let centroid_prof = self.reader.unpack_centroid_profile(cluster_id).ok();
        let projected_contacts = centroid_prof.as_ref().map_or_else(Vec::new, |cp| {
            project_model_atom_contacts_to_centroid_cols(
                active_residues,
                &cp.residues,
                &resolved_3d.cofactor_contact_positions,
            )
            .into_iter()
            .map(CentroidCol0::get)
            .collect()
        });
        let max_entropy_bits = 20.0f32.log2();
        let summary = resolved_3d
            .ensemble
            .state0
            .reconstruct_full(active_residues)
            .ok()
            .map(|atoms0| {
                let active_slice = &active_residues[..atoms0.len().min(active_residues.len())];
                let col_entropies: Option<Vec<f32>> = centroid_prof.as_ref().map(|cp| {
                    let proj = FrameProjection::<ModelAtom, CentroidCol>::build(
                        active_slice,
                        &cp.residues,
                    );
                    (0..atoms0.len())
                        .map(|a_idx| {
                            ModelAtomIdx0::try_from_usize(a_idx)
                                .and_then(|a0| proj.project_0based(a0))
                                .and_then(|c0| profile.columns.get(c0.as_usize()))
                                .map_or(max_entropy_bits, |c| c.shannon_entropy_bits)
                        })
                        .collect()
                });
                let is_exp = resolved_3d
                    .structure_source
                    .is_some_and(pvault_core::types::StructureSource::is_experimental);
                let (_, s) = pvault_3d::compute_spatial_conservation_hse_sap_with_input(
                    &pvault_3d::HseSapInput {
                        residues: Some(active_slice),
                        col_entropies: col_entropies.as_deref(),
                        quality_track: pvault_3d::PerResidue3dQuality::from_quality_q(
                            is_exp,
                            &resolved_3d.ensemble.state0.quality_q,
                        ),
                        polymer_gap_runs: &resolved_3d.ensemble.state0.gap_runs,
                        ..pvault_3d::HseSapInput::new(&atoms0)
                    },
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
            projected_contacts,
        )
    }
}

struct ClusterTaxonSummary {
    evaluated_member_count: u32,
    mean_pct_id: u64,
    distinct_tax_count: usize,
    top_tax_ids: Vec<TaxonCountDto>,
}
