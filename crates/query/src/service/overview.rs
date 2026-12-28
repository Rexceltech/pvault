//! Vault Overview, Cluster Conservation Inspection, & `.p3d` Presence Lookups
//! (`pvault_query::service::overview`).

use super::{
    ClusterColumn3dContext, ClusterColumnConservationRow, ClusterInspectionDto,
    ClusterInspectionWithColumns, ConservedColumnDto, P3D_JOIN_LEGACY_V8_VERSION,
    P3D_JOIN_LEGACY_V9_VERSION, P3D_JOIN_VERSION, P3dJoinIndex, P3dJoinLoadPolicy,
    P3dJoinParentStamp, P3dJoinSidecarRefreshStats, TaxonCountDto, VaultOverviewDto,
    VaultSectionDto, VaultService, p3djoin_companion_path, save_p3djoin_sidecar,
    try_load_p3djoin_sidecar, try_save_p3djoin_sidecar,
};
use crate::reader::{CladeConservationProfile, ClusterSelector, VaultConservationExt};
use pvault_codec::delta_codec::{
    DeltaDecodeContext, DeltaOpVisitor, MemberFrameView, drive_rans_delta_visitor,
};
use pvault_core::biophysics::SignalPeptideOverride;
use pvault_core::types::{
    Canonical, CanonicalPos1, CentroidCol, CentroidCol0, CentroidCol1, ClusterId,
    ClusterMemberRole, FrameProjection, Member, ModelAtom, ModelAtomIdx0, ProvenancePreset,
    RefSegmentTarget, Residue, SectionKind, SeqId, SubRank, TaxId, canonicalize_polymer_gap_runs,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{SignalPeptideExcisionInput, build_n_terminal_sp_excised_mask};
use pvault_storage::reader::CentroidProfile;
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
        let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
        let sidecar_path = self
            .reader
            .storage()
            .local_index_path()
            .map(p3djoin_companion_path)?;
        let cached = try_load_p3djoin_sidecar(&sidecar_path, &stamp)?;
        let _ = self.p3d_join_cache.set(cached);
        self.p3d_join_cache.get()
    }

    /// Returns `true` if a valid prebuilt `<vault>.p3djoin` sidecar is already loaded or
    /// memory-mappable in $O(1)$ without triggering a full-vault scan.
    #[inline]
    #[must_use]
    pub fn has_prebuilt_p3d_join(&self) -> bool {
        self.prebuilt_p3d_join_bitmaps().is_some()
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

    /// Returns the cached or prebuilt [`P3dJoinIndex`] for this service's companion `.p3d` vault.
    #[inline]
    #[must_use]
    pub fn p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        if let Some(idx) = self.p3d_join_cache.get() {
            return Some(idx);
        }
        self.init_p3d_join_bitmaps_slow()
    }

    #[cold]
    fn init_p3d_join_bitmaps_slow(&self) -> Option<&P3dJoinIndex> {
        if !self.requires_p3d_join_sidecar() {
            return None;
        }
        let p3d = self.structure_vault.as_ref()?;
        if self.p3d_join_policy == P3dJoinLoadPolicy::PrebuiltSidecarOnly {
            return self.prebuilt_p3d_join_bitmaps();
        }
        Some(self.p3d_join_cache.get_or_init(|| {
            let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
            let sidecar_path = self
                .reader
                .storage()
                .local_index_path()
                .map(p3djoin_companion_path);
            if let Some(ref sp) = sidecar_path
                && let Some(cached) = try_load_p3djoin_sidecar(sp, &stamp)
            {
                return cached;
            }

            let built = self.build_p3d_join_index(p3d);
            if let Some(ref sp) = sidecar_path {
                try_save_p3djoin_sidecar(sp, &stamp, &built);
            }
            built
        }))
    }

    /// Synchronously validates and `mmap`-loads a prebuilt `<vault>.p3djoin` (`P3D_JOIN_VERSION == 10`,
    /// or legacy `v9`/`v8`) sidecar without ever rebuilding at runtime (`INV-P3DJOIN-SERVER-FAILFAST-3`).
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
        let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
        let Some(cached) = try_load_p3djoin_sidecar(&sidecar_path, &stamp) else {
            let reason = if sidecar_path.exists() {
                format!(
                    "stale, corrupt, or schema/parent-stamp mismatched (expected P3D_JOIN_VERSION={P3D_JOIN_VERSION} or legacy P3D_JOIN_VERSION={P3D_JOIN_LEGACY_V9_VERSION} / P3D_JOIN_VERSION={P3D_JOIN_LEGACY_V8_VERSION})"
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

    /// Offline helper that builds a fresh `P3dJoinIndex` (`P3D_JOIN_VERSION == 10`), writes `<vault>.p3djoin`
    /// atomically via `.tmp.<pid>.<nonce>` + `File::sync_all()` + `rename` + `sync_parent_dir`,
    /// verifies `mmap` reload, and returns telemetry stats.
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
        let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
        let built = self.build_p3d_join_index(p3d);
        let bytes_written = save_p3djoin_sidecar(&sidecar_path, &stamp, &built)?;
        let loaded = try_load_p3djoin_sidecar(&sidecar_path, &stamp).ok_or_else(|| {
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
            cluster_pdb_clusters: loaded
                .cluster_pdb_index
                .as_ref()
                .map_or(0, |idx| idx.cluster_count() as u64),
            cluster_pdb_entries: loaded
                .cluster_pdb_index
                .as_ref()
                .map_or(0, |idx| idx.entry_count() as u64),
            cluster_compartment_clusters: loaded
                .cluster_compartments
                .as_ref()
                .map_or(0, |m| m.len() as u64),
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
    /// on virtual tier vaults (`pfam_a_seed`, `pfam_a_full`) avoid re-intersecting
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

    /// Returns the exact $O(1)$ count of sequences in this vault linked to `.p3d` structures
    /// without ever triggering a runtime full-vault join scan (`INV-INGEST-OVER-STARTUP`).
    #[must_use]
    pub fn o1_sequences_with_3d_count(&self) -> u64 {
        let Some(ref p3d) = self.structure_vault else {
            return 0;
        };
        if self.is_coindexed_p3d() {
            let num_chains = p3d.index_view().header().num_chains;
            return match self.universe_mask {
                Some(ref umask) => u32::try_from(num_chains)
                    .map_or_else(|_| umask.len(), |n| umask.range_cardinality(0..n)),
                None => num_chains.min(self.reader.index_view().header().num_seqs),
            };
        }
        self.prebuilt_p3d_join_bitmaps()
            .map_or(0, |join_idx| self.p3d_universe_acc_count(join_idx))
    }

    /// Fast boolean check testing whether `seq_id` has a homology-certified `.p3d`-linked 3D conformation
    /// (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
    ///
    /// Guarantees `lookup(sid).has_3d == (sid ∈ eval(WHERE has_3d = true))` across all vault sizes
    /// with zero unverified accession/length fallbacks.
    #[must_use]
    pub fn has_3d_for_seq(&self, seq_id: SeqId) -> bool {
        let Some(ref p3d) = self.structure_vault else {
            return false;
        };
        if self.reader.seq_entry(seq_id).is_none() {
            return false;
        }
        if self
            .universe_mask()
            .is_some_and(|umask| !umask.contains(seq_id.get()))
        {
            return false;
        }
        if self.is_coindexed_p3d() {
            return u64::from(seq_id.get()) < p3d.index_view().header().num_chains;
        }
        if self.requires_p3d_join_sidecar() {
            let Some(join_idx) = self.p3d_join_bitmaps() else {
                return false;
            };
            return self
                .p3d_acc_matches_for_universe(join_idx)
                .contains(seq_id.get());
        }
        let mut run_entries = Vec::new();
        let mut scratch_seq = Vec::new();
        let mut scratch_chain = Vec::new();
        self.certify_exempt_p3d_entries_for_seq(
            p3d,
            seq_id,
            &mut run_entries,
            &mut scratch_seq,
            &mut scratch_chain,
        );
        !run_entries.is_empty()
    }

    /// Returns the first `SeqId` inside `cluster_id` (preferring the centroid `first_seq_id`) that has
    /// a certified linked `.p3d` 3D conformation (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
    #[must_use]
    pub fn first_3d_seq_in_cluster(&self, cluster_id: ClusterId) -> Option<SeqId> {
        let meta = self.reader.cluster_meta(cluster_id)?;
        let p3d = self.structure_vault.as_ref()?;
        if self.is_coindexed_p3d() {
            let num_chains = p3d.index_view().header().num_chains;
            for raw_id in meta.seq_id_range() {
                if u64::from(raw_id) < num_chains
                    && self.universe_mask().is_none_or(|u| u.contains(raw_id))
                {
                    return SeqId::new(raw_id);
                }
            }
            return None;
        }
        if self.requires_p3d_join_sidecar() {
            let join_idx = self.p3d_join_bitmaps()?;
            if !join_idx.clusters_with_3d.contains(cluster_id.get()) {
                return None;
            }
            let acc_bm = self.p3d_acc_matches_for_universe(join_idx);
            let centroid_sid = SeqId::new(meta.first_seq_id)?;
            if acc_bm.contains(centroid_sid.get()) {
                return Some(centroid_sid);
            }
            let first_raw = acc_bm.range(meta.seq_id_range()).next()?;
            return SeqId::new(first_raw);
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

    /// Fast boolean check testing whether `cluster_id` contains $\ge 1$ member with a certified 3D conformation.
    #[inline]
    #[must_use]
    pub fn cluster_has_3d(&self, cluster_id: ClusterId) -> bool {
        if self.requires_p3d_join_sidecar() {
            let Some(join_idx) = self.p3d_join_bitmaps() else {
                return false;
            };
            if !join_idx.clusters_with_3d.contains(cluster_id.get()) {
                return false;
            }
            if self.universe_mask.is_none() {
                return true;
            }
            let Some(meta) = self.reader.cluster_meta(cluster_id) else {
                return false;
            };
            return self
                .p3d_acc_matches_for_universe(join_idx)
                .range_cardinality(meta.seq_id_range())
                > 0;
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
            vep: Some(self.vep_status.clone()),
            topo: Some(self.topo_status.clone()),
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
        self.inspect_cluster_filtered_inner(
            selector,
            top_k_cols,
            candidate_seqs,
            ClusterColumnDetailPolicy::SummaryOnly,
        )
        .map(|res| res.dto)
    }

    /// Single-pass cluster inspection returning both [`ClusterInspectionDto`] and the full per-column
    /// conservation + optional 3D structural mapping rows for MCP drill-down artifacts
    /// (`INV-W2A-ZERO-REDUNDANT-PASS-4`).
    pub fn inspect_cluster_filtered_with_columns(
        &self,
        selector: ClusterSelector<'_>,
        top_k_cols: usize,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ClusterInspectionWithColumns> {
        self.inspect_cluster_filtered_inner(
            selector,
            top_k_cols,
            candidate_seqs,
            ClusterColumnDetailPolicy::FullColumns,
        )
    }

    fn inspect_cluster_filtered_inner(
        &self,
        selector: ClusterSelector<'_>,
        top_k_cols: usize,
        candidate_seqs: Option<&RoaringBitmap>,
        detail_policy: ClusterColumnDetailPolicy,
    ) -> anyhow::Result<ClusterInspectionWithColumns> {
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

        let (family_id, family_name) = match self.reader.explicit_family_for_cluster(cluster_id) {
            Some((fid, fname)) => (Some(fid.get()), Some(fname.into_owned())),
            None => (None, None),
        };
        let centroid_seq_id = meta.first_seq_id;
        let (centroid_accession, centroid_description) = SeqId::new(centroid_seq_id)
            .and_then(|sid| meta_index.get_header(sid).ok())
            .unwrap_or_else(|| (format!("seq_{centroid_seq_id}"), String::new()));
        let centroid_is_fragment =
            self.is_cluster_centroid_fragment(centroid_seq_id, &centroid_description);

        let spatial_out =
            self.compute_cluster_spatial_and_cofactors(cluster_id, &profile, detail_policy);
        let (columns, has_3d_mapping) = match detail_policy {
            ClusterColumnDetailPolicy::SummaryOnly => (Vec::new(), false),
            ClusterColumnDetailPolicy::FullColumns => {
                let has_3d = spatial_out.col_3d_contexts.is_some();
                let rows = Self::build_all_column_conservation_rows(
                    &profile,
                    spatial_out.col_3d_contexts.as_deref(),
                );
                (rows, has_3d)
            }
        };
        let (intact_n_term_count, intact_c_term_count) = self
            .resolve_cluster_intact_termini_counts(cluster_id, meta.seq_id_range(), candidate_seqs);

        let conserved_columns_frame_accession =
            (!centroid_accession.is_empty()).then(|| centroid_accession.clone());

        let dto = ClusterInspectionDto {
            cluster_id: cluster_id.get(),
            entity_kind: self.reader.entity_kind(),
            family_id,
            family_name,
            centroid_seq_id,
            centroid_accession,
            centroid_description,
            centroid_is_fragment,
            member_count: taxon_summary.evaluated_member_count,
            intact_n_term_count,
            intact_c_term_count,
            centroid_len: meta.centroid_len,
            mean_pct_id: taxon_summary.mean_pct_id,
            distinct_tax_count: taxon_summary.distinct_tax_count,
            neff: profile.neff,
            neff_per_sqrt_len: profile.neff_per_sqrt_len,
            cluster_neff: Some(profile.neff),
            neff_basis: Some(pvault_core::types::NeffBasisKind::HorvitzThompsonCluster),
            msa_pool_rows: None,
            foldability_tier: profile.foldability_tier.as_str().to_owned(),
            conserved_columns_frame_accession,
            most_conserved_columns: col_dtos,
            top_superkingdoms: taxon_summary.top_superkingdoms,
            top_clades: taxon_summary.top_clades,
            top_tax_ids: taxon_summary.top_tax_ids,
            consensus_preview,
            spatial_conservation: spatial_out.summary,
            bound_cofactors: spatial_out.bound_cofactors,
            cofactor_contact_positions: spatial_out.cofactor_contact_positions,
            alignment_basis: Some(crate::reader::TreeAlignmentBasis::SingleClusterMsa),
            saturated_pair_fraction: None,
            cluster_count: None,
            clusters_evaluated: None,
            anchor_cluster_id: None,
            anchor_origin: None,
            cluster_alignments: Vec::new(),
            abstained_clusters: None,
        };
        Ok(ClusterInspectionWithColumns {
            dto,
            columns,
            has_3d_mapping,
        })
    }

    /// Builds complete per-column conservation rows sharing exact 1:1 equations with
    /// [`Self::build_most_conserved_columns`] (`INV-W2A-SCI-EXACTNESS-5`).
    pub(crate) fn build_all_column_conservation_rows(
        profile: &CladeConservationProfile,
        col_3d: Option<&[Option<ClusterColumn3dContext>]>,
    ) -> Vec<ClusterColumnConservationRow> {
        let denom = profile.matched_seq_count.max(1) as f32;
        profile
            .columns
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let non_gap: u32 = c.top_residues.iter().map(|r| r.count).sum();
                let conservation = if non_gap > 0 {
                    (c.top_residues[0].count as f32) / denom
                } else {
                    0.0
                };
                ClusterColumnConservationRow {
                    col_1based: c.col_idx.to_1based(),
                    dominant_aa: char::from(c.dominant_residue.to_ascii_upper()),
                    occupancy: (c.occupancy * 1000.0).round() / 1000.0,
                    shannon_entropy_bits: (c.shannon_entropy_bits * 1000.0).round() / 1000.0,
                    conservation: (conservation * 1000.0).round() / 1000.0,
                    context_3d: col_3d.and_then(|s| s.get(idx).copied().flatten()),
                }
            })
            .collect()
    }

    pub(crate) fn build_most_conserved_columns(
        profile: &CladeConservationProfile,
        top_k_cols: usize,
    ) -> Vec<ConservedColumnDto> {
        let denom = profile.matched_seq_count.max(1) as f32;
        let mut col_dtos: Vec<ConservedColumnDto> = profile
            .columns
            .iter()
            .map(|c| {
                let non_gap: u32 = c.top_residues.iter().map(|r| r.count).sum();
                let conservation = if non_gap > 0 {
                    (c.top_residues[0].count as f32) / denom
                } else {
                    0.0
                };
                ConservedColumnDto {
                    col_1based: c.col_idx.to_1based(),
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
                .then_with(|| a.col_1based.cmp(&b.col_1based))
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
        let (top_tax_ids, top_superkingdoms, top_clades) =
            rollup_cluster_taxon_summary(meta_index, tax_counts);
        let mean_pct_id = if evaluated_members > 0 {
            sum_pct_id / u64::from(evaluated_members)
        } else {
            100
        };
        ClusterTaxonSummary {
            evaluated_member_count: evaluated_members,
            mean_pct_id,
            distinct_tax_count,
            top_superkingdoms,
            top_clades,
            top_tax_ids,
        }
    }

    fn is_cluster_centroid_fragment(&self, centroid_seq_id: u32, description: &str) -> bool {
        if self.reader.entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice {
            return false;
        }
        let incomplete_termini = SeqId::new(centroid_seq_id).is_some_and(|sid| {
            let t = self.reader.seq_termini_at(sid);
            !t.has_intact_n_term() || !t.has_intact_c_term()
        });
        incomplete_termini || contains_ascii_ci(description, "(fragment)")
    }

    fn resolve_cluster_intact_termini_counts(
        &self,
        cluster_id: ClusterId,
        seq_id_range: core::ops::Range<u32>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (Option<u32>, Option<u32>) {
        if self.reader.entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice {
            return (None, None);
        }
        let (n_cnt, c_cnt) = match candidate_seqs {
            None => self.reader.count_intact_termini_in_cluster(cluster_id),
            Some(bm) => {
                let mut n_cnt = 0u32;
                let mut c_cnt = 0u32;
                for raw_sid in bm.range(seq_id_range) {
                    if let Some(sid) = SeqId::new(raw_sid) {
                        let t = self.reader.seq_termini_at(sid);
                        n_cnt += u32::from(t.has_intact_n_term());
                        c_cnt += u32::from(t.has_intact_c_term());
                    }
                }
                (n_cnt, c_cnt)
            }
        };
        (Some(n_cnt), Some(c_cnt))
    }

    /// Resolves authoritative curated Swiss-Prot `SignalPeptideOverride` when evaluating a full-length
    /// `.pvault` entry on a curated-SP vault (`INV-W9-EXACT-VAULT-PARITY-9`, `INV-LANE-A-2`).
    #[must_use]
    pub(crate) fn resolve_signal_peptide_override_for_seq(
        &self,
        seq_id: SeqId,
        origin_0based: u16,
        ref_segments_empty: bool,
        seq_len: usize,
        active_len: usize,
    ) -> SignalPeptideOverride {
        if self.reader.has_curated_signal_peptide()
            && origin_0based == 0
            && ref_segments_empty
            && seq_len == active_len
            && let Some(soa) = self.reader.index_view().soa_biophys()
        {
            return SignalPeptideOverride::Curated {
                has_signal_peptide: soa.has_signal_peptide(seq_id.get() as usize),
                cleavage_end: None,
            };
        }
        SignalPeptideOverride::Predicted
    }

    /// Maps each 0-based residue of cluster member `seq_id` to its exact stored `CentroidCol0`
    /// directly from Section 5's `MemberFrameView` `DeltaOp` stream (zero DP realignment on
    /// twilight-zone Pfam families; `INV-LANE-A-1`).
    fn resolve_stored_member_to_centroid_cols(
        &self,
        cluster_id: ClusterId,
        seq_id: SeqId,
        centroid_prof: &CentroidProfile,
    ) -> Option<Vec<Option<CentroidCol0>>> {
        let view = self.reader.index_view();
        let meta = view.cluster_meta(cluster_id)?;
        let (entry, role) = view.resolve_cluster_member(cluster_id, &meta, seq_id)?;
        match role {
            ClusterMemberRole::Centroid => Some(
                (0..centroid_prof.residues.len())
                    .map(CentroidCol0::try_from_usize)
                    .collect(),
            ),
            ClusterMemberRole::DeltaRecord { .. } => {
                let extent = meta.delta_extent()?;
                let block_bytes = self.reader.storage().fetch_extent(extent).ok()?;
                let rec = role.slice_from_block(&block_bytes)?;
                let frame = MemberFrameView::parse_unbounded(rec).ok()?;
                let mut cols = Vec::with_capacity(usize::from(entry.seq_len));
                cols.resize(usize::from(frame.n_prefix_len), None);
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: self.reader.decode_luts(),
                    centroid: &centroid_prof.residues,
                    col_entropy_bins: &centroid_prof.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let mut visitor = MemberToCentroidColsVisitor { cols: &mut cols };
                drive_rans_delta_visitor(&ctx, frame.core_delta, &mut visitor).ok()?;
                cols.resize(
                    cols.len().saturating_add(usize::from(frame.c_suffix_len)),
                    None,
                );
                Some(cols)
            }
        }
    }

    /// Single-source projection mapping each 3D `ModelAtom` (`0..active_residues.len()`) to
    /// `(col_entropies, atom_to_centroid_col)` shared by BOTH `inspect_cluster` and
    /// `measure_3d_geometry` (`INV-LANE-A-1`).
    ///
    /// Composes `FrameProjection<ModelAtom, Member>` with the cluster's exact stored
    /// `MemberFrameView` alignment whenever readable (falling back to pairwise
    /// `FrameProjection<ModelAtom, CentroidCol>`), and emits `f32::NAN` for unaligned atoms so
    /// unaligned insertions/overhangs never contaminate $8\text{ \AA}$ entropy pooling or Moran's $I$.
    pub(crate) fn project_cluster_atoms_to_centroid_cols(
        &self,
        cluster_id: ClusterId,
        seq_id: SeqId,
        member_residues: &[Residue],
        active_residues: &[Residue],
    ) -> Option<Vec<Option<CentroidCol1>>> {
        let centroid_prof = self.reader.unpack_centroid_profile(cluster_id).ok()?;
        let n = active_residues.len();
        let mut atom_to_centroid_col = Vec::with_capacity(n);

        if let Some(member_cols) =
            self.resolve_stored_member_to_centroid_cols(cluster_id, seq_id, &centroid_prof)
            && member_cols.len() == member_residues.len()
        {
            let atom_to_member =
                FrameProjection::<ModelAtom, Member>::build(active_residues, member_residues);
            for a_idx in 0..n {
                let c0 = ModelAtomIdx0::try_from_usize(a_idx)
                    .and_then(|a0| atom_to_member.project_0based(a0))
                    .and_then(|m0| member_cols.get(m0.as_usize()).copied().flatten());
                atom_to_centroid_col.push(c0.map(CentroidCol0::to_1based));
            }
            return Some(atom_to_centroid_col);
        }

        let proj = FrameProjection::<ModelAtom, CentroidCol>::build(
            active_residues,
            &centroid_prof.residues,
        );
        if proj.aligned_pair_count() < 12.min(centroid_prof.residues.len()) {
            return None;
        }
        for a_idx in 0..n {
            let c0 = ModelAtomIdx0::try_from_usize(a_idx).and_then(|a0| proj.project_0based(a0));
            atom_to_centroid_col.push(c0.map(CentroidCol0::to_1based));
        }
        Some(atom_to_centroid_col)
    }

    pub(crate) fn project_cluster_entropies_and_cols(
        &self,
        cluster_id: ClusterId,
        seq_id: SeqId,
        member_residues: &[Residue],
        active_residues: &[Residue],
        profile: &CladeConservationProfile,
    ) -> Option<(Vec<f32>, Vec<Option<CentroidCol1>>)> {
        let centroid_prof = self.reader.unpack_centroid_profile(cluster_id).ok()?;
        let n = active_residues.len();
        let mut atom_to_centroid_col = Vec::with_capacity(n);
        let mut col_entropies = Vec::with_capacity(n);

        if let Some(member_cols) =
            self.resolve_stored_member_to_centroid_cols(cluster_id, seq_id, &centroid_prof)
            && member_cols.len() == member_residues.len()
        {
            let atom_to_member =
                FrameProjection::<ModelAtom, Member>::build(active_residues, member_residues);
            for a_idx in 0..n {
                let c0 = ModelAtomIdx0::try_from_usize(a_idx)
                    .and_then(|a0| atom_to_member.project_0based(a0))
                    .and_then(|m0| member_cols.get(m0.as_usize()).copied().flatten());
                atom_to_centroid_col.push(c0.map(CentroidCol0::to_1based));
                let h = c0
                    .and_then(|col| profile.columns.get(col.as_usize()))
                    .map_or(f32::NAN, |c| c.shannon_entropy_bits);
                col_entropies.push(h);
            }
            return Some((col_entropies, atom_to_centroid_col));
        }

        let proj = FrameProjection::<ModelAtom, CentroidCol>::build(
            active_residues,
            &centroid_prof.residues,
        );
        for a_idx in 0..n {
            let c0 = ModelAtomIdx0::try_from_usize(a_idx).and_then(|a0| proj.project_0based(a0));
            atom_to_centroid_col.push(c0.map(CentroidCol0::to_1based));
            let h = c0
                .and_then(|col| profile.columns.get(col.as_usize()))
                .map_or(f32::NAN, |c| c.shannon_entropy_bits);
            col_entropies.push(h);
        }
        Some((col_entropies, atom_to_centroid_col))
    }

    fn resolve_cluster_spatial_origin_0based(
        &self,
        sid: SeqId,
        resolved_3d: &pvault_storage::p3d::ResolvedSequenceEnsemble3D,
        atoms_len: usize,
        member_len: usize,
    ) -> u16 {
        let span_start = resolved_3d.span.map_or(0, |s| s.start().get());
        if span_start > 0 {
            return span_start;
        }
        let is_unrebased_domain_only = resolved_3d.full_chain_len.map(usize::from)
            == Some(atoms_len)
            && atoms_len == member_len;
        if is_unrebased_domain_only
            && let Some((s1, _)) = self.explicit_canonical_domain_for_seq(sid)
        {
            return s1.get().saturating_sub(1);
        }
        0
    }

    fn evaluate_cluster_spatial_summary(
        &self,
        ctx: &ClusterSpatialEvalCtx<'_>,
        profile_len: usize,
        detail_policy: ClusterColumnDetailPolicy,
    ) -> (
        pvault_3d::SpatialConservationSummaryDto<Canonical>,
        Option<Vec<Option<ClusterColumn3dContext>>>,
    ) {
        let origin_0based = self.resolve_cluster_spatial_origin_0based(
            ctx.sid,
            ctx.resolved_3d,
            ctx.atoms0.len(),
            ctx.residues.len(),
        );
        let canon_gaps = canonicalize_polymer_gap_runs(
            &ctx.resolved_3d.ensemble.state0.gap_runs,
            ctx.atoms0.len(),
        );
        let sp_override = self.resolve_signal_peptide_override_for_seq(
            ctx.sid,
            origin_0based,
            true,
            ctx.residues.len(),
            ctx.active_slice.len(),
        );
        let sp_excised_mask = build_n_terminal_sp_excised_mask(&SignalPeptideExcisionInput {
            origin_0based,
            seq_residues: ctx.active_slice,
            canon_gap_runs: canon_gaps.as_ref(),
            termini: ctx.resolved_3d.termini,
            signal_peptide_override: sp_override,
            ref_segments: &[],
            ref_segment_target: RefSegmentTarget::PrimaryAccession,
        });
        let is_exp = ctx
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental);
        let chi_frame = (!(is_exp
            && ctx
                .resolved_3d
                .resolution_angstroms
                .is_some_and(|r| r > 3.50)))
        .then_some(&ctx.resolved_3d.ensemble.state0);
        let mut porphyrin_direct_metal_contacts_0based: Vec<u16> = ctx
            .resolved_3d
            .ligand_contacts
            .iter()
            .filter(|lig| lig.code.is_porphyrin_heme())
            .flat_map(|lig| lig.direct_metal_contact_positions.iter().copied())
            .collect();
        porphyrin_direct_metal_contacts_0based.sort_unstable();
        porphyrin_direct_metal_contacts_0based.dedup();
        let holo_masks =
            pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
                atoms: ctx.atoms0,
                template_residues: ctx.active_slice,
                construct_atom_residues: None,
                unmapped_atom_exclude_mask: None,
                polymer_gap_runs: canon_gaps.as_ref(),
                bound_cofactors: &ctx.resolved_3d.bound_cofactors,
                raw_cofactor_contacts_0based: &ctx.resolved_3d.cofactor_contact_positions,
                porphyrin_direct_metal_contacts_0based: &porphyrin_direct_metal_contacts_0based,
                chi_frame,
            });
        let coord_mode = pvault_3d::HseCoordinateMode::PolymerRebased { origin_0based };
        let (hotspots, mut mapped) =
            pvault_3d::compute_spatial_conservation_hse_sap_in_with_centroid_cols::<Canonical>(
                &pvault_3d::HseSapInput {
                    residues: Some(ctx.active_slice),
                    chi_frame,
                    col_entropies: Some(ctx.col_entropies),
                    quality_track: pvault_3d::PerResidue3dQuality::from_quality_q(
                        is_exp,
                        &ctx.resolved_3d.ensemble.state0.quality_q,
                    ),
                    min_predicted_plddt: 70,
                    excised_atom_mask: sp_excised_mask.as_deref(),
                    motif_metal_ligand_mask: holo_masks.metal_mask_slice(),
                    motif_binuclear_ligand_mask: holo_masks.binuclear_mask_slice(),
                    authoritative_disulfide_pairs: &ctx.resolved_3d.disulfide_pairs,
                    authoritative_interchain_disulfide_positions: &ctx
                        .resolved_3d
                        .interchain_disulfide_positions,
                    polymer_gap_runs: canon_gaps.as_ref(),
                    coord_mode,
                    ..pvault_3d::HseSapInput::new(ctx.atoms0)
                },
                Some(ctx.atom_to_centroid_col),
            );
        mapped.structure_accession = ctx
            .resolved_3d
            .primary_accession
            .clone()
            .or_else(|| self.reader.metadata().get_accession(ctx.sid).ok());

        let col_3d = match detail_policy {
            ClusterColumnDetailPolicy::SummaryOnly => None,
            ClusterColumnDetailPolicy::FullColumns => Some(build_cluster_col_3d_contexts(
                ctx,
                canon_gaps.as_ref(),
                coord_mode,
                &hotspots,
                profile_len,
            )),
        };
        (mapped, col_3d)
    }

    fn compute_cluster_spatial_and_cofactors(
        &self,
        cluster_id: ClusterId,
        profile: &CladeConservationProfile,
        detail_policy: ClusterColumnDetailPolicy,
    ) -> ClusterSpatialAndCofactors {
        let Some(sid) = self.first_3d_seq_in_cluster(cluster_id) else {
            return ClusterSpatialAndCofactors::empty();
        };
        let Ok(residues) = self.reader.decode_sequence(sid) else {
            return ClusterSpatialAndCofactors::empty();
        };
        let Ok(resolved_3d) = self.resolve_sequence_ensemble_3d(sid, &residues) else {
            return ClusterSpatialAndCofactors::empty();
        };
        let active_residues: &[Residue] =
            if resolved_3d.chain_residues.len() == resolved_3d.ensemble.state0.len() {
                &resolved_3d.chain_residues
            } else {
                &residues
            };
        let mut projected_contacts = Vec::new();
        let evaluated = resolved_3d
            .ensemble
            .state0
            .reconstruct_full(active_residues)
            .ok()
            .and_then(|atoms0| {
                let active_slice = &active_residues[..atoms0.len().min(active_residues.len())];
                let (col_entropies, atom_to_centroid_col) = self
                    .project_cluster_entropies_and_cols(
                        cluster_id,
                        sid,
                        &residues,
                        active_slice,
                        profile,
                    )?;
                for &raw_pos in &resolved_3d.cofactor_contact_positions {
                    if let Some(c1) = atom_to_centroid_col
                        .get(usize::from(raw_pos))
                        .copied()
                        .flatten()
                        && !projected_contacts.contains(&c1)
                    {
                        projected_contacts.push(c1);
                    }
                }
                projected_contacts.sort_unstable();
                Some(self.evaluate_cluster_spatial_summary(
                    &ClusterSpatialEvalCtx {
                        sid,
                        resolved_3d: &resolved_3d,
                        residues: &residues,
                        active_slice,
                        atoms0: &atoms0,
                        col_entropies: &col_entropies,
                        atom_to_centroid_col: &atom_to_centroid_col,
                    },
                    profile.columns.len(),
                    detail_policy,
                ))
            });
        let (summary, col_3d_contexts) = match evaluated {
            Some((s, c)) => (Some(s), c),
            None => (None, None),
        };
        ClusterSpatialAndCofactors {
            summary,
            col_3d_contexts,
            bound_cofactors: resolved_3d
                .bound_cofactors
                .iter()
                .map(|c| c.as_str().to_owned())
                .collect(),
            cofactor_contact_positions: projected_contacts,
        }
    }
}

struct MemberToCentroidColsVisitor<'a> {
    cols: &'a mut Vec<Option<CentroidCol0>>,
}

impl DeltaOpVisitor for MemberToCentroidColsVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        _start_pos: usize,
        _op_count: usize,
        _c_len: usize,
    ) -> anyhow::Result<core::ops::ControlFlow<()>> {
        Ok(core::ops::ControlFlow::Continue(()))
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        _centroid: &[Residue],
    ) -> anyhow::Result<()> {
        for offset in 0..run_len {
            self.cols.push(CentroidCol0::try_from_usize(c_pos + offset));
        }
        Ok(())
    }

    #[inline]
    fn on_sub_start(&mut self, _c_pos: usize, _run_len: usize) -> anyhow::Result<()> {
        Ok(())
    }

    #[inline]
    fn resolve_sub_ref(&self, col: usize, centroid: &[Residue]) -> anyhow::Result<Residue> {
        Ok(centroid.get(col).copied().unwrap_or(Residue::A))
    }

    #[inline]
    fn on_sub_step(&mut self, col: usize, _ref_aa: Residue, _rank: SubRank) -> anyhow::Result<()> {
        self.cols.push(CentroidCol0::try_from_usize(col));
        Ok(())
    }

    #[inline]
    fn on_ins_start(&mut self, _c_pos: usize, _run_len: usize) -> anyhow::Result<()> {
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, _ins_aa: Residue) -> anyhow::Result<()> {
        self.cols.push(None);
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, _c_pos: usize, _run_len: usize, _c_len: usize) -> anyhow::Result<()> {
        Ok(())
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ClusterColumnDetailPolicy {
    SummaryOnly = 1,
    FullColumns = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ClusterColumnDetailPolicy>>() == 1);

struct ClusterSpatialAndCofactors {
    summary: Option<pvault_3d::SpatialConservationSummaryDto<Canonical>>,
    col_3d_contexts: Option<Vec<Option<ClusterColumn3dContext>>>,
    bound_cofactors: Vec<String>,
    cofactor_contact_positions: Vec<CentroidCol1>,
}

impl ClusterSpatialAndCofactors {
    fn empty() -> Self {
        Self {
            summary: None,
            col_3d_contexts: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    }
}

fn build_cluster_col_3d_contexts(
    ctx: &ClusterSpatialEvalCtx<'_>,
    canon_gaps: &[pvault_core::types::PolymerGapRun],
    coord_mode: pvault_3d::HseCoordinateMode<'_>,
    hotspots: &[pvault_3d::ResidueSpatialHotspot],
    profile_len: usize,
) -> Vec<Option<ClusterColumn3dContext>> {
    let dssp = pvault_3d::compute_dssp_secondary_structure_with_gaps(
        ctx.atoms0,
        Some(ctx.active_slice),
        canon_gaps,
    );
    let mut per_col = vec![None; profile_len];
    for (atom_idx, spot) in hotspots.iter().enumerate() {
        let Some(c1) = ctx.atom_to_centroid_col.get(atom_idx).copied().flatten() else {
            continue;
        };
        let col_idx = usize::from(c1.get().saturating_sub(1));
        let Some(slot) = per_col.get_mut(col_idx) else {
            continue;
        };
        if slot.is_some() {
            continue;
        }
        let Some(pos1) = coord_mode.atom_to_pos1_opt(canon_gaps, ctx.atoms0.len(), atom_idx) else {
            continue;
        };
        let dssp_char = dssp
            .states
            .get(atom_idx)
            .copied()
            .map_or('C', pvault_3d::dssp_q3_char);
        *slot = Some(ClusterColumn3dContext {
            residue_1based: CanonicalPos1::from_nonzero(pos1.as_nonzero()),
            hse_up: spot.hse_up,
            dssp: dssp_char,
            quadrant: spot.quadrant,
        });
    }
    per_col
}

struct ClusterSpatialEvalCtx<'a> {
    sid: SeqId,
    resolved_3d: &'a pvault_storage::p3d::ResolvedSequenceEnsemble3D,
    residues: &'a [Residue],
    active_slice: &'a [Residue],
    atoms0: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    col_entropies: &'a [f32],
    atom_to_centroid_col: &'a [Option<CentroidCol1>],
}

struct ClusterTaxonSummary {
    evaluated_member_count: u32,
    mean_pct_id: u64,
    distinct_tax_count: usize,
    top_superkingdoms: Vec<TaxonCountDto>,
    top_clades: Vec<TaxonCountDto>,
    top_tax_ids: Vec<TaxonCountDto>,
}

/// ASCII case-insensitive substring check without heap allocation.
#[inline]
fn contains_ascii_ci(haystack: &str, needle_lower: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle_lower.as_bytes();
    if nb.is_empty() || nb.len() > hb.len() {
        return false;
    }
    hb.windows(nb.len())
        .any(|w| w.iter().zip(nb).all(|(&a, &b)| a.to_ascii_lowercase() == b))
}

fn finalize_taxon_rollup(
    counts: HashMap<TaxId, u64>,
    limit: usize,
    meta_index: &pvault_storage::metadata::MetadataIndex,
) -> Vec<TaxonCountDto> {
    let mut out: Vec<TaxonCountDto> = counts
        .into_iter()
        .map(|(tax_id, count)| TaxonCountDto {
            tax_id,
            taxon_label: String::new(),
            count,
        })
        .collect();
    out.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.tax_id.cmp(&b.tax_id)));
    out.truncate(limit);
    for entry in &mut out {
        entry.taxon_label = meta_index.taxon_display_label(entry.tax_id);
    }
    out
}

/// Shared $O(|U|)$ cluster taxonomy rollup over deduplicated leaf `tax_counts` producing
/// `(top_tax_ids, top_superkingdoms, top_clades)` (`INV-CLUSTER-TAX-DOMINANCE-1`).
pub(crate) fn rollup_cluster_taxon_summary(
    meta_index: &pvault_storage::metadata::MetadataIndex,
    tax_counts: HashMap<TaxId, u64>,
) -> (Vec<TaxonCountDto>, Vec<TaxonCountDto>, Vec<TaxonCountDto>) {
    let mut superkingdom_counts: HashMap<TaxId, u64> = HashMap::new();
    let mut clade_counts: HashMap<TaxId, u64> = HashMap::new();
    if let Some(pvtax) = meta_index.taxonomy() {
        for (&tax_id, &count) in &tax_counts {
            if let Some(sk) = pvtax.superkingdom_tax_id(tax_id) {
                *superkingdom_counts.entry(sk).or_insert(0) += count;
            }
            if let Some(clade) = pvtax.ancestor_at_dominant_clade_rank(tax_id) {
                *clade_counts.entry(clade).or_insert(0) += count;
            }
        }
    }
    let top_tax_ids = finalize_taxon_rollup(tax_counts, 10, meta_index);
    let top_superkingdoms = finalize_taxon_rollup(superkingdom_counts, 5, meta_index);
    let top_clades = finalize_taxon_rollup(clade_counts, 10, meta_index);
    (top_tax_ids, top_superkingdoms, top_clades)
}
