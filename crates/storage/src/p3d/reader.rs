//! Zero-Copy `.p3d` Query & Cross-Table Biological Identity Join Engine (`pvault_storage::p3d::reader`).

use super::backend::LocalP3dMmapStorage;
use super::format::{
    AccessionDomainQuery, ChainLookupQuery, ConformationComparisonDto, CrossTableJoinKey,
    Geometry3dReportDto, P3D_FLAG_HAS_PACKED_RESIDUES, P3dChainSearchHitDto, P3dChainSelector,
    P3dPinnedIndexView, P3dStructuralQueryInput, P3dStructuralSearchHitDto,
    ResidueContactMeasurementDto, ResidueContactQuery, ResolvedP3dChain, StoredEnsemble3D,
};
use crate::backend::VaultStorage;
use crate::format::IntegrityPolicy;
use crate::metadata::MetadataIndex;
use core::num::NonZeroU32;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::{
    ANCHOR_STRIDE, AnchoredTorsionFrame, BackboneResidueAtoms, FoldSimilarityClass,
    LddtInclusionRadius, compute_backbone_rmsd, compute_ca_lddt, compute_ca_lddt_normalized,
    compute_kabsch_tm_score, compute_kabsch_tm_score_normalized, dist_sq,
};
use pvault_3d::pdb_ingest::{PdbExportSpec, format_pdb_with_provenance};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_codec::tables::StaticDecodeLutTables;
use pvault_core::packed::{
    packed_5bit_byte_len, unpack_3di_5bit, unpack_3di_5bit_into, unpack_residues_5bit,
    unpack_residues_5bit_into,
};
use pvault_core::search::{
    AlignerScratch, JointDpScore, PrefilterScore, Query3DiScorer, QueryKmerScorer,
    align_joint_1d_3di_into_scratch, align_joint_1d_3di_scratch_targets,
    compute_karlin_altschul_stats, homolog_centroid_len_bounds, score_joint_1d_3di_scratch_targets,
};
use pvault_core::types::{
    ByteExtent, ConformationStateRole, DatasetProvenance, P3dChainId, ProvenanceView, Residue,
    SeqHash64, SeqId, State3Di, StructureSource, TaxId,
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::num::NonZeroU16;
use std::path::Path;

enum FullChainAtomsState {
    NotMaterialized,
    Materialized(Vec<BackboneResidueAtoms>),
}

impl FullChainAtomsState {
    #[inline]
    fn get_or_reconstruct(
        &mut self,
        state0: &AnchoredTorsionFrame,
        seq_residues: &[Residue],
    ) -> anyhow::Result<&[BackboneResidueAtoms]> {
        if let Self::NotMaterialized = self {
            *self = Self::Materialized(state0.reconstruct_full(seq_residues)?);
        }
        match self {
            Self::Materialized(atoms) => Ok(atoms),
            Self::NotMaterialized => unreachable!(),
        }
    }
}

/// Canonical helper evaluating local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$),
/// structural `3Di` state prefixes, and conformational hinge RMSD/TM-score/lDDT.
pub fn evaluate_3d_geometry_report(
    seq_id: u32,
    accession: String,
    seq_residues: &[Residue],
    ensemble: &StoredEnsemble3D,
    precomputed_3di: Option<&[State3Di]>,
    contact_pairs: &[ResidueContactQuery],
) -> anyhow::Result<Geometry3dReportDto> {
    let seq_len = seq_residues.len();
    for pair in contact_pairs {
        let r1 = pair.r1.0 as usize;
        let r2 = pair.r2.0 as usize;
        if r1 >= seq_len || r2 >= seq_len {
            anyhow::bail!("Residue pair ({r1}, {r2}) out of bounds for sequence len {seq_len}");
        }
    }

    let mut pair_distances = Vec::with_capacity(contact_pairs.len());
    for pair in contact_pairs {
        let r1 = pair.r1.0 as usize;
        let r2 = pair.r2.0 as usize;
        let seg1 = ensemble
            .state0
            .reconstruct_segment(seq_residues, r1..r1 + 1)?;
        let seg2 = ensemble
            .state0
            .reconstruct_segment(seq_residues, r2..r2 + 1)?;
        let a1 = &seg1[0];
        let a2 = &seg2[0];

        let ca_dist = dist_sq(a1.ca, a2.ca).sqrt();
        let cb_dist = dist_sq(a1.cb, a2.cb).sqrt();
        let ca_rounded = (ca_dist * 1000.0).round() / 1000.0;
        let cb_rounded = (cb_dist * 1000.0).round() / 1000.0;

        pair_distances.push(ResidueContactMeasurementDto {
            r1: pair.r1.0,
            r2: pair.r2.0,
            anchor_blocks_decoded: [r1 / ANCHOR_STRIDE, r2 / ANCHOR_STRIDE],
            ca_ca_angstroms: ca_rounded,
            cb_cb_angstroms: cb_rounded,
            contact_8a: cb_dist <= 8.0,
        });
    }

    let mut full_atoms0_state = FullChainAtomsState::NotMaterialized;
    let computed_3di;
    let states_3di: &[State3Di] = match precomputed_3di {
        Some(s) if s.len() == seq_len => s,
        _ => {
            let full_atoms0 =
                full_atoms0_state.get_or_reconstruct(&ensemble.state0, seq_residues)?;
            computed_3di = extract_3di_sequence(full_atoms0);
            &computed_3di
        }
    };
    let state3di_prefix_32: String = states_3di
        .iter()
        .take(32)
        .map(|s| char::from(b'A' + (*s as u8).min(20)))
        .collect();

    let conformation_comparison = if ensemble.variant_deltas.is_empty() {
        None
    } else {
        let full_atoms0 = full_atoms0_state.get_or_reconstruct(&ensemble.state0, seq_residues)?;
        let frame1 = ensemble.variant_deltas[0].apply(&ensemble.state0)?;
        let full_atoms1 = frame1.reconstruct_full(seq_residues)?;
        let rmsd = compute_backbone_rmsd(full_atoms0, &full_atoms1);
        let lddt = compute_ca_lddt(full_atoms0, &full_atoms1, LddtInclusionRadius::default());
        let kabsch = compute_kabsch_tm_score(full_atoms0, &full_atoms1);
        let active_hinge_residues = ensemble.variant_deltas[0].folded_backbone_deltas.len();
        Some(ConformationComparisonDto {
            compared_states: [0, 1],
            active_hinge_residues,
            backbone_rmsd_angstroms: (rmsd * 1000.0).round() / 1000.0,
            superposed_rmsd_angstroms: (kabsch.superposed_rmsd * 1000.0).round() / 1000.0,
            tm_score: (kabsch.tm_score * 1000.0).round() / 1000.0,
            fold_similarity_class: kabsch.fold_class,
            global_lddt: (lddt.global_lddt * 1000.0).round() / 1000.0,
            min_residue_lddt: (lddt.min_residue_lddt * 1000.0).round() / 1000.0,
        })
    };

    Ok(Geometry3dReportDto {
        seq_id,
        accession,
        seq_len,
        anchor_stride: ANCHOR_STRIDE,
        pair_distances,
        state3di_prefix_32,
        conformation_comparison,
    })
}

/// Maximum `.p3d` chain entries scanned linearly during substring search (`16,384`).
pub const MAX_P3D_SEARCH_SCAN: usize = 16_384;

#[inline]
fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
}

/// Zero-copy query and cross-table join engine over an orthogonal `.p3d` Structural Vault.
pub struct StructureVaultReader<S: VaultStorage = LocalP3dMmapStorage> {
    storage: S,
    metadata: MetadataIndex,
    decode_luts: Box<StaticDecodeLutTables>,
}

impl StructureVaultReader<LocalP3dMmapStorage> {
    /// Convenience constructor opening a local `.p3d` file via `LocalP3dMmapStorage`.
    pub fn open_path(path: &Path) -> anyhow::Result<Self> {
        let storage = LocalP3dMmapStorage::open(path)?;
        Self::open(storage)
    }
}

impl<S: VaultStorage> StructureVaultReader<S> {
    /// Initializes a `StructureVaultReader` over `storage`, validating the pinned `.p3d` header,
    /// section bounds, and Section 4 (`ChainMetadataArena`) header (fail-fast) and building
    /// L2-resident 12-bit rANS decode LUTs.
    pub fn open(storage: S) -> anyhow::Result<Self> {
        let view = P3dPinnedIndexView::parse_and_validate(
            storage.index_bytes(),
            IntegrityPolicy::HeaderOnlyFastOpen,
        )?;
        let expected_chains = view.header().num_chains;
        let decode_luts = view.header().global_rans_cdfs.build_decode_luts();
        let meta_bytes = storage.metadata_arena_bytes();
        if meta_bytes.is_empty() && expected_chains > 0 {
            anyhow::bail!(
                "Corrupt .p3d vault: ChainMetadataArena (Section 4) is empty for non-empty vault with {expected_chains} chains"
            );
        }
        let metadata = MetadataIndex::from_owned_bytes(meta_bytes)?
            .with_external_page_pack(storage.external_page_pack_bytes());
        if u64::from(metadata.num_seqs()) != expected_chains {
            anyhow::bail!(
                "Corrupt .p3d vault: ChainMetadataArena num_seqs ({}) does not match header.num_chains ({expected_chains})",
                metadata.num_seqs()
            );
        }
        Ok(Self {
            storage,
            metadata,
            decode_luts,
        })
    }

    /// Explicitly verifies all `.p3d` section CRC32C checksums across the pinned index.
    pub fn verify_checksums(&self) -> anyhow::Result<()> {
        let _view = P3dPinnedIndexView::parse_and_validate(
            self.storage.index_bytes(),
            IntegrityPolicy::VerifyAllCrc32c,
        )?;
        Ok(())
    }

    #[inline]
    pub const fn storage(&self) -> &S {
        &self.storage
    }

    #[inline]
    pub fn index_view(&self) -> P3dPinnedIndexView<'_> {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes())
    }

    #[inline]
    pub const fn metadata(&self) -> &MetadataIndex {
        &self.metadata
    }

    /// Returns the zero-copy [`ProvenanceView`] decoded from Section 0 (`31,744..32,768`),
    /// or `None` if the `.p3d` vault is unstamped (`magic == [0u8; 8]`).
    #[inline]
    #[must_use]
    pub fn provenance_view(&self) -> Option<ProvenanceView<'_>> {
        self.index_view().provenance_view()
    }

    /// Returns the embedded [`DatasetProvenance`] from Section 0 if present, or [`DatasetProvenance::default`].
    #[must_use]
    pub fn provenance(&self) -> DatasetProvenance {
        self.provenance_view().map_or_else(
            DatasetProvenance::default,
            ProvenanceView::to_owned_provenance,
        )
    }

    /// Resolves a [`ChainLookupQuery`] (`seq_hash`, optional `.pvault` `accession`, and `target_residues`)
    /// to its matching full-length or domain-sliced [`ResolvedP3dChain`].
    pub fn resolve_and_load_matching_chain(
        &self,
        query: ChainLookupQuery<'_>,
    ) -> anyhow::Result<Option<ResolvedP3dChain>> {
        let seq_len = query.target_residues.len();
        if seq_len == 0 {
            return Ok(None);
        }

        let mut candidates = self.resolve_join(CrossTableJoinKey::BySeqHash(query.seq_hash));
        let parsed_acc = query.accession.map(AccessionDomainQuery::parse);

        if let Some(ref pa) = parsed_acc {
            for probe in [pa.raw_query, pa.stem_without_range, pa.bare_accession] {
                if probe.is_empty() {
                    continue;
                }
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if !candidates.contains(&cid) {
                        candidates.push(cid);
                    }
                }
            }
        }

        for chain_id in candidates {
            let mut resolved = self.load_chain(chain_id)?;
            let full_len = usize::from(resolved.span.len.get());

            if full_len == seq_len {
                return Ok(Some(resolved));
            }

            // Domain sub-segment slice when the .pvault sequence
            // is a domain slice (e.g. `CH60_ECOLI/19-524`) of a full-length .p3d chain.
            if seq_len < full_len {
                let explicit_range =
                    parsed_acc
                        .and_then(|pa| pa.domain_range_1based)
                        .and_then(|(s1, e1)| {
                            let s0 = (s1.get() as usize).saturating_sub(1);
                            let e0 = e1.get() as usize;
                            (e0 <= full_len && e0.saturating_sub(s0) == seq_len).then_some(s0..e0)
                        });

                let matched_range = if let Some(ref r) = explicit_range
                    && resolved.residues.get(r.clone()) == Some(query.target_residues)
                {
                    Some(r.clone())
                } else {
                    resolved
                        .residues
                        .windows(seq_len)
                        .position(|w| w == query.target_residues)
                        .map(|start| start..start + seq_len)
                        .or(explicit_range)
                };

                if let Some(range) = matched_range
                    && resolved.slice_to_range(range)
                {
                    return Ok(Some(resolved));
                }
            }
        }
        Ok(None)
    }

    /// Returns the secondary `UniProt` entry name (e.g. `"DAG1_HUMAN"`, `"CH60_ECOLI"`) indexed via
    /// `ExplicitFamilyNames` for `chain_id`, if present.
    #[inline]
    #[must_use]
    pub fn secondary_accession(&self, chain_id: P3dChainId) -> Option<&str> {
        self.metadata
            .family_name_by_index(chain_id.get() as usize)
            .filter(|s| !s.is_empty())
    }

    /// Resolves and loads a `.p3d` chain from a strongly-typed [`P3dChainSelector`].
    pub fn resolve_and_load_chain_by_p3d_selector(
        &self,
        selector: P3dChainSelector<'_>,
    ) -> anyhow::Result<ResolvedP3dChain> {
        match selector {
            P3dChainSelector::ByChainId(cid) => {
                if self.index_view().chain_entry(cid).is_some() {
                    return self.load_chain(cid);
                }
                anyhow::bail!("No .p3d chain found for chain_id {}", cid.get());
            }
            P3dChainSelector::ByAccession(trimmed) => {
                let pa = AccessionDomainQuery::parse(trimmed);
                let mut candidates = Vec::new();
                for probe in [pa.raw_query, pa.stem_without_range, pa.bare_accession] {
                    if probe.is_empty() {
                        continue;
                    }
                    for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                        if !candidates.contains(&cid) {
                            candidates.push(cid);
                        }
                    }
                }
                if candidates.is_empty() && !pa.stem_without_range.is_empty() {
                    for (sid, _) in self
                        .metadata
                        .scan_accession_prefix(pa.stem_without_range, NonZeroU32::MIN)
                    {
                        if let Some(cid) = P3dChainId::new(sid.get())
                            && !candidates.contains(&cid)
                        {
                            candidates.push(cid);
                        }
                    }
                }

                for cid in candidates {
                    let mut resolved = self.load_chain(cid)?;
                    if let Some((s1, e1)) = pa.domain_range_1based {
                        let s0 = (s1.get() as usize).saturating_sub(1);
                        let e0 = e1.get() as usize;
                        if resolved.slice_to_range(s0..e0) {
                            return Ok(resolved);
                        }
                    } else {
                        return Ok(resolved);
                    }
                }

                anyhow::bail!("No .p3d chain found matching selector '{trimmed}'")
            }
        }
    }

    /// Resolves and loads a `.p3d` chain by numeric `P3dChainId` (`"0"`, `"chain_0"`), primary/secondary
    /// accession (`"Q14118"`, `"DAG1_HUMAN"`), or Pfam domain slice (`"DAG1_HUMAN/493-596"`, `"Q14118/493-596"`).
    pub fn resolve_and_load_chain_by_selector(
        &self,
        selector: &str,
    ) -> anyhow::Result<ResolvedP3dChain> {
        let parsed = P3dChainSelector::parse(selector)
            .ok_or_else(|| anyhow::anyhow!("Invalid or empty .p3d chain selector '{selector}'"))?;
        self.resolve_and_load_chain_by_p3d_selector(parsed)
    }

    fn build_chain_search_hit(
        &self,
        cid: P3dChainId,
        min_plddt: Option<u8>,
    ) -> Option<P3dChainSearchHitDto> {
        self.build_chain_search_hit_with_header(cid, min_plddt, None)
    }

    fn build_chain_search_hit_with_header(
        &self,
        cid: P3dChainId,
        min_plddt: Option<u8>,
        pre_header: Option<(String, String)>,
    ) -> Option<P3dChainSearchHitDto> {
        let view = self.index_view();
        let entry = view.chain_entry(cid)?;
        let conf0 = view.confs().get(entry.conf_id_range().start as usize)?;
        if let Some(min_p) = min_plddt
            && conf0.mean_plddt < min_p
        {
            return None;
        }
        let sid = SeqId::new(cid.get())?;
        let (accession, description) = pre_header.unwrap_or_else(|| {
            self.metadata
                .get_header(sid)
                .unwrap_or_else(|_| (format!("chain_{}", cid.get()), String::new()))
        });
        let secondary_accession = self.secondary_accession(cid).map(str::to_owned);
        let tax_id = self.metadata.seq_tax_id(sid).map(TaxId::get);
        let source = match conf0.source() {
            Some(StructureSource::Experimental) => "pdb",
            Some(StructureSource::Af3OrBoltz2) => "af2",
            Some(StructureSource::EsmFold) => "esmfold",
            None => "synthesized",
        }
        .to_owned();
        Some(P3dChainSearchHitDto {
            chain_id: cid.get(),
            accession,
            secondary_accession,
            description,
            tax_id,
            span_len: entry.span_len,
            conf_count: entry.conf_count,
            mean_plddt: conf0.mean_plddt,
            source,
        })
    }

    /// Searches chains in the `.p3d` vault by primary accession, secondary `UniProt` mnemonic, or description
    /// with optional `min_plddt` filtering and bounded `MAX_P3D_SEARCH_SCAN` (`16,384`) fallback scan.
    #[must_use]
    pub fn search_chains(
        &self,
        query: &str,
        min_plddt: Option<u8>,
        limit: usize,
    ) -> Vec<P3dChainSearchHitDto> {
        let cap = limit.clamp(1, 100);
        let q_trim = query.trim();
        let q_upper = q_trim.to_ascii_uppercase();
        let view = self.index_view();
        let chains = view.chains();
        let confs = view.confs();
        let mut out = Vec::with_capacity(cap.min(chains.len()));
        let mut seen = std::collections::HashSet::with_capacity(cap);

        if !q_trim.is_empty() {
            let pa = AccessionDomainQuery::parse(q_trim);
            for probe in [q_trim, &q_upper, pa.stem_without_range, pa.bare_accession] {
                if probe.is_empty() {
                    continue;
                }
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if seen.insert(cid)
                        && let Some(hit) = self.build_chain_search_hit(cid, min_plddt)
                    {
                        out.push(hit);
                        if out.len() >= cap {
                            return out;
                        }
                    }
                }
            }
            if let Some(lim) = NonZeroU32::new(u32::try_from(cap).unwrap_or(25)) {
                for (sid, _) in self.metadata.scan_accession_prefix(&q_upper, lim) {
                    if let Some(cid) = P3dChainId::new(sid.get())
                        && seen.insert(cid)
                        && let Some(hit) = self.build_chain_search_hit(cid, min_plddt)
                    {
                        out.push(hit);
                        if out.len() >= cap {
                            return out;
                        }
                    }
                }
            }
            if !out.is_empty() {
                return out;
            }
        }

        let scan_end = chains.len().min(MAX_P3D_SEARCH_SCAN);
        for (idx, entry) in chains.iter().enumerate().take(scan_end) {
            if out.len() >= cap {
                break;
            }
            let Some(cid) = u32::try_from(idx).ok().and_then(P3dChainId::new) else {
                continue;
            };
            if seen.contains(&cid) {
                continue;
            }
            if let Some(min_p) = min_plddt {
                let Some(conf0) = confs.get(entry.conf_id_range().start as usize) else {
                    continue;
                };
                if conf0.mean_plddt < min_p {
                    continue;
                }
            }
            let mut cached_header: Option<(String, String)> = None;
            if !q_trim.is_empty() {
                let sec_match = self
                    .secondary_accession(cid)
                    .is_some_and(|s| contains_ascii_case_insensitive(s, q_trim));
                let Some(sid) = SeqId::new(cid.get()) else {
                    continue;
                };
                if !sec_match {
                    let Ok((acc, desc)) = self.metadata.get_header(sid) else {
                        continue;
                    };
                    if !contains_ascii_case_insensitive(&acc, q_trim)
                        && !contains_ascii_case_insensitive(&desc, q_trim)
                    {
                        continue;
                    }
                    cached_header = Some((acc, desc));
                }
            }
            if let Some(hit) =
                self.build_chain_search_hit_with_header(cid, min_plddt, cached_header)
            {
                seen.insert(cid);
                out.push(hit);
            }
        }
        out
    }

    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, and conformational hinge RMSD directly on a `.p3d` chain or domain slice.
    pub fn measure_chain_geometry(
        &self,
        selector: &str,
        contact_pairs: &[ResidueContactQuery],
        hinge_amplitude_rad: f32,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let parsed = P3dChainSelector::parse(selector)
            .ok_or_else(|| anyhow::anyhow!("Invalid or empty .p3d chain selector '{selector}'"))?;
        self.measure_chain_geometry_by_selector(parsed, contact_pairs, hinge_amplitude_rad)
    }

    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, and conformational hinge RMSD from a strongly-typed [`P3dChainSelector`].
    pub fn measure_chain_geometry_by_selector(
        &self,
        selector: P3dChainSelector<'_>,
        contact_pairs: &[ResidueContactQuery],
        _hinge_amplitude_rad: f32,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let resolved = self.resolve_and_load_chain_by_p3d_selector(selector)?;
        evaluate_3d_geometry_report(
            resolved.chain_id.get(),
            resolved.accession,
            &resolved.residues,
            &resolved.ensemble,
            Some(&resolved.states_3di),
            contact_pairs,
        )
    }

    /// Exports an explicit atomistic `PDB` string (`N, CA, C, O, CB` + `REMARK 800` provenance)
    /// directly for a `.p3d` chain or domain slice.
    pub fn export_chain_pdb(&self, selector: &str, state_idx: u16) -> anyhow::Result<String> {
        let resolved = self.resolve_and_load_chain_by_selector(selector)?;
        let frame = resolved.ensemble.materialize_frame(state_idx)?;
        let prov = self.provenance();
        format_pdb_with_provenance(&PdbExportSpec {
            accession: &resolved.accession,
            description: &resolved.description,
            residues: &resolved.residues,
            frame: &frame,
            span_start_1based: resolved.span.start.0.saturating_add(1),
            mean_plddt: resolved.mean_plddt,
            provenance: Some(&prov),
        })
    }

    /// Resolves a [`CrossTableJoinKey`] to all matching `P3dChainId` ordinals in $O(\log N_{\text{chains}})$ time
    /// with zero heap allocation on the binary search path.
    #[must_use]
    pub fn resolve_join(&self, key: CrossTableJoinKey<'_>) -> Vec<P3dChainId> {
        let view = self.index_view();
        let chains = view.chains();
        match key {
            CrossTableJoinKey::BySeqHash(hash) => {
                let raw_hash = hash.get();
                let start = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                let mut out = Vec::new();
                for (offset, entry) in chains[start..].iter().enumerate() {
                    if entry.seq_hash64 != raw_hash {
                        break;
                    }
                    if let Ok(idx_u32) = u32::try_from(start + offset)
                        && let Some(cid) = P3dChainId::new(idx_u32)
                    {
                        out.push(cid);
                    }
                }
                out
            }
            CrossTableJoinKey::BySeqHashAndSpan { hash, span } => {
                let raw_hash = hash.get();
                let start = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                let mut out = Vec::new();
                for (offset, entry) in chains[start..].iter().enumerate() {
                    if entry.seq_hash64 != raw_hash {
                        break;
                    }
                    if let Some(entry_span) = entry.residue_span()
                        && entry_span.overlaps(span)
                        && let Ok(idx_u32) = u32::try_from(start + offset)
                        && let Some(cid) = P3dChainId::new(idx_u32)
                    {
                        out.push(cid);
                    }
                }
                out
            }
            CrossTableJoinKey::ByAccession(acc) => {
                let mut out = Vec::new();
                if let Some(seq_id) = self.metadata().lookup_accession(acc)
                    && let Some(cid) = P3dChainId::new(seq_id.get())
                {
                    out.push(cid);
                }
                // Also check secondary UniProt entry code (`CH60_ECOLI`) indexed via `ExplicitFamilyNames` (`O(log N)`)
                if let Some(fam_id) = self.metadata().resolve_family_name(acc)
                    && let Some(cid) = P3dChainId::new(fam_id.get())
                    && !out.contains(&cid)
                {
                    out.push(cid);
                }
                out
            }
        }
    }

    /// Fast boolean check (`O(log N)`) testing whether `seq_hash` or `accession` has a linked 3D chain in `.p3d`.
    #[must_use]
    pub fn contains_join(&self, key: CrossTableJoinKey<'_>) -> bool {
        let view = self.index_view();
        let chains = view.chains();
        match key {
            CrossTableJoinKey::BySeqHash(hash) => {
                let raw_hash = hash.get();
                let idx = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                chains.get(idx).is_some_and(|c| c.seq_hash64 == raw_hash)
            }
            CrossTableJoinKey::BySeqHashAndSpan { hash, span } => {
                let raw_hash = hash.get();
                let start = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                for entry in &chains[start..] {
                    if entry.seq_hash64 != raw_hash {
                        break;
                    }
                    if entry.residue_span().is_some_and(|s| s.overlaps(span)) {
                        return true;
                    }
                }
                false
            }
            CrossTableJoinKey::ByAccession(acc) => {
                self.metadata().lookup_accession(acc).is_some()
                    || self.metadata().resolve_family_name(acc).is_some()
            }
        }
    }

    /// Resolves all `.p3d` `P3dChainId`s matching a `.pvault` accession (exact accession,
    /// `UniProt` entry code `CH60_ECOLI`, bare accession `P0A6F5`, or Pfam domain slice `CH60_ECOLI/19-524`)
    /// verified against `seq_len` in $O(\log N)$ time without decoding the 1D sequence.
    #[must_use]
    pub fn resolve_matching_chain_ids_for_accession(
        &self,
        pvault_acc: &str,
        seq_len: u16,
    ) -> Vec<P3dChainId> {
        let pa = AccessionDomainQuery::parse(pvault_acc);
        let view = self.index_view();
        let mut out = Vec::new();
        for probe in [pa.raw_query, pa.stem_without_range, pa.bare_accession] {
            if probe.is_empty() {
                continue;
            }
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                if out.contains(&cid) {
                    continue;
                }
                let Some(entry) = view.chain_entry(cid) else {
                    continue;
                };
                if entry.span_len < seq_len {
                    continue;
                }
                if let Some((s1, e1)) = pa.domain_range_1based {
                    let dom_len = e1.get().saturating_sub(s1.get()).saturating_add(1);
                    if e1.get() > entry.span_len || dom_len != seq_len {
                        continue;
                    }
                }
                out.push(cid);
            }
        }
        out
    }

    /// Returns the zero-copy 5-bit packed `State3Di` byte slice and residue length for `chain_id`
    /// directly from Section 3 (`State3DiArena`, zero I/O, zero heap allocation).
    pub fn chain_3di_packed(&self, chain_id: P3dChainId) -> anyhow::Result<(&[u8], usize)> {
        let view = P3dPinnedIndexView::from_validated(self.storage.index_bytes());
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let len = entry.state3di_len as usize;
        if len == 0 {
            return Ok((&[], 0));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit state3di_offset maps directly into 64-bit State3DiArena slice"
        )]
        let offset = entry.state3di_offset as usize;
        let byte_len = packed_5bit_byte_len(len);
        let slice = view
            .state3di_arena()
            .get(offset..offset + byte_len)
            .ok_or_else(|| anyhow::anyhow!("P3D State3Di slice out of bounds"))?;
        Ok((slice, len))
    }

    /// Unpacks the 5-bit `State3Di` structural alphabet profile for `chain_id` from Section 3 (`State3DiArena`, zero I/O).
    pub fn unpack_chain_3di(&self, chain_id: P3dChainId) -> anyhow::Result<Vec<State3Di>> {
        let (slice, len) = self.chain_3di_packed(chain_id)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        unpack_3di_5bit(slice, len)
            .ok_or_else(|| anyhow::anyhow!("Invalid 5-bit State3Di token in P3D State3DiArena"))
    }

    /// Unpacks the mandatory 5-bit `Residue` sequence for `chain_id` from Section 3 (`State3DiArena`, zero I/O,
    /// mandatory packed residue validation).
    pub fn unpack_chain_residues(&self, chain_id: P3dChainId) -> anyhow::Result<Vec<Residue>> {
        let view = self.index_view();
        if (view.header().flags & P3D_FLAG_HAS_PACKED_RESIDUES) == 0 {
            anyhow::bail!("P3D vault missing mandatory P3D_FLAG_HAS_PACKED_RESIDUES");
        }
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let len = entry.span_len as usize;
        if len == 0 {
            return Ok(Vec::new());
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit state3di_offset maps directly into 64-bit State3DiArena slice"
        )]
        let base_offset = entry.state3di_offset as usize;
        let s3di_byte_len = packed_5bit_byte_len(entry.state3di_len as usize);
        let res_byte_len = packed_5bit_byte_len(len);
        let start = base_offset + s3di_byte_len;
        let slice = view
            .state3di_arena()
            .get(start..start + res_byte_len)
            .ok_or_else(|| anyhow::anyhow!("P3D packed Residue slice out of bounds"))?;
        unpack_residues_5bit(slice, len)
            .ok_or_else(|| anyhow::anyhow!("Invalid 5-bit Residue token in P3D State3DiArena"))
    }

    /// Decodes the complete [`ResolvedP3dChain`] (`State 0` `AnchoredTorsionFrame`, `States 1..M`
    /// `ConformationDelta`s, `State3Di` tokens, `Residue` sequence, and `ConformationStateRole`s) for `chain_id`.
    pub fn load_chain(&self, chain_id: P3dChainId) -> anyhow::Result<ResolvedP3dChain> {
        let view = self.index_view();
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let seq_hash = entry
            .seq_hash()
            .ok_or_else(|| anyhow::anyhow!("Invalid SeqHash64 in RawP3dChainEntry"))?;
        let span = entry
            .residue_span()
            .ok_or_else(|| anyhow::anyhow!("Invalid ResidueSpan in RawP3dChainEntry"))?;
        let resolution = entry.resolution();

        let conf_range = entry.conf_id_range();
        let conf_slice = view
            .confs()
            .get(conf_range.start as usize..conf_range.end as usize)
            .ok_or_else(|| anyhow::anyhow!("P3D ConformationDir range out of bounds"))?;
        let state0_conf = conf_slice
            .first()
            .ok_or_else(|| anyhow::anyhow!("P3D chain has 0 conformations"))?;
        if !state0_conf.is_reference_state() {
            anyhow::bail!(
                "First conformation of P3dChainId {} is not ReferenceState0",
                chain_id.get()
            );
        }

        // Coalesce all conformation extents for this chain into 1 fetch
        let first_extent = state0_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 0 RawConformationEntry"))?;
        let last_conf = conf_slice.last().unwrap_or(state0_conf);
        let last_extent = last_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on tail RawConformationEntry"))?;
        let total_span_bytes = u32::try_from(
            (last_extent.offset + u64::from(last_extent.len)).saturating_sub(first_extent.offset),
        )?;
        let coalesced_extent =
            ByteExtent::new(first_extent.shard, first_extent.offset, total_span_bytes);
        let arena_bytes = self.storage.fetch_extent(coalesced_extent)?;

        let rel0_end = state0_conf.total_frame_byte_len() as usize;
        let state0_slice = arena_bytes
            .get(0..rel0_end)
            .ok_or_else(|| anyhow::anyhow!("State 0 frame slice out of bounds"))?;
        let state0 = AnchoredTorsionFrame::from_bytes(state0_slice)?;
        let residue_len = NonZeroU16::new(u16::try_from(state0.len())?)
            .ok_or_else(|| anyhow::anyhow!("State 0 AnchoredTorsionFrame has 0 residues"))?;

        let mut state_roles = Vec::with_capacity(conf_slice.len());
        state_roles.push(ConformationStateRole::ReferenceState0 { residue_len });

        let mut variant_deltas = Vec::with_capacity(conf_slice.len().saturating_sub(1));
        let tables = &view.header().global_rans_cdfs;
        for var_conf in &conf_slice[1..] {
            let parent_conf_id = var_conf
                .parent_conf_id()
                .ok_or_else(|| anyhow::anyhow!("Variant conformation missing parent_conf_id"))?;
            state_roles.push(ConformationStateRole::DeltaVariant {
                parent_conf_id,
                condition_dict_id: var_conf.condition_dict_id,
            });
            let rel_start = usize::try_from(var_conf.frame_offset - first_extent.offset)?;
            let rel_end = rel_start + (var_conf.total_frame_byte_len() as usize);
            let var_slice = arena_bytes
                .get(rel_start..rel_end)
                .ok_or_else(|| anyhow::anyhow!("Variant conformation slice out of bounds"))?;
            let delta = ConformationDelta::decode_rans_with_lut(
                tables,
                &self.decode_luts,
                &state0,
                var_slice,
            )?;
            variant_deltas.push(delta);
        }

        let states_3di = self.unpack_chain_3di(chain_id)?;
        let residues = self.unpack_chain_residues(chain_id)?;
        let raw_seq_id = SeqId::new(chain_id.get())
            .ok_or_else(|| anyhow::anyhow!("Invalid SeqId for P3dChainId"))?;
        let (accession, description) = self
            .metadata()
            .get_header(raw_seq_id)
            .unwrap_or_else(|_| (format!("chain_{}", chain_id.get()), String::new()));
        let secondary_accession = self.secondary_accession(chain_id).map(str::to_owned);
        let tax_id = self.metadata().seq_tax_id(raw_seq_id);

        Ok(ResolvedP3dChain {
            chain_id,
            accession,
            secondary_accession,
            description,
            tax_id,
            seq_hash,
            span,
            full_chain_len: span.len.get(),
            mean_plddt: state0_conf.mean_plddt,
            resolution,
            residues,
            state_roles,
            states_3di,
            ensemble: StoredEnsemble3D {
                state0,
                variant_deltas,
            },
        })
    }

    /// Loads only the `State 0` reference `AnchoredTorsionFrame`, `mean_plddt`, and `StructureSource`
    /// for `chain_id` without decoding variant conformations `1..M`.
    pub fn load_state0_frame(
        &self,
        chain_id: P3dChainId,
    ) -> anyhow::Result<(AnchoredTorsionFrame, u8, StructureSource)> {
        let view = self.index_view();
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let state0_conf = view
            .confs()
            .get(entry.first_conf_id as usize)
            .ok_or_else(|| anyhow::anyhow!("P3D State 0 conformation out of bounds"))?;
        let extent = state0_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 0 RawConformationEntry"))?;
        let bytes = self.storage.fetch_extent(extent)?;
        let frame = AnchoredTorsionFrame::from_bytes(&bytes)?;
        let src = state0_conf.source().unwrap_or(StructureSource::Af3OrBoltz2);
        Ok((frame, state0_conf.mean_plddt, src))
    }

    /// Computes `(helix_pct, sheet_pct, coil_pct)` in `[0.0, 100.0]` for `chain_id`'s State 0
    /// reference torsion frame with zero heap allocation.
    #[must_use]
    pub fn chain_secondary_structure_pcts(&self, chain_id: P3dChainId) -> Option<(f32, f32, f32)> {
        let view = self.index_view();
        let entry = view.chain_entry(chain_id)?;
        let state0_conf = view.confs().get(entry.first_conf_id as usize)?;
        let extent = state0_conf.frame_extent()?;
        let bytes = self.storage.fetch_extent(extent).ok()?;
        AnchoredTorsionFrame::secondary_structure_pcts_from_bytes(&bytes)
    }

    /// Returns the number of active hinge residues between `State 0` and `State 1` for `chain_id`
    /// by reading only the unencoded `active_residue_mask` prefix of `State 1`'s conformation record
    /// (`POPCNT`, zero rANS decoding, zero State 0 frame read, zero `NeRF` coordinate reconstruction).
    /// Returns `Ok(0)` immediately if `conf_count < 2`.
    pub fn chain_active_hinge_residues(&self, chain_id: P3dChainId) -> anyhow::Result<u32> {
        let view = self.index_view();
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        if entry.conf_count < 2 {
            return Ok(0);
        }
        let state1_idx = (entry.first_conf_id as usize).saturating_add(1);
        let state1_conf = view
            .confs()
            .get(state1_idx)
            .ok_or_else(|| anyhow::anyhow!("P3D State 1 conformation out of bounds"))?;
        let extent = state1_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 1 RawConformationEntry"))?;
        let bytes = self.storage.fetch_extent(extent)?;
        ConformationDelta::active_residue_count_from_bytes(&bytes)
    }

    /// Computes the direct anchored 3D backbone RMSD in Ångströms (`compute_backbone_rmsd`) between
    /// reconstructed `State 0` and `State 1` coordinates for `chain_id`.
    /// Returns `Ok(0.0)` immediately if `conf_count < 2`.
    pub fn chain_hinge_backbone_rmsd(&self, chain_id: P3dChainId) -> anyhow::Result<f32> {
        let view = self.index_view();
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        if entry.conf_count < 2 {
            return Ok(0.0);
        }
        let conf_start = entry.first_conf_id as usize;
        let conf_pair = view
            .confs()
            .get(conf_start..conf_start + 2)
            .ok_or_else(|| anyhow::anyhow!("P3D ConformationDir State 0..2 range out of bounds"))?;
        let state0_conf = &conf_pair[0];
        let state1_conf = &conf_pair[1];
        if !state0_conf.is_reference_state() {
            anyhow::bail!(
                "First conformation of P3dChainId {} is not ReferenceState0",
                chain_id.get()
            );
        }

        let first_extent = state0_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 0 RawConformationEntry"))?;
        let second_extent = state1_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 1 RawConformationEntry"))?;
        let total_span_bytes = u32::try_from(
            (second_extent.offset + u64::from(second_extent.len))
                .saturating_sub(first_extent.offset),
        )?;
        let coalesced_extent =
            ByteExtent::new(first_extent.shard, first_extent.offset, total_span_bytes);
        let arena_bytes = self.storage.fetch_extent(coalesced_extent)?;

        let rel0_end = state0_conf.total_frame_byte_len() as usize;
        let state0_slice = arena_bytes
            .get(0..rel0_end)
            .ok_or_else(|| anyhow::anyhow!("State 0 frame slice out of bounds"))?;
        let state0 = AnchoredTorsionFrame::from_bytes(state0_slice)?;

        let rel1_start = usize::try_from(state1_conf.frame_offset - first_extent.offset)?;
        let rel1_end = rel1_start + (state1_conf.total_frame_byte_len() as usize);
        let state1_slice = arena_bytes
            .get(rel1_start..rel1_end)
            .ok_or_else(|| anyhow::anyhow!("State 1 conformation slice out of bounds"))?;
        let delta1 = ConformationDelta::decode_rans_with_lut(
            &view.header().global_rans_cdfs,
            &self.decode_luts,
            &state0,
            state1_slice,
        )?;
        let frame1 = delta1.apply(&state0)?;

        let residues = self.unpack_chain_residues(chain_id)?;
        let coords0 = state0.reconstruct_full(&residues)?;
        let coords1 = frame1.reconstruct_full(&residues)?;
        Ok(compute_backbone_rmsd(&coords0, &coords1))
    }

    /// Three-stage structural homology search over `.p3d` Section 3 (`State3DiArena`) and Section 5 (`ConformationArena`)
    ///:
    /// - **Stage 1:** Parallel zero-I/O `Query3DiScorer` (+ `QueryKmerScorer`) scan across all chains in `State3DiArena`.
    /// - **Stage 2:** Parallel joint $1\text{D}\ (\text{BLOSUM62}) + 3\text{Di}\ (\text{Foldseek } 21\times 21)$ affine-gap DP on top 256 candidates.
    /// - **Stage 3:** Analytical Kabsch `TM-score` and superposition-free $C_\alpha$ `lDDT` ranking on the top `limit` hits.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        reason = "64-bit state3di_offset maps into 64-bit State3DiArena slice and chain ordinal fits in u32"
    )]
    pub fn search_3di_homologs(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        const SHORTLIST_CAP: usize = 256;

        let view = self.index_view();
        let chains = view.chains();
        if chains.is_empty() {
            return Ok(Vec::new());
        }
        let confs = view.confs();
        let arena = view.state3di_arena();

        let resolved_chain_holder: Option<ResolvedP3dChain>;
        let (query_aa, query_3di, query_frame, has_real_query_3di) = match input {
            P3dStructuralQueryInput::ByChainSelector(sel) => {
                let resolved = self.resolve_and_load_chain_by_p3d_selector(sel)?;
                resolved_chain_holder = Some(resolved);
                let r = resolved_chain_holder
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("Unreachable empty resolved_chain_holder"))?;
                (
                    Cow::Borrowed(r.residues.as_slice()),
                    Cow::Borrowed(r.states_3di.as_slice()),
                    Some(&r.ensemble.state0),
                    true,
                )
            }
            P3dStructuralQueryInput::BySequenceAnd3Di {
                residues,
                states_3di,
                query_frame,
            } => (
                Cow::Borrowed(residues),
                Cow::Borrowed(states_3di),
                query_frame,
                true,
            ),
            P3dStructuralQueryInput::BySequenceOnly { residues } => {
                if residues.is_empty() {
                    return Ok(Vec::new());
                }
                let seq_hash = SeqHash64::compute(residues);
                let matched_cids = self.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash));
                if let Some(&cid) = matched_cids.first()
                    && let Ok(resolved) = self.load_chain(cid)
                {
                    resolved_chain_holder = Some(resolved);
                    let r = resolved_chain_holder.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("Unreachable empty resolved_chain_holder")
                    })?;
                    let q_aa = if r.residues.len() == r.states_3di.len() {
                        Cow::Borrowed(r.residues.as_slice())
                    } else {
                        Cow::Borrowed(residues)
                    };
                    (
                        q_aa,
                        Cow::Borrowed(r.states_3di.as_slice()),
                        Some(&r.ensemble.state0),
                        true,
                    )
                } else {
                    (
                        Cow::Borrowed(residues),
                        Cow::Owned(vec![State3Di::Unknown; residues.len()]),
                        None,
                        false,
                    )
                }
            }
        };

        let query_len = query_3di.len();
        if query_len == 0 {
            return Ok(Vec::new());
        }

        let use_1d = !query_aa.is_empty();
        let (w_1d, w_3di) = match (use_1d, has_real_query_3di) {
            (true, true) => (1i32, 2i32),
            (true, false) => (2i32, 0i32),
            (false, _) => (0i32, 2i32),
        };

        let scorer_3di = has_real_query_3di.then(|| Query3DiScorer::new(&query_3di));
        let scorer_1d = use_1d.then(|| QueryKmerScorer::new(&query_aa));
        let (min_len, max_len) = homolog_centroid_len_bounds(query_len);
        let query_len_u16 = u16::try_from(query_len).unwrap_or(u16::MAX);
        let db_total_residues = view.header().num_chains.max(1).saturating_mul(300);

        // Stage 1: Parallel zero-I/O prefiltering over Section 3 (State3DiArena)
        self.storage.advise_sequential_centroids(true);
        let scorer_3di_is_short_bypass = scorer_3di
            .as_ref()
            .is_some_and(|s| matches!(s, Query3DiScorer::ShortBypass { .. }));
        let mut candidates: Vec<(PrefilterScore, usize)> = if chains.len() <= SHORTLIST_CAP {
            chains
                .iter()
                .enumerate()
                .filter(|(_, e)| e.state3di_len > 0)
                .map(|(idx, _)| (PrefilterScore::default(), idx))
                .collect()
        } else {
            chains
                .par_iter()
                .enumerate()
                .filter_map(|(c_idx, entry)| {
                    let len = entry.state3di_len;
                    if len < min_len || len > max_len {
                        return None;
                    }
                    let off = entry.state3di_offset as usize;
                    let s3di_bytes = packed_5bit_byte_len(len as usize);
                    let s3di_slice = arena.get(off..off + s3di_bytes)?;
                    let s3di_score = scorer_3di
                        .as_ref()
                        .map_or_else(PrefilterScore::default, |s3| {
                            s3.score_packed_3di(s3di_slice, len)
                        });
                    let s1d_score = if let Some(ref s1d) = scorer_1d {
                        let aa_bytes = packed_5bit_byte_len(entry.span_len as usize);
                        arena
                            .get(off + s3di_bytes..off + s3di_bytes + aa_bytes)
                            .map_or_else(PrefilterScore::default, |aa_slice| {
                                s1d.score_packed_centroid(aa_slice, entry.span_len)
                            })
                    } else {
                        PrefilterScore::default()
                    };
                    let combined = PrefilterScore {
                        best_diagonal_hits: s3di_score
                            .best_diagonal_hits
                            .saturating_mul(2)
                            .saturating_add(s1d_score.best_diagonal_hits),
                        exact_3mer_hits: s3di_score
                            .exact_3mer_hits
                            .saturating_mul(2)
                            .saturating_add(s1d_score.exact_3mer_hits),
                    };
                    let bypass_3di = query_len <= 6 || len <= 6 || scorer_3di_is_short_bypass;
                    if combined.best_diagonal_hits >= 1
                        || combined.exact_3mer_hits >= 2
                        || bypass_3di
                    {
                        Some((combined, c_idx))
                    } else {
                        None
                    }
                })
                .collect()
        };
        self.storage.advise_sequential_centroids(false);

        if candidates.len() > SHORTLIST_CAP {
            candidates.select_nth_unstable_by(SHORTLIST_CAP, |a, b| {
                b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
            });
            candidates.truncate(SHORTLIST_CAP);
        }
        candidates.sort_unstable_by_key(|&(_, c_idx)| c_idx);

        // Stage 2: Parallel score-only joint 1D + 3Di affine-gap DP over shortlisted candidates
        // (zero Section 5 I/O, zero `scratch.trace` writes, and zero per-candidate heap allocations)
        let unpack_candidate_into_scratch =
            |c_idx: usize, scratch: &mut AlignerScratch| -> Option<()> {
                let entry = &chains[c_idx];
                let len = entry.state3di_len as usize;
                let off = entry.state3di_offset as usize;
                let s3di_bytes = packed_5bit_byte_len(len);
                let s3di_slice = arena.get(off..off + s3di_bytes)?;
                if !unpack_3di_5bit_into(s3di_slice, len, &mut scratch.target_3di) {
                    return None;
                }
                if use_1d {
                    let aa_len = entry.span_len as usize;
                    let aa_bytes = packed_5bit_byte_len(aa_len);
                    let aa_slice = arena.get(off + s3di_bytes..off + s3di_bytes + aa_bytes)?;
                    if !unpack_residues_5bit_into(aa_slice, aa_len, &mut scratch.target_aa) {
                        return None;
                    }
                } else {
                    scratch.target_aa.clear();
                }
                Some(())
            };

        let mut scored_candidates: Vec<(usize, JointDpScore)> = candidates
            .into_par_iter()
            .map_init(AlignerScratch::new, |scratch, (_score, c_idx)| {
                unpack_candidate_into_scratch(c_idx, scratch)?;
                let dp_score = score_joint_1d_3di_scratch_targets(
                    &query_aa, &query_3di, w_1d, w_3di, scratch,
                )?;
                if dp_score.0 <= 0 && min_pct_id_3di > 0 {
                    return None;
                }
                Some((c_idx, dp_score))
            })
            .flatten()
            .collect();

        scored_candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let cap = (limit.get().clamp(1, 64)) as usize;
        let mut stage2_hits: Vec<(usize, pvault_core::search::Joint3DiAlignment)> =
            Vec::with_capacity(cap.min(scored_candidates.len()));
        let mut trace_scratch = AlignerScratch::new();
        for (c_idx, _dp_score) in scored_candidates {
            if stage2_hits.len() >= cap {
                break;
            }
            if unpack_candidate_into_scratch(c_idx, &mut trace_scratch).is_none() {
                continue;
            }
            let aln = align_joint_1d_3di_scratch_targets(
                &query_aa,
                &query_3di,
                w_1d,
                w_3di,
                &mut trace_scratch,
            );
            if min_pct_id_3di > 0
                && aln.pct_id_3di < min_pct_id_3di
                && aln.pct_id_1d < min_pct_id_3di
            {
                continue;
            }
            if aln.score <= 0 && min_pct_id_3di > 0 {
                continue;
            }
            stage2_hits.push((c_idx, aln));
        }

        // Stage 3: Analytical Kabsch TM-score + superposition-free Ca lDDT on top-M hits
        let query_atoms: Option<Vec<BackboneResidueAtoms>> = query_frame.and_then(|qf| {
            (query_aa.len() == qf.len())
                .then(|| qf.reconstruct_full(&query_aa).ok())
                .flatten()
        });

        if query_atoms.is_some() && !stage2_hits.is_empty() {
            let mut prefetch_extents: Vec<ByteExtent> = stage2_hits
                .iter()
                .filter(|(_, aln)| aln.aligned_pairs.len() >= 3)
                .filter_map(|&(c_idx, _)| {
                    confs
                        .get(chains[c_idx].first_conf_id as usize)
                        .and_then(pvault_core::types::RawConformationEntry::frame_extent)
                })
                .collect();
            prefetch_extents.sort_unstable_by_key(|ext| ext.offset);
            let _ = self.storage.fetch_extents(&prefetch_extents);
        }

        let weight_denom = (w_1d + w_3di).max(1);
        let mut results = Vec::with_capacity(stage2_hits.len());
        let mut paired_q = Vec::new();
        let mut paired_t = Vec::new();

        for (c_idx, aln) in stage2_hits {
            let chain_ord = c_idx as u32;
            let Some(cid) = P3dChainId::new(chain_ord) else {
                continue;
            };
            let entry = &chains[c_idx];
            let norm_score = (aln.score / weight_denom).max(1);
            let ka = compute_karlin_altschul_stats(
                norm_score,
                query_len_u16,
                entry.span_len,
                db_total_residues,
            );

            let state0_conf = confs.get(entry.first_conf_id as usize);
            let mean_plddt = state0_conf.map_or(0, |c| c.mean_plddt);
            let source_label =
                match state0_conf.and_then(pvault_core::types::RawConformationEntry::source) {
                    Some(StructureSource::Experimental) => "pdb",
                    Some(StructureSource::Af3OrBoltz2) => "af2",
                    Some(StructureSource::EsmFold) => "esmfold",
                    None => "unknown",
                }
                .to_owned();

            let (tm_score, superposed_rmsd_angstroms, lddt, fold_class) = if let Some(ref q_atoms) =
                query_atoms
                && aln.aligned_pairs.len() >= 3
                && let Ok((t_frame, _, _)) = self.load_state0_frame(cid)
                && let Ok(t_res) = self.unpack_chain_residues(cid)
                && t_res.len() == t_frame.len()
            {
                let t_atoms = t_frame.reconstruct_full(&t_res)?;
                paired_q.clear();
                paired_t.clear();
                paired_q.reserve(aln.aligned_pairs.len());
                paired_t.reserve(aln.aligned_pairs.len());
                for &(qp, tp) in &aln.aligned_pairs {
                    if let (Some(&qa), Some(&ta)) =
                        (q_atoms.get(usize::from(qp)), t_atoms.get(usize::from(tp)))
                    {
                        paired_q.push(qa);
                        paired_t.push(ta);
                    }
                }
                if paired_q.len() >= 3 {
                    let tm_res =
                        compute_kabsch_tm_score_normalized(&paired_q, &paired_t, t_atoms.len());
                    let lddt_res = compute_ca_lddt_normalized(
                        q_atoms,
                        &t_atoms,
                        &aln.aligned_pairs,
                        LddtInclusionRadius::default(),
                    );
                    (
                        tm_res.tm_score,
                        Some(tm_res.superposed_rmsd),
                        Some(lddt_res.global_lddt),
                        tm_res.fold_class,
                    )
                } else {
                    let est_tm = (f32::from(aln.pct_id_3di) * 0.007
                        + f32::from(aln.cov_query.min(aln.cov_target)) * 0.003)
                        .clamp(0.05, 1.0);
                    (
                        est_tm,
                        None,
                        None,
                        FoldSimilarityClass::from_tm_score(est_tm),
                    )
                }
            } else {
                let est_tm = (f32::from(aln.pct_id_3di) * 0.007
                    + f32::from(aln.cov_query.min(aln.cov_target)) * 0.003)
                    .clamp(0.05, 1.0);
                (
                    est_tm,
                    None,
                    None,
                    FoldSimilarityClass::from_tm_score(est_tm),
                )
            };

            let (accession, description, tax_id) = if let Some(seq_id) = SeqId::new(chain_ord) {
                let (acc, desc) = self
                    .metadata()
                    .get_header(seq_id)
                    .unwrap_or_else(|_| (format!("chain_{chain_ord}"), String::new()));
                let tid = self.metadata().seq_tax_id(seq_id).map(TaxId::get);
                (acc, desc, tid)
            } else {
                (format!("chain_{chain_ord}"), String::new(), None)
            };
            let secondary_accession = self.secondary_accession(cid).map(str::to_owned);

            results.push(P3dStructuralSearchHitDto {
                chain_id: chain_ord,
                accession,
                secondary_accession,
                description,
                tax_id,
                span_len: entry.span_len,
                mean_plddt,
                source: source_label,
                alignment_score: aln.score,
                bit_score: ka.bit_score,
                e_value: ka.e_value,
                pct_id_1d: aln.pct_id_1d,
                pct_id_3di: aln.pct_id_3di,
                cov_query: aln.cov_query,
                cov_target: aln.cov_target,
                query_start: aln.query_start,
                query_end: aln.query_end,
                target_start: aln.target_start,
                target_end: aln.target_end,
                cigar: aln.cigar,
                tm_score,
                superposed_rmsd_angstroms,
                lddt,
                fold_similarity_class: fold_class.as_str().to_owned(),
            });
        }

        results.sort_unstable_by(|a, b| {
            b.tm_score
                .total_cmp(&a.tm_score)
                .then_with(|| b.alignment_score.cmp(&a.alignment_score))
                .then_with(|| a.chain_id.cmp(&b.chain_id))
        });

        Ok(results)
    }

    /// Evaluates a list of directly resolved `.p3d` candidate `P3dChainId`s against `query_residues`
    /// without scanning the full `State3DiArena`.
    #[must_use]
    pub fn evaluate_direct_template_candidates(
        &self,
        query_residues: &[Residue],
        candidate_cids: &[P3dChainId],
    ) -> Vec<P3dStructuralSearchHitDto> {
        if query_residues.is_empty() || candidate_cids.is_empty() {
            return Vec::new();
        }
        let view = self.index_view();
        let chains = view.chains();
        let confs = view.confs();
        let db_total_residues = view.header().num_chains.max(1).saturating_mul(300);
        let query_len_u16 = u16::try_from(query_residues.len()).unwrap_or(u16::MAX);
        let dummy_query_3di = vec![State3Di::Unknown; query_residues.len()];
        let mut scratch = AlignerScratch::new();
        let mut out = Vec::with_capacity(candidate_cids.len());

        for &cid in candidate_cids {
            let chain_ord = cid.get();
            let Some(entry) = chains.get(chain_ord as usize) else {
                continue;
            };
            let Ok(target_3di) = self.unpack_chain_3di(cid) else {
                continue;
            };
            if target_3di.is_empty() {
                continue;
            }
            let target_aa = self.unpack_chain_residues(cid).unwrap_or_default();
            let (w_1d, w_3di) = if target_aa.is_empty() {
                (0i32, 2i32)
            } else {
                (2i32, 0i32)
            };
            let aln = align_joint_1d_3di_into_scratch(
                query_residues,
                &dummy_query_3di,
                &target_aa,
                &target_3di,
                w_1d,
                w_3di,
                &mut scratch,
            );
            let norm_score = (aln.score / 2).max(1);
            let ka = compute_karlin_altschul_stats(
                norm_score,
                query_len_u16,
                entry.span_len,
                db_total_residues,
            );
            let state0_conf = confs.get(entry.first_conf_id as usize);
            let mean_plddt = state0_conf.map_or(0, |c| c.mean_plddt);
            let source_label =
                match state0_conf.and_then(pvault_core::types::RawConformationEntry::source) {
                    Some(StructureSource::Experimental) => "pdb",
                    Some(StructureSource::Af3OrBoltz2) => "af2",
                    Some(StructureSource::EsmFold) => "esmfold",
                    None => "unknown",
                }
                .to_owned();
            let eff_pct = aln.pct_id_1d.max(aln.pct_id_3di);
            let est_tm = (f32::from(eff_pct) * 0.007
                + f32::from(aln.cov_query.min(aln.cov_target)) * 0.003)
                .clamp(0.05, 1.0);
            let fold_class = FoldSimilarityClass::from_tm_score(est_tm);
            let (accession, description, tax_id) = if let Some(seq_id) = SeqId::new(chain_ord) {
                let (acc, desc) = self
                    .metadata()
                    .get_header(seq_id)
                    .unwrap_or_else(|_| (format!("chain_{chain_ord}"), String::new()));
                let tid = self.metadata().seq_tax_id(seq_id).map(TaxId::get);
                (acc, desc, tid)
            } else {
                (format!("chain_{chain_ord}"), String::new(), None)
            };
            out.push(P3dStructuralSearchHitDto {
                chain_id: chain_ord,
                accession,
                secondary_accession: self.secondary_accession(cid).map(str::to_owned),
                description,
                tax_id,
                span_len: entry.span_len,
                mean_plddt,
                source: source_label,
                alignment_score: aln.score,
                bit_score: ka.bit_score,
                e_value: ka.e_value,
                pct_id_1d: aln.pct_id_1d,
                pct_id_3di: aln.pct_id_3di,
                cov_query: aln.cov_query,
                cov_target: aln.cov_target,
                query_start: aln.query_start,
                query_end: aln.query_end,
                target_start: aln.target_start,
                target_end: aln.target_end,
                cigar: aln.cigar,
                tm_score: est_tm,
                superposed_rmsd_angstroms: None,
                lddt: None,
                fold_similarity_class: fold_class.as_str().to_owned(),
            });
        }
        out
    }
}
