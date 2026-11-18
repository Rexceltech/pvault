//! Precomputed Per-Chain 3D Spines, Quaternary Interface Masks, and Homolog TM Refutation.

use super::PrecomputedChainSpine;
use super::motifs::scan_sequence_motifs_with_projected_3di;
use crate::projection::AtomConstructProjection;
use crate::surface_and_rescue::{PrecomputedChainSpineCore, single_non_signal_tm_span};
use pvault_core::biophysics::{BiophysicsSummaryDto, SolubleCoreCropDto, TopologySpanKind};
use pvault_core::types::{ClusterId, PolypeptideSlice, Residue, SeqId};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::colabfold::{
    ChainClusterHitCsr, hit_raw_accession_source, split_colabfold_template_and_chain,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn precompute_chain_spines(
        self,
        parsed_chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        explicit_cid: Option<ClusterId>,
    ) -> Vec<PrecomputedChainSpine> {
        let mut spines = Vec::with_capacity(parsed_chains.len());
        for (idx, chain) in parsed_chains.iter().enumerate() {
            let forced_cid = (idx == 0).then_some(explicit_cid).flatten();
            let target_cid = forced_cid.or_else(|| {
                primary_clusters
                    .hits_for_chain(idx)
                    .first()
                    .map(|h| h.cluster_id)
            });
            let pre_resolved_3d =
                self.resolve_chain_precomputed_3d(&chain.header, &chain.residues, target_cid);
            let chain_slice = chain.as_polypeptide_slice();
            let core = PrecomputedChainSpineCore::build(chain_slice, pre_resolved_3d.as_ref());
            let matched_motifs = scan_sequence_motifs_with_projected_3di(
                chain_slice,
                pre_resolved_3d.as_ref(),
                core.projection.as_ref(),
            );
            let quaternary_interface_mask = vec![false; chain.residues.len()];
            spines.push(PrecomputedChainSpine {
                matched_motifs,
                pre_resolved_3d,
                core,
                quaternary_interface_mask,
                interchain_3d_mask: Vec::new(),
            });
        }
        mark_pairwise_interchain_3d_interfaces(&mut spines);
        self.mark_shared_template_interchain_3d_interfaces(
            parsed_chains,
            per_chain_hits,
            &mut spines,
        );
        for (sp, chain) in spines.iter_mut().zip(parsed_chains) {
            sp.interchain_3d_mask
                .clone_from(&sp.quaternary_interface_mask);
            sp.core
                .soluble_core_crop
                .mark_canonical_coiled_coil_heptad_mask(
                    &chain.residues,
                    &mut sp.quaternary_interface_mask,
                );
        }
        spines
    }

    fn mark_shared_template_interchain_3d_interfaces(
        self,
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        spines: &mut [PrecomputedChainSpine],
    ) {
        if parsed_chains.len() < 2 || per_chain_hits.num_chains() < 2 {
            return;
        }
        let mut by_stem: std::collections::BTreeMap<
            String,
            Vec<(usize, String, pvault_core::types::P3dChainId)>,
        > = std::collections::BTreeMap::new();
        for c_idx in 0..parsed_chains.len().min(per_chain_hits.num_chains()) {
            for hit in per_chain_hits.hits_for_chain(c_idx).iter().take(6) {
                let (stem, pdb_chain) =
                    split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
                if stem.len() != 4 {
                    continue;
                }
                let list = by_stem.entry(stem).or_default();
                if !list.iter().any(|(ci, _, _)| *ci == c_idx)
                    && let Some(p3d_cid) = pvault_core::types::P3dChainId::new(hit.chain_id)
                {
                    list.push((c_idx, pdb_chain, p3d_cid));
                }
            }
        }
        let mut applied_stems = 0usize;
        for entries in by_stem.values() {
            if entries.len() < 2 {
                continue;
            }
            let has_distinct = entries.iter().any(|(_, c, _)| c != &entries[0].1);
            if !has_distinct {
                continue;
            }
            self.apply_shared_template_stem_interfaces(parsed_chains, entries, spines);
            applied_stems += 1;
            if applied_stems >= 2 {
                break;
            }
        }
    }

    fn apply_shared_template_stem_interfaces(
        self,
        parsed_chains: &[ParsedFastaChain],
        entries: &[(usize, String, pvault_core::types::P3dChainId)],
        spines: &mut [PrecomputedChainSpine],
    ) {
        let mut loaded: Vec<(usize, &str, PrecomputedCluster3d, AtomConstructProjection)> =
            Vec::with_capacity(entries.len());
        for (c_idx, pdb_chain, p3d_cid) in entries {
            if let Some(p3d_ctx) = self.load_p3d_chain_as_precomputed(*p3d_cid) {
                let proj =
                    AtomConstructProjection::build(&p3d_ctx, &parsed_chains[*c_idx].residues);
                loaded.push((*c_idx, pdb_chain.as_str(), p3d_ctx, proj));
            }
        }
        for a in 0..loaded.len() {
            for b in (a + 1)..loaded.len() {
                let (ci, chain_i, ref p3d_i, ref proj_i) = loaded[a];
                let (cj, chain_j, ref p3d_j, ref proj_j) = loaded[b];
                if ci == cj || chain_i == chain_j || ci >= spines.len() || cj >= spines.len() {
                    continue;
                }
                let mut atom_mask_i = vec![false; p3d_i.atoms0.len()];
                let mut atom_mask_j = vec![false; p3d_j.atoms0.len()];
                pvault_3d::mark_interchain_3d_interface_pair(
                    &p3d_i.atoms0,
                    &mut atom_mask_i,
                    &p3d_j.atoms0,
                    &mut atom_mask_j,
                );
                proj_i.project_atom_mask_to_construct(
                    &atom_mask_i,
                    &mut spines[ci].quaternary_interface_mask,
                );
                proj_j.project_atom_mask_to_construct(
                    &atom_mask_j,
                    &mut spines[cj].quaternary_interface_mask,
                );
            }
        }
    }

    pub(super) fn resolve_initial_crop_and_tm_refutation(
        self,
        construct_slice: PolypeptideSlice<'_>,
        top_hit: Option<&TransitiveClusterHit>,
        spine: &PrecomputedChainSpine,
        bio: &mut BiophysicsSummaryDto,
    ) -> (SolubleCoreCropDto, bool) {
        let mut crop = spine.core.soluble_core_crop.clone();
        if crop.signal_peptide_cleavage_pos.is_some() {
            bio.has_signal_peptide = true;
        }
        if spine.core.tm_refuted {
            bio.tm_helices = 0;
            return (crop, true);
        }
        let tm_count = crop
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .count();
        bio.tm_helices = u8::try_from(tm_count).unwrap_or(u8::MAX);
        if let Some(tm_span) = single_non_signal_tm_span(&crop)
            && !bio.has_signal_peptide
            && bio.max_hydro_19 < 2.20
            && self.is_single_internal_tm_refuted_by_homologs(
                construct_slice.residues(),
                tm_span,
                top_hit,
            )
        {
            crop = pvault_core::biophysics::compute_soluble_core_crop_ignoring_tm(
                construct_slice,
                &spine.core.anchors,
            );
            bio.tm_helices = 0;
            return (crop, true);
        }
        (crop, false)
    }

    fn is_single_internal_tm_refuted_by_homologs(
        self,
        residues: &[Residue],
        tm_span_1based: [u16; 2],
        top_hit: Option<&TransitiveClusterHit>,
    ) -> bool {
        let [tm_s, tm_e] = tm_span_1based;
        if tm_s <= 35 || usize::from(tm_e).saturating_add(15) >= residues.len() {
            return false;
        }
        let Some(hit) = top_hit.filter(|h| h.pct_id_aligned >= 35 && h.cov_query >= 70) else {
            return false;
        };
        let range = self
            .reader()
            .index_view()
            .cluster_seq_id_range(hit.cluster_id);
        let mut cluster_cache = None;
        let mut scratch = Vec::new();
        let mut decoded = 0usize;
        let mut zero_tm = 0usize;
        for raw_sid in range.take(24) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if self
                .reader()
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                .is_err()
                || scratch == residues
            {
                continue;
            }
            decoded += 1;
            let termini = self.reader().seq_termini_at(sid);
            if BiophysicsSummaryDto::from_polypeptide(
                pvault_core::types::PolypeptideSlice::with_termini(&scratch, termini),
            )
            .tm_helices
                == 0
            {
                zero_tm += 1;
            }
            if decoded >= 8 {
                break;
            }
        }
        decoded >= 3 && zero_tm * 4 >= decoded * 3
    }
}

fn mark_pairwise_interchain_3d_interfaces(spines: &mut [PrecomputedChainSpine]) {
    for i in 0..spines.len() {
        for j in (i + 1)..spines.len() {
            let (left, right) = spines.split_at_mut(j);
            let sp_i = &mut left[i];
            let sp_j = &mut right[0];
            let (Some(p3d_i), Some(p3d_j), Some(proj_i), Some(proj_j)) = (
                sp_i.pre_resolved_3d.as_ref(),
                sp_j.pre_resolved_3d.as_ref(),
                sp_i.core.projection.as_ref(),
                sp_j.core.projection.as_ref(),
            ) else {
                continue;
            };
            let (Some((stem_i, chain_i)), Some((stem_j, chain_j))) = (
                p3d_i.pdb_entry_and_chain_id(),
                p3d_j.pdb_entry_and_chain_id(),
            ) else {
                continue;
            };
            if stem_i != stem_j || chain_i == chain_j {
                continue;
            }
            if proj_i.is_identity && proj_j.is_identity {
                pvault_3d::mark_interchain_3d_interface_pair(
                    &p3d_i.atoms0,
                    &mut sp_i.quaternary_interface_mask,
                    &p3d_j.atoms0,
                    &mut sp_j.quaternary_interface_mask,
                );
            } else {
                let mut atom_mask_i = vec![false; p3d_i.atoms0.len()];
                let mut atom_mask_j = vec![false; p3d_j.atoms0.len()];
                pvault_3d::mark_interchain_3d_interface_pair(
                    &p3d_i.atoms0,
                    &mut atom_mask_i,
                    &p3d_j.atoms0,
                    &mut atom_mask_j,
                );
                proj_i.project_atom_mask_to_construct(
                    &atom_mask_i,
                    &mut sp_i.quaternary_interface_mask,
                );
                proj_j.project_atom_mask_to_construct(
                    &atom_mask_j,
                    &mut sp_j.quaternary_interface_mask,
                );
            }
        }
    }
}
