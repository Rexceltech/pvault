//! Multi-Chain `ResolvedTemplateCatalog` Construction, Curated SP Context, & Phase-C Reconciliation.

use super::interfaces::AssemblyInterfaceMaskInput;
use super::templates::{
    HeaderTemplatePin, precomputed_chain_id, precomputed_template_matches_pdb_id,
    resolve_cassette_aware_sp_cleavage_pos, validate_afdb_disorder_candidate_arc,
};
use super::{FreshChainSpineBuildSpec, ResolvedSpineTemplatesAndSp};
use crate::ExactAnchorClusterScope;
use crate::ExactMemberAnchor;
use crate::ExactMemberMatchFrame;
use crate::chain_eval::frames::{
    CassetteStripKind, PreparedChainState, ResolvedChainTemplateEntry, ResolvedTemplateCatalog,
    TemplateCatalogBuildInput, ValidPreparedChain, clone_dual_track, is_low_complexity_sequence,
    is_unmodeled_or_low_complexity_p3d_chain_packed, is_unmodeled_or_low_complexity_p3d_template,
};
use crate::dto::ConstructNoveltyStatus;
use crate::projection::AtomConstructProjection;
use crate::surface_and_rescue::DualTrackTemplateResolveSpec;
use pvault_core::biophysics::SignalPeptideOverride;
use pvault_core::types::{
    ClusterId, Construct, P3dChainId, RawChainAssemblyMeta, Residue, SeqHash64, StructureSource,
    TOPOLOGY_TM_SENTINEL, unpack_topology_sp, unpack_topology_tm,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::VaultService;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::structure3d::{TemplateCoverageTier, TemplateIdentityTier};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    CrossTableJoinKey, LocalP3dMmapStorage, P3dStructuralSearchHitDto, StructureVaultReader,
};
use std::collections::BTreeMap;

/// Maximum experimental `.p3d` chains retained per chain inside [`ResolvedTemplateCatalog`]
/// (`primary_exp_cid` unconditionally reserved in slot 0, `INV-W4C-TEMPLATE-CATALOG-3`).
const MAX_CATALOG_EXP_CIDS_PER_CHAIN: usize = 16;

/// Provenance of a Phase C solved experimental `.p3d` promotion target
/// (`INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-SEAM-NOVELCOMPLEX-SOLVED-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum SolvedPromotionOrigin {
    /// Derived from Stage-5 `AlreadySolved` `top_asm.subunit_mappings` (enforces full Rule 27 authority).
    SharedAssembly = 1,
    /// Derived per chain in a `NovelComplex` multimer from `per_chain_hits` ranked via monomer
    /// solved-PDB criteria (promotes strictly on higher 1D identity or equal-identity coverage win).
    PerChainMonomerFallback = 2,
}

const _: () = assert!(core::mem::size_of::<SolvedPromotionOrigin>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SolvedPromotionOrigin>>() == 1);

/// Winning Stage-5 experimental `.p3d` chain candidate for Phase C template reconciliation
/// (`INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-SEAM-NOVELCOMPLEX-SOLVED-3`).
#[derive(Copy, Clone, Debug)]
pub(super) struct SolvedTemplatePromotionTarget {
    pub(super) source_cid: P3dChainId,
    pub(super) pdb_id: [u8; 4],
    pub(super) origin: SolvedPromotionOrigin,
}

impl SolvedTemplatePromotionTarget {
    #[inline]
    #[must_use]
    pub(super) fn pdb_id_str(&self) -> &str {
        core::str::from_utf8(&self.pdb_id).unwrap_or("")
    }
}

/// Evaluated Stage-5 solved experimental candidate selected across a `cargo_partition`
/// equivalence class (`INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-SEAM-5`).
struct BestSolvedPromotionCandidate {
    target: SolvedTemplatePromotionTarget,
    arc: std::sync::Arc<PrecomputedCluster3d>,
    eff_cov: u8,
    pct_id_1d: u8,
}

/// Modeled-atom coverage tolerance (percentage points) allowing a Stage-5 `AlreadySolved`
/// co-complex or exact monomer chain with minor flexible-loop density gaps to supersede a
/// different experimental PDB crystal (`INV-PR1-TEMPLATE-AUTHORITY-1`).
const SOLVED_TEMPLATE_PROMOTION_COV_TOLERANCE_PCT: u8 = 10;

/// Cargo-frame and eval-frame curated signal-peptide / TM overrides resolved for one chain
/// (`INV-W4C-CARGO-NORM-1`, `INV-D1-EXACT-ANCHOR-4`).
#[derive(Copy, Clone, Debug)]
pub(super) struct ChainCuratedSpResolution {
    pub(super) cargo_sp_override: SignalPeptideOverride,
    pub(super) eval_sp_override: SignalPeptideOverride,
    pub(super) eval_curated_stored_tm: Option<u8>,
}

/// Cohesive parameter bundle for [`AuditSvc::build_fresh_catalog_entry`].
struct FreshCatalogEntrySpec<'a> {
    cargo_chain: &'a ParsedFastaChain,
    header_override: Option<&'a str>,
    sp_res: ChainCuratedSpResolution,
    target_cid: Option<ClusterId>,
    exact_anchor: Option<ExactMemberAnchor>,
    structural_hits: &'a [P3dStructuralSearchHitDto],
    is_monomer: bool,
    multimer_has_shared_exact: bool,
}

/// Deterministic quality rank key for experimental `.p3d` chains inside [`ResolvedTemplateCatalog`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CatalogExpChainRank {
    inv_in_assembly1: core::cmp::Reverse<bool>,
    inv_span_len: core::cmp::Reverse<u16>,
    resolution_nulls_last: u16,
    chain_id: u32,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Separately resolves the strictly cargo-invariant `cargo_sp_override` (used by Phase A 3D
    /// template ranking on `cargo_chain`, independent of `cassette_strip_kind`) and the per-chain
    /// eval-frame `(eval_sp_override, eval_curated_stored_tm)` honoring `cassette_strip_kind` and
    /// `INV-D1-EXACT-ANCHOR-4` (`INV-W4C-CARGO-NORM-1`).
    pub(super) fn resolve_cargo_and_eval_curated_sp_context(
        self,
        eval_residues: &[Residue],
        cargo_residues: &[Residue],
        top_hit: Option<&TransitiveClusterHit>,
        exact_member_anchor: Option<ExactMemberAnchor>,
        cassette_strip_kind: CassetteStripKind,
    ) -> ChainCuratedSpResolution {
        if !self.reader().has_curated_signal_peptide() {
            if let Some(hint) = self.lookup_reviewed_reference_hint(eval_residues, cargo_residues) {
                return ChainCuratedSpResolution {
                    cargo_sp_override: hint.cargo_sp_override,
                    eval_sp_override: hint.eval_sp_override,
                    eval_curated_stored_tm: hint.curated_stored_tm,
                };
            }
            return ChainCuratedSpResolution {
                cargo_sp_override: SignalPeptideOverride::Predicted,
                eval_sp_override: SignalPeptideOverride::Predicted,
                eval_curated_stored_tm: None,
            };
        }
        let anchor = exact_member_anchor.or_else(|| {
            top_hit
                .filter(|h| {
                    h.pct_id_aligned == 100
                        && h.cov_query == 100
                        && usize::from(h.centroid_len) == cargo_residues.len()
                })
                .map(|h| h.centroid_seq_id)
                .filter(|&sid| {
                    self.reader()
                        .decode_sequence(sid)
                        .is_ok_and(|seq| seq == cargo_residues)
                })
                .map(|seq_id| ExactMemberAnchor {
                    seq_id,
                    match_frame: cassette_strip_kind
                        .compose_exact_match_frame(ExactMemberMatchFrame::FullLengthVerbatim),
                    scope: ExactAnchorClusterScope::InPrimaryCluster,
                })
        });
        let Some(anchor) = anchor else {
            return ChainCuratedSpResolution {
                cargo_sp_override: SignalPeptideOverride::Predicted,
                eval_sp_override: SignalPeptideOverride::Predicted,
                eval_curated_stored_tm: None,
            };
        };
        let view = self.reader().index_view();
        let Some(soa) = view.soa_biophys() else {
            return ChainCuratedSpResolution {
                cargo_sp_override: SignalPeptideOverride::Predicted,
                eval_sp_override: SignalPeptideOverride::Predicted,
                eval_curated_stored_tm: None,
            };
        };
        let raw = soa.raw_seq_biophys(anchor.seq_id.get() as usize);
        let sp_flag = unpack_topology_sp(raw.topology_q);
        let stored_tm = unpack_topology_tm(raw.topology_q);
        // Cargo-frame SP override stays `Predicted` when an unstripped exogenous canonical vector
        // leader (`gp67`/`melittin`/`IgK`/`pelB`/`OmpA`) was matched via `NTermCassetteShifted`
        // while still present at `cargo_chain[0..cleavage_end]` (`cassette_strip_kind == None | CTermOnly`),
        // preventing cytoplasmic cargo `FT SIGNAL = false` from suppressing Stage-5 `eff_cov` and
        // Stage-1 secretory holo redox gating (`INV-2`).
        let unstripped_n_leader_shift = anchor.match_frame
            == ExactMemberMatchFrame::NTermCassetteShifted
            && matches!(
                cassette_strip_kind,
                CassetteStripKind::None | CassetteStripKind::CTermOnly
            );
        let cargo_sp_override = if unstripped_n_leader_shift {
            SignalPeptideOverride::Predicted
        } else {
            SignalPeptideOverride::curated_flag(sp_flag)
        };
        let (eval_sp_override, eval_curated_stored_tm) = match anchor.match_frame {
            ExactMemberMatchFrame::FullLengthVerbatim
            | ExactMemberMatchFrame::CTermCassetteStripped => (
                SignalPeptideOverride::curated_flag(sp_flag),
                (stored_tm < TOPOLOGY_TM_SENTINEL).then_some(stored_tm),
            ),
            // INV-D1-EXACT-ANCHOR-4 / INV-S2A-2: when an N-terminal synthetic cassette shifts
            // coordinates, always evaluate eval-frame residue 1 via SignalP-HMM (`Predicted`) so
            // exogenous secretory leaders (e.g., IgK-His6-TEV-CAH2) are never curated-suppressed.
            ExactMemberMatchFrame::NTermCassetteShifted => (SignalPeptideOverride::Predicted, None),
        };
        ChainCuratedSpResolution {
            cargo_sp_override,
            eval_sp_override,
            eval_curated_stored_tm,
        }
    }
}

#[inline]
fn parse_pdb_id_4_upper(raw: &str) -> Option<[u8; 4]> {
    let b = raw.as_bytes();
    if b.len() != 4 || !b.iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    Some([
        b[0].to_ascii_uppercase(),
        b[1].to_ascii_uppercase(),
        b[2].to_ascii_uppercase(),
        b[3].to_ascii_uppercase(),
    ])
}

pub(super) fn extract_solved_promotion_targets(
    asm_input: &AssemblyInterfaceMaskInput<'_>,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
) -> Vec<Option<SolvedTemplatePromotionTarget>> {
    let n = asm_input.prepared.len();
    let mut targets = vec![None; n];
    if asm_input.novelty_status == ConstructNoveltyStatus::AlreadySolved {
        let Some(top_asm) = asm_input.shared_pdb_assemblies.first() else {
            return targets;
        };
        let Some(pdb_id) = parse_pdb_id_4_upper(&top_asm.pdb_id) else {
            return targets;
        };
        for mapping in &top_asm.subunit_mappings {
            let Some(q_idx) = mapping
                .query_chain_id
                .checked_sub(1)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            if q_idx >= n {
                continue;
            }
            if let Some(&resolved) = asm_input
                .resolved_assembly_chains
                .get(&(top_asm.pdb_id.clone(), mapping.pdb_chain.clone()))
            {
                targets[q_idx] = Some(SolvedTemplatePromotionTarget {
                    source_cid: resolved.source_cid,
                    pdb_id,
                    origin: SolvedPromotionOrigin::SharedAssembly,
                });
            }
        }
        return targets;
    }

    // INV-SEAM-NOVELCOMPLEX-SOLVED-3: in `NovelComplex` multimers (`n >= 2`), each valid chain
    // independently extracts its top monomer `AlreadySolved`-grade experimental PDB target so a
    // solved subunit (e.g. WT CAH2 `2FOU_A`) does not drift to a mutant homolog crystal (`4YWP_A`).
    if asm_input.novelty_status == ConstructNoveltyStatus::NovelComplex && n >= 2 {
        for (idx, prep) in asm_input.prepared.iter().enumerate() {
            let Some(valid) = prep.as_full_protein() else {
                continue;
            };
            let query_low_complexity = is_low_complexity_sequence(&valid.cargo_chain.residues);
            let hits = asm_input.per_chain_hits.hits_for_chain(idx);
            let ranked = crate::multimer::rank_monomer_pdb_novelty_hit_indices(
                hits,
                p3d_opt,
                query_low_complexity,
            );
            for orig_idx in ranked {
                let hit = &hits[orig_idx];
                if hit.pct_id_1d < 85 || hit.cov_query < 80 {
                    continue;
                }
                let raw_acc = pvault_query::service::colabfold::hit_raw_accession_source(hit);
                let norm_stem = pvault_query::service::colabfold::normalize_colabfold_template_id(
                    raw_acc,
                    hit.chain_id,
                );
                let (Some(source_cid), Some(pdb_id)) = (
                    P3dChainId::new(hit.chain_id),
                    parse_pdb_id_4_upper(&norm_stem),
                ) else {
                    continue;
                };
                targets[idx] = Some(SolvedTemplatePromotionTarget {
                    source_cid,
                    pdb_id,
                    origin: SolvedPromotionOrigin::PerChainMonomerFallback,
                });
                break;
            }
        }
    }
    targets
}

/// Pools all unique Stage-5 solved promotion candidates mapped to any member of a
/// `cargo_partition` equivalence class in deterministic ascending `P3dChainId` order so homomer
/// ASU density asymmetries and differently-tagged same-cargo copies remain strictly
/// permutation-invariant (`INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-SEAM-5`).
pub(super) fn pool_class_solved_targets(
    member_indices: &[usize],
    per_chain_targets: &[Option<SolvedTemplatePromotionTarget>],
) -> Vec<SolvedTemplatePromotionTarget> {
    let mut pooled: Vec<SolvedTemplatePromotionTarget> = member_indices
        .iter()
        .filter_map(|&idx| per_chain_targets.get(idx).copied().flatten())
        .collect();
    pooled.sort_unstable_by_key(|t| t.source_cid);
    pooled.dedup_by_key(|t| t.source_cid);
    pooled
}

pub(super) fn seed_phase_c_p3d_cache(
    template_catalog: Option<&ResolvedTemplateCatalog>,
) -> BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>> {
    let mut cache = BTreeMap::new();
    let Some(cat) = template_catalog else {
        return cache;
    };
    for entry in cat.entries.iter().flatten() {
        if let Some(arc) = entry.dual_track.primary_3d.as_ref() {
            cache
                .entry(precomputed_chain_id(arc))
                .or_insert_with(|| std::sync::Arc::clone(arc));
        }
    }
    cache
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn collect_catalog_experimental_cids(
        self,
        cargo_residues: &[Residue],
        target_cid: Option<ClusterId>,
        exact_member_anchor: Option<ExactMemberAnchor>,
        primary_exp_cid: Option<P3dChainId>,
    ) -> Vec<P3dChainId> {
        let Some(p3d) = self.structure_vault() else {
            return primary_exp_cid.into_iter().collect();
        };
        if is_low_complexity_sequence(cargo_residues) {
            return Vec::new();
        }
        let view = p3d.index_view();
        let soa = view.soa_3d();
        let chains = view.chains();
        let mut ranked: Vec<(CatalogExpChainRank, P3dChainId)> = Vec::new();
        let mut push_if_exp = |cid: P3dChainId| {
            if Some(cid) == primary_exp_cid {
                return;
            }
            let c_idx = cid.get() as usize;
            if !soa
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental)
            {
                return;
            }
            let in_asm1 = soa
                .chain_assembly_meta(c_idx)
                .is_some_and(RawChainAssemblyMeta::in_assembly1);
            let span_len = chains.get(c_idx).map_or(0, |c| c.span_len);
            let res_nulls_last = soa.resolution(c_idx).map_or(
                u16::MAX,
                pvault_core::types::ExperimentalResolution::hundredths,
            );
            ranked.push((
                CatalogExpChainRank {
                    inv_in_assembly1: core::cmp::Reverse(in_asm1),
                    inv_span_len: core::cmp::Reverse(span_len),
                    resolution_nulls_last: res_nulls_last,
                    chain_id: cid.get(),
                },
                cid,
            ));
        };

        for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
            cargo_residues,
        ))) {
            push_if_exp(cid);
        }
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let mut entries = Vec::new();
            let sids = [
                exact_member_anchor.map(|a| a.seq_id),
                target_cid.and_then(|cid| self.first_3d_seq_in_cluster(cid)),
            ];
            for sid in sids.into_iter().flatten() {
                entries.clear();
                join_idx.collect_entries_for_seq(sid, &mut entries);
                for e in &entries {
                    push_if_exp(e.chain_id);
                }
            }
        }
        ranked.sort_unstable_by_key(|&(rank, cid)| (cid.get(), rank));
        ranked.dedup_by_key(|(_, cid)| *cid);
        ranked.sort_unstable_by_key(|&(rank, _)| rank);

        let mut out = Vec::with_capacity(MAX_CATALOG_EXP_CIDS_PER_CHAIN);
        if let Some(prim) = primary_exp_cid
            && !is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, prim)
        {
            out.push(prim);
        }
        for (_, cid) in ranked {
            if out.len() >= MAX_CATALOG_EXP_CIDS_PER_CHAIN {
                break;
            }
            if !is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid) {
                out.push(cid);
            }
        }
        out
    }

    fn collect_pooled_class_pinned_exp_cids(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        members: &[usize],
        prepared: &[PreparedChainState],
        cargo_residues: &[Residue],
    ) -> Vec<P3dChainId> {
        let mut pooled: Vec<P3dChainId> = Vec::new();
        for &m in members {
            let (pin, tok_opt) = HeaderTemplatePin::classify(&prepared[m].cargo_chain().header);
            if pin != HeaderTemplatePin::ExplicitChainOrPdb {
                continue;
            }
            let Some(tok) = tok_opt else {
                continue;
            };
            let Some(cid) = p3d.resolve_primary_chain_id_for_selector(tok) else {
                continue;
            };
            if is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid) {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if loaded
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
                && !is_unmodeled_or_low_complexity_p3d_template(&loaded)
                && VaultService::<S>::precomputed_3d_matches_construct_homology(
                    &loaded,
                    cargo_residues,
                )
            {
                pooled.push(cid);
            }
        }
        pooled.sort_unstable_by_key(|c| c.get());
        pooled.dedup();
        pooled
    }

    fn build_fresh_catalog_entry(
        self,
        spec: &FreshCatalogEntrySpec<'_>,
    ) -> ResolvedChainTemplateEntry {
        let dual_track =
            self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                header: spec.header_override.unwrap_or(&spec.cargo_chain.header),
                construct_slice: spec.cargo_chain.as_polypeptide_slice(),
                sp_override: spec.sp_res.cargo_sp_override,
                target_cid: spec.target_cid,
                exact_member_anchor: spec.exact_anchor,
                structural_hits: spec.structural_hits,
            });
        let primary_exp_cid = dual_track
            .primary_3d
            .as_deref()
            .filter(|p| {
                p.resolved_3d
                    .structure_source
                    .is_some_and(StructureSource::is_experimental)
            })
            .map(precomputed_chain_id);
        let experimental_cids = if let Some(prim) = primary_exp_cid
            && (spec.is_monomer
                || (spec.multimer_has_shared_exact
                    && spec
                        .structural_hits
                        .iter()
                        .any(|h| h.chain_id == prim.get())))
        {
            vec![prim]
        } else if spec.is_monomer
            && self.structure_vault().is_some_and(|p3d| {
                let packed_table = p3d.packed_residue_table();
                spec.structural_hits.iter().any(|h| {
                    crate::multimer::is_solved_experimental_hit(p3d, packed_table.as_ref(), h)
                })
            })
        {
            Vec::new()
        } else if !spec.is_monomer && spec.multimer_has_shared_exact {
            primary_exp_cid.into_iter().collect()
        } else {
            self.collect_catalog_experimental_cids(
                &spec.cargo_chain.residues,
                spec.target_cid,
                spec.exact_anchor,
                primary_exp_cid,
            )
        };
        ResolvedChainTemplateEntry {
            dual_track,
            primary_exp_cid,
            experimental_cids,
            cargo_sp_override: spec.sp_res.cargo_sp_override,
            eval_sp_override: spec.sp_res.eval_sp_override,
            eval_curated_stored_tm: spec.sp_res.eval_curated_stored_tm,
        }
    }

    fn resolve_member_curated_sp_reusing_rep(
        self,
        input: &TemplateCatalogBuildInput<'_>,
        rep_valid: &ValidPreparedChain,
        rep_anchor: Option<ExactMemberAnchor>,
        rep_sp_res: ChainCuratedSpResolution,
        member_idx: usize,
    ) -> ChainCuratedSpResolution {
        let Some(m_valid) = input.prepared[member_idx].as_full_protein() else {
            return rep_sp_res;
        };
        let m_anchor = input
            .exact_member_anchors
            .get(member_idx)
            .copied()
            .flatten();
        if m_valid.cassette_strip_kind == rep_valid.cassette_strip_kind
            && m_valid.eval_chain.residues == rep_valid.eval_chain.residues
            && m_anchor == rep_anchor
        {
            rep_sp_res
        } else {
            self.resolve_cargo_and_eval_curated_sp_context(
                &m_valid.eval_chain.residues,
                &m_valid.cargo_chain.residues,
                input.primary_clusters.hits_for_chain(member_idx).first(),
                m_anchor,
                m_valid.cassette_strip_kind,
            )
        }
    }

    fn group_catalog_members_by_exact_cargo(
        active_members: &[usize],
        prepared: &[PreparedChainState],
    ) -> Vec<(usize, Vec<usize>)> {
        let mut exact_subgroups: Vec<(usize, Vec<usize>)> = Vec::new();
        for &m in active_members {
            let seq = prepared[m].cargo_chain().residues.as_slice();
            if let Some((_, members)) = exact_subgroups
                .iter_mut()
                .find(|(rep, _)| prepared[*rep].cargo_chain().residues.as_slice() == seq)
            {
                members.push(m);
            } else {
                exact_subgroups.push((m, vec![m]));
            }
        }
        exact_subgroups
    }

    fn append_pooled_pinned_cids(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        active_members: &[usize],
        prepared: &[PreparedChainState],
        cargo_residues: &[Residue],
        dest: &mut Vec<P3dChainId>,
    ) {
        let pooled = self.collect_pooled_class_pinned_exp_cids(
            p3d,
            active_members,
            prepared,
            cargo_residues,
        );
        for cid in pooled {
            if dest.len() >= MAX_CATALOG_EXP_CIDS_PER_CHAIN {
                break;
            }
            if !dest.contains(&cid) {
                dest.push(cid);
            }
        }
    }

    /// Resolves per-chain primary/disorder 3D templates and bounded experimental `.p3d` candidate
    /// lists once per `cargo_partition` equivalence class (Phase A, `INV-W4C-TEMPLATE-CATALOG-3`,
    /// `INV-W4C-CARGO-NORM-1`, `INV-SEAM-5`), resolving multi-copy classes header-agnostically
    /// while pooling explicit pinned PDB hints across all members and separating cargo-invariant
    /// `cargo_sp_override` from per-chain eval-frame `(eval_sp_override, eval_curated_stored_tm)`.
    pub(crate) fn resolve_chain_template_catalog(
        self,
        input: &TemplateCatalogBuildInput<'_>,
    ) -> ResolvedTemplateCatalog {
        let n = input.prepared.len();
        let mut entries: Vec<Option<ResolvedChainTemplateEntry>> = (0..n).map(|_| None).collect();
        let Some(p3d) = self.structure_vault() else {
            return ResolvedTemplateCatalog { entries };
        };
        if n == 0 {
            return ResolvedTemplateCatalog { entries };
        }
        let is_monomer = n == 1;
        let multimer_has_shared_exact = n > 1
            && crate::multimer::multimer_hits_already_have_exact_shared_stem(
                p3d,
                input.prepared,
                input.cargo_chains,
                input.per_chain_hits,
            );

        for class in input.cargo_partition.classes() {
            let active_members: Vec<usize> = class
                .member_indices
                .iter()
                .copied()
                .filter(|&m| input.prepared[m].is_full_protein())
                .collect();
            if active_members.is_empty() {
                continue;
            }
            let is_multi_copy = class.is_multi_copy();
            for (sub_rep_idx, sub_members) in
                Self::group_catalog_members_by_exact_cargo(&active_members, input.prepared)
            {
                let Some(rep_valid) = input.prepared[sub_rep_idx].as_full_protein() else {
                    continue;
                };
                let pinned_cid = input
                    .cluster_pin
                    .for_chain(sub_rep_idx, is_monomer)
                    .cluster_id();
                let target_cid = pinned_cid.or_else(|| {
                    input
                        .primary_clusters
                        .hits_for_chain(sub_rep_idx)
                        .first()
                        .map(|h| h.cluster_id)
                });
                let rep_anchor = input
                    .exact_member_anchors
                    .get(sub_rep_idx)
                    .copied()
                    .flatten();
                let rep_sp_res = self.resolve_cargo_and_eval_curated_sp_context(
                    &rep_valid.eval_chain.residues,
                    &rep_valid.cargo_chain.residues,
                    input.primary_clusters.hits_for_chain(sub_rep_idx).first(),
                    rep_anchor,
                    rep_valid.cassette_strip_kind,
                );
                let mut rep_entry = self.build_fresh_catalog_entry(&FreshCatalogEntrySpec {
                    cargo_chain: &rep_valid.cargo_chain,
                    header_override: is_multi_copy.then_some(""),
                    sp_res: rep_sp_res,
                    target_cid,
                    exact_anchor: rep_anchor,
                    structural_hits: input.per_chain_hits.hits_for_chain(sub_rep_idx),
                    is_monomer,
                    multimer_has_shared_exact,
                });
                if is_multi_copy {
                    self.append_pooled_pinned_cids(
                        p3d,
                        &active_members,
                        input.prepared,
                        &rep_valid.cargo_chain.residues,
                        &mut rep_entry.experimental_cids,
                    );
                }
                for &m in sub_members.iter().skip(1) {
                    let m_sp_res = self.resolve_member_curated_sp_reusing_rep(
                        input, rep_valid, rep_anchor, rep_sp_res, m,
                    );
                    entries[m] = Some(ResolvedChainTemplateEntry {
                        dual_track: clone_dual_track(&rep_entry.dual_track),
                        primary_exp_cid: rep_entry.primary_exp_cid,
                        experimental_cids: rep_entry.experimental_cids.clone(),
                        cargo_sp_override: m_sp_res.cargo_sp_override,
                        eval_sp_override: m_sp_res.eval_sp_override,
                        eval_curated_stored_tm: m_sp_res.eval_curated_stored_tm,
                    });
                }
                entries[sub_rep_idx] = Some(rep_entry);
            }
        }
        ResolvedTemplateCatalog { entries }
    }

    pub(super) fn load_cached_valid_p3d_arc(
        self,
        cid: P3dChainId,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> Option<std::sync::Arc<PrecomputedCluster3d>> {
        if let Some(cached) = p3d_cache.get(&cid) {
            return (!is_unmodeled_or_low_complexity_p3d_template(cached))
                .then(|| std::sync::Arc::clone(cached));
        }
        if self
            .structure_vault()
            .is_some_and(|p3d| is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid))
        {
            return None;
        }
        let loaded = self.load_p3d_chain_as_precomputed(cid)?;
        if is_unmodeled_or_low_complexity_p3d_template(&loaded) {
            return None;
        }
        let arc = std::sync::Arc::new(loaded);
        p3d_cache.insert(cid, std::sync::Arc::clone(&arc));
        Some(arc)
    }

    fn select_best_solved_promotion_candidate(
        self,
        targets: &[SolvedTemplatePromotionTarget],
        cargo_residues: &[Residue],
        sp_cleavage_pos: usize,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> Option<BestSolvedPromotionCandidate> {
        let mut best: Option<BestSolvedPromotionCandidate> = None;
        for &target in targets {
            let Some(arc) = self.load_cached_valid_p3d_arc(target.source_cid, p3d_cache) else {
                continue;
            };
            if !arc
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            let proj = AtomConstructProjection::<Construct>::build(&arc, cargo_residues);
            let cov = proj.projected_identity_and_coverage(
                arc.active_3d_residues(),
                cargo_residues,
                sp_cleavage_pos,
            );
            if !cov.meets_construct_homology(cargo_residues.len()) {
                continue;
            }
            let eff_cov = cov.effective_cov_pct(true);
            let pct_id_1d = cov.pct_id_1d;
            let cand_key = (eff_cov, pct_id_1d, core::cmp::Reverse(target.source_cid));
            let dominates = best.as_ref().is_none_or(|b| {
                cand_key
                    > (
                        b.eff_cov,
                        b.pct_id_1d,
                        core::cmp::Reverse(b.target.source_cid),
                    )
            });
            if dominates {
                best = Some(BestSolvedPromotionCandidate {
                    target,
                    arc,
                    eff_cov,
                    pct_id_1d,
                });
            }
        }
        best
    }

    /// Reconciles Phase A's independently ranked `primary_3d` against the class-pooled Stage-5
    /// `AlreadySolved` assembly/monomer candidates (and `NovelComplex` per-chain solved fallbacks)
    /// BEFORE NeRF-decoding surface, disulfides, and holo cofactors (`INV-PR1-TEMPLATE-AUTHORITY-1`,
    /// `INV-SEAM-PIN-2`, `INV-SEAM-NOVELCOMPLEX-SOLVED-3`). Preserves explicit user `--cluster-id`
    /// (`ClusterPin::UserExplicit`), explicit FASTA header pins (`AF-*`, `XXXX_Y`, `chain_<id>`),
    /// and AFDB dual-track disorder handling, while allowing `ClusterPin::AutoSeededForSuite` to
    /// reconcile cleanly without `COH-SOLVED-PDB-DRIFT-1`.
    pub(super) fn reconcile_solved_primary_template(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        resolved: &mut ResolvedSpineTemplatesAndSp,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) {
        if spec.solved_targets.is_empty() || spec.cluster_pin.is_user_explicit() {
            return;
        }
        if !spec.header_agnostic
            && HeaderTemplatePin::classify(&spec.cargo_chain.header).0
                != HeaderTemplatePin::Unpinned
        {
            return;
        }
        let cargo_residues = spec.cargo_chain.residues.as_slice();
        let sp_cleavage_pos = resolve_cassette_aware_sp_cleavage_pos(
            spec.cargo_chain.as_polypeptide_slice(),
            resolved.cargo_sp_override,
        );
        let Some(best) = self.select_best_solved_promotion_candidate(
            spec.solved_targets,
            cargo_residues,
            sp_cleavage_pos,
            p3d_cache,
        ) else {
            return;
        };
        if resolved
            .primary_3d
            .as_deref()
            .is_some_and(|inc| precomputed_chain_id(inc) == best.target.source_cid)
        {
            return;
        }
        let should_promote = match resolved.primary_3d.as_deref() {
            None => true,
            Some(inc)
                if !inc
                    .resolved_3d
                    .structure_source
                    .is_some_and(StructureSource::is_experimental) =>
            {
                let inc_proj = AtomConstructProjection::<Construct>::build(inc, cargo_residues);
                let inc_cov = inc_proj.projected_identity_and_coverage(
                    inc.active_3d_residues(),
                    cargo_residues,
                    sp_cleavage_pos,
                );
                let solved_tier = (
                    TemplateIdentityTier::from_pct_id(best.pct_id_1d),
                    TemplateCoverageTier::from_pct(best.eff_cov),
                );
                let inc_tier = (
                    TemplateIdentityTier::from_pct_id(inc_cov.pct_id_1d),
                    TemplateCoverageTier::from_pct(inc_cov.effective_cov_pct(false)),
                );
                solved_tier <= inc_tier
            }
            Some(inc) => {
                let inc_proj = AtomConstructProjection::<Construct>::build(inc, cargo_residues);
                let inc_cov = inc_proj.projected_identity_and_coverage(
                    inc.active_3d_residues(),
                    cargo_residues,
                    sp_cleavage_pos,
                );
                let inc_eff_cov = inc_cov.effective_cov_pct(true);
                match best.target.origin {
                    SolvedPromotionOrigin::SharedAssembly => {
                        if precomputed_template_matches_pdb_id(inc, best.target.pdb_id_str()) {
                            best.eff_cov > inc_eff_cov
                        } else {
                            best.eff_cov
                                .saturating_add(SOLVED_TEMPLATE_PROMOTION_COV_TOLERANCE_PCT)
                                >= inc_eff_cov
                        }
                    }
                    SolvedPromotionOrigin::PerChainMonomerFallback => {
                        let cov_ok = best
                            .eff_cov
                            .saturating_add(SOLVED_TEMPLATE_PROMOTION_COV_TOLERANCE_PCT)
                            >= inc_eff_cov;
                        (best.pct_id_1d > inc_cov.pct_id_1d && cov_ok)
                            || (best.pct_id_1d == inc_cov.pct_id_1d && best.eff_cov > inc_eff_cov)
                    }
                }
            }
        };
        if !should_promote {
            return;
        }
        // Promoted template is experimental; clear any secondary experimental ref (`AUDIT-KI-06`).
        resolved.secondary_experimental_ref = None;
        if let Some(prev) = resolved.primary_3d.replace(best.arc)
            && resolved.afdb_disorder_track.is_none()
            && !prev
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
        {
            resolved.afdb_disorder_track =
                validate_afdb_disorder_candidate_arc(prev, cargo_residues);
        }
    }
}
