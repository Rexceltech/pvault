//! Unified `.p3d` Backbone Resolution, Policy Dispatch & Sub-Domain Span Slicing
//! (`pvault_query::reader::p3d_backbone`).
//!
//! Single source of truth shared by `reader::structural_msa_aug` (`RM-161`) and
//! `dms_scoring::{backbone, mod}` (`ProteinGym` / `MegaScale` / `ClinVar`).
//!
//! Enforces strict `BySeqHash` exact-sequence equality (`chain.residues == anchor_residues`),
//! unconditional `.p1d`-to-`.p3d` coordinate-frame length parity (`hit.centroid_len == chain.residues.len()`),
//! Solution-NMR-safe quality-track validation (accepting experimental empty `quality_q`, failing
//! closed on malformed non-empty `quality_q` and unannotated predicted chains), and strictly
//! interior post-break [`PolymerGapRun::atom_idx`] rebasing (`s0 < idx < e0` -> `idx - s0`).

use crate::reader::epistasis_pool::{
    POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT, excised_domain_host_bounds,
};
use crate::reader::search::{
    CentroidLengthPolicy, HomologSearchParams, TransitiveClusterHit, VaultSearchExt,
};
use pvault_3d::nerf::{BackboneResidueAtoms, PolymerGapRun};
use pvault_core::types::{P3dChainId, Residue, SeqHash64, State3Di};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::format::{CrossTableJoinKey, ResolvedP3dChain};
use pvault_storage::p3d::reader::StructureVaultReader;

/// Minimum sliced domain span length (`10 aa`) accepted by sub-domain backbone slicing.
pub const MIN_SLICED_BACKBONE_RESIDUES: usize = 10;

/// Closed `.p1d` homology acceptance & ranking criterion for [`BackboneResolvePolicy`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum P1dHomologyCriterion {
    /// Require `cov_query >= min_cov_query` and `pct_id_aligned >= min_pct_id_aligned`, ranking
    /// candidates by `(pct_id_aligned, cov_query, alignment_score)` descending (`structural_msa_aug`).
    AlignedIdentity {
        min_pct_id_aligned: u8,
        min_cov_query: u8,
    },
    /// Require `cov_query >= min_cov_query` and `pct_id_to_query >= min_pct_id_to_query`, ranking
    /// candidates by `(pct_id_to_query, cov_query, alignment_score)` descending (`dms_scoring`).
    QueryIdentity {
        min_pct_id_to_query: u8,
        min_cov_query: u8,
    },
}

impl P1dHomologyCriterion {
    #[inline]
    #[must_use]
    const fn accepts(self, hit: &TransitiveClusterHit) -> bool {
        match self {
            Self::AlignedIdentity {
                min_pct_id_aligned,
                min_cov_query,
            } => hit.cov_query >= min_cov_query && hit.pct_id_aligned >= min_pct_id_aligned,
            Self::QueryIdentity {
                min_pct_id_to_query,
                min_cov_query,
            } => hit.cov_query >= min_cov_query && hit.pct_id_to_query >= min_pct_id_to_query,
        }
    }

    #[inline]
    #[must_use]
    const fn primary_identity(self, hit: &TransitiveClusterHit) -> u8 {
        match self {
            Self::AlignedIdentity { .. } => hit.pct_id_aligned,
            Self::QueryIdentity { .. } => hit.pct_id_to_query,
        }
    }
}

/// Closed 2-variant excised-domain sub-domain slicing policy (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ExcisedSlicingPolicy {
    /// Direct `.p1d` hits require `chain.residues.len() <= max_residues`; if none resolve and
    /// `excised_domain_host_bounds(anchor.len())` applies, search multi-domain hosts and slice `centroid_span`.
    FallbackExcisedOnly = 1,
    /// Slice `centroid_span` on both excised-domain host fallback hits and oversized direct `.p1d`
    /// hits (`chain.residues.len() > max_residues`).
    FallbackExcisedOrOversizedDirect = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ExcisedSlicingPolicy>>() == 1);

/// Explicit policy bundle parameterizing [`resolve_p3d_backbone_with_policy`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BackboneResolvePolicy {
    pub homolog_criterion: P1dHomologyCriterion,
    pub excised_slicing: ExcisedSlicingPolicy,
}

impl BackboneResolvePolicy {
    /// Canonical `RM-161` policy used by `reader::structural_msa_aug::resolve_p3d_query_3d_evidence`.
    pub const STRUCTURAL_MSA_AUG: Self = Self {
        homolog_criterion: P1dHomologyCriterion::AlignedIdentity {
            min_pct_id_aligned: 50,
            min_cov_query: 50,
        },
        excised_slicing: ExcisedSlicingPolicy::FallbackExcisedOrOversizedDirect,
    };

    /// Full DMS vault lookup policy (direct lookup + excised-domain sub-domain slicing) used by
    /// `dms_scoring::resolve_p3d_backbone_with_excised_slicing`.
    pub const DMS_WITH_EXCISED_SLICING: Self = Self {
        homolog_criterion: P1dHomologyCriterion::QueryIdentity {
            min_pct_id_to_query: 50,
            min_cov_query: 50,
        },
        excised_slicing: ExcisedSlicingPolicy::FallbackExcisedOnly,
    };
}

/// Validated, reconstructed `.p3d` backbone chain (full chain or excised sub-domain slice).
#[derive(Clone, Debug)]
pub struct ResolvedP3dChainBackbone {
    pub chain_id: P3dChainId,
    pub residues: Vec<Residue>,
    pub atoms0: Vec<BackboneResidueAtoms>,
    pub gap_runs: Vec<PolymerGapRun>,
    pub quality_q: Vec<u8>,
    pub is_experimental: bool,
    pub precomputed_3di: Option<Vec<State3Di>>,
}

/// Canonical `.p3d` quality-track invariant:
/// - malformed non-empty `quality_q` (`quality_q.len() != n_res`) fails closed;
/// - Solution NMR experimental chains (`is_experimental && quality_q.is_empty()`) are accepted;
/// - unannotated predicted chains (`!is_experimental && quality_q.is_empty()`) fail closed.
#[inline]
#[must_use]
pub const fn is_valid_p3d_quality_track(
    is_experimental: bool,
    quality_q_len: usize,
    residue_len: usize,
) -> bool {
    let len_ok = quality_q_len == 0 || quality_q_len == residue_len;
    len_ok && (is_experimental || quality_q_len > 0)
}

/// Rebases strictly interior post-break [`PolymerGapRun::atom_idx`] coordinates onto `[s0..e0)`
/// (`s0 < atom_idx < e0` -> `atom_idx - s0`).
#[must_use]
pub fn rebase_interior_gap_runs(
    gap_runs: &[PolymerGapRun],
    s0: usize,
    e0: usize,
) -> Vec<PolymerGapRun> {
    gap_runs
        .iter()
        .filter_map(|g| {
            let idx = usize::from(g.atom_idx);
            if idx > s0 && idx < e0 {
                let rebased = u16::try_from(idx - s0).ok()?;
                Some(PolymerGapRun {
                    atom_idx: rebased,
                    missing_residues: g.missing_residues,
                })
            } else {
                None
            }
        })
        .collect()
}

/// Input bundle for [`slice_quality_and_gap_runs`] validating `[s0..e0)` bounds, `quality_q`,
/// and `PolymerGapRun` rebasing.
#[derive(Copy, Clone, Debug)]
pub struct BackboneSliceInput<'a> {
    pub residue_len: usize,
    pub atoms_len: usize,
    pub is_experimental: bool,
    pub quality_q: &'a [u8],
    pub gap_runs: &'a [PolymerGapRun],
    pub start0: usize,
    pub end0: usize,
    pub max_residues: usize,
}

/// Validates `[start0..end0)` bounds, `quality_q` invariants, and `max_residues`, returning sliced
/// `quality_q` and rebased [`PolymerGapRun`]s when valid.
#[must_use]
pub fn slice_quality_and_gap_runs(
    input: &BackboneSliceInput<'_>,
) -> Option<(Vec<u8>, Vec<PolymerGapRun>)> {
    if input.atoms_len != input.residue_len
        || input.start0 >= input.end0
        || input.end0 > input.residue_len
    {
        return None;
    }
    if !is_valid_p3d_quality_track(
        input.is_experimental,
        input.quality_q.len(),
        input.residue_len,
    ) {
        return None;
    }
    let slice_len = input.end0 - input.start0;
    if slice_len < MIN_SLICED_BACKBONE_RESIDUES || slice_len > input.max_residues {
        return None;
    }
    let sliced_q = if input.quality_q.is_empty() {
        Vec::new()
    } else {
        input.quality_q[input.start0..input.end0].to_vec()
    };
    let sliced_gaps = rebase_interior_gap_runs(input.gap_runs, input.start0, input.end0);
    Some((sliced_q, sliced_gaps))
}

fn slice_loaded_chain_span(
    chain_id: P3dChainId,
    chain: &ResolvedP3dChain,
    atoms0: &[BackboneResidueAtoms],
    s0: usize,
    e0: usize,
    max_residues: usize,
) -> Option<ResolvedP3dChainBackbone> {
    let is_experimental = chain.source.is_experimental();
    let (quality_q, gap_runs) = slice_quality_and_gap_runs(&BackboneSliceInput {
        residue_len: chain.residues.len(),
        atoms_len: atoms0.len(),
        is_experimental,
        quality_q: &chain.ensemble.state0.quality_q,
        gap_runs: &chain.ensemble.state0.gap_runs,
        start0: s0,
        end0: e0,
        max_residues,
    })?;
    let precomputed_3di =
        (chain.states_3di.len() == chain.residues.len()).then(|| chain.states_3di[s0..e0].to_vec());
    Some(ResolvedP3dChainBackbone {
        chain_id,
        residues: chain.residues[s0..e0].to_vec(),
        atoms0: atoms0[s0..e0].to_vec(),
        gap_runs,
        quality_q,
        is_experimental,
        precomputed_3di,
    })
}

fn try_resolve_by_seq_hash<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    anchor_residues: &[Residue],
    max_residues: usize,
) -> Option<ResolvedP3dChainBackbone> {
    if anchor_residues.len() > max_residues {
        return None;
    }
    let seq_hash = SeqHash64::compute(anchor_residues);
    let target_len = u16::try_from(anchor_residues.len()).ok();
    let mut hash_cids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash));
    hash_cids.sort_by_key(|&cid| p3d.chain_priority_key(cid, target_len));
    for cid in hash_cids.into_iter().take(4) {
        let Ok(chain) = p3d.load_chain_state0(cid) else {
            continue;
        };
        if chain.residues.as_slice() != anchor_residues || chain.residues.len() > max_residues {
            continue;
        }
        let is_experimental = chain.source.is_experimental();
        if !is_valid_p3d_quality_track(
            is_experimental,
            chain.ensemble.state0.quality_q.len(),
            chain.residues.len(),
        ) {
            continue;
        }
        let Ok(atoms0) = chain.ensemble.state0.reconstruct_full(&chain.residues) else {
            continue;
        };
        if atoms0.len() != chain.residues.len() {
            continue;
        }
        let precomputed_3di =
            (chain.states_3di.len() == chain.residues.len()).then_some(chain.states_3di);
        return Some(ResolvedP3dChainBackbone {
            chain_id: cid,
            residues: chain.residues,
            atoms0,
            gap_runs: chain.ensemble.state0.gap_runs,
            quality_q: chain.ensemble.state0.quality_q,
            is_experimental,
            precomputed_3di,
        });
    }
    None
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum P1dHitSliceMode {
    RejectOversized = 1,
    SliceOversizedOnly = 2,
    SliceAll = 3,
}

fn try_resolve_p1d_hits<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    hits: &[TransitiveClusterHit],
    max_residues: usize,
    slice_mode: P1dHitSliceMode,
) -> Option<ResolvedP3dChainBackbone> {
    for hit in hits.iter().take(4) {
        let Some(cid) = P3dChainId::new(hit.cluster_id.get()) else {
            continue;
        };
        let Ok(chain) = p3d.load_chain_state0(cid) else {
            continue;
        };
        // Unconditional `.p1d`-to-`.p3d` coordinate-frame length parity guard against stale sidecars.
        if usize::from(hit.centroid_len) != chain.residues.len() {
            continue;
        }
        let is_experimental = chain.source.is_experimental();
        if !is_valid_p3d_quality_track(
            is_experimental,
            chain.ensemble.state0.quality_q.len(),
            chain.residues.len(),
        ) {
            continue;
        }
        let Ok(atoms0) = chain.ensemble.state0.reconstruct_full(&chain.residues) else {
            continue;
        };
        if atoms0.len() != chain.residues.len() {
            continue;
        }
        let should_slice = match slice_mode {
            P1dHitSliceMode::RejectOversized => {
                if chain.residues.len() > max_residues {
                    continue;
                }
                false
            }
            P1dHitSliceMode::SliceOversizedOnly => chain.residues.len() > max_residues,
            P1dHitSliceMode::SliceAll => true,
        };
        if should_slice {
            let s0 = usize::from(hit.centroid_span.start_1based().saturating_sub(1))
                .min(chain.residues.len());
            let e0 = usize::from(hit.centroid_span.end_1based()).min(chain.residues.len());
            if let Some(sliced) =
                slice_loaded_chain_span(cid, &chain, &atoms0, s0, e0, max_residues)
            {
                return Some(sliced);
            }
            continue;
        }
        let precomputed_3di =
            (chain.states_3di.len() == chain.residues.len()).then_some(chain.states_3di);
        return Some(ResolvedP3dChainBackbone {
            chain_id: cid,
            residues: chain.residues,
            atoms0,
            gap_runs: chain.ensemble.state0.gap_runs,
            quality_q: chain.ensemble.state0.quality_q,
            is_experimental,
            precomputed_3di,
        });
    }
    None
}

/// Resolves the best validated `.p3d` backbone chain matching `anchor_residues` under `policy`.
///
/// Guards only `anchor_residues.is_empty()` at entry (enabling `> max_residues` polyproteins in
/// `dms_scoring` to match `<= max_residues` `.p1d` domain chains); callers enforcing a strict
/// query-length ceiling (such as `RM-161` `resolve_p3d_query_3d_evidence`) check
/// `anchor_residues.len() > max_residues` prior to invoking this resolver.
#[must_use]
pub fn resolve_p3d_backbone_with_policy<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    anchor_residues: &[Residue],
    max_residues: usize,
    policy: BackboneResolvePolicy,
) -> Option<ResolvedP3dChainBackbone> {
    if anchor_residues.is_empty() {
        return None;
    }
    if let Some(exact) = try_resolve_by_seq_hash(p3d, anchor_residues, max_residues) {
        return Some(exact);
    }

    let p1d = p3d.companion_p1d();
    let mut direct_hits = p1d.search_homologous_clusters(anchor_residues, 40, None);
    direct_hits.retain(|h| policy.homolog_criterion.accepts(h));
    direct_hits.sort_by(|a, b| {
        policy
            .homolog_criterion
            .primary_identity(b)
            .cmp(&policy.homolog_criterion.primary_identity(a))
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| b.alignment_score.cmp(&a.alignment_score))
    });
    let direct_slice_mode = match policy.excised_slicing {
        ExcisedSlicingPolicy::FallbackExcisedOnly => P1dHitSliceMode::RejectOversized,
        ExcisedSlicingPolicy::FallbackExcisedOrOversizedDirect => {
            P1dHitSliceMode::SliceOversizedOnly
        }
    };
    if let Some(resolved) = try_resolve_p1d_hits(p3d, &direct_hits, max_residues, direct_slice_mode)
    {
        return Some(resolved);
    }

    let host_bounds = excised_domain_host_bounds(anchor_residues.len())?;
    let search_params = HomologSearchParams {
        min_pct_id: 40,
        centroid_len_policy: CentroidLengthPolicy::ExplicitBounds {
            min_len: host_bounds.min_len,
            max_len: host_bounds.max_len,
        },
        ..HomologSearchParams::default()
    };
    let mut excised_hits =
        p1d.search_homologous_clusters_with_params(anchor_residues, &search_params);
    excised_hits.retain(|h| {
        h.cov_query >= POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT && h.pct_id_aligned >= 50
    });
    excised_hits.sort_by(|a, b| {
        b.pct_id_aligned
            .cmp(&a.pct_id_aligned)
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| b.alignment_score.cmp(&a.alignment_score))
    });
    try_resolve_p1d_hits(p3d, &excised_hits, max_residues, P1dHitSliceMode::SliceAll)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::nerf::{
        AnchoredTorsionFrame, BackboneResidueAtoms, PolymerGapRun, synthesize_ideal_backbone,
    };
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        CanonicalSpan0, CentroidColSpan1, ClusterId, ConstructSpan1, Residue, SeqHash64, SeqId,
        SequenceDelta, StructureSource, TaxId,
    };
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    fn make_seq_from_alphabet(len: usize, alph: &[u8]) -> Vec<Residue> {
        (0..len)
            .map(|i| {
                let idx = (i * 3 + (i / 4) * 5 + (i * i) / 7) % alph.len();
                Residue::from_ascii(alph[idx]).expect("aa")
            })
            .collect()
    }

    fn make_seq(len: usize, seed: usize) -> Vec<Residue> {
        const ALPH: [u8; 20] = *b"ACDEFGHIKLMNPQRSTVWY";
        (0..len)
            .map(|i| Residue::from_ascii(ALPH[(i * 7 + seed * 3 + (i / 5)) % 20]).expect("aa"))
            .collect()
    }

    fn synthetic_helix_atoms(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        synthesize_ideal_backbone(residues, &angles)
    }

    fn build_chain_input(
        acc: &str,
        residues: Vec<Residue>,
        source: StructureSource,
        quality_q: &[u8],
    ) -> P3dChainInput {
        let atoms = synthetic_helix_atoms(&residues);
        let mut state0 =
            AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("encode frame");
        state0.quality_q = quality_q.to_vec();
        let states_3di = extract_3di_sequence(&atoms);
        let len_u16 = u16::try_from(residues.len()).expect("len fits u16");
        P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: format!("test {acc}"),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
            resolution: None,
            source,
            col0_quality_q: quality_q.first().copied().unwrap_or(90),
            col1_worst_quality_q: quality_q.iter().copied().min().unwrap_or(90),
            residues,
            states_3di,
            state0_frame: state0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    }

    fn write_test_p3d(
        chains: Vec<P3dChainInput>,
        patch_hash: Option<(SeqHash64, SeqHash64)>,
    ) -> (tempfile::TempDir, StructureVaultReader<LocalP3dMmapStorage>) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("test.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
        for entry in chains {
            writer.add_chain(entry).expect("add chain");
        }
        writer.finish(&path).expect("finish p3d");
        if let Some((from_hash, to_hash)) = patch_hash {
            let mut bytes = std::fs::read(&path).expect("read p3d bytes");
            let needle = from_hash.get().to_le_bytes();
            let replacement = to_hash.get().to_le_bytes();
            let mut replaced = 0usize;
            for i in 0..=bytes.len().saturating_sub(8) {
                if bytes[i..i + 8] == needle {
                    bytes[i..i + 8].copy_from_slice(&replacement);
                    replaced += 1;
                }
            }
            assert!(
                replaced >= 1,
                "expected to patch seq_hash64 inside synthetic single-chain .p3d"
            );
            std::fs::write(&path, bytes).expect("write patched p3d");
        }
        let reader =
            StructureVaultReader::open(LocalP3dMmapStorage::open(&path).expect("mmap p3d"))
                .expect("open p3d");
        (dir, reader)
    }

    #[test]
    fn by_seq_hash_rejects_sequence_mismatch_on_both_callers() {
        // Use disjoint 10-AA alphabets so `.p1d` homology fallback cannot match `imposter` (`0%` ID).
        let query = make_seq_from_alphabet(40, b"ACDEFGHIKL");
        let imposter = make_seq_from_alphabet(40, b"MNPQRSTVWY");
        assert_ne!(query, imposter);
        let imposter_hash = SeqHash64::compute(&imposter);
        let query_hash = SeqHash64::compute(&query);
        // Force a 64-bit hash collision in the `.p3d` join table pointing to `imposter`.
        let colliding = build_chain_input("COLLIDE_A", imposter, StructureSource::WwPdb, &[20; 40]);
        let (_dir, p3d) = write_test_p3d(vec![colliding], Some((imposter_hash, query_hash)));
        assert!(
            try_resolve_by_seq_hash(&p3d, &query, 128).is_none(),
            "try_resolve_by_seq_hash must reject colliding chain with mismatched residues"
        );
        assert!(
            crate::reader::structural_msa_aug::resolve_p3d_query_3d_evidence(&p3d, &query, 128)
                .is_none(),
            "structural_msa_aug must reject BySeqHash sequence mismatch"
        );
        assert!(
            crate::dms_scoring::resolve_p3d_backbone_with_excised_slicing(&p3d, &query, 128)
                .is_none(),
            "dms_scoring::resolve_p3d_backbone_with_excised_slicing must reject BySeqHash sequence mismatch"
        );
    }

    #[test]
    fn predicted_empty_quality_q_rejected_while_nmr_experimental_accepted() {
        // Use disjoint 10-AA alphabets so `seq_pred` cannot fall back via `.p1d` onto `NMR_EMPTY_Q`.
        let seq_pred = make_seq_from_alphabet(42, b"ACDEFGHIKL");
        let seq_nmr = make_seq_from_alphabet(42, b"MNPQRSTVWY");
        let pred_empty = build_chain_input(
            "PRED_EMPTY_Q",
            seq_pred.clone(),
            StructureSource::AfdbSwissProt,
            &[],
        );
        let nmr_empty =
            build_chain_input("NMR_EMPTY_Q", seq_nmr.clone(), StructureSource::WwPdb, &[]);
        let (_dir, p3d) = write_test_p3d(vec![pred_empty, nmr_empty], None);

        assert!(
            crate::reader::structural_msa_aug::resolve_p3d_query_3d_evidence(&p3d, &seq_pred, 128)
                .is_none(),
            "predicted chain with empty quality_q must fail closed in structural_msa_aug"
        );
        assert!(
            crate::dms_scoring::resolve_p3d_backbone_with_excised_slicing(&p3d, &seq_pred, 128)
                .is_none(),
            "predicted chain with empty quality_q must fail closed in dms_scoring"
        );

        let nmr_aug =
            crate::reader::structural_msa_aug::resolve_p3d_query_3d_evidence(&p3d, &seq_nmr, 128)
                .expect(
                    "Solution NMR experimental empty quality_q must succeed in structural_msa_aug",
                );
        assert!(nmr_aug.is_experimental && nmr_aug.quality_q.is_empty());

        let nmr_dms =
            crate::dms_scoring::resolve_p3d_backbone_with_excised_slicing(&p3d, &seq_nmr, 128)
                .expect("Solution NMR experimental empty quality_q must succeed in dms_scoring");
        assert!(nmr_dms.is_experimental && nmr_dms.quality_q.is_empty());
    }

    #[test]
    fn polyprotein_length_bound_preserved_for_dms_and_gated_for_structural_msa_aug() {
        // Domain chain of 60 aa embedded inside a 100 aa query with `max_residues = 80`.
        // `DMS_WITH_EXCISED_SLICING` must resolve the 60 aa homologous domain via `.p1d`
        // (`cov_query = 60%`, `pct_id_to_query = 60%`), while `structural_msa_aug` enforces
        // upfront `anchor.len() <= max_residues`.
        let domain = make_seq(60, 11);
        let mut polyprotein = make_seq(20, 13);
        polyprotein.extend_from_slice(&domain);
        polyprotein.extend_from_slice(&make_seq(20, 17));
        assert_eq!(polyprotein.len(), 100);

        let chain = build_chain_input("DOM_60", domain, StructureSource::WwPdb, &[20; 60]);
        let (_dir, p3d) = write_test_p3d(vec![chain], None);

        assert!(
            crate::reader::structural_msa_aug::resolve_p3d_query_3d_evidence(
                &p3d,
                &polyprotein,
                80,
            )
            .is_none(),
            "structural_msa_aug must enforce upfront query_len <= max_residues"
        );
        let dms_bb = crate::dms_scoring::resolve_p3d_backbone_with_excised_slicing(
            &p3d,
            &polyprotein,
            80,
        )
        .expect(
            "dms_scoring must resolve <= max_residues domain chain for > max_residues polyprotein",
        );
        assert_eq!(dms_bb.residues.len(), 60);
    }

    #[test]
    fn p1d_centroid_len_mismatch_rejected_fail_closed_on_unsliced_and_sliced_paths() {
        let seq = make_seq(40, 3);
        let chain = build_chain_input("REAL_40", seq, StructureSource::WwPdb, &[20; 40]);
        let (_dir, p3d) = write_test_p3d(vec![chain], None);

        let stale_hit = TransitiveClusterHit {
            cluster_id: ClusterId::ZERO,
            centroid_seq_id: SeqId::new(0).expect("seq 0"),
            alignment_score: 200,
            bit_score: 90.0,
            e_value: 1e-10,
            pct_id_to_query: 100,
            pct_id_aligned: 100,
            core_pct_id: 100,
            cov_query: 100,
            cov_target: 100,
            query_span: ConstructSpan1::from_raw_1based(1, 40).expect("span"),
            centroid_span: CentroidColSpan1::from_raw_1based(1, 40).expect("span"),
            centroid_len: 99, // intentionally desynchronized from actual 40 aa `.p3d` chain
            member_count: 1,
            aln_len: 40,
            matches_1d: 40,
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: "40M".to_owned(),
            query_to_centroid: SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
        };
        assert!(
            try_resolve_p1d_hits(
                &p3d,
                std::slice::from_ref(&stale_hit),
                128,
                P1dHitSliceMode::RejectOversized,
            )
            .is_none(),
            "unsliced `.p1d` hit with mismatched centroid_len must fail closed"
        );
        assert!(
            try_resolve_p1d_hits(
                &p3d,
                std::slice::from_ref(&stale_hit),
                128,
                P1dHitSliceMode::SliceAll,
            )
            .is_none(),
            "sliced `.p1d` hit with mismatched centroid_len must fail closed"
        );
    }

    #[test]
    fn rebase_interior_gap_runs_keeps_strictly_interior_breaks_only() {
        let gaps = vec![
            PolymerGapRun {
                atom_idx: 5,
                missing_residues: 2,
            },
            PolymerGapRun {
                atom_idx: 10,
                missing_residues: 3,
            },
            PolymerGapRun {
                atom_idx: 15,
                missing_residues: 4,
            },
            PolymerGapRun {
                atom_idx: 30,
                missing_residues: 5,
            },
        ];
        let rebased = rebase_interior_gap_runs(&gaps, 10, 30);
        assert_eq!(
            rebased,
            vec![PolymerGapRun {
                atom_idx: 5,
                missing_residues: 4,
            }]
        );
    }

    #[test]
    fn slice_quality_and_gap_runs_enforces_nmr_quality_and_post_break_gap_runs() {
        let n = 40usize;
        let gap_runs = vec![
            PolymerGapRun {
                atom_idx: 10,
                missing_residues: 2,
            },
            PolymerGapRun {
                atom_idx: 15,
                missing_residues: 3,
            },
            PolymerGapRun {
                atom_idx: 29,
                missing_residues: 1,
            },
            PolymerGapRun {
                atom_idx: 30,
                missing_residues: 4,
            },
        ];

        // 1. Canonical Solution NMR elision (is_experimental=true, quality_q empty) preserved.
        let (nmr_q, nmr_gaps) = slice_quality_and_gap_runs(&BackboneSliceInput {
            residue_len: n,
            atoms_len: n,
            is_experimental: true,
            quality_q: &[],
            gap_runs: &gap_runs,
            start0: 10,
            end0: 30,
            max_residues: 64,
        })
        .expect("NMR slice succeeds");
        assert!(nmr_q.is_empty());
        assert_eq!(
            nmr_gaps,
            vec![
                PolymerGapRun {
                    atom_idx: 5,
                    missing_residues: 3,
                },
                PolymerGapRun {
                    atom_idx: 19,
                    missing_residues: 1,
                },
            ]
        );

        // 2. Non-empty quality_q sliced cleanly when len == n.
        let pred_q: Vec<u8> = (0..n).map(|i| u8::try_from(50 + i).unwrap_or(99)).collect();
        let (sliced_q, _) = slice_quality_and_gap_runs(&BackboneSliceInput {
            residue_len: n,
            atoms_len: n,
            is_experimental: false,
            quality_q: &pred_q,
            gap_runs: &[],
            start0: 10,
            end0: 30,
            max_residues: 64,
        })
        .expect("predicted slice succeeds");
        assert_eq!(sliced_q.len(), 20);
        assert_eq!(sliced_q[0], 60);
        assert_eq!(sliced_q[19], 79);

        // 3. Malformed non-empty quality_q (0 < len != n) MUST fail closed.
        assert!(
            slice_quality_and_gap_runs(&BackboneSliceInput {
                residue_len: n,
                atoms_len: n,
                is_experimental: true,
                quality_q: &[80; 12],
                gap_runs: &[],
                start0: 10,
                end0: 30,
                max_residues: 64,
            })
            .is_none()
        );

        // 4. Unannotated predicted chain (empty quality_q) MUST fail closed.
        assert!(
            slice_quality_and_gap_runs(&BackboneSliceInput {
                residue_len: n,
                atoms_len: n,
                is_experimental: false,
                quality_q: &[],
                gap_runs: &[],
                start0: 10,
                end0: 30,
                max_residues: 64,
            })
            .is_none()
        );
    }
}
